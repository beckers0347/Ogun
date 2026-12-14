"""Comparison run of three simple prompts: Ogun reported all three "verified" (syntax, lint and
critic only), but its password generator returned ~256 unprintable bytes for length 16 and its
renamer renamed the file it was told never to overwrite.

A new program now gets tests from a separate, focused test-writer call (asking a 14B model for a
program and its tests in one reply mostly produced replies with no edit blocks), and model-written
tests run in a throwaway copy of the workspace."""

from __future__ import annotations

import sys
import urllib.request

import pytest

from ogun.coding import prompts
from ogun.coding.loop import CodingLoop, LoopConfig, extract_tests
from ogun.core.config import OgunConfig
from ogun.core.hardware import build_profile
from ogun.core.llm_client import LLMClient, LLMError
from ogun.core.workspace import Workspace


class RoutingLLM:
    """Coder replies and test-writer replies come from separate queues, by system prompt."""

    def __init__(self, coder, writer=()):
        self.coder, self.writer = list(coder), list(writer)
        self.calls = []

    def chat(self, messages, temperature=0.2):
        self.calls.append(list(messages))
        if messages[0].content == prompts.TEST_WRITER_SYSTEM:
            return self.writer.pop(0)
        return self.coder.pop(0)

    def writer_calls(self):
        return [c for c in self.calls if c[0].content == prompts.TEST_WRITER_SYSTEM]


def new(path, body):
    return f"{path}\n<<<<<<< SEARCH\n=======\n{body}>>>>>>> REPLACE\n"


def fenced(code):
    return f"Here are the tests:\n```python\n{code}```\n"


GOOD = "import secrets\nimport string\n\n\ndef make(n):\n    return ''.join(secrets.choice(string.ascii_letters) for _ in range(n))\n"
BUGGY = "import os\n\n\ndef make(n):\n    return os.urandom(n * n).hex()\n"  # wrong length, like the live run
TEST = "from pw import make\n\n\ndef test_length():\n    assert len(make(16)) == 16\n"
TASK = "Build a program that generates a password of a chosen length. Make sure it doesn't use random."


def loop(ws, llm, **cfg):
    return CodingLoop(llm, ws, LoopConfig(use_ruff=False, mode="single", **cfg))


def test_new_program_gets_tests_from_a_separate_writer_call(tmp_path):
    llm = RoutingLLM([new("pw.py", GOOD)], [fenced(TEST)])
    out = loop(Workspace(tmp_path), llm).run(TASK)
    assert out.success and out.attempts == 1 and not out.notes
    assert sorted(out.files_changed) == ["pw.py", "tests/test_pw.py"]
    writer = llm.writer_calls()[0][1].content
    assert TASK in writer and "### pw.py" in writer and prompts.SELF_TEST_RULES in writer
    assert (tmp_path / "tests" / "test_pw.py").read_text(encoding="utf-8") == TEST


def test_task_prompt_asks_for_testable_code(tmp_path):
    llm = RoutingLLM([new("pw.py", GOOD)], [fenced(TEST)])
    assert loop(Workspace(tmp_path), llm).run(TASK).success
    assert prompts.TESTABILITY_NOTE in llm.calls[0][1].content


def test_written_test_catches_the_bug_and_drives_a_repair(tmp_path):
    ws = Workspace(tmp_path)
    fix = "pw.py\n<<<<<<< SEARCH\n" + BUGGY + "=======\n" + GOOD + ">>>>>>> REPLACE\n"
    llm = RoutingLLM([new("pw.py", BUGGY), fix], [fenced(TEST)])
    out = loop(ws, llm).run(TASK)
    assert out.success and out.attempts == 2
    assert len(llm.writer_calls()) == 1  # the test file is kept for the repair, not rewritten
    repair = [c for c in llm.calls if c[0].content == prompts.SYSTEM_PROMPT][1][1].content
    verification = repair.split("## Verification output", 1)[1].split("## Current files", 1)[0]
    assert "pytest" in verification and "FAILED" in verification and "512 == 16" in verification
    assert prompts.TEST_REPAIR_NOTE in repair
    assert ws.read("pw.py") == GOOD


def test_program_edited_on_a_later_attempt_is_still_tested(tmp_path):
    # Live run: attempt 3 edited the file attempt 2 created, and slipped past the old per-reply rule.
    broken = "def make(n)\n    return 'x' * n\n"
    fix = "pw.py\n<<<<<<< SEARCH\n" + broken + "=======\n" + GOOD + ">>>>>>> REPLACE\n"
    llm = RoutingLLM([new("pw.py", broken), fix], [fenced(TEST)])
    out = loop(Workspace(tmp_path), llm).run(TASK)
    assert out.success and len(llm.writer_calls()) == 1 and "tests/test_pw.py" in out.files_changed


def test_unusable_test_replies_keep_the_program_with_a_clear_note(tmp_path):
    llm = RoutingLLM([new("pw.py", GOOD)], ["I would test the length.", "```python\ndef test_x(:\n```"])
    out = loop(Workspace(tmp_path), llm).run(TASK)
    assert out.success and out.files_changed == ["pw.py"]
    assert out.notes and "not checked" in out.notes[0]
    assert "no pytest test functions" in llm.writer_calls()[1][1].content  # the retry says what was wrong


def test_model_tests_run_in_a_copy_and_cannot_touch_the_real_folder(tmp_path):
    (tmp_path / "keep.txt").write_text("original", encoding="utf-8")
    prog = ("from pathlib import Path\n\n\ndef clobber(folder='.'):\n"
            "    Path(folder, 'keep.txt').write_text('clobbered')\n    Path(folder, 'made.txt').write_text('x')\n")
    test = "from clob import clobber\n\n\ndef test_clobber():\n    clobber('.')\n"
    out = loop(Workspace(tmp_path), RoutingLLM([new("clob.py", prog)], [fenced(test)])).run(
        "Build a program that writes files")
    assert out.success
    assert (tmp_path / "keep.txt").read_text(encoding="utf-8") == "original"
    assert not (tmp_path / "made.txt").exists()


def test_failed_stage_rolls_back_the_written_tests_too(tmp_path):
    wrong = "def test_length():\n    assert False\n"
    llm = RoutingLLM([new("pw.py", GOOD), "no blocks", "still no blocks"], [fenced(wrong)])
    out = loop(Workspace(tmp_path), llm, max_attempts=3).run(TASK)
    assert not out.success
    assert not (tmp_path / "pw.py").exists() and not (tmp_path / "tests" / "test_pw.py").exists()


def test_users_own_test_command_replaces_self_tests(tmp_path):
    cmd = f'"{sys.executable}" -c "print(1)"'
    llm = RoutingLLM([new("pw.py", GOOD)])
    out = loop(Workspace(tmp_path), llm, test_command=cmd).run(TASK)
    assert out.success and out.attempts == 1 and not llm.writer_calls()


def test_self_tests_can_be_turned_off(tmp_path):
    llm = RoutingLLM([new("pw.py", GOOD)])
    out = loop(Workspace(tmp_path), llm, self_test=False).run(TASK)
    assert out.success and not llm.writer_calls()


def test_test_file_with_no_tests_is_sent_back(tmp_path):
    llm = RoutingLLM([new("pw.py", GOOD)], [fenced("import pw  # noqa: F401\n"), fenced(TEST)])
    out = loop(Workspace(tmp_path), llm).run(TASK)
    assert out.success and len(llm.writer_calls()) == 2 and not out.notes


# ------------------------------------------------------------ extraction
@pytest.mark.parametrize("reply, path", [
    (fenced(TEST), "tests/test_pw.py"),
    (TEST, "tests/test_pw.py"),
    (new("tests/test_make.py", TEST), "tests/test_make.py"),
    ("```py\n" + TEST + "```", "tests/test_pw.py"),
])
def test_extract_tests_accepts_the_shapes_small_models_use(reply, path):
    got_path, code, problem = extract_tests(reply, "tests/test_pw.py")
    assert (got_path, code, problem) == (path, TEST, "")


def test_extract_tests_reports_why_nothing_was_usable():
    assert "no pytest test functions" in extract_tests("Sure!", "t.py")[2]
    assert "syntax error on line 1" in extract_tests("```python\ndef test_x(:\n```", "t.py")[2]


# ------------------------------------------------- model server timeouts
def test_read_timeout_becomes_a_clear_llm_error(monkeypatch):
    # Live run: a planner call hung past the 600 s limit and the run died with a raw TimeoutError.
    def hang(*a, **k):
        raise TimeoutError("timed out")

    monkeypatch.setattr(urllib.request, "urlopen", hang)
    client = LLMClient(OgunConfig(), build_profile(12, 32, 12, "RTX"), model="m")
    with pytest.raises(LLMError, match="stopped answering"):
        client.chat([])


# ---------------------------------------------------- live-run regressions
def test_writer_tests_that_fail_lint_are_rewritten_not_sent_to_the_coder(tmp_path, monkeypatch):
    # Live run: the writer used `string` without importing it; ruff's failure went to the coder.
    import shutil
    if not shutil.which("ruff"):
        pytest.skip("ruff not installed")
    sloppy = "from pw import make\n\n\ndef test_letters():\n    assert set(make(8)) <= set(string.ascii_letters)\n"
    llm = RoutingLLM([new("pw.py", GOOD)], [fenced(sloppy), fenced(TEST)])
    out = CodingLoop(llm, Workspace(tmp_path), LoopConfig(mode="single")).run(TASK)
    assert out.success and out.attempts == 1 and len(llm.writer_calls()) == 2
    assert "Undefined name" in llm.writer_calls()[1][1].content


def test_tests_are_written_once_and_shared_by_candidates(tmp_path):
    llm = RoutingLLM([new("pw.py", BUGGY), new("pw.py", GOOD)], [fenced(TEST)])
    out = loop(Workspace(tmp_path), llm, candidates=2).run(TASK)
    assert out.success and len(llm.writer_calls()) == 1
    assert (tmp_path / "tests" / "test_pw.py").exists() and (tmp_path / "pw.py").read_text() == GOOD


def test_second_hunk_without_a_file_name_uses_the_previous_file(tmp_path):
    # Live run: a nameless second block made Ogun read the project folder as a file and crash.
    (tmp_path / "wc.py").write_text("a = 1\nb = 2\n", encoding="utf-8")
    reply = ("wc.py\n<<<<<<< SEARCH\na = 1\n=======\na = 10\n>>>>>>> REPLACE\n\n"
             "<<<<<<< SEARCH\nb = 2\n=======\nb = 20\n>>>>>>> REPLACE\n")
    out = loop(Workspace(tmp_path), RoutingLLM([reply]), self_test=False).run("change a and b in wc.py")
    assert out.success and (tmp_path / "wc.py").read_text() == "a = 10\nb = 20\n"


def test_block_with_no_file_name_at_all_is_a_clear_error(tmp_path):
    from ogun.core.edits import Patcher
    res = Patcher(Workspace(tmp_path)).apply_text("\n<<<<<<< SEARCH\n=======\nx = 1\n>>>>>>> REPLACE\n")
    assert not res.ok and "no file name" in res.error
