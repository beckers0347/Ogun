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

    def __init__(self, coder, writer=(), judge=()):
        self.coder, self.writer, self.judge = list(coder), list(writer), list(judge)
        self.calls = []

    def chat(self, messages, temperature=0.2):
        self.calls.append(list(messages))
        if messages[0].content == prompts.TEST_WRITER_SYSTEM:
            return self.writer.pop(0)
        if messages[0].content == prompts.TEST_JUDGE_SYSTEM:  # default: the test is right
            return self.judge.pop(0) if self.judge else "VERDICT: CODE_WRONG"
        return self.coder.pop(0)

    def judge_calls(self):
        return [c for c in self.calls if c[0].content == prompts.TEST_JUDGE_SYSTEM]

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
    # (a plain standard import such as `string` is now added automatically; an unknown name is not)
    sloppy = "from pw import make\n\n\ndef test_letters():\n    assert set(make(8)) <= set(ALLOWED_CHARS)\n"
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


# ------------------------------------------------ wrong tests from the writer
# Benchmark run: 4 of 7 failures were correct programs failed by wrong Ogun-written tests
# (mean of 165, 180, 175 "is" 176.67; (2,4) and (5,7) "merge").
MEAN = "def mean(xs):\n    return sum(xs) / len(xs)\n"
MEAN_TASK = "Create stats.py with mean(xs) returning the arithmetic mean of a list of numbers."
GOOD_T = "from stats import mean\n\n\ndef test_simple():\n    assert mean([1, 2, 3]) == 2\n"
WRONG_T = "\n\ndef test_heights():\n    assert mean([165, 180, 175]) == 176.66666666666666\n"


def test_judge_removes_a_wrong_test_and_keeps_the_correct_program(tmp_path):
    llm = RoutingLLM([new("stats.py", MEAN)], [fenced(GOOD_T + WRONG_T)],
                     ["165 + 180 + 175 = 520, / 3 = 173.33.\nVERDICT: TEST_WRONG"])
    out = loop(Workspace(tmp_path), llm).run(MEAN_TASK)
    assert out.success and out.attempts == 1
    assert any("test_heights" in n for n in out.notes)
    kept = (tmp_path / "tests" / "test_stats.py").read_text(encoding="utf-8")
    assert "def test_simple" in kept and "test_heights" not in kept
    judged = llm.judge_calls()[0][1].content
    assert MEAN_TASK in judged and "176.66" in judged and "def test_heights" in judged


def test_a_test_judged_right_still_drives_a_repair_and_is_judged_once(tmp_path):
    fix = "pw.py\n<<<<<<< SEARCH\n" + BUGGY + "=======\n" + GOOD + ">>>>>>> REPLACE\n"
    llm = RoutingLLM([new("pw.py", BUGGY), fix], [fenced(TEST)])
    out = loop(Workspace(tmp_path), llm).run(TASK)
    assert out.success and out.attempts == 2 and len(llm.judge_calls()) == 1 and not out.notes


def test_every_test_judged_wrong_keeps_the_program_with_a_static_only_note(tmp_path):
    llm = RoutingLLM([new("stats.py", MEAN)], [fenced("from stats import mean" + WRONG_T)],
                     ["VERDICT: TEST_WRONG"])
    out = loop(Workspace(tmp_path), llm).run(MEAN_TASK)
    assert out.success and any("syntax and lint only" in n for n in out.notes)


def test_writer_gets_the_task_as_numbered_requirements():
    reqs = prompts.task_requirements("Create topk.py with top_k_words(text, k). Words are case-insensitive. "
                                     "Ties are broken alphabetically.")
    assert reqs == ["Create topk.py with top_k_words(text, k).", "Words are case-insensitive.",
                    "Ties are broken alphabetically."]
    msg = prompts.test_writer_message("Make t.py. Ties are broken alphabetically.", {"t.py": "x = 1\n"}, "tests/test_t.py")
    assert "2. Ties are broken alphabetically." in msg


def test_remove_functions_keeps_the_rest():
    from ogun.coding.loop import remove_functions, test_functions
    src = "import pytest\n\n\n@pytest.mark.slow\ndef test_a():\n    pass\n\n\ndef test_b():\n    pass\n"
    f = test_functions(src)
    assert f["test_a"][:2] == (4, 6)
    assert remove_functions(src, [f["test_a"][:2]]) == "import pytest\n\n\ndef test_b():\n    pass\n"


def test_cli_survives_characters_outside_the_console_code_page(tmp_path):
    # Benchmark run on qwen3.5: '≤', '✓', '→' in streamed text crashed the CLI with cp1252 output.
    import subprocess
    code = ("import io, sys; sys.stdout = io.TextIOWrapper(io.BytesIO(), encoding='cp1252'); "
            "from ogun.cli import _safe_streams; _safe_streams(); sys.stdout.write('a ≤ b ✓ →'); "
            "sys.stdout.flush(); print('ok', file=sys.stderr)")
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0 and "ok" in res.stderr


# ------------------------------------------------------- requirement check
BANK = ("class Account:\n    def __init__(self):\n        self.balance = 10\n\n"
        "    def withdraw(self, amount):\n        self.balance -= amount\n        return self.balance\n")
BANK_TASK = ("bank.py: make withdraw raise ValueError for amounts that are not positive. "
             "Make withdraw raise ValueError instead of letting the balance go below zero.")
HALF = BANK.replace("        self.balance -= amount\n",
                    "        if amount <= 0:\n            raise ValueError('amount')\n        self.balance -= amount\n")
FULL = HALF.replace("        self.balance -= amount\n",
                    "        if amount > self.balance:\n            raise ValueError('overdraft')\n        self.balance -= amount\n")


def edit(path, a, b):
    return f"{path}\n<<<<<<< SEARCH\n{a}=======\n{b}>>>>>>> REPLACE\n"


class CheckLLM(RoutingLLM):
    def __init__(self, coder, checks):
        super().__init__(coder)
        self.checks = list(checks)

    def chat(self, messages, temperature=0.2):
        if messages[0].content == prompts.REQUIREMENT_CHECK_SYSTEM:
            self.calls.append(list(messages))
            return self.checks.pop(0)
        return super().chat(messages, temperature)


def test_requirement_check_sends_a_missed_rule_back_for_repair(tmp_path):
    ws = Workspace(tmp_path)
    (tmp_path / "bank.py").write_text(BANK, encoding="utf-8")
    llm = CheckLLM([edit("bank.py", BANK, HALF), edit("bank.py", HALF, FULL)],
                   ["1. MET\n2. NOT MET: withdraw(50) leaves balance -40"])
    out = loop(ws, llm, requirement_check=True).run(BANK_TASK)
    assert out.success and out.attempts == 2 and ws.read("bank.py") == FULL
    repair = [c for c in llm.calls if c[0].content == prompts.SYSTEM_PROMPT][1][1].content
    assert "withdraw(50) leaves balance -40" in repair
    assert len([c for c in llm.calls if c[0].content == prompts.REQUIREMENT_CHECK_SYSTEM]) == 1  # once per stage


def test_failed_requirement_repair_keeps_the_version_that_passed(tmp_path):
    ws = Workspace(tmp_path)
    (tmp_path / "bank.py").write_text(BANK, encoding="utf-8")
    broken = edit("bank.py", HALF, HALF.replace("    def withdraw", "    def withdraw(self amount):\n    def x"))
    llm = CheckLLM([edit("bank.py", BANK, HALF), broken, "no blocks"], ["2. NOT MET: overdraft allowed"])
    out = loop(ws, llm, requirement_check=True).run(BANK_TASK)
    assert out.success and ws.read("bank.py") == HALF
    assert any("overdraft allowed" in n for n in out.notes)


def test_all_met_accepts_on_the_first_attempt(tmp_path):
    ws = Workspace(tmp_path)
    (tmp_path / "bank.py").write_text(BANK, encoding="utf-8")
    llm = CheckLLM([edit("bank.py", BANK, FULL)], ["1. MET\n2. MET"])
    out = loop(ws, llm, requirement_check=True).run(BANK_TASK)
    assert out.success and out.attempts == 1 and not out.notes


def test_example_path_in_a_repair_means_the_one_file_being_worked_on(tmp_path):
    ws = Workspace(tmp_path)
    (tmp_path / "bank.py").write_text(BANK, encoding="utf-8")
    llm = RoutingLLM([edit("path/to/file.py", BANK, FULL)])
    out = loop(ws, llm, self_test=False).run("Fix bank.py. " + BANK_TASK)
    assert out.success and ws.read("bank.py") == FULL


def test_writer_is_told_to_run_the_command_line_part():
    # Sample run: temp.py's functions passed their tests, but `python temp.py 100 C` crashed every time.
    assert "subprocess.run([sys.executable, str(PROGRAM)" in prompts.SELF_TEST_RULES
    assert "never from the current folder" in prompts.SELF_TEST_RULES
    assert "the program is temp.py" in prompts.test_writer_message("t", {"temp.py": "x"}, "tests/test_temp.py")


def test_a_broken_code_block_does_not_hide_a_good_one():
    reply = "```python\ndef test_x(:\n```\nFixed:\n```python\n" + TEST + "```\n"
    assert extract_tests(reply, "tests/test_pw.py") == ("tests/test_pw.py", TEST, "")


# ------------------------------------------- degenerate test-writer replies
def test_truncated_looping_reply_keeps_one_copy_of_each_complete_test():
    # Sample run: qwen3.5 repeated two tests 85 times each until the context ran out (51 KB, no closing fence).
    one = "def test_a():\n    assert sys.maxsize > 0\n\n\n"
    two = "def test_b():\n    assert Path('.').exists()\n\n\n"
    reply = "```python\n" + one + two + (one + two) * 40 + "def test_a():\n    assert sys."
    path, code, problem = extract_tests(reply, "tests/test_x.py")
    assert problem == "" and code.count("def test_a") == 1 and code.count("def test_b") == 1
    assert code.startswith("from pathlib import Path\nimport sys\n")


def test_missing_imports_are_not_added_when_the_name_is_bound():
    code = "import sys as s\nPath = 1\n\n\ndef test_x(tmp_path):\n    assert Path and s and tmp_path\n"
    assert extract_tests("```python\n" + code + "```", "t.py")[1] == code


# ------------------------------------------- keep the best attempt of a new program
TWO_TESTS = TEST + "\n\ndef test_type():\n    assert isinstance(make(4), str)\n"


def test_new_program_that_never_fully_passes_keeps_its_best_attempt(tmp_path):
    # Final benchmark run: a temperature converter was rolled back entirely, so the user got nothing.
    llm = RoutingLLM([new("pw.py", BUGGY), "no blocks", "still no blocks"], [fenced(TWO_TESTS)])
    out = loop(Workspace(tmp_path), llm, max_attempts=3).run(TASK)
    assert not out.success and (tmp_path / "pw.py").read_text() == BUGGY
    assert "pw.py" in out.files_changed and any("NOT verified" in n and "1 of 2" in n for n in out.notes)


def test_a_failing_edit_to_existing_code_is_still_rolled_back(tmp_path):
    (tmp_path / "pw.py").write_text(GOOD, encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_pw.py").write_text(TWO_TESTS, encoding="utf-8")
    bad = "pw.py\n<<<<<<< SEARCH\n" + GOOD + "=======\n" + BUGGY + ">>>>>>> REPLACE\n"
    llm = RoutingLLM([bad, "no blocks", "no blocks"])
    out = loop(Workspace(tmp_path), llm, max_attempts=3,
               test_command=f'"{sys.executable}" -m pytest -q -p no:cacheprovider tests').run("change pw.py")
    assert not out.success and (tmp_path / "pw.py").read_text() == GOOD and not out.notes


def test_commands_get_no_keyboard_so_input_fails_fast(tmp_path):
    # Final benchmark run: a written test ran a program that called input() and hung for 300 s.
    res = Workspace(tmp_path).run([sys.executable, "-c", "input()"], timeout=30)
    assert not res.ok and not res.timed_out and res.duration_s < 20


def test_new_program_checklist_asks_for_strict_input_and_clean_cli_errors():
    note = prompts.TESTABILITY_NOTE
    assert "WHOLE input" in note and "stderr and exit with status 1" in note and "not input()" in note


def test_judge_sees_the_task_and_test_but_not_the_program():
    # A benchmark run: shown the program, the judge removed a correct test of the task's own example '1h30m'.
    msg = prompts.test_judge_message("parse '1h30m' to 5400", {"duration.py": "SECRET_PROGRAM_BODY"},
                                     "def test_a():\n    assert parse('1h30m') == 5400\n", "ValueError")
    assert "SECRET_PROGRAM_BODY" not in msg and "1h30m" in msg and "ValueError" in msg
    assert "never wrong" in prompts.TEST_JUDGE_SYSTEM and "Strict is not narrow" in prompts.TESTABILITY_NOTE


def test_keep_best_needs_at_least_half_of_the_tests(tmp_path):
    # A benchmark run kept a parser that passed 14 of 111 of its own tests.
    three = TWO_TESTS + "\n\ndef test_len():\n    assert len(make(4)) == 4\n"
    llm = RoutingLLM([new("pw.py", BUGGY), "no blocks", "still no blocks"], [fenced(three)])
    out = loop(Workspace(tmp_path), llm, max_attempts=3).run(TASK)
    assert not out.success and not (tmp_path / "pw.py").exists() and not out.notes


def test_server_error_is_retried_then_reported_with_its_reason(monkeypatch):
    import io
    import urllib.error

    from ogun.core import llm_client
    calls = []

    def boom(req, timeout=None):
        calls.append(1)
        raise urllib.error.HTTPError("http://x", 500, "Internal Server Error", {},
                                     io.BytesIO(b'{"error":"model requires more system memory"}'))
    monkeypatch.setattr(llm_client.urllib.request, "urlopen", boom)
    monkeypatch.setattr(llm_client, "SERVER_ERROR_WAIT_S", 0)
    client = llm_client.LLMClient.__new__(llm_client.LLMClient)
    client.config = type("C", (), {"backend": "ollama", "request_timeout_s": 5})()
    with pytest.raises(llm_client.LLMError) as err:
        client._post("http://x", {}, stream=False)
    assert len(calls) == llm_client.SERVER_ERROR_RETRIES + 1 and "more system memory" in str(err.value)
    assert llm_client.start_hint(err.value) == ""
    assert "ollama serve" in llm_client.start_hint(llm_client.LLMError("Cannot reach local model server"))
