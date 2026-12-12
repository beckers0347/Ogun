from ogun.coding import prompts
from ogun.coding.loop import TEMPERATURES, CodingLoop, LoopConfig
from ogun.core.workspace import Workspace


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, messages, temperature=0.2):
        self.calls.append((list(messages), temperature))
        return self.replies.pop(0)


def block(path, search, replace):
    return f"Plan:\n- edit\n\n{path}\n<<<<<<< SEARCH\n{search}=======\n{replace}>>>>>>> REPLACE\n"


def make_ws(tmp_path):
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (tmp_path / "app.py").write_text("from calc import add\n\nprint(add(1, 2))\n", encoding="utf-8")
    return Workspace(tmp_path)


def test_success_first_try_reads_callers(tmp_path):
    ws = make_ws(tmp_path)
    llm = FakeLLM([block("calc.py", "    return a - b\n", "    return a + b\n")])
    out = CodingLoop(llm, ws, LoopConfig(use_ruff=False)).run("fix add so it sums")
    assert out.success and out.attempts == 1 and out.files_changed == ["calc.py"]
    first_user = llm.calls[0][0][1].content
    assert "### calc.py" in first_user and "app.py" in first_user  # caller pulled in
    assert llm.calls[0][1] == TEMPERATURES[0]


def test_syntax_error_triggers_fresh_repair_with_escalation(tmp_path):
    ws = make_ws(tmp_path)
    llm = FakeLLM([
        block("calc.py", "    return a - b\n", "    return a +\n"),
        block("calc.py", "    return a +\n", "    return a + b\n"),
    ])
    out = CodingLoop(llm, ws, LoopConfig(use_ruff=False)).run("fix add")
    assert out.success and out.attempts == 2
    repair_msgs, temp = llm.calls[1]
    assert len(repair_msgs) == 2  # fresh system + user, no old history
    assert repair_msgs[0].content == prompts.SYSTEM_PROMPT
    assert "SyntaxError in calc.py:2" in repair_msgs[1].content
    assert "2 |     return a +" in repair_msgs[1].content  # line-numbered failing code
    assert temp == TEMPERATURES[1]


def test_duplicate_detected_and_rolled_back(tmp_path):
    ws = make_ws(tmp_path)
    bad = block("calc.py", "    return a - b\n", "    return a +\n")
    llm = FakeLLM([bad, block("calc.py", "    return a - b\n", "    return a +\n"), bad])
    out = CodingLoop(llm, ws, LoopConfig(use_ruff=False)).run("fix add")
    assert not out.success
    assert [c[1] for c in llm.calls] == list(TEMPERATURES)
    assert prompts.DUPLICATE_NOTE in llm.calls[2][0][1].content
    assert ws.read("calc.py") == "def add(a, b):\n    return a - b\n"  # restored
    assert "rolled back all changes" in out.history


def test_failing_test_command_feeds_traceback(tmp_path):
    ws = make_ws(tmp_path)
    (tmp_path / "check.py").write_text("from calc import add\nassert add(2, 2) == 4, 'add is wrong'\n", encoding="utf-8")
    llm = FakeLLM([
        block("calc.py", "    return a - b\n", "    return a * b + 0 - a\n"),
        block("calc.py", "    return a * b + 0 - a\n", "    return a + b\n"),
    ])
    import sys
    cfg = LoopConfig(use_ruff=False, test_command=f'"{sys.executable}" check.py')
    out = CodingLoop(llm, ws, cfg).run("fix add")
    assert out.success and out.attempts == 2
    assert "AssertionError: add is wrong" in llm.calls[1][0][1].content


def test_static_prefix_is_byte_identical():
    a = prompts.task_message("task one", {"x.py": "1"})
    b = prompts.task_message("task two", {"y.py": "2"})
    assert a.startswith(prompts.TASK_INSTRUCTIONS) and b.startswith(prompts.TASK_INSTRUCTIONS)
    assert a.index("## Files") > a.index("## Task")  # file context at the tail


def test_ruff_gate_catches_undefined_name(tmp_path):
    import shutil

    import pytest

    if not shutil.which("ruff"):
        pytest.skip("ruff not installed")
    ws = make_ws(tmp_path)
    llm = FakeLLM([
        block("calc.py", "    return a - b\n", "    return a + bb\n"),   # parses, but bb is undefined
        block("calc.py", "    return a + bb\n", "    return a + b\n"),
    ])
    out = CodingLoop(llm, ws, LoopConfig(use_ruff=True)).run("fix add")
    assert out.success and out.attempts == 2
    repair = llm.calls[1][0][1].content
    assert "ruff:" in repair and "F821" in repair


def test_new_file_created_alongside_edit_and_verified(tmp_path):
    ws = make_ws(tmp_path)
    events = []
    reply = (block("calc.py", "    return a - b\n", "    return a + b\n")
             + block("utils/strings.py", "", "def shout(s):\n    return s.upper()\n"))
    out = CodingLoop(FakeLLM([reply]), ws, LoopConfig(use_ruff=False), on_event=events.append).run("fix add, add shout")
    assert out.success and sorted(out.files_changed) == ["calc.py", "utils/strings.py"]
    patch = next(e for e in events if e.step.value == "patch")
    assert patch.data["created"] == ["utils/strings.py"]
    assert patch.data["diffs"]["utils/strings.py"].startswith("--- /dev/null")
    syntax = next(e for e in events if e.step.value == "syntax")
    assert "utils/strings.py" in syntax.data["files"]


def test_new_file_ruff_failure_repairs_then_rollback_removes_it(tmp_path):
    import shutil

    import pytest

    if not shutil.which("ruff"):
        pytest.skip("ruff not installed")
    ws = make_ws(tmp_path)
    bad = block("pkg/new_mod.py", "", "def f():\n    return undefined_name\n")
    worse = block("pkg/new_mod.py", "    return undefined_name\n", "    return other_undefined\n")
    worst = block("pkg/new_mod.py", "    return other_undefined\n", "    return third_undefined\n")
    events = []
    out = CodingLoop(FakeLLM([bad, worse, worst]), ws, LoopConfig(use_ruff=True), on_event=events.append).run("add f")
    assert not out.success
    lint = [e for e in events if e.step.value == "lint"]
    assert len(lint) == 3 and all(e.ok is False for e in lint) and "F821" in lint[0].data["output"]
    assert [e.attempt for e in events if e.step.value == "repairing"] == [2, 3]
    assert not (tmp_path / "pkg").exists()  # new file and its new folder removed on rollback


def test_compile_check_catches_what_ast_parse_allows(tmp_path):
    ws = make_ws(tmp_path)
    # 'return' outside a function parses, but fails to compile.
    llm = FakeLLM([block("calc.py", "def add(a, b):\n    return a - b\n", "return 1\n"),
                   block("calc.py", "return 1\n", "def add(a, b):\n    return a + b\n")])
    out = CodingLoop(llm, ws, LoopConfig(use_ruff=False)).run("fix add")
    assert out.success and out.attempts == 2
    assert "'return' outside function" in llm.calls[1][0][1].content


def test_cancel_before_start_returns_cancelled(tmp_path):
    import threading

    ws = make_ws(tmp_path)
    stop = threading.Event()
    stop.set()
    out = CodingLoop(FakeLLM([]), ws, cancel=stop).run("anything")
    assert out.cancelled and not out.success


def test_task_paths_are_read_as_context(tmp_path):
    ws = make_ws(tmp_path)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "notes.md").write_text("hello", encoding="utf-8")
    ctx, _ = CodingLoop(FakeLLM([]), ws).gather_context("update docs/notes.md please")
    assert "docs/notes.md" in ctx
