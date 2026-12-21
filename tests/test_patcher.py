import pytest

from ogun.core.edits import Patcher, parse_blocks
from ogun.core.workspace import Workspace, WorkspaceError


@pytest.fixture
def ws(tmp_path):
    (tmp_path / "a.py").write_text("def f():\n    return 1\n\n\ndef g():\n    return 2\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("X = 1\n", encoding="utf-8")
    return Workspace(tmp_path)


def block(path, search, replace):
    return f"{path}\n<<<<<<< SEARCH\n{search}=======\n{replace}>>>>>>> REPLACE\n"


def test_parse_with_fences_and_plan():
    text = "- plan\n\n```python\na.py\n<<<<<<< SEARCH\nx\n=======\ny\n>>>>>>> REPLACE\n```\n"
    blocks = parse_blocks(text)
    assert len(blocks) == 1 and blocks[0].path == "a.py" and blocks[0].search == "x\n"


def test_apply_exact(ws):
    res = Patcher(ws).apply_text(block("a.py", "    return 1\n", "    return 10\n"))
    assert res.ok and res.files == ["a.py"]
    assert "return 10" in ws.read("a.py")


def test_create_new_file(ws):
    res = Patcher(ws).apply_text(block("pkg/new.py", "", "Y = 2\n"))
    assert res.ok and ws.read("pkg/new.py") == "Y = 2\n"


def test_mismatch_reports_line_numbers_and_changes_nothing(ws):
    before_a, before_b = ws.read("a.py"), ws.read("b.py")
    text = block("b.py", "X = 1\n", "X = 3\n") + block("a.py", "    return 3\n", "    return 4\n")
    res = Patcher(ws).apply_text(text)
    assert not res.ok
    assert "SEARCH text not found in a.py" in res.error and "|" in res.error and "lines" in res.error
    assert ws.read("a.py") == before_a and ws.read("b.py") == before_b  # all-or-nothing


def test_ambiguous_search_rejected(ws):
    ws.write("c.py", "x = 1\nx = 1\n")
    res = Patcher(ws).apply_text(block("c.py", "x = 1\n", "x = 2\n"))
    assert not res.ok and "occurs 2 times" in res.error


def test_write_failure_rolls_back(ws, monkeypatch):
    original = ws.read("a.py")
    real_write = ws.write
    calls = {"n": 0}

    def flaky(rel, text):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("disk full")
        real_write(rel, text)

    monkeypatch.setattr(ws, "write", flaky)
    text = block("a.py", "    return 1\n", "    return 9\n") + block("b.py", "X = 1\n", "X = 9\n")
    res = Patcher(ws).apply_text(text)
    assert not res.ok and res.rolled_back
    assert ws.read("a.py") == original


def test_path_escape_blocked(ws):
    res = Patcher(ws).apply_text(block("../evil.py", "", "x\n"))
    assert not res.ok and "escapes" in res.error
    with pytest.raises(WorkspaceError):
        ws.resolve("../../etc/passwd")


def test_a_sentence_above_a_block_is_not_a_file_name(tmp_path):
    (tmp_path / "report.py").write_text("def total(rows):\n    return sum(rows)\n", encoding="utf-8")
    reply = ("So I need to handle empty rows.\n\n```python\n<<<<<<< SEARCH\ndef total(rows):\n    return sum(rows)\n=======\n"
             "def total(rows):\n    return sum(rows or [])\n>>>>>>> REPLACE\n```\n")
    result = Patcher(Workspace(tmp_path)).apply_text(reply)
    assert result.ok and result.files == ["report.py"] and [p.name for p in tmp_path.iterdir()] == ["report.py"]
    (tmp_path / "copy.py").write_text("def total(rows):\n    return sum(rows)\n", encoding="utf-8")
    (tmp_path / "report.py").write_text("def total(rows):\n    return sum(rows)\n", encoding="utf-8")
    unsure = Patcher(Workspace(tmp_path)).apply_text(reply)
    assert not unsure.ok and "no file name" in unsure.error
