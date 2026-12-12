import ast
import subprocess
from pathlib import Path

from ogun.cli import main
from ogun.coding.repo_map import RepoMap
from ogun.core.workspace import Workspace

ROOT = Path(__file__).resolve().parents[1]


def test_repo_map_symbols_callers_and_excludes(tmp_path):
    (tmp_path / "m.py").write_text("class A:\n    def run(self):\n        return helper()\n\ndef helper():\n    return 1\n", encoding="utf-8")
    (tmp_path / "use.py").write_text("from m import helper\nhelper()\n", encoding="utf-8")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "junk.py").write_text("def helper():\n    pass\n", encoding="utf-8")
    rm = RepoMap(Workspace(tmp_path))
    syms = rm.find_symbols("helper", exact=True)
    assert [s.file for s in syms] == ["m.py"]
    assert rm.find_symbols("run", exact=True)[0].name == "A.run"
    hits = rm.find_callers_and_impacts("helper")
    assert {(c.file, c.caller) for c in hits["callers"]} == {("m.py", "A.run"), ("use.py", "<module>")}
    assert hits["importers"] == ["use.py"]


def test_repo_map_mtime_cache(tmp_path):
    f = tmp_path / "a.py"
    f.write_text("def one():\n    pass\n", encoding="utf-8")
    rm = RepoMap(Workspace(tmp_path))
    first = rm.refresh()["a.py"]
    assert rm.refresh()["a.py"] is first  # unchanged file is served from cache
    f.write_text("def one():\n    pass\n\ndef two():\n    pass\n", encoding="utf-8")
    import os
    os.utime(f, (f.stat().st_atime, f.stat().st_mtime + 5))
    assert len(rm.refresh()["a.py"].symbols) == 2


def test_all_sources_parse():
    for path in list((ROOT / "ogun").rglob("*.py")) + list((ROOT / "tests").rglob("*.py")):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_cli_train_dry_run(capsys):
    assert main(["--train-dry-run"]) == 0
    assert "q4_k_m" in capsys.readouterr().out


def test_git_metadata_intact():
    assert (ROOT / ".git").is_dir() and (ROOT / ".github").is_dir()
    assert (ROOT / ".gitignore").is_file() and (ROOT / ".gitattributes").is_file()
    res = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    assert res.returncode == 0
