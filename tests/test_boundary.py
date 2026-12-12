from pathlib import Path

from ogun.coding import boundary_check

PKG = Path(__file__).resolve().parents[1] / "ogun"


def test_repo_respects_layers():
    assert boundary_check.check(PKG) == []


def _fake_pkg(tmp_path: Path, files: dict[str, str]) -> Path:
    root = tmp_path / "ogun"
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return root


def test_detects_core_importing_coding(tmp_path):
    root = _fake_pkg(tmp_path, {
        "__init__.py": "", "core/__init__.py": "", "coding/__init__.py": "",
        "core/a.py": "from ogun.coding import loop\n",
        "core/b.py": "from ..coding.loop import CodingLoop\n",
        "core/c.py": "import ogun.coding.repo_map\n",
        "core/d.py": "from .. import coding\n",
        "core/ok.py": "from . import types\nfrom ogun.core import config\n",
    })
    found = boundary_check.check(root)
    assert {line.split(":")[0] for line in found} == {"ogun/core/a.py", "ogun/core/b.py", "ogun/core/c.py", "ogun/core/d.py"}


def test_detects_chat_importing_coding(tmp_path):
    root = _fake_pkg(tmp_path, {"chat/__init__.py": "", "chat/bot.py": "from ogun.coding.patcher import Patcher\n"})
    assert len(boundary_check.check(root)) == 1


def test_ui_layer_rules(tmp_path):
    root = _fake_pkg(tmp_path, {
        "core/x.py": "from ogun.ui import app\n",
        "coding/y.py": "from ..ui.controller import Controller\n",
        "ui/ok.py": "from ogun.coding.loop import CodingLoop\nfrom ogun.core import hardware\n",
        "ui/bad.py": "from ogun import cli\n",
    })
    found = {line.split(":")[0] for line in boundary_check.check(root)}
    assert found == {"ogun/core/x.py", "ogun/coding/y.py", "ogun/ui/bad.py"}
