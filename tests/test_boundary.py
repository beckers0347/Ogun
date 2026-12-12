from pathlib import Path

import pytest

from ogun.core import boundary_check

PKG = Path(__file__).resolve().parents[1] / "ogun"


def test_repo_respects_layers():
    assert boundary_check.check(PKG) == []


def _fake_pkg(tmp_path: Path, files: dict[str, str]) -> Path:
    root = tmp_path / "ogun"
    for rel, text in {"__init__.py": "", **files}.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return root


def _files(root):
    return {line.split(":")[0] for line in boundary_check.check(root)}


def test_core_imports_nothing_internal(tmp_path):
    root = _fake_pkg(tmp_path, {
        "core/__init__.py": "", "coding/__init__.py": "",
        "core/a.py": "from ogun.coding import loop\n",
        "core/b.py": "from ..coding.loop import CodingLoop\n",
        "core/c.py": "import ogun.reasoning.planner\n",
        "core/d.py": "from .. import ui\n",
        "core/e.py": "from ogun import cli\n",
        "core/ok.py": "from . import types\nfrom ogun.core import config\nimport json\n",
    })
    assert _files(root) == {f"ogun/core/{x}.py" for x in "abcde"}


@pytest.mark.parametrize("layer,imports,ok", [
    ("reasoning", "from ogun.core import llm_client", True),
    ("reasoning", "from ogun.coding import loop", False),
    ("reasoning", "from ..ui import app", False),
    ("coding", "from ogun.reasoning import planner", True),
    ("coding", "from ..core.workspace import Workspace", True),
    ("coding", "from ogun.ui.controller import Controller", False),
    ("coding", "from ogun import cli", False),
    ("coding", "import ogun.chat.bot", False),
    ("chat", "from ogun.coding.loop import CodingLoop", False),
    ("chat", "from ogun.reasoning import planner", True),
    ("ui", "from ogun.coding.loop import CodingLoop", True),
    ("ui", "from ogun.reasoning import planner", True),
    ("ui", "from ogun import cli", False),
])
def test_layer_matrix(tmp_path, layer, imports, ok):
    root = _fake_pkg(tmp_path, {f"{layer}/__init__.py": "", f"{layer}/m.py": imports + "\n"})
    assert (boundary_check.check(root) == []) is ok


def test_cli_may_import_every_layer(tmp_path):
    root = _fake_pkg(tmp_path, {"cli.py": "from ogun.ui import app\nfrom ogun.coding import loop\n"
                                          "from ogun.reasoning import x\nfrom ogun.core import y\n"})
    assert boundary_check.check(root) == []


def test_unregistered_layer_is_flagged(tmp_path):
    root = _fake_pkg(tmp_path, {"plugins_runtime/__init__.py": "", "plugins_runtime/x.py": "import json\n"})
    found = boundary_check.check(root)
    assert found and all("not registered" in f for f in found)
