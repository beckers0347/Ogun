"""Replays of what qwen2.5-coder:14b actually produced for "Can you connect to Unreal MCP".

The model wrapped SEARCH text in ``` fences, copied the ``NN | `` line numbers from the repair
prompt, and once used the example path from the instructions. The request itself was not a
coding task at all, and must be answered by connecting to the configured MCP server.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from ogun.coding.extensions_bridge import ExtensionBridge, mcp_request
from ogun.coding.loop import CodingLoop, LoopConfig
from ogun.core.edits import Patcher, clean_section, parse_blocks
from ogun.core.mcp import MCPRegistry, ServerSpec
from ogun.core.workspace import Workspace

MOCK_SERVER = Path(__file__).parent / "fixtures" / "mock_mcp_server.py"

WORKSPACE_PY = '''import re


class WorkspaceError(ValueError):
    """Raised for paths outside the workspace."""


class Workspace:
    def search(self, pattern: str, max_hits: int = 200) -> list:
        pass

    def connect_to_unreal_mcp(self, connection_string: str) -> bool:
        return True
'''

# Verbatim shape of the model's third and fourth attempts.
FENCED = '''ogun/core/workspace.py
<<<<<<< SEARCH
```python
    def search(self, pattern: str, max_hits: int = 200) -> list:
        pass
```
=======
```python
    def search(self, pattern: str, max_hits: int = 200) -> list:
        return [pattern][:max_hits]
```
>>>>>>> REPLACE
'''

NUMBERED = '''### ogun/core/workspace.py
<<<<<<< SEARCH
```python
     9 |     def search(self, pattern: str, max_hits: int = 200) -> list:
    10 |         pass
```
=======
```python
     9 |     def search(self, pattern: str, max_hits: int = 200) -> list:
    10 |         rx = re.compile(pattern)
    11 |
    12 |         return [rx.pattern][:max_hits]
```
>>>>>>> REPLACE
'''

EXAMPLE_PATH = '''path/to/file.py
<<<<<<< SEARCH
    def search(self, pattern: str, max_hits: int = 200) -> list:
=======
    def search(self, pattern: str, max_hits: int = 100) -> list:
>>>>>>> REPLACE
'''


@pytest.fixture
def ws(tmp_path):
    (tmp_path / "ogun" / "core").mkdir(parents=True)
    (tmp_path / "ogun" / "core" / "workspace.py").write_text(WORKSPACE_PY, encoding="utf-8")
    return Workspace(tmp_path)


def text(ws):
    return ws.read("ogun/core/workspace.py")


# ---------------------------------------------------------------- edit parsing
def test_fenced_search_and_replace_apply(ws):
    res = Patcher(ws).apply_text(FENCED)
    assert res.ok, res.error
    assert "        return [pattern][:max_hits]\n" in text(ws) and "```" not in text(ws)


def test_line_numbered_search_and_replace_apply(ws):
    res = Patcher(ws).apply_text(NUMBERED)
    assert res.ok, res.error
    body = text(ws)
    assert "        rx = re.compile(pattern)\n\n        return [rx.pattern][:max_hits]\n" in body
    assert " | " not in body and "```" not in body


def test_example_path_is_refused_with_a_clear_message(ws):
    res = Patcher(ws).apply_text(EXAMPLE_PATH)
    assert not res.ok and "example path" in res.error
    assert text(ws) == WORKSPACE_PY


def test_editing_a_missing_file_says_how_to_create_one(ws):
    res = Patcher(ws).apply_text("ogun/core/nope.py\n<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE\n")
    assert not res.ok and "does not exist" in res.error and "empty SEARCH" in res.error


def test_fences_inside_markdown_are_kept_when_they_match_exactly(tmp_path):
    ws = Workspace(tmp_path)
    doc = "# Notes\n```python\nprint(1)\n```\n"
    ws.write("README.md", doc)
    edit = "README.md\n<<<<<<< SEARCH\n```python\nprint(1)\n```\n=======\n```python\nprint(2)\n```\n>>>>>>> REPLACE\n"
    assert Patcher(ws).apply_text(edit).ok
    assert ws.read("README.md") == "# Notes\n```python\nprint(2)\n```\n"


def test_new_file_from_a_fenced_empty_search(tmp_path):
    ws = Workspace(tmp_path)
    edit = "pkg/util.py\n<<<<<<< SEARCH\n```\n```\n=======\n```python\ndef f():\n    return 1\n```\n>>>>>>> REPLACE\n"
    assert Patcher(ws).apply_text(edit).ok
    assert ws.read("pkg/util.py") == "def f():\n    return 1\n"


def test_clean_section_only_strips_numbers_when_every_line_has_them():
    assert clean_section("  1 | a\n  2 | b\n") == "a\nb\n"
    assert clean_section("x = a | b\ny = 2\n") == "x = a | b\ny = 2\n"
    assert parse_blocks(NUMBERED)[0].path == "ogun/core/workspace.py"


# ------------------------------------------------------------- MCP requests
@pytest.mark.parametrize("task, expected", [
    ("Can you connect to Unreal MCP", "unreal"),
    ("connect to the blender mcp server please", "blender"),
    ("is the unreal MCP connected?", ""),
    ("which MCP tools are available", ""),
    ("Add a function that connects to the MCP server in client.py", None),
    ("write a client that connects to an MCP endpoint", None),
    ("fix the failing test", None),
])
def test_mcp_request_detection(task, expected):
    assert mcp_request(task) == expected


class NoModel:
    def chat(self, *a, **k):
        raise AssertionError("an MCP connection request must not call the coding model")

    def stream(self, *a, **k):
        raise AssertionError("an MCP connection request must not call the coding model")


def run(ws, bridge, task="Can you connect to Unreal MCP"):
    events = []
    loop = CodingLoop(NoModel(), ws, LoopConfig(stream=False), on_event=events.append, extensions=bridge)
    try:
        return loop.run(task), events
    finally:
        if bridge is not None:
            bridge.shutdown()


def test_unconfigured_unreal_mcp_explains_setup_and_changes_nothing(ws, tmp_path):
    bridge = ExtensionBridge.from_root(tmp_path, ws)
    out, events = run(ws, bridge)
    assert not out.success and out.attempts == 0 and out.files_changed == []
    assert "No MCP servers are configured" in out.final_response and "ogun.mcp.json" in out.final_response
    assert text(ws) == WORKSPACE_PY
    assert [e.step.value for e in events][-1] == "completed"


def mock_registry(name, **extra):
    spec = ServerSpec(name=name, command=sys.executable, args=(str(MOCK_SERVER),), timeout=10, **extra)
    return MCPRegistry({name: spec})


def test_configured_unreal_mcp_connects_and_lists_tools(ws):
    bridge = ExtensionBridge(mcp=mock_registry("unreal-editor"))
    out, _ = run(ws, bridge)
    assert out.success and out.attempts == 0, out.final_response
    assert "unreal-editor: connected" in out.final_response and "echo" in out.final_response
    assert text(ws) == WORKSPACE_PY


def test_unreachable_server_reports_the_failure(ws, tmp_path):
    (tmp_path / "ogun.mcp.json").write_text(json.dumps({"mcpServers": {"unreal": {"url": "http://127.0.0.1:9/mcp",
                                                                                   "timeout": 2}}}))
    bridge = ExtensionBridge.from_root(tmp_path, ws)
    out, _ = run(ws, bridge)
    assert not out.success and "unreal: could not connect" in out.final_response
    assert "Is the application that hosts it running?" in out.final_response


def test_no_matching_server_lists_what_is_configured(ws):
    out, _ = run(ws, ExtensionBridge(mcp=mock_registry("blender")))
    assert not out.success and "No configured MCP server matches 'unreal'" in out.final_response
    assert "Configured: blender" in out.final_response


def test_extensions_off(ws):
    out, _ = run(ws, None)
    assert not out.success and "--no-extensions" in out.final_response
