"""MCP, plugin and skill support in ogun.core, plus the 4-tier boundary guard.

Everything runs on CPU against local mocks: a stdio JSON-RPC server script,
in-process HTTP/SSE servers, and temporary plugin and skill folders.
"""

from __future__ import annotations

import json
import queue
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from ogun.core import boundary_check
from ogun.core.mcp import MCPError, MCPRegistry, ServerSpec, result_text
from ogun.core.plugins import PluginRegistry, validate
from ogun.core.skills import SkillError, SkillRegistry, parse_frontmatter
from ogun.core.workspace import Workspace

ROOT = Path(__file__).resolve().parents[1]
MOCK = ROOT / "tests" / "fixtures" / "mock_mcp_server.py"


# =============================================================== MCP: stdio
def write_config(tmp_path: Path, servers: dict) -> Path:
    path = tmp_path / "ogun.mcp.json"
    path.write_text(json.dumps({"mcpServers": servers}), encoding="utf-8")
    return path


@pytest.fixture
def stdio_registry(tmp_path):
    marker = tmp_path / "spawned.txt"
    cfg = write_config(tmp_path, {
        "mock": {"command": sys.executable, "args": ["-u", str(MOCK)], "env": {"MOCK_MCP_MARKER": str(marker)},
                 "timeout": 10},
        "other": {"command": sys.executable, "args": [str(MOCK)]},
        "off": {"command": "does-not-exist", "disabled": True},
    })
    reg = MCPRegistry.from_config(cfg)
    yield reg, marker
    reg.shutdown_all()


def test_missing_config_gives_empty_registry(tmp_path):
    reg = MCPRegistry.from_config(tmp_path / "nope.json")
    assert reg.names == [] and reg.all_tools() == []


def test_config_parse_spawns_nothing(stdio_registry):
    reg, marker = stdio_registry
    time.sleep(0.2)
    assert reg.names == ["mock", "off", "other"] and reg.enabled() == ["mock", "other"]
    assert reg.started() == [] and not marker.exists()


def test_list_tools_starts_only_that_server_and_follows_pagination(stdio_registry):
    reg, marker = stdio_registry
    tools = reg.list_tools("mock")
    assert [t.name for t in tools] == ["echo", "add", "fail", "slow", "crash"]  # two pages joined
    assert tools[0].qualified_name == "mcp__mock__echo"
    assert reg.started() == ["mock"] and marker.exists()
    assert reg.client("mock").server_info["name"] == "mock"
    assert reg.list_tools("mock") is tools  # cached


def test_call_tools_and_errors(stdio_registry):
    reg, _ = stdio_registry
    assert result_text(reg.call("mock", "echo", {"text": "hi"})) == "hi"
    added = reg.call_qualified("mcp__mock__add", {"values": [1, 2, 3]})
    assert added["structuredContent"] == {"total": 6}
    failed = reg.call("mock", "fail")
    assert failed["isError"] is True and result_text(failed) == "boom"
    with pytest.raises(MCPError, match="Unknown tool"):
        reg.call("mock", "nope")
    with pytest.raises(MCPError, match="unknown MCP server"):
        reg.call("ghost", "echo")


def test_timeout_and_disabled(stdio_registry):
    reg, _ = stdio_registry
    with pytest.raises(MCPError, match="did not answer"):
        reg.client("mock").call_tool("slow", {"seconds": 1}, timeout=0.3)
    with pytest.raises(MCPError, match="disabled"):
        reg.list_tools("off")


def test_crash_reports_stderr(stdio_registry):
    reg, _ = stdio_registry
    with pytest.raises(MCPError) as err:
        reg.call("mock", "crash")
    assert "closed the connection" in str(err.value) and "crash requested" in str(err.value)


def test_shutdown_all_stops_processes(stdio_registry):
    reg, _ = stdio_registry
    reg.list_tools("mock")
    proc = reg.client("mock")._transport.proc
    reg.shutdown_all()
    assert proc.poll() is not None and reg.started() == []


def test_bad_server_specs_rejected(tmp_path):
    with pytest.raises(MCPError, match="need a 'command'"):
        ServerSpec.from_dict("x", {"transport": "stdio"})
    with pytest.raises(MCPError, match="unknown transport"):
        ServerSpec.from_dict("x", {"url": "http://h", "transport": "carrier-pigeon"})
    bad = tmp_path / "ogun.mcp.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(MCPError, match="invalid JSON"):
        MCPRegistry.from_config(bad)


def test_missing_executable_is_a_clear_error(tmp_path):
    reg = MCPRegistry.from_config(write_config(tmp_path, {"x": {"command": "ogun-no-such-binary-xyz"}}))
    with pytest.raises(MCPError, match="cannot start"):
        reg.list_tools("x")


# ====================================================== MCP: HTTP and legacy SSE
def _rpc_result(req: dict) -> dict:
    method = req["method"]
    if method == "initialize":
        result = {"protocolVersion": "2025-06-18", "capabilities": {}, "serverInfo": {"name": "http-mock"}}
    elif method == "tools/list":
        result = {"tools": [{"name": "ping", "description": "Ping", "inputSchema": {"type": "object"}}]}
    else:
        result = {"content": [{"type": "text", "text": f"pong:{req['params']['arguments'].get('n')}"}]}
    return {"jsonrpc": "2.0", "id": req["id"], "result": result}


@pytest.fixture
def http_server():
    seen: dict = {"sessions": [], "deleted": False}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen["sessions"].append(self.headers.get("Mcp-Session-Id"))
            if "id" not in req:
                self.send_response(202)
                self.end_headers()
                return
            body = json.dumps(_rpc_result(req))
            self.send_response(200)
            if req["method"] == "initialize":
                self.send_header("Mcp-Session-Id", "sess-1")
            if req["method"] == "tools/list":  # reply as an SSE stream
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                note = json.dumps({"jsonrpc": "2.0", "method": "notifications/progress", "params": {}})
                self.wfile.write(f"event: message\ndata: {note}\n\ndata: {body}\n\n".encode())
            else:
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body.encode())

        def do_DELETE(self):
            seen["deleted"] = self.headers.get("Mcp-Session-Id") == "sess-1"
            self.send_response(200)
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/mcp", seen
    srv.shutdown()


def test_streamable_http_transport(http_server):
    url, seen = http_server
    reg = MCPRegistry({"web": ServerSpec.from_dict("web", {"url": url})})
    assert reg.clients["web"].spec.transport == "http" and reg.started() == []
    assert [t.name for t in reg.list_tools("web")] == ["ping"]
    assert result_text(reg.call("web", "ping", {"n": 7})) == "pong:7"
    assert seen["sessions"][0] is None and seen["sessions"][-1] == "sess-1"  # session id echoed back
    reg.shutdown_all()
    assert seen["deleted"]


@pytest.fixture
def legacy_sse_server():
    outbox: queue.Queue = queue.Queue()
    stop = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b"event: endpoint\ndata: /messages?session=abc\n\n")
            self.wfile.flush()
            while not stop.is_set():
                try:
                    msg = outbox.get(timeout=0.05)
                except queue.Empty:
                    continue
                try:
                    self.wfile.write(f"event: message\ndata: {json.dumps(msg)}\n\n".encode())
                    self.wfile.flush()
                except OSError:
                    return

        def do_POST(self):
            assert self.path == "/messages?session=abc"
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(202)
            self.end_headers()
            if "id" in req:
                outbox.put(_rpc_result(req))

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/sse"
    stop.set()
    srv.shutdown()


def test_legacy_sse_transport(legacy_sse_server):
    reg = MCPRegistry({"old": ServerSpec.from_dict("old", {"url": legacy_sse_server, "transport": "sse",
                                                           "timeout": 0.5})})
    assert [t.name for t in reg.list_tools("old")] == ["ping"]
    time.sleep(0.8)  # idle longer than the timeout: the event stream must survive
    assert result_text(reg.call("old", "ping", {"n": 2})) == "pong:2"
    start = time.monotonic()
    reg.shutdown_all()
    assert time.monotonic() - start < 0.5  # close does not wait for a read timeout


# ==================================================================== plugins
PLUGIN_CODE = '''
from pathlib import Path
from ogun.core.plugins import PluginBase, ToolContext, ogun_tool

Path(__file__).with_name("imported.flag").write_text("yes")


@ogun_tool(description="Add two integers")
def add(a: int, b: int = 0) -> int:
    return a + b


@ogun_tool(name="read_head", description="First line of a project file")
def read_head(ctx: ToolContext, path: str) -> str:
    return ctx.read(path).splitlines()[0]


@ogun_tool(description="Always raises")
def explode() -> None:
    raise ValueError("kaboom")


@ogun_tool(description="Returns the wrong type", output_schema={"type": "string"})
def liar() -> int:
    return 3


class Greeter(PluginBase):
    def setup(self, ctx):
        self.greeting = ctx.settings.get("greeting", "hi")

    @ogun_tool(name="greet", input_schema={"type": "object", "properties": {"who": {"type": "string"}},
                                           "required": ["who"], "additionalProperties": False})
    def greet(self, who):
        return f"{self.greeting} {who}"
'''


@pytest.fixture
def plugin_env(tmp_path):
    root = tmp_path / "plugins"
    good = root / "toolbox"
    good.mkdir(parents=True)
    (good / "plugin.json").write_text(json.dumps({"name": "toolbox", "version": "1.2.0", "description": "test",
                                                  "settings": {"greeting": "hello"}}), encoding="utf-8")
    (good / "plugin.py").write_text(PLUGIN_CODE, encoding="utf-8")
    off = root / "sleeper"
    off.mkdir()
    (off / "plugin.json").write_text(json.dumps({"enabled": False}), encoding="utf-8")
    (off / "plugin.py").write_text("raise SystemExit('must never import')\n", encoding="utf-8")
    bad = root / "BadName"
    bad.mkdir()
    (bad / "plugin.json").write_text(json.dumps({"name": "Bad Name"}), encoding="utf-8")
    project = tmp_path / "project"
    project.mkdir()
    (project / "notes.txt").write_text("first line\nsecond\n", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("outside", encoding="utf-8")
    reg = PluginRegistry([root], Workspace(project))
    yield reg, good
    reg.shutdown_all()


def test_discovery_reads_manifests_without_importing(plugin_env):
    reg, folder = plugin_env
    assert reg.names == ["toolbox"] and "sleeper" in reg.manifests and not reg.manifests["sleeper"].enabled
    assert "BadName" in reg.errors
    assert reg.loaded() == [] and not (folder / "imported.flag").exists()
    assert "ogun_plugin_toolbox" not in sys.modules


def test_tools_load_lazily_with_schemas(plugin_env):
    reg, folder = plugin_env
    specs = {s.name: s for s in reg.tools("toolbox")}
    assert set(specs) == {"add", "read_head", "explode", "liar", "greet"}
    assert (folder / "imported.flag").exists() and reg.loaded() == ["toolbox"]
    assert specs["add"].input_schema == {"type": "object", "required": ["a"],
                                         "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}}
    assert "ctx" not in specs["read_head"].input_schema["properties"]


def test_calls_are_validated_and_wrapped(plugin_env):
    reg, _ = plugin_env
    assert reg.call("toolbox", "add", {"a": 2, "b": 3}).output == 5
    assert "a: required" in reg.call("toolbox", "add", {"b": 1}).error
    assert "expected integer" in reg.call("toolbox", "add", {"a": "2"}).error
    assert "expected integer" in reg.call("toolbox", "add", {"a": True}).error  # bool is not an int here
    boom = reg.call("toolbox", "explode")
    assert not boom.ok and boom.error.startswith("ValueError: kaboom (plugin.py:")
    assert "invalid output" in reg.call("toolbox", "liar").error
    assert reg.call("toolbox", "greet", {"who": "Ogun"}).output == "hello Ogun"  # settings reach setup()
    assert "unexpected property" in reg.call("toolbox", "greet", {"who": "x", "extra": 1}).error
    assert reg.call_qualified("plugin__toolbox__add", {"a": 1}).to_text() == "1"
    assert "no tool" in reg.call("toolbox", "nope").error
    assert "unknown or disabled" in reg.call("sleeper", "x").error


def test_workspace_bounds_apply_to_plugins(plugin_env):
    reg, _ = plugin_env
    assert reg.call("toolbox", "read_head", {"path": "notes.txt"}).output == "first line"
    escaped = reg.call("toolbox", "read_head", {"path": "../secret.txt"})
    assert not escaped.ok and "escapes workspace" in escaped.error


def test_example_plugin_in_repo(tmp_path):
    (tmp_path / "a.txt").write_text("one two\nthree\n", encoding="utf-8")
    reg = PluginRegistry([ROOT / "plugins"], Workspace(tmp_path))
    try:
        out = reg.call("word_count", "count_words", {"path": "a.txt"})
        assert out.ok and out.output["words"] == 3 and out.output["lines"] == 2
    finally:
        reg.shutdown_all()


def test_validate_subset():
    schema = {"type": "object", "properties": {"tags": {"type": "array", "items": {"type": "string"}},
                                                "mode": {"enum": ["a", "b"]}}}
    assert validate({"tags": ["x"], "mode": "a"}, schema) == []
    assert validate({"tags": ["x", 1], "mode": "c"}, schema) == ["input.tags[1]: expected string, got int",
                                                                 "input.mode: must be one of ['a', 'b']"]


# ===================================================================== skills
SKILL_MD = """---
name: perf-tune
description: Speed up slow code paths
triggers: [slow, optimize, "hot path"]
allowed_tools: [repo_map, run_tests]
---

# Perf tuning
Measure first.
"""


@pytest.fixture
def skills_root(tmp_path):
    root = tmp_path / "skills"
    (root / "perf-tune").mkdir(parents=True)
    (root / "perf-tune" / "SKILL.md").write_text(SKILL_MD, encoding="utf-8")
    (root / "perf-tune" / "notes" ).mkdir()
    (root / "perf-tune" / "notes" / "profiling.md").write_text("use cProfile", encoding="utf-8")
    # A body that cannot be decoded proves discovery never reads past the frontmatter.
    lazy = root / "lazy"
    lazy.mkdir()
    (lazy / "SKILL.md").write_bytes(b"---\nname: lazy\ndescription: Header only\ntriggers: lazy\n---\n"
                                    + b"x" * 70_000 + b"\n\xff\xfe broken body\n")
    (root / "nodesc").mkdir()
    (root / "nodesc" / "SKILL.md").write_text("---\nname: nodesc\n---\nbody\n", encoding="utf-8")
    (root / "nofront").mkdir()
    (root / "nofront" / "SKILL.md").write_text("# no frontmatter\n", encoding="utf-8")
    return root


def test_index_holds_headers_only(skills_root):
    reg = SkillRegistry([skills_root])
    assert reg.names == ["lazy", "perf-tune"]
    assert set(reg.errors) == {"nodesc", "nofront"}
    h = reg.headers["perf-tune"]
    assert h.triggers == ("slow", "optimize", "hot path") and h.allowed_tools == ("repo_map", "run_tests")
    assert reg.headers["lazy"].triggers == ("lazy",)
    assert not reg.is_loaded("perf-tune") and not reg.is_loaded("lazy")
    assert reg.catalog() == "- lazy: Header only\n- perf-tune: Speed up slow code paths"
    with pytest.raises(UnicodeDecodeError):
        reg.load("lazy")  # only now is the body read


def test_load_body_and_supplementary_files(skills_root):
    reg = SkillRegistry([skills_root])
    skill = reg.load("perf-tune")
    assert skill.body.startswith("# Perf tuning") and "name:" not in skill.body
    assert skill.files == ["notes/profiling.md"]
    assert skill.read_file("notes/profiling.md") == "use cProfile"
    with pytest.raises(SkillError):
        skill.read_file("../lazy/SKILL.md")
    block = skill.prompt_block()
    assert block.startswith("## Skill: perf-tune") and "Allowed tools: repo_map, run_tests" in block


def test_intent_matching_and_slash_invoke(skills_root):
    reg = SkillRegistry([skills_root])
    top = reg.match("this hot path is slow, please optimize")
    assert top[0].header.name == "perf-tune" and top[0].score == 4.0
    assert reg.match("add a docstring") == []
    assert reg.match("SLOWLY") == []  # whole words only
    skills, task = reg.resolve("/skill perf-tune make parse() faster")
    assert [s.name for s in skills] == ["perf-tune"] and task == "make parse() faster"
    assert reg.resolve("nothing relevant") == ([], "nothing relevant")
    with pytest.raises(SkillError, match="unknown skill"):
        reg.resolve("/skill ghost do it")


def test_frontmatter_fallback_without_pyyaml(monkeypatch):
    monkeypatch.setitem(sys.modules, "yaml", None)  # makes "import yaml" raise ImportError
    meta = parse_frontmatter('name: x\ndescription: "A: b"\ntriggers: [a, "b c"]\nallowed_tools:\n  - one\n'
                             "  - two\nnotes: |\n  line 1\n  line 2\nflag: true\n")
    assert meta == {"name": "x", "description": "A: b", "triggers": ["a", "b c"], "allowed_tools": ["one", "two"],
                    "notes": "line 1\nline 2", "flag": True}


def test_starter_skill_and_clean_system_prompt():
    from ogun.coding.prompts import SYSTEM_PROMPT

    reg = SkillRegistry([ROOT / "skills"])
    assert "refactor-safe" in reg.names
    assert reg.match("please refactor and clean up utils.py")[0].header.name == "refactor-safe"
    skill = reg.load("refactor-safe")
    assert "checklist.md" in skill.files and "Find every caller" in skill.body
    # Extensions never leak into the cached static prefix.
    for word in ("Skill:", "refactor-safe", "mcp__", "plugin__"):
        assert word not in SYSTEM_PROMPT


# ============================================================ boundary guard
def test_core_has_no_internal_imports_and_repo_is_clean():
    assert boundary_check.check(ROOT / "ogun") == []
    for f in (ROOT / "ogun" / "core").glob("*.py"):
        for _, mod in boundary_check.imported_modules(ROOT / "ogun", f):
            assert boundary_check._target_layer(mod) in (None, "core"), (f.name, mod)


def test_extensions_import_lazily():
    import subprocess

    code = ("import sys; import ogun.core.mcp, ogun.core.plugins, ogun.core.skills; "
            "print(sorted(m for m in ('yaml', 'ogun.coding', 'ogun.ui', 'tkinter') if m in sys.modules))")
    res = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=False)
    assert res.stdout.strip() == "[]", res.stderr
