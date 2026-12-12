"""Toolsmith: Ogun writes its own tools; nothing is written or run without explicit approval."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from ogun import cli
from ogun.coding.events import Step
from ogun.coding.extensions_bridge import ExtensionBridge
from ogun.coding.loop import CodingLoop, LoopConfig
from ogun.core.plugins import PluginRegistry
from ogun.core.workspace import Workspace
from ogun.reasoning.self_evolve import CheckResult, UpgradeRejected, UpgradeStale
from ogun.reasoning.toolsmith import ToolNeed, ToolSmith, scan_risks
from ogun.ui.controller import Controller, UpgradeState

PLUGIN_JSON = '{"name": "line_stats", "version": "0.1.0", "description": "Line statistics", "entry": "plugin.py"}'
PLUGIN_PY = '''from ogun.core.plugins import ToolContext, ogun_tool


@ogun_tool(description="Count blank and non-blank lines in a project file")
def line_stats(ctx: ToolContext, path: str) -> dict:
    lines = ctx.read(path).splitlines()
    blank = sum(1 for line in lines if not line.strip())
    return {"lines": len(lines), "blank": blank, "code": len(lines) - blank}
'''
TEST_PY = '''from pathlib import Path

from ogun.core.plugins import PluginRegistry
from ogun.core.workspace import Workspace

HERE = Path(__file__).resolve().parent


def test_line_stats(tmp_path):
    (tmp_path / "a.txt").write_text("x\\n\\ny\\n")
    result = PluginRegistry([HERE.parent], Workspace(tmp_path)).call("line_stats", "line_stats", {"path": "a.txt"})
    assert result.ok, result.error
    assert result.output == {"lines": 3, "blank": 1, "code": 2}


def test_empty_file(tmp_path):
    (tmp_path / "e.txt").write_text("")
    result = PluginRegistry([HERE.parent], Workspace(tmp_path)).call("line_stats", "line_stats", {"path": "e.txt"})
    assert result.output == {"lines": 0, "blank": 0, "code": 0}
'''


def block(path: str, body: str, fenced: bool = False) -> str:
    if fenced:
        body = f"```python\n{body}```\n"
    return f"{path}\n<<<<<<< SEARCH\n=======\n{body}>>>>>>> REPLACE\n"


def reply(name="line_stats", plugin=PLUGIN_PY, test=TEST_PY, extra=""):
    return (block(f"plugins/{name}/plugin.json", PLUGIN_JSON + "\n") + "\n"
            + block(f"plugins/{name}/plugin.py", plugin, fenced=True) + "\n"
            + block(f"plugins/{name}/test_plugin.py", test) + extra)


class FakeLLM:
    def __init__(self, text):
        self.text, self.calls = text, []

    def chat(self, messages, temperature=0.2):
        self.calls.append(messages)
        return self.text


NEED = ToolNeed("line_stats", "count blank and non-blank lines in a file", {"path": "project file"}, "counts")


def outcomes(root):
    path = root / ".ogun" / "toolsmith_log.jsonl"
    return [json.loads(x)["outcome"] for x in path.read_text().splitlines()] if path.exists() else []


def passing(_proposal):
    return [CheckResult("ruff", True), CheckResult("load", True), CheckResult("tests", True)]


# ------------------------------------------------------------------- needs
def test_tool_requests_are_parsed_from_model_replies():
    text = ('<tool_request>{"name": "csv_columns", "purpose": "list CSV headers", "inputs": {"path": "file"}}'
            '</tool_request> and <tool_request>{"name": "Bad Name!", "purpose": "Read PNG image size"}</tool_request>'
            '<tool_request>{not json}</tool_request><tool_request>{"name": "x"}</tool_request>')
    needs = ToolNeed.parse_all(text)
    assert [n.name for n in needs] == ["csv_columns", "bad_name"]
    assert needs[0].inputs == {"path": "file"} and needs[1].purpose == "Read PNG image size"
    assert ToolNeed.from_description("A tool that counts the TODO comments in a file").name == "counts_todo_comments"


# ----------------------------------------------------------------- propose
def test_proposal_is_checked_but_nothing_is_written(tmp_path):
    smith = ToolSmith(tmp_path, FakeLLM(reply()))
    p = smith.propose_tool(NEED)
    assert p.valid, p.problems
    assert p.tools == ["line_stats"] and p.risks == [] and p.target == "plugins/line_stats"
    assert "+def line_stats(ctx: ToolContext, path: str) -> dict:" in smith.preview_diff(p)
    assert not (tmp_path / "plugins").exists() and outcomes(tmp_path) == []
    system = smith.llm.calls[0][0].content
    assert "@ogun_tool" in system and "test_plugin.py" in system


@pytest.mark.parametrize("text, problem", [
    (reply().replace("plugins/line_stats/test_plugin.py", "plugins/other/test_plugin.py"), "outside plugins/line_stats"),
    (reply(test=""), "has no tests"),
    (reply(plugin="def broken(:\n"), "plugin.py line 1"),
    (reply(plugin="def helper():\n    return 1\n"), "no @ogun_tool"),
    ("Sure, here is the idea.", "no files"),
    (block("plugins/line_stats/plugin.json", PLUGIN_JSON + "\n"), "missing plugins/line_stats/plugin.py"),
])
def test_static_problems_block_the_proposal(tmp_path, text, problem):
    p = ToolSmith(tmp_path, FakeLLM(text)).propose_tool(NEED)
    assert not p.valid and any(problem in x for x in p.problems), p.problems


def test_an_installed_tool_is_never_overwritten(tmp_path):
    (tmp_path / "plugins" / "line_stats").mkdir(parents=True)
    p = ToolSmith(tmp_path, FakeLLM(reply())).propose_tool(NEED)
    assert not p.valid and "already exists" in p.problems[0]


def test_risky_code_is_reported_not_hidden():
    risky = "import subprocess\nimport os\n\ndef f(p):\n    os.remove(p)\n    subprocess.run(['x'])\n"
    risks = scan_risks(risky)
    assert any("subprocess" in r for r in risks) and any("remove()" in r for r in risks)


def test_without_a_model_nothing_is_proposed(tmp_path):
    p = ToolSmith(tmp_path, None).propose_tool(NEED)
    assert not p.valid and "model is needed" in p.problems[0]


# ----------------------------------------------------------------- install
@pytest.mark.parametrize("approval", [False, None, "yes", 1, "True"])
def test_install_requires_literal_true(tmp_path, approval):
    smith = ToolSmith(tmp_path, FakeLLM(reply()))
    p = smith.propose_tool(NEED)
    with pytest.raises(UpgradeRejected):
        smith.install_tool(p, user_approved=approval, verify_fn=passing)
    assert not (tmp_path / "plugins").exists() and outcomes(tmp_path) == ["refused"]


def test_approved_tool_is_installed_tested_and_usable(tmp_path):
    """Real checks: ruff, a load check and the tool's own tests in a fresh Python process."""
    smith = ToolSmith(tmp_path, FakeLLM(reply()))
    p = smith.propose_tool(NEED)
    result = smith.install_tool(p, user_approved=True)
    assert result.applied, [(c.name, c.output) for c in result.checks]
    assert [c.name for c in result.checks] == ["ruff", "load", "tests"]
    assert (tmp_path / "plugins" / "line_stats" / "plugin.py").read_text().startswith("from ogun.core.plugins")
    (tmp_path / "f.py").write_text("a\n\nb\n")
    reg = PluginRegistry([tmp_path / "plugins"], Workspace(tmp_path))
    assert reg.call("line_stats", "line_stats", {"path": "f.py"}).output == {"lines": 3, "blank": 1, "code": 2}
    assert outcomes(tmp_path) == ["installed"]


def test_a_tool_whose_tests_fail_is_removed(tmp_path):
    wrong = TEST_PY.replace('"blank": 1, "code": 2', '"blank": 0, "code": 3')
    smith = ToolSmith(tmp_path, FakeLLM(reply(test=wrong)))
    result = smith.install_tool(smith.propose_tool(NEED), user_approved=True)
    assert not result.applied and result.rolled_back and "tests" in result.message
    assert not (tmp_path / "plugins" / "line_stats").exists() and outcomes(tmp_path) == ["rolled_back"]


def test_a_crashing_check_still_removes_the_tool(tmp_path):
    smith = ToolSmith(tmp_path, FakeLLM(reply()))

    def boom(_p):
        raise RuntimeError("checker died")

    result = smith.install_tool(smith.propose_tool(NEED), user_approved=True, verify_fn=boom)
    assert result.rolled_back and not (tmp_path / "plugins" / "line_stats").exists()


def test_stale_proposal_is_refused(tmp_path):
    smith = ToolSmith(tmp_path, FakeLLM(reply()))
    p = smith.propose_tool(NEED)
    (tmp_path / "plugins" / "line_stats").mkdir(parents=True)
    with pytest.raises(UpgradeStale):
        smith.install_tool(p, user_approved=True, verify_fn=passing)
    assert outcomes(tmp_path) == ["stale"]


# -------------------------------------------------------------------- loop
class LoopLLM:
    def __init__(self):
        self.messages = []

    def chat(self, messages, temperature=0.2):
        self.messages.append(messages)
        return ('<tool_request>{"name": "png_size", "purpose": "read PNG image dimensions", '
                '"inputs": {"path": "image file"}}</tool_request>\n'
                "notes.txt\n<<<<<<< SEARCH\n=======\nimage sizes go here\n>>>>>>> REPLACE\n")


def test_loop_records_tool_requests_and_keeps_working(tmp_path):
    events, llm = [], LoopLLM()
    loop = CodingLoop(llm, Workspace(tmp_path), LoopConfig(stream=False, mode="single"), on_event=events.append,
                      extensions=ExtensionBridge())
    out = loop.run("create notes.txt describing the image sizes")
    assert out.success and (tmp_path / "notes.txt").exists()
    assert [n.name for n in loop.report.tool_requests] == ["png_size"]
    req = [e for e in events if e.step is Step.TOOL_REQUEST]
    assert len(req) == 1 and req[0].data["need"]["purpose"] == "read PNG image dimensions"
    system, user = llm.messages[0][0].content, llm.messages[0][1].content
    assert "tool_request" not in system and "tool_request" in user  # dynamic tail, cache-safe prefix


def test_loop_without_extensions_ignores_tool_requests(tmp_path):
    loop = CodingLoop(LoopLLM(), Workspace(tmp_path), LoopConfig(stream=False, mode="single"))
    loop.run("create notes.txt")
    assert loop.report.tool_requests == []


# -------------------------------------------------------------- controller
def pump(ctl, until, timeout=60.0):
    msgs, end = [], time.monotonic() + timeout
    while time.monotonic() < end:
        msgs.extend(ctl.drain())
        if any(m.kind == until for m in msgs):
            return msgs
        time.sleep(0.01)
    raise AssertionError(f"no '{until}'; got {[m.kind for m in msgs]}")


def smith_factory(root, text):
    class Smith(ToolSmith):
        def default_verify(self, proposal):
            return passing(proposal)

    return lambda model: Smith(root, FakeLLM(text))


def test_controller_builds_a_tool_only_after_approval(tmp_path):
    ctl = Controller(ext_root=tmp_path, toolsmith_factory=smith_factory(tmp_path, reply()))
    assert ctl.propose_tool(NEED)
    pending = pump(ctl, "proposal")[-1].payload
    assert pending.kind == "tool" and ctl.upgrade_state is UpgradeState.AWAITING
    assert not (tmp_path / "plugins").exists()
    assert ctl.approve_upgrade()
    result = pump(ctl, "upgrade_result")[-1].payload
    assert result.applied and (tmp_path / "plugins" / "line_stats" / "plugin.py").exists()


def test_controller_reject_installs_nothing(tmp_path):
    ctl = Controller(ext_root=tmp_path, toolsmith_factory=smith_factory(tmp_path, reply()))
    ctl.propose_tool(NEED)
    pump(ctl, "proposal")
    ctl.reject_upgrade()
    pump(ctl, "upgrade_rejected")
    assert not (tmp_path / "plugins").exists() and outcomes(tmp_path) == ["refused"]


def test_controller_collects_tool_requests_from_a_run(tmp_path):
    def factory(req, sink, cancel):
        return CodingLoop(LoopLLM(), Workspace(req.repo), LoopConfig(stream=False, mode="single"),
                          on_event=sink, cancel=cancel, extensions=ExtensionBridge())

    from ogun.ui.controller import RunRequest

    ctl = Controller(factory, ext_root=tmp_path)
    ctl.start(RunRequest("create notes.txt", str(tmp_path)))
    pump(ctl, "done")
    assert [n.name for n in ctl.tool_requests] == ["png_size"]
    ctl.start(RunRequest("create notes.txt again", str(tmp_path)))
    assert ctl.tool_requests == []
    pump(ctl, "done")


# --------------------------------------------------------------------- CLI
def run_cli(monkeypatch, root, answer, text=None):
    monkeypatch.setattr(cli, "_evolution_llm", lambda cfg, args: FakeLLM(text or reply()))
    monkeypatch.setattr(ToolSmith, "default_verify", lambda self, p: passing(p))
    monkeypatch.setattr("builtins.input", lambda prompt: answer)
    monkeypatch.setattr(ToolNeed, "from_description", classmethod(lambda cls, t: NEED))
    return cli.main(["--ogun-root", str(root), "--build-tool", "count blank and non-blank lines in a file"])


def test_cli_build_tool_declined(tmp_path, monkeypatch, capsys):
    assert run_cli(monkeypatch, tmp_path, "n") == 0
    out = capsys.readouterr().out
    assert "+def line_stats" in out and "Rejected. Nothing was installed." in out
    assert not (tmp_path / "plugins").exists()


def test_cli_build_tool_accepted(tmp_path, monkeypatch, capsys):
    assert run_cli(monkeypatch, tmp_path, "y") == 0
    assert "Installed: plugins/line_stats" in capsys.readouterr().out
    assert Path(tmp_path / "plugins" / "line_stats" / "test_plugin.py").exists()


def test_cli_build_tool_invalid_proposal(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda p: pytest.fail("must not ask"))
    monkeypatch.setattr(cli, "_evolution_llm", lambda cfg, args: FakeLLM("no files here"))
    assert cli.main(["--ogun-root", str(tmp_path), "--build-tool", "anything"]) == 1
    assert "Nothing to install." in capsys.readouterr().out
