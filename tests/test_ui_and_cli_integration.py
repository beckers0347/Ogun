"""GUI controller + CLI wired to reasoning, milestones, extensions and self-evolution.

No window is opened, no real model is called, and user input is scripted.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from ogun import cli
from ogun.coding.events import LoopEvent, Step
from ogun.coding.loop import CodingLoop, LoopConfig
from ogun.core import boundary_check
from ogun.core.hardware import build_profile
from ogun.core.llm_client import LLMError
from ogun.core.types import CodingOutcome
from ogun.core.workspace import Workspace
from ogun.reasoning.self_evolve import CheckResult, SelfEvolutionEngine
from ogun.ui.controller import (
    Controller,
    MilestoneStatus,
    PendingUpgrade,
    RunRequest,
    State,
    UiMessage,
    UpgradeState,
)

ROOT = Path(__file__).resolve().parents[1]
EDIT = ("ogun/reasoning/heur.py\n<<<<<<< SEARCH\n    return 1\n=======\n    return 2\n>>>>>>> REPLACE\n")


# ==================================================================== fixtures
@pytest.fixture
def ogun_home(tmp_path):
    """A minimal Ogun install: reasoning code, one skill, one plugin, two MCP servers, failure logs."""
    root = tmp_path / "ogun_home"
    (root / "ogun" / "reasoning").mkdir(parents=True)
    (root / "ogun" / "reasoning" / "heur.py").write_text("def retries():\n    return 1\n", encoding="utf-8")
    skill = root / "skills" / "refactor-safe"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: refactor-safe\ndescription: Safe refactors\ntriggers: [refactor]\n"
                                    "---\nKeep behavior.\n", encoding="utf-8")
    plug = root / "plugins" / "word_count"
    plug.mkdir(parents=True)
    (plug / "plugin.json").write_text(json.dumps({"name": "word_count", "version": "1.2.0",
                                                  "description": "Count words"}), encoding="utf-8")
    (plug / "plugin.py").write_text("raise RuntimeError('must not be imported by a listing')\n", encoding="utf-8")
    (root / "ogun.mcp.json").write_text(json.dumps({"mcpServers": {
        "blender": {"command": "definitely-not-a-real-binary"},
        "docs": {"url": "http://127.0.0.1:9/mcp", "disabled": True}}}), encoding="utf-8")
    data = root / "training" / "data"
    data.mkdir(parents=True)
    rows = [{"failure": "Patch could not be applied:\nSEARCH text not found"}] * 2
    (data / "dpo_pairs.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return root


class ProposingLLM:
    def __init__(self, edit=EDIT):
        self.edit = edit
        self.calls = 0

    def chat(self, messages, temperature=0.2):
        self.calls += 1
        return json.dumps({"target": "ogun/reasoning/heur.py", "rationale": "patch mismatches dominate",
                           "expected_benefit": "one more retry", "edit": self.edit})


class OfflineLLM:
    def chat(self, messages, temperature=0.2):
        raise LLMError("cannot reach Ollama")


def engine_factory(root, llm, verify_ok=True):
    class Engine(SelfEvolutionEngine):
        def default_verify(self):
            return [CheckResult("pytest", verify_ok, "" if verify_ok else "1 failed"),
                    CheckResult("ruff", True), CheckResult("boundary_check", True)]

    return lambda model: Engine(root, llm=llm)


def pump(ctl, until, timeout=10.0):
    """Drain like root.after() would until a message kind arrives."""
    msgs = []
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        msgs.extend(ctl.drain())
        if any(m.kind == until for m in msgs):
            return msgs
        time.sleep(0.01)
    raise AssertionError(f"no '{until}' message; got {[m.kind for m in msgs]}")


def heur(root):
    return (root / "ogun" / "reasoning" / "heur.py").read_text(encoding="utf-8")


def log_outcomes(root):
    path = root / ".ogun" / "evolution_log.jsonl"
    return [json.loads(x)["outcome"] for x in path.read_text().splitlines()] if path.exists() else []


# ===================================================================== roadmap
SPEC = {"milestones": [{"title": "Shapes"}, {"title": "Scaling"}, {"title": "Report"}]}


def milestone_events():
    return [
        LoopEvent(Step.INTERPRETING, "3 milestones", 0, None, {"complexity": "multi_milestone", "spec": SPEC}),
        LoopEvent(Step.RESEARCHING, "stack", 0, None, {"brief": "- shapes: stdlib (stdlib)", "notes": ["n1"]}),
        LoopEvent(Step.MILESTONE_START, "milestone 1/3: Shapes", 0, None, {"index": 1, "total": 3}),
        LoopEvent(Step.PLANNING, "plan", 0, None, {"plan": {"target_files": ["shapes.py"],
                                                            "edge_cases": ["Negative side"], "steps": ["Create"]}}),
        LoopEvent(Step.MILESTONE_DONE, "done", 1, True, {"index": 1, "files": ["shapes.py"]}),
        LoopEvent(Step.MILESTONE_START, "milestone 2/3: Scaling", 0, None, {"index": 2, "total": 3}),
        LoopEvent(Step.REPAIRING, "M2 repair turn 2/3", 2),
        LoopEvent(Step.CRITIQUING, "blocked: 1 problem(s)", 2, False, {"report": "BLOCKER stub: TODO"}),
        LoopEvent(Step.SKILL, "using skill refactor-safe", 0, True, {"name": "refactor-safe"}),
        LoopEvent(Step.TOKEN, "ignored", 1, None, {"text": "x"}),
    ]


def test_controller_tracks_milestone_progress_from_events():
    ctl = Controller(ext_root=ROOT)
    for ev in milestone_events():
        ctl.queue.put(UiMessage("event", ev))
    ctl.drain()
    rm = ctl.roadmap
    assert [i.status for i in rm.items] == [MilestoneStatus.VERIFIED, MilestoneStatus.ACTIVE, MilestoneStatus.PENDING]
    assert rm.items[0].attempts == 1 and rm.items[0].files == ["shapes.py"]
    assert rm.stack.startswith("- shapes") and rm.repairs == 1 and rm.critic_ok is False
    assert rm.targets == [] and rm.skills == ["refactor-safe"]  # plan reset when milestone 2 started
    text = "".join(t for t, _ in rm.lines())
    assert "[x] 1. Shapes" in text and "[>] 2. Scaling" in text and "[ ] 3. Report" in text
    assert "critic: blocked" in text and "BLOCKER stub: TODO" in text and "skill: refactor-safe" in text

    ctl.queue.put(UiMessage("event", LoopEvent(Step.MILESTONE_DONE, "failed", 3, False, {"index": 2})))
    ctl.queue.put(UiMessage("event", LoopEvent(Step.COMPLETED, "stopped at milestone 2/3", 4, False)))
    ctl.drain()
    assert [i.status for i in rm.items][:2] == [MilestoneStatus.VERIFIED, MilestoneStatus.FAILED]
    assert ("[!] 2. Scaling  (3 attempt(s))\n" in "".join(t for t, _ in rm.lines()))


def test_single_step_roadmap_and_new_run_resets_it():
    ctl = Controller(ext_root=ROOT)
    for ev in (LoopEvent(Step.INTERPRETING, "single", 0, None, {"complexity": "single_step"}),
               LoopEvent(Step.PLANNING, "plan", 0, None, {"plan": {"target_files": ["calc.py"]}}),
               LoopEvent(Step.COMPLETED, "verified after 1 attempt(s)", 1, True)):
        ctl.queue.put(UiMessage("event", ev))
    ctl.drain()
    assert [(i.title, i.status) for i in ctl.roadmap.items] == [("Task", MilestoneStatus.VERIFIED)]
    assert "Files: calc.py" in "".join(t for t, _ in ctl.roadmap.lines())
    old = ctl.roadmap
    ctl.loop_factory = lambda req, sink, cancel: type("L", (), {"run": lambda self, t, f: CodingOutcome(True, 1)})()
    assert ctl.start(RunRequest("next task", str(ROOT)))
    assert ctl.roadmap is not old and ctl.roadmap.items == []
    pump(ctl, "done")


def test_real_milestone_run_through_the_controller(tmp_path):
    from test_milestone_loop import M1, M2_BUGGY, M2_FIX, M3, REQUEST, RoutingLLM

    llm = RoutingLLM({1: [M1], 2: [M2_BUGGY, M2_FIX], 3: [M3]})

    def factory(req, sink, cancel):
        return CodingLoop(llm, Workspace(req.repo), LoopConfig(stream=False, mode=req.scope),
                          on_event=sink, cancel=cancel)

    ctl = Controller(factory, ext_root=ROOT)
    assert ctl.start(RunRequest(REQUEST, str(tmp_path), scope="auto"))
    msgs = pump(ctl, "done", timeout=60)
    assert msgs[-1].payload.success and ctl.state is State.IDLE
    assert [i.status for i in ctl.roadmap.items] == [MilestoneStatus.VERIFIED] * 3
    assert [i.attempts for i in ctl.roadmap.items] == [1, 2, 1] and ctl.roadmap.repairs == 1


# ================================================================== extensions
def test_controller_lists_extensions_without_starting_or_importing(ogun_home):
    ctl = Controller(ext_root=ogun_home)
    ctl.load_extensions()
    pump(ctl, "extensions")
    rows = {(r.kind, r.name): r for r in ctl.extensions}
    assert rows[("mcp", "blender")].status == "starts on first use"
    assert "definitely-not-a-real-binary" in rows[("mcp", "blender")].detail
    assert rows[("mcp", "docs")].status == "disabled"
    assert rows[("plugin", "word_count")].status == "ready"       # plugin.py would raise if imported
    assert rows[("skill", "refactor-safe")].status == "indexed"

    (ogun_home / "ogun.mcp.json").write_text("{not json", encoding="utf-8")
    ctl.load_extensions()  # Reload button
    pump(ctl, "extensions")
    errors = [r for r in ctl.extensions if r.status == "error"]
    assert errors and errors[0].name == "ogun.mcp.json"
    assert any(r.kind == "skill" for r in ctl.extensions)  # the rest still lists


# ============================================================ self-evolution
def test_approve_applies_only_after_the_user_clicks(ogun_home):
    llm = ProposingLLM()
    ctl = Controller(engine_factory=engine_factory(ogun_home, llm), ext_root=ogun_home)
    assert ctl.approve_upgrade() is False  # nothing proposed yet
    assert ctl.propose_upgrade("qwen2.5-coder:14b")
    assert ctl.propose_upgrade() is False  # one at a time
    msgs = pump(ctl, "proposal")
    pending = msgs[-1].payload
    assert ctl.upgrade_state is UpgradeState.AWAITING and pending.proposal.valid
    assert "-    return 1" in pending.diff and "+    return 2" in pending.diff
    assert heur(ogun_home).endswith("return 1\n") and log_outcomes(ogun_home) == []  # proposing changed nothing

    assert ctl.approve_upgrade()
    assert ctl.upgrade_state is UpgradeState.APPLYING
    result = pump(ctl, "upgrade_result")[-1].payload
    assert result.applied and [c.name for c in result.checks] == ["pytest", "ruff", "boundary_check"]
    assert heur(ogun_home).endswith("return 2\n") and log_outcomes(ogun_home) == ["applied"]
    assert ctl.upgrade_state is UpgradeState.IDLE and ctl.pending is None


def test_reject_changes_nothing_and_is_logged(ogun_home):
    ctl = Controller(engine_factory=engine_factory(ogun_home, ProposingLLM()), ext_root=ogun_home)
    ctl.propose_upgrade()
    pump(ctl, "proposal")
    ctl.reject_upgrade()
    assert pump(ctl, "upgrade_rejected")[-1].kind == "upgrade_rejected"
    assert heur(ogun_home).endswith("return 1\n") and log_outcomes(ogun_home) == ["refused"]
    assert ctl.upgrade_state is UpgradeState.IDLE and ctl.approve_upgrade() is False


def test_failed_verification_after_approval_rolls_back(ogun_home):
    ctl = Controller(engine_factory=engine_factory(ogun_home, ProposingLLM(), verify_ok=False), ext_root=ogun_home)
    ctl.propose_upgrade()
    pump(ctl, "proposal")
    ctl.approve_upgrade()
    result = pump(ctl, "upgrade_result")[-1].payload
    assert not result.applied and result.rolled_back and "pytest" in result.message
    assert heur(ogun_home).endswith("return 1\n") and log_outcomes(ogun_home) == ["rolled_back"]


def test_offline_model_falls_back_to_log_based_proposal(ogun_home):
    ctl = Controller(engine_factory=engine_factory(ogun_home, OfflineLLM()), ext_root=ogun_home)
    ctl.propose_upgrade()
    pending = pump(ctl, "proposal")[-1].payload
    assert "Model unavailable" in pending.note
    assert pending.proposal.files == ("skills/learned-patch-mismatch/SKILL.md",)
    assert "+Copy SEARCH text character for character" in pending.diff


def test_nothing_to_propose_returns_to_idle(tmp_path):
    ctl = Controller(engine_factory=lambda m: SelfEvolutionEngine(tmp_path, llm=None), ext_root=tmp_path)
    ctl.propose_upgrade()
    pending = pump(ctl, "proposal")[-1].payload
    assert not pending.proposal.valid and ctl.upgrade_state is UpgradeState.IDLE and ctl.pending is None


# ================================================================ app (fakes)
class FakeText:
    def __init__(self):
        self.chunks = []

    def yview(self):
        return (0.0, 1.0)

    def configure(self, **kw):
        pass

    def insert(self, index, text, tag=""):
        self.chunks.append((text, tag))

    def delete(self, *a):
        self.chunks.clear()

    def see(self, index):
        pass

    def index(self, what):
        return "1.0"

    def get(self, a, b):
        return "".join(t for t, _ in self.chunks)

    def tag_add(self, *a):
        pass


class FakeVar:
    def __init__(self, value=""):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class FakeWidget:
    def __init__(self):
        self.config = {}

    def configure(self, **kw):
        self.config.update(kw)


class FakeTree:
    def __init__(self):
        self.rows = []

    def get_children(self):
        return list(range(len(self.rows)))

    def delete(self, *items):
        self.rows.clear()

    def insert(self, parent, index, text="", values=(), tags=()):
        self.rows.append((text, values, tags))


def make_app(ctl):
    from ogun.ui.app import OgunApp

    app = OgunApp.__new__(OgunApp)
    app.ctl = ctl
    app.transcript, app.inspector, app.roadmap_text = FakeText(), FakeText(), FakeText()
    app.badge, app.status, app.model = FakeVar(), FakeVar(), FakeVar()
    app.model_box, app.run_btn, app.stop_btn, app.upgrade_btn = FakeWidget(), FakeWidget(), FakeWidget(), FakeWidget()
    app.ext_tree = FakeTree()
    app._streamed, app._started = False, time.monotonic()
    app.upgrade_dialog = None
    app.opened, app.infos = [], []
    app._open_upgrade_dialog = app.opened.append
    app._info = lambda title, text: app.infos.append(text)
    return app


def test_app_renders_roadmap_extensions_and_routes_upgrade_messages(ogun_home):
    ctl = Controller(engine_factory=engine_factory(ogun_home, ProposingLLM()), ext_root=ogun_home)
    app = make_app(ctl)

    for ev in milestone_events()[:5]:
        ctl.queue.put(UiMessage("event", ev))
    for msg in ctl.drain():
        app.handle(msg)
    roadmap = app.roadmap_text.get("1.0", "end")
    assert "[x] 1. Shapes" in roadmap and "Plan" in roadmap
    assert ("\n=== milestone 1/3: Shapes ===\n", "step") in app.inspector.chunks

    ctl.load_extensions()
    for msg in pump(ctl, "extensions"):
        app.handle(msg)
    assert ("refactor-safe", ("skill", "indexed", "Safe refactors (triggers: refactor)"), ("",)) in app.ext_tree.rows
    assert app.status.get().startswith("4 extension(s) found")

    ctl.propose_upgrade()
    for msg in pump(ctl, "proposal"):
        app.handle(msg)
    assert len(app.opened) == 1 and isinstance(app.opened[0], PendingUpgrade)
    assert heur(ogun_home).endswith("return 1\n")

    class FakeDialog:
        results = []

        def show_result(self, result):
            self.results.append(result)

    app.upgrade_dialog = FakeDialog()
    ctl.approve_upgrade()
    for msg in pump(ctl, "upgrade_result"):
        app.handle(msg)
    assert FakeDialog.results[0].applied and app.status.get().startswith("Upgrade applied and verified")
    assert app.upgrade_btn.config["state"] == "normal"


def test_app_reports_when_there_is_nothing_to_upgrade(tmp_path):
    ctl = Controller(engine_factory=lambda m: SelfEvolutionEngine(tmp_path), ext_root=tmp_path)
    app = make_app(ctl)
    ctl.propose_upgrade()
    for msg in pump(ctl, "proposal"):
        app.handle(msg)
    assert app.opened == [] and "nothing to propose" in app.infos[0]
    assert app.upgrade_btn.config["state"] == "normal"


# ======================================================================== CLI
def test_cli_lists_extensions(ogun_home, capsys):
    assert cli.main(["--ogun-root", str(ogun_home), "--list-mcp"]) == 0
    out = capsys.readouterr().out
    assert "MCP servers (2)" in out and "blender" in out and "starts on first use" in out and "disabled" in out
    assert "Plugins" not in out

    assert cli.main(["--ogun-root", str(ogun_home), "--list-plugins", "--list-skills"]) == 0
    out = capsys.readouterr().out
    assert "Plugins (1)" in out and "word_count  ready  v1.2.0 Count words" in out
    assert "Skills (1)" in out and "refactor-safe  indexed" in out

    (ogun_home / "ogun.mcp.json").write_text("[broken", encoding="utf-8")
    assert cli.main(["--ogun-root", str(ogun_home), "--list-mcp"]) == 1
    assert "error" in capsys.readouterr().out


@pytest.mark.parametrize("flag, expected", [(["--candidates", "3"], 3), ([], 2)])
def test_cli_candidates_flag_reaches_the_loop(tmp_path, monkeypatch, capsys, flag, expected):
    seen = {}

    class FakeClient:
        model = "fake-model"
        ctx_note = ""

        def __init__(self, cfg=None, profile=None, **k):
            self.profile = profile

        def reasons(self):
            return False

        def fit_context(self):
            return self.profile

    def fake_run(self, task, files=()):
        seen["candidates"], seen["task"] = self.cfg.candidates, task
        return CodingOutcome(True, 1, [])

    monkeypatch.setattr(cli, "LLMClient", FakeClient)
    monkeypatch.setattr(cli.hardware, "probe", lambda: build_profile(12, 64, 12, "RTX"))
    monkeypatch.setattr(CodingLoop, "run", fake_run)
    assert cli.main(["--repo", str(tmp_path), "--no-extensions", *flag, "fix it"]) == 0
    assert seen == {"candidates": expected, "task": "fix it"}  # tier 3 default is 2
    assert f"candidates {expected}" in capsys.readouterr().err


def _cli_upgrade(monkeypatch, root, answer, verify_ok=True):
    monkeypatch.setattr(cli, "_evolution_llm", lambda cfg, args: ProposingLLM())
    monkeypatch.setattr(SelfEvolutionEngine, "default_verify",
                        lambda self: [CheckResult("pytest", verify_ok, "" if verify_ok else "E  assert 1 == 2"),
                                      CheckResult("ruff", True), CheckResult("boundary_check", True)])
    asked = []

    def fake_input(prompt):
        asked.append(prompt)
        if answer is EOFError:
            raise EOFError
        return answer

    monkeypatch.setattr("builtins.input", fake_input)
    code = cli.main(["--ogun-root", str(root), "--propose-upgrade"])
    return code, asked


@pytest.mark.parametrize("answer", ["n", "", "no", EOFError])
def test_cli_propose_upgrade_declined(ogun_home, monkeypatch, capsys, answer):
    code, asked = _cli_upgrade(monkeypatch, ogun_home, answer)
    out = capsys.readouterr().out
    assert code == 0 and "[y/N]" in asked[0]
    assert "patch mismatches dominate" in out and "+    return 2" in out and "Rejected. Nothing was changed." in out
    assert heur(ogun_home).endswith("return 1\n") and log_outcomes(ogun_home) == ["refused"]


def test_cli_propose_upgrade_accepted(ogun_home, monkeypatch, capsys):
    code, _ = _cli_upgrade(monkeypatch, ogun_home, "y")
    out = capsys.readouterr().out
    assert code == 0 and "Applied and verified" in out and "ok    pytest" in out
    assert heur(ogun_home).endswith("return 2\n") and log_outcomes(ogun_home) == ["applied"]


def test_cli_propose_upgrade_accepted_but_verification_fails(ogun_home, monkeypatch, capsys):
    code, _ = _cli_upgrade(monkeypatch, ogun_home, "yes", verify_ok=False)
    out = capsys.readouterr().out
    assert code == 1 and "Rolled back" in out and "FAIL  pytest" in out and "assert 1 == 2" in out
    assert heur(ogun_home).endswith("return 1\n")


def test_cli_propose_upgrade_with_nothing_to_do(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_evolution_llm", lambda cfg, args: None)
    monkeypatch.setattr("builtins.input", lambda p: pytest.fail("must not ask when there is nothing to apply"))
    assert cli.main(["--ogun-root", str(tmp_path), "--propose-upgrade"]) == 0
    assert "No upgrade to propose" in capsys.readouterr().out


# =================================================================== boundary
def test_boundary_check_passes_across_the_repository():
    assert boundary_check.check(ROOT / "ogun") == []
    res = subprocess.run([sys.executable, "-m", "ogun.core.boundary_check"], cwd=ROOT, capture_output=True,
                         text=True, check=False)
    assert res.returncode == 0 and "boundary check: ok" in res.stdout


def test_ui_and_cli_stay_presentation_layers():
    """ui and cli may use the lower layers; nothing below them may import ui or cli."""
    pkg = ROOT / "ogun"
    for layer in ("core", "reasoning", "coding"):
        for f in (pkg / layer).rglob("*.py"):
            targets = {m for _, m in boundary_check.imported_modules(pkg, f)}
            assert not any(t.startswith(("ogun.ui", "ogun.cli")) for t in targets), f
