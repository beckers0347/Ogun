"""ogun.reasoning: interpreter, researcher, planner, evaluator, critic and self-evolution.

All model calls are mocked; nothing touches a GPU or the network.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from ogun.core import boundary_check
from ogun.core.edits import unified_diff
from ogun.core.hardware import build_profile
from ogun.core.mcp import MCPRegistry
from ogun.core.plugins import PluginRegistry
from ogun.core.skills import SkillRegistry
from ogun.core.workspace import Workspace
from ogun.reasoning import prompts
from ogun.reasoning.critic import DiffCritic
from ogun.reasoning.evaluator import Candidate, CandidateEvaluator, default_n
from ogun.reasoning.interpreter import GoalInterpreter, classify, max_files_for_context
from ogun.reasoning.planner import ExecutionPlanner
from ogun.reasoning.researcher import TechnicalResearcher
from ogun.reasoning.schema import Critique, ExecutionPlan, Issue, Milestone, Subsystem, extract_json
from ogun.reasoning.self_evolve import (
    CheckResult,
    SelfEvolutionEngine,
    UpgradeRejected,
    UpgradeStale,
)

ROOT = Path(__file__).resolve().parents[1]
BIG = "Build me a program that can 3D Model, Rig, and Animate Characters for games"


class ScriptedLLM:
    def __init__(self, *replies: str):
        self.replies = list(replies)
        self.calls: list[list] = []

    def chat(self, messages, temperature=0.2):
        self.calls.append(list(messages))
        return self.replies.pop(0)


# =============================================================== interpreter
MODEL_SPEC = {
    "complexity": "multi_milestone",
    "goal_summary": "Character pipeline: model, rig and animate, exported as glTF",
    "deliverables": ["Mesh builder", "TODO: add physics later", "Rig builder", "Animation exporter"],
    "subsystems": [
        {"name": "animation", "purpose": "keyframes", "depends_on": ["rig"]},
        {"name": "rig", "purpose": "skeleton", "depends_on": ["mesh"]},
        {"name": "mesh", "purpose": "geometry", "depends_on": []},
        {"name": "cli", "purpose": "entry", "depends_on": ["animation", "ghost"]},
    ],
    "milestones": [
        {"id": 10, "title": "Mesh", "goal": "Mesh model", "deliverables": ["mesh.py", "mock data loader"],
         "files_hint": ["app/mesh.py", "app/obj.py", "app/gltf.py", "tests/test_mesh.py"], "acceptance": []},
        {"id": 20, "title": "Rig", "goal": "Skeleton", "deliverables": ["rig"], "files_hint": ["app/rig.py"],
         "depends_on": [10]},
        {"id": 30, "title": "Animate", "goal": "Keyframes", "deliverables": ["anim"],
         "files_hint": ["app/anim.py"], "depends_on": [20, 99]},
    ],
    "integration_criteria": ["pipeline writes a glTF that loads"],
}


def test_big_request_decomposes_via_model_and_rules_are_enforced():
    llm = ScriptedLLM("Sure! ```json\n" + json.dumps(MODEL_SPEC) + "\n```")
    spec = GoalInterpreter(llm, num_ctx=4096).interpret(BIG)  # 4k context -> max 2 files per milestone
    assert spec.complexity == "multi_milestone" and spec.source == "model"
    assert "TODO: add physics later" not in spec.deliverables
    assert any("No '# TODO' stubs" in c for c in spec.constraints)
    assert [s.name for s in spec.subsystems] == ["mesh", "rig", "animation", "cli"]
    assert spec.subsystems[3].depends_on == ["animation"]  # unknown 'ghost' dropped
    titles = [m.title for m in spec.milestones]
    assert titles == ["Mesh (part 1/2)", "Mesh (part 2/2)", "Rig", "Animate"]
    assert [m.id for m in spec.milestones] == [1, 2, 3, 4]
    assert all(len(m.files_hint) <= 2 for m in spec.milestones)
    assert spec.milestones[0].deliverables != ["mock data loader"]
    assert "mock data loader" not in spec.milestones[1].deliverables
    assert spec.milestones[3].depends_on == [3]  # 20 -> 3; 99 unknown dropped
    assert spec.milestones[0].acceptance  # defaults filled in
    assert spec.integration_criteria == ["pipeline writes a glTF that loads"]


def test_interpreter_retries_with_fresh_turn_then_falls_back():
    llm = ScriptedLLM("I think you should...", json.dumps(MODEL_SPEC))
    spec = GoalInterpreter(llm).interpret(BIG)
    assert spec.source == "model" and len(llm.calls) == 2 and len(llm.calls[1]) == 2
    assert "Reply with JSON only" in llm.calls[1][1].content

    fallback = GoalInterpreter(ScriptedLLM("nope", "still nope")).interpret(BIG)
    assert fallback.source == "heuristic" and fallback.complexity == "multi_milestone"
    assert [m.title for m in fallback.milestones] == ["Foundation", "3D Model", "Rig", "Animate Characters",
                                                      "Integration"]
    modules = [Path(f).stem for m in fallback.milestones for f in m.files_hint if f.endswith(".py")]
    assert all(re.fullmatch(r"[a-z_][a-z0-9_]*", mod) for mod in modules), modules  # importable names
    assert fallback.milestones[-1].depends_on == [1, 2, 3, 4]
    assert any("exits 0" in c for c in fallback.integration_criteria)


def test_single_step_and_context_budget():
    spec = GoalInterpreter().interpret("fix the off-by-one error in parse_range")
    assert spec.complexity == "single_step" and len(spec.milestones) == 1
    assert classify(BIG) == "multi_milestone"
    assert [max_files_for_context(n) for n in (4096, 8192, 16384)] == [2, 3, 5]


def test_interpreter_prompt_prefix_is_byte_identical():
    a, b = ScriptedLLM("{}"), ScriptedLLM("{}")
    GoalInterpreter(a, retries=0).interpret("task one")
    GoalInterpreter(b, retries=0).interpret("a completely different task two")
    assert a.calls[0][0].content == b.calls[0][0].content == prompts.INTERPRETER_SYSTEM
    ua, ub = a.calls[0][1].content, b.calls[0][1].content
    assert ua.startswith(prompts.INTERPRET_HEADER) and ub.startswith(prompts.INTERPRET_HEADER)
    assert ua.endswith("task one") and ub.endswith("task two")  # dynamic text at the tail


def test_extract_json_variants():
    assert extract_json('noise {"a": 1} trailing') == {"a": 1}
    assert extract_json("```json\n{\"b\": 2}\n```") == {"b": 2}
    assert extract_json("[1, 2]") is None and extract_json("") is None


# ================================================================ researcher
def make_researcher(tmp_path, packages, tools=()):
    (tmp_path / "proj").mkdir()
    (tmp_path / "proj" / "main.py").write_text("print(1)\n", encoding="utf-8")
    (tmp_path / "proj" / "tests").mkdir()
    skills = tmp_path / "skills" / "mesh-tips"
    skills.mkdir(parents=True)
    (skills / "SKILL.md").write_text("---\nname: mesh-tips\ndescription: Mesh advice\ntriggers: [mesh, rig]\n---\nbody",
                                     encoding="utf-8")
    plug = tmp_path / "plugins" / "uv_tools"
    plug.mkdir(parents=True)
    (plug / "plugin.json").write_text(json.dumps({"description": "UV unwrapping"}), encoding="utf-8")
    cfg = tmp_path / "ogun.mcp.json"
    cfg.write_text(json.dumps({"mcpServers": {"blender": {"command": "never-started-binary"}}}), encoding="utf-8")
    ws = Workspace(tmp_path / "proj")
    mcp = MCPRegistry.from_config(cfg)
    r = TechnicalResearcher(ws, mcp, PluginRegistry([tmp_path / "plugins"], ws), SkillRegistry([tmp_path / "skills"]),
                            package_lister=lambda: packages, which=lambda exe: f"/bin/{exe}" if exe in tools else None)
    return r, mcp


def test_research_picks_installed_libraries_and_fallbacks(tmp_path):
    r, mcp = make_researcher(tmp_path, {"numpy": "2.0", "Pillow": "11"}, tools=("git",))
    spec = GoalInterpreter().interpret(BIG)
    brief = r.research(spec)
    by = {c.subsystem: c for c in brief.choices}
    assert by["model_3d"].choice == "numpy" and by["model_3d"].kind == "installed"
    assert by["model_3d"].install_hint == "pip install trimesh"  # better option exists
    assert by["rig"].choice == "numpy"
    assert by["app_cli"].choice == "argparse" and by["app_cli"].kind == "stdlib"
    assert all(c.choice for c in brief.choices)  # never "no"
    env = brief.environment
    assert env["tools"]["git"] and not env["tools"]["blender"]
    assert env["has_tests"] and env["repo_files"][".py"] == 1 and env["package_count"] == 2
    assert brief.mcp_servers == ["blender"] and mcp.started() == []  # listed, not spawned
    assert brief.plugins == ["uv_tools: UV unwrapping"] and brief.skills == ["mesh-tips"]
    assert any("Optional upgrades" in n for n in brief.notes)


def test_research_falls_back_to_zero_dependency_paths(tmp_path):
    r, _ = make_researcher(tmp_path, {})
    choice = r.choose(Subsystem("rigging", "skeleton and skin weights"))
    assert choice.kind == "fallback" and "glTF skins" in choice.choice
    assert choice.install_hint == "pip install pygltflib"
    plain = r.choose(Subsystem("helpers", "string utilities"))
    assert plain.kind == "stdlib"


def test_real_environment_probe():
    brief = TechnicalResearcher(Workspace(ROOT)).research(request="write a CLI that reads a CSV file")
    assert brief.environment["python"] and brief.environment["package_count"] > 0
    assert brief.choices[0].choice in ("pandas", "polars", "csv", "argparse")


# =================================================================== planner
def test_plan_from_model_is_parsed_and_checked(tmp_path):
    ws = Workspace(tmp_path)
    (tmp_path / "tests").mkdir()
    skills = SkillRegistry([ROOT / "skills"])
    reply = json.dumps({"target_files": ["app/rig.py", "../outside.py", "C:\\abs.py".replace("C:\\", "/")],
                        "caller_impacts": ["app/cli.py calls build_rig()"],
                        "edge_cases": ["skeleton with zero bones"],
                        "required_extensions": ["skill:refactor-safe", "plugin:imaginary"],
                        "verification_steps": ["python -m app.cli --demo"], "steps": ["add Joint class"]})
    llm = ScriptedLLM(reply)
    plan = ExecutionPlanner(llm, ws, skills=skills).plan("refactor the rig builder into app/rig.py",
                                                         {"app/rig.py": "x = 1\n"}, ["app/cli.py:3 main calls build_rig()"])
    assert plan.source == "model" and plan.target_files == ["app/rig.py"]
    assert any("outside the project" in e for e in plan.edge_cases)
    assert plan.required_extensions == ["skill:refactor-safe"]  # invented plugin dropped
    assert plan.caller_impacts == ["app/cli.py calls build_rig()", "app/cli.py:3 main calls build_rig()"]
    assert plan.verification_steps[0].startswith("Syntax") and "python -m pytest -q" in plan.verification_steps
    assert "python -m app.cli --demo" in plan.verification_steps
    system, user = llm.calls[0]
    assert system.content == prompts.PLANNER_SYSTEM and user.content.startswith(prompts.PLAN_HEADER)
    assert user.content.rstrip().endswith("refactor the rig builder into app/rig.py")
    assert "skill:refactor-safe" in user.content  # extension catalog offered


def test_plan_for_milestone_without_model(tmp_path):
    m = Milestone(2, "Rig", "Skeleton with joints that load and save files", ["Joint hierarchy"],
                  ["app/rig.py", "tests/test_rig.py"], ["Rig round-trips through save/load"])
    plan = ExecutionPlanner(workspace=Workspace(tmp_path)).plan(m)
    assert plan.source == "heuristic" and plan.target_files == ["app/rig.py", "tests/test_rig.py"]
    assert plan.steps == ["Create app/rig.py", "Create tests/test_rig.py"]
    assert any("Missing, empty or unreadable files" in e for e in plan.edge_cases)
    assert "Rig round-trips through save/load" in plan.verification_steps
    assert "python -m pytest -q" in plan.verification_steps


# ================================================================= evaluator
def test_best_of_n_selection():
    plan = ExecutionPlan("t", ["app/a.py"], [], [], [], [])
    good = Candidate(1, ["app/a.py"], True, True, 9, 10, diff="+x\n+y\n")
    perfect_big = Candidate(2, ["app/a.py"], True, True, 10, 10, diff="+x\n" * 50)
    perfect_small = Candidate(3, ["app/a.py"], True, True, 10, 10, diff="+x\n")
    broken = Candidate(4, ["app/a.py"], False, None, 0, 10)
    sprawl = Candidate(5, ["app/a.py", "app/b.py", "app/c.py"], True, True, 10, 10, diff="+x\n")
    ev = CandidateEvaluator(2)
    ranked = ev.rank([good, perfect_big, broken, perfect_small, sprawl], plan)
    assert [s.candidate.id for s in ranked] == [3, 2, 5, 1, 4]  # tie -> smaller diff
    assert ranked[0].total == pytest.approx(1.0) and ranked[-1].breakdown["syntax"] == 0.0
    stub = Candidate(6, ["app/a.py"], True, True, 10, 10,
                     critique=Critique([Issue("blocker", "stub", "TODO")]))
    assert ev.select([stub, good], plan).candidate.id == 1  # critic blocker outweighs one failing test
    assert ev.score(Candidate(7, ["x.py"], True, tests_ok=True)).total == pytest.approx(1.0)
    with pytest.raises(ValueError):
        ev.select([])


def test_default_n_by_tier():
    assert default_n(build_profile(4, 8, 0)) == 1
    assert default_n(build_profile(8, 16, 0)) == 1
    assert default_n(build_profile(12, 64, 12)) == 2
    assert CandidateEvaluator.for_profile(None).n == 1


# ==================================================================== critic
def d(path, before, after):
    return unified_diff(path, before, after)


def test_critic_rejects_todo_stubs_and_empty_functions():
    diff = d("app/rig.py", "", 'def build_rig(mesh):\n    # TODO: implement rigging\n    pass\n\n\n'
                               'def skin(mesh):\n    """Compute weights."""\n    ...\n\n\n'
                               'def export(rig):\n    raise NotImplementedError\n')
    c = DiffCritic().review(diff, "add rigging")
    assert not c.approved
    kinds = {(i.kind, i.message.split("'")[1] if "'" in i.message else "") for i in c.blockers}
    assert ("empty_body", "build_rig") in kinds and ("empty_body", "skin") in kinds
    assert sum(1 for i in c.blockers if i.kind == "stub") == 2
    line = next(i.line for i in c.blockers if i.kind == "stub" and "TODO" in i.message)
    assert line == 2


def test_critic_approves_real_code_and_allows_protocol_stubs():
    real = d("app/rig.py", "", "from typing import Protocol\n\n\nclass Exporter(Protocol):\n"
                               "    def export(self, rig) -> bytes: ...\n\n\n"
                               "def bone_count(rig: dict) -> int:\n    if not rig:\n        return 0\n"
                               "    return len(rig['bones'])\n")
    c = DiffCritic().review(real, "add bone counting")
    assert c.approved and c.issues == [], c.report()


def test_critic_flags_unrequested_deletions_and_plan_drift():
    before = "def keep():\n    return 1\n\n\ndef helper(x):\n    return x * 2\n"
    after = "def keep():\n    return 1\n"
    c = DiffCritic().review(d("app/util.py", before, after), "make keep() faster")
    assert not c.approved and c.blockers[0].kind == "deletion" and "helper" in c.blockers[0].message
    assert DiffCritic().review(d("app/util.py", before, after), "remove the unused helper").approved
    gone = "--- a/app/old.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-x = 1\n"
    assert DiffCritic().review(gone, "speed up startup").blockers[0].kind == "deletion"

    plan = ExecutionPlan("t", ["app/a.py"], [], ["Missing or unreadable files"], [], [])
    c = DiffCritic().review(d("app/b.py", "", "def load(p):\n    return open(p).read()\n"), "add load", plan=plan)
    kinds = {i.kind for i in c.issues}
    assert c.approved and {"unplanned", "edge_case"} <= kinds  # warnings only


def test_critic_model_findings_are_advisory_only():
    llm = ScriptedLLM(json.dumps({"issues": [{"severity": "blocker", "kind": "logic", "message": "off by one",
                                              "file": "app/a.py", "line": 2}]}))
    c = DiffCritic(llm).review(d("app/a.py", "", "def n(xs):\n    return len(xs) - 1\n"), "count items")
    assert c.approved and c.issues[0].kind == "model:logic" and c.issues[0].severity == "warning"
    assert llm.calls[0][0].content == prompts.CRITIC_SYSTEM


# ============================================================ self-evolution
@pytest.fixture
def evo_root(tmp_path):
    (tmp_path / "ogun" / "reasoning").mkdir(parents=True)
    (tmp_path / "ogun" / "reasoning" / "heur.py").write_text(
        "def retries():\n    return 1\n", encoding="utf-8")
    (tmp_path / "skills").mkdir()
    (tmp_path / "ogun" / "core").mkdir()
    (tmp_path / "ogun" / "core" / "x.py").write_text("SAFE = True\n", encoding="utf-8")
    data = tmp_path / "training" / "data"
    data.mkdir(parents=True)
    rows = [{"prompt": "p", "chosen": "c", "rejected": "r", "failure": "Patch could not be applied:\nSEARCH text not found"}] * 3
    rows += [{"prompt": "p", "failure": "SyntaxError in a.py:3: invalid syntax"}]
    (data / "dpo_pairs.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return tmp_path


def tree(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): p.read_text(encoding="utf-8")
            for p in root.rglob("*") if p.is_file() and ".ogun" not in p.parts}


EDIT = ("ogun/reasoning/heur.py\n<<<<<<< SEARCH\n    return 1\n=======\n    return 3\n>>>>>>> REPLACE\n"
        "skills/learned/SKILL.md\n<<<<<<< SEARCH\n=======\n---\nname: learned\ndescription: d\n---\nbody\n"
        ">>>>>>> REPLACE\n")


def model_proposal(engine):
    llm = ScriptedLLM(json.dumps({"target": "ogun/reasoning/heur.py", "rationale": "patch mismatches dominate",
                                  "expected_benefit": "more repair attempts", "edit": EDIT}))
    engine.llm = llm
    return engine.propose_upgrade(focus="heur"), llm


def test_propose_reads_evidence_and_writes_nothing(evo_root):
    engine = SelfEvolutionEngine(evo_root)
    before = tree(evo_root)
    proposal, llm = model_proposal(engine)
    assert tree(evo_root) == before
    assert proposal.valid and proposal.files == ("ogun/reasoning/heur.py", "skills/learned/SKILL.md")
    user = llm.calls[0][1].content
    assert "patch_mismatch: 3 failure(s)" in user and "syntax: 1 failure(s)" in user
    assert "def retries():" in user  # focused file shown in full
    assert "Upgrade" in proposal.describe() and "return 3" in proposal.describe()


def test_proposals_outside_allowed_folders_are_invalid(evo_root):
    engine = SelfEvolutionEngine(evo_root)
    bad = "ogun/core/x.py\n<<<<<<< SEARCH\nSAFE = True\n=======\nSAFE = False\n>>>>>>> REPLACE\n"
    files, _, problems = engine.validate_edit(bad)
    assert not files and "outside the allowed folders" in problems[0]
    broken = "ogun/reasoning/heur.py\n<<<<<<< SEARCH\n    return 1\n=======\n    return (\n>>>>>>> REPLACE\n"
    assert "would not parse" in engine.validate_edit(broken)[2][0]


@pytest.mark.parametrize("approval", [False, None, "yes", 1, "True"])
def test_apply_refuses_without_explicit_approval(evo_root, approval):
    engine = SelfEvolutionEngine(evo_root)
    proposal, _ = model_proposal(engine)
    before = tree(evo_root)
    calls = []
    with pytest.raises(UpgradeRejected):
        engine.apply_upgrade(proposal, user_approved=approval, verify_fn=lambda: calls.append(1) or [])
    assert tree(evo_root) == before and calls == []  # nothing written, nothing verified
    log = [json.loads(x) for x in (evo_root / ".ogun" / "evolution_log.jsonl").read_text().splitlines()]
    assert log[-1]["outcome"] == "refused"


def test_failed_verification_rolls_back_everything(evo_root):
    engine = SelfEvolutionEngine(evo_root)
    proposal, _ = model_proposal(engine)
    before = tree(evo_root)
    seen = {}

    def verify():
        seen["during"] = (evo_root / "ogun" / "reasoning" / "heur.py").read_text()
        return [CheckResult("pytest", True), CheckResult("ruff", False, "F821 undefined name")]

    result = engine.apply_upgrade(proposal, user_approved=True, verify_fn=verify)
    assert "return 3" in seen["during"]  # verification saw the change
    assert not result.applied and result.rolled_back and "ruff" in result.message
    assert tree(evo_root) == before and not (evo_root / "skills" / "learned").exists()


def test_crashing_verifier_also_rolls_back(evo_root):
    engine = SelfEvolutionEngine(evo_root)
    proposal, _ = model_proposal(engine)
    before = tree(evo_root)

    def boom():
        raise RuntimeError("verifier crashed")

    result = engine.apply_upgrade(proposal, True, verify_fn=boom)
    assert result.rolled_back and tree(evo_root) == before


def test_approved_upgrade_applies_and_stale_proposals_are_refused(evo_root):
    engine = SelfEvolutionEngine(evo_root)
    proposal, _ = model_proposal(engine)
    stale_copy = proposal
    result = engine.apply_upgrade(proposal, True, verify_fn=lambda: [CheckResult("all", True)])
    assert result.applied and "return 3" in (evo_root / "ogun" / "reasoning" / "heur.py").read_text()
    log = [json.loads(x)["outcome"] for x in (evo_root / ".ogun" / "evolution_log.jsonl").read_text().splitlines()]
    assert log[-1] == "applied"
    # Same proposal again: its SEARCH text is gone, so it is no longer applicable.
    again = engine.apply_upgrade(stale_copy, True, verify_fn=lambda: [CheckResult("all", True)])
    assert not again.applied and "not applicable" in again.message


def test_changed_files_make_a_proposal_stale(evo_root):
    engine = SelfEvolutionEngine(evo_root)
    proposal, _ = model_proposal(engine)
    heur = evo_root / "ogun" / "reasoning" / "heur.py"
    heur.write_text(heur.read_text() + "\nEXTRA = 1\n", encoding="utf-8")
    with pytest.raises(UpgradeStale):
        engine.apply_upgrade(proposal, True, verify_fn=lambda: [CheckResult("all", True)])


def test_heuristic_proposal_learns_from_top_failure(evo_root):
    engine = SelfEvolutionEngine(evo_root)
    proposal = engine.propose_upgrade()
    assert proposal.source == "heuristic" and proposal.valid
    assert proposal.files == ("skills/learned-patch-mismatch/SKILL.md",)
    result = engine.apply_upgrade(proposal, True, verify_fn=lambda: [CheckResult("all", True)])
    assert result.applied
    reg = SkillRegistry([evo_root / "skills"])
    assert "learned-patch-mismatch" in reg.names
    assert "character for character" in reg.load("learned-patch-mismatch").body
    nxt = engine.propose_upgrade()
    assert nxt.files == ("skills/learned-syntax/SKILL.md",)  # next most frequent failure


def test_no_evidence_means_no_proposal(tmp_path):
    proposal = SelfEvolutionEngine(tmp_path).propose_upgrade()
    assert not proposal.valid and proposal.problems == ("nothing to propose",)


# ================================================================== boundary
def test_reasoning_imports_only_core():
    assert boundary_check.check(ROOT / "ogun") == []
    pkg = ROOT / "ogun"
    for f in (pkg / "reasoning").glob("*.py"):
        layers = {boundary_check._target_layer(m) for _, m in boundary_check.imported_modules(pkg, f)}
        assert layers <= {None, "core", "reasoning"}, (f.name, layers)
