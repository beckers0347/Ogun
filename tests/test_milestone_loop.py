"""Multi-language repo map, milestone orchestration, Best-of-N and extension tools.

Model calls are mocked. Verification is real: ast/compile, ruff when installed,
and pytest subprocesses on the code the mocked model "writes".
"""

from __future__ import annotations

import json
import re
import sys
import textwrap
from pathlib import Path

import pytest

from ogun.coding import prompts, repo_map
from ogun.coding.context import ContextBudget
from ogun.coding.events import PHASES, Step
from ogun.coding.extensions_bridge import ExtensionBridge, parse_tool_calls, truncate
from ogun.coding.loop import CodingLoop, LoopConfig, pytest_counts
from ogun.coding.repo_map import RepoMap
from ogun.core.workspace import Workspace
from ogun.reasoning import prompts as rprompts

ROOT = Path(__file__).resolve().parents[1]
MOCK_MCP = ROOT / "tests" / "fixtures" / "mock_mcp_server.py"


def write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(textwrap.dedent(text).lstrip("\n"), encoding="utf-8")


def edit(path: str, search: str, replace: str) -> str:
    return f"{path}\n<<<<<<< SEARCH\n{search}=======\n{replace}>>>>>>> REPLACE\n"


def new_file(path: str, text: str) -> str:
    return edit(path, "", textwrap.dedent(text).lstrip("\n"))


# ================================================================== repo map
def make_poly_repo(tmp_path: Path) -> Path:
    write(tmp_path, "engine/physics.h", """
        #pragma once
        class PhysicsWorld {
        public:
            void step(float dt);
        };
        int clamp_velocity(int v);
        """)
    write(tmp_path, "engine/physics.cpp", """
        #include "physics.h"
        // step(0.0) in a comment is not a reference
        void PhysicsWorld::step(float dt) {
            if (dt > 0) { clamp_velocity(3); }
        }
        int clamp_velocity(int v) {
            return v > 10 ? 10 : v;
        }
        """)
    write(tmp_path, "engine/main.cpp", """
        #include "physics.h"
        int main() {
            PhysicsWorld world;
            world.step(0.016f);
            return clamp_velocity(42);
        }
        """)
    write(tmp_path, "web/format.ts", """
        export function formatScore(points: number): string {
          return `${points} pts`;
        }
        export const clampScore = (n: number): number => Math.max(0, n);
        export interface Score { points: number }
        """)
    write(tmp_path, "web/hud.ts", """
        import { formatScore, clampScore } from "./format";
        export class Hud {
          render(points: number): string {
            return formatScore(clampScore(points));
          }
        }
        """)
    write(tmp_path, "web/menu.tsx", """
        import { formatScore } from "./format";
        export function Menu(): string { return formatScore(0); }
        """)
    write(tmp_path, "tools/src/lib.rs", """
        pub struct Mesh { pub verts: Vec<f32> }
        impl Mesh {
            pub fn vertex_count(&self) -> usize { self.verts.len() / 3 }
        }
        pub fn load_mesh(path: &str) -> Mesh { Mesh { verts: vec![] } }
        """)
    write(tmp_path, "tools/src/main.rs", """
        use crate::load_mesh;
        fn main() {
            let m = load_mesh("a.obj");
            println!("{}", m.vertex_count());
        }
        """)
    write(tmp_path, "Game/Player.cs", """
        using System;
        namespace Game {
            public class Player {
                public int Health { get; set; }
                public void TakeDamage(int amount) { Health = Math.Max(0, Health - amount); }
            }
        }
        """)
    write(tmp_path, "scripts/ai.lua", """
        local M = {}
        function M.think(agent)
          return agent.health > 10
        end
        local function helper(x) return x * 2 end
        return M
        """)
    write(tmp_path, "scripts/main.lua", """
        local ai = require("ai")
        print(ai.think({health = 20}))
        """)
    write(tmp_path, "pyapp/core.py", """
        def tick(world):
            return world
        """)
    write(tmp_path, "pyapp/run.py", """
        from pyapp.core import tick

        tick({})
        """)
    write(tmp_path, "node_modules/junk.js", "function ignored() {}\n")
    return tmp_path


@pytest.fixture
def poly_repo(tmp_path):
    return make_poly_repo(tmp_path)


def test_repo_map_indexes_six_languages_without_tree_sitter(poly_repo):
    rm = RepoMap(Workspace(poly_repo), use_tree_sitter=False)
    files = rm.refresh()
    assert {idx.language for idx in files.values()} == {"cpp", "typescript", "tsx", "rust", "csharp", "lua",
                                                       "python"}
    assert not any("node_modules" in f for f in files)
    assert all(idx.backend in ("ast", "regex") for idx in files.values())
    names = {s.name for s in rm.find_symbols("", exact=False)}
    for expected in ("PhysicsWorld", "PhysicsWorld::step", "clamp_velocity", "formatScore", "clampScore", "Hud",
                     "Mesh", "load_mesh", "vertex_count", "Player", "TakeDamage", "M.think", "helper", "tick"):
        assert expected in names, expected
    callers = rm.find_callers_and_impacts("clamp_velocity")
    assert {c.file for c in callers["callers"]} == {"engine/physics.cpp", "engine/main.cpp"}
    assert rm.find_callers_and_impacts("formatScore")["importers"] == ["web/hud.ts", "web/menu.tsx"]


@pytest.mark.skipif(repo_map._ts_get_parser("typescript") is None,
                    reason="tree-sitter grammars not installed (pip install tree-sitter-language-pack, "
                           "then repo_map.fetch_grammars())")
def test_tree_sitter_backend_matches_regex_fallback(poly_repo):
    ts = RepoMap(Workspace(poly_repo))
    rx = RepoMap(Workspace(poly_repo), use_tree_sitter=False)
    ts_files, rx_files = ts.refresh(), rx.refresh()
    assert {f for f, i in ts_files.items() if i.backend == "tree-sitter"} == {
        f for f in ts_files if not f.endswith(".py")}
    for f in ts_files:
        assert sorted(s.name for s in ts_files[f].symbols) == sorted(s.name for s in rx_files[f].symbols), f
    assert {c.file for c in ts.find_callers_and_impacts("clamp_velocity")["callers"]} == {
        "engine/physics.cpp", "engine/main.cpp"}
    assert {c.file for c in ts.find_callers_and_impacts("vertex_count")["callers"]} == {"tools/src/main.rs"}
    assert [r.file for r in ts.rank()] == [r.file for r in rx.rank()]


def test_ranking_prefers_widely_referenced_files_and_query_matches(poly_repo):
    rm = RepoMap(Workspace(poly_repo), use_tree_sitter=False)
    ranked = [r.file for r in rm.rank()]
    # format.ts is used by two files; physics.h/.cpp define what main.cpp uses.
    assert ranked.index("web/format.ts") < ranked.index("web/menu.tsx")
    assert ranked.index("engine/physics.h") < ranked.index("engine/main.cpp")
    assert rm.rank("make TakeDamage respect armor")[0].file == "Game/Player.cs"
    assert rm.rank("fix scripts/ai.lua")[0].file == "scripts/ai.lua"

    ctx = rm.build_ranked_context("speed up load_mesh", token_budget=120)
    assert ctx.splitlines()[0].startswith("tools/src/lib.rs")
    assert len(ctx) <= 120 * repo_map.CHARS_PER_TOKEN
    big = rm.build_ranked_context("", token_budget=5000)
    assert "web/format.ts" in big and "export function formatScore" in big  # signatures, not bodies
    assert "return v > 10" not in big


def test_tree_sitter_failure_falls_back_to_regex(poly_repo, monkeypatch):
    class BrokenParser:
        def parse(self, data):
            raise RuntimeError("grammar ABI mismatch")

    asked = []
    monkeypatch.setattr(repo_map, "_ts_get_parser", lambda lang: asked.append(lang) or BrokenParser())
    rm = RepoMap(Workspace(poly_repo))
    idx = rm.refresh()
    assert asked and "python" not in asked  # Python always uses ast
    assert idx["web/format.ts"].backend == "regex"
    assert "formatScore" in {s.name for s in idx["web/format.ts"].symbols}

    monkeypatch.setattr(repo_map, "_ts_get_parser", lambda lang: None)  # package not installed
    assert RepoMap(Workspace(poly_repo)).refresh()["tools/src/lib.rs"].backend == "regex"


def test_mtime_cache_and_broken_python(poly_repo):
    ws = Workspace(poly_repo)
    rm = RepoMap(ws, use_tree_sitter=False)
    first = rm.refresh()["pyapp/core.py"]
    assert rm.refresh()["pyapp/core.py"] is first  # unchanged file: cached object
    (poly_repo / "pyapp" / "core.py").write_text("def tick(world:\n    return world\n\ndef later():\n    pass\n")
    idx = rm.refresh()["pyapp/core.py"]
    assert idx.error and "later" in {s.name for s in idx.symbols}  # regex fallback still indexes
    assert rm.syntax_errors()


# ======================================================= milestone orchestration
REQUEST = "Build me a program that can create shapes, scale them, and print a report"

SPEC = {
    "complexity": "multi_milestone",
    "goal_summary": "Shape toolkit with scaling and a text report",
    "deliverables": ["Shape model", "Scaling", "Report CLI"],
    "subsystems": [{"name": "shapes", "purpose": "geometry"}, {"name": "scaling", "purpose": "transforms",
                                                                   "depends_on": ["shapes"]},
                   {"name": "report", "purpose": "cli", "depends_on": ["scaling"]}],
    "milestones": [
        {"id": 1, "title": "Shapes", "goal": "Square with area()", "deliverables": ["Square class"],
         "files_hint": ["shapes.py", "tests/test_shapes.py"], "acceptance": ["Square(2).area() == 4"]},
        {"id": 2, "title": "Scaling", "goal": "scale() returns a resized Square", "deliverables": ["scale()"],
         "files_hint": ["scale.py", "tests/test_scale.py"], "depends_on": [1]},
        {"id": 3, "title": "Report", "goal": "report() describes a shape", "deliverables": ["report()"],
         "files_hint": ["report.py", "tests/test_report.py"], "depends_on": [2]},
    ],
    "integration_criteria": ["report(scale(Square(1), 3)) mentions area 9"],
}

M1 = ("Plan:\n- first-milestone-notes: build Square\n\n"
      + new_file("shapes.py", '''
          class Square:
              def __init__(self, side: float):
                  if side < 0:
                      raise ValueError("side must be >= 0")
                  self.side = side

              def area(self) -> float:
                  return self.side * self.side
          ''')
      + new_file("tests/test_shapes.py", '''
          import pytest

          from shapes import Square


          def test_area():
              assert Square(2).area() == 4


          def test_negative_side_rejected():
              with pytest.raises(ValueError):
                  Square(-1)
          '''))

M2_BUGGY = ("Plan:\n- scale the side\n\n"
            + new_file("scale.py", '''
                from shapes import Square


                def scale(shape: Square, factor: float) -> Square:
                    return Square(shape.side + factor)
                ''')
            + new_file("tests/test_scale.py", '''
                from scale import scale
                from shapes import Square


                def test_scale_multiplies_side():
                    assert scale(Square(2), 3).side == 6
                '''))

M2_FIX = "Plan:\n- multiply instead of add\n\n" + edit("scale.py", "    return Square(shape.side + factor)\n",
                                                        "    return Square(shape.side * factor)\n")

M3 = ("Plan:\n- report\n\n"
      + new_file("report.py", '''
          from shapes import Square


          def report(shape: Square) -> str:
              return f"square side={shape.side} area={shape.area()}"
          ''')
      + new_file("tests/test_report.py", '''
          from report import report
          from scale import scale
          from shapes import Square


          def test_report_after_scaling():
              assert "area=9" in report(scale(Square(1), 3))
          '''))


class RoutingLLM:
    """Answers by system prompt: interpreter, planner, or coder (per milestone queue)."""

    def __init__(self, coder: dict[int, list[str]], planner: dict | None = None):
        self.coder = {k: list(v) for k, v in coder.items()}
        self.planner = planner or {}
        self.calls: list[tuple[str, list, float]] = []

    def chat(self, messages, temperature=0.2):
        system, user = messages[0].content, messages[-1].content
        if system == rprompts.INTERPRETER_SYSTEM:
            self.calls.append(("interpret", messages, temperature))
            return json.dumps(SPEC)
        if system == rprompts.PLANNER_SYSTEM:
            self.calls.append(("plan", messages, temperature))
            m = re.search(r"^(\w[\w ]*): ", user.split(rprompts.PLAN_HEADER, 1)[-1].strip(), re.M)
            return json.dumps(self.planner.get(m.group(1) if m else "", {"steps": ["implement"]}))
        assert system == prompts.SYSTEM_PROMPT
        m = re.search(r"Milestone (\d+)/\d+", user)
        key = int(m.group(1)) if m else 0
        self.calls.append((f"code:{key}", messages, temperature))
        return self.coder[key].pop(0)


def test_three_milestone_build_with_one_debug_repair(tmp_path):
    llm = RoutingLLM({1: [M1], 2: [M2_BUGGY, M2_FIX], 3: [M3]})
    events = []
    loop = CodingLoop(llm, Workspace(tmp_path), LoopConfig(stream=False), on_event=events.append)
    out = loop.run(REQUEST)

    assert out.success, out.verify_output
    assert set(out.files_changed) == {"shapes.py", "tests/test_shapes.py", "scale.py", "tests/test_scale.py",
                                      "report.py", "tests/test_report.py"}
    assert "return Square(shape.side * factor)" in (tmp_path / "scale.py").read_text()

    phases = [e.step for e in events if e.step in PHASES]
    assert phases[:2] == [Step.INTERPRETING, Step.RESEARCHING]
    assert phases.count(Step.MILESTONE_START) == 3 and phases.count(Step.MILESTONE_DONE) == 3
    assert phases.count(Step.PLANNING) == 3 and phases[-1] is Step.COMPLETED
    repairs = [e for e in events if e.step is Step.REPAIRING]
    assert len(repairs) == 1 and repairs[0].message.startswith("M2 ")
    critiques = [e for e in events if e.step is Step.CRITIQUING]
    assert len(critiques) == 3 and all(e.ok for e in critiques)
    assert [e.ok for e in events if e.step is Step.MILESTONE_DONE] == [True, True, True]
    assert loop.report.complexity == "multi_milestone"
    assert [m.attempts for m in loop.report.milestones] == [1, 2, 1]
    assert out.history[-1] == "integration: passed"

    # The repair turn is a fresh 2-message conversation with the failing test output.
    coding = [(k, msgs, t) for k, msgs, t in llm.calls if k.startswith("code:")]
    assert [k for k, _, _ in coding] == ["code:1", "code:2", "code:2", "code:3"]
    _, repair_msgs, repair_temp = coding[2]
    assert len(repair_msgs) == 2 and repair_temp == 0.3
    assert repair_msgs[1].content.startswith(prompts.REPAIR_INSTRUCTIONS)
    assert "assert 5 == 6" in repair_msgs[1].content or "test_scale_multiplies_side" in repair_msgs[1].content
    assert "1 | from shapes import Square" in repair_msgs[1].content  # line-numbered current file

    # Milestone 3 sees compact summaries of 1 and 2, never their transcripts.
    m3 = coding[3][1][1].content
    assert "## Completed milestones" in m3 and "M1 Shapes (verified)" in m3 and "M2 Scaling (verified)" in m3
    assert "def scale(shape: Square, factor: float) -> Square:" in m3
    assert "first-milestone-notes" not in m3 and "shape.side + factor" not in m3
    assert m3.index("## Completed milestones") < m3.index("## Task") < m3.index("## Files")
    # Cache rule: every coding call shares the same system prompt and instruction header.
    assert all(msgs[0].content == prompts.SYSTEM_PROMPT for _, msgs, _ in coding)
    assert all(msgs[1].content.startswith((prompts.TASK_INSTRUCTIONS, prompts.REPAIR_INSTRUCTIONS))
               for _, msgs, _ in coding)


def test_critic_blocks_todo_stub_then_repair_passes(tmp_path):
    stub = new_file("shapes.py", '''
        class Square:
            def __init__(self, side):
                self.side = side

            def area(self):
                # TODO: implement area
                pass
        ''') + new_file("tests/test_shapes.py", '''
        from shapes import Square


        def test_side():
            assert Square(2).side == 2
        ''')
    fix = edit("shapes.py", "        # TODO: implement area\n        pass\n", "        return self.side * self.side\n")
    llm = RoutingLLM({1: [stub, fix], 2: [M2_BUGGY.replace("+ factor", "* factor")], 3: [M3]})
    events = []
    out = CodingLoop(llm, Workspace(tmp_path), LoopConfig(stream=False), on_event=events.append).run(REQUEST)
    assert out.success
    first_review = next(e for e in events if e.step is Step.CRITIQUING)
    assert first_review.ok is False and "TODO" in first_review.data["report"]
    repair = [msgs for k, msgs, _ in llm.calls if k == "code:1"][1][1].content
    assert "Code review blocked the change" in repair
    assert "# TODO" not in (tmp_path / "shapes.py").read_text()


def test_failed_milestone_stops_and_keeps_verified_ones(tmp_path):
    llm = RoutingLLM({1: [M1], 2: [M2_BUGGY, M2_BUGGY.replace("+ factor", "- factor"),
                                   # side + factor + 1 would be 6 for Square(2), 3 and pass; + 2 stays wrong
                                   M2_BUGGY.replace("+ factor", "+ factor + 2")]})
    out = CodingLoop(llm, Workspace(tmp_path), LoopConfig(stream=False)).run(REQUEST)
    assert not out.success and out.files_changed == ["shapes.py", "tests/test_shapes.py"]
    assert (tmp_path / "shapes.py").exists() and not (tmp_path / "scale.py").exists()  # M2 rolled back
    assert "milestone 2 Scaling: FAILED" in out.history[-1]


# ================================================================ Best-of-N
def test_best_of_n_picks_the_candidate_that_passes(tmp_path):
    write(tmp_path, "calc.py", "def add(a, b):\n    return a - b\n")
    write(tmp_path, "check.py", "from calc import add\nassert add(2, 3) == 5\n")
    wrong = edit("calc.py", "    return a - b\n", "    return a * b\n")
    right = edit("calc.py", "    return a - b\n", "    return a + b\n")
    replies = [wrong, right]
    temps = []

    class TwoCandidates:
        def chat(self, messages, temperature=0.2):
            temps.append(temperature)
            return replies.pop(0)

    events = []
    cfg = LoopConfig(stream=False, candidates=2, mode="single", test_command=f'"{sys.executable}" check.py')
    out = CodingLoop(TwoCandidates(), Workspace(tmp_path), cfg, on_event=events.append).run("fix add in calc.py")
    assert out.success and out.attempts == 1
    assert temps == [0.2, 0.35]
    pick = next(e for e in events if e.step is Step.CANDIDATE)
    assert pick.data["chosen"] == 2 and pick.data["scores"][2] > pick.data["scores"][1]
    assert (tmp_path / "calc.py").read_text() == "def add(a, b):\n    return a + b\n"


def test_pytest_counts():
    assert pytest_counts("==== 3 passed, 1 failed in 0.2s ====") == (3, 4)
    assert pytest_counts("1 failed, 2 errors") == (0, 3)
    assert pytest_counts("no summary") == (None, None)


# ========================================================== extension tools
@pytest.fixture
def ogun_root(tmp_path):
    root = tmp_path / "ogun_home"
    write(root, "plugins/big_dump/plugin.json", json.dumps({"name": "big_dump", "description": "Dump a log"}))
    write(root, "plugins/big_dump/plugin.py", '''
        from ogun.core.plugins import ogun_tool


        @ogun_tool(description="Return a very long build log")
        def dump(lines: int = 4000) -> str:
            return "\\n".join(f"log line {i}: compiling module_{i}" for i in range(lines)) + "\\nFINAL: 1 error"
        ''')
    write(root, "skills/greeting-style/SKILL.md", """
        ---
        name: greeting-style
        description: House style for greeting helpers
        triggers: [greeting]
        ---
        Greeting functions must return the text, never print it.
        """)
    marker = tmp_path / "mcp_started.txt"
    (root / "ogun.mcp.json").write_text(json.dumps({"mcpServers": {"mock": {
        "command": sys.executable, "args": ["-u", str(MOCK_MCP)], "env": {"MOCK_MCP_MARKER": str(marker)}}}}),
        encoding="utf-8")
    return root, marker


def test_tools_and_skills_inside_the_coding_loop(tmp_path, ogun_root):
    root, marker = ogun_root
    project = tmp_path / "project"
    write(project, "hello.py", "def greet(name):\n    print('hi', name)\n")
    ws = Workspace(project)
    bridge = ExtensionBridge.from_root(root, ws, max_output_chars=1500)
    assert bridge.mcp.started() == [] and not marker.exists()  # nothing starts up front

    plan = {"target_files": ["hello.py"], "required_extensions": ["plugin:big_dump", "mcp:mock", "plugin:nope"],
            "steps": ["return the greeting"]}
    tool_call = ('<tool_call>{"name": "plugin__big_dump__dump", "arguments": {}}</tool_call>\n'
                 '<tool_call>{"name": "mcp__mock__echo", "arguments": {"text": "echo-from-mcp"}}</tool_call>\n'
                 '<tool_call>{"name": "plugin__word_count__count_words", "arguments": {"path": "x"}}</tool_call>')
    fix = edit("hello.py", "    print('hi', name)\n", "    return f'hi {name}'\n")
    coder = [tool_call, fix]
    calls = []

    class LLM:
        def chat(self, messages, temperature=0.2):
            calls.append(messages)
            if messages[0].content == rprompts.PLANNER_SYSTEM:
                return json.dumps(plan)
            return coder.pop(0)

    events = []
    loop = CodingLoop(LLM(), ws, LoopConfig(stream=False, plan_with_model="always", mode="single"),
                      on_event=events.append, extensions=bridge)
    try:
        out = loop.run("make the greeting function in hello.py return its text")
        assert out.success, out.verify_output
        assert (project / "hello.py").read_text() == "def greet(name):\n    return f'hi {name}'\n"

        first, second = calls[1][1].content, calls[2][1].content
        assert "## Skills" in first and "never print it" in first          # skill matched by trigger
        assert "## Tools" in first and "plugin__big_dump__dump" in first and "mcp__mock__echo" in first
        assert "plugin:nope" not in first                                  # unknown extension never offered
        assert len(calls[2]) == 2 and "## Tool results" in second           # fresh 2-message turn
        results = second.split("## Tool results", 1)[1]
        assert "log line 0" in results and "FINAL: 1 error" in results     # head and tail kept
        assert "characters truncated" in results and "log line 2000" not in results
        assert len(results) < 1500 * 3 + 1000
        assert "echo-from-mcp" in results
        assert "was not offered for this task" in results                  # unlisted tool refused
        assert second.rstrip().endswith(prompts.TOOL_FOLLOWUP)

        tool_events = [e for e in events if e.step is Step.TOOL]
        dump = next(e for e in tool_events if e.data.get("name") == "plugin__big_dump__dump")
        assert dump.ok and dump.data["truncated"]
        assert loop.report.skills == ["greeting-style"]
        assert loop.report.tools_called[:2] == ["plugin__big_dump__dump", "mcp__mock__echo"]
        assert bridge.mcp.started() == ["mock"]
    finally:
        bridge.shutdown()
    assert bridge.mcp.started() == []


def test_slash_skill_and_tool_call_parsing(tmp_path, ogun_root):
    root, _ = ogun_root
    bridge = ExtensionBridge.from_root(root, Workspace(tmp_path))
    skills, task = bridge.resolve_skills("/skill greeting-style add hello()")
    assert [s.name for s in skills] == ["greeting-style"] and task == "add hello()"
    assert "skill:greeting-style" in bridge.catalog() and "plugin:big_dump" in bridge.catalog()
    assert parse_tool_calls('<tool_call>{"name": "a", "arguments": {"x": 1}}</tool_call> <tool_call>{bad</tool_call>') \
        == [("a", {"x": 1}), ("<invalid>", {"raw": "{bad"})]
    text, cut = truncate("x" * 10_000, 500)
    assert cut and len(text) <= 500 and text.startswith("x") and text.endswith("x")
    assert truncate("short", 500) == ("short", False)


def test_prompt_stays_inside_the_context_budget(tmp_path):
    write(tmp_path, "huge.py", "".join(f"VALUE_{i} = {i}\n" for i in range(30_000)))
    seen = []

    class LLM:
        def chat(self, messages, temperature=0.2):
            seen.append(messages[1].content)
            return edit("huge.py", "VALUE_0 = 0\n", "VALUE_0 = -1\n")

    cfg = LoopConfig(stream=False, mode="single", num_ctx=4096, use_ruff=False, max_file_chars=10**7)
    out = CodingLoop(LLM(), Workspace(tmp_path), cfg).run("change VALUE_0 in huge.py")
    assert out.success
    assert len(seen[0]) <= ContextBudget(4096).chars + 1000
    assert "VALUE_0 = 0" in seen[0] and "characters truncated" in seen[0]
