"""Pre-edit planning: decide what changes and how it is proven before any code is written.

Caller impacts are supplied by the caller (the coding layer owns the repo map);
this module never imports ``ogun.coding``. The model drafts the plan with a
byte-identical system prompt; the result is then checked against the workspace
and merged with deterministic defaults, so a plan always comes back.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from ogun.core.llm_client import ChatModel
from ogun.core.mcp import MCPRegistry
from ogun.core.plugins import PluginRegistry
from ogun.core.skills import SkillRegistry
from ogun.core.types import Message
from ogun.core.workspace import Workspace, WorkspaceError

from . import prompts
from .schema import ExecutionPlan, Milestone, ResearchBrief, extract_json

_PATH = re.compile(r"(?<![\w/.-])([\w.-]+(?:/[\w.-]+)*\.(?:py|pyi|md|json|toml|yaml|yml|txt|cfg|ini|js|ts|html|css))\b")

EDGE_HINTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(file|path|load|save|read|write|open)\b", re.I),
     "Missing, empty or unreadable files; paths with spaces and non-ASCII characters"),
    (re.compile(r"\b(parse|input|arg|flag|option|user)\b", re.I), "Empty, malformed or unexpected input values"),
    (re.compile(r"\b(list|items|array|batch|collection)\b", re.I), "Empty collections and single-element collections"),
    (re.compile(r"\b(number|count|size|index|range|divide|ratio)\b", re.I), "Zero, negative and boundary values"),
    (re.compile(r"\b(network|http|api|request|download|server)\b", re.I), "Timeouts, connection errors and non-200 replies"),
    (re.compile(r"\b(thread|async|concurren\w*|parallel)\b", re.I), "Concurrent access and cancellation"),
    (re.compile(r"\b(unicode|text|string|encod\w*)\b", re.I), "Non-ASCII text and mixed line endings"),
)


class ExecutionPlanner:
    def __init__(self, llm: ChatModel | None = None, workspace: Workspace | None = None,
                 skills: SkillRegistry | None = None, plugins: PluginRegistry | None = None,
                 mcp: MCPRegistry | None = None, temperature: float = 0.1):
        self.llm = llm
        self.ws = workspace
        self.skills, self.plugins, self.mcp = skills, plugins, mcp
        self.temperature = temperature

    # ------------------------------------------------------------- helpers
    def _extensions_catalog(self) -> tuple[str, set[str]]:
        names: set[str] = set()
        lines: list[str] = []
        if self.skills is not None:
            for h in self.skills.headers.values():
                names.add(f"skill:{h.name}")
                lines.append(f"- skill:{h.name}: {h.description}")
        if self.plugins is not None:
            for n in self.plugins.names:
                names.add(f"plugin:{n}")
                lines.append(f"- plugin:{n}: {self.plugins.manifests[n].description}")
        if self.mcp is not None:
            for n in self.mcp.enabled():
                names.add(f"mcp:{n}")
                lines.append(f"- mcp:{n}")
        return "\n".join(lines), names

    def _inside(self, rel: str) -> bool:
        if self.ws is None:
            return not rel.startswith(("/", "\\")) and ".." not in rel.replace("\\", "/").split("/")
        try:
            self.ws.resolve(rel)
            return True
        except WorkspaceError:
            return False

    # ---------------------------------------------------------------- main
    def plan(self, task: str | Milestone, context_files: dict[str, str] | None = None,
             caller_impacts: Sequence[str] = (), brief: ResearchBrief | None = None) -> ExecutionPlan:
        milestone = task if isinstance(task, Milestone) else None
        text = (f"{task.title}: {task.goal}\nDeliverables:\n" + "\n".join(f"- {d}" for d in task.deliverables)
                if milestone else str(task))
        context_files = context_files or {}
        catalog, known = self._extensions_catalog()
        if brief is not None:
            text += "\n\nImplementation choices:\n" + brief.summary()

        drafted = None
        if self.llm is not None:
            context = "\n\n".join(f"### {p}\n```\n{c}\n```" for p, c in sorted(context_files.items()))
            acceptance = "\n".join(f"- {a}" for a in milestone.acceptance) if milestone else ""
            msg = prompts.plan_message(text, context, "\n".join(caller_impacts), catalog, acceptance)
            reply = self.llm.chat([Message("system", prompts.PLANNER_SYSTEM), Message("user", msg)],
                                  temperature=self.temperature)
            drafted = extract_json(reply)

        fallback = self._heuristic(text, milestone, context_files, caller_impacts, known)
        if not drafted:
            return fallback
        return self._merge(drafted, fallback, known, text)

    def _heuristic(self, text: str, milestone: Milestone | None, context_files: dict[str, str],
                   impacts: Sequence[str], known: set[str]) -> ExecutionPlan:
        targets: list[str] = list(milestone.files_hint) if milestone else []
        for path in _PATH.findall(text):
            if path not in targets:
                targets.append(path)
        if not targets:
            targets = sorted(context_files)
        edge = [hint for rx, hint in EDGE_HINTS if rx.search(text)] or ["Empty and malformed input"]
        exts: list[str] = []
        if self.skills is not None:
            exts += [f"skill:{m.header.name}" for m in self.skills.match(text, limit=2)]
        verify = ["Syntax and compile check on every changed Python file", "ruff (error rules) on changed files"]
        has_tests = self.ws is not None and any((self.ws.root / d).is_dir() for d in ("tests", "test"))
        if has_tests or any("test" in t for t in targets):
            verify.append("python -m pytest -q")
        if milestone:
            verify += milestone.acceptance
        steps = [f"Edit {t}" if t in context_files else f"Create {t}" for t in targets]
        return ExecutionPlan(text, [t for t in targets if self._inside(t)], list(impacts), edge,
                             [e for e in exts if e in known], _dedupe(verify), steps, source="heuristic")

    def _merge(self, d: dict, fallback: ExecutionPlan, known: set[str], text: str) -> ExecutionPlan:
        def strs(key: str) -> list[str]:
            v = d.get(key) or []
            return [str(x).strip() for x in (v if isinstance(v, list) else [v]) if str(x).strip()]

        targets = [t.replace("\\", "/") for t in strs("target_files")]
        rejected = [t for t in targets if not self._inside(t)]
        targets = [t for t in targets if t not in rejected] or fallback.target_files
        exts = [e for e in strs("required_extensions") if e in known]  # never invent extensions
        plan = ExecutionPlan(
            task=text, target_files=_dedupe(targets),
            caller_impacts=_dedupe(strs("caller_impacts") + fallback.caller_impacts),
            edge_cases=strs("edge_cases") or fallback.edge_cases,
            required_extensions=_dedupe(exts + fallback.required_extensions),
            verification_steps=_dedupe(fallback.verification_steps[:2] + strs("verification_steps")
                                       + fallback.verification_steps[2:]),
            steps=strs("steps") or fallback.steps, source="model")
        if rejected:
            plan.edge_cases.append(f"Ignored paths outside the project: {', '.join(rejected)}")
        return plan


def _dedupe(items: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(i for i in items if i))
