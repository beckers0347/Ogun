"""Structured outputs of the reasoning layer, with tolerant constructors for model JSON."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Complexity = Literal["single_step", "multi_milestone"]
Severity = Literal["blocker", "warning"]

_FENCE = re.compile(r"```(?:json)?[ \t]*\n?(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_json(text: str) -> dict[str, Any] | None:
    """First JSON object in a model reply: fenced block, whole text, or scanned ``{...}``."""
    if not text:
        return None
    candidates = [m.group(1) for m in _FENCE.finditer(text)] + [text]
    for cand in candidates:
        try:
            value = json.loads(cand.strip())
        except (ValueError, TypeError):
            continue
        if isinstance(value, dict):
            return value
    # Scan from every '{' using raw_decode so prose mentioning '{x}' before the JSON does not break parsing.
    decoder = json.JSONDecoder()
    pos = 0
    while True:
        idx = text.find("{", pos)
        if idx == -1:
            break
        try:
            value, _ = decoder.raw_decode(text, idx)
        except (ValueError, TypeError):
            pos = idx + 1
            continue
        if isinstance(value, dict):
            return value
        pos = idx + 1
    return None


def _strs(value: Any) -> list[str]:
    if value is None or isinstance(value, dict):
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    return [str(v).strip() for v in value if str(v).strip()]


def _parse_int_id(raw: Any, default: int) -> int:
    if isinstance(raw, bool) or raw is None:
        return default
    if isinstance(raw, int):
        return raw
    m = re.search(r"\d+", str(raw))
    return int(m.group(0)) if m else default


@dataclass
class Subsystem:
    name: str
    purpose: str
    depends_on: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: Any) -> Subsystem:
        if isinstance(d, str):
            return cls(d.strip(), "")
        if not isinstance(d, dict):
            return cls("", "")
        return cls(str(d.get("name", "")).strip(), str(d.get("purpose", "")).strip(), _strs(d.get("depends_on")))


@dataclass
class Milestone:
    id: int
    title: str
    goal: str
    deliverables: list[str] = field(default_factory=list)
    files_hint: list[str] = field(default_factory=list)
    acceptance: list[str] = field(default_factory=list)
    depends_on: list[int] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict[str, Any], default_id: int) -> Milestone:
        raw_deps = d.get("depends_on")
        if raw_deps is None:
            dep_items: list[Any] = []
        elif isinstance(raw_deps, (list, tuple, set)):
            dep_items = list(raw_deps)
        else:
            dep_items = [raw_deps]
        deps = []
        for x in dep_items:
            val = _parse_int_id(x, -1)
            if val >= 0:
                deps.append(val)
        mid = _parse_int_id(d.get("id"), default_id)
        return cls(mid or default_id, str(d.get("title", "")).strip(),
                   str(d.get("goal", "")).strip(), _strs(d.get("deliverables")), _strs(d.get("files_hint")),
                   _strs(d.get("acceptance")), deps)


@dataclass
class ProjectSpecification:
    request: str
    complexity: Complexity
    goal_summary: str
    deliverables: list[str]
    subsystems: list[Subsystem]
    milestones: list[Milestone]
    integration_criteria: list[str]
    constraints: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    source: str = "model"  # "model" or "heuristic"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LibraryChoice:
    subsystem: str
    choice: str            # what to build with (always set)
    kind: str              # "requested", "installed", "stdlib", "executable" or "fallback"
    alternatives: list[str] = field(default_factory=list)
    install_hint: str = ""  # better option that is not installed yet
    notes: str = ""


@dataclass
class ResearchBrief:
    environment: dict[str, Any]
    choices: list[LibraryChoice]
    mcp_servers: list[str] = field(default_factory=list)
    mcp_tools: list[str] = field(default_factory=list)
    plugins: list[str] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def choice_for(self, subsystem: str) -> LibraryChoice | None:
        exact = next((c for c in self.choices if c.subsystem == subsystem), None)
        if exact is not None:
            return exact
        norm = subsystem.strip().lower().replace("-", "_")
        return next((c for c in self.choices if c.subsystem.strip().lower().replace("-", "_") == norm), None)

    def summary(self) -> str:
        def hint(c: LibraryChoice) -> str:
            if not c.install_hint:
                return ""
            return f"; install: {c.install_hint}" if c.kind == "requested" else f"; better: {c.install_hint}"
        lines = [f"- {c.subsystem}: {c.choice} ({c.kind}){hint(c)}" for c in self.choices]
        return "\n".join(lines)


@dataclass
class ExecutionPlan:
    task: str
    target_files: list[str]
    caller_impacts: list[str]
    edge_cases: list[str]
    required_extensions: list[str]
    verification_steps: list[str]
    steps: list[str] = field(default_factory=list)
    source: str = "model"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Issue:
    severity: Severity
    kind: str
    message: str
    file: str = ""
    line: int = 0


@dataclass
class Critique:
    issues: list[Issue]

    @property
    def approved(self) -> bool:
        return not any(i.severity == "blocker" for i in self.issues)

    @property
    def blockers(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "blocker"]

    def report(self) -> str:
        if not self.issues:
            return "no issues"
        return "\n".join(f"[{i.severity}] {i.kind}: {i.message}" + (f" ({i.file}:{i.line})" if i.file else "")
                         for i in self.issues)
