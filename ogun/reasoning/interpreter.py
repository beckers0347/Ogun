"""Turn a task or a large, vague request into a ProjectSpecification.

The model drafts the spec; this module then enforces the rules the model may
miss: no placeholder deliverables, ordered subsystems, sequential milestones
sized to the context window, and end-to-end integration checks. When no model
is available or its JSON is unusable, a deterministic decomposition is used, so
a request never comes back empty.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from ogun.core.llm_client import ChatModel
from ogun.core.types import Message

from . import prompts
from .schema import Milestone, ProjectSpecification, Subsystem, extract_json

PLACEHOLDER = re.compile(r"\b(todo|fixme|tbd|placeholder|stub|mock(ed)?|dummy|fake)\b|not\s+implemented", re.I)
_BIG_SIGNALS = re.compile(
    r"\b(build|create|make|write|develop)\b.{0,40}\b(program|app|application|tool|system|platform|engine|"
    r"editor|game|suite|pipeline|framework|service)\b", re.I)
_SPLIT = re.compile(r"\s*(?:,|;|\band then\b|\bplus\b|\bas well as\b|\band\b)\s*", re.I)
_LEAD = re.compile(r"^(?:build|create|make|write|develop|give)\s+(?:me\s+)?(?:a|an)\s+\w+(?:\s+\w+)?\s+"
                   r"(?:that|which|to)\s+(?:can\s+)?", re.I)
_TAIL = re.compile(r"\s+(?:for|in|with|using)\s+.+$", re.I)


_QUESTION = re.compile(
    r"^\s*(?:what|why|how|when|where|which|who|whose|is|are|was|were|does|do|did|can|could|should|would|"
    r"will|explain|describe|tell me|summari[sz]e|compare|walk me through|help me understand|what's|whats)\b",
    re.I)
_ASK_TO_DO = re.compile(r"^\s*(?:can|could|would|will)\s+you\b|^\s*(?:please\s+)?(?:can|could)\s+u\b", re.I)
_EDIT_VERB = re.compile(
    r"\b(?:add|create|write|make|build|implement|fix|change|edit|update|refactor|rename|remove|delete|"
    r"replace|generate|convert|port|migrate|rewrite|modify|insert|patch|set\s+up|scaffold)\b", re.I)
_IMPERATIVE = re.compile(r"^\s*(?:please\s+|then\s+|and\s+|now\s+)*" + _EDIT_VERB.pattern, re.I)
_JOINED_EDIT = re.compile(r"\b(?:and|then|,)\s*(?:please\s+|also\s+)?" + _EDIT_VERB.pattern, re.I)
_SENTENCES = re.compile(r"(?<=[.?!])\s+|\n+")


def wants_answer(request: str) -> bool:
    """True when the user asked a question rather than for a change.

    'What does a decorator do?' and 'How does main.py load plugins?' are questions.
    'Can you add retries to fetch()?', 'Why does test_x fail? Fix it.' and
    'Create todo.py' ask for edits. The coding loop answers questions in prose
    instead of demanding SEARCH/REPLACE blocks for them."""
    text = request.strip()
    if not text:
        return False
    sentences = [s for s in _SENTENCES.split(text) if s.strip()]
    if any(_IMPERATIVE.match(s) for s in sentences) or _JOINED_EDIT.search(text):
        return False  # an instruction anywhere ("... Fix it.", "explain and fix") makes it a task
    if _ASK_TO_DO.match(text):
        return not _EDIT_VERB.search(text)  # "can you add X" is a polite edit request
    if _QUESTION.match(text):
        return True
    return text.endswith("?")  # no instruction anywhere, so the "?" decides


def max_files_for_context(num_ctx: int) -> int:
    """How many files one milestone may touch so source + reply fit the local context."""
    if num_ctx <= 4096:
        return 2
    if num_ctx <= 8192:
        return 3
    return 5


def _slug(text: str) -> str:
    """A valid Python module name: '3D Model' -> 'model_3d'."""
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:32] or "feature"
    if slug[0].isdigit():
        lead, _, rest = slug.partition("_")
        slug = f"{rest}_{lead}" if rest else f"f_{slug}"
    return slug


def capabilities(request: str) -> list[str]:
    """'3D Model, Rig, and Animate Characters for games' -> ['3D Model', 'Rig', 'Animate Characters']."""
    core = _LEAD.sub("", request.strip().rstrip("."))
    core = _TAIL.sub("", core) if len(core.split()) > 3 else core
    parts = [p.strip(" .") for p in _SPLIT.split(core) if p and p.strip(" .")]
    return [p for p in parts if len(p) > 1][:8]


_CODE_FILE = re.compile(r"[\w./\\-]+\.(?:py|pyw|js|mjs|ts|tsx|jsx|rs|go|cs|cpp|cc|cxx|c|h|hpp|java|kt|rb|lua|"
                        r"sh|ps1|php|swift)\b", re.I)
_TEST_FILE = re.compile(r"(?:^|/)(?:tests?/|test_[^/]*$|[^/]*_test\.\w+$)", re.I)
SMALL_TASK_WORDS = 80


def code_files(request: str) -> set[str]:
    """Source files a request names ("todo.py", "src/app.ts"). Data files such as todo.json
    are not code: naming one is a format choice, not another module to build."""
    return {f.replace("\\", "/").lstrip("./").lower() for f in _CODE_FILE.findall(request)}


def classify(request: str) -> str:
    # One named source file is one pass, however many features it lists ("add, list and remove").
    if len(code_files(request)) == 1 and len(request.split()) <= SMALL_TASK_WORDS:
        return "single_step"
    caps = capabilities(request)
    if _BIG_SIGNALS.search(request) and (len(caps) >= 2 or len(request.split()) > 25):
        return "multi_milestone"
    if len(caps) >= 3 or len(request.split()) > 60:
        return "multi_milestone"
    return "single_step"


class GoalInterpreter:
    def __init__(self, llm: ChatModel | None = None, num_ctx: int = 8192, temperature: float = 0.1,
                 retries: int = 1):
        self.llm = llm
        self.max_files = max_files_for_context(num_ctx)
        self.temperature = temperature
        self.retries = retries

    # ------------------------------------------------------------------ main
    def interpret(self, request: str, repo_summary: str = "") -> ProjectSpecification:
        request = request.strip()
        raw = self._ask_model(request, repo_summary) if self.llm else None
        spec = self._from_model(request, raw) if raw else None
        if spec is None:
            spec = self._heuristic(request)
        return self._enforce(spec)

    def _ask_model(self, request: str, repo_summary: str) -> dict | None:
        messages = [Message("system", prompts.INTERPRETER_SYSTEM),
                    Message("user", prompts.interpret_message(request, self.max_files, repo_summary))]
        for _ in range(self.retries + 1):
            reply = self.llm.chat(messages, temperature=self.temperature)
            data = extract_json(reply)
            if data and data.get("milestones") is not None:
                return data
            # Fresh 2-message retry: restate the task, do not grow the conversation.
            messages = [messages[0], Message("user", messages[1].content
                                             + "\n\nYour last reply was not the required JSON object. Reply with JSON only.")]
        return None

    def _from_model(self, request: str, d: dict) -> ProjectSpecification | None:
        try:
            milestones = [Milestone.from_dict(m, i) for i, m in enumerate(d.get("milestones") or [], 1)
                          if isinstance(m, dict)]
            subsystems = [Subsystem.from_dict(s) for s in d.get("subsystems") or []]
        except (TypeError, ValueError, AttributeError):
            return None
        complexity = d.get("complexity") if d.get("complexity") in ("single_step", "multi_milestone") else classify(request)
        return ProjectSpecification(
            request=request, complexity=complexity,
            goal_summary=str(d.get("goal_summary") or request).strip(),
            deliverables=[str(x) for x in d.get("deliverables") or []],
            subsystems=[s for s in subsystems if s.name], milestones=milestones,
            integration_criteria=[str(x) for x in d.get("integration_criteria") or []],
            assumptions=[str(x) for x in d.get("assumptions") or []], source="model")

    # ------------------------------------------------------------- heuristic
    def _heuristic(self, request: str) -> ProjectSpecification:
        complexity = classify(request)
        if complexity == "single_step":
            m = Milestone(1, "Implement the change", request, [request],
                          acceptance=["The change works for normal and edge-case input",
                                      "Syntax, lint and existing tests pass"])
            return ProjectSpecification(request, "single_step", request, [request], [], [m],
                                        ["Existing tests pass after the change"], source="heuristic")

        caps = capabilities(request) or [request]
        subsystems = [Subsystem("core_model", "Shared data structures, file formats and configuration used by "
                                "every other part")]
        for cap in caps:
            subsystems.append(Subsystem(_slug(cap), f"{cap}: complete working implementation", ["core_model"]))
        subsystems.append(Subsystem("app_cli", "Command-line entry point that runs each capability end to end",
                                    [s.name for s in subsystems]))

        milestones = [Milestone(1, "Foundation", "Project layout, core data model, save/load, and a test harness",
                                ["Package skeleton with a runnable entry point", "Core data model with save/load",
                                 "Unit tests for the data model"],
                                ["pyproject.toml", "app/model.py", "tests/test_model.py"],
                                ["Data model round-trips through save and load", "Test suite runs green"])]
        for cap in caps:
            slug = _slug(cap)
            milestones.append(Milestone(
                len(milestones) + 1, cap, f"Working {cap} built on the core model",
                [f"{cap} implemented end to end on real data", f"Tests covering {cap} including edge cases"],
                [f"app/{slug}.py", f"tests/test_{slug}.py"],
                [f"{cap} produces valid output that the core model can load", "New and existing tests pass"],
                [1]))
        milestones.append(Milestone(
            len(milestones) + 1, "Integration", "One command runs the whole pipeline and writes the final output",
            ["CLI that chains every capability", "End-to-end test on a sample input"],
            ["app/cli.py", "tests/test_end_to_end.py"],
            ["The pipeline command exits 0 and writes a valid output file"],
            [m.id for m in milestones]))
        criteria = [f"Running the app performs '{c}' and its output loads without errors" for c in caps]
        criteria += ["The full pipeline runs from one command and exits 0",
                     "All tests pass and no placeholder code remains"]
        return ProjectSpecification(request, "multi_milestone", request,
                                    [f"Working {c}" for c in caps] + ["End-to-end command-line app"],
                                    subsystems, milestones, criteria,
                                    assumptions=["Python 3.10+, local libraries chosen by the researcher"],
                                    source="heuristic")

    # ------------------------------------------------------------- enforce
    def _collapse_one_file_plan(self, spec: ProjectSpecification) -> ProjectSpecification:
        """Milestones that all build the same source file are one job. Splitting them makes a
        small model write the whole file in milestone 1 anyway, then fail that milestone's
        narrower acceptance; one pass with every acceptance criterion is faster and safer."""
        if spec.complexity != "multi_milestone" or len(spec.milestones) < 2:
            return spec
        if any(not m.files_hint for m in spec.milestones):
            return spec  # the model did not say which files: keep its plan
        sources = {f.replace("\\", "/").lstrip("./").lower() for m in spec.milestones for f in m.files_hint
                   if not _TEST_FILE.search(f.replace("\\", "/"))}
        if len(sources) > 1:
            return spec
        files = list(dict.fromkeys(f for m in spec.milestones for f in m.files_hint))
        deliverables = list(dict.fromkeys(d for m in spec.milestones for d in m.deliverables))
        acceptance = list(dict.fromkeys(a for m in spec.milestones for a in m.acceptance))
        spec.milestones = [Milestone(1, "Implement", spec.goal_summary or spec.request,
                                     deliverables or list(spec.deliverables), files, acceptance)]
        spec.complexity = "single_step"
        spec.assumptions.append(f"{len(sources) or 1} source file: built in one pass, not in milestones")
        return spec

    def _enforce(self, spec: ProjectSpecification) -> ProjectSpecification:
        spec = self._collapse_one_file_plan(spec)
        constraint = "No '# TODO' stubs, mock data or placeholder functions: every deliverable must work."
        if constraint not in spec.constraints:
            spec.constraints.insert(0, constraint)
        spec.deliverables = [d for d in spec.deliverables if not PLACEHOLDER.search(d)] or [spec.goal_summary]
        spec.subsystems = order_subsystems(spec.subsystems)

        milestones: list[Milestone] = []
        for m in spec.milestones or [Milestone(1, "Implement", spec.goal_summary, list(spec.deliverables))]:
            m.deliverables = [d for d in m.deliverables if not PLACEHOLDER.search(d)] or [m.goal or m.title]
            m.title = m.title or m.goal[:60] or f"Milestone {len(milestones) + 1}"
            if not m.acceptance:
                m.acceptance = ["Deliverables work on real input", "Syntax, lint and tests pass"]
            milestones.extend(self._split(m))
        # Renumber 1..n and remap dependencies so they only point backwards.
        old_to_new: dict[int, int] = {}
        for new_id, m in enumerate(milestones, 1):
            old_to_new.setdefault(m.id, new_id)
            m.id = new_id
        for m in milestones:
            m.depends_on = sorted({old_to_new.get(d, d) for d in m.depends_on if old_to_new.get(d, d) < m.id})
        spec.milestones = milestones
        if spec.complexity == "single_step" and len(milestones) > 1:
            spec.complexity = "multi_milestone"
        if not spec.integration_criteria:
            spec.integration_criteria = ["The delivered software runs end to end and its outputs are valid"]
        return spec

    def _split(self, m: Milestone) -> list[Milestone]:
        """Split a milestone whose file list exceeds the per-milestone budget."""
        if len(m.files_hint) <= self.max_files:
            return [m]
        parts = []
        files = m.files_hint
        chunks = [files[i:i + self.max_files] for i in range(0, len(files), self.max_files)]
        for i, chunk in enumerate(chunks, 1):
            part = Milestone(m.id, f"{m.title} (part {i}/{len(chunks)})", m.goal,
                             m.deliverables if i == len(chunks) else [f"{m.goal}: {', '.join(chunk)}"],
                             chunk, m.acceptance if i == len(chunks) else ["Files compile and their tests pass"],
                             list(m.depends_on))
            parts.append(part)
        return parts


def order_subsystems(subsystems: Sequence[Subsystem]) -> list[Subsystem]:
    """Topological order (stable); unknown or cyclic dependencies are dropped, never fatal."""
    by_name = {s.name: s for s in subsystems}
    ordered: list[Subsystem] = []
    state: dict[str, int] = {}  # 1 visiting, 2 done

    def visit(s: Subsystem) -> None:
        if state.get(s.name) == 2:
            return
        if state.get(s.name) == 1:
            return  # cycle: break it here
        state[s.name] = 1
        for dep in s.depends_on:
            if dep in by_name and dep != s.name:
                visit(by_name[dep])
        state[s.name] = 2
        ordered.append(s)

    for s in subsystems:
        visit(s)
    position = {s.name: i for i, s in enumerate(ordered)}
    for s in ordered:
        s.depends_on = [d for d in s.depends_on if d in position and position[d] < position[s.name]]
    return ordered
