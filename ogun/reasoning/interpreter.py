"""Turn a task or a large, vague request into a ProjectSpecification.

The model drafts the spec; this module then enforces the rules the model may
miss: no placeholder deliverables, ordered subsystems, sequential milestones
sized to the context window, and end-to-end integration checks. When no model
is available or its JSON is unusable, a deterministic decomposition is used, so
a request never comes back empty.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from ogun.core.llm_client import ChatModel
from ogun.core.types import Message

from . import prompts
from .schema import Milestone, ProjectSpecification, Subsystem, extract_json

PLACEHOLDER = re.compile(
    r"(?:^|\s)#?\s*(?:TODO|FIXME|TBD)\b(?:\s*[:(\-])"
    r"|\b(?:fixme|tbd)\b"
    r"|\b(?:placeholder|stub(?:bed)?|dummy|fake)\s+(?:code|func\w*|impl\w*|data|module|loader|service|value|response)\b"
    r"|\bmock(?:ed)?\s+(?:data|impl\w*|loader|service|response)\b"
    r"|not\s+implemented",
    re.I,
)
_BIG_SIGNALS = re.compile(
    r"\b(build|create|make|write|develop)\b.{0,40}\b(program|app|application|tool|system|platform|engine|"
    r"editor|game|suite|pipeline|framework|service)\b", re.I)
_SPLIT = re.compile(r"\s*(?:,|;|\band then\b|\bplus\b|\bas well as\b|\band\b)\s*", re.I)
_LEAD = re.compile(r"^(?:build|create|make|write|develop|give)\s+(?:me\s+)?(?:a|an)\s+\w+(?:\s+\w+)?\s+"
                   r"(?:that|which|to)\s+(?:can\s+)?", re.I)
# Strip only short trailing qualifiers (e.g. "for games", "in Python"), never comma-separated capabilities.
_TAIL = re.compile(r"\s+(?:for|in|with|using)\s+[^,;\n]{1,32}$", re.I)


_QUESTION = re.compile(
    r"^\s*(?:what|why|how|when|where|which|who|whose|is|are|was|were|does|do|did|can|could|should|would|"
    r"will|explain|describe|tell me|summari[sz]e|compare|walk me through|help me understand|what's|whats)(?!\.\w)\b",
    re.I)
_LEADING_FILENAME = re.compile(r"^\s*[\w./\\-]+\.[A-Za-z0-9]{1,6}\b")
_CONCEPTUAL_Q = re.compile(
    r"^\s*(?:what(?:'s|\s+is|\s+are)\s+the\s+difference\s+between|explain\s+(?:the\s+difference|how|why)|"
    r"how\s+(?:does|do|did)\b|compare\s+\w+\s+(?:and|vs\.?)\s+\w+)",
    re.I,
)
_ASK_TO_DO = re.compile(r"^\s*(?:can|could|would|will)\s+(?:you|we)\b|^\s*(?:please\s+)?(?:can|could)\s+u\b", re.I)
_EDIT_VERB = re.compile(
    r"\b(?:add|create|write|make|build|implement|fix|change|edit|update|refactor|rename|remove|delete|"
    r"replace|generate|convert|port|migrate|rewrite|modify|insert|patch|set\s+up|scaffold|"
    r"debug|optimi[sz]e|extract|split|inline|simplify|consolidate|support|handle|ensure|resolve|"
    r"prevent|validate|clean\s+up|wire|expose|extend|enable|disable)\b", re.I)
_IMPERATIVE = re.compile(r"^\s*(?:please\s+|then\s+|and\s+|now\s+)*" + _EDIT_VERB.pattern, re.I)
_JOINED_EDIT = re.compile(r"(?:[;,]\s*|\b(?:and|then)\b\s+)(?:please\s+|also\s+)?" + _EDIT_VERB.pattern, re.I)
_SENTENCES = re.compile(r"(?<=[.?!;])\s+|\n+")
# "can you look at the report script, numbers seem off": a complaint about their code, not a question.
_COMPLAINT = re.compile(
    r"\b(?:(?:seems?|looks?|is|are|feels?|goes|went|comes?\s+out)\s+(?:\w+\s+)?(?:off|wrong|broken|buggy|messed\s+up)|"
    r"(?:doesn'?t|does\s+not|don'?t|isn'?t|not|won'?t)\s+work(?:ing)?|(?:keeps?|is)\s+(?:crash|fail|break|freez)\w*)\b", re.I)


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
    if any(_IMPERATIVE.match(s) for s in sentences):
        return False
    if _CONCEPTUAL_Q.match(text):
        # Pure conceptual question ("What is the difference between delete and remove?") stays an answer
        # unless a later sentence explicitly gives an imperative command (checked above).
        return True
    if _JOINED_EDIT.search(text):
        return False  # an instruction anywhere ("... Fix it.", "explain and fix") makes it a task
    if _ASK_TO_DO.match(text):
        return not (_EDIT_VERB.search(text) or _COMPLAINT.search(text))  # "can you add X" is a polite edit request
    if _LEADING_FILENAME.match(text):
        return False  # e.g. "summarize.py crashes on BOM files" is a coding task, never a summarize-question
    if _QUESTION.match(text):
        return True
    return text.endswith("?")  # no instruction anywhere, so the "?" decides


def max_files_for_context(num_ctx: int) -> int:
    """How many files one milestone may touch so source + reply fit the local context."""
    if num_ctx <= 4096:
        return 2
    if num_ctx <= 8192:
        return 3
    if num_ctx <= 16384:
        return 5
    return 7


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


_CODE_FILE = re.compile(r"[\w./\\-]+\.(?:py|pyw|js|mjs|cjs|ts|tsx|jsx|rs|go|cs|cpp|cc|cxx|c|h|hpp|hh|hxx|"
                        r"java|kt|rb|lua|gd|gdshader|tscn|tres|hlsl|glsl|wgsl|html|htm|css|sh|ps1|php|swift)\b", re.I)
_TEST_FILE = re.compile(r"(?:^|/)(?:tests?/|test_[^/]*$|[^/]*_test\.\w+$)", re.I)
SMALL_TASK_WORDS = 80


SINGLE_FILE_SPEC_WORDS = 350


def code_files(request: str) -> set[str]:
    """Source files a request names ("todo.py", "src/app.ts"). Data files such as todo.json
    are not code: naming one is a format choice, not another module to build."""
    return {f.replace("\\", "/").lstrip("./").lower() for f in _CODE_FILE.findall(request)}


def classify(request: str) -> str:
    named = code_files(request)
    words = len(request.split())
    # One named source file (even with a detailed specification) is built in a single pass.
    if len(named) == 1 and words <= SINGLE_FILE_SPEC_WORDS:
        return "single_step"
    # Focused multi-file refactor/fix naming 2-3 specific files without big-project signals is single_step.
    if 2 <= len(named) <= 3 and words <= SMALL_TASK_WORDS and not _BIG_SIGNALS.search(request):
        return "single_step"
    caps = capabilities(request)
    if _BIG_SIGNALS.search(request) and (len(caps) >= 2 or words > 25):
        return "multi_milestone"
    if len(caps) >= 3 or words > 60:
        return "multi_milestone"
    return "single_step"


SPEC_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "complexity": {"type": "string", "enum": ["single_step", "multi_milestone"]},
        "goal_summary": {"type": "string"},
        "deliverables": {"type": "array", "items": {"type": "string"}},
        "subsystems": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "purpose": {"type": "string"},
                    "depends_on": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["name", "purpose"],
            },
        },
        "milestones": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "title": {"type": "string"},
                    "goal": {"type": "string"},
                    "deliverables": {"type": "array", "items": {"type": "string"}},
                    "files_hint": {"type": "array", "items": {"type": "string"}},
                    "acceptance": {"type": "array", "items": {"type": "string"}},
                    "depends_on": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["title", "goal"],
            },
        },
        "integration_criteria": {"type": "array", "items": {"type": "string"}},
        "assumptions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["complexity", "goal_summary", "milestones"],
}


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
        params = inspect.signature(self.llm.chat).parameters
        accepts_schema = "json_schema" in params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        for _ in range(self.retries + 1):
            kwargs: dict = {"temperature": self.temperature}
            if accepts_schema:
                kwargs["json_schema"] = SPEC_SCHEMA
            reply = self.llm.chat(messages, **kwargs)
            data = extract_json(reply)
            if data and isinstance(data.get("milestones"), list):
                return data
            # Fresh 2-message retry: restate the task, do not grow the conversation.
            messages = [messages[0], Message("user", messages[1].content
                                             + "\n\nYour last reply was not the required JSON object. Reply with JSON only.")]
        return None

    def _from_model(self, request: str, d: dict) -> ProjectSpecification | None:
        from .schema import _strs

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
            deliverables=_strs(d.get("deliverables")),
            subsystems=[s for s in subsystems if s.name], milestones=milestones,
            integration_criteria=_strs(d.get("integration_criteria")),
            constraints=_strs(d.get("constraints")),
            assumptions=_strs(d.get("assumptions")), source="model")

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
        if len(sources) != 1:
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
        split_prev_link: list[bool] = []
        for m in spec.milestones or [Milestone(1, "Implement", spec.goal_summary, list(spec.deliverables))]:
            m.deliverables = [d for d in m.deliverables if not PLACEHOLDER.search(d)] or [m.goal or m.title]
            m.title = m.title or m.goal[:60] or f"Milestone {len(milestones) + 1}"
            if not m.acceptance:
                m.acceptance = ["Deliverables work on real input", "Syntax, lint and tests pass"]
            parts = self._split(m)
            for idx, part in enumerate(parts):
                milestones.append(part)
                split_prev_link.append(idx > 0)
        # Renumber 1..n; map each original milestone ID to its LAST split part so downstream milestones
        # wait for all parts, and chain split parts sequentially (part k depends on part k-1).
        old_to_new: dict[int, int] = {}
        for new_id, m in enumerate(milestones, 1):
            old_to_new[m.id] = new_id
            m.id = new_id
        for i, m in enumerate(milestones):
            mapped = {old_to_new[d] for d in m.depends_on if d in old_to_new and old_to_new[d] < m.id}
            if split_prev_link[i] and i > 0:
                mapped.add(milestones[i - 1].id)
            m.depends_on = sorted(mapped)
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


@dataclass(frozen=True)
class ArchitectureContract:
    """Compact global interface & invariant contract shared across every milestone."""

    goal: str
    subsystems: list[str] = field(default_factory=list)
    interfaces: list[str] = field(default_factory=list)
    invariants: list[str] = field(default_factory=list)

    def render(self) -> str:
        parts = [f"Goal: {self.goal}"]
        if self.subsystems:
            parts.append("Subsystems:\n" + "\n".join(f"- {s}" for s in self.subsystems))
        if self.interfaces:
            parts.append("Interfaces:\n" + "\n".join(f"- {i}" for i in self.interfaces))
        if self.invariants:
            parts.append("Invariants:\n" + "\n".join(f"- {inv}" for inv in self.invariants))
        return "\n".join(parts)[:2800]


def draft_contract(spec: ProjectSpecification) -> ArchitectureContract:
    """Synthesize a deterministic, compact global architectural contract from a ProjectSpecification."""
    subs = [f"{s.name}: {s.purpose}" + (f" (depends on: {', '.join(s.depends_on)})" if s.depends_on else "")
            for s in spec.subsystems]
    ifaces: list[str] = []
    for m in spec.milestones:
        if m.files_hint:
            ifaces.append(f"{', '.join(m.files_hint[:4])} -> {m.goal[:120]}")
    invs = list(dict.fromkeys([
        *spec.constraints,
        *spec.integration_criteria,
        "Preserve public function signatures and module boundaries defined in earlier milestones.",
        "Validate external inputs strictly and fail with explicit exceptions or exit code 1 (no silent corruption).",
    ]))
    return ArchitectureContract(spec.goal_summary or spec.request, subs[:12], ifaces[:12], invs[:10])
