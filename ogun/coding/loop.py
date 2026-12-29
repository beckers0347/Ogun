"""Interpret -> Research -> Plan -> Patch -> Verify -> Debug/Modify -> Critique.

One engine for quick edits and whole programs:

* Single-step task: plan, ask for SEARCH/REPLACE edits (Best-of-N candidates on
  strong machines), verify (syntax + compile, ruff, tests), repair in a fresh
  2-message turn with escalating temperature, then the DiffCritic gate.
* Multi-milestone task: the interpreter splits it into small sequential
  milestones, the researcher locks in the stack once, and each milestone runs the
  same stage with a compact context: finished-milestone summaries plus a ranked
  repo map, never earlier transcripts. A milestone must pass its own tests and the
  critic before the next one starts. A final integration check runs all tests the
  run created and gets its own repair stage if needed.

Progress goes out as ``LoopEvent`` objects through ``on_event``. A
``threading.Event`` passed as ``cancel`` stops the run between steps and between
streamed tokens; the stage in progress is rolled back, verified milestones stay.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import inspect
import json
import re
import shlex
import shutil
import sys
import tempfile
import threading
from collections.abc import Callable, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path

from ogun.core.edits import EXAMPLE_PATH, Patcher, parse_blocks, unified_diff
from ogun.core.lessons import Lesson, LessonStore, is_correction_request, wants_root_cause_fix
from ogun.core.litellm_proxy import find_blender
from ogun.core.llm_client import ChatModel, LLMError
from ogun.core.model_router import detect_dcc_targets
from ogun.core.types import CodingOutcome, Message, PatchResult
from ogun.core.web_search import WebResult, format_results, search_web
from ogun.core.workspace import BINARY_ASSET_SUFFIXES, Workspace
from ogun.reasoning.critic import DiffCritic
from ogun.reasoning.evaluator import Candidate, CandidateEvaluator
from ogun.reasoning.interpreter import GoalInterpreter, classify, draft_contract, wants_answer
from ogun.reasoning.planner import ExecutionPlanner
from ogun.reasoning.researcher import TechnicalResearcher
from ogun.reasoning.schema import Critique, ExecutionPlan, Milestone, ProjectSpecification, ResearchBrief, extract_json
from ogun.reasoning.toolsmith import ToolNeed

from . import prompts
from .context import ContextBudget, Section, fit_files, fit_sections
from .events import Cancelled, EventSink, LoopEvent, Step
from .extensions_bridge import ExtensionBridge, mcp_request, parse_tool_calls, truncate
from .repo_map import RepoMap

TEMPERATURES: tuple[float, ...] = (0.2, 0.3, 0.45)
CANDIDATE_TEMP_STEP = 0.15
CANDIDATE_SEED_BASE = 1000
_IDENT = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b")
_PATHLIKE = re.compile(r"[\w./\\-]+\.\w{1,6}")
_EXT_REF = re.compile(r"\b(plugin|mcp):([A-Za-z0-9_.-]+)")
_PY_FENCE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S)
# A line that starts as a finding and ends in "... which is correct".
_NOT_A_DEFECT = re.compile(r"\b(?:is|are|looks|seems) (?:actually |also |still )?(?:correct|fine|right|intended|expected)\b"
                           r"|\bnot (?:actually )?a (?:bug|defect|problem)\b|\bworks? (?:as intended|as expected|correctly)\b"
                           r"|\bno (?:bug|defect|problem)s? here\b",
                           re.I)
# Requests that are about the documentation itself, where rewriting docstrings is the job.
_DOCS_REQUEST = re.compile(r"\b(?:docstrings?|docs?|documentation|comments?)\b", re.I)
_HTML_SCRIPT = re.compile(r"<script\b([^>]*)>(.*?)</script\s*>", re.S | re.I)
_JS_ID_LOOKUP = re.compile(r"""getElementById\(\s*["']([\w-]+)["']\s*\)""")
_JS_INNER_HTML = re.compile(r"\.innerHTML\s*[+]?=")
_UE_MARKER = re.compile(r"\b(?:UCLASS|USTRUCT|UENUM|UINTERFACE|GENERATED_BODY|DOREPLIFETIME|GetLifetimeReplicatedProps)\b|\.generated\.h")
_UE_TASK_HINT = re.compile(r"\b(?:unreal|ue5|ue4|uclass|ustruct|uactorcomponent|ucomponent|doreplifetime|blueprintcallable)\b", re.I)
_GD3_LEGACY = re.compile(r"(?:^|\n)\s*(?:export\s*\(|onready\s+var\b)|\byield\s*\(|\bemit_signal\s*\(")
_GD3_LINE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^\s*export\s*\("), "use `@export` instead of Godot 3 `export(...)`"),
    (re.compile(r"^\s*onready\s+var\b"), "use `@onready var` instead of Godot 3 `onready var`"),
    (re.compile(r"\byield\s*\("), "use `await ...` instead of Godot 3 `yield(...)`"),
    (re.compile(r"\bemit_signal\s*\("), "use `signal_name.emit(...)` instead of Godot 3 `emit_signal(...)`"),
)
_GODOT_TASK_HINT = re.compile(r"\b(?:godot|gdscript)\b|\.gd\b", re.I)
_BLENDER_TASK_HINT = re.compile(r"\b(?:blender|bpy|bmesh|3d\s+(?:model|asset|scene|mesh|prop|world)|orthographic|silhouette)\b|\.blend\b", re.I)
_BPY_IMPORT_RE = re.compile(r"^\s*(?:import|from)\s+(?:bpy|bmesh)\b", re.M)
_TASK_COMPLETE_RE = re.compile(r"<task_complete>\s*(.*?)\s*</task_complete>", re.S | re.I)
_REPO_HINT = re.compile(
    r"\b(this repo|this project|this codebase|the repo|the project|the codebase|our code|in this workspace|my code)\b",
    re.I,
)
_FOLLOWUP_PRONOUN = re.compile(r"\b(they|them|those|these|their|it|that|ones?)\b", re.I)
_PYTEST_COUNTS = re.compile(r"(\d+) (passed|failed|errors?)\b")
SHORT_THINK_CHARS = 24_000   # about 6,000 tokens, two minutes on a mid-range card
DEFAULT_CODING_THINK_CHARS = 24_000  # guard non-short coding attempts against runaway loops
BLENDER_THINK_CHARS = 4_000  # concise spatial reasoning cap for procedural bpy geometry (prevents 15-min stalls)
REVIEW_THINK_CHARS = 10_000
CASES_MAX_CHARS = 12_000
CLOSING_MAX_CHARS = 4_000
REVIEW_MAX_CHARS = 3_000     # a review longer than this is the model arguing with itself, not a list of findings
COMPARE_TIMEOUT_S = 120.0
RUFF_GATE = "E9,F63,F7,F82"
RUFF_CLEANUP_GATE = "E9,F63,F7,F82,F401,F841"
TYPECHECK_RULES = frozenset({
    "reportArgumentType",
    "reportReturnType",
    "reportAssignmentType",
    "reportAttributeAccessIssue",
    "reportCallIssue",
    "reportIndexIssue",
    "reportOperatorIssue",
})
# Model-written tests run in a throwaway copy of the workspace. Above these sizes only the Python
# sources are copied, so a large repository does not stall every attempt.
SANDBOX_MAX_FILES = 3000
SANDBOX_MAX_BYTES = 200 * 1024 * 1024


def split_command(cmd: str) -> list[str]:
    """shlex split that also works for quoted Windows paths with backslashes."""
    if sys.platform != "win32":
        return shlex.split(cmd)
    return [a[1:-1] if len(a) >= 2 and a[0] == a[-1] == '"' else a for a in shlex.split(cmd, posix=False)]


def is_test_file(rel: str) -> bool:
    name = rel.rsplit("/", 1)[-1]
    return rel.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py"))


def pytest_counts(output: str) -> tuple[int | None, int | None]:
    """(passed, total) from a pytest summary line, or (None, None)."""
    counts: dict[str, int] = {}
    for n, kind in _PYTEST_COUNTS.findall(output):
        counts["error" if kind.startswith("error") else kind] = int(n)
    if not counts:
        return None, None
    passed = counts.get("passed", 0)
    return passed, passed + counts.get("failed", 0) + counts.get("error", 0)


# ======================================================================= types
@dataclass
class VerifyReport:
    ok: bool
    output: str
    failing_files: list[str] = field(default_factory=list)
    syntax_ok: bool = True
    lint_ok: bool | None = None
    tests_ok: bool | None = None
    tests_passed: int | None = None
    tests_total: int | None = None
    needs_tests: bool = False       # a new program passed static checks but has no tests yet


@dataclass
class LoopConfig:
    max_attempts: int = 3
    test_command: str | None = None
    test_timeout: float = 600.0
    written_test_timeout: float = 180.0  # Ogun-written tests: a hang there is a bad test, not a slow suite
    use_ruff: bool = True
    use_typecheck: bool = True      # run basedpyright on changed Python files when installed
    rollback_on_failure: bool = True
    max_context_files: int = 6
    max_file_chars: int = 24_000
    stream: bool = True             # use llm.stream() when available (enables mid-reply stop)
    num_ctx: int = 8192             # model context window: sizes every prompt
    candidates: int = 1             # Best-of-N per attempt (ogun.reasoning.evaluator.default_n)
    beam_width: int = 2             # max partial-progress workspace snapshots retained for backtracking
    auto_escalate: bool = True      # attempt 1 on worker_llm (fast), escalate attempt 2+ to architect llm
    repro_first: bool = False       # write & verify a FAIL_TO_PASS reproduction test before patching
    second_look: bool = False       # short requests: compare original and changed files for missed defects
    closing_message: bool = False   # end a coding run with a plain-words report (CLI and app turn it on)
    adversarial_check: bool = False  # challenge passing patches with adversarial boundary tests
    mode: str = "auto"              # "auto" | "single" | "milestones"
    plan_with_model: str = "milestones"  # "never" | "milestones" | "always"
    critic_gate: bool = True        # block TODO stubs, empty functions, unrequested deletions
    critic_with_model: bool = False  # extra model review (advisory warnings only)
    auto_tests: bool = True         # run the test files a reply creates (in a sandbox copy)
    self_test: bool = True          # a new program must ship pytest tests that pass before it is accepted
    requirement_check: bool = False  # review a passing change against the task's sentences (CLI and app turn it on)
    keep_best_new_program: bool = True  # a new program that never fully passed: keep its best attempt, marked unverified
    keep_best_min_pass: float = 0.5     # ...but only if it passed at least this share of Ogun's tests
    max_tool_rounds: int = 25           # supports multi-step MCP / DCC (Blender, UE5, Godot, Cascadeur) loops
    allow_tool_only: bool = True        # allow pure MCP/DCC tasks to succeed without file diffs
    enable_dcc_tools: bool = True       # expose built-in headless Blender, render inspection, and shell tools
    repo_map_tokens: int = 500
    web_search: bool = True         # ground general (non-workspace) Q&A in live web search results


@dataclass
class Trial:
    """One candidate answer and everything learned from trying it."""

    id: int
    response: str
    patch: PatchResult | None = None
    report: VerifyReport | None = None
    critique: Critique | None = None
    diff: str = ""
    failure: str = ""
    duplicate: bool = False

    @property
    def ok(self) -> bool:
        return bool(self.report and self.report.ok and (self.critique is None or self.critique.approved))

    def candidate(self) -> Candidate:
        r = self.report
        if r is None:
            return Candidate(self.id, [], False, critique=self.critique)
        return Candidate(self.id, list(self.patch.files if self.patch else []), r.syntax_ok, r.lint_ok,
                         r.tests_passed, r.tests_total, r.tests_ok, self.diff, self.critique)


@dataclass
class StageResult:
    success: bool
    attempts: int
    files: list[str]
    failure: str = ""
    response: str = ""


@dataclass
class MilestoneResult:
    id: int
    title: str
    success: bool
    attempts: int
    files: list[str]
    summary: str = ""


@dataclass
class RunReport:
    complexity: str = "single_step"
    spec: ProjectSpecification | None = None
    brief: ResearchBrief | None = None
    plans: list[ExecutionPlan] = field(default_factory=list)
    milestones: list[MilestoneResult] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)
    tools_called: list[str] = field(default_factory=list)
    tool_requests: list[ToolNeed] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # caveats for the user, e.g. untested programs


@dataclass
class _Stage:
    """Inputs of one Patch -> Verify -> Repair -> Critique stage."""

    task: str
    context: dict[str, str]
    impacts: str = ""
    plan: ExecutionPlan | None = None
    background: list[Section] = field(default_factory=list)
    guidance: list[Section] = field(default_factory=list)
    tools: set[str] = field(default_factory=set)
    test_files: Callable[[list[str]], list[str]] | None = None
    initial_failure: str = ""
    label: str = ""
    tests_written: str = ""  # test file Ogun had written for this stage's new program
    verdicts: dict[str, bool] = field(default_factory=dict)  # Ogun-written test name -> judged correct
    requirements_checked: bool = False
    adversarial_checked: bool = False
    mcp_tools_ran: bool = False
    fallback_reason: str = ""
    planned: str = ""        # FIX lines from that inspection
    inspected: bool = False  # the files were checked against their own docstrings before editing
    runner_up: str = ""  # diff of the best passing candidate that was not chosen
    best_kept: tuple[float, int, int, dict[str, str | None]] | None = None  # (score, passed, total, files)
    fallback: dict[str, str | None] | None = None  # passing version kept while a requirement repair runs
    attempt_memory: list[str] = field(default_factory=list)  # compacted episodic summaries of failed attempts


# ======================================================================== loop
class CodingLoop:
    def __init__(self, llm: ChatModel, workspace: Workspace, config: LoopConfig | None = None,
                 log: Callable[[str], None] | None = None, on_event: EventSink | None = None,
                 cancel: threading.Event | None = None, extensions: ExtensionBridge | None = None,
                 worker_llm: ChatModel | None = None,
                 web_search_fn: Callable[[str], list[WebResult]] | None = None,
                 answer_history: Sequence[tuple[str, str]] = (),
                 lesson_store: LessonStore | None = None):
        self.llm = llm
        self.worker_llm = worker_llm or llm
        self._cases_error = ""
        self._think_limit = 0  # characters of hidden thinking per reply; 0 = no limit beyond the client's own
        self.ws = workspace
        self.cfg = config or LoopConfig()
        self.repo = RepoMap(workspace)
        self.patcher = Patcher(workspace)
        self.log = log or (lambda _msg: None)
        self.on_event = on_event
        self.cancel = cancel or threading.Event()
        self.ext = extensions
        self.web_search_fn = web_search_fn or search_web
        self.answer_history: list[tuple[str, str]] = list(answer_history)
        self.lessons = lesson_store or LessonStore()
        self.critic = DiffCritic(llm if self.cfg.critic_with_model else None)
        self.evaluator = CandidateEvaluator(self.cfg.candidates)
        self.budget = ContextBudget(self.cfg.num_ctx)
        self.report = RunReport()
        self._originals: dict[str, str] = {}
        self._checks_run: list[str] = []
        self._comparison: tuple[str, dict[str, str | None]] | None = None  # script and original files
        self._observed = ""  # old and new results on the same inputs

    # ---------------------------------------------------------------- events
    def _emit(self, step: Step, message: str, attempt: int = 0, ok: bool | None = None, **data) -> None:
        if step is not Step.TOKEN:
            self.log(message)
        if self.on_event:
            self.on_event(LoopEvent(step, message, attempt, ok, data))

    def _check_cancel(self) -> None:
        if self.cancel.is_set():
            raise Cancelled()

    def _safe_exists(self, rel: str) -> bool:
        try:
            return self.ws.exists(rel) and self.ws.resolve(rel).is_file()
        except ValueError:
            return False

    def _safe_text_exists(self, rel: str) -> bool:
        """True only for existing non-binary workspace files safe to load into LLM text context."""
        return Path(rel).suffix.lower() not in BINARY_ASSET_SUFFIXES and self._safe_exists(rel)

    # ------------------------------------------------------------------ read
    def gather_context(self, task: str, files: Sequence[str] = ()) -> tuple[dict[str, str], str]:
        index_map = self.repo.refresh()
        chosen: list[str] = [f for f in files if self._safe_text_exists(f)]
        # Paths named in the task ("edit src/app.py") are read directly — never binary assets (.blend/.fbx/.png).
        for token in _PATHLIKE.findall(task):
            rel = token.replace("\\", "/").rstrip(".")
            rel = rel[2:] if rel.startswith("./") else rel
            if rel not in chosen and self._safe_text_exists(rel):
                chosen.append(rel)
        impact_lines: list[str] = []
        for ident in dict.fromkeys(_IDENT.findall(task)):
            syms = self.repo.find_symbols(ident, exact=True, files=index_map)
            for sym in syms:
                if sym.file not in chosen:
                    chosen.append(sym.file)
            if syms:
                hits = self.repo.find_callers_and_impacts(ident, files=index_map)
                for c in hits["callers"][:10]:
                    impact_lines.append(f"- {c.file}:{c.line} {c.caller} calls {ident}()")
                    if c.file not in chosen:
                        chosen.append(c.file)
        # Hierarchical localization: when no files were named, seed from IDF Personalized PageRank;
        # when 1-3 files were named, expand via 1-hop ego-subgraph so directly coupled modules are visible.
        if not chosen:
            ranked = [rf.file for rf in self.repo.rank(task, limit=self.cfg.max_context_files)
                      if rf.score > 0 and self._safe_exists(rf.file) and not is_test_file(rf.file)]
            if ranked:
                expanded = self.repo.ego_subgraph(ranked[:2], hops=2, max_files=self.cfg.max_context_files)
                for rel in [*ranked[:3], *expanded]:
                    if rel not in chosen and self._safe_exists(rel) and not is_test_file(rel):
                        chosen.append(rel)
        elif len(chosen) < self.cfg.max_context_files:
            expanded = self.repo.ego_subgraph(chosen[:3], hops=1, max_files=self.cfg.max_context_files)
            for rel in expanded:
                if rel not in chosen and self._safe_exists(rel) and not is_test_file(rel):
                    chosen.append(rel)
        texts = {rel: self.ws.read(rel)[: self.cfg.max_file_chars] for rel in chosen[: self.cfg.max_context_files]}
        return texts, "\n".join(impact_lines)

    def _discover_existing_tests(self, changed: Sequence[str]) -> list[str]:
        """Find existing repo pytest files relevant to ``changed`` modules when no --test command is set."""
        if not (self.cfg.auto_tests and not self.cfg.test_command and importlib.util.find_spec("pytest") is not None):
            return []
        stems = {Path(p).stem.lower() for p in changed if p.endswith(".py") and not is_test_file(p)}
        if not stems:
            return []
        index_map = self.repo.refresh()
        matched: list[str] = []
        for rel, idx in sorted(index_map.items()):
            if not is_test_file(rel) or not self._safe_exists(rel):
                continue
            low_imports = {imp.lower() for imp in idx.imports}
            name_low = Path(rel).stem.lower()
            if (stems & low_imports) or any(f"test_{s}" == name_low or f"{s}_test" == name_low for s in stems):
                matched.append(rel)
        return matched[:12]

    def _add_files(self, context: dict[str, str], paths: Sequence[str]) -> None:
        for rel in paths:
            if len(context) >= self.cfg.max_context_files:
                return
            if rel not in context and self._safe_text_exists(rel):
                context[rel] = self.ws.read(rel)[: self.cfg.max_file_chars]

    # ---------------------------------------------------------------- verify
    def self_tests_required(self) -> bool:
        """Self-tests apply when the user gave no test command and pytest can run here."""
        return (self.cfg.self_test and self.cfg.auto_tests and not self.cfg.test_command
                and importlib.util.find_spec("pytest") is not None)

    def verify(self, changed: Sequence[str], attempt: int = 0, test_files: Sequence[str] = (),
               new_programs: Sequence[str] = (), cleanup: bool = False) -> VerifyReport:
        py_files = [f for f in changed if f.endswith(".py") and self._safe_exists(f)]
        self._emit(Step.VERIFYING, f"verifying {len(changed)} file(s)", attempt, None, files=list(changed))

        failures: list[str] = []
        failing: list[str] = []
        for rel in py_files:
            source = self.ws.read(rel)
            try:
                ast.parse(source, filename=rel)
                # Same check as py_compile, without writing a .pyc next to the user's code.
                compile(source, rel, "exec", dont_inherit=True)
            except SyntaxError as exc:
                failing.append(rel)
                failures.append(f"SyntaxError in {rel}:{exc.lineno}:{exc.offset}: {exc.msg}\n"
                                f"    {(exc.text or '').rstrip()}")
        if py_files:
            self._emit(Step.SYNTAX, f"syntax {'ok' if not failures else 'FAILED'}: {', '.join(py_files)}",
                       attempt, not failures, files=py_files)
        non_py_failures, non_py_failing = self._verify_non_python(changed)
        failures.extend(non_py_failures)
        failing.extend(f for f in non_py_failing if f not in failing)
        if failures:
            return VerifyReport(False, "\n".join(failures), failing, syntax_ok=False)

        lint_ok: bool | None = None
        if self.cfg.use_ruff and py_files:
            if shutil.which("ruff"):
                self._check_cancel()
                gate = RUFF_CLEANUP_GATE if cleanup else RUFF_GATE
                res = self.ws.run(["ruff", "check", "--no-cache", "--select", gate,
                                   "--output-format", "concise", *py_files])
                lint_ok = res.ok
                self._emit(Step.LINT, "ruff ok" if res.ok else "ruff FAILED", attempt, res.ok, output=res.output)
                if not res.ok:
                    return VerifyReport(False, "ruff:\n" + res.output, self._files_in(res.output, py_files),
                                        lint_ok=False)
            else:
                self._emit(Step.LINT, "ruff not installed: lint skipped", attempt, None)

        # Static Blender 4.x / 5.x `bpy` API hygiene check (catches removed kwargs & collection errors before Blender runs)
        bpy_failures: list[str] = []
        bpy_failing: list[str] = []
        for rel in py_files:
            src = self.ws.read(rel)
            if _BPY_IMPORT_RE.search(src):
                probs = self._verify_blender_bpy(rel, src)
                if probs:
                    bpy_failing.append(rel)
                    bpy_failures.append(f"Blender 5.x bpy issues in {rel}:\n" + "\n".join(probs))
        if bpy_failures:
            return VerifyReport(False, "\n\n".join(bpy_failures), bpy_failing, lint_ok=lint_ok)

        if self.cfg.use_typecheck and py_files:
            tc_err, tc_files = self._run_typecheck(py_files)
            if tc_err:
                self._emit(Step.LINT, "typecheck FAILED", attempt, False, output=tc_err)
                return VerifyReport(False, "typecheck:\n" + tc_err, tc_files or py_files, lint_ok=False)

        command, args = self._test_command(test_files)
        if not args and new_programs and self.self_tests_required():
            return VerifyReport(False, "no tests yet", list(new_programs), lint_ok=lint_ok, needs_tests=True)
        if args:
            self._check_cancel()
            sandboxed = not self.cfg.test_command  # the user's own command runs where they said
            where = " (sandbox copy)" if sandboxed else ""
            self._emit(Step.TEST, f"running: {command}{where}", attempt, None)
            res = self._run_tests(args, sandboxed)
            passed, total = pytest_counts(res.output)
            self._emit(Step.TEST, f"tests {'passed' if res.ok else 'FAILED'} in {res.duration_s:.1f}s",
                       attempt, res.ok, output=res.output, passed=passed, total=total)
            if res.ok:
                self._note_check(f"{passed or 'all'} test(s) passed ({command})")
            if not res.ok:
                return VerifyReport(False, f"$ {command}\n{res.output}", self._files_in(res.output, list(changed)),
                                    lint_ok=lint_ok, tests_ok=False, tests_passed=passed, tests_total=total)
            return VerifyReport(True, "all checks passed", lint_ok=lint_ok, tests_ok=True, tests_passed=passed,
                                tests_total=total)
        return VerifyReport(True, "all checks passed", lint_ok=lint_ok)

    def _verify_non_python(self, changed: Sequence[str]) -> tuple[list[str], list[str]]:
        """Static syntax checks for JSON, JS/TS, Rust, and Lua files when their toolchains exist."""
        failures: list[str] = []
        failing: list[str] = []
        for rel in changed:
            if not self._safe_exists(rel):
                continue
            low = rel.lower()
            if low.endswith(".json"):
                try:
                    json.loads(self.ws.read(rel))
                except json.JSONDecodeError as exc:
                    failing.append(rel)
                    failures.append(f"JSONDecodeError in {rel}:{exc.lineno}:{exc.colno}: {exc.msg}")
            elif low.endswith((".js", ".mjs", ".cjs")):
                node = shutil.which("node")
                if node:
                    res = self.ws.run([node, "--check", rel], timeout=30.0)
                    if not res.ok:
                        failing.append(rel)
                        failures.append(f"JS syntax error in {rel}:\n{res.output}")
            elif low.endswith((".html", ".htm")):
                problems = self._html_problems(self.ws.read(rel))
                if problems:
                    failing.append(rel)
                    failures.append(f"Problems in {rel}:\n" + "\n".join(problems))
                else:
                    self._note_check(f"{rel}: page scripts parse and every element they look up exists; "
                                     "the page was not opened in a browser")
            elif low.endswith(".lua"):
                luac = shutil.which("luac")
                if luac:
                    res = self.ws.run([luac, "-p", rel], timeout=30.0)
                    if not res.ok:
                        failing.append(rel)
                        failures.append(f"Lua syntax error in {rel}:\n{res.output}")
            elif low.endswith((".h", ".hpp", ".hh", ".hxx", ".cpp", ".cc", ".cxx")):
                ue_problems = self._verify_unreal_cpp(rel, self.ws.read(rel))
                if ue_problems:
                    failing.append(rel)
                    failures.append(f"C++/Unreal issues in {rel}:\n" + "\n".join(ue_problems))
            elif low.endswith(".gd"):
                gd_problems = self._verify_gdscript(rel, self.ws.read(rel))
                if gd_problems:
                    failing.append(rel)
                    failures.append(f"Godot GDScript issues in {rel}:\n" + "\n".join(gd_problems))
            elif low.endswith(".cs"):
                cs_src = self.ws.read(rel)
                if cs_src.count("{") != cs_src.count("}"):
                    failing.append(rel)
                    failures.append(f"C# syntax error in {rel}: unbalanced curly braces {{ vs }}")
        if any(f.lower().endswith(".cs") for f in changed) and any(self.ws.iter_files((".csproj",))):
            dotnet = shutil.which("dotnet")
            if dotnet:
                sdks = self.ws.run([dotnet, "--list-sdks"], timeout=15.0)
                if sdks.ok and sdks.stdout.strip():
                    res = self.ws.run([dotnet, "build", "--nologo", "-v", "q"], timeout=120.0)
                    if not res.ok:
                        failures.append(f"dotnet build failed:\n{res.output}")
        if any(f.lower().endswith((".ts", ".tsx")) for f in changed) and self._safe_exists("tsconfig.json"):
            tsc = shutil.which("tsc")
            if tsc:
                res = self.ws.run([tsc, "--noEmit"], timeout=60.0)
                if not res.ok:
                    failures.append(f"TypeScript check failed:\n{res.output}")
        if any(f.lower().endswith(".rs") for f in changed) and self._safe_exists("Cargo.toml"):
            cargo = shutil.which("cargo")
            if cargo:
                res = self.ws.run([cargo, "check", "--message-format=short"], timeout=120.0)
                if not res.ok:
                    failures.append(f"cargo check failed:\n{res.output}")
        return failures, failing

    def _note_check(self, text: str) -> None:
        if text not in self._checks_run:
            self._checks_run.append(text)

    def _html_problems(self, page: str) -> list[str]:
        """Inline scripts must parse, and ids they look up must exist: the usual reasons a page does nothing."""
        problems: list[str] = []
        script_matches = [
            m for m in _HTML_SCRIPT.finditer(page)
            if "src=" not in m.group(1).lower() and "json" not in m.group(1).lower() and m.group(2).strip()
        ]
        scripts = [m.group(2) for m in script_matches]
        node = shutil.which("node")
        if node:
            for number, m in enumerate(script_matches, 1):
                body = m.group(2)
                start_line = page[:m.start(2)].count("\n")
                with tempfile.TemporaryDirectory(prefix="ogun-html-") as tmp:
                    path = Path(tmp) / ("script.mjs" if re.search(r"^\s*(?:import|export)\b", body, re.M) else "script.js")
                    path.write_text(body, encoding="utf-8")
                    res = self.ws.run([node, "--check", str(path)], timeout=30.0)
                if not res.ok:
                    out = res.output[:1500]
                    lm = re.search(r"script\.m?js:(\d+)", out)
                    hint = f" (near HTML line {start_line + int(lm.group(1))})" if lm else ""
                    problems.append(f"script {number} does not parse{hint}:\n{out}")
        code = "\n".join(scripts)
        for wanted in dict.fromkeys(_JS_ID_LOOKUP.findall(code)):
            if not re.search(rf"""\bid\s*=\s*["'`]?{re.escape(wanted)}\b""", page):
                problems.append(f"the script looks up id '{wanted}', but no element has that id")
        if _JS_INNER_HTML.search(code):
            problems.append(
                "unsafe `.innerHTML` assignment detected: clear containers with `el.replaceChildren()` or "
                "`el.textContent = ''`, and build nodes with `document.createElement()` + `.textContent`"
            )
        if re.search(r"password|vault", page, re.I) and "localStorage" in code and "crypto.subtle" not in code:
            problems.append("password/vault app stores data in localStorage without Web Crypto (`crypto.subtle`) encryption")
        return problems

    def _verify_unreal_cpp(self, rel: str, source: str) -> list[str]:
        """Static hygiene checks for C++ and Unreal Engine 5 UHT headers/sources."""
        problems: list[str] = []
        if source.count("{") != source.count("}"):
            problems.append("unbalanced curly braces `{` vs `}`")
        low = rel.lower()
        if low.endswith((".h", ".hpp")):
            if not _UE_MARKER.search(source):
                return problems
            if "#pragma once" not in source and "#ifndef" not in source:
                problems.append("header is missing `#pragma once` include guard")
            includes = re.findall(r'^\s*#include\s+[<"]([^>"]+)[>"]', source, re.M)
            gen_indices = [i for i, inc in enumerate(includes) if inc.endswith(".generated.h")]
            if gen_indices and gen_indices[-1] != len(includes) - 1:
                problems.append("UHT rule violated: `.generated.h` MUST be the very last `#include` in the header")
            if re.search(r"\b(?:UCLASS|USTRUCT)\s*\(", source) and "GENERATED_BODY()" not in source:
                problems.append("UCLASS/USTRUCT is missing `GENERATED_BODY()`")
            rep_props = list(re.finditer(r"ReplicatedUsing\s*=\s*(\w+)", source))
            has_replicated = bool(rep_props) or bool(re.search(r"UPROPERTY\s*\([^)]*\bReplicated\b", source))
            for m in rep_props:
                fn = m.group(1)
                if not re.search(rf"\bvoid\s+{re.escape(fn)}\s*\(", source):
                    problems.append(f"ReplicatedUsing={fn} has no matching `UFUNCTION() void {fn}()` declaration in header")
            if has_replicated:
                cpp_rel = re.sub(r"\.h(?:pp)?$", ".cpp", rel, flags=re.I)
                if self._safe_exists(cpp_rel):
                    cpp_src = self.ws.read(cpp_rel)
                    if "DOREPLIFETIME" not in cpp_src:
                        problems.append(f"header declares replicated properties but {cpp_rel} is missing `DOREPLIFETIME` in `GetLifetimeReplicatedProps`")
                    if "Net/UnrealNetwork.h" not in cpp_src:
                        problems.append(f"header declares replicated properties but {cpp_rel} is missing `#include \"Net/UnrealNetwork.h\"`")
        elif low.endswith((".cpp", ".cc", ".cxx")):
            h_rel = re.sub(r"\.c(?:pp|c|xx)$", ".h", rel, flags=re.I)
            h_src = self.ws.read(h_rel) if self._safe_exists(h_rel) else ""
            header_has_rep = bool(
                re.search(r"ReplicatedUsing\s*=\s*\w+|UPROPERTY\s*\([^)]*\bReplicated\b", h_src)
            )
            uses_rep = "DOREPLIFETIME" in source or "GetLifetimeReplicatedProps" in source
            if header_has_rep and "DOREPLIFETIME" not in source:
                problems.append(f"paired header {h_rel} declares replicated properties but {rel} is missing `DOREPLIFETIME` in `GetLifetimeReplicatedProps`")
            if (header_has_rep or uses_rep) and "Net/UnrealNetwork.h" not in source:
                problems.append(f"{rel} uses Unreal replication (`DOREPLIFETIME`/`GetLifetimeReplicatedProps`) without `#include \"Net/UnrealNetwork.h\"`")
        return problems

    def _verify_blender_bpy(self, rel: str, source: str) -> list[str]:
        """Static Blender 4.x/5.x `bpy` & `bmesh` API checks preventing common runtime/shading failures."""
        del rel
        problems: list[str] = []
        src_lines = source.splitlines()
        for lineno, line in enumerate(src_lines, 1):
            code = line.split("#", 1)[0]
            if not code.strip():
                continue
            prev = src_lines[lineno - 2].split("#", 1)[0] if lineno >= 2 else ""
            if re.search(r"create_uvsphere\s*\([^)]*\b(?:diameter|(?<!u_)(?<!v_)segments)\s*=", code):
                problems.append(
                    f"line {lineno}: invalid `create_uvsphere` kwarg — Blender 5.x requires "
                    "`bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=16, radius=r)`"
                )
            if re.search(r"create_icosphere\s*\([^)]*\bdiameter\s*=", code):
                problems.append(
                    f"line {lineno}: invalid `create_icosphere` kwarg `diameter=` — use "
                    "`bmesh.ops.create_icosphere(bm, subdivisions=2, radius=r)`"
                )
            if re.search(r"create_cone\s*\([^)]*\bdiameter[12]?\s*=", code):
                problems.append(
                    f"line {lineno}: invalid `create_cone` kwarg `diameter*=` — use "
                    "`bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=24, radius1=r1, radius2=r2, depth=h)`"
                )
            if ".calc_normals(" in code or "use_auto_smooth" in code:
                problems.append(
                    f"line {lineno}: removed Blender 3.x mesh API (`calc_normals`/`use_auto_smooth`) — invalid in Blender 5.x"
                )
            if re.search(r"\.to_mesh\(\s*\)", code):
                problems.append(
                    f"line {lineno}: `bm.to_mesh()` requires a Mesh argument: `me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()`"
                )
            if re.search(r'inputs\[[\'"](?:Subsurface|Specular|Coat|Transmission|Sheen|Emission)[\'"]\]', code):
                if not re.search(r"in\s+\w+\.inputs", code + " " + prev):
                    problems.append(
                        f"line {lineno}: removed Principled BSDF socket name — use `Subsurface Weight`, "
                        "`Specular IOR Level`, `Coat Weight`, `Transmission Weight`, `Sheen Weight`, or `Emission Color` in Blender 4.x/5.x"
                    )
            if ".material_slots.clear(" in code:
                problems.append(
                    f"line {lineno}: `obj.material_slots` has no `.clear()` method — use `obj.data.materials.clear()` instead"
                )
            if re.search(r"constraints\.new\s*\(\s*['\"]BONE['\"]\s*\)", code):
                problems.append(
                    f"line {lineno}: invalid constraint type `'BONE'` — parent to a bone via "
                    "`obj.parent = arm_obj; obj.parent_type = 'BONE'; obj.parent_bone = bone_name` (or use `'CHILD_OF'`)"
                )
            if re.search(r'keyframe_insert\s*\([^)]*pose\.bones\[', code):
                problems.append(
                    f"line {lineno}: invalid `keyframe_insert` path on `arm_obj` — call "
                    "`pb = arm_obj.pose.bones[name]; pb.rotation_mode = 'XYZ'; pb.keyframe_insert(data_path='rotation_euler', frame=f)` directly on the PoseBone"
                )
            if re.search(r'inputs\[[\'"](?:Base Color|Emission Color)[\'"]\]\.default_value\s*=\s*\(\s*[^,()]+,\s*[^,()]+,\s*[^,()]+\s*\)', code):
                problems.append(
                    f"line {lineno}: `Base Color` / `Emission Color` requires a 4-tuple RGBA `(r, g, b, 1.0)`, not a 3-tuple RGB"
                )
        if "bpy.ops.mesh.primitive_" in source and ".objects.link(" in source:
            if "users_collection" not in source and "not in " not in source:
                problems.append(
                    "unsafe `col.objects.link(obj)` after `bpy.ops.mesh.primitive_*_add`: unlink from "
                    "`list(obj.users_collection)` first and guard `if obj.name not in col.objects:` to prevent "
                    "`RuntimeError: Object already in collection`"
                )
        if "bpy.data.collections.new(" in source and ".children.link(" not in source:
            problems.append(
                "created collection via `bpy.data.collections.new(...)` without linking it to "
                "`bpy.context.scene.collection.children.link(col)` (causes `ViewLayer does not contain object`)"
            )
        return problems

    def _verify_gdscript(self, rel: str, source: str) -> list[str]:
        """Static checks for Godot 4 GDScript (plus `godot --headless --check-only` when installed)."""
        problems: list[str] = []
        if source.count("(") != source.count(")"):
            problems.append("unbalanced parentheses `(` vs `)`")
        if source.count("[") != source.count("]"):
            problems.append("unbalanced brackets `[` vs `]`")
        is_godot4 = False
        if self._safe_exists("project.godot"):
            proj = self.ws.read("project.godot")
            is_godot4 = "config_version=5" in proj
        if is_godot4 or "@export" in source or "@onready" in source:
            hits: list[str] = []
            for lineno, line in enumerate(source.splitlines(), 1):
                code_part = line.split("#", 1)[0]
                if not code_part.strip():
                    continue
                for rx, hint in _GD3_LINE_PATTERNS:
                    if rx.search(code_part):
                        hits.append(f"line {lineno}: `{code_part.strip()[:90]}` -> {hint}")
                        break
            if hits:
                shown = hits[:15]
                extra = f"\n... and {len(hits) - 15} more line(s)" if len(hits) > 15 else ""
                problems.append(
                    f"Godot 3 legacy syntax found on {len(hits)} line(s) (invalid in Godot 4; fix ALL of them):\n"
                    + "\n".join(shown) + extra
                )
        godot = shutil.which("godot") or shutil.which("godot4")
        if godot and self._safe_exists("project.godot"):
            res = self.ws.run([godot, "--headless", "--check-only", "--script", rel], timeout=30.0)
            if not res.ok:
                problems.append(f"godot check failed:\n{res.output[:1200]}")
        return problems

    def _has_type_annotations(self, rel: str) -> bool:
        try:
            tree = ast.parse(self.ws.read(rel), filename=rel)
        except (SyntaxError, OSError):
            return False
        for node in ast.walk(tree):
            if isinstance(node, ast.AnnAssign):
                return True
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.returns is not None:
                    return True
                all_args = (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
                if any(a.annotation is not None for a in all_args):
                    return True
        return False

    def _run_typecheck(self, py_files: Sequence[str]) -> tuple[str, list[str]]:
        """Run basedpyright (errors only on high-confidence type rules) on typed files when installed."""
        exe = shutil.which("basedpyright")
        if not exe:
            return "", []
        typed = [f for f in py_files if self._has_type_annotations(f)]
        if not typed:
            return "", []
        self._check_cancel()
        res = self.ws.run([exe, "--outputjson", "--level", "error", *typed], timeout=45.0)
        if res.ok:
            return "", []
        try:
            data = json.loads(res.stdout)
        except ValueError:
            return "", []
        lines: list[str] = []
        bad_files: list[str] = []
        for diag in data.get("generalDiagnostics") or []:
            if diag.get("severity") != "error":
                continue
            rule = diag.get("rule", "")
            if rule and rule not in TYPECHECK_RULES:
                continue
            fpath = diag.get("file", "")
            try:
                rel = self.ws.rel(Path(fpath))
            except Exception:
                rel = fpath
            ln = (diag.get("range") or {}).get("start", {}).get("line", 0) + 1
            msg = diag.get("message", "").splitlines()[0]
            lines.append(f"{rel}:{ln}: {msg} [{rule}]")
            if rel not in bad_files and self._safe_exists(rel):
                bad_files.append(rel)
        return "\n".join(lines), bad_files

    def _write_tests(self, stage: _Stage, programs: list[str], attempt: int,
                     snapshot: dict[str, str | None], before: dict[str, str | None]) -> str | None:
        """Ask for tests in a separate, focused call using ONLY the public API surface (no bodies)
        so the test writer derives assertions purely from the spec rather than mirroring code bugs."""
        target = f"tests/test_{programs[0].rsplit('/', 1)[-1][:-3]}.py"
        if stage.tests_written and self._safe_exists(stage.tests_written):
            return stage.tests_written  # one test file per stage: every candidate is judged by the same tests
        api_stubs = {p: _public_api_stub(self.ws.read(p)) for p in programs}
        files = fit_files(api_stubs, max(self.budget.chars // 2, 2000))
        problem = ""
        for _ in range(2):
            self._check_cancel()
            self._emit(Step.TEST, f"writing tests for {', '.join(programs)}", attempt, None)
            use_hyp = importlib.util.find_spec("hypothesis") is not None
            messages = [Message("system", prompts.TEST_WRITER_SYSTEM),
                        Message("user", prompts.test_writer_message(stage.task, files, target, problem,
                                                                    use_hypothesis=use_hyp))]
            reply = self._ask(messages, 0.2, attempt)
            self._emit(Step.RESPONSE, "test file reply", attempt, text=reply, blocks=0)
            path, code, problem = extract_tests(reply, target)
            if code:
                problem = self._lint_text(path, code)
                if problem:  # an undefined name in a test is the writer's mistake, not the program's
                    self._emit(Step.PATCH_FAILED, "test file not usable: lint failed", attempt, False, output=problem)
                    continue
                if path not in snapshot:  # a failed stage rolls the test file back too
                    snapshot.update(self.patcher.snapshot([path]))
                before.pop(path, None)    # but trying the next candidate does not
                self.ws.write(path, code)
                stage.tests_written = path
                self._emit(Step.PATCH, f"wrote {path}", attempt, True, files=[path], created=[path],
                           diffs={path: unified_diff(path, "", code)})
                return path
            self._emit(Step.PATCH_FAILED, f"test file not usable: {problem}", attempt, False)
        return None

    def _judge_written_tests(self, stage: _Stage, report: VerifyReport, attempt: int,
                             programs: list[str], tests: list[str]) -> VerifyReport:
        """A small model writes wrong tests about as often as wrong code. Ask, per failing test Ogun
        wrote, whether the test or the program breaks the task; remove tests judged wrong and re-run.
        Each test is judged once per stage, and at most JUDGE_MAX_TESTS per check."""
        path = stage.tests_written
        failing = [n for f, n in _FAILED_TEST.findall(report.output) if f.replace("\\", "/") == path]
        if not failing:
            return report
        source = self.ws.read(path)
        funcs = test_functions(source)
        code = {p: self.ws.read(p) for p in programs if p.endswith(".py") and not is_test_file(p)
                and self._safe_exists(p)}
        wrong: list[str] = []
        for name in list(dict.fromkeys(failing))[:JUDGE_MAX_TESTS]:
            if name not in funcs:
                continue
            if name not in stage.verdicts:
                self._check_cancel()
                failure = _failure_excerpt(report.output, name)
                messages = [Message("system", prompts.TEST_JUDGE_SYSTEM),
                            Message("user", prompts.test_judge_message(stage.task, code, funcs[name][2], failure))]
                verdict = self._ask(messages, 0.0, attempt)
                stage.verdicts[name] = "TEST_WRONG" not in verdict.rsplit("VERDICT", 1)[-1]
                self._emit(Step.CRITIQUING, f"judged {name}: {'test is right' if stage.verdicts[name] else 'test is wrong'}",
                           attempt, None, text=verdict)
            if not stage.verdicts[name]:
                wrong.append(name)
        if not wrong:
            return report
        kept = remove_functions(source, [funcs[n][:2] for n in wrong])
        note = f"removed {len(wrong)} Ogun-written test(s) judged wrong: {', '.join(wrong)}"
        self.report.notes.append(note)
        if "def test_" not in kept:
            self.ws.write(path, kept)
            self._emit(Step.TEST, note + "; no tests left", attempt, None)
            self.report.notes.append(f"{', '.join(programs)}: every Ogun-written test was judged wrong, so its "
                                     "behavior was checked by syntax and lint only")
            return VerifyReport(True, "all checks passed (static only)", lint_ok=report.lint_ok)
        self.ws.write(path, kept)
        self._emit(Step.TEST, note, attempt, None)
        return self.verify(programs, attempt, list(dict.fromkeys([*tests, path])))

    def _unexample_paths(self, reply: str, stage: _Stage, snapshot: dict[str, str | None]) -> str:
        """Small models copy 'path/to/file.py' from the instructions in repair turns. When the stage
        is about exactly one source file, that is the file they mean."""
        if EXAMPLE_PATH not in reply:
            return reply
        focus = {p for p in [*snapshot, *stage.context] if not is_test_file(p) and self._safe_exists(p)}
        if len(focus) != 1:
            return reply
        target = focus.pop()
        return re.sub(r"(?m)^(\W*)path/to/(?:new_)?file\.py", lambda m: m.group(1) + target, reply)

    def _remember_best(self, stage: _Stage, best: Trial, snapshot: dict[str, str | None]) -> None:
        """Track the attempt that passed the most Ogun-written tests, for a brand-new program only.
        An edit to existing code that never passed is always rolled back."""
        r = best.report
        if not (self.cfg.keep_best_new_program and r is not None and r.tests_total and r.tests_passed):
            return  # tests never ran (syntax or lint failed) or none passed
        if any(before is not None for p, before in snapshot.items() if not is_test_file(p)):
            return
        score = r.tests_passed / r.tests_total
        if score < self.cfg.keep_best_min_pass:
            return  # mostly broken: nothing is better than a program that fails most of its own tests
        if stage.best_kept is None or score > stage.best_kept[0]:
            files = {p: (self.ws.read(p) if self._safe_exists(p) else None) for p in snapshot}
            stage.best_kept = (score, r.tests_passed, r.tests_total, files)

    @contextmanager
    def _without_thinking(self):
        """Hidden reasoning off for steps whose format already makes the model work things out in the open."""
        if not hasattr(self.llm, "think"):
            yield
            return
        had, self.llm.think = self.llm.think, False
        try:
            yield
        finally:
            self.llm.think = had

    def _diagnose(self, task: str, context: dict[str, str]) -> list[Section]:
        """Check each function against its own docstring before editing; people name one symptom of several bugs."""
        code = {p: t for p, t in context.items() if t.strip() and not is_test_file(p)
                and p.endswith((".py", ".js", ".ts", ".html"))}
        if not (self.cfg.second_look and code and prompts.is_short_request(task)):
            return []
        if prompts.is_cleanup_request(task):
            return self._pin_behaviour(task, code)
        self._emit(Step.PLANNING, "checking each function against what it says it does")
        with self._without_thinking():
            reply = self._ask([Message("system", prompts.DIAGNOSE_SYSTEM), Message("user", prompts.diagnose_message(
                task, fit_files(code, max(self.budget.chars // 2, 2000))))], 0.1, 0)
        found = _marked_lines(reply, "FIX", "KEEP")[:20]
        fixes = sum(ln.startswith("FIX:") for ln in found)
        self._emit(Step.PLANNING, f"found {fixes} thing(s) to change", 0, None, text=reply)
        return [("What the inspection found", prompts.DIAGNOSIS_NOTE + "\n".join(found))] if fixes else []

    def _pin_behaviour(self, task: str, code: dict[str, str]) -> list[Section]:
        """A cleanup has nothing to fix: list what must stay exactly as it is, and what can be tidied.

        It yields no FIX lines on purpose, so the review has no planned change to excuse a difference with."""
        self._emit(Step.PLANNING, "noting what the code does now, so the cleanup keeps it")
        with self._without_thinking():
            reply = self._ask([Message("system", prompts.CLEANUP_INSPECT_SYSTEM), Message("user", prompts.diagnose_message(
                task, fit_files(code, max(self.budget.chars // 2, 2000))))], 0.1, 0)
        found = _marked_lines(reply, "KEEP", "TIDY")[:24]
        keeps = sum(ln.startswith("KEEP:") for ln in found)
        self._emit(Step.PLANNING, f"found {keeps} behaviour(s) to keep", 0, None, text=reply)
        return [("What the inspection found", prompts.CLEANUP_INSPECTION_NOTE + "\n".join(found))] if found else []

    def _compare_versions(self, task: str, before: dict[str, str], after: dict[str, str],
                          snapshot: dict[str, str | None], attempt: int) -> str:
        """Run the original and the changed code on the same inputs in a throwaway copy; '' when that fails."""
        self._check_cancel()
        self._emit(Step.TEST, "running the old and new versions side by side", attempt, None)
        half = max(self.budget.chars // 3, 2000)
        messages = [Message("system", prompts.COMPARE_SYSTEM),
                    Message("user", prompts.compare_message(task, fit_files(before, half), fit_files(after, half)))]
        results = ""
        for _ in range(2):
            with self._without_thinking():
                reply = self._ask(messages, 0.1, attempt, max_chars=CASES_MAX_CHARS)
            found = _PY_FENCE.search(reply)
            if not found:
                break
            earlier, self._comparison = self._comparison, (found.group(1), dict(snapshot))
            latest = self._run_comparison(attempt)
            if results and not latest:  # the rewrite was worse: what the first cases showed still counts
                self._comparison = earlier
                break
            results = latest
            broken = _failed_alike(results)
            written = [ln for ln in results.splitlines() if not ln.startswith("CASE generated: ")]
            if written and len(broken) * 3 <= len(written):
                break
            # Most cases call the code wrongly (records of the wrong shape, say): show what happened, once.
            messages = [messages[0], Message("user", f"{messages[1].content}\n\n" + prompts.CASES_BROKEN.format(
                script=found.group(1), errors="\n".join(broken[:6]) or self._cases_error or "no case produced a result"))]
        return results

    def _run_comparison(self, attempt: int) -> str:
        script, snapshot = self._comparison or ("", {})
        if not script:
            return ""
        with tempfile.TemporaryDirectory(prefix="ogun-cmp-", ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            for name in ("before", "after"):
                self._copy_to_sandbox(root / name)
            for rel, text in snapshot.items():
                target = root / "before" / rel
                if text is None:
                    target.unlink(missing_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(text, encoding="utf-8")
            # case() and cli() are already there; models import them from made-up modules all the same.
            script = re.sub(r"^\s*from\s+\S+\s+import\s+.*\b(?:case|cli|load)\b.*$", "", script, flags=re.M)
            (root / "cases.py").write_text(script, encoding="utf-8")
            shutil.copy(Path(__file__).with_name("side_by_side.py"), root / "side_by_side.py")
            res = Workspace(root).run([sys.executable, "-X", "utf8", "side_by_side.py"], timeout=COMPARE_TIMEOUT_S)
        lines = [ln.strip()[:900] for ln in res.stdout.splitlines() if ln.startswith("CASE ")]
        # Cases that only ever fail say nothing about the change, and "both fail alike" must not read as "no differences".
        self._cases_error = "" if lines else res.output.strip()[-400:]
        if all("| before: ERROR" in ln and "| after: ERROR" in ln for ln in lines):
            lines = []
        self._emit(Step.TEST, f"compared old and new on {len(lines)} case(s)" if lines else
                   "the side-by-side run gave no results", attempt, None, output="\n".join(lines) or res.output[-1500:])
        return "\n".join(lines[:20])

    def _second_look(self, stage: _Stage, touched: list[str], attempt: int,
                     snapshot: dict[str, str | None]) -> str:
        """A short request states no rules to check, so compare the original and changed files instead."""
        after = {p: self.ws.read(p) for p in touched if self._safe_exists(p) and not is_test_file(p)}
        if not after:
            return ""
        before = {p: text for p in after if (text := snapshot.get(p)) is not None}
        self._check_cancel()
        half = max(self.budget.chars // 3, 2000)
        old_python = {p: t for p, t in before.items() if p.endswith(".py")}
        self._observed = (self._compare_versions(stage.task, old_python, after, snapshot, attempt)
                          if old_python else "")
        messages = [Message("system", prompts.SECOND_LOOK_SYSTEM), Message("user", prompts.second_look_message(
            stage.task, fit_files(before, half), fit_files(after, half), self._observed,
            truncate(stage.runner_up, half)[0], stage.planned))]
        # With real results to read, thinking took ten times as long and found nothing more.
        with self._without_thinking() if self._observed else nullcontext():
            reply = self._ask(messages, 0.0, attempt, think_limit=REVIEW_THINK_CHARS, max_chars=REVIEW_MAX_CHARS)
        found = [ln for ln in _marked_lines(reply, "DEFECT") if not _NOT_A_DEFECT.search(ln)]
        # A finding that asks for a planned function's old result back would make the repair undo a correct fix.
        undo = [ln for ln in found if _reverts_planned(ln, stage.planned, self._observed)]
        found = [ln for ln in found if ln not in undo]
        if prompts.is_cleanup_request(stage.task) and before:
            # A cleanup has no wanted differences: a model that explains one away is overruled by the run itself.
            found += [d for d in _changed_cases(self._observed) if not any(d.split(":")[1].strip() in ln for ln in found)]
        if undo:
            self._emit(Step.CRITIQUING, f"second look: ignored {len(undo)} finding(s) that would undo a planned fix",
                       attempt, None, text="\n".join(undo))
        self._emit(Step.CRITIQUING, f"second look: {len(found)} problem(s)" if found else "second look: nothing missed",
                   attempt, not found, text=reply)
        stage.fallback_reason = "; ".join(found)[:400]
        return "\n".join(found)

    def _keep_spec_docstrings(self, stage: _Stage, files: list[str], snapshot: dict[str, str | None],
                              attempt: int) -> None:
        """A repair may not rewrite the docstrings the inspection read as the specification to fit its code."""
        if _DOCS_REQUEST.search(stage.task):
            return
        for path in files:
            original = snapshot.get(path)
            if original is None or not path.endswith(".py") or is_test_file(path) or not self._safe_exists(path):
                continue
            kept, names = keep_docstrings(original, self.ws.read(path))
            if names:
                self.ws.write(path, kept)
                stage.context[path] = kept
                self._emit(Step.REPAIRING, f"put back the original docstring of {', '.join(names)} in {path}",
                           attempt, None)

    def _unmet_requirements(self, stage: _Stage, touched: list[str], attempt: int,
                            snapshot: dict[str, str | None] | None = None) -> str:
        """Small models drop stated rules ("do not modify the input", "ties alphabetically") and
        their own tests miss the same rules. One review per stage: '' when every requirement is met."""
        stage.requirements_checked = True
        if self.cfg.second_look and prompts.is_short_request(stage.task):
            return self._second_look(stage, touched, attempt, snapshot or {})
        reqs = prompts.task_requirements(stage.task)
        files = {p: self.ws.read(p) for p in touched if self._safe_exists(p) and not is_test_file(p)}
        if not reqs or not files:
            return ""
        self._check_cancel()
        files = fit_files(files, max(self.budget.chars // 2, 2000))
        reply = self._ask([Message("system", prompts.REQUIREMENT_CHECK_SYSTEM),
                           Message("user", prompts.requirement_check_message(stage.task, reqs, files))],
                          0.0, attempt, think_limit=REVIEW_THINK_CHARS, max_chars=REVIEW_MAX_CHARS)
        unmet = [f"{n}. {reqs[int(n) - 1]}: {why.strip() or 'not met'}"
                 for n, why in _NOT_MET.findall(reply) if 0 < int(n) <= len(reqs)]
        msg = (f"requirements not met: {len(unmet)}" if unmet else "every requirement met")
        self._emit(Step.CRITIQUING, msg, attempt, not unmet, text=reply)
        stage.fallback_reason = "; ".join(unmet)[:400]
        return "\n".join(unmet)

    def _lint_text(self, path: str, code: str) -> str:
        """Ruff's gate on a test file before it is saved; '' when clean or ruff is missing."""
        if not (self.cfg.use_ruff and shutil.which("ruff")):
            return ""
        with tempfile.TemporaryDirectory(prefix="ogun-lint-") as tmp:
            f = Path(tmp, path.rsplit("/", 1)[-1])
            f.write_text(code, encoding="utf-8")
            res = Workspace(tmp).run(["ruff", "check", "--no-cache", "--select", RUFF_GATE,
                                      "--output-format", "concise", f.name])
        if res.ok:
            return ""
        return "it fails lint: " + "; ".join(ln.split(": ", 1)[-1] for ln in res.output.splitlines()
                                             if ": " in ln and "Found" not in ln)[:400]

    def _run_tests(self, args: list[str], sandboxed: bool):
        """Run tests. Model-written tests run in a temporary copy of the workspace, so a test
        (or the program it calls) that renames, deletes or writes files cannot touch the
        user's real folder. This is a copy, not an OS sandbox: absolute paths still reach disk."""
        if not sandboxed:
            return self.ws.run(args, timeout=self.cfg.test_timeout)
        with tempfile.TemporaryDirectory(prefix="ogun-tests-") as tmp:
            root = Path(tmp) / self.ws.root.name
            self._copy_to_sandbox(root)
            return Workspace(root, self.ws.excludes).run(args, timeout=min(self.cfg.test_timeout,
                                                                           self.cfg.written_test_timeout))

    def _copy_to_sandbox(self, dest: Path) -> None:
        files, total = [], 0
        for path in self.ws.iter_files():
            files.append(path)
            try:
                total += path.stat().st_size
            except OSError:
                continue
            if len(files) > SANDBOX_MAX_FILES or total > SANDBOX_MAX_BYTES:
                files = list(self.ws.iter_files((".py",)))  # too big: sources only
                break
        for path in files:
            target = dest / self.ws.rel(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                shutil.copy2(path, target)
            except OSError:
                continue

    def _test_command(self, test_files: Sequence[str]) -> tuple[str, list[str]]:
        if self.cfg.test_command:
            return self.cfg.test_command, split_command(self.cfg.test_command)
        tests = [t for t in dict.fromkeys(test_files) if self._safe_exists(t)]
        if tests and self.cfg.auto_tests:
            return (f"python -m pytest -q {' '.join(tests)}",
                    [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *tests])
        return "", []

    def _files_in(self, output: str, fallback: list[str]) -> list[str]:
        found: list[str] = []
        normalized = output.replace("\\", "/")
        for path in self.ws.iter_files((".py",)):
            rel = self.ws.rel(path)
            if rel in normalized and rel not in found:
                found.append(rel)
        return found or list(fallback)

    # ------------------------------------------------------------------- llm
    def _streams(self) -> bool:
        return bool(self.cfg.stream and callable(getattr(self.llm, "stream", None)))

    def _ask(self, messages: list[Message], temperature: float, attempt: int, seed: int | None = None,
             use_worker: bool = False, think_limit: int = 0, max_chars: int = 0) -> str:
        """One reply. Past ``think_limit`` characters of thinking with no answer (or after a
        thinking-loop abort), immediately ask again without thinking so attempts never stall empty."""
        model = self.worker_llm if use_worker else self.llm
        limit = think_limit or self._think_limit or DEFAULT_CODING_THINK_CHARS
        if getattr(model, "think", None) is False or not hasattr(model, "max_think_chars"):
            reply = self._ask_once(model, messages, temperature, attempt, seed, max_chars)
            if reply.strip() or not hasattr(model, "think") or getattr(model, "think", None) is False:
                return reply
            had_think, model.think = model.think, False
            try:
                return self._ask_once(model, messages, temperature, attempt, seed, max_chars)
            finally:
                model.think = had_think
        had, model.max_think_chars = model.max_think_chars, limit
        try:
            reply = self._ask_once(model, messages, temperature, attempt, seed, max_chars)
        finally:
            model.max_think_chars = had
        if reply.strip():
            return reply
        had_think, model.think = model.think, False
        try:
            return self._ask_once(model, messages, temperature, attempt, seed, max_chars)
        finally:
            model.think = had_think

    def _ask_once(self, model: ChatModel, messages: list[Message], temperature: float, attempt: int,
                  seed: int | None, max_chars: int = 0) -> str:
        if not (self.cfg.stream and callable(getattr(model, "stream", None))):
            reply = model.chat(messages, **_sampling(model.chat, temperature, seed))
            self._check_cancel()
            return reply
        stream = model.stream  # type: ignore[attr-defined]
        parts: list[str] = []
        for chunk in stream(messages, **_sampling(stream, temperature, seed)):
            self._check_cancel()
            parts.append(chunk)
            self._emit(Step.TOKEN, chunk, attempt, text=chunk)
            if max_chars and sum(map(len, parts)) > max_chars:
                break
        return "".join(parts)

    # ------------------------------------------------------------ built-in explore & DCC tools
    BUILTIN_TOOLS = frozenset({
        "grep_code", "read_lines", "find_references", "list_files",
        "inspect_diagnostics", "ast_search",
        "run_blender_script", "inspect_render", "run_shell",
    })

    def run_builtin_tool(self, name: str, args: dict) -> tuple[bool, str]:
        """Read-only workspace exploration, AST search, and IDE diagnostic tools."""
        if name == "grep_code":
            pattern = str(args.get("pattern") or "")
            if not pattern:
                return False, "grep_code requires a non-empty 'pattern'"
            suffix = str(args.get("suffix") or "")
            suffixes = (suffix,) if suffix else None
            try:
                hits = self.ws.search(pattern, suffixes=suffixes, max_hits=30)
            except re.error as exc:
                return False, f"invalid regex '{pattern}': {exc}"
            if not hits:
                return True, f"No matches for '{pattern}'"
            return True, "\n".join(f"{rel}:{ln}: {text}" for rel, ln, text in hits)
        if name == "read_lines":
            rel = str(args.get("path") or "").replace("\\", "/")
            if not rel or not self._safe_exists(rel):
                return False, f"file not found: {rel}"
            start = max(1, int(args.get("start") or 1))
            end = max(start, int(args.get("end") or (start + 120)))
            lines = self.ws.read(rel).splitlines()
            chunk = lines[start - 1 : end]
            body = "\n".join(f"{i:>5} | {ln}" for i, ln in enumerate(chunk, start))
            return True, f"### {rel} (lines {start}-{min(end, len(lines))} of {len(lines)})\n{body}"
        if name == "find_references":
            sym = str(args.get("symbol") or "")
            if not sym:
                return False, "find_references requires 'symbol'"
            defs = self.repo.find_symbols(sym, exact=True)
            impacts = self.repo.find_callers_and_impacts(sym)
            lines = [f"def {d.file}:{d.line} {d.signature}" for d in defs[:10]]
            lines += [f"call {c.file}:{c.line} in {c.caller}" for c in impacts["callers"][:20]]
            if impacts["importers"]:
                lines.append("importers: " + ", ".join(impacts["importers"][:15]))
            return True, "\n".join(lines) or f"No references found for '{sym}'"
        if name == "list_files":
            prefix = str(args.get("prefix") or "").replace("\\", "/").lstrip("./")
            found = [self.ws.rel(p) for p in self.ws.iter_files() if not prefix or self.ws.rel(p).startswith(prefix)]
            return True, "\n".join(sorted(found)[:100]) or "(no matching files)"
        if name == "inspect_diagnostics":
            rel = str(args.get("path") or "").replace("\\", "/")
            if not rel or not self._safe_exists(rel):
                return False, f"file not found: {rel}"
            diags: list[str] = []
            if rel.endswith(".py"):
                tc_err, _ = self._run_typecheck([rel])
                if tc_err:
                    diags.append("typecheck:\n" + tc_err)
                lint_err = self._lint_text(rel, self.ws.read(rel))
                if lint_err:
                    diags.append("lint:\n" + lint_err)
            return True, "\n".join(diags) if diags else f"{rel}: no diagnostics"
        if name == "ast_search":
            kind = str(args.get("kind") or "function").lower()
            name_rx = re.compile(str(args.get("name") or ".*"), re.I)
            hits_ast: list[str] = []
            for p in self.ws.iter_files((".py",)):
                rel = self.ws.rel(p)
                try:
                    tree = ast.parse(self.ws.read(rel), filename=rel)
                except (SyntaxError, OSError):
                    continue
                for node in ast.walk(tree):
                    matched = None
                    if kind == "class" and isinstance(node, ast.ClassDef):
                        matched = node.name
                    elif kind == "function" and isinstance(node, ast.FunctionDef):
                        matched = node.name
                    elif kind == "async_function" and isinstance(node, ast.AsyncFunctionDef):
                        matched = node.name
                    elif kind == "decorator" and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        decs = [ast.unparse(d) for d in node.decorator_list]
                        if any(name_rx.search(d) for d in decs):
                            hits_ast.append(f"{rel}:{node.lineno}: {node.name} @{', @'.join(decs)}")
                            continue
                    if matched and name_rx.search(matched):
                        hits_ast.append(f"{rel}:{node.lineno}: {kind} {matched}")
                    if len(hits_ast) >= 50:
                        return True, "\n".join(hits_ast)
            return True, "\n".join(hits_ast) or f"No AST matches for kind='{kind}'"
        if name == "run_blender_script":
            blender = find_blender()
            if not blender:
                return False, "Blender executable not found (set OGUN_BLENDER_EXE or install Blender)."
            timeout = float(args.get("timeout") or 120.0)
            script_path = str(args.get("script_path") or "").replace("\\", "/").strip()
            code = str(args.get("code") or "")
            blend_path = str(args.get("blend_path") or "").replace("\\", "/").strip()
            cmd = [blender, "--background", "--factory-startup", "--python-exit-code", "1"]
            if blend_path and self._safe_exists(blend_path):
                cmd.append(str(self.ws.resolve(blend_path)))
            if script_path and self._safe_exists(script_path):
                cmd.extend(["--python", str(self.ws.resolve(script_path))])
                res = self.ws.run(cmd, timeout=timeout)
                return res.ok, res.output[-3500:] or "(no output)"
            if code.strip():
                with tempfile.TemporaryDirectory(prefix="ogun-bpy-") as tmp:
                    sp = Path(tmp) / "run_bpy.py"
                    sp.write_text(code, encoding="utf-8")
                    cmd.extend(["--python", str(sp)])
                    res = self.ws.run(cmd, timeout=timeout)
                return res.ok, res.output[-3500:] or "(no output)"
            return False, "run_blender_script requires either 'script_path' or 'code'"
        if name == "inspect_render":
            raw_paths = args.get("image_paths") or args.get("paths") or []
            if isinstance(raw_paths, str):
                raw_paths = [raw_paths]
            focus = str(args.get("focus") or "")
            resolved: list[str] = []
            for p in raw_paths:
                rel = str(p).replace("\\", "/")
                if self._safe_exists(rel):
                    resolved.append(str(self.ws.resolve(rel)))
                elif Path(p).is_file():
                    resolved.append(str(Path(p)))
            if not resolved:
                return False, "inspect_render: no existing image paths found"
            critiquer = getattr(self.llm, "critique_render_images", None)
            if not callable(critiquer):
                return False, "current LLM backend does not support multimodal image critique"
            try:
                notes = critiquer(resolved, task=focus, focus=focus)
            except LLMError as exc:
                return False, f"vision critique failed: {exc}"
            return True, notes or "VISUAL_OK"
        if name == "run_shell":
            cmd_str = str(args.get("command") or "").strip()
            if not cmd_str:
                return False, "run_shell requires a non-empty 'command'"
            timeout = min(300.0, float(args.get("timeout") or 60.0))
            parts = split_command(cmd_str)
            if not parts:
                return False, "run_shell: empty command after parsing"
            res = self.ws.run(parts, timeout=timeout)
            return res.ok, res.output[-3500:] or f"(exit {res.returncode})"
        return False, f"unknown built-in tool: {name}"

    def _adversarial_challenge(self, task: str, touched: Sequence[str], attempt: int) -> str:
        """Generate 2-3 implementation-blind boundary/edge-case tests in a throwaway sandbox,
        judge any failures with the program-blind test judge, and return confirmed CODE_WRONG failures."""
        if not (self.cfg.adversarial_check and importlib.util.find_spec("pytest") is not None):
            return ""
        py_files = {p: _public_api_stub(self.ws.read(p)) for p in touched
                    if p.endswith(".py") and not is_test_file(p) and self._safe_exists(p)}
        if not py_files:
            return ""
        self._check_cancel()
        self._emit(Step.TEST, "running adversarial boundary challenge", attempt, None)
        files = fit_files(py_files, max(self.budget.chars // 2, 2000))
        reply = self._ask([Message("system", prompts.ADVERSARIAL_TEST_SYSTEM),
                           Message("user", prompts.adversarial_test_message(task, files))], 0.1, attempt)
        _, code, _ = extract_tests(reply, "tests/test_ogun_adversarial.py")
        if not code or self._lint_text("tests/test_ogun_adversarial.py", code):
            return ""
        with tempfile.TemporaryDirectory(prefix="ogun-adv-") as tmp:
            root = Path(tmp) / self.ws.root.name
            self._copy_to_sandbox(root)
            adv_path = root / "tests" / "test_ogun_adversarial.py"
            adv_path.parent.mkdir(parents=True, exist_ok=True)
            adv_path.write_text(code, encoding="utf-8")
            res = Workspace(root, self.ws.excludes).run(
                [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_ogun_adversarial.py"],
                timeout=min(self.cfg.test_timeout, self.cfg.written_test_timeout),
            )
            if res.ok:
                self._emit(Step.TEST, "adversarial boundary challenge passed", attempt, True)
                return ""
            # Program-blind judge: keep only adversarial failures where the test is genuinely right.
            funcs = test_functions(code)
            failing = [n for f, n in _FAILED_TEST.findall(res.output)
                       if f.replace("\\", "/") == "tests/test_ogun_adversarial.py"]
            if not failing or not funcs:
                return res.output
            wrong: list[str] = []
            for name in list(dict.fromkeys(failing))[:JUDGE_MAX_TESTS]:
                if name not in funcs:
                    continue
                self._check_cancel()
                failure = _failure_excerpt(res.output, name)
                verdict = self._ask([
                    Message("system", prompts.TEST_JUDGE_SYSTEM),
                    Message("user", prompts.test_judge_message(task, {}, funcs[name][2], failure)),
                ], 0.0, attempt)
                is_right = "TEST_WRONG" not in verdict.rsplit("VERDICT", 1)[-1]
                self._emit(Step.CRITIQUING,
                           f"judged adversarial {name}: {'test is right' if is_right else 'test is wrong'}",
                           attempt, None, text=verdict)
                if not is_right:
                    wrong.append(name)
            if wrong:
                kept = remove_functions(code, [funcs[n][:2] for n in wrong])
                if "def test_" not in kept:
                    return ""
                adv_path.write_text(kept, encoding="utf-8")
                res2 = Workspace(root, self.ws.excludes).run(
                    [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_ogun_adversarial.py"],
                    timeout=min(self.cfg.test_timeout, self.cfg.written_test_timeout),
                )
                return "" if res2.ok else res2.output
            return res.output

    def _write_repro_test(self, stage: _Stage, attempt: int,
                          snapshot: dict[str, str | None]) -> str | None:
        """Write a FAIL_TO_PASS reproduction test and keep it only if it genuinely fails on unpatched code."""
        if not (self.cfg.repro_first and self.cfg.auto_tests and not self.cfg.test_command
                and not prompts.is_cleanup_request(stage.task)
                and importlib.util.find_spec("pytest") is not None):
            return None
        py_ctx = {p: txt for p, txt in stage.context.items() if p.endswith(".py") and not is_test_file(p)}
        if not py_ctx or self._discover_existing_tests(list(py_ctx)):
            return None
        target = "tests/test_ogun_repro.py"
        if stage.tests_written and self._safe_exists(stage.tests_written):
            return stage.tests_written
        self._check_cancel()
        self._emit(Step.TEST, "writing FAIL_TO_PASS reproduction test", attempt, None)
        files = fit_files(py_ctx, max(self.budget.chars // 2, 2000))
        with self._without_thinking():
            reply = self._ask([Message("system", prompts.REPRO_TEST_SYSTEM),
                               Message("user", prompts.repro_test_message(stage.task, files, target))], 0.1, attempt)
        path, code, _ = extract_tests(reply, target)
        if not code or self._lint_text(path, code):
            return None
        if path not in snapshot:
            snapshot.update(self.patcher.snapshot([path]))
        self.ws.write(path, code)
        # Prove FAIL_TO_PASS: the repro test must fail on the unpatched workspace
        # for a genuine behavioral/assertion reason, not a hallucinated API or import mistake.
        res = self._run_tests([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", path], sandboxed=True)
        bad_repro = any(tok in res.output for tok in ("ImportError", "ModuleNotFoundError", "NameError", "SyntaxError", "AttributeError"))
        if res.ok or bad_repro:
            self.patcher.restore({path: snapshot.get(path)})
            return None
        stage.tests_written = path
        self._emit(Step.TEST, f"confirmed failing repro test {path}", attempt, True)
        return path

    def _cleanup_repro_test(self, repro_path: str | None, snapshot: dict[str, str | None]) -> None:
        """Remove ephemeral Ogun-created repro test so the workspace stays spotless after verification."""
        if not repro_path or snapshot.get(repro_path) is not None:
            return
        self.patcher.restore({repro_path: None})
        parent = (self.ws.root / repro_path).parent
        try:
            if parent != self.ws.root and parent.is_dir() and not any(parent.iterdir()):
                parent.rmdir()
        except OSError:
            pass

    def _ask_with_tools(self, messages: list[Message], temperature: float, attempt: int, tools: set[str],
                        seed: int | None = None, stage: _Stage | None = None,
                        use_worker: bool = False) -> str:
        """Ask for edits; if the model asks for tools instead, run them and ask again in a
        fresh 2-message turn with the (truncated) results at the tail."""
        reply = self._ask(messages, temperature, attempt, seed, use_worker=use_worker)
        # If internal thinking exhausted the budget and returned empty content, retry once immediately
        # with an explicit concise-thinking nudge instead of wasting a full attempt.
        if not reply.strip():
            self._check_cancel()
            nudge = (
                f"{messages[1].content}\n\n"
                "IMPORTANT: Your previous response was empty because internal thinking ran out of budget. "
                "Keep thinking brief (under 20 lines) and immediately emit the complete SEARCH/REPLACE blocks."
            )
            reply = self._ask([messages[0], Message("user", nudge)], min(0.6, temperature + 0.1), attempt,
                              seed=(seed + 17) if seed is not None else None, use_worker=use_worker)
        self._note_tool_requests(reply, attempt)
        rounds = 0
        while rounds < self.cfg.max_tool_rounds and not parse_blocks(reply):
            calls = parse_tool_calls(reply)
            if not calls:
                break
            has_builtin = any(c[0] in self.BUILTIN_TOOLS for c in calls)
            has_ext = self.ext is not None and bool(tools)
            if not (has_builtin or has_ext):
                break
            self._emit(Step.RESPONSE, "model asked for tool results", attempt, text=reply, blocks=0)
            result_parts: list[str] = []
            for tool_name, tool_args in calls:
                if tool_name in self.BUILTIN_TOOLS:
                    ok, text = self.run_builtin_tool(tool_name, tool_args)
                    self.report.tools_called.append(tool_name)
                    if ok and tool_name == "read_lines" and stage is not None:
                        rel = str(tool_args.get("path") or "").replace("\\", "/")
                        if rel and self._safe_exists(rel) and rel not in stage.context:
                            stage.context[rel] = self.ws.read(rel)[: self.cfg.max_file_chars]
                    if ok and tool_name in ("run_blender_script", "run_shell") and stage is not None:
                        stage.mcp_tools_ran = True
                    self._emit(Step.TOOL, f"{tool_name}: {'ok' if ok else 'error'}", attempt, ok,
                               name=tool_name, truncated=False, output=text)
                    result_parts.append(f"### {tool_name}\n{text}")
                elif has_ext and self.ext is not None:
                    raw_call = f"<tool_call>{json.dumps({'name': tool_name, 'arguments': tool_args})}</tool_call>"
                    outcomes = self.ext.run_calls(raw_call, allowed=tools)
                    for o in outcomes:
                        self.report.tools_called.append(o.name)
                        if o.ok and stage is not None:
                            stage.mcp_tools_ran = True
                        note = " (output truncated)" if o.truncated else ""
                        self._emit(Step.TOOL, f"{o.name}: {'ok' if o.ok else 'error'}{note}", attempt, o.ok,
                                   name=o.name, truncated=o.truncated, output=o.text)
                    result_parts.append(self.ext.results_block(outcomes))
                    # Multimodal MCP image loop: automatically run local VLM critique on any returned render images!
                    returned_imgs = [img for o in outcomes for img in o.images]
                    critiquer = getattr(self.llm, "critique_render_images", None)
                    if returned_imgs and callable(critiquer):
                        try:
                            visual_notes = critiquer(returned_imgs[:4], task=(stage.task if stage else ""))
                            if visual_notes:
                                self._emit(Step.TOOL, "vision critique of MCP render(s)", attempt, True,
                                           name="vision_critique", output=visual_notes)
                                result_parts.append(f"### Visual inspection of tool render\n{visual_notes}")
                        except LLMError as exc:
                            self._emit(Step.TOOL, f"vision critique skipped: {exc}", attempt, False,
                                       name="vision_critique")
            rounds += 1
            self._check_cancel()
            results, _ = truncate("\n\n".join(result_parts), max(2500, int(self.budget.chars * 0.2)))
            messages = [messages[0], Message("user", f"{messages[1].content}\n\n## Tool results\n{results}"
                                                     f"\n\n{prompts.TOOL_FOLLOWUP}")]
            reply = self._ask(messages, temperature, attempt, seed, use_worker=use_worker)
            self._note_tool_requests(reply, attempt)
        return reply

    def _note_tool_requests(self, reply: str, attempt: int) -> None:
        """Record tools the model says it is missing. Building one is the user's decision."""
        if self.ext is None:
            return
        known = {n.name for n in self.report.tool_requests}
        for need in ToolNeed.parse_all(reply):
            if need.name in known:
                continue
            known.add(need.name)
            self.report.tool_requests.append(need)
            self._emit(Step.TOOL_REQUEST, f"model asked for a new tool '{need.name}': {need.purpose}", attempt,
                       None, need=need.to_dict())

    # ---------------------------------------------------------------- prompts
    def _messages(self, stage: _Stage, files: dict[str, str], failure: str = "", duplicate: bool = False,
                  repair: bool = False) -> list[Message]:
        budget = self.budget.chars
        background, used_bg = fit_sections(stage.background, budget)
        guidance, used_g = fit_sections(stage.guidance, budget)
        impacts = truncate(stage.impacts, max(400, int(budget * 0.05)))[0] if stage.impacts else ""
        failure_text = truncate(failure, max(1500, int(budget * 0.2)))[0] if failure else ""
        include_self_tests = (not repair) and self.self_tests_required()
        header_overhead = 400 + (len(prompts.TESTABILITY_NOTE) if include_self_tests else 0)
        left = budget - used_bg - used_g - len(stage.task) - len(impacts) - len(failure_text) - header_overhead
        fitted = fit_files(files, max(left, 0))
        if repair:
            user = prompts.repair_message(stage.task, fitted, failure_text, duplicate, background, guidance,
                                          prior_attempts=stage.attempt_memory)
        else:
            user = prompts.task_message(stage.task, fitted, impacts, background, guidance,
                                        self_tests=include_self_tests)
        return [Message("system", prompts.SYSTEM_PROMPT), Message("user", user)]

    # ----------------------------------------------------------------- stage
    def _stage_diff(self, snapshot: dict[str, str | None]) -> str:
        parts = []
        for rel, before in snapshot.items():
            after = self.ws.read(rel) if self._safe_exists(rel) else ""
            if (before or "") != after:
                parts.append(unified_diff(rel, before or "", after))
        return "".join(parts)

    def _trial(self, cid: int, reply: str, stage: _Stage, snapshot: dict[str, str | None], seen: set[str],
               attempt: int, keep: bool, spec: ProjectSpecification | None) -> Trial:
        reply = self._unexample_paths(reply, stage, snapshot)
        blocks = parse_blocks(reply)
        self._emit(Step.RESPONSE, f"model replied with {len(blocks)} edit block(s)", attempt,
                   text=reply, blocks=len(blocks), candidate=cid)
        trial = Trial(cid, reply)
        if not blocks:
            # Allow pure MCP / DCC tool-driven workflows (Blender, UE5, Godot, Cascadeur) to finish cleanly
            # when tools actually executed and/or the model explicitly emitted <task_complete>.
            done_match = _TASK_COMPLETE_RE.search(reply)
            if self.cfg.allow_tool_only and stage.mcp_tools_ran and (done_match or reply.strip()):
                summary = done_match.group(1).strip() if done_match else reply.strip()[:400]
                trial.report = VerifyReport(True, f"completed via MCP/DCC tools: {summary}")
                self._emit(Step.VERIFIED, "MCP/DCC tool task completed", attempt, True, candidate=cid)
                return trial
            # Distinguish an empty reply (thinking exhausted context budget) from prose without edit blocks.
            if not reply.strip():
                trial.failure = (
                    "Your previous response was empty because internal thinking consumed the output budget. "
                    "Keep reasoning concise and emit the SEARCH/REPLACE blocks directly.\n\n"
                    + prompts.NO_BLOCKS_FEEDBACK
                )
            else:
                trial.failure = prompts.NO_BLOCKS_FEEDBACK
            self._emit(Step.PATCH_FAILED, "reply had no SEARCH/REPLACE blocks", attempt, False,
                       error=trial.failure, candidate=cid)
            return trial
        digest = hashlib.sha256("\n".join(f"{b.path}\0{b.search}\0{b.replace}" for b in blocks).encode()).hexdigest()
        if digest in seen:
            trial.duplicate = True
            trial.failure = "Duplicate of an earlier attempt: no new change was produced."
            self._emit(Step.PATCH_FAILED, "duplicate of an earlier attempt", attempt, False, candidate=cid)
            return trial
        seen.add(digest)

        paths: list[str] = []
        for b in blocks:
            try:
                if not b.path.strip() or self.ws.resolve(b.path).is_dir():
                    continue  # no file name: the patcher reports it
            except ValueError:  # outside the workspace: the patcher reports it
                continue
            paths.append(b.path)
            if b.path not in snapshot:
                snapshot.update(self.patcher.snapshot([b.path]))
        before = self.patcher.snapshot(list(dict.fromkeys(paths)))
        created_here = {p for p, text in snapshot.items() if text is None}  # did not exist before this stage
        patch = self.patcher.apply_text(reply, created_here)
        trial.patch = patch
        if not patch.ok:
            trial.failure = f"Patch could not be applied:\n{patch.error}"
            first = patch.error.splitlines()[0] if patch.error else "no edit blocks"
            self._emit(Step.PATCH_FAILED, first, attempt, False, error=patch.error, candidate=cid)
            for b in blocks:
                if b.path not in stage.context and self._safe_exists(b.path):
                    stage.context[b.path] = self.ws.read(b.path)
            return trial

        created = f" (new: {', '.join(patch.created)})" if patch.created else ""
        self._emit(Step.PATCH, f"patched {', '.join(patch.files)}{created}", attempt, True,
                   files=patch.files, created=patch.created, diffs=patch.diffs, candidate=cid)
        try:
            changed = [p for p in snapshot if self._safe_exists(p)]
            tests = stage.test_files(changed) if stage.test_files else [f for f in changed if is_test_file(f)]
            # A brand-new program (no Python file it touches existed before this task) must prove itself
            # with tests. An edit to existing code automatically discovers and runs related repo tests.
            edited_existing = any(f.endswith(".py") and snapshot.get(f) is not None for f in patch.files)
            if edited_existing and not tests and not self.cfg.test_command:
                tests = self._discover_existing_tests(changed)
            new_programs = [] if edited_existing else sorted(
                f for f, before_text in snapshot.items()
                if before_text is None and f.endswith(".py") and not is_test_file(f) and self._safe_exists(f))
            trial.diff = self._stage_diff(snapshot)
            is_cleanup = prompts.is_cleanup_request(stage.task)
            report = self.verify(patch.files, attempt, tests, new_programs, cleanup=is_cleanup)
            if report.needs_tests:
                target = self._write_tests(stage, new_programs, attempt, snapshot, before)
                if target:
                    patch.files.append(target)
                    patch.created.append(target)
                    report = self.verify([*patch.files], attempt, [*tests, target])
                else:
                    note = (f"{', '.join(new_programs)}: passed syntax and lint only; Ogun could not get "
                            "tests written, so its behavior was not checked")
                    self._emit(Step.TEST, note, attempt, None)
                    if note not in self.report.notes:
                        self.report.notes.append(note)
                    report = VerifyReport(True, "all checks passed (static only)", lint_ok=report.lint_ok)
            if not report.ok and stage.tests_written and self._safe_exists(stage.tests_written):
                report = self._judge_written_tests(stage, report, attempt, new_programs or patch.files, tests)
            trial.report = report
            if not report.ok:
                trial.failure = report.output
                self._emit(Step.VERIFY_FAILED, report.output.splitlines()[0] if report.output else "verify failed",
                           attempt, False, output=report.output, candidate=cid)
                for f in report.failing_files:
                    if self._safe_exists(f):
                        stage.context[f] = self.ws.read(f)
            else:
                self._emit(Step.VERIFIED, "all checks passed", attempt, True, candidate=cid)
                trial.diff = self._stage_diff(snapshot)
                if self.cfg.critic_gate:
                    self._check_cancel()
                    critique = self.critic.review(trial.diff, stage.task, spec, stage.plan)
                    trial.critique = critique
                    msg = "approved" if critique.approved else f"blocked: {len(critique.blockers)} problem(s)"
                    if critique.issues and critique.approved:
                        msg += f" with {len(critique.issues)} warning(s)"
                    self._emit(Step.CRITIQUING, msg, attempt, critique.approved, report=critique.report(),
                               candidate=cid)
                    if not critique.approved:
                        trial.failure = "Code review blocked the change. Fix every blocker:\n" + critique.report()
            for p in patch.files:
                if p not in stage.context and self._safe_exists(p):
                    stage.context[p] = self.ws.read(p)
        finally:
            if not keep:
                self.patcher.restore(before)
        return trial

    def _run_stage(self, stage: _Stage, spec: ProjectSpecification | None) -> StageResult:
        snapshot: dict[str, str | None] = {}
        seen: set[str] = set()
        failure = stage.initial_failure
        duplicate = False
        response = ""
        # An inspected request already has its list of changes: checking one version well beats writing two.
        # So does repairing one, and two different new programs say nothing about each other.
        short = self.cfg.second_look and prompts.is_short_request(stage.task)
        n = 1 if stage.inspected or (short and not stage.context) else max(1, self.cfg.candidates)
        beam_w = max(1, self.cfg.beam_width)
        # Beam nodes store (score, workspace_files, failure, duplicate) so a dead-end attempt can backtrack.
        best_beam: tuple[float, dict[str, str | None], str, bool] | None = None
        touched: list[str] = []
        attempt = 0
        try:
            repro_path = self._write_repro_test(stage, 0, snapshot)
            if repro_path and stage.test_files is None:
                stage.test_files = lambda changed, rp=repro_path: list(dict.fromkeys([
                    *[f for f in changed if is_test_file(f)], rp
                ]))
            for attempt in range(1, self.cfg.max_attempts + 1):
                if short and attempt > 1:
                    n = 1
                self._check_cancel()
                temp = TEMPERATURES[min(attempt - 1, len(TEMPERATURES) - 1)]
                repair = bool(failure)
                use_worker = bool(self.cfg.auto_escalate and self.worker_llm is not self.llm and attempt == 1)
                current = {f: self.ws.read(f) for f in stage.context if self._safe_exists(f)}
                if repair:
                    self._emit(Step.REPAIRING, f"{stage.label}repair turn {attempt}/{self.cfg.max_attempts} "
                                               "(fresh context)", attempt, temperature=temp)
                messages = self._messages(stage, current, failure, duplicate, repair)
                trials: list[Trial] = []
                for cid in range(1, n + 1):
                    t = round(min(temp + CANDIDATE_TEMP_STEP * (cid - 1), 0.9), 2)
                    label = f" candidate {cid}/{n}" if n > 1 else ""
                    self._emit(Step.PATCHING, f"{stage.label}attempt {attempt}/{self.cfg.max_attempts}{label} "
                                              f"at temperature {t}", attempt, temperature=t, candidate=cid)
                    # Best-of-N: a distinct seed per candidate, or a fixed seed makes them identical.
                    seed = None if n == 1 else CANDIDATE_SEED_BASE + 100 * attempt + cid
                    reply = self._ask_with_tools(messages, t, attempt, stage.tools, seed, stage=stage,
                                                 use_worker=use_worker)
                    tr = self._trial(cid, reply, stage, snapshot, seen, attempt, keep=(n == 1), spec=spec)
                    trials.append(tr)
                    # Early-exit Best-of-N when a candidate already passes real tests + static + critic.
                    if n > 1 and tr.ok and tr.report is not None and tr.report.tests_ok is True:
                        break
                best = trials[0] if len(trials) == 1 else self._select(trials, stage.plan, attempt)
                response = best.response
                if n > 1 and best.patch is not None and best.patch.ok:
                    stage.runner_up = next((t.diff for t in trials
                                            if t is not best and t.ok and t.diff and t.diff != best.diff), "")
                    # candidates were undone; re-apply the winner
                    winner_reply = self._unexample_paths(best.response, stage, snapshot)
                    self.patcher.apply_text(winner_reply, {p for p, t in snapshot.items() if t is None})
                if best.patch is not None and best.patch.ok:
                    touched.extend(f for f in best.patch.files if f not in touched)
                    if repair and short and stage.inspected:
                        self._keep_spec_docstrings(stage, best.patch.files, snapshot, attempt)
                    self._remember_best(stage, best, snapshot)
                review_rejected = False
                if best.ok:
                    # Skip heavy reasoning requirement_check if a fast worker edit already passed existing repo tests.
                    worker_verified_existing = (
                        use_worker
                        and best.report is not None
                        and best.report.tests_ok is True
                        and not stage.tests_written
                    )
                    vague = self.cfg.second_look and prompts.is_short_request(stage.task)
                    missed = self._unmet_requirements(stage, touched, attempt, snapshot) if (
                        (self.cfg.requirement_check or vague) and not stage.requirements_checked
                        and not worker_verified_existing
                        and attempt < self.cfg.max_attempts) else ""
                    # Adversarial tests need stated requirements; a short request has none to test.
                    if not missed and not vague and self.cfg.adversarial_check and not stage.adversarial_checked and attempt < self.cfg.max_attempts:
                        stage.adversarial_checked = True
                        adv_fail = self._adversarial_challenge(stage.task, touched, attempt)
                        if adv_fail:
                            stage.fallback = {p: (self.ws.read(p) if self._safe_exists(p) else None) for p in snapshot}
                            stage.fallback_reason = "adversarial boundary check found edge-case failures"
                            best.failure = f"Adversarial edge-case tests failed:\n{adv_fail}"
                            best.duplicate = False
                            missed = "adversarial"
                    if not missed:
                        self._cleanup_repro_test(repro_path, snapshot)
                        return StageResult(True, attempt, [p for p in touched if p != repro_path], "all checks passed", response)
                    review_rejected = True
                    best_beam = None  # never backtrack a later repair to a review-rejected state
                    if missed != "adversarial":
                        stage.fallback = {p: (self.ws.read(p) if self._safe_exists(p) else None) for p in snapshot}
                        template = prompts.SECOND_LOOK_MISSED if vague else prompts.REQUIREMENTS_MISSED
                        best.failure, best.duplicate = template.format(missed=missed), False
                failure = best.failure or "verification failed"
                duplicate = best.duplicate
                # Record a compacted 1-line episodic summary so later attempts never oscillate on failed hypotheses.
                edited_list = ", ".join(best.patch.files) if (best.patch and best.patch.ok) else "none"
                err_head = next((ln.strip() for ln in failure.splitlines() if ln.strip()), "failed")[:140]
                stage.attempt_memory.append(f"- Attempt {attempt}: edited [{edited_list}] -> {err_head}")
                # Beam backtracking: retain the highest-scoring partial state; if this attempt regressed
                # sharply (e.g. broke syntax or patch failed), restore the best beam node before next repair.
                if beam_w > 1 and snapshot and not review_rejected:
                    cur_score = self.evaluator.score(best.candidate(), stage.plan).total
                    if best.patch is not None and best.patch.ok and (best_beam is None or cur_score >= best_beam[0]):
                        state = {p: (self.ws.read(p) if self._safe_exists(p) else None) for p in snapshot}
                        best_beam = (cur_score, state, failure, duplicate)
                    elif best_beam is not None and cur_score + 0.15 < best_beam[0]:
                        self.patcher.restore(best_beam[1])
                        failure = best_beam[2]
                        duplicate = False
        except Cancelled:
            self._rollback(snapshot, attempt)
            raise
        if stage.fallback is not None:  # the requirement repair never passed: keep the version that did
            self.patcher.restore({p: stage.fallback.get(p, before) for p, before in snapshot.items()})
            self._cleanup_repro_test(repro_path, snapshot)
            note = "a review found requirements that may not be met, and the fix for them did not pass its checks"
            self._emit(Step.ROLLBACK, "kept the earlier version that passed every check", attempt, None)
            self.report.notes.append(f"{note}: {stage.fallback_reason}" if stage.fallback_reason else note)
            kept = [p for p in touched if p != repro_path and self._safe_exists(p)]
            return StageResult(True, attempt, kept, "all checks passed", response)
        if stage.best_kept is not None and self.cfg.rollback_on_failure:
            _, passed, total, files = stage.best_kept
            self.patcher.restore({p: files.get(p, before) for p, before in snapshot.items()})
            note = (f"NOT verified: kept the best attempt ({passed} of {total} Ogun-written tests passed); "
                    "review it before use")
            self._emit(Step.ROLLBACK, note, attempt, None)
            self.report.notes.append(note)
            kept = [p for p in snapshot if self._safe_exists(p)]
            return StageResult(False, self.cfg.max_attempts, kept, failure, response)
        if self.cfg.rollback_on_failure:
            self._rollback(snapshot, attempt)
            touched = []
        return StageResult(False, self.cfg.max_attempts, touched, failure, response)

    def _select(self, trials: list[Trial], plan: ExecutionPlan | None, attempt: int) -> Trial:
        ranked = self.evaluator.rank([t.candidate() for t in trials], plan)
        best_id = ranked[0].candidate.id
        scores = {s.candidate.id: round(s.total, 3) for s in ranked}
        listing = ", ".join(f"#{k}={v}" for k, v in sorted(scores.items()))
        self._emit(Step.CANDIDATE, f"picked candidate {best_id} of {len(trials)} (scores: {listing})",
                   attempt, None, scores=scores, chosen=best_id)
        return next(t for t in trials if t.id == best_id)

    def _rollback(self, snapshot: dict[str, str | None], attempt: int) -> None:
        if snapshot:
            self.patcher.restore(snapshot)
            self._emit(Step.ROLLBACK, f"rolled back {len(snapshot)} file(s)", attempt, None, files=list(snapshot))

    # ---------------------------------------------------------- extensions
    def _skills(self, task: str) -> tuple[str, list]:
        if self.ext is None:
            return task, []
        skills, task = self.ext.resolve_skills(task)
        for s in skills:
            self.report.skills.append(s.name)
            self._emit(Step.SKILL, f"using skill {s.name}", 0, True, name=s.name)
        return task, skills

    def _plan_skills(self, plan: ExecutionPlan, skills: list) -> list:
        if self.ext is None or self.ext.skills is None:
            return skills
        have = {s.name for s in skills}
        for ext in plan.required_extensions:
            kind, _, name = ext.partition(":")
            if kind == "skill" and name not in have and name in self.ext.skills.headers:
                skills.append(self.ext.skills.load(name))
                have.add(name)
                self.report.skills.append(name)
                self._emit(Step.SKILL, f"using skill {name} (from plan)", 0, True, name=name)
        return skills

    def _tools(self, plan: ExecutionPlan | None, task: str,
               context_files: Sequence[str] = ()) -> tuple[set[str], str]:
        parts: list[str] = []
        dcc_targets = detect_dcc_targets(task)
        # Advertise built-in exploration & DCC tools whenever the workspace has unread files or DCC tasks are active.
        try:
            ctx_set = set(context_files)
            has_unread = any(self.ws.rel(p) not in ctx_set for p in self.ws.iter_files())
        except OSError:
            has_unread = False
        show_builtin = has_unread or (self.cfg.enable_dcc_tools and bool(dcc_targets))
        if show_builtin:
            parts.append(prompts.TOOLS_NOTE + "\n" + prompts.BUILTIN_TOOLS_BLOCK)

        if self.ext is None:
            return set(), "\n\n".join(parts)
        selected = [e for e in (plan.required_extensions if plan else []) if e.startswith(("plugin:", "mcp:"))]
        selected += [f"{k}:{n}" for k, n in _EXT_REF.findall(task)]
        # Auto-discover enabled MCP servers matching the prompt/DCC targets (no `mcp:<name>` prefix required).
        for auto_ext in self.ext.auto_select_mcp_servers(task, dcc_targets):
            if auto_ext not in selected:
                selected.append(auto_ext)
        if not selected:
            parts.append(prompts.TOOL_REQUEST_NOTE)
            return set(), "\n\n".join(parts)
        tools, problems = self.ext.tools_for(selected)
        for p in problems:
            self._emit(Step.TOOL, f"extension unavailable: {p}", 0, False)
        if not tools:
            parts.append(prompts.TOOL_REQUEST_NOTE)
            return set(), "\n\n".join(parts)
        if not show_builtin:
            parts.append(prompts.TOOLS_NOTE)
        parts.append(prompts.TOOL_REQUEST_NOTE)
        parts.append(self.ext.tools_block(tools))
        return {t.name for t in tools}, "\n".join(parts)

    def _guidance(self, plan: ExecutionPlan | None, skills: list, tools_text: str, repo_query: str) -> list[Section]:
        out: list[Section] = []
        if self.cfg.second_look and prompts.is_short_request(repo_query):
            existing = bool(plan and any(self._safe_exists(f) for f in plan.target_files))
            note = prompts.SHORT_NEW_NOTE
            if existing:
                note = prompts.SHORT_CLEANUP_NOTE if prompts.is_cleanup_request(repo_query) else prompts.SHORT_EDIT_NOTE
            out.append(("What a short request needs", note))
        target_files = list(plan.target_files) if plan else []
        if _UE_TASK_HINT.search(repo_query) or any(f.lower().endswith((".h", ".hpp", ".cpp")) and self._safe_exists(f) and _UE_MARKER.search(self.ws.read(f)) for f in target_files):
            out.append(("Unreal Engine 5 C++ rules", prompts.UE5_CPP_NOTE))
        if _GODOT_TASK_HINT.search(repo_query) or self._safe_exists("project.godot") or any(f.lower().endswith(".gd") for f in target_files):
            out.append(("Godot 4 GDScript rules", prompts.GODOT4_GDSCRIPT_NOTE))
        if _BLENDER_TASK_HINT.search(repo_query) or any(f.lower().endswith(".blend") for f in target_files):
            out.append(("Blender 5.x bpy & 3D rules", prompts.BLENDER_BPY_NOTE))
        if plan is not None:
            out.append(("Plan", _render_plan(plan)))
        if skills:
            out.append(("Skills", ExtensionBridge.skills_block(skills)))
        if tools_text:
            out.append(("Tools", tools_text))
        ranked = self.repo.build_ranked_context(repo_query, self.cfg.repo_map_tokens)
        if ranked:
            out.append(("Repo map", ranked))
        return out

    def _planner(self, milestone_run: bool) -> ExecutionPlanner:
        mode = self.cfg.plan_with_model
        use_model = mode == "always" or (milestone_run and mode == "milestones")
        ext = self.ext
        return ExecutionPlanner(self.llm if use_model else None, self.ws,
                                skills=ext.skills if ext else None, plugins=ext.plugins if ext else None,
                                mcp=ext.mcp if ext else None)

    # ------------------------------------------------------------------- run
    def run(self, task: str, files: Sequence[str] = ()) -> CodingOutcome:
        self.report = RunReport()
        self._originals, self._checks_run, self._observed, self._comparison = {}, [], "", None
        history: list[str] = []
        try:
            self._check_cancel()
            task, skills = self._skills(task)
            server = mcp_request(task)
            if server is not None:
                return self._connect_mcp(server, history)
            if is_correction_request(task):
                return self._self_correct(task, files, history)
            if self.cfg.mode != "milestones" and wants_answer(task):
                return self._answer(task, files, history)
            spec = self._interpret(task)
            if spec is not None and (spec.complexity == "multi_milestone" or self.cfg.mode == "milestones"):
                return self._run_milestones(task, spec, skills, history)
            return self._run_single(task, files, spec, skills, history)
        except Cancelled:
            history.append("cancelled")
            self._emit(Step.CANCELLED, "stopped by user", 0, False)
            kept = [f for m in self.report.milestones if m.success for f in m.files]
            note = " (verified milestones kept)" if kept else ""
            self._emit(Step.COMPLETED, f"stopped{note}", 0, False)
            return CodingOutcome(False, 0, kept, "stopped by user", "", history, cancelled=True)

    def _connect_mcp(self, query: str, history: list[str]) -> CodingOutcome:
        """A request to use an MCP server is answered by connecting to it, never by writing code."""
        self._emit(Step.INTERPRETING, "MCP connection request (no code changes)", 0, None, complexity="mcp_connect")
        if self.ext is None:
            ok, report = False, "Extensions are turned off for this run (--no-extensions), so no MCP server can be used."
        else:
            ok, report = self.ext.connect(query)
        self._emit(Step.TOOL, f"MCP {query or 'servers'}: {'connected' if ok else 'not connected'}", 0, ok,
                   server=query, output=report)
        history.append(f"mcp connect '{query}': {'ok' if ok else 'failed'}")
        self._emit(Step.COMPLETED, "connected" if ok else "not connected", 0, ok)
        return CodingOutcome(ok, 0, [], report, report, history)

    def _gather_answer_context(self, task: str, files: Sequence[str] = ()) -> dict[str, str]:
        """Gather workspace files only when the question actually references the repo.

        Unlike ``gather_context`` for edits, this avoids pulling unrelated files via
        fallback ranking when the user asks a general knowledge question or follow-up.
        """
        chosen: list[str] = [f for f in files if self._safe_text_exists(f)]
        for token in _PATHLIKE.findall(task):
            rel = token.replace("\\", "/").rstrip(".")
            rel = rel[2:] if rel.startswith("./") else rel
            if rel not in chosen and self._safe_text_exists(rel):
                chosen.append(rel)
        for ident in dict.fromkeys(_IDENT.findall(task)):
            for sym in self.repo.find_symbols(ident, exact=True):
                if sym.file not in chosen:
                    chosen.append(sym.file)
        if not chosen and _REPO_HINT.search(task):
            ranked = [rf.file for rf in self.repo.rank(task, limit=self.cfg.max_context_files)
                      if rf.score > 0 and self._safe_exists(rf.file) and not is_test_file(rf.file)]
            chosen.extend(ranked[: self.cfg.max_context_files])
        return {rel: self.ws.read(rel)[: self.cfg.max_file_chars] for rel in chosen[: self.cfg.max_context_files]}

    def _answer(self, task: str, files: Sequence[str], history: list[str]) -> CodingOutcome:
        """A question gets a prose answer grounded in repo files or live web search; nothing is edited."""
        self._emit(Step.INTERPRETING, "question: answering directly (no file changes)", 0, None,
                   complexity="answer")
        context = self._gather_answer_context(task, files)
        if context:
            self._emit(Step.SCAN, f"read {len(context)} file(s): {', '.join(context)}", files=list(context))
        web_text = ""
        if not context and self.cfg.web_search:
            query = task
            if self.answer_history and len(task.split()) <= 7 and _FOLLOWUP_PRONOUN.search(task):
                query = f"{self.answer_history[-1][0]} {task}"
            results = self.web_search_fn(query)
            if results:
                self.report.tools_called.append("web_search")
                web_text = format_results(results, max_chars=min(3500, max(self.budget.chars // 3, 1000)))
                self._emit(Step.TOOL, f"web_search: {len(results)} result(s)", 0, True,
                           name="web_search", truncated=False, output=web_text)
        lessons_text = self.lessons.format_prompt_block(task)
        overhead = len(task) + len(web_text) + len(lessons_text) + 800
        fitted = fit_files(context, max(self.budget.chars - overhead, 0))
        recent = self.answer_history[-4:] if not context else ()
        messages = [Message("system", prompts.ANSWER_SYSTEM_PROMPT),
                    Message("user", prompts.answer_message(task, fitted, web_results=web_text,
                                                           history=recent, lessons=lessons_text))]
        reply = self._ask(messages, 0.3, 0).strip()
        self._emit(Step.RESPONSE, "answered", 0, True, text=reply, blocks=0)
        history.append("answered")
        ok = bool(reply)
        self._emit(Step.COMPLETED, "answered" if ok else "the model returned an empty reply", 0, ok)
        return CodingOutcome(ok, 0, [], "" if ok else "empty reply from the model", reply, history,
                             streamed=self._streams())

    def _self_correct(self, task: str, files: Sequence[str], history: list[str]) -> CodingOutcome:
        """Investigate a prior incorrect answer, persist a learned lesson + DPO pair, and optionally fix code."""
        self._emit(Step.INTERPRETING, "self-correction: verifying answer and diagnosing root cause",
                   0, None, complexity="self_correct")
        prev_q, prev_a = self.answer_history[-1] if self.answer_history else ("", "")
        combined_query = prev_q or task
        context = self._gather_answer_context(combined_query, files)
        if not context and task != combined_query:
            context = self._gather_answer_context(task, files)
        if context:
            self._emit(Step.SCAN, f"read {len(context)} file(s): {', '.join(context)}", files=list(context))

        web_text = ""
        if self.cfg.web_search:
            results = self.web_search_fn(combined_query)
            if results:
                self.report.tools_called.append("web_search")
                web_text = format_results(results, max_chars=min(4000, max(self.budget.chars // 3, 1200)))
                self._emit(Step.TOOL, f"web_search: {len(results)} result(s)", 0, True,
                           name="web_search", truncated=False, output=web_text)

        overhead = len(task) + len(prev_q) + len(prev_a) + len(web_text) + 1000
        fitted = fit_files(context, max(self.budget.chars - overhead, 0))
        messages = [
            Message("system", prompts.SELF_CORRECT_SYSTEM),
            Message("user", prompts.self_correct_message(
                user_feedback=task,
                prev_question=prev_q,
                prev_answer=prev_a,
                web_results=web_text,
                files=fitted,
            )),
        ]
        raw = self._ask(messages, 0.2, 0).strip()
        data = extract_json(raw) if raw else None
        if isinstance(data, dict):
            correct_answer = str(data.get("correct_answer") or "").strip() or raw
            root_cause = str(data.get("root_cause") or "").strip() or "Unverified assumption or stale knowledge."
            fix_rule = str(data.get("fix_rule") or "").strip() or f"Verify facts before answering: {combined_query[:120]}"
            needs_code_fix = bool(data.get("needs_code_fix", False))
            code_fix_task = str(data.get("code_fix_task") or "").strip()
        else:
            correct_answer = raw
            root_cause = "Previous response was unverified or based on stale knowledge."
            fix_rule = f"Verify with fresh search/files before answering: {combined_query[:120]}"
            needs_code_fix = False
            code_fix_task = ""

        lesson = Lesson(
            question=combined_query,
            wrong_answer=prev_a,
            correct_answer=correct_answer,
            root_cause=root_cause,
            fix_rule=fix_rule,
            source="coding",
        )
        self.lessons.record(lesson, record_dpo=True)
        history.append("self_corrected")
        self._emit(Step.TOOL, f"lesson saved: {fix_rule[:100]}", 0, True, name="lesson_store")

        code_summary = ""
        changed_files: list[str] = []
        attempts = 0
        code_ok = True
        if wants_root_cause_fix(task) and needs_code_fix and code_fix_task:
            enriched_task = (
                f"{code_fix_task}\n\n"
                f"Context from self-correction:\n"
                f"- Original question: {prev_q or '(none)'}\n"
                f"- Incorrect answer: {prev_a[:500] or '(none)'}\n"
                f"- Verified correct answer: {correct_answer[:500]}\n"
                f"- Root cause: {root_cause}"
            )
            code_outcome = self._run_single(enriched_task, files, None, [], history)
            changed_files = list(code_outcome.files_changed)
            attempts = code_outcome.attempts
            code_ok = code_outcome.success
            if code_outcome.success:
                code_summary = f"\n\n### Code Fix Applied\nUpdated: {', '.join(changed_files) or '(verified)'}"
            else:
                code_summary = (
                    f"\n\n### Code Fix Attempted\nCould not auto-patch ({code_outcome.verify_output or 'verification failed'}); "
                    "the verified answer and prevention rule were still saved to Ogun's learned lessons."
                )

        final_reply = (
            f"### Corrected Answer\n{correct_answer}\n\n"
            f"### Root Cause\n{root_cause}\n\n"
            f"### Saved Fix / Lesson\n- Rule stored in `{self.lessons.lessons_path}`: {fix_rule}\n"
            f"- Recorded preference pair for future training."
            f"{code_summary}"
        )
        self._emit(Step.RESPONSE, "self-corrected", attempts, True, text=final_reply, blocks=0)
        self._emit(Step.COMPLETED, "self-corrected and saved lesson", attempts, True)
        return CodingOutcome(
            success=bool(correct_answer) and code_ok,
            attempts=attempts,
            files_changed=changed_files,
            verify_output="" if code_ok else "code fix did not pass verification (lesson still saved)",
            final_response=final_reply,
            history=history,
            streamed=False,
        )

    def _interpret(self, task: str) -> ProjectSpecification | None:
        if self.cfg.mode == "single":
            self._emit(Step.INTERPRETING, "single-step task (forced)", 0, None, complexity="single_step")
            return None
        likely_big = self.cfg.mode == "milestones" or classify(task) == "multi_milestone"
        interpreter = GoalInterpreter(self.llm if likely_big else None, num_ctx=self.cfg.num_ctx)
        summary = self.repo.build_ranked_context("", 300) if likely_big else ""
        spec = interpreter.interpret(task, summary)
        self._check_cancel()
        self.report.spec = spec
        self.report.complexity = spec.complexity
        if spec.complexity == "multi_milestone" or self.cfg.mode == "milestones":
            msg = f"{len(spec.milestones)} milestone(s): " + " -> ".join(m.title for m in spec.milestones)
        else:
            msg = "single-step task"
        self._emit(Step.INTERPRETING, msg, 0, None, complexity=spec.complexity, spec=spec.to_dict())
        return spec

    # -------------------------------------------------------------- single
    def _run_single(self, task: str, files: Sequence[str], spec: ProjectSpecification | None, skills: list,
                    history: list[str]) -> CodingOutcome:
        short = self.cfg.second_look and prompts.is_short_request(task)
        is_blender = bool(_BLENDER_TASK_HINT.search(task))
        self._think_limit = BLENDER_THINK_CHARS if is_blender else (SHORT_THINK_CHARS if short else 0)
        context, impacts = self.gather_context(task, files)
        self._emit(Step.SCAN, f"read {len(context)} file(s): {', '.join(context) or '(none)'}",
                   files=list(context), impacts=impacts)
        plan = self._planner(milestone_run=False).plan(task, context, impacts.splitlines())
        self._check_cancel()
        self.report.plans.append(plan)
        self._emit(Step.PLANNING, f"plan: {', '.join(plan.target_files) or 'files from context'}", 0, None,
                   plan=plan.to_dict())
        self._add_files(context, plan.target_files)
        skills = self._plan_skills(plan, skills)
        tool_names, tools_text = self._tools(plan, task, context_files=list(context))
        findings = self._diagnose(task, context)
        stage = _Stage(task, context, impacts, plan, tools=tool_names, inspected=bool(findings),
                       planned="\n".join(_marked_lines(findings[0][1], "FIX")) if findings else "",
                       guidance=findings + self._guidance(plan, skills, tools_text, task))
        self._originals = {p: self.ws.read(p) for p in context if self._safe_exists(p)}
        with self._without_thinking() if is_blender else nullcontext():
            result = self._run_stage(stage, spec)
        history += [f"attempt {i}" for i in range(1, result.attempts + 1)]
        history.append("verified" if result.success else "failed")
        if not result.success and self.cfg.rollback_on_failure:
            history.append("rolled back all changes")
        msg = (f"verified after {result.attempts} attempt(s)" if result.success
               else f"failed after {result.attempts} attempt(s)")
        if result.success and self.report.notes:
            msg += " (static checks only for some files)"
        self._emit(Step.COMPLETED, msg, result.attempts, result.success)
        return CodingOutcome(result.success, result.attempts, result.files, result.failure, result.response, history,
                             notes=list(self.report.notes),
                             summary=self._closing(task, result.files, result.success))

    def _closing(self, task: str, files: Sequence[str], success: bool) -> str:
        """What a colleague would say at the end: what changed, what was assumed, how it was checked."""
        kept = [f for f in files if self._safe_exists(f) and not is_test_file(f)]
        if not self.cfg.closing_message or not kept:
            return ""
        self._check_cancel()
        diff = "".join(unified_diff(f, self._originals.get(f, ""), self.ws.read(f)) for f in kept)
        diff = truncate(diff, max(4000, self.budget.chars // 3))[0]
        checks = "\n".join(f"- {c}" for c in self._checks_run) or "- syntax only; the program was not run"
        if self._observed:  # a repair may have changed the files since: run the same comparison again
            self._observed = self._run_comparison(0) or self._observed
            alike = set(_failed_alike(self._observed))  # says nothing about the change, and reads like a crash report
            self._observed = "\n".join(ln for ln in self._observed.splitlines() if ln not in alike)
            checks = checks.replace("- syntax only; the program was not run",
                                    "- syntax, and the old and new versions run on the same inputs (results below)")
        if not success:
            checks += "\n- NOT all checks passed: say so in the first sentence"
        try:
            with self._without_thinking():
                text = self._ask([Message("system", prompts.CLOSING_SYSTEM),
                                  Message("user", prompts.closing_message(task, diff, checks,
                                                                          "\n".join(self.report.notes),
                                                                          self._observed))],
                                 0.2, 0, max_chars=CLOSING_MAX_CHARS).strip()
            if len(text) >= CLOSING_MAX_CHARS:
                return ""  # it never came to an end: the standard summary says more
        except LLMError:
            return ""  # the work is done and saved; a missing report must not turn it into a failure
        self._emit(Step.SUMMARY, "closing message", 0, None, text=text)
        return text

    # ----------------------------------------------------------- milestones
    def _run_milestones(self, task: str, spec: ProjectSpecification, skills: list,
                        history: list[str]) -> CodingOutcome:
        ext = self.ext
        researcher = TechnicalResearcher(self.ws, ext.mcp if ext else None, ext.plugins if ext else None,
                                         ext.skills if ext else None)
        brief = researcher.research(spec, task)
        self.report.brief = brief
        self._emit(Step.RESEARCHING, "stack: " + "; ".join(f"{c.subsystem}={c.choice}" for c in brief.choices),
                   0, None, brief=brief.summary(), notes=brief.notes)
        self._check_cancel()

        project = "\n".join([spec.goal_summary, *[f"- {c}" for c in spec.constraints]])
        contract_text = draft_contract(spec).render()
        stack = brief.summary() + ("\n" + "\n".join(brief.notes) if brief.notes else "")
        if contract_text:
            project = f"{project}\n\n## Architectural Contract\n{contract_text}"
        all_files: list[str] = []
        attempts = 0
        total = len(spec.milestones)
        last_response = ""
        for index, milestone in enumerate(spec.milestones, 1):
            self._check_cancel()
            self._emit(Step.MILESTONE_START, f"milestone {index}/{total}: {milestone.title}", 0, None,
                       index=index, total=total, title=milestone.title, milestone=_milestone_dict(milestone))
            m_text = _milestone_text(milestone, index, total)
            context, impacts = self.gather_context(m_text)
            self._add_files(context, milestone.files_hint)
            self._emit(Step.SCAN, f"read {len(context)} file(s): {', '.join(context) or '(none)'}",
                       files=list(context), impacts=impacts)
            plan = self._planner(milestone_run=True).plan(milestone, context, impacts.splitlines(), brief)
            self._check_cancel()
            self.report.plans.append(plan)
            self._emit(Step.PLANNING, f"plan: {', '.join(plan.target_files) or '(none)'}", 0, None,
                       plan=plan.to_dict(), index=index)
            self._add_files(context, plan.target_files)
            m_skills = self._plan_skills(plan, list(skills))
            tool_names, tools_text = self._tools(plan, m_text, context_files=list(context))
            done = "\n".join(m.summary for m in self.report.milestones if m.success)
            background = [("Project", project), ("Stack", stack), ("Completed milestones", done)]
            hinted = [f for f in milestone.files_hint + plan.target_files if is_test_file(f)]

            def tests_for(changed: list[str], hinted: list[str] = hinted) -> list[str]:
                return [f for f in dict.fromkeys(hinted + changed) if is_test_file(f)]

            stage = _Stage(m_text, context, impacts, plan, background,
                           self._guidance(plan, m_skills, tools_text, m_text), tool_names, tests_for,
                           label=f"M{index} ")
            result = self._run_stage(stage, spec)
            attempts += result.attempts
            last_response = result.response
            summary = self._milestone_summary(index, milestone, result.files) if result.success else ""
            self.report.milestones.append(MilestoneResult(milestone.id, milestone.title, result.success,
                                                          result.attempts, result.files, summary))
            verdict = "verified" if result.success else "FAILED"
            history.append(f"milestone {index} {milestone.title}: {verdict} in {result.attempts} attempt(s)")
            self._emit(Step.MILESTONE_DONE, f"milestone {index}/{total} {milestone.title}: {verdict}",
                       result.attempts, result.success, index=index, files=result.files, summary=summary)
            all_files.extend(f for f in result.files if f not in all_files)
            if not result.success:
                note = " (earlier milestones kept)" if index > 1 else ""
                self._emit(Step.COMPLETED, f"stopped at milestone {index}/{total}{note}", attempts, False)
                return CodingOutcome(False, attempts, all_files, result.failure, last_response, history,
                                     notes=list(self.report.notes))

        ok, failure, extra = self._integration(spec, all_files, project, stack)
        attempts += extra
        history.append("integration: " + ("passed" if ok else "FAILED"))
        self._emit(Step.COMPLETED, f"{total} milestone(s) built and verified" if ok else "integration failed",
                   attempts, ok, files=all_files)
        return CodingOutcome(ok, attempts, all_files, "all checks passed" if ok else failure, last_response, history,
                             notes=list(self.report.notes))

    def _integration(self, spec: ProjectSpecification, files: list[str], project: str,
                     stack: str) -> tuple[bool, str, int]:
        """Run every test the build created (or the user's command) over the whole result."""
        tests = [f for f in files if is_test_file(f)]
        if not files or not (tests or self.cfg.test_command):
            return True, "", 0
        self._check_cancel()
        report = self.verify(files, 0, tests)
        if report.ok:
            return True, "", 0
        criteria = "\n".join(f"- {c}" for c in spec.integration_criteria)
        task = f"Integration: make the finished program pass all of its tests together.\n{criteria}"
        context: dict[str, str] = {}
        self._add_files(context, report.failing_files + files)
        done = "\n".join(m.summary for m in self.report.milestones if m.success)
        stage = _Stage(task, context, background=[("Project", project), ("Stack", stack),
                                                  ("Completed milestones", done)],
                       guidance=self._guidance(None, [], "", task),
                       test_files=lambda _changed: tests, initial_failure=report.output, label="integration ")
        result = self._run_stage(stage, spec)
        return result.success, result.failure, result.attempts

    def _milestone_summary(self, index: int, m: Milestone, files: list[str]) -> str:
        """A few lines the next milestones see instead of the transcript."""
        index_map = self.repo.refresh()
        sigs: list[str] = []
        for f in files:
            idx = index_map.get(f)
            if idx is None or is_test_file(f):
                continue
            sigs += [f"{f}: {s.signature}" for s in idx.symbols if "." not in s.name][:6]
        body = "\n".join(f"    {s}" for s in sigs[:12])
        return f"M{index} {m.title} (verified): {', '.join(files)}" + (f"\n{body}" if body else "")


# ===================================================================== helpers
_FAILED_TEST = re.compile(r"^FAILED ([\w./\\-]+\.py)::(\w+)", re.M)
JUDGE_MAX_TESTS = 4
_NOT_MET = re.compile(r"^\W*(\d+)\W+NOT MET\b\W*(.*)$", re.M | re.I)


def _failed_alike(results: str) -> list[str]:
    """Case lines where both versions stopped with the same error: usually a badly written case."""
    pairs = re.compile(r"\| before: (ERROR .*?) \| after: (ERROR .*)$")
    return [ln for ln in results.splitlines() if (m := pairs.search(ln)) and m[1] == m[2]]


_CASE_LINE = re.compile(r"^CASE .*?\| before: (.*?) \| after: (.*)$")
_TIMING = re.compile(r"\s*\[\d+(?:\.\d+)? s\]")
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
_WANTED_PART = re.compile(r"\b(?:should|expected|implies|ought|correct (?:is|would be)|must)\b(.*)$", re.I | re.S)
_IN_LINE_BEFORE = re.compile(r"\bbefore:?\s*([^,;|]+?)\s*(?:,|;|\|)?\s*after:?\s*([^,;|]+)", re.I)


def _numbers(text: str) -> frozenset[str]:
    """The numbers in a value, written one way: 100.0 and 100 match, as do 2023-02-14 and date(2023, 2, 14)."""
    found = set()
    for n in _NUMBER.findall(text):
        value = float(n)
        found.add(str(int(value)) if value == int(value) else repr(value))
    # A date written 2023-02-14 reads as 2023, -2, -14: the signs belong to the separators.
    return frozenset(s.lstrip("-") for s in found)


def _changed_cases(observed: str) -> list[str]:
    """One DEFECT line per side-by-side case whose result changed (timings aside)."""
    out = []
    for line in observed.splitlines():
        line = _TIMING.sub("", line.strip())
        m = _CASE_LINE.match(line)
        if m and m[1].strip() != m[2].strip():
            name = line[len("CASE "):].split("|", 1)[0].strip()
            out.append(f"DEFECT: {name}: a cleanup changed the result from {m[1].strip()[:150]} to "
                       f"{m[2].strip()[:150]}; it should stay {m[1].strip()[:150]}")
    return out


def _planned_functions(planned: str) -> set[str]:
    """Names of the functions the inspection's FIX lines change ("FIX: Invoice.total: ..." gives total)."""
    names = set()
    for line in planned.splitlines():
        m = re.match(r"\s*FIX:\s*([\w.]+)", line)
        if m:
            names.add(m[1].rsplit(".", 1)[-1])
    return names


def _reverts_planned(defect: str, planned: str, observed: str) -> bool:
    """True when a review finding asks for a planned function's original result back.

    The review compares old and new code, so a planned fix shows up as a difference, and small models then call it a
    defect ("before 100.0, after 90.0, should be 100.0") and the repair undoes a correct fix."""
    names = _planned_functions(planned)
    if not names or not any(re.search(rf"\b{re.escape(n)}\b", defect) for n in names):
        return False
    wanted = _WANTED_PART.search(defect)
    if not wanted or not (want := _numbers(wanted[1])):
        return False
    pairs = [(m[1], m[2]) for ln in observed.splitlines() if (m := _CASE_LINE.match(_TIMING.sub("", ln.strip())))]
    pairs += _IN_LINE_BEFORE.findall(defect[:wanted.start()])
    for before, after in pairs:
        if "ERROR" in before or "ERROR" in after:
            continue
        old, new = _numbers(before), _numbers(after)
        if old != new and want == old:
            return True
    return False


def _docstring_nodes(tree: ast.AST) -> dict[str, ast.Constant]:
    """Docstring literal of the module, each class and each function, keyed by qualified name."""
    found: dict[str, ast.Constant] = {}

    def walk(node: ast.AST, prefix: str) -> None:
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) \
                and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
            found[prefix or "<module>"] = body[0].value
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                walk(child, f"{prefix}.{child.name}" if prefix else child.name)

    walk(tree, "")
    return found


def keep_docstrings(original: str, changed: str) -> tuple[str, list[str]]:
    """Put back every docstring that a change rewrote; the original docstrings are the specification.

    Returns the text and the names whose docstring was put back. Docstrings that are new or removed are left alone."""
    try:
        old_tree, new_tree = ast.parse(original), ast.parse(changed)
    except SyntaxError:
        return changed, []
    old_docs, new_docs = _docstring_nodes(old_tree), _docstring_nodes(new_tree)
    old_bytes, new_bytes = original.encode("utf-8"), changed.encode("utf-8")

    def starts(data: bytes) -> list[int]:
        offsets = [0]
        for i, b in enumerate(data):
            if b == 10:
                offsets.append(i + 1)
        return offsets

    old_lines, new_lines = starts(old_bytes), starts(new_bytes)

    def span(node: ast.Constant, lines: list[int]) -> tuple[int, int]:
        return lines[node.lineno - 1] + node.col_offset, lines[node.end_lineno - 1] + node.end_col_offset

    swaps = []
    for name, node in new_docs.items():
        old = old_docs.get(name)
        if old is None or old.value == node.value:
            continue
        a, b = span(old, old_lines)
        swaps.append((*span(node, new_lines), old_bytes[a:b], name))
    if not swaps:
        return changed, []
    for start, end, text, _ in sorted(swaps, reverse=True):
        new_bytes = new_bytes[:start] + text + new_bytes[end:]
    result = new_bytes.decode("utf-8")
    try:
        ast.parse(result)
    except SyntaxError:
        return changed, []
    return result, sorted(s[3] for s in swaps)


def _marked_lines(reply: str, *marks: str) -> list[str]:
    """Lines such as "DEFECT: ...". Models also write "**DEFECT**: ...", "1. DEFECT ..." or "- Defect - ..."."""
    mark = re.compile(rf"^[\s\-*#>\d.)]*({'|'.join(marks)})\b[\s*:\-]*(.+)$", re.IGNORECASE | re.MULTILINE)
    again = re.compile(rf"^(?:{'|'.join(marks)})\b[\s*:\-]*")
    return [f"{m[1].upper()}: {again.sub('', m[2].strip(' *'))}" for m in mark.finditer(reply)]


def test_functions(source: str) -> dict[str, tuple[int, int, str]]:
    """Top-level test functions: name -> (first line incl. decorators, last line, source)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    lines = source.splitlines()
    out = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
            start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
            out[node.name] = (start, node.end_lineno or node.lineno, "\n".join(lines[start - 1:node.end_lineno]))
    return out


def remove_functions(source: str, spans: list[tuple[int, int]]) -> str:
    drop = {i for a, b in spans for i in range(a, b + 1)}
    kept = [ln for i, ln in enumerate(source.splitlines(), 1) if i not in drop]
    return re.sub(r"\n{4,}", "\n\n\n", "\n".join(kept)).rstrip() + "\n"


def _failure_excerpt(output: str, name: str, limit: int = 1500) -> str:
    """The pytest failure section for one test, or the summary line."""
    m = re.search(rf"_{{3,}} {re.escape(name)} _{{3,}}\n(.*?)(?=\n_{{3,}} |\n={{3,}} )", output, re.S)
    text = m.group(1) if m else "\n".join(ln for ln in output.splitlines() if name in ln)
    return text[-limit:]


_FENCED = re.compile(r"```[ \t]*(?:python|py)?[ \t]*\n(.*?)```", re.S | re.I)


def extract_tests(reply: str, default_path: str) -> tuple[str, str, str]:
    """(path, code, problem) from a test-writer reply. Accepts an edit block for a test file,
    a fenced code block, or a bare file. ``code`` is empty when nothing usable was found."""
    path, candidates = default_path, []
    for b in parse_blocks(reply):
        if is_test_file(b.path):
            path = b.path.replace("\\", "/")
            candidates.append(b.replace)
    candidates += _FENCED.findall(reply)
    candidates += _salvage_truncated(reply)
    candidates.append(reply)
    first_error = ""
    for code in candidates:  # the first block that parses wins; a broken one does not end the search
        code = code.strip("\n") + "\n"
        if "def test_" not in code:
            continue
        try:
            ast.parse(code)
        except SyntaxError as exc:
            first_error = first_error or f"the test code has a syntax error on line {exc.lineno}: {exc.msg}"
            continue
        return path, _add_missing_imports(_dedupe_tests(code)), ""
    return path, "", first_error or "no pytest test functions (def test_...) were found"


_OPEN_FENCE = re.compile(r"```[ \t]*(?:python|py)?[ \t]*\n", re.I)
_TOP_LEVEL = re.compile(r"^(?:@|def |async def |class )", re.M)


_STD_IMPORTS = {"sys": "import sys", "os": "import os", "subprocess": "import subprocess", "json": "import json",
                "re": "import re", "shutil": "import shutil", "tempfile": "import tempfile", "pytest": "import pytest",
                "string": "import string", "math": "import math", "csv": "import csv",
                "Path": "from pathlib import Path"}


def _dedupe_tests(code: str) -> str:
    """Small models can loop, writing the same test again and again: keep each name's first copy."""
    tree = ast.parse(code)
    seen: set[str] = set()
    spans = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in seen:
                start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
                spans.append((start, node.end_lineno or node.lineno))
            seen.add(node.name)
    return remove_functions(code, spans) if spans else code


def _add_missing_imports(code: str) -> str:
    """'sys' used but never imported is the most common writer slip; add plain standard imports."""
    tree = ast.parse(code)
    bound = {a.asname or a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
             for a in n.names}
    bound |= {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef))}
    bound |= {t.id for n in ast.walk(tree) if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    bound |= {a.arg for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
              for a in n.args.args}
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    missing = [_STD_IMPORTS[name] for name in sorted(used - bound) if name in _STD_IMPORTS]
    return "\n".join(missing) + "\n" + code if missing else code


def _salvage_truncated(reply: str) -> list[str]:
    """A test file cut off mid-function (the reply ran into the context limit, unclosed fence):
    keep every complete top-level definition before the cut."""
    opens = list(_OPEN_FENCE.finditer(reply))
    if not opens or reply.count("```") % 2 == 0:
        return []
    body = reply[opens[-1].end():]
    cuts = [m.start() for m in _TOP_LEVEL.finditer(body)]
    for cut in reversed(cuts):
        head = body[:cut].rstrip() + "\n"
        try:
            ast.parse(head)
        except SyntaxError:
            continue
        if "def test_" in head:
            return [head]
    return []


def _public_api_stub(source: str) -> str:
    """Extract only the public API surface (classes, signatures, docstrings, constants, CLI marker)
    with function bodies replaced by ``...`` so test writers cannot mirror implementation bugs."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source
    lines = source.splitlines()
    out: list[str] = []
    has_cli = False

    def _sig_lines(node: ast.AST) -> str:
        lineno = getattr(node, "lineno", 1)
        body = getattr(node, "body", [])
        body_start = body[0].lineno if body else lineno + 1
        end = min(len(lines), max(lineno, body_start - 1), lineno + 6)
        return "\n".join(lines[lineno - 1 : end])

    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            seg = ast.get_source_segment(source, node)
            if seg:
                out.append(seg)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            seg = ast.get_source_segment(source, node)
            if seg and len(seg) <= 160:
                out.append(seg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("_") and not node.name.startswith("__"):
                continue
            out.append(_sig_lines(node))
            doc = ast.get_docstring(node)
            if doc:
                out.append(f'    """{doc[:200]}"""')
            out.append("    ...")
        elif isinstance(node, ast.ClassDef):
            out.append(_sig_lines(node))
            doc = ast.get_docstring(node)
            if doc:
                out.append(f'    """{doc[:200]}"""')
            methods_added = False
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if item.name.startswith("_") and not item.name.startswith("__"):
                        continue
                    out.append(_sig_lines(item))
                    mdoc = ast.get_docstring(item)
                    if mdoc:
                        out.append(f'        """{mdoc[:160]}"""')
                    out.append("        ...")
                    methods_added = True
            if not methods_added:
                out.append("    ...")
        elif isinstance(node, ast.If):
            seg = ast.get_source_segment(source, node.test) or ""
            if "__main__" in seg:
                has_cli = True
    if has_cli:
        out.append('\nif __name__ == "__main__":\n    ...  # CLI entry point')
    return ("\n\n".join(out) + "\n") if out else source


def _sampling(fn: Callable, temperature: float, seed: int | None) -> dict:
    """Keyword arguments for chat()/stream(). ``seed`` is passed only to models that accept
    it, so simple ChatModel implementations (and test fakes) keep working."""
    kw: dict = {"temperature": temperature}
    if seed is not None and _accepts_seed(fn):
        kw["seed"] = seed
    return kw


def _accepts_seed(fn: Callable) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return "seed" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _render_plan(plan: ExecutionPlan) -> str:
    parts = []
    if plan.target_files:
        parts.append("Files: " + ", ".join(plan.target_files))
    if plan.steps:
        parts.append("Steps:\n" + "\n".join(f"- {s}" for s in plan.steps))
    if plan.edge_cases:
        parts.append("Handle:\n" + "\n".join(f"- {e}" for e in plan.edge_cases))
    if plan.caller_impacts:
        parts.append("Keep working:\n" + "\n".join(f"- {c}" for c in plan.caller_impacts[:8]))
    if plan.verification_steps:
        parts.append("Verified by:\n" + "\n".join(f"- {v}" for v in plan.verification_steps))
    return "\n".join(parts)


def _milestone_text(m: Milestone, index: int, total: int) -> str:
    lines = [f"Milestone {index}/{total}: {m.title}", f"Goal: {m.goal}"]
    if m.deliverables:
        lines.append("Deliverables:\n" + "\n".join(f"- {d}" for d in m.deliverables))
    if m.files_hint:
        lines.append("Files: " + ", ".join(m.files_hint))
    if m.acceptance:
        lines.append("Done when:\n" + "\n".join(f"- {a}" for a in m.acceptance))
    lines.append("Write complete, working code and real tests for this milestone only.")
    return "\n".join(lines)


def _milestone_dict(m: Milestone) -> dict:
    return {"id": m.id, "title": m.title, "goal": m.goal, "files": list(m.files_hint)}
