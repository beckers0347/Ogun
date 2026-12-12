"""Deterministic Read -> Plan -> Patch -> Verify engine with fresh-context repair.

Progress is reported as structured ``LoopEvent`` objects through ``on_event`` so
any front end can render it. A ``threading.Event`` passed as ``cancel`` stops the
run between steps (and between streamed tokens when the model supports streaming).
"""

from __future__ import annotations

import ast
import hashlib
import re
import shlex
import shutil
import sys
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from ogun.core.types import CodingOutcome, Message
from ogun.core.workspace import Workspace

from . import prompts
from .events import Cancelled, EventSink, LoopEvent, Step
from .patcher import Patcher, parse_blocks
from .repo_map import RepoMap

TEMPERATURES: tuple[float, ...] = (0.2, 0.3, 0.45)
_IDENT = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b")
_PATHLIKE = re.compile(r"[\w./\\-]+\.\w{1,6}")
RUFF_GATE = "E9,F63,F7,F82"


def split_command(cmd: str) -> list[str]:
    """shlex split that also works for quoted Windows paths with backslashes."""
    if sys.platform != "win32":
        return shlex.split(cmd)
    return [a[1:-1] if len(a) >= 2 and a[0] == a[-1] == '"' else a for a in shlex.split(cmd, posix=False)]


class ChatModel(Protocol):
    def chat(self, messages: Sequence[Message], temperature: float = 0.2) -> str: ...


@dataclass
class VerifyReport:
    ok: bool
    output: str
    failing_files: list[str] = field(default_factory=list)


@dataclass
class LoopConfig:
    max_attempts: int = 3
    test_command: str | None = None
    test_timeout: float = 300.0
    use_ruff: bool = True
    rollback_on_failure: bool = True
    max_context_files: int = 6
    max_file_chars: int = 24_000
    stream: bool = True  # use llm.stream() when available (enables mid-reply stop)


class CodingLoop:
    def __init__(self, llm: ChatModel, workspace: Workspace, config: LoopConfig | None = None,
                 log: Callable[[str], None] | None = None, on_event: EventSink | None = None,
                 cancel: threading.Event | None = None):
        self.llm = llm
        self.ws = workspace
        self.cfg = config or LoopConfig()
        self.repo = RepoMap(workspace)
        self.patcher = Patcher(workspace)
        self.log = log or (lambda _msg: None)
        self.on_event = on_event
        self.cancel = cancel or threading.Event()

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
            return self.ws.exists(rel)
        except ValueError:
            return False

    # ------------------------------------------------------------------ read
    def gather_context(self, task: str, files: Sequence[str] = ()) -> tuple[dict[str, str], str]:
        chosen: list[str] = [f for f in files if self._safe_exists(f)]
        # Paths named in the task ("edit src/app.py") are read directly.
        for token in _PATHLIKE.findall(task):
            rel = token.replace("\\", "/").rstrip(".")
            rel = rel[2:] if rel.startswith("./") else rel
            if rel not in chosen and self._safe_exists(rel) and self.ws.resolve(rel).is_file():
                chosen.append(rel)
        impact_lines: list[str] = []
        for ident in dict.fromkeys(_IDENT.findall(task)):
            syms = self.repo.find_symbols(ident, exact=True)
            for sym in syms:
                if sym.file not in chosen:
                    chosen.append(sym.file)
            if syms:
                hits = self.repo.find_callers_and_impacts(ident)
                for c in hits["callers"][:10]:
                    impact_lines.append(f"- {c.file}:{c.line} {c.caller} calls {ident}()")
                    if c.file not in chosen:
                        chosen.append(c.file)
        texts = {rel: self.ws.read(rel)[: self.cfg.max_file_chars] for rel in chosen[: self.cfg.max_context_files]}
        return texts, "\n".join(impact_lines)

    # ---------------------------------------------------------------- verify
    def verify(self, changed: Sequence[str], attempt: int = 0) -> VerifyReport:
        py_files = [f for f in changed if f.endswith(".py") and self._safe_exists(f)]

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
        if failures:
            return VerifyReport(False, "\n".join(failures), failing)

        if self.cfg.use_ruff and py_files:
            if shutil.which("ruff"):
                self._check_cancel()
                res = self.ws.run(["ruff", "check", "--no-cache", "--select", RUFF_GATE,
                                   "--output-format", "concise", *py_files])
                self._emit(Step.LINT, "ruff ok" if res.ok else "ruff FAILED", attempt, res.ok, output=res.output)
                if not res.ok:
                    return VerifyReport(False, "ruff:\n" + res.output, self._files_in(res.output, py_files))
            else:
                self._emit(Step.LINT, "ruff not installed: lint skipped", attempt, None)

        if self.cfg.test_command:
            self._check_cancel()
            self._emit(Step.TEST, f"running: {self.cfg.test_command}", attempt, None)
            res = self.ws.run(split_command(self.cfg.test_command), timeout=self.cfg.test_timeout)
            self._emit(Step.TEST, f"tests {'passed' if res.ok else 'FAILED'} in {res.duration_s:.1f}s",
                       attempt, res.ok, output=res.output)
            if not res.ok:
                return VerifyReport(False, f"$ {self.cfg.test_command}\n{res.output}",
                                    self._files_in(res.output, list(changed)))
        return VerifyReport(True, "all checks passed")

    def _files_in(self, output: str, fallback: list[str]) -> list[str]:
        found: list[str] = []
        normalized = output.replace("\\", "/")
        for path in self.ws.iter_files((".py",)):
            rel = self.ws.rel(path)
            if rel in normalized and rel not in found:
                found.append(rel)
        return found or list(fallback)

    # ------------------------------------------------------------------- llm
    def _ask(self, messages: list[Message], temperature: float, attempt: int) -> str:
        stream = getattr(self.llm, "stream", None)
        if not (self.cfg.stream and callable(stream)):
            reply = self.llm.chat(messages, temperature=temperature)
            self._check_cancel()
            return reply
        parts: list[str] = []
        for chunk in stream(messages, temperature=temperature):
            self._check_cancel()
            parts.append(chunk)
            self._emit(Step.TOKEN, chunk, attempt, text=chunk)
        return "".join(parts)

    # ------------------------------------------------------------------- run
    def run(self, task: str, files: Sequence[str] = ()) -> CodingOutcome:
        touched: list[str] = []
        snapshot: dict[str, str | None] = {}
        history: list[str] = []
        response = ""
        failure = ""
        attempt = 0
        try:
            self._check_cancel()
            context, impacts = self.gather_context(task, files)
            self._emit(Step.SCAN, f"read {len(context)} file(s): {', '.join(context) or '(none)'}",
                       files=list(context), impacts=impacts)
            messages = [Message("system", prompts.SYSTEM_PROMPT),
                        Message("user", prompts.task_message(task, context, impacts))]
            seen_hashes: set[str] = set()

            for attempt in range(1, self.cfg.max_attempts + 1):
                temp = TEMPERATURES[min(attempt - 1, len(TEMPERATURES) - 1)]
                self._emit(Step.PLAN, f"attempt {attempt}/{self.cfg.max_attempts} at temperature {temp}",
                           attempt, temperature=temp)
                response = self._ask(messages, temp, attempt)
                blocks = parse_blocks(response)
                self._emit(Step.RESPONSE, f"model replied with {len(blocks)} edit block(s)", attempt,
                           text=response, blocks=len(blocks))

                digest = hashlib.sha256("\n".join(f"{b.path}\0{b.search}\0{b.replace}"
                                                  for b in blocks).encode()).hexdigest()
                duplicate = digest in seen_hashes
                seen_hashes.add(digest)

                if duplicate:
                    failure = "Duplicate of an earlier attempt: no new change was produced."
                    history.append(f"attempt {attempt}: duplicate response")
                    self._emit(Step.PATCH_FAILED, "duplicate of an earlier attempt", attempt, False)
                else:
                    for b in blocks:
                        if b.path not in snapshot:
                            try:
                                snapshot.update(self.patcher.snapshot([b.path]))
                            except ValueError:  # path outside workspace: the patcher rejects it
                                pass
                    patch = self.patcher.apply_text(response)
                    if not patch.ok:
                        failure = f"Patch could not be applied:\n{patch.error}"
                        history.append(f"attempt {attempt}: patch failed")
                        self._emit(Step.PATCH_FAILED, patch.error.splitlines()[0], attempt, False, error=patch.error)
                        for b in blocks:
                            if b.path not in context and self._safe_exists(b.path):
                                context[b.path] = self.ws.read(b.path)
                    else:
                        touched.extend(f for f in patch.files if f not in touched)
                        created = f" (new: {', '.join(patch.created)})" if patch.created else ""
                        self._emit(Step.PATCH, f"patched {', '.join(patch.files)}{created}", attempt, True,
                                   files=patch.files, created=patch.created, diffs=patch.diffs)
                        report = self.verify(patch.files, attempt)
                        if report.ok:
                            history.append(f"attempt {attempt}: verified")
                            self._emit(Step.VERIFIED, "all checks passed", attempt, True)
                            outcome = CodingOutcome(True, attempt, touched, report.output, response, history)
                            self._emit(Step.DONE, f"verified after {attempt} attempt(s)", attempt, True)
                            return outcome
                        failure = report.output
                        history.append(f"attempt {attempt}: verify failed")
                        self._emit(Step.VERIFY_FAILED, failure.splitlines()[0] if failure else "verify failed",
                                   attempt, False, output=failure)
                        for f in report.failing_files:
                            if self._safe_exists(f):
                                context[f] = self.ws.read(f)

                if attempt < self.cfg.max_attempts:
                    self._check_cancel()
                    # Fresh 2-message repair turn: the old conversation is dropped on purpose.
                    current = {f: self.ws.read(f) for f in context if self._safe_exists(f)}
                    messages = [Message("system", prompts.SYSTEM_PROMPT),
                                Message("user", prompts.repair_message(task, current, failure, duplicate))]
                    self._emit(Step.REPAIR, f"repair turn {attempt + 1}/{self.cfg.max_attempts}", attempt + 1)
        except Cancelled:
            history.append("cancelled")
            self._rollback(snapshot, history, attempt)
            self._emit(Step.CANCELLED, "stopped by user", attempt, False)
            return CodingOutcome(False, attempt, touched, "stopped by user", response, history, cancelled=True)

        self._rollback(snapshot, history, attempt)
        self._emit(Step.DONE, f"failed after {self.cfg.max_attempts} attempt(s)", attempt, False)
        return CodingOutcome(False, self.cfg.max_attempts, touched, failure, response, history)

    def _rollback(self, snapshot: dict[str, str | None], history: list[str], attempt: int) -> None:
        if self.cfg.rollback_on_failure and snapshot:
            self.patcher.restore(snapshot)
            history.append("rolled back all changes")
            self._emit(Step.ROLLBACK, f"rolled back {len(snapshot)} file(s)", attempt, None, files=list(snapshot))
