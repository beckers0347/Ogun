"""Deterministic Read -> Plan -> Patch -> Verify engine with fresh-context repair."""

from __future__ import annotations

import ast
import hashlib
import re
import shlex
import shutil
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from ogun.core.types import CodingOutcome, Message
from ogun.core.workspace import Workspace

from . import prompts
from .patcher import Patcher, parse_blocks
from .repo_map import RepoMap

TEMPERATURES: tuple[float, ...] = (0.2, 0.3, 0.45)
_IDENT = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b")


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


class CodingLoop:
    def __init__(self, llm: ChatModel, workspace: Workspace, config: LoopConfig | None = None,
                 log: Callable[[str], None] | None = None):
        self.llm = llm
        self.ws = workspace
        self.cfg = config or LoopConfig()
        self.repo = RepoMap(workspace)
        self.patcher = Patcher(workspace)
        self.log = log or (lambda _msg: None)

    # ------------------------------------------------------------------ read
    def gather_context(self, task: str, files: Sequence[str] = ()) -> tuple[dict[str, str], str]:
        chosen: list[str] = [f for f in files if self.ws.exists(f)]
        impact_lines: list[str] = []
        idents = list(dict.fromkeys(_IDENT.findall(task)))
        for ident in idents:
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
        texts = {}
        for rel in chosen[: self.cfg.max_context_files]:
            texts[rel] = self.ws.read(rel)[: self.cfg.max_file_chars]
        return texts, "\n".join(impact_lines)

    # ---------------------------------------------------------------- verify
    def verify(self, changed: Sequence[str]) -> VerifyReport:
        failures: list[str] = []
        failing: list[str] = []
        py_files = [f for f in changed if f.endswith(".py") and self.ws.exists(f)]
        for rel in py_files:
            try:
                ast.parse(self.ws.read(rel), filename=rel)
            except SyntaxError as exc:
                failing.append(rel)
                failures.append(f"SyntaxError in {rel}:{exc.lineno}:{exc.offset}: {exc.msg}\n    {(exc.text or '').rstrip()}")
        if failures:
            return VerifyReport(False, "\n".join(failures), failing)

        if self.cfg.use_ruff and py_files and shutil.which("ruff"):
            res = self.ws.run(["ruff", "check", "--select", "E9,F63,F7,F82", "--output-format", "concise", *py_files])
            if not res.ok:
                return VerifyReport(False, "ruff:\n" + res.output, self._files_in(res.output, py_files))

        if self.cfg.test_command:
            args = split_command(self.cfg.test_command)
            res = self.ws.run(args, timeout=self.cfg.test_timeout)
            if not res.ok:
                return VerifyReport(False, f"$ {self.cfg.test_command}\n{res.output}",
                                    self._files_in(res.output, list(changed)))
        return VerifyReport(True, "all checks passed")

    def _safe_exists(self, rel: str) -> bool:
        try:
            return self.ws.exists(rel)
        except ValueError:
            return False

    def _files_in(self, output: str, fallback: list[str]) -> list[str]:
        found: list[str] = []
        for path in self.ws.iter_files((".py",)):
            rel = self.ws.rel(path)
            if rel in output.replace("\\", "/") and rel not in found:
                found.append(rel)
        return found or list(fallback)

    # ------------------------------------------------------------------- run
    def run(self, task: str, files: Sequence[str] = ()) -> CodingOutcome:
        context, impacts = self.gather_context(task, files)
        self.log(f"read {len(context)} file(s): {', '.join(context) or '(none)'}")
        messages = [Message("system", prompts.SYSTEM_PROMPT),
                    Message("user", prompts.task_message(task, context, impacts))]

        seen_hashes: set[str] = set()
        touched: list[str] = []
        snapshot: dict[str, str | None] = {}
        history: list[str] = []
        response = ""
        failure = ""

        for attempt in range(self.cfg.max_attempts):
            temp = TEMPERATURES[min(attempt, len(TEMPERATURES) - 1)]
            self.log(f"attempt {attempt + 1}/{self.cfg.max_attempts} at temperature {temp}")
            response = self.llm.chat(messages, temperature=temp)

            digest = hashlib.sha256("\n".join(f"{b.path}\0{b.search}\0{b.replace}" for b in parse_blocks(response)).encode()).hexdigest()
            duplicate = digest in seen_hashes
            seen_hashes.add(digest)

            if duplicate:
                failure = "Duplicate of an earlier attempt: no new change was produced."
                history.append(f"attempt {attempt + 1}: duplicate response")
            else:
                for b in parse_blocks(response):
                    if b.path not in snapshot:
                        try:
                            snapshot.update(self.patcher.snapshot([b.path]))
                        except Exception:
                            pass
                patch = self.patcher.apply_text(response)
                if not patch.ok:
                    failure = f"Patch could not be applied:\n{patch.error}"
                    for b in parse_blocks(response):
                        if b.path not in context and self._safe_exists(b.path):
                            context[b.path] = self.ws.read(b.path)
                    history.append(f"attempt {attempt + 1}: patch failed")
                else:
                    touched.extend(f for f in patch.files if f not in touched)
                    report = self.verify(patch.files)
                    if report.ok:
                        history.append(f"attempt {attempt + 1}: verified")
                        return CodingOutcome(True, attempt + 1, touched, report.output, response, history)
                    failure = report.output
                    history.append(f"attempt {attempt + 1}: verify failed")
                    context = {f: self.ws.read(f) for f in report.failing_files if self.ws.exists(f)} or context

            # Fresh 2-message repair turn: old conversation is dropped on purpose.
            current = {f: self.ws.read(f) for f in (context or {}) if self.ws.exists(f)}
            messages = [Message("system", prompts.SYSTEM_PROMPT),
                        Message("user", prompts.repair_message(task, current, failure, duplicate))]

        if self.cfg.rollback_on_failure and snapshot:
            self.patcher.restore(snapshot)
            history.append("rolled back all changes")
        return CodingOutcome(False, self.cfg.max_attempts, touched, failure, response, history)
