"""User-gated self-evolution.

Ogun reads its own reasoning code and its failure logs, then proposes ONE
improvement as SEARCH/REPLACE edits limited to ``ogun/reasoning/``, ``skills/``
and ``plugins/``.

    propose_upgrade()  reads only. It never writes a file.
    apply_upgrade()    refuses unless ``user_approved is True`` (the literal value
                       True, not a truthy string), re-checks that the proposal is
                       still valid and its files are unchanged, snapshots them,
                       applies the edit, runs pytest + ruff + boundary_check, and
                       restores the snapshot if any check fails or raises.

Every apply attempt, refused or not, is appended to ``.ogun/evolution_log.jsonl``.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import shutil
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ogun.core.edits import Patcher, parse_blocks, unified_diff
from ogun.core.llm_client import ChatModel
from ogun.core.types import Message
from ogun.core.workspace import Workspace

from . import prompts
from .schema import extract_json

ALLOWED_ROOTS = ("ogun/reasoning/", "skills/", "plugins/")
DEFAULT_EVIDENCE = ("training/data/dpo_pairs.jsonl", ".ogun/runs")
LOG_PATH = ".ogun/evolution_log.jsonl"

CATEGORIES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("patch_mismatch", re.compile(r"SEARCH text not found|occurs \d+ times|could not be applied", re.I)),
    ("syntax", re.compile(r"SyntaxError|IndentationError|invalid syntax", re.I)),
    ("undefined_name", re.compile(r"F821|undefined name|NameError", re.I)),
    ("import_error", re.compile(r"ImportError|ModuleNotFoundError|F401", re.I)),
    ("test_failure", re.compile(r"AssertionError|FAILED|assert ", re.I)),
    ("stub", re.compile(r"TODO|NotImplementedError|placeholder", re.I)),
    ("timeout", re.compile(r"timed out|timeout", re.I)),
    ("duplicate", re.compile(r"duplicate of an earlier attempt", re.I)),
)

GUIDANCE: dict[str, str] = {
    "patch_mismatch": ("Copy SEARCH text character for character from the CURRENT file shown in the context, "
                       "including indentation and blank lines. Use 2-5 lines that are unique in the file. "
                       "Never retype code from memory."),
    "syntax": ("Before emitting a block, check that every opened bracket, quote and block is closed and that "
               "indentation matches the surrounding code exactly."),
    "undefined_name": ("Every name you use must be defined, imported, or a parameter. When you add a call to a "
                       "helper, add the helper or its import in the same reply."),
    "import_error": ("Import only modules that exist in the project or were listed as installed. Prefer the "
                     "standard library fallback named in the research brief."),
    "test_failure": ("Read the assertion in the verification output, find the expected value, and change the "
                     "code (not the test) so the expected value is produced, including edge cases."),
    "stub": "Write the full implementation. No TODO, pass-only bodies, NotImplementedError or mock data.",
    "timeout": "Avoid unbounded loops and blocking calls; add timeouts to network and subprocess calls.",
    "duplicate": "When a repair is requested, change approach: do not resend the previous edit.",
}


class UpgradeRejected(PermissionError):
    """Raised when an upgrade is applied without explicit user approval."""


class UpgradeStale(RuntimeError):
    """Raised when a target file changed after the proposal was made."""


@dataclass(frozen=True)
class UpgradeProposal:
    id: str
    target: str
    rationale: str
    expected_benefit: str
    edit: str                              # SEARCH/REPLACE blocks
    files: tuple[str, ...]
    base_hashes: tuple[tuple[str, str], ...]  # (path, sha256 or "" for a new file)
    evidence: str = ""
    problems: tuple[str, ...] = ()
    source: str = "model"

    @property
    def valid(self) -> bool:
        return not self.problems and bool(self.files)

    def describe(self) -> str:
        """Text to show the user before asking for approval."""
        status = "ready to apply" if self.valid else "NOT applicable: " + "; ".join(self.problems)
        return (f"Upgrade {self.id} ({status})\nTarget: {self.target}\nFiles: {', '.join(self.files)}\n"
                f"Why: {self.rationale}\nExpected benefit: {self.expected_benefit}\n\n{self.edit}")


@dataclass
class CheckResult:
    name: str
    ok: bool
    output: str = ""


@dataclass
class UpgradeResult:
    applied: bool
    rolled_back: bool
    checks: list[CheckResult] = field(default_factory=list)
    message: str = ""


@dataclass
class Evidence:
    counts: Counter
    samples: dict[str, list[str]]
    files_read: list[str]

    def summary(self) -> str:
        if not self.counts:
            return "No failures recorded yet."
        lines = [f"- {cat}: {n} failure(s)" for cat, n in self.counts.most_common()]
        for cat, examples in self.samples.items():
            lines += [f"  e.g. [{cat}] {e}" for e in examples[:2]]
        return "\n".join(lines)


VerifyFn = Callable[[], list[CheckResult]]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _allowed(path: str) -> bool:
    p = path.replace("\\", "/")
    return (not p.startswith("/") and ":" not in p and ".." not in p.split("/")
            and any(p.startswith(root) for root in ALLOWED_ROOTS))


class SelfEvolutionEngine:
    def __init__(self, root: str | Path, llm: ChatModel | None = None,
                 evidence_paths: Iterable[str | Path] | None = None, log_path: str | Path | None = None,
                 temperature: float = 0.2):
        self.root = Path(root).resolve()
        self.ws = Workspace(self.root)
        self.patcher = Patcher(self.ws)
        self.llm = llm
        self.evidence_paths = [self.root / p for p in (evidence_paths or DEFAULT_EVIDENCE)]
        self.log_path = self.root / (log_path or LOG_PATH)
        self.temperature = temperature

    # ------------------------------------------------------------- evidence
    def collect_evidence(self) -> Evidence:
        counts: Counter = Counter()
        samples: dict[str, list[str]] = {}
        read: list[str] = []
        files: list[Path] = []
        for p in self.evidence_paths:
            if p.is_dir():
                files += sorted(p.glob("*.jsonl")) + sorted(p.glob("*.log"))
            elif p.is_file():
                files.append(p)
        for f in files:
            read.append(f.relative_to(self.root).as_posix() if self.root in f.parents else str(f))
            with open(f, encoding="utf-8", errors="replace") as fh:
                for i, line in enumerate(fh):
                    if i >= 20_000:
                        break
                    text = _failure_text(line)
                    if not text:
                        continue
                    for cat, rx in CATEGORIES:
                        if rx.search(text):
                            counts[cat] += 1
                            samples.setdefault(cat, [])
                            if len(samples[cat]) < 3:
                                samples[cat].append(text.strip().replace("\n", " ")[:160])
                            break
        return Evidence(counts, samples, read)

    def reasoning_sources(self, focus: str = "", max_chars: int = 12_000) -> str:
        """Outline of ogun/reasoning (always) plus the full text of files the focus names."""
        parts, budget = [], max_chars
        for f in sorted((self.root / "ogun" / "reasoning").glob("*.py")):
            rel = f.relative_to(self.root).as_posix()
            text = f.read_text(encoding="utf-8")
            if focus and (f.stem in focus or rel in focus) and len(text) <= budget:
                parts.append(f"### {rel}\n```python\n{text}\n```")
                budget -= len(text)
            else:
                defs = [ln.strip() for ln in text.splitlines() if ln.lstrip().startswith(("def ", "class "))]
                parts.append(f"### {rel} ({len(text.splitlines())} lines)\n" + "\n".join(defs[:40]))
        return "\n\n".join(parts)

    # --------------------------------------------------------------- propose
    def validate_edit(self, edit: str) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...], tuple[str, ...]]:
        """Dry run: (files, base hashes, problems). Never writes."""
        blocks = parse_blocks(edit)
        if not blocks:
            return (), (), ("no SEARCH/REPLACE blocks in the edit",)
        problems = [f"{b.path}: outside the allowed folders {', '.join(ALLOWED_ROOTS)}"
                    for b in blocks if not _allowed(b.path)]
        if problems:
            return (), (), tuple(dict.fromkeys(problems))
        pending, originals, error = self.patcher.preview(blocks)
        if error:
            return (), (), (error,)
        for path, text in pending.items():
            if path.endswith(".py"):
                try:
                    ast.parse(text, filename=path)
                except SyntaxError as exc:
                    problems.append(f"{path}:{exc.lineno}: would not parse: {exc.msg}")
        files = tuple(sorted(pending))
        hashes = tuple((p, _sha(originals[p]) if originals[p] is not None else "") for p in files)
        return files, hashes, tuple(problems)

    def preview_diff(self, proposal: UpgradeProposal) -> str:
        """Unified diff of what applying ``proposal`` would change. Writes nothing."""
        blocks = parse_blocks(proposal.edit)
        if not blocks or not all(_allowed(b.path) for b in blocks):
            return ""
        pending, originals, error = self.patcher.preview(blocks)
        if error:
            return ""
        return "".join(unified_diff(p, originals[p] or "", pending[p]) for p in sorted(pending))

    def _proposal(self, target: str, rationale: str, benefit: str, edit: str, evidence: str,
                  source: str) -> UpgradeProposal:
        files, hashes, problems = self.validate_edit(edit)
        pid = _sha(edit + rationale)[:12]
        return UpgradeProposal(pid, target or (files[0] if files else ""), rationale, benefit, edit, files, hashes,
                               evidence, problems, source)

    def propose_upgrade(self, focus: str = "") -> UpgradeProposal:
        """Build a proposal. Reads files and logs; writes nothing."""
        evidence = self.collect_evidence()
        summary = evidence.summary()
        if self.llm is not None:
            reply = self.llm.chat([Message("system", prompts.EVOLVE_SYSTEM),
                                   Message("user", prompts.evolve_message(summary, self.reasoning_sources(focus),
                                                                          focus))],
                                  temperature=self.temperature)
            data = extract_json(reply)
            if data and data.get("edit"):
                return self._proposal(str(data.get("target", "")), str(data.get("rationale", "")),
                                      str(data.get("expected_benefit", "")), str(data["edit"]), summary, "model")
        return self._heuristic_proposal(evidence, summary)

    def _heuristic_proposal(self, evidence: Evidence, summary: str) -> UpgradeProposal:
        """Without a model: turn the most frequent failure into a learned skill."""
        for cat, n in evidence.counts.most_common():
            path = f"skills/learned-{cat.replace('_', '-')}/SKILL.md"
            if (self.root / path).exists() or cat not in GUIDANCE:
                continue
            triggers = ", ".join(sorted({cat.replace("_", " "), *cat.split("_")}))
            body = (f"---\nname: learned-{cat.replace('_', '-')}\n"
                    f"description: Avoid the most frequent recorded failure ({cat}, {n} times)\n"
                    f"triggers: [{triggers}]\nallowed_tools: []\n---\n\n"
                    f"# Avoid: {cat.replace('_', ' ')}\n\n{GUIDANCE[cat]}\n\nRecorded examples:\n"
                    + "".join(f"- {s}\n" for s in evidence.samples.get(cat, [])))
            edit = f"{path}\n<<<<<<< SEARCH\n=======\n{body}>>>>>>> REPLACE\n"
            return self._proposal(path, f"'{cat}' is the most frequent failure ({n} times) in the logs.",
                                  f"Fewer {cat.replace('_', ' ')} failures on matching tasks.", edit, summary,
                                  "heuristic")
        return UpgradeProposal("none", "", "No new evidence-backed improvement found.", "", "", (), (), summary,
                               ("nothing to propose",), "heuristic")

    # ----------------------------------------------------------------- apply
    def apply_upgrade(self, proposal: UpgradeProposal, user_approved: bool,
                      verify_fn: VerifyFn | None = None) -> UpgradeResult:
        if user_approved is not True:
            self._log(proposal, "refused", None)
            raise UpgradeRejected("Self-upgrades need explicit user approval: call apply_upgrade(..., "
                                  "user_approved=True) only after the user has said yes to this proposal.")
        # Never trust the proposal object: validate the edit again from scratch.
        files, hashes, problems = self.validate_edit(proposal.edit)
        if problems or not files:
            self._log(proposal, "invalid", None)
            return UpgradeResult(False, False, message="proposal is not applicable: " + "; ".join(problems or
                                                                                                ("no files",)))
        if files != proposal.files or hashes != proposal.base_hashes:
            self._log(proposal, "stale", None)
            raise UpgradeStale("files changed since this proposal was made; propose again")

        snapshot = self.patcher.snapshot(list(files))
        patch = self.patcher.apply_text(proposal.edit)
        if not patch.ok:
            self.patcher.restore(snapshot)
            self._log(proposal, "patch_failed", None)
            return UpgradeResult(False, True, message=patch.error)

        try:
            checks = (verify_fn or self.default_verify)()
        except Exception as exc:  # noqa: BLE001 - any verifier crash must still roll back
            checks = [CheckResult("verify", False, f"{type(exc).__name__}: {exc}")]
        if not checks or not all(c.ok for c in checks):
            self.patcher.restore(snapshot)
            self._log(proposal, "rolled_back", checks)
            failed = ", ".join(c.name for c in checks if not c.ok) or "no checks ran"
            return UpgradeResult(False, True, checks, f"verification failed ({failed}); all changes rolled back")
        self._log(proposal, "applied", checks)
        return UpgradeResult(True, False, checks, f"applied to {', '.join(files)}")

    def default_verify(self) -> list[CheckResult]:
        py = sys.executable
        commands = [("pytest", [py, "-m", "pytest", "-q", "-x"]),
                    ("boundary_check", [py, "-m", "ogun.core.boundary_check"])]
        ruff = shutil.which("ruff")
        commands.insert(1, ("ruff", [ruff, "check", "."] if ruff else [py, "-m", "ruff", "check", "."]))
        results = []
        for name, args in commands:
            res = self.ws.run(args, timeout=900)
            results.append(CheckResult(name, res.ok, res.output[-4000:]))
        return results

    def _log(self, proposal: UpgradeProposal, outcome: str, checks: list[CheckResult] | None) -> None:
        record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "id": proposal.id, "outcome": outcome,
                  "files": list(proposal.files), "rationale": proposal.rationale,
                  "checks": [asdict(c) | {"output": c.output[-500:]} for c in checks or []]}
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
        except OSError:
            pass


def _failure_text(line: str) -> str:
    """The failure text in one log line: JSON records (DPO pairs, loop events) or plain text."""
    line = line.strip()
    if not line:
        return ""
    try:
        rec = json.loads(line)
    except ValueError:
        return line
    if not isinstance(rec, dict):
        return ""
    if rec.get("ok") is True:
        return ""
    for key in ("failure", "error", "verify_output", "output", "message", "rejected_reason"):
        if rec.get(key):
            return str(rec[key])
    return str(rec.get("rejected", ""))[:400] if "rejected" in rec else ""
