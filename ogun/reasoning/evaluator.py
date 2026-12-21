"""Deterministic Best-of-N scoring of candidate implementations.

The coding layer generates candidates and runs verification; this module only
scores the results, so the choice is reproducible and testable without a model.

Score (0..1):
    syntax 0.30   all changed Python files parse and compile
    lint   0.20   ruff error rules clean
    tests  0.40   passed / total (or 1.0 / 0.0 when only pass/fail is known)
    plan   0.10   touches the planned files and nothing unplanned
Correctness outranks plan adherence: a candidate that passes every test beats
one that fails a test, even if it also touches unplanned files.
minus 0.25 per critic blocker and 0.05 per critic warning.
Ties go to the smaller diff, then the lower candidate id.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

from ogun.core.types import HardwareProfile

from .schema import Critique, ExecutionPlan

WEIGHTS = {"syntax": 0.30, "lint": 0.20, "tests": 0.40, "plan": 0.10}


def default_n(profile: HardwareProfile | None) -> int:
    """1 candidate on tier 1/2 machines, 2 on tier 3."""
    return 2 if profile is not None and profile.tier >= 3 else 1


@dataclass
class Candidate:
    id: int
    files_changed: list[str]
    syntax_ok: bool
    lint_ok: bool | None = None       # None: linter not run
    tests_passed: int | None = None
    tests_total: int | None = None
    tests_ok: bool | None = None      # use when only pass/fail is known
    diff: str = ""
    critique: Critique | None = None

    @property
    def changed_lines(self) -> int:
        return sum(1 for line in self.diff.splitlines()
                   if line[:1] in "+-" and not line.startswith(("+++", "---")))


@dataclass
class CandidateScore:
    candidate: Candidate
    total: float
    breakdown: dict[str, float] = field(default_factory=dict)


class CandidateEvaluator:
    def __init__(self, n: int = 1):
        self.n = max(1, n)

    @classmethod
    def for_profile(cls, profile: HardwareProfile | None) -> CandidateEvaluator:
        return cls(default_n(profile))

    def score(self, c: Candidate, plan: ExecutionPlan | None = None) -> CandidateScore:
        parts: dict[str, float] = {}
        parts["syntax"] = 1.0 if c.syntax_ok else 0.0
        parts["lint"] = 1.0 if c.lint_ok is None and c.syntax_ok else float(bool(c.lint_ok))
        if c.tests_total:
            parts["tests"] = max(0.0, min(1.0, (c.tests_passed or 0) / c.tests_total))
        elif c.tests_ok is not None:
            parts["tests"] = 1.0 if c.tests_ok else 0.0
        elif c.lint_ok is False:
            # Lint failed before tests could run: never award free test credit.
            parts["tests"] = 0.0
        else:
            parts["tests"] = 1.0 if c.syntax_ok else 0.0  # no tests configured: do not punish
        parts["plan"] = plan_adherence(c.files_changed, plan)
        total = sum(WEIGHTS[k] * v for k, v in parts.items())
        if c.critique is not None:
            penalty = 0.25 * len(c.critique.blockers) + 0.05 * (len(c.critique.issues) - len(c.critique.blockers))
            parts["critic_penalty"] = -penalty
            total -= penalty
        return CandidateScore(c, round(max(0.0, total), 6), parts)

    def rank(self, candidates: list[Candidate], plan: ExecutionPlan | None = None) -> list[CandidateScore]:
        scores = [self.score(c, plan) for c in candidates]
        return sorted(scores, key=lambda s: (-s.total, s.candidate.changed_lines, s.candidate.id))

    def select(self, candidates: list[Candidate], plan: ExecutionPlan | None = None) -> CandidateScore:
        if not candidates:
            raise ValueError("no candidates to evaluate")
        return self.rank(candidates, plan)[0]

    def select_by_voting(
        self,
        candidates: list[Candidate],
        test_matrix: dict[int, Sequence[bool]],
        plan: ExecutionPlan | None = None,
    ) -> CandidateScore:
        """Execution-guided selection combining deterministic scores with cross-test majority voting."""
        ranked = cross_test_vote(candidates, test_matrix, evaluator=self, plan=plan)
        if not ranked:
            raise ValueError("no candidates to evaluate")
        return ranked[0]


def cross_test_vote(
    candidates: list[Candidate],
    test_matrix: dict[int, Sequence[bool]],
    evaluator: CandidateEvaluator | None = None,
    plan: ExecutionPlan | None = None,
) -> list[CandidateScore]:
    """Rank candidates by combining static/test score with N x M cross-test consensus."""
    if not candidates:
        return []
    ev = evaluator or CandidateEvaluator(len(candidates))
    sigs = {c.id: tuple(bool(x) for x in test_matrix.get(c.id, ())) for c in candidates}
    cluster_counts = Counter(s for s in sigs.values() if s and any(s))
    n_cands = max(1, len(candidates))
    scored: list[CandidateScore] = []
    for c in candidates:
        base = ev.score(c, plan)
        sig = sigs[c.id]
        pass_rate = (sum(sig) / len(sig)) if sig else base.total
        consensus = (cluster_counts.get(sig, 0) / n_cands) if sig and any(sig) else 0.0
        combined = round(0.60 * base.total + 0.25 * pass_rate + 0.15 * consensus, 6)
        parts = dict(base.breakdown)
        parts["vote_pass_rate"] = round(pass_rate, 4)
        parts["vote_consensus"] = round(consensus, 4)
        scored.append(CandidateScore(c, combined, parts))
    return sorted(scored, key=lambda s: (-s.total, s.candidate.changed_lines, s.candidate.id))


def plan_adherence(files: list[str], plan: ExecutionPlan | None) -> float:
    if plan is None or not plan.target_files:
        return 1.0
    planned = {(n[2:] if n.startswith("./") else n) for p in plan.target_files for n in (p.replace("\\", "/"),)}
    changed = {(n[2:] if n.startswith("./") else n) for f in files for n in (f.replace("\\", "/"),)}
    if not changed:
        return 0.0
    covered = len(changed & planned) / len(planned)
    unplanned = len(changed - planned) / len(changed)
    return max(0.0, covered - 0.5 * unplanned)
