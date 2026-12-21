"""Structured progress events emitted by the coding loop.

Front ends (CLI, desktop UI) subscribe with a callback and render these; the loop
itself never prints.

Phases, in the order a run moves through them::

    interpreting -> researching (milestone runs) -> milestone_start -> planning
    -> patching -> verifying -> [repairing -> patching -> verifying]* -> critiquing
    -> milestone_done ... -> completed
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Step(str, Enum):
    # phases
    INTERPRETING = "interpreting"        # GoalInterpreter: single step or milestones
    RESEARCHING = "researching"          # TechnicalResearcher picked the stack (data["brief"])
    MILESTONE_START = "milestone_start"  # data: index, total, title
    PLANNING = "planning"                # ExecutionPlanner result (data["plan"])
    PATCHING = "patching"                # model asked for edits (attempt n)
    VERIFYING = "verifying"              # verification of a patch starts
    REPAIRING = "repairing"              # fresh-context debug/modify turn starting
    CRITIQUING = "critiquing"            # DiffCritic gate (ok = approved)
    MILESTONE_DONE = "milestone_done"
    COMPLETED = "completed"              # end of run (ok = success)
    # details
    SCAN = "scan"                        # repo_map picked context files
    SKILL = "skill"                      # a skill was applied
    TOOL = "tool"                        # an extension tool ran (data: name, truncated)
    TOOL_REQUEST = "tool_request"        # the model asked for a tool Ogun lacks (data: need)
    TOKEN = "token"                      # streamed text chunk (data["text"])
    RESPONSE = "response"                # full model reply received
    PATCH = "patch"                      # blocks applied (data["diffs"], data["created"])
    PATCH_FAILED = "patch_failed"
    SYNTAX = "syntax"                    # ast.parse + compile
    LINT = "lint"                        # ruff
    TEST = "test"                        # verify command or milestone tests
    VERIFIED = "verified"
    VERIFY_FAILED = "verify_failed"
    CANDIDATE = "candidate"              # Best-of-N selection (data["scores"])
    ROLLBACK = "rollback"
    SUMMARY = "summary"                  # closing message for the user (data["text"])
    CANCELLED = "cancelled"


PHASES = frozenset({Step.INTERPRETING, Step.RESEARCHING, Step.MILESTONE_START, Step.PLANNING, Step.PATCHING,
                    Step.VERIFYING, Step.REPAIRING, Step.CRITIQUING, Step.MILESTONE_DONE, Step.COMPLETED})


@dataclass(frozen=True)
class LoopEvent:
    step: Step
    message: str
    attempt: int = 0
    ok: bool | None = None
    data: dict[str, Any] = field(default_factory=dict)

    @property
    def is_phase(self) -> bool:
        return self.step in PHASES


EventSink = Callable[[LoopEvent], None]


class Cancelled(Exception):
    """Raised inside the loop when the caller's stop signal is set."""
