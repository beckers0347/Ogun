"""Structured progress events emitted by the coding loop.

Front ends (CLI, desktop UI) subscribe with a callback and render these; the loop
itself never prints.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Step(str, Enum):
    SCAN = "scan"                # repo_map picked context files
    PLAN = "plan"                # LLM request started
    TOKEN = "token"              # streamed text chunk (data["text"])
    RESPONSE = "response"        # full LLM reply received
    PATCH = "patch"              # blocks applied (data["diffs"], data["created"])
    PATCH_FAILED = "patch_failed"
    SYNTAX = "syntax"            # ast.parse + compile
    LINT = "lint"                # ruff
    TEST = "test"                # user verify command
    VERIFIED = "verified"
    VERIFY_FAILED = "verify_failed"
    REPAIR = "repair"            # fresh-context repair turn starting
    ROLLBACK = "rollback"
    CANCELLED = "cancelled"
    DONE = "done"


@dataclass(frozen=True)
class LoopEvent:
    step: Step
    message: str
    attempt: int = 0
    ok: bool | None = None
    data: dict[str, Any] = field(default_factory=dict)


EventSink = Callable[[LoopEvent], None]


class Cancelled(Exception):
    """Raised inside the loop when the caller's stop signal is set."""
