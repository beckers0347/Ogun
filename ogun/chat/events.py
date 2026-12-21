"""Structured streaming events for Ogun Chat.

Completely independent of ``ogun.coding``; imports only stdlib.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ChatStep(str, Enum):
    ROUTING = "routing"
    THINKING = "thinking"
    TOKEN = "token"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    REFINING = "refining"
    SUMMARIZING = "summarizing"
    DONE = "done"
    ERROR = "error"


@dataclass(frozen=True)
class ChatEvent:
    step: ChatStep
    message: str = ""
    ok: bool | None = None
    data: dict[str, Any] = field(default_factory=dict)
