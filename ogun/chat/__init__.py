"""Ogun Chat — standalone frontier-grade conversational assistant built on ``ogun.core``.

Never imports from ``ogun.coding`` or ``ogun.reasoning``.
"""

from .engine import ChatConfig, ChatEngine, ChatOutcome
from .events import ChatEvent, ChatStep
from .memory import ChatSession, ChatTurn, SessionStore
from .models import CHAT_TIER_MODELS, build_chat_profile, create_chat_client, create_critic_client
from .prompts import DEFAULT_STYLE, STYLE_DIRECTIVES, SYSTEM_PROMPT, build_system_prompt
from .quality import QualityScore, classify_effort, score_response, split_thinking
from .tools import ChatToolbox, ToolCall, safe_calculate, safe_verify_logic

__all__ = [
    "CHAT_TIER_MODELS",
    "ChatConfig",
    "ChatEngine",
    "ChatEvent",
    "ChatOutcome",
    "ChatSession",
    "ChatStep",
    "ChatToolbox",
    "ChatTurn",
    "DEFAULT_STYLE",
    "QualityScore",
    "STYLE_DIRECTIVES",
    "SYSTEM_PROMPT",
    "SessionStore",
    "ToolCall",
    "build_chat_profile",
    "build_system_prompt",
    "classify_effort",
    "create_chat_client",
    "create_critic_client",
    "safe_calculate",
    "safe_verify_logic",
    "score_response",
    "split_thinking",
]
