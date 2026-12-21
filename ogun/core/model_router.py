"""Task-aware automatic model router for Ogun (Coding & Chat).

Lives in ``ogun.core`` so both ``ogun.coding``/``ogun.ui`` and ``ogun.chat`` can
pick the highest-yield installed model for each question or task automatically,
with zero manual model selector required.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from .lessons import is_correction_request
from .llm_client import LLMClient
from .types import HardwareProfile

# Priority lists per route — first installed tag wins (prefix/latest matching via LLMClient.pick_model).
ROUTE_CANDIDATES: dict[str, tuple[str, ...]] = {
    "vision": (
        "qwen3-omni:latest",
        "qwen2.5-omni:latest",
        "qwen2.5vl:latest",
        "llama3.2-vision:latest",
        "llava:latest",
        "qwen3.5:9b",
    ),
    "hard_coding": (
        "qwen3.6:35b-a3b-coding",
        "qwen3-coder:30b",
        "qwen2.5-coder:32b",
        "qwen2.5-coder:14b",
        "qwen3.5:9b",
        "qwen2.5-coder:7b",
        "qwen2.5-coder:3b",
    ),
    "fast_coding": (
        "qwen3-coder:30b",
        "qwen3.6:35b-a3b-coding",
        "qwen2.5-coder:14b",
        "qwen3.5:9b",
        "qwen2.5-coder:7b",
        "qwen2.5-coder:3b",
    ),
    "deep_reasoning": (
        "ogun-chat:14b",
        "ogun-chat",
        "qwen3:32b",
        "qwen3:30b-a3b",
        "qwen3.6:35b-a3b-coding",
        "qwen3:14b",
        "qwen3.5:9b",
        "qwen2.5:32b",
        "qwen2.5:14b",
        "gemma3:27b",
    ),
    "general_qa": (
        "ogun-chat:8b",
        "ogun-chat:7b",
        "ogun-chat",
        "qwen3.5:9b",
        "qwen3:8b",
        "qwen3:14b",
        "qwen2.5:14b",
        "qwen2.5:7b",
        "gemma3:12b",
        "llama3.1:8b",
        "qwen3.6:35b-a3b-coding",
    ),
    "quick_chat": (
        "qwen3.5:9b",
        "qwen3:4b",
        "qwen2.5:3b",
        "qwen2.5:7b",
        "llama3.2:3b",
        "gemma3:4b",
    ),
}

# One strong mixture-of-experts model answers everything except images. On a 12 GB card a second model evicts
# it, and reading 22 GB back from disk costs minutes, far more than a smaller model saves per reply.
SHARED_MODELS: tuple[str, ...] = ("qwen3.6:35b-a3b-coding",)
SHARED_MIN_RAM_GB = 31.0

_VISION_RE = re.compile(
    r"\b(?:screenshot|image|picture|photo|diagram|mockup|ui\s+capture|look\s+at\s+this\s+(?:image|pic|screenshot))\b"
    r"|\.(?:png|jpe?g|webp|gif|bmp)\b",
    re.I,
)
_HARD_CODE_RE = re.compile(
    r"\b(?:architect(?:ure)?|refactor|migrate|redesign|multi[- ]?(?:file|milestone)|"
    r"build\s+(?:a|an)\s+\w+\s+(?:app|system|engine|platform|pipeline|framework|server|game|tool)|"
    r"debug|race\s+condition|deadlock|memory\s+leak|optimi[sz]e|concurrency|async|"
    r"end[- ]to[- ]end|full[- ]stack|benchmark|security\s+audit)\b",
    re.I,
)
_CODE_EDIT_RE = re.compile(
    r"\b(?:code|function|class|method|module|script|bug|error|traceback|exception|stack\s*trace|"
    r"pytest|unittest|test|regex|sql|api|endpoint|cli|json|yaml|toml|html|css|python|rust|typescript|javascript|"
    r"implement|fix|patch|edit|refactor|write\s+(?:a|the)\s+(?:code|script|function|class|test))\b"
    r"|[\w./\\-]+\.(?:py|js|ts|tsx|rs|go|cs|cpp|c|h|java|lua|sh|ps1)\b",
    re.I,
)
_QUESTION_START_RE = re.compile(
    r"^\s*(?:what|why|how|when|where|which|who|whose|is|are|was|were|does|do|did|can|could|should|would|"
    r"explain|describe|tell\s+me|summari[sz]e|compare|walk\s+me\s+through|what's|whats)\b",
    re.I,
)
_EDIT_VERB_RE = re.compile(
    r"\b(?:add|create|write|make|build|implement|fix|change|edit|update|refactor|rename|remove|delete|"
    r"replace|generate|convert|port|migrate|rewrite|modify|insert|patch|scaffold)\b",
    re.I,
)
_DEEP_REASONING_RE = re.compile(
    r"\b(?:prove|proof|derive|theorem|logic\s+puzzle|riddle|paradox|trade[- ]?offs?|first\s+principles|"
    r"compare\s+and\s+contrast|in[- ]depth|comprehensive|analyze|analyse|critique|evaluate|"
    r"your\s+(?:last\s+|previous\s+)?answer\s+was\s+(?:incorrect|wrong)|fix\s+whatever\s+caused)\b",
    re.I,
)
_QUICK_GREETING_RE = re.compile(
    r"^\s*(?:(?:hi|hello|hey|yo|sup|thanks|thank\s+you|ok|okay|cool|nice|got\s+it|sounds\s+good|"
    r"good\s+(?:morning|afternoon|evening))[\s,!.?]*){1,3}$",
    re.I,
)


@dataclass(frozen=True)
class ModelSelection:
    model: str
    route: str
    reason: str


def classify_task_route(
    text: str,
    *,
    mode: str = "coding",
    scope: str = "auto",
    effort: str = "auto",
    has_images: bool = False,
) -> tuple[str, str]:
    """Classify a prompt into ``(route_name, short_reason)``."""
    clean = (text or "").strip()
    words = clean.split()

    if has_images or _VISION_RE.search(clean):
        return "vision", "visual/image input"

    if mode == "chat":
        if effort == "quick" or _QUICK_GREETING_RE.match(clean):
            return "quick_chat", "quick conversational turn"
        if effort == "deep" or _DEEP_REASONING_RE.search(clean) or len(words) > 65:
            return "deep_reasoning", "deep analysis or reasoning"
        if _HARD_CODE_RE.search(clean):
            return "hard_coding", "complex coding task in chat"
        if _CODE_EDIT_RE.search(clean) and _EDIT_VERB_RE.search(clean):
            return "fast_coding", "coding request in chat"
        return "general_qa", "general conversation / Q&A"

    # Coding mode ("coding")
    if is_correction_request(clean):
        return "deep_reasoning", "self-correction & root-cause analysis"

    if scope == "milestones":
        return "hard_coding", "multi-milestone build"

    is_question = (bool(_QUESTION_START_RE.match(clean)) or clean.endswith("?")) and not _EDIT_VERB_RE.search(clean)
    if is_question:
        if _DEEP_REASONING_RE.search(clean) or len(words) > 45:
            return "deep_reasoning", "in-depth question or self-correction"
        return "general_qa", "question / explanation"

    if _DEEP_REASONING_RE.search(clean) and not _CODE_EDIT_RE.search(clean):
        return "deep_reasoning", "reasoning / self-correction"

    if _HARD_CODE_RE.search(clean) or len(words) > 40 or clean.count("\n") >= 4:
        return "hard_coding", "complex coding or architecture"

    return "fast_coding", "focused coding task"


def select_model_for_task(
    text: str,
    installed: Sequence[str],
    profile: HardwareProfile,
    *,
    mode: str = "coding",
    scope: str = "auto",
    effort: str = "auto",
    has_images: bool = False,
    override: str | None = None,
) -> ModelSelection:
    """Choose the best installed model for ``text`` based on task type and hardware."""
    route, reason = classify_task_route(
        text,
        mode=mode,
        scope=scope,
        effort=effort,
        has_images=has_images,
    )
    if override and override.strip():
        return ModelSelection(override.strip(), route, f"override ({reason})")

    installed_list = [m for m in installed if m]
    candidates = ROUTE_CANDIDATES.get(route, ROUTE_CANDIDATES["fast_coding"])
    custom_chat = mode == "chat" and any(m.startswith("ogun-chat") for m in installed_list)
    if route != "vision" and not custom_chat and profile.ram_gb >= SHARED_MIN_RAM_GB:
        shared = LLMClient.pick_model(SHARED_MODELS, installed_list)
        if shared:
            return ModelSelection(shared, route, reason)
    picked = LLMClient.pick_model(candidates, installed_list)
    if picked:
        return ModelSelection(picked, route, reason)

    # Fallback to hardware profile's ranked candidates, then first installed, then preferred.
    fallback = LLMClient.pick_model(profile.model_candidates, installed_list)
    if fallback:
        return ModelSelection(fallback, route, f"{reason} (profile fallback)")
    if installed_list:
        return ModelSelection(installed_list[0], route, f"{reason} (first installed)")
    return ModelSelection(profile.preferred_model, route, f"{reason} (default)")
