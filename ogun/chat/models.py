"""Chat-specific model selection built on ``ogun.core.hardware`` and ``ogun.core.llm_client``.

Uses general-purpose and reasoning chat models (never coding-only models) while
reusing Ogun's universal hardware probing and VRAM context-fitting core.
"""

from __future__ import annotations

import dataclasses
import os

from ogun.core import hardware
from ogun.core.config import OgunConfig
from ogun.core.llm_client import LLMClient, LLMError
from ogun.core.types import HardwareProfile

# General-purpose & reasoning chat model candidates per hardware tier.
# First installed tag wins; custom trained ``ogun-chat`` always has highest priority.
CHAT_TIER_MODELS: dict[int, tuple[str, ...]] = {
    1: (
        "ogun-chat:3b",
        "ogun-chat",
        "qwen3:4b",
        "qwen2.5:3b",
        "llama3.2:3b",
        "gemma3:4b",
    ),
    2: (
        "ogun-chat:8b",
        "ogun-chat:7b",
        "ogun-chat",
        "qwen3.5:9b",
        "qwen3:8b",
        "qwen2.5:7b",
        "gemma3:12b",
        "llama3.1:8b",
    ),
    3: (
        "ogun-chat:14b",
        "ogun-chat",
        "qwen3:32b",
        "qwen3:30b-a3b",
        "qwen3:14b",
        "qwen3.5:9b",
        "qwen2.5:32b",
        "qwen2.5:14b",
        "gemma3:27b",
        "llama3.3:70b",
        "qwen2.5:7b",
        "qwen2.5:3b",
    ),
}

CHAT_TIER_CTX: dict[int, int] = {1: 4096, 2: 8192, 3: 16384}
# Reasoning + vision chat models (e.g. qwen3.5:9b) can hit Ollama runner EOF at 32k on <=12 GB cards.
CHAT_SAFE_12GB_CTX = 8192
# Split MoE reasoning models (e.g. qwen3.6:35b-a3b) overflow 12 GB VRAM into WDDM paging at 64k,
# collapsing from ~32 tok/s to 0.04 tok/s. 16k keeps full prompt examples and smooth GPU speed.
CHAT_SPLIT_12GB_CTX = 16384


def build_chat_profile(base: HardwareProfile | None = None) -> HardwareProfile:
    """Adapt a core ``HardwareProfile`` to chat model candidates and context window."""
    prof = base or hardware.probe()
    ctx = CHAT_TIER_CTX.get(prof.tier, prof.num_ctx)
    if 0 < prof.vram_gb <= 12.5:
        ctx = min(ctx, CHAT_SAFE_12GB_CTX)
    return dataclasses.replace(
        prof,
        model_candidates=CHAT_TIER_MODELS.get(prof.tier, CHAT_TIER_MODELS[2]),
        num_ctx=ctx,
    )


def create_chat_client(
    config: OgunConfig | None = None,
    model: str | None = None,
    fit_context: bool = True,
) -> tuple[LLMClient, HardwareProfile]:
    """Create a configured ``LLMClient`` for Ogun Chat using only ``ogun.core``."""
    cfg = config or OgunConfig.from_env()
    explicit = model or os.environ.get("OGUN_CHAT_MODEL") or cfg.model_override
    prof = build_chat_profile()
    client = LLMClient(cfg, prof, model=explicit)
    if not explicit:
        try:
            installed = client.installed_models()
            picked = LLMClient.pick_model(prof.model_candidates, installed)
            if picked:
                client = LLMClient(cfg, prof, model=picked)
        except LLMError:
            pass
    if fit_context:
        prof = client.fit_context()
        # A model split between GPU and CPU keeps the same window as the coding side, so switching between
        # chat and coding never reloads it.
        if not cfg.num_ctx_override and 0 < prof.vram_gb <= 12.5:
            cap = CHAT_SPLIT_12GB_CTX if client.split else CHAT_SAFE_12GB_CTX
            if prof.num_ctx > cap:
                prof = dataclasses.replace(prof, num_ctx=cap)
                client.profile = prof
    return client, prof


def create_critic_client(
    config: OgunConfig | None = None,
    critic_model: str | None = None,
    primary_model: str | None = None,
) -> LLMClient | None:
    """Create an independent cross-model critic ``LLMClient`` when configured.

    Uses ``critic_model`` or ``OGUN_CHAT_CRITIC_MODEL``. Returns ``None`` if no
    separate critic model is configured or if it matches ``primary_model``.
    """
    explicit = (critic_model or os.environ.get("OGUN_CHAT_CRITIC_MODEL") or "").strip()
    if not explicit or (primary_model and explicit == primary_model):
        return None
    client, _ = create_chat_client(config=config, model=explicit, fit_context=True)
    return client
