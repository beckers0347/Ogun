"""Tests for task-aware automatic model selection (no manual model selector)."""

from __future__ import annotations

from ogun.core.hardware import build_profile
from ogun.core.model_router import select_model_for_task

INSTALLED = [
    "qwen3.6:35b-a3b-coding",
    "qwen3-coder:30b",
    "qwen3.5:9b",
    "qwen2.5-coder:14b",
    "llama3.2-vision:latest",
    "qwen2.5:3b",
]


SHARED = "qwen3.6:35b-a3b-coding"  # one model for everything: swapping 20 GB models costs minutes


def _profile():
    return build_profile(12, 64, 12, "NVIDIA GeForce RTX 5070")


def test_coding_routes_hard_vs_fast_vs_qa_vs_vision():
    prof = _profile()

    hard = select_model_for_task(
        "Refactor the entire async pipeline and debug the race condition across modules",
        INSTALLED,
        prof,
        mode="coding",
    )
    assert hard.route == "hard_coding"
    assert hard.model == "qwen3.6:35b-a3b-coding"

    fast = select_model_for_task(
        "Add a helper function to parse dates in utils.py",
        INSTALLED,
        prof,
        mode="coding",
    )
    assert fast.route == "fast_coding"
    assert fast.model == SHARED

    qa = select_model_for_task(
        "What is the latest Qwen Omni model?",
        INSTALLED,
        prof,
        mode="coding",
    )
    assert qa.route == "general_qa"
    assert qa.model == SHARED

    vision = select_model_for_task(
        "Look at this screenshot ui_bug.png and tell me what is misaligned",
        INSTALLED,
        prof,
        mode="coding",
    )
    assert vision.route == "vision"
    assert vision.model == "llama3.2-vision:latest"


def test_self_correction_routes_to_deep_reasoning():
    prof = _profile()
    sel = select_model_for_task(
        "Your answer was incorrect, look and find me the correct answer then fix whatever caused you to give me the incorrect answer",
        INSTALLED,
        prof,
        mode="coding",
    )
    assert sel.route == "deep_reasoning"
    assert sel.model == "qwen3.6:35b-a3b-coding"


def test_chat_routes_by_intent_and_effort():
    prof = _profile()

    quick = select_model_for_task("hey thanks!", INSTALLED, prof, mode="chat")
    assert quick.route == "quick_chat"
    assert quick.model == SHARED

    qa = select_model_for_task("Explain how transformers use KV caching.", INSTALLED, prof, mode="chat")
    assert qa.route == "general_qa"
    assert qa.model == SHARED

    deep = select_model_for_task(
        "Prove by first principles why this logic puzzle has a unique solution.",
        INSTALLED,
        prof,
        mode="chat",
    )
    assert deep.route == "deep_reasoning"
    assert deep.model == "qwen3.6:35b-a3b-coding"

    code_in_chat = select_model_for_task(
        "Write a Python script to parse CSV logs",
        INSTALLED,
        prof,
        mode="chat",
    )
    assert code_in_chat.route == "fast_coding"
    assert code_in_chat.model == SHARED


def test_override_and_empty_installed_fallback():
    prof = _profile()
    forced = select_model_for_task("hi", INSTALLED, prof, mode="chat", override="custom:7b")
    assert forced.model == "custom:7b"

    empty = select_model_for_task("Fix bug in app.py", [], prof, mode="coding")
    assert empty.model == prof.preferred_model


def test_without_the_shared_model_each_route_keeps_its_own_pick():
    prof = _profile()
    others = [m for m in INSTALLED if m != SHARED]
    picks = {
        ("hey thanks!", "chat"): "qwen3.5:9b",
        ("Explain how transformers use KV caching.", "chat"): "qwen3.5:9b",
        ("Write a Python script to parse CSV logs", "chat"): "qwen3-coder:30b",
        ("Add a helper function to parse dates in utils.py", "coding"): "qwen3-coder:30b",
    }
    for (text, mode), model in picks.items():
        assert select_model_for_task(text, others, prof, mode=mode).model == model


def test_shared_model_needs_the_ram_and_yields_to_a_trained_chat_model():
    small = build_profile(8, 16, 8, "GPU")
    assert select_model_for_task("hey thanks!", INSTALLED, small, mode="chat").model == "qwen3.5:9b"
    trained = [*INSTALLED, "ogun-chat:8b"]
    assert select_model_for_task("Tell me about tea.", trained, _profile(), mode="chat").model == "ogun-chat:8b"
