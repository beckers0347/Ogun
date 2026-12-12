import pytest

from ogun.core import hardware
from ogun.core.config import OgunConfig
from ogun.core.llm_client import LLMClient


@pytest.mark.parametrize("ram,vram,tier", [
    (8, 0, 1), (12, 0, 1), (16, 0, 2), (24, 0, 2), (12, 6, 2), (12, 8, 2),
    (32, 0, 3), (64, 0, 3), (16, 12, 3), (8, 24, 3),
])
def test_tiers(ram, vram, tier):
    assert hardware.classify_tier(ram, vram) == tier


def test_profile_models_and_ctx():
    t1 = hardware.build_profile(4, 8, 0)
    assert t1.model_candidates == ("qwen3-coder:3b", "qwen2.5-coder:3b") and t1.num_ctx == 4096
    t2 = hardware.build_profile(8, 16, 0)
    assert t2.preferred_model == "qwen3-coder:7b" and t2.num_ctx == 8192
    t3 = hardware.build_profile(16, 64, 24)
    assert "qwen2.5-coder:14b" in t3.model_candidates and t3.num_ctx == 16384


def test_threads_never_exceed_physical_cores():
    for cores in (1, 2, 4, 6, 16):
        assert 1 <= hardware.build_profile(cores, 16, 0).num_thread <= cores


def test_probe_runs():
    prof = hardware.probe()
    assert prof.tier in (1, 2, 3) and prof.physical_cores >= 1


def test_pick_model_prefers_order_and_matches_variants():
    cands = ("qwen3-coder:7b", "qwen2.5-coder:7b")
    assert LLMClient.pick_model(cands, ["llama3:8b", "qwen2.5-coder:7b"]) == "qwen2.5-coder:7b"
    assert LLMClient.pick_model(cands, ["qwen2.5-coder:7b-instruct-q4_K_M"]) == "qwen2.5-coder:7b-instruct-q4_K_M"
    assert LLMClient.pick_model(cands, ["qwen3-coder:7b", "qwen2.5-coder:7b"]) == "qwen3-coder:7b"
    assert LLMClient.pick_model(cands, []) is None


def test_ollama_options_are_deterministic():
    cfg = OgunConfig()
    a = cfg.ollama_options(8192, 6, 0.2)
    b = cfg.ollama_options(8192, 6, 0.2)
    assert a == b and list(a) == list(b) and a["seed"] == cfg.seed
