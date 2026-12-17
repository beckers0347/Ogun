"""Profiled live run: qwen2.5-coder:14b at the tier-3 default of 16k context generated 1.9 tokens/s
on a 12 GB RTX 5070 because other apps held ~2 GB and Windows paged VRAM to system RAM. At 8k it ran
at 51.9 tokens/s. Ogun now fits num_ctx to the VRAM that is actually free."""

from __future__ import annotations

import pytest

from ogun.core import hardware
from ogun.core.config import OgunConfig
from ogun.core.edits import parse_blocks
from ogun.core.llm_client import LLMClient

QWEN14_INFO = {"general.architecture": "qwen2", "qwen2.block_count": 48, "qwen2.attention.head_count": 40,
               "qwen2.attention.head_count_kv": 8, "qwen2.embedding_length": 5120, "qwen2.context_length": 32768}
WEIGHTS_GB = 9.0e9 / 1024**3  # /api/tags size of qwen2.5-coder:14b


def test_kv_bytes_per_token_for_qwen14b():
    assert hardware.kv_bytes_per_token(QWEN14_INFO, "f16") == 48 * 8 * 256 * 2
    assert hardware.kv_bytes_per_token(QWEN14_INFO, "q8_0") == pytest.approx(48 * 8 * 256 * 34 / 32)
    assert hardware.kv_bytes_per_token({}, "f16") is None


@pytest.mark.parametrize("available, expected", [
    (10.2, 8192),    # the measured machine: 12.2 GB card, ~2 GB held by other apps
    (11.5, 16384),   # those apps closed: the tier default fits again
    (9.6, 4096),     # the weights just fit: smallest useful window, never 0
])
def test_fit_num_ctx_matches_the_measured_machine(available, expected):
    per_token = hardware.kv_bytes_per_token(QWEN14_INFO, "q8_0")
    assert hardware.fit_num_ctx(16384, WEIGHTS_GB, per_token, available) == expected


def test_a_model_larger_than_free_vram_keeps_the_full_window():
    # Ollama splits such a model between GPU and CPU itself; Ogun had cut qwen3-coder:30b to 4k.
    per_token = hardware.kv_bytes_per_token(QWEN14_INFO, "q8_0")
    assert hardware.fit_num_ctx(16384, 18.6e9 / 1024**3, per_token, 10.8) == 16384
    assert hardware.fit_num_ctx(16384, WEIGHTS_GB, per_token, 5.0) == 16384


def test_fit_never_exceeds_the_tier_default():
    assert hardware.fit_num_ctx(8192, 1.0, 1000.0, 100.0) == 8192


class FakeServer(LLMClient):
    def __init__(self, profile, loaded_gb=0.0, **cfg):
        super().__init__(OgunConfig(**cfg), profile, model="qwen2.5-coder:14b")
        self.loaded = [{"name": "qwen2.5-coder:14b", "size_vram": loaded_gb * 1024**3}] if loaded_gb else []

    def _post(self, url, payload, stream):
        assert url.endswith("/api/show")
        return {"model_info": QWEN14_INFO}

    def _get(self, url):
        if url.endswith("/api/tags"):
            return {"models": [{"name": "qwen2.5-coder:14b", "size": 9.0e9}]}
        return {"models": self.loaded}


def tier3():
    return hardware.build_profile(12, 32.0, 12.0, "RTX 5070")


def test_fit_context_shrinks_when_other_apps_hold_vram(monkeypatch):
    monkeypatch.setenv("OLLAMA_KV_CACHE_TYPE", "q8_0")
    # Live numbers: 0.5 GB free while the 14B model held 9.7 GB at 16k.
    monkeypatch.setattr(hardware, "gpu_free_gb", lambda: 0.5)
    client = FakeServer(tier3(), loaded_gb=9.7)
    prof = client.fit_context()
    assert prof.num_ctx == 8192 and client.profile.num_ctx == 8192
    assert "does not fit" in client.ctx_note


def test_fit_context_keeps_the_default_when_it_fits(monkeypatch):
    monkeypatch.setenv("OLLAMA_KV_CACHE_TYPE", "q8_0")
    monkeypatch.setattr(hardware, "gpu_free_gb", lambda: 11.6)
    client = FakeServer(tier3())
    assert client.fit_context().num_ctx == 16384 and client.ctx_note == ""


def test_fit_context_respects_user_override_and_cpu_machines(monkeypatch):
    monkeypatch.setattr(hardware, "gpu_free_gb", lambda: 0.1)
    assert FakeServer(tier3(), num_ctx_override=16384).fit_context().num_ctx == 16384
    cpu = hardware.build_profile(8, 32.0, 0.0)
    assert FakeServer(cpu).fit_context() is cpu


def test_fit_context_keeps_the_default_when_vram_cannot_be_read(monkeypatch):
    monkeypatch.setattr(hardware, "gpu_free_gb", lambda: None)
    assert FakeServer(tier3()).fit_context().num_ctx == 16384


# ------------------------------------------- example path (cost a whole call in both profiled runs)
def _blk(path):
    return f"{path}\n<<<<<<< SEARCH\n=======\nx = 1\n>>>>>>> REPLACE\n"


@pytest.mark.parametrize("given, expected", [
    ("path/to/todo.py", "todo.py"),
    ("path/to/src/app.py", "src/app.py"),
    ("path/to/file.py", "path/to/file.py"),  # the bare example is still refused by the patcher
    ("todo.py", "todo.py"),
])
def test_example_prefix_is_dropped_from_real_file_names(given, expected):
    assert parse_blocks(_blk(given))[0].path == expected


def test_reasons_reads_the_thinking_capability(monkeypatch):
    from ogun.core.config import OgunConfig
    from ogun.core.hardware import build_profile
    from ogun.core.llm_client import LLMClient
    client = LLMClient(OgunConfig(), build_profile(12, 32, 12, "RTX"), model="m")
    monkeypatch.setattr(client, "_post", lambda *a, **k: {"capabilities": ["completion", "thinking"]})
    assert client.reasons()
    client._reasons = None  # the answer is cached per client: a model's capabilities do not change
    monkeypatch.setattr(client, "_post", lambda *a, **k: {"capabilities": ["completion", "insert"]})
    assert not client.reasons()


def test_reasoning_model_gets_its_sampling_and_a_larger_window(monkeypatch):
    from ogun.core.config import OgunConfig
    from ogun.core.hardware import build_profile
    from ogun.core.llm_client import REASONING_MIN_CTX, LLMClient
    client = LLMClient(OgunConfig(), build_profile(12, 64, 12, "RTX"), model="m")
    monkeypatch.setattr(client, "_post", lambda *a, **k: {"capabilities": ["completion", "thinking"]})
    monkeypatch.setattr(client, "_get", lambda *a, **k: {"models": []})
    client.fit_context()
    assert client.profile.num_ctx >= REASONING_MIN_CTX and "reasoning" in client.ctx_note
    opts = client._payload([], 0.2, stream=False)[1]["options"]
    assert opts["temperature"] == 0.6 and opts["top_k"] == 20 and opts["top_p"] == 0.95
    assert client._payload([], 0.9, stream=False)[1]["options"]["temperature"] == 0.9


def test_non_reasoning_model_keeps_ogun_sampling(monkeypatch):
    from ogun.core.config import OgunConfig
    from ogun.core.hardware import build_profile
    from ogun.core.llm_client import LLMClient
    client = LLMClient(OgunConfig(), build_profile(12, 64, 12, "RTX"), model="m")
    monkeypatch.setattr(client, "_post", lambda *a, **k: {"capabilities": ["completion"]})
    assert not client.reasons()
    opts = client._payload([], 0.2, stream=False)[1]["options"]
    assert opts["temperature"] == 0.2 and "top_k" not in opts


def test_reasoning_model_waits_longer_for_a_reply(monkeypatch):
    from ogun.core.config import OgunConfig
    from ogun.core.hardware import build_profile
    from ogun.core.llm_client import REASONING_TIMEOUT_S, LLMClient
    client = LLMClient(OgunConfig(), build_profile(12, 64, 12, "RTX"), model="m")
    assert client.timeout_s == OgunConfig().request_timeout_s
    client._reasons = True
    assert client.timeout_s == REASONING_TIMEOUT_S
