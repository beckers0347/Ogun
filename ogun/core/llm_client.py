"""Local inference client for Ollama and OpenAI-compatible servers. Stdlib HTTP only."""

from __future__ import annotations

import dataclasses
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Iterator, Sequence
from typing import Any, Protocol

from . import hardware
from .config import OgunConfig
from .types import HardwareProfile, Message


class LLMError(RuntimeError):
    pass


# A reasoning model thinks before it answers: on the hard benchmark qwen3.6:35b-a3b-coding averaged
# 18,500 tokens per reply, more than Ogun's 16k default window. Qwen's model cards also warn that low
# temperature in thinking mode causes endless repetition, and recommend these settings for coding.
REASONING_MIN_CTX = 32768
# A hard task kept qwen3.6 thinking for more than the 600 s default; the reply was thrown away.
REASONING_TIMEOUT_S = 3600.0
REASONING_SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "repeat_penalty": 1.0}


def start_hint(exc: BaseException) -> str:
    """'Start Ollama' only helps when the server could not be reached at all."""
    return "\nStart Ollama with:  ollama serve" if "Cannot reach" in str(exc) else ""


SERVER_ERROR_RETRIES = 1    # an HTTP 5xx is retried this many times
SERVER_ERROR_WAIT_S = 3.0


def _error_detail(exc: urllib.error.HTTPError) -> str:
    """The server's own reason (Ollama sends {"error": "..."}), else the HTTP reason phrase."""
    try:
        body = exc.read().decode("utf-8", "replace").strip()
    except OSError:
        body = ""
    try:
        body = str(json.loads(body).get("error") or body)
    except (ValueError, AttributeError):
        pass
    return (body or str(exc.reason))[:300]


class ChatModel(Protocol):
    """What every layer needs from a model. LLMClient implements it; tests pass fakes."""

    def chat(self, messages: Sequence[Message], temperature: float = 0.2, seed: int | None = None) -> str: ...


class LLMClient:
    def __init__(self, config: OgunConfig, profile: HardwareProfile, model: str | None = None):
        self.config = config
        self.profile = profile
        self._model = model or config.model_override
        self.ctx_note = ""  # why num_ctx is what it is, after fit_context()
        self._reasons: bool | None = None

    # ---------------------------------------------------------------- transport
    def _post(self, url: str, payload: dict[str, Any], stream: bool) -> Any:
        data = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.config.backend == "openai":
            headers["Authorization"] = f"Bearer {self.config.openai_api_key}"
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        for retry in range(SERVER_ERROR_RETRIES + 1):
            try:
                resp = urllib.request.urlopen(req, timeout=self.timeout_s)
                break
            except urllib.error.HTTPError as exc:
                # The server is running but failed this request; for Ollama that is usually a model that
                # could not load (GPU memory taken by other programs). Often transient, so retry once.
                detail = _error_detail(exc)
                if exc.code < 500 or retry == SERVER_ERROR_RETRIES:
                    raise LLMError(f"The model server at {url} returned HTTP {exc.code}: {detail}. "
                                   + ("If this mentions memory, close GPU-heavy programs or set OGUN_NUM_CTX "
                                      "lower." if exc.code >= 500 else "")) from exc
                time.sleep(SERVER_ERROR_WAIT_S)
            except urllib.error.URLError as exc:
                raise LLMError(f"Cannot reach local model server at {url}: {exc}") from exc
            except (TimeoutError, OSError) as exc:  # a read timeout is not a URLError
                raise LLMError(self._timeout_message(url, exc)) from exc
        if stream:
            return resp
        try:
            with resp:
                return json.loads(resp.read().decode("utf-8"))
        except (TimeoutError, OSError) as exc:
            raise LLMError(self._timeout_message(url, exc)) from exc

    def _timeout_message(self, url: str, exc: BaseException) -> str:
        return (f"The model server at {url} stopped answering ({type(exc).__name__}: {exc}) after up to "
                f"{self.timeout_s:.0f}s. If generation is very slow, other programs may be "
                "using the GPU's memory; close them or set OGUN_NUM_CTX lower.")

    def _get(self, url: str) -> Any:
        try:
            with urllib.request.urlopen(url, timeout=10) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, ValueError, OSError) as exc:  # OSError covers read timeouts
            raise LLMError(f"Cannot reach local model server at {url}: {exc}") from exc

    # ---------------------------------------------------------------- models
    def installed_models(self) -> list[str]:
        if self.config.backend == "openai":
            data = self._get(self.config.openai_url.rstrip("/") + "/models")
            return [m["id"] for m in data.get("data", [])]
        data = self._get(self.config.ollama_url.rstrip("/") + "/api/tags")
        return [m["name"] for m in data.get("models", [])]

    @staticmethod
    def pick_model(candidates: Sequence[str], installed: Sequence[str]) -> str | None:
        """First candidate that is installed. ``qwen2.5-coder:7b`` also matches
        ``qwen2.5-coder:7b-instruct-q4_K_M`` style tags."""
        names = list(installed)
        for cand in candidates:
            if cand in names:
                return cand
            for name in names:
                if name.startswith(cand + "-") or name == cand + ":latest":
                    return name
        return None

    @property
    def model(self) -> str:
        if self._model:
            return self._model
        try:
            chosen = self.pick_model(self.profile.model_candidates, self.installed_models())
        except LLMError:
            chosen = None
        self._model = chosen or self.profile.preferred_model
        return self._model

    @property
    def timeout_s(self) -> float:
        """How long to wait for one reply. A reasoning model can think for many minutes on a hard task."""
        base = self.config.request_timeout_s
        return max(base, REASONING_TIMEOUT_S) if getattr(self, "_reasons", None) else base

    def reasons(self) -> bool:
        """True when the model thinks before it answers (Ollama capability 'thinking').
        Reviews by a model that does not reason were wrong often enough to break correct
        code in benchmark runs, so those reviews are only turned on for reasoning models."""
        if self._reasons is not None:
            return self._reasons
        if self.config.backend != "ollama":
            return False
        try:
            show = self._post(self.config.ollama_url.rstrip("/") + "/api/show", {"model": self.model}, stream=False)
        except (LLMError, ValueError, OSError):
            return False
        self._reasons = "thinking" in (show.get("capabilities") or [])
        return self._reasons

    # ---------------------------------------------------------------- context
    def fit_context(self) -> HardwareProfile:
        """Shrink num_ctx so the model stays in free VRAM, and return the profile to use.

        Total VRAM decides the tier, but other programs (editors, browsers, game engines)
        hold part of it. A context that does not fit makes Windows page GPU memory to system
        RAM, and generation drops from ~50 to ~2 tokens/s with no error anywhere. Anything
        that cannot be measured keeps the tier default."""
        if self.config.backend != "ollama" or self.config.num_ctx_override or not self.profile.vram_gb:
            return self.profile
        if self.reasons() and self.profile.num_ctx < REASONING_MIN_CTX:
            self.profile = dataclasses.replace(self.profile, num_ctx=REASONING_MIN_CTX)
            self.ctx_note = f"context {REASONING_MIN_CTX} (reasoning model: its thinking needs a larger window)"
        base = self.config.ollama_url.rstrip("/")
        try:
            model = self.model
            show = self._post(base + "/api/show", {"model": model}, stream=False)
            tags = self._get(base + "/api/tags").get("models", [])
            loaded = self._get(base + "/api/ps").get("models", [])
        except (LLMError, ValueError, OSError):
            return self.profile
        info = show.get("model_info") or {}
        weights = next((m.get("size", 0) for m in tags if m.get("name") == model), 0) / 1024**3
        cache = os.environ.get("OLLAMA_KV_CACHE_TYPE", "f16")
        per_token = hardware.kv_bytes_per_token(info, cache)
        free = hardware.gpu_free_gb()
        if not weights or not per_token or free is None:
            return self.profile
        # VRAM Ollama already holds is reclaimable: this model is reloaded at the new size and
        # idle models are evicted to make room.
        free += sum(m.get("size_vram", 0) for m in loaded) / 1024**3
        arch = info.get("general.architecture", "")
        max_ctx = min(self.profile.num_ctx, int(info.get(f"{arch}.context_length") or self.profile.num_ctx))
        ctx = hardware.fit_num_ctx(max_ctx, weights, per_token, free)
        if ctx < self.profile.num_ctx:
            self.ctx_note = (f"context {ctx} (tier default {self.profile.num_ctx} does not fit in "
                             f"{free:.1f} GB free VRAM; close GPU-heavy apps for more)")
        self.profile = dataclasses.replace(self.profile, num_ctx=ctx)
        return self.profile

    # ---------------------------------------------------------------- chat
    def _payload(self, messages: Sequence[Message], temperature: float, stream: bool,
                 seed: int | None = None) -> tuple[str, dict]:
        msgs = [m.to_dict() for m in messages]
        if self.config.backend == "openai":
            url = self.config.openai_url.rstrip("/") + "/chat/completions"
            return url, {"model": self.model, "messages": msgs, "temperature": temperature,
                         "seed": self.config.seed if seed is None else seed, "stream": stream}
        url = self.config.ollama_url.rstrip("/") + "/api/chat"
        opts = self.config.ollama_options(self.profile.num_ctx, self.profile.num_thread, temperature, seed)
        if self._reasons:  # only once reasons() has confirmed it; never an extra request per call
            opts.update(REASONING_SAMPLING, temperature=max(temperature, REASONING_SAMPLING["temperature"]))
        return url, {"model": self.model, "messages": msgs, "options": opts, "stream": stream,
                     "keep_alive": self.config.keep_alive}

    def chat(self, messages: Sequence[Message], temperature: float = 0.2, seed: int | None = None) -> str:
        url, payload = self._payload(messages, temperature, stream=False, seed=seed)
        data = self._post(url, payload, stream=False)
        if self.config.backend == "openai":
            return data["choices"][0]["message"]["content"]
        return data["message"]["content"]

    def stream(self, messages: Sequence[Message], temperature: float = 0.2,
               seed: int | None = None) -> Iterator[str]:
        url, payload = self._payload(messages, temperature, stream=True, seed=seed)
        resp = self._post(url, payload, stream=True)
        try:
            yield from self._read_stream(resp)
        except (TimeoutError, OSError) as exc:
            raise LLMError(self._timeout_message(url, exc)) from exc

    def _read_stream(self, resp) -> Iterator[str]:
        with resp:
            for raw in resp:
                line = raw.decode("utf-8").strip()
                if not line:
                    continue
                if self.config.backend == "openai":
                    if not line.startswith("data:"):
                        continue
                    line = line[5:].strip()
                    if line == "[DONE]":
                        break
                    delta = json.loads(line)["choices"][0].get("delta", {}).get("content")
                    if delta:
                        yield delta
                else:
                    chunk = json.loads(line)
                    piece = chunk.get("message", {}).get("content")
                    if piece:
                        yield piece
                    if chunk.get("done"):
                        break
