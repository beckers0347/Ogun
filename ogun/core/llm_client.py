"""Local inference client for Ollama and OpenAI-compatible servers. Stdlib HTTP only."""

from __future__ import annotations

import base64
import dataclasses
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Protocol

from . import hardware
from .config import OgunConfig
from .types import HardwareProfile, Message


class LLMError(RuntimeError):
    pass


# A reasoning model thinks deeply before it answers: at 32k, complex multi-invariant tasks
# exhausted the window inside thinking and emitted empty replies. 64k gives full headroom.
REASONING_MIN_CTX = 65536
# Allow up to 4 hours per reasoning call so complex tasks never fail from premature read timeouts.
REASONING_TIMEOUT_S = 14400.0
REASONING_SAMPLING = {
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "repeat_penalty": 1.0,
    "presence_penalty": 0.0,
}


def start_hint(exc: BaseException) -> str:
    """'Start Ollama' only helps when a local server could not be reached at all."""
    msg = str(exc)
    if "Cannot reach" not in msg:
        return ""
    if ("http://" in msg or "https://" in msg) and "127.0.0.1" not in msg and "localhost" not in msg:
        return "\nCheck Tailscale/network connectivity and verify Ollama is bound to 0.0.0.0:11434 on your server."
    return "\nStart Ollama with:  ollama serve"


SERVER_ERROR_RETRIES = 3    # retry transient HTTP 5xx (e.g. llama-server cold start) up to 3 times
SERVER_ERROR_WAIT_S = 10.0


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


# Cap runaway thinking loops (repeated reasoning text or >220k chars ~60k tokens with zero output emitted).
MAX_THINK_CHARS_WITHOUT_OUTPUT = 220_000


DIRECT_MAX_TOKENS = 12_000


def _thinking_is_looping(tail: str) -> bool:
    """Detect repetitive reasoning loops (repeated blocks or repeated lines)."""
    if len(tail) < 500:
        return False
    lines = [ln.strip() for ln in tail.splitlines() if len(ln.strip()) >= 30]
    if len(lines) >= 10:
        recent = lines[-10:]
        if len(set(recent)) <= 3:
            return True
    if len(tail) < 900:
        return False
    sample = tail[-240:].strip()
    if len(sample) >= 120 and tail[:-240].count(sample[:120]) >= 3:
        return True
    if len(sample) >= 60 and tail[:-180].count(sample[:60]) >= 5:
        return True
    return False


class LLMClient:
    def __init__(self, config: OgunConfig, profile: HardwareProfile, model: str | None = None):
        self.config = config
        self.profile = profile
        self._model = model or config.model_override
        self.ctx_note = ""  # why num_ctx is what it is, after fit_context()
        self._reasons: bool | None = None
        self.max_think_chars = MAX_THINK_CHARS_WITHOUT_OUTPUT  # stop a stream that has only been thinking this long
        self.think: bool | None = None  # reasoning models: False skips the hidden thinking, None keeps the default
        self.split = False  # weights do not fit in VRAM, so Ollama shares them between GPU and CPU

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

    def unload_loaded_models(self, *, keep: str | None = None) -> list[str]:
        """Evict resident Ollama models from VRAM (``keep_alive: 0``) for clean VRAM handoff."""
        if self.config.backend != "ollama":
            return []
        base = self.config.ollama_url.rstrip("/")
        try:
            loaded = self._get(base + "/api/ps").get("models", [])
        except (LLMError, ValueError, OSError):
            return []
        unloaded: list[str] = []
        for entry in loaded:
            name = str(entry.get("name") or "").strip()
            if not name or (keep and name == keep):
                continue
            try:
                self._post(base + "/api/generate", {"model": name, "prompt": "", "keep_alive": 0, "stream": False},
                           stream=False)
                unloaded.append(name)
            except (LLMError, ValueError, OSError):
                pass
        return unloaded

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
        if self.config.is_remote_inference:
            # Never measure the local PC's GPU when inference runs on a dedicated remote server.
            remote = hardware.probe_remote(self.config.server_url) if self.config.server_url else None
            free = remote[1] if remote is not None else None
        else:
            free = hardware.gpu_free_gb()
        if not weights or not per_token or free is None:
            return self.profile
        # VRAM Ollama already holds is reclaimable: this model is reloaded at the new size and
        # idle models are evicted to make room.
        free += sum(m.get("size_vram", 0) for m in loaded) / 1024**3
        self.split = weights > self.profile.vram_gb
        arch = info.get("general.architecture", "")
        max_ctx = min(self.profile.num_ctx, int(info.get(f"{arch}.context_length") or self.profile.num_ctx))
        ctx = hardware.fit_num_ctx(max_ctx, weights, per_token, free)
        if ctx < self.profile.num_ctx:
            self.ctx_note = (f"context {ctx} (tier default {self.profile.num_ctx} does not fit in "
                             f"{free:.1f} GB free VRAM; close GPU-heavy apps for more)")
        self.profile = dataclasses.replace(self.profile, num_ctx=ctx)
        return self.profile

    # ---------------------------------------------------------------- chat
    VISION_CANDIDATES: tuple[str, ...] = (
        "qwen3-vl:8b",
        "qwen2.5vl:7b",
        "qwen3-omni-30b-a3b-instruct",
        "qwen3-omni:latest",
        "qwen2.5-omni:latest",
        "qwen2.5vl:latest",
        "llama3.2-vision:latest",
        "llama3.2-vision",
        "llava:latest",
        "llava",
    )

    def _openai_messages(self, messages: Sequence[Message]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            if m.images:
                parts: list[dict[str, Any]] = [{"type": "text", "text": m.content}]
                for img in m.images:
                    parts.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img}"}})
                out.append({"role": m.role, "content": parts})
            else:
                out.append({"role": m.role, "content": m.content})
        return out

    def describe_images(self, image_paths: Sequence[str], task: str = "") -> str:
        """Extract a coding/UI specification from local image files using a local vision model."""
        encoded: list[str] = []
        for p in image_paths:
            raw = Path(p).read_bytes()
            encoded.append(base64.b64encode(raw).decode("ascii"))
        if not encoded:
            return ""
        candidates: list[str] = []
        if self.config.vision_model:
            candidates.append(self.config.vision_model)
        else:
            try:
                installed = self.installed_models()
            except LLMError:
                installed = []
            for cand in self.VISION_CANDIDATES:
                picked = self.pick_model([cand], installed)
                if picked and picked not in candidates:
                    candidates.append(picked)
        if not candidates:
            raise LLMError("No local vision model installed (e.g. llava:latest or qwen2.5vl:latest).")
        prompt = (
            "You are a senior frontend and software engineer inspecting an image (UI mockup, screenshot, or diagram). "
            "Extract a concise, concrete engineering specification: layout, components, colors/styles, exact visible "
            "text or error messages, and interactive behavior.\n"
            + (f"Task context: {task}" if task else "")
        )
        last_err: Exception | None = None
        v_prof = dataclasses.replace(self.profile, num_ctx=min(self.profile.num_ctx, 8192))
        for vmodel in candidates:
            vclient = LLMClient(self.config, v_prof, model=vmodel)
            vclient.reasons()
            vclient.think = False
            try:
                out = vclient.chat([Message("user", prompt, images=tuple(encoded))], temperature=0.1).strip()
                if out:
                    return out
            except LLMError as exc:
                last_err = exc
                continue
        raise LLMError(f"All local vision models failed ({', '.join(candidates)}): {last_err}")

    def critique_render_images(
        self,
        image_sources: Sequence[str],
        task: str = "",
        context: str = "",
        focus: str = "",
    ) -> str:
        """Inspect 3D viewport renders, orthographic silhouettes, or UI captures (paths or base64)
        using the best installed local VLM (Qwen3-VL / Qwen2.5-VL / Qwen3-Omni)."""
        encoded: list[str] = []
        for src in image_sources:
            if not src:
                continue
            p = Path(src)
            if len(src) < 300 and p.is_file():
                encoded.append(base64.b64encode(p.read_bytes()).decode("ascii"))
            else:
                encoded.append(src)
        if not encoded:
            return ""
        candidates: list[str] = []
        if self.config.vision_model:
            candidates.append(self.config.vision_model)
        else:
            try:
                installed = self.installed_models()
            except LLMError:
                installed = []
            for cand in self.VISION_CANDIDATES:
                picked = self.pick_model([cand], installed)
                if picked and picked not in candidates:
                    candidates.append(picked)
        if not candidates:
            return ""
        prompt = (
            "You are a Principal 3D Technical Artist & QA Reviewer inspecting viewport/orthographic renders.\n"
            "Evaluate strictly and concretely (bullet points, max 160 words):\n"
            "1. Silhouette & Proportions: does the overall shape, aspect ratio, and part alignment match the brief?\n"
            "2. Geometry & Topology Defects: any floating parts, clipping/interpenetration, missing components, or broken orientation?\n"
            "3. Materials, Lighting & Composition: visibility, PBR contrast, ground contact (Z=0), framing.\n"
            "4. Concrete Fixes: exact numeric adjustments (positions, scales, dimensions, material params) to fix every defect, "
            "or write `VISUAL_OK` if the render matches the brief cleanly.\n"
            + (f"\nTask brief: {task}" if task else "")
            + (f"\nFocus: {focus}" if focus else "")
            + (f"\nContext: {context[:600]}" if context else "")
        )
        last_err: Exception | None = None
        v_prof = dataclasses.replace(self.profile, num_ctx=min(self.profile.num_ctx, 8192))
        for vmodel in candidates:
            vclient = LLMClient(self.config, v_prof, model=vmodel)
            vclient.reasons()
            vclient.think = False
            try:
                out = vclient.chat([Message("user", prompt, images=tuple(encoded))], temperature=0.1).strip()
                if out:
                    return out
            except LLMError as exc:
                last_err = exc
                continue
        raise LLMError(f"All local vision models failed ({', '.join(candidates)}): {last_err}")

    def _payload(self, messages: Sequence[Message], temperature: float, stream: bool,
                 seed: int | None = None, json_schema: dict[str, Any] | None = None) -> tuple[str, dict]:
        if self.config.backend == "openai":
            msgs = self._openai_messages(messages)
            url = self.config.openai_url.rstrip("/") + "/chat/completions"
            body: dict[str, Any] = {
                "model": self.model,
                "messages": msgs,
                "temperature": temperature,
                "seed": self.config.seed if seed is None else seed,
                "stream": stream,
            }
            if json_schema is not None:
                body["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "ogun_response", "strict": True, "schema": json_schema},
                }
            return url, body
        msgs = [m.to_dict() for m in messages]
        url = self.config.ollama_url.rstrip("/") + "/api/chat"
        opts = self.config.ollama_options(self.profile.num_ctx, self.profile.num_thread, temperature, seed)
        if self._reasons:  # only once reasons() has confirmed it; never an extra request per call
            opts.update(REASONING_SAMPLING, temperature=max(temperature, REASONING_SAMPLING["temperature"]))
        body = {"model": self.model, "messages": msgs, "options": opts, "stream": stream,
                "keep_alive": self.config.keep_alive}
        if self.think is not None and (self._reasons or (self._reasons is None and self.reasons())):
            body["think"] = self.think
            if self.think is False:  # told not to think, the model sometimes reasons in the reply instead, without end
                opts["num_predict"] = DIRECT_MAX_TOKENS
        if json_schema is not None:
            body["format"] = json_schema
        return url, body

    def preload(self) -> bool:
        """Load the model before the first request, with the same options, so nothing reloads later.

        A 22 GB model on a hard disk can take longer than Ollama's own 5-minute load limit. The part already
        read stays in the file cache, so the retries in _post finish the job."""
        if self.config.backend != "ollama":
            return False
        url, payload = self._payload([], 0.2, stream=False)
        try:
            self._post(url, payload, stream=False)
            return True
        except (LLMError, ValueError, OSError):
            return False

    def chat(self, messages: Sequence[Message], temperature: float = 0.2, seed: int | None = None,
             json_schema: dict[str, Any] | None = None, include_thinking: bool = False) -> str:
        # Guard reasoning calls against runaway thinking loops by streaming internally when no
        # structured JSON schema is requested, so max_think_chars and _thinking_is_looping apply.
        if self._reasons and self.think is not False and json_schema is None:
            return "".join(
                self.stream(
                    messages,
                    temperature=temperature,
                    seed=seed,
                    json_schema=None,
                    include_thinking=include_thinking,
                )
            )
        url, payload = self._payload(messages, temperature, stream=False, seed=seed, json_schema=json_schema)
        data = self._post(url, payload, stream=False)
        if self.config.backend == "openai":
            msg = data["choices"][0]["message"]
            content = msg.get("content") or ""
            thinking = msg.get("reasoning_content") or msg.get("thinking") or ""
        else:
            msg = data.get("message") or {}
            content = msg.get("content") or ""
            thinking = msg.get("thinking") or ""
        if include_thinking and thinking and "<think>" not in content.lower():
            return f"<think>{thinking}</think>\n{content}" if content else f"<think>{thinking}</think>"
        return content

    def stream(self, messages: Sequence[Message], temperature: float = 0.2,
               seed: int | None = None, json_schema: dict[str, Any] | None = None,
               include_thinking: bool = False) -> Iterator[str]:
        url, payload = self._payload(messages, temperature, stream=True, seed=seed, json_schema=json_schema)
        resp = self._post(url, payload, stream=True)
        try:
            yield from self._read_stream(resp, include_thinking=include_thinking)
        except (TimeoutError, OSError) as exc:
            raise LLMError(self._timeout_message(url, exc)) from exc

    def _read_stream(self, resp, include_thinking: bool = False) -> Iterator[str]:
        in_native_think = False
        emitted_content = False
        think_chars = 0
        think_tail = ""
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
                    delta_obj = json.loads(line)["choices"][0].get("delta", {})
                    think_piece = delta_obj.get("reasoning_content") or delta_obj.get("thinking")
                    if think_piece:
                        think_chars += len(think_piece)
                        think_tail = (think_tail + think_piece)[-4000:]
                        if include_thinking:
                            if not in_native_think:
                                yield "<think>"
                                in_native_think = True
                            yield think_piece
                        if not emitted_content and (
                            think_chars > self.max_think_chars or _thinking_is_looping(think_tail)
                        ):
                            break
                    delta = delta_obj.get("content")
                    if delta:
                        emitted_content = True
                        if in_native_think:
                            yield "</think>"
                            in_native_think = False
                        yield delta
                else:
                    chunk = json.loads(line)
                    msg = chunk.get("message") or {}
                    think_piece = msg.get("thinking")
                    if think_piece:
                        think_chars += len(think_piece)
                        think_tail = (think_tail + think_piece)[-4000:]
                        if include_thinking:
                            if not in_native_think:
                                yield "<think>"
                                in_native_think = True
                            yield think_piece
                        if not emitted_content and (
                            think_chars > self.max_think_chars or _thinking_is_looping(think_tail)
                        ):
                            break
                    piece = msg.get("content")
                    if piece:
                        emitted_content = True
                        if in_native_think:
                            yield "</think>"
                            in_native_think = False
                        yield piece
                    if chunk.get("done"):
                        break
            if in_native_think:
                yield "</think>"
