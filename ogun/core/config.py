"""Central configuration: endpoints, cache-friendly runtime env, model overrides.

Every value can be overridden through an ``OGUN_*`` environment variable so the
same build runs unchanged on any machine.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from urllib.parse import urlparse

# Ollama server-side settings that keep the KV cache small and reusable.
# They must be set in the environment of the *Ollama server* process.
OLLAMA_SERVER_ENV: dict[str, str] = {
    "OLLAMA_FLASH_ATTENTION": "1",
    "OLLAMA_KV_CACHE_TYPE": "q8_0",
}

_LOOPBACK_HOSTS = frozenset({"", "127.0.0.1", "localhost", "::1"})


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _parse_inference_host(raw: str | None) -> tuple[str, str] | None:
    """Normalize ``100.64.0.5`` or ``http://100.64.0.5:11434`` into ``(scheme, hostname)``."""
    val = (raw or "").strip()
    if not val:
        return None
    parsed = urlparse(val if "://" in val else f"http://{val}")
    host = parsed.hostname
    if not host:
        return None
    return (parsed.scheme or "http"), host


@dataclass
class OgunConfig:
    backend: str = "ollama"  # "ollama" or "openai" (any OpenAI-compatible local server)
    ollama_url: str = "http://127.0.0.1:11434"
    openai_url: str = "http://127.0.0.1:8080/v1"
    openai_api_key: str = "local"
    model_override: str | None = None
    architect_model: str | None = None   # optional heavy reasoning model for planning/critique
    worker_model: str | None = None      # optional fast coder model for Best-of-N / quick repairs
    vision_model: str | None = None      # optional multimodal model for UI screenshots / mockups
    omni_model: str | None = None        # optional Qwen3-Omni / Qwen2.5-Omni model name
    omni_url: str | None = None          # optional OpenAI-compatible Omni server URL (e.g. vllm-omni :8091/v1)
    litellm_url: str | None = None       # optional LiteLLM Proxy base URL (e.g. http://127.0.0.1:4000/v1)
    comfyui_url: str = "http://127.0.0.1:8188"
    inference_host: str | None = None    # single Tailscale/LAN host (e.g. 100.64.0.5) deriving all inference ports
    server_url: str | None = None        # optional remote Ogun server URL (e.g. http://100.x.y.z:8765)
    server_token: str | None = None      # optional Bearer token for remote Ogun server control API
    num_ctx_override: int | None = None
    request_timeout_s: float = 3600.0
    keep_alive: str = "60m"
    seed: int = 7
    extra_options: dict[str, object] = field(default_factory=dict)

    @property
    def is_remote_inference(self) -> bool:
        """True when LLM inference runs on a non-loopback host (e.g. dedicated 24 GB VRAM server)."""
        parsed_inf = _parse_inference_host(self.inference_host)
        if parsed_inf and parsed_inf[1].lower() not in _LOOPBACK_HOSTS:
            return True
        target = self.openai_url if self.backend == "openai" else self.ollama_url
        host = (urlparse(target).hostname or "").lower()
        return host not in _LOOPBACK_HOSTS

    def with_inference_host(
        self,
        inference_host: str | None = None,
        *,
        server_url: str | None = None,
        server_token: str | None = None,
    ) -> OgunConfig:
        """Return a copy pointed at ``inference_host`` (e.g. Tailscale IP) unless explicit URLs override."""
        parsed = _parse_inference_host(inference_host)
        cfg = self
        if parsed:
            scheme, host = parsed
            base = f"{scheme}://{host}"
            cfg = replace(
                cfg,
                inference_host=host,
                ollama_url=f"{base}:11434",
                comfyui_url=f"{base}:8188",
                litellm_url=f"{base}:4000/v1",
                omni_url=f"{base}:8091/v1",
                server_url=(server_url or "").strip() or f"{base}:8765",
            )
        elif (server_url or "").strip():
            cfg = replace(cfg, server_url=server_url.strip())
        if (server_token or "").strip():
            cfg = replace(cfg, server_token=server_token.strip())
        return cfg

    @classmethod
    def from_env(cls) -> OgunConfig:
        ctx = os.environ.get("OGUN_NUM_CTX")
        raw_host = os.environ.get("OGUN_INFERENCE_HOST") or None
        parsed = _parse_inference_host(raw_host)
        base = f"{parsed[0]}://{parsed[1]}" if parsed else None
        default_ollama = f"{base}:11434" if base else "http://127.0.0.1:11434"
        default_comfy = f"{base}:8188" if base else "http://127.0.0.1:8188"
        default_litellm = f"{base}:4000/v1" if base else None
        default_omni = f"{base}:8091/v1" if base else None
        default_server = f"{base}:8765" if base else None
        return cls(
            backend=_env("OGUN_BACKEND", "ollama"),
            ollama_url=_env("OGUN_OLLAMA_URL", _env("OLLAMA_HOST_URL", default_ollama)),
            openai_url=_env("OGUN_OPENAI_URL", "http://127.0.0.1:8080/v1"),
            openai_api_key=_env("OGUN_OPENAI_API_KEY", "local"),
            model_override=os.environ.get("OGUN_MODEL") or None,
            architect_model=os.environ.get("OGUN_ARCHITECT_MODEL") or None,
            worker_model=os.environ.get("OGUN_WORKER_MODEL") or None,
            vision_model=os.environ.get("OGUN_VISION_MODEL") or None,
            omni_model=os.environ.get("OGUN_OMNI_MODEL") or None,
            omni_url=os.environ.get("OGUN_OMNI_URL") or default_omni,
            litellm_url=os.environ.get("OGUN_LITELLM_URL") or default_litellm,
            comfyui_url=_env("OGUN_COMFYUI_URL", default_comfy),
            inference_host=parsed[1] if parsed else None,
            server_url=os.environ.get("OGUN_SERVER_URL") or default_server,
            server_token=os.environ.get("OGUN_SERVER_TOKEN") or None,
            num_ctx_override=int(ctx) if ctx else None,
            request_timeout_s=float(_env("OGUN_TIMEOUT", "3600")),
            keep_alive=_env("OGUN_KEEP_ALIVE", "60m"),
        )

    def ollama_options(self, num_ctx: int, num_thread: int, temperature: float,
                       seed: int | None = None) -> dict[str, object]:
        """Deterministic option map. Key order and values stay stable across turns so
        Ollama never reloads the model or invalidates its prefix cache. ``seed`` overrides the
        fixed seed for one call, so Best-of-N candidates can differ."""
        opts: dict[str, object] = {
            "num_ctx": self.num_ctx_override or num_ctx,
            "num_thread": num_thread,
            "temperature": temperature,
            "top_p": 0.9,
            "repeat_penalty": 1.05,
            "presence_penalty": 0.0,
            "seed": self.seed if seed is None else seed,
        }
        opts.update(self.extra_options)
        return opts
