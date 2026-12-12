"""Local inference client for Ollama and OpenAI-compatible servers. Stdlib HTTP only."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Iterator, Sequence
from typing import Any, Protocol

from .config import OgunConfig
from .types import HardwareProfile, Message


class LLMError(RuntimeError):
    pass


class ChatModel(Protocol):
    """What every layer needs from a model. LLMClient implements it; tests pass fakes."""

    def chat(self, messages: Sequence[Message], temperature: float = 0.2) -> str: ...


class LLMClient:
    def __init__(self, config: OgunConfig, profile: HardwareProfile, model: str | None = None):
        self.config = config
        self.profile = profile
        self._model = model or config.model_override

    # ---------------------------------------------------------------- transport
    def _post(self, url: str, payload: dict[str, Any], stream: bool) -> Any:
        data = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.config.backend == "openai":
            headers["Authorization"] = f"Bearer {self.config.openai_api_key}"
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            resp = urllib.request.urlopen(req, timeout=self.config.request_timeout_s)
        except urllib.error.URLError as exc:
            raise LLMError(f"Cannot reach local model server at {url}: {exc}") from exc
        if stream:
            return resp
        with resp:
            return json.loads(resp.read().decode("utf-8"))

    def _get(self, url: str) -> Any:
        try:
            with urllib.request.urlopen(url, timeout=10) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, ValueError) as exc:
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

    # ---------------------------------------------------------------- chat
    def _payload(self, messages: Sequence[Message], temperature: float, stream: bool) -> tuple[str, dict]:
        msgs = [m.to_dict() for m in messages]
        if self.config.backend == "openai":
            url = self.config.openai_url.rstrip("/") + "/chat/completions"
            return url, {"model": self.model, "messages": msgs, "temperature": temperature,
                         "seed": self.config.seed, "stream": stream}
        url = self.config.ollama_url.rstrip("/") + "/api/chat"
        opts = self.config.ollama_options(self.profile.num_ctx, self.profile.num_thread, temperature)
        return url, {"model": self.model, "messages": msgs, "options": opts, "stream": stream,
                     "keep_alive": self.config.keep_alive}

    def chat(self, messages: Sequence[Message], temperature: float = 0.2) -> str:
        url, payload = self._payload(messages, temperature, stream=False)
        data = self._post(url, payload, stream=False)
        if self.config.backend == "openai":
            return data["choices"][0]["message"]["content"]
        return data["message"]["content"]

    def stream(self, messages: Sequence[Message], temperature: float = 0.2) -> Iterator[str]:
        url, payload = self._payload(messages, temperature, stream=True)
        resp = self._post(url, payload, stream=True)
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
