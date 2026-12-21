"""UI-agnostic controller for Ogun Chat desktop app.

Runs chat turns on daemon threads and streams ``ChatEvent`` updates through a queue.
No tkinter here, so it is 100% headlessly testable. Imports only ``ogun.core`` and ``ogun.chat``.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from ogun.chat.engine import ChatConfig, ChatEngine, ChatOutcome
from ogun.chat.events import ChatEvent, ChatStep
from ogun.chat.memory import SessionStore
from ogun.chat.models import build_chat_profile, create_chat_client
from ogun.chat.prompts import DEFAULT_STYLE
from ogun.core.config import OgunConfig
from ogun.core.llm_client import LLMClient, LLMError, start_hint
from ogun.core.model_router import select_model_for_task
from ogun.core.types import HardwareProfile


class ChatState(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    STOPPING = "stopping"


@dataclass(frozen=True)
class ChatUiMessage:
    kind: str  # "models" | "event" | "done" | "error" | "sessions"
    payload: Any = None


@dataclass
class ChatSendRequest:
    message: str
    model: str | None = None
    style: str = DEFAULT_STYLE
    effort: str = "auto"


EngineFactory = Callable[[ChatSendRequest, Callable[[ChatEvent], None], threading.Event, SessionStore], ChatEngine]


def default_chat_engine_factory(
    req: ChatSendRequest,
    sink: Callable[[ChatEvent], None],
    cancel: threading.Event,
    store: SessionStore,
) -> ChatEngine:
    client, prof = create_chat_client(model=req.model or None, fit_context=True)
    return ChatEngine(
        llm=client,
        config=ChatConfig(
            style=req.style,
            effort=req.effort,
            num_ctx=prof.num_ctx,
            stream=True,
            review_efforts=("standard",) if client.reasons() else (),
        ),
        store=store,
        on_event=sink,
        cancel=cancel,
    )


class ChatController:
    """Thread-safe controller for the Ogun Chat UI."""

    def __init__(
        self,
        storage_dir: str | Path | None = None,
        engine_factory: EngineFactory = default_chat_engine_factory,
    ):
        self.store = SessionStore(storage_dir)
        self._engine_factory = engine_factory
        self._engine: ChatEngine | None = None
        self._queue: queue.Queue[ChatUiMessage] = queue.Queue()
        self._cancel = threading.Event()
        self._worker: threading.Thread | None = None
        self.state = ChatState.IDLE
        self._installed_models: list[str] = []
        self._profile: HardwareProfile | None = None
        self.last_model: str = ""
        self.last_route: str = ""

    def drain(self) -> list[ChatUiMessage]:
        out: list[ChatUiMessage] = []
        while True:
            try:
                out.append(self._queue.get_nowait())
            except queue.Empty:
                return out

    def load_models(self) -> None:
        def _work() -> None:
            prof = build_chat_profile()
            cfg = OgunConfig.from_env()
            client = LLMClient(cfg, prof)
            try:
                installed = client.installed_models()
            except LLMError:
                installed = []
            self._profile = prof
            self._installed_models = list(installed)
            selected = cfg.model_override or LLMClient.pick_model(prof.model_candidates, installed) or prof.preferred_model
            self._queue.put(ChatUiMessage("models", {"profile": prof, "installed": installed, "selected": selected}))

        threading.Thread(target=_work, daemon=True).start()

    def warm_up(self) -> None:
        """Load the everyday model in the background when the app opens, so the first message is quick."""
        def _work() -> None:
            model, _, _ = self._resolve_model(ChatSendRequest(message=""))
            if not model or model not in self._installed_models or self.state is not ChatState.IDLE:
                return
            self._queue.put(ChatUiMessage("event", ChatEvent(
                ChatStep.SUMMARIZING, f"loading {model} (the first load after a restart can take a few minutes)")))
            client, _ = create_chat_client(model=model)
            ready = client.preload()
            if self.state is ChatState.IDLE:
                self._queue.put(ChatUiMessage("event", ChatEvent(
                    ChatStep.SUMMARIZING, f"{model} is ready" if ready else f"{model} did not load yet")))

        threading.Thread(target=_work, daemon=True, name="ogun-chat-warmup").start()

    def load_sessions(self) -> None:
        self._queue.put(ChatUiMessage("sessions", self.store.list_sessions()))

    def _resolve_model(self, req: ChatSendRequest) -> tuple[str | None, str, str]:
        if req.model and req.model.strip():
            return req.model.strip(), "explicit", "specified model"
        prof = self._profile or build_chat_profile()
        cfg = OgunConfig.from_env()
        installed = list(self._installed_models)
        if not installed:
            try:
                installed = LLMClient(cfg, prof).installed_models()
                self._installed_models = list(installed)
            except LLMError:
                installed = []
        sel = select_model_for_task(
            req.message,
            installed,
            prof,
            mode="chat",
            effort=req.effort,
            override=cfg.model_override,
        )
        return sel.model, sel.route, sel.reason

    def _ensure_engine(self, req: ChatSendRequest) -> ChatEngine:
        sink = lambda ev: self._queue.put(ChatUiMessage("event", ev))  # noqa: E731
        chosen_model, route, reason = self._resolve_model(req)
        self.last_model = chosen_model or ""
        self.last_route = route
        routed_req = ChatSendRequest(
            message=req.message,
            model=chosen_model,
            style=req.style,
            effort=req.effort,
        )
        if chosen_model:
            sink(ChatEvent(ChatStep.ROUTING, f"auto-model={chosen_model} ({route}: {reason})",
                           data={"model": chosen_model, "route": route, "reason": reason}))
        if self._engine is None:
            self._engine = self._engine_factory(routed_req, sink, self._cancel, self.store)
        else:
            self._engine._sink = sink
            self._engine.cancel = self._cancel
            self._engine.cfg.style = req.style
            self._engine.cfg.effort = req.effort
            self._engine.session.style = req.style
            current_model = getattr(self._engine.llm, "model", None)
            if (
                self._engine_factory is default_chat_engine_factory
                and chosen_model
                and current_model != chosen_model
            ):
                new_client, new_prof = create_chat_client(model=chosen_model, fit_context=True)
                self._engine.llm = new_client
                self._engine.cfg.num_ctx = new_prof.num_ctx
        return self._engine

    def send(self, req: ChatSendRequest) -> bool:
        if self.state is not ChatState.IDLE or not req.message.strip():
            return False
        self.state = ChatState.RUNNING
        self._cancel.clear()

        def _work() -> None:
            try:
                eng = self._ensure_engine(req)
                out: ChatOutcome = eng.send(req.message)
                self._queue.put(ChatUiMessage("done", out))
                self._queue.put(ChatUiMessage("sessions", self.store.list_sessions()))
            except LLMError as exc:
                self._queue.put(ChatUiMessage("error", f"{exc}{start_hint(exc)}"))
            except Exception as exc:  # noqa: BLE001
                self._queue.put(ChatUiMessage("error", f"{type(exc).__name__}: {exc}"))
            finally:
                self.state = ChatState.IDLE

        self._worker = threading.Thread(target=_work, daemon=True)
        self._worker.start()
        return True

    def stop(self) -> None:
        if self.state is ChatState.RUNNING:
            self.state = ChatState.STOPPING
            self._cancel.set()

    def new_chat(self, style: str = DEFAULT_STYLE) -> None:
        if self._engine is not None:
            self._engine.new_session(style=style)
        self.load_sessions()

    def switch_session(self, session_id: str) -> list[dict[str, str]] | None:
        loaded = self.store.load(session_id)
        if loaded is None:
            return None
        if self._engine is not None:
            self._engine.session = loaded
        return [{"role": t.role, "content": t.content, "thinking": t.thinking} for t in loaded.turns]

    def record_feedback(self, prefer_latest: bool) -> bool:
        if self._engine is None:
            return False
        return self._engine.record_feedback(prefer_latest=prefer_latest)

    def shutdown(self, timeout: float = 3.0) -> None:
        self._cancel.set()
        if self._worker and self._worker.is_alive():
            self._worker.join(timeout=timeout)
        if self._engine is not None:
            self._engine.shutdown()


def chat_tier_badge(profile: HardwareProfile) -> str:
    gpu = profile.gpu_name.replace("NVIDIA ", "").replace("GeForce ", "") if profile.gpu_name else "CPU only"
    return f"Tier {profile.tier} • {round(profile.ram_gb):d}GB RAM • {gpu}"
