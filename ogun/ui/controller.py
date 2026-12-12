"""UI-agnostic controller: runs the coding loop on a daemon thread and hands
results to the UI thread through a queue. No tkinter here."""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from ogun.coding.events import LoopEvent, Step
from ogun.coding.extensions_bridge import OGUN_ROOT, ExtensionBridge
from ogun.coding.loop import CodingLoop, LoopConfig
from ogun.core import hardware
from ogun.core.config import OgunConfig
from ogun.core.llm_client import LLMClient, LLMError
from ogun.core.types import CodingOutcome, HardwareProfile
from ogun.core.workspace import Workspace
from ogun.reasoning.evaluator import default_n


class State(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    STOPPING = "stopping"


@dataclass(frozen=True)
class UiMessage:
    kind: str  # "event" | "done" | "error" | "models"
    payload: Any = None


@dataclass
class RunRequest:
    task: str
    repo: str
    model: str | None = None
    test_command: str | None = None
    files: list[str] = field(default_factory=list)
    max_attempts: int = 3
    scope: str = "auto"  # "auto" | "single" | "milestones"


LoopFactory = Callable[[RunRequest, Callable[[LoopEvent], None], threading.Event], CodingLoop]


def default_loop_factory(req: RunRequest, sink: Callable[[LoopEvent], None], cancel: threading.Event) -> CodingLoop:
    cfg = OgunConfig.from_env()
    profile = hardware.probe()
    client = LLMClient(cfg, profile, model=req.model or None)
    ws = Workspace(req.repo)
    return CodingLoop(client, ws,
                      LoopConfig(max_attempts=req.max_attempts, test_command=req.test_command or None,
                                 num_ctx=profile.num_ctx, candidates=default_n(profile), mode=req.scope),
                      on_event=sink, cancel=cancel, extensions=ExtensionBridge.from_root(OGUN_ROOT, ws))


def tier_badge(profile: HardwareProfile) -> str:
    gpu = profile.gpu_name.replace("NVIDIA ", "").replace("GeForce ", "") if profile.gpu_name else "CPU only"
    return f"Tier {profile.tier} • {round(profile.ram_gb):d}GB RAM • {gpu}"


def format_event(ev: LoopEvent) -> tuple[str, str, str]:
    """Map an event to (pane, text, style tag). pane is 'transcript' or 'inspector'."""
    if ev.step is Step.TOKEN:
        return "transcript", ev.data.get("text", ""), "model"
    tag = "ok" if ev.ok is True else "fail" if ev.ok is False else "info"
    if ev.step in (Step.PATCHING, Step.REPAIRING, Step.PLANNING, Step.INTERPRETING, Step.RESEARCHING):
        tag = "step"
    if ev.step is Step.MILESTONE_START:
        return "inspector", f"\n=== {ev.message} ===\n", "step"
    prefix = f"[{ev.attempt}] " if ev.attempt else "    "
    return "inspector", f"{prefix}{ev.step.value:<15} {ev.message}\n", tag


class Controller:
    def __init__(self, loop_factory: LoopFactory = default_loop_factory):
        self.loop_factory = loop_factory
        self.queue: queue.Queue[UiMessage] = queue.Queue()
        self.state = State.IDLE
        self._cancel = threading.Event()
        self._worker: threading.Thread | None = None
        self.last_outcome: CodingOutcome | None = None

    # ------------------------------------------------------------- commands
    def start(self, req: RunRequest) -> bool:
        if self.state is not State.IDLE or not req.task.strip():
            return False
        self._cancel = threading.Event()
        self.state = State.RUNNING
        self._worker = threading.Thread(target=self._run, args=(req, self._cancel), daemon=True, name="ogun-loop")
        self._worker.start()
        return True

    def stop(self) -> None:
        if self.state is State.RUNNING:
            self.state = State.STOPPING
            self._cancel.set()

    def load_models(self, config: OgunConfig | None = None, probe: Callable[[], HardwareProfile] = hardware.probe) -> None:
        """Probe hardware and list installed tags off the UI thread."""
        def work() -> None:
            prof = probe()
            client = LLMClient(config or OgunConfig.from_env(), prof)
            try:
                installed = client.installed_models()
                err = ""
            except LLMError as exc:
                installed, err = [], str(exc)
            preferred = LLMClient.pick_model(prof.model_candidates, installed) or prof.preferred_model
            self.queue.put(UiMessage("models", {"profile": prof, "installed": installed,
                                                "preferred": preferred, "error": err}))
        threading.Thread(target=work, daemon=True, name="ogun-models").start()

    # --------------------------------------------------------------- worker
    def _run(self, req: RunRequest, cancel: threading.Event) -> None:
        loop: CodingLoop | None = None
        try:
            loop = self.loop_factory(req, lambda ev: self.queue.put(UiMessage("event", ev)), cancel)
            outcome = loop.run(req.task, req.files)
            self.shutdown_extensions(loop)
            self.queue.put(UiMessage("done", outcome))
        except LLMError as exc:
            self.queue.put(UiMessage("error", f"{exc}\nIs Ollama running? Start it with:  ollama serve"))
        except Exception as exc:  # noqa: BLE001 - report anything to the UI instead of dying silently
            self.queue.put(UiMessage("error", f"{type(exc).__name__}: {exc}"))
        finally:
            self.shutdown_extensions(loop)

    @staticmethod
    def shutdown_extensions(loop: CodingLoop | None) -> None:
        ext = getattr(loop, "ext", None)
        if ext is not None:
            try:
                ext.shutdown()  # stop MCP servers the task started
            except Exception:  # noqa: BLE001, S110 - cleanup must never hide the result
                pass

    # ------------------------------------------------------------ UI thread
    def drain(self, max_items: int = 500) -> list[UiMessage]:
        """Called from the UI thread (root.after). Never blocks."""
        out: list[UiMessage] = []
        while len(out) < max_items:
            try:
                msg = self.queue.get_nowait()
            except queue.Empty:
                break
            if msg.kind in ("done", "error"):
                self.state = State.IDLE
                if msg.kind == "done":
                    self.last_outcome = msg.payload
            out.append(msg)
        return out
