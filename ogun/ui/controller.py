"""UI-agnostic controller: runs work on daemon threads and hands results to the UI
thread through a queue. No tkinter here, so all of it is testable headlessly.

Message kinds put on the queue:
    "models"          hardware profile and installed model tags
    "event"           a LoopEvent from a coding run (the roadmap is updated in drain())
    "done" / "error"  end of a coding run
    "extensions"      list[ExtensionRow] from a (re)load
    "proposal"        an upgrade proposal awaiting the user's decision
    "upgrade_result"  outcome after the user approved
    "upgrade_rejected" the user rejected; nothing was changed
    "upgrade_error"   proposing or applying failed
    "update_status"   UpdateStatus from local git or remote Ogun server
    "update_result"   UpdateOutcome after applying or rolling back an update
    "update_error"    checking, applying, or rolling back an update failed
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from ogun.coding.events import LoopEvent, Step
from ogun.coding.extensions_bridge import OGUN_ROOT, ExtensionBridge, ExtensionRow
from ogun.coding.loop import CodingLoop, LoopConfig
from ogun.core import hardware
from ogun.core.config import OgunConfig
from ogun.core.llm_client import LLMClient, LLMError, start_hint
from ogun.core.model_router import select_model_for_task
from ogun.core.types import CodingOutcome, HardwareProfile
from ogun.core.updater import OgunUpdater, RemoteUpdaterClient, UpdateStatus
from ogun.core.workspace import Workspace
from ogun.reasoning.evaluator import default_n
from ogun.reasoning.self_evolve import (
    SelfEvolutionEngine,
    UpgradeRejected,
    UpgradeResult,
    UpgradeStale,
)
from ogun.reasoning.toolsmith import ToolNeed, ToolSmith


class State(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    STOPPING = "stopping"


class UpgradeState(str, Enum):
    IDLE = "idle"
    PROPOSING = "proposing"
    AWAITING = "awaiting"    # a proposal is shown; only the user can move it on
    APPLYING = "applying"


@dataclass(frozen=True)
class UiMessage:
    kind: str
    payload: Any = None


@dataclass
class RunRequest:
    task: str
    repo: str
    model: str | None = None
    test_command: str | None = None
    files: list[str] = field(default_factory=list)
    max_attempts: int = 5
    scope: str = "auto"  # "auto" | "single" | "milestones"
    candidates: int | None = None
    inference_host: str | None = None
    server_url: str | None = None
    server_token: str | None = None


LoopFactory = Callable[[RunRequest, Callable[[LoopEvent], None], threading.Event], CodingLoop]
EngineFactory = Callable[[str | None], SelfEvolutionEngine]
ToolSmithFactory = Callable[[str | None], ToolSmith]
UpdaterFactory = Callable[[str | None, str | None], OgunUpdater | RemoteUpdaterClient]


def _auto_select_model(
    task: str,
    cfg: OgunConfig,
    prof: HardwareProfile,
    *,
    scope: str = "auto",
    explicit: str | None = None,
    has_images: bool = False,
    workspace_hints: list[str] | tuple[str, ...] = (),
) -> tuple[str, str, str]:
    """Return ``(model, route, reason)`` using task-aware routing when ``explicit`` is unset."""
    if explicit and explicit.strip():
        return explicit.strip(), "explicit", "specified model"
    probe_client = LLMClient(cfg, prof)
    try:
        installed = probe_client.installed_models()
    except LLMError:
        installed = []
    sel = select_model_for_task(
        task,
        installed,
        prof,
        mode="coding",
        scope=scope,
        has_images=has_images,
        workspace_hints=workspace_hints,
        override=cfg.model_override,
    )
    if sel.vision_model and not cfg.vision_model:
        cfg.vision_model = sel.vision_model
    return sel.model, sel.route, sel.reason


def default_loop_factory(req: RunRequest, sink: Callable[[LoopEvent], None], cancel: threading.Event) -> CodingLoop:
    from ogun.core.model_router import ROUTE_CANDIDATES

    cfg = OgunConfig.from_env().with_inference_host(
        req.inference_host,
        server_url=req.server_url,
        server_token=req.server_token,
    )
    prof = hardware.probe_target(cfg.server_url)
    model, route, reason = _auto_select_model(req.task, cfg, prof, scope=req.scope, explicit=req.model)
    worker_client: LLMClient | None = None
    primary_model = model

    # Avoid 180-280s cold-load thrashing between two ~20 GB models on 12 GB GPUs:
    # when the top reasoning architect (e.g. qwen3.6:35b-a3b-coding) is installed, keep it warm
    # as the primary coding model unless an explicit worker_model is configured via OGUN_WORKER_MODEL.
    if not req.model and not cfg.model_override and route == "fast_coding":
        try:
            installed = LLMClient(cfg, prof).installed_models()
        except LLMError:
            installed = []
        architect_pick = cfg.architect_model or LLMClient.pick_model(ROUTE_CANDIDATES["hard_coding"], installed)
        if architect_pick:
            primary_model = architect_pick
        if cfg.worker_model and cfg.worker_model != primary_model:
            worker_client = LLMClient(cfg, prof, model=cfg.worker_model)
            worker_client.fit_context()

    model_label = f"{model} -> {primary_model}" if worker_client is not None else primary_model
    sink(LoopEvent(Step.SCAN, f"auto-model: {model_label} ({route}: {reason})", 0, None,
                   data={"model": model_label, "route": route, "reason": reason}))
    client = LLMClient(cfg, prof, model=primary_model)
    profile = client.fit_context()
    if client.ctx_note:
        sink(LoopEvent(Step.SCAN, client.ctx_note, 0, None))
    ws = Workspace(req.repo)
    return CodingLoop(client, ws,
                      LoopConfig(max_attempts=req.max_attempts, test_command=req.test_command or None,
                                 requirement_check=client.reasons(),
                                 adversarial_check=client.reasons(), second_look=client.reasons(),
                                 repro_first=client.reasons(), closing_message=True,
                                 num_ctx=profile.num_ctx, candidates=req.candidates or default_n(profile),
                                 mode=req.scope),
                      on_event=sink, cancel=cancel, extensions=ExtensionBridge.from_root(OGUN_ROOT, ws),
                      worker_llm=worker_client)


def default_engine_factory(model: str | None) -> SelfEvolutionEngine:
    cfg = OgunConfig.from_env()
    prof = hardware.probe()
    chosen, _, _ = _auto_select_model("refactor and upgrade reasoning architecture", cfg, prof,
                                      scope="milestones", explicit=model)
    client = LLMClient(cfg, prof, model=chosen)
    return SelfEvolutionEngine(OGUN_ROOT, llm=client)


def default_toolsmith_factory(model: str | None) -> ToolSmith:
    cfg = OgunConfig.from_env()
    prof = hardware.probe()
    chosen, _, _ = _auto_select_model("build and test a new Ogun plugin tool", cfg, prof,
                                      scope="milestones", explicit=model)
    client = LLMClient(cfg, prof, model=chosen)
    return ToolSmith(OGUN_ROOT, llm=client)


def tier_badge(profile: HardwareProfile, remote_host: str | None = None) -> str:
    gpu = profile.gpu_name.replace("NVIDIA ", "").replace("GeForce ", "") if profile.gpu_name else "CPU only"
    if remote_host:
        vram = f"{round(profile.vram_gb):d}GB VRAM • " if profile.vram_gb >= 1 else ""
        return f"Server ({remote_host}) • Tier {profile.tier} • {vram}{gpu}"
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


# ===================================================================== roadmap
class MilestoneStatus(str, Enum):
    PENDING = "pending"
    ACTIVE = "active"
    VERIFIED = "verified"
    FAILED = "failed"


MARKS = {MilestoneStatus.PENDING: "[ ]", MilestoneStatus.ACTIVE: "[>]", MilestoneStatus.VERIFIED: "[x]",
         MilestoneStatus.FAILED: "[!]"}
ROADMAP_STEPS = frozenset({Step.INTERPRETING, Step.RESEARCHING, Step.MILESTONE_START, Step.PLANNING,
                           Step.REPAIRING, Step.CRITIQUING, Step.MILESTONE_DONE, Step.COMPLETED, Step.SKILL,
                           Step.TOOL, Step.CANCELLED})


@dataclass
class RoadmapItem:
    index: int
    title: str
    status: MilestoneStatus = MilestoneStatus.PENDING
    attempts: int = 0
    files: list[str] = field(default_factory=list)


@dataclass
class Roadmap:
    """What Ogun decided and where it is, rebuilt from loop events."""

    complexity: str = ""
    items: list[RoadmapItem] = field(default_factory=list)
    stack: str = ""
    notes: list[str] = field(default_factory=list)
    targets: list[str] = field(default_factory=list)
    edge_cases: list[str] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    repairs: int = 0
    critic: str = ""
    critic_ok: bool | None = None
    skills: list[str] = field(default_factory=list)
    tools: list[str] = field(default_factory=list)
    outcome: str = ""

    def active(self) -> RoadmapItem | None:
        return next((i for i in self.items if i.status is MilestoneStatus.ACTIVE), None)

    def apply(self, ev: LoopEvent) -> bool:
        """Update from one event. Returns True when the roadmap view should be redrawn."""
        step, d = ev.step, ev.data
        if step not in ROADMAP_STEPS:
            return False
        if step is Step.INTERPRETING:
            self.complexity = d.get("complexity", "single_step")
            milestones = (d.get("spec") or {}).get("milestones") or []
            if self.complexity == "multi_milestone" and milestones:
                self.items = [RoadmapItem(i, m.get("title", f"Milestone {i}")) for i, m in enumerate(milestones, 1)]
            else:
                self.items = [RoadmapItem(1, "Task", MilestoneStatus.ACTIVE)]
        elif step is Step.RESEARCHING:
            self.stack = d.get("brief", "")
            self.notes = list(d.get("notes", []))
        elif step is Step.MILESTONE_START:
            index = d.get("index", 0)
            for item in self.items:
                if item.index == index:
                    item.status = MilestoneStatus.ACTIVE
            if not any(i.index == index for i in self.items):
                self.items.append(RoadmapItem(index, d.get("title", ""), MilestoneStatus.ACTIVE))
            self.targets, self.edge_cases, self.steps, self.critic, self.critic_ok = [], [], [], "", None
        elif step is Step.PLANNING:
            plan = d.get("plan") or {}
            self.targets = list(plan.get("target_files", []))
            self.edge_cases = list(plan.get("edge_cases", []))
            self.steps = list(plan.get("steps", []))
        elif step is Step.REPAIRING:
            self.repairs += 1
        elif step is Step.CRITIQUING:
            self.critic, self.critic_ok = d.get("report", ev.message), ev.ok
        elif step is Step.SKILL:
            self.skills.append(d.get("name", ev.message))
        elif step is Step.TOOL:
            self.tools.append(ev.message)
        elif step is Step.MILESTONE_DONE:
            for item in self.items:
                if item.index == d.get("index"):
                    item.status = MilestoneStatus.VERIFIED if ev.ok else MilestoneStatus.FAILED
                    item.attempts, item.files = ev.attempt, list(d.get("files", []))
        elif step in (Step.COMPLETED, Step.CANCELLED):
            item = self.active()
            if item is not None:
                item.status = MilestoneStatus.VERIFIED if ev.ok else MilestoneStatus.FAILED
                item.attempts = item.attempts or ev.attempt
            self.outcome = ev.message
        return True

    def lines(self) -> list[tuple[str, str]]:
        """(text, style tag) lines for the Roadmap & Plan tab."""
        tag = {MilestoneStatus.PENDING: "dim", MilestoneStatus.ACTIVE: "step", MilestoneStatus.VERIFIED: "ok",
               MilestoneStatus.FAILED: "fail"}
        out: list[tuple[str, str]] = []
        if not self.items:
            return [("No task yet. Run one to see its roadmap here.\n", "dim")]
        kind = "Multi-milestone build" if self.complexity == "multi_milestone" else "Single-step task"
        out.append((f"{kind}\n", "head"))
        for item in self.items:
            extra = f"  ({item.attempts} attempt(s))" if item.attempts else ""
            out.append((f"  {MARKS[item.status]} {item.index}. {item.title}{extra}\n", tag[item.status]))
        if self.outcome:
            out.append((f"  {self.outcome}\n", "dim"))
        if self.stack:
            out.append(("\nStack\n", "head"))
            out += [(f"  {line}\n", "") for line in self.stack.splitlines()]
            out += [(f"  {n}\n", "dim") for n in self.notes]
        if self.targets or self.steps or self.edge_cases:
            current = self.active()
            out.append((f"\nPlan{f' for {current.title}' if current else ''}\n", "head"))
            if self.targets:
                out.append(("  Files: " + ", ".join(self.targets) + "\n", ""))
            out += [(f"  - {s}\n", "") for s in self.steps]
            if self.edge_cases:
                out.append(("  Edge cases:\n", "dim"))
                out += [(f"    - {e}\n", "dim") for e in self.edge_cases]
        if self.skills or self.tools:
            out.append(("\nExtensions used\n", "head"))
            out += [(f"  skill: {s}\n", "") for s in dict.fromkeys(self.skills)]
            out += [(f"  {t}\n", "") for t in self.tools]
        if self.repairs or self.critic:
            out.append(("\nReview\n", "head"))
            if self.repairs:
                out.append((f"  {self.repairs} repair turn(s) so far\n", "step"))
            if self.critic:
                out.append((f"  critic: {'approved' if self.critic_ok else 'blocked'}\n",
                            "ok" if self.critic_ok else "fail"))
                if not (self.critic_ok and self.critic.strip().lower() in ("approved", "approved.")):
                    out += [(f"    {line}\n", "dim") for line in self.critic.splitlines()[:12]]
        return out


# ================================================================== controller
@dataclass
class PendingUpgrade:
    """A proposal waiting for the user: a reasoning upgrade, or a new tool (kind="tool")."""

    engine: Any  # SelfEvolutionEngine, or ToolSmith for kind="tool"
    proposal: Any  # UpgradeProposal or ToolProposal
    diff: str
    note: str = ""
    kind: str = "upgrade"

    def decide(self, user_approved: bool) -> UpgradeResult:
        if self.kind == "tool":
            return self.engine.install_tool(self.proposal, user_approved=user_approved)
        return self.engine.apply_upgrade(self.proposal, user_approved=user_approved)


class Controller:
    def __init__(self, loop_factory: LoopFactory = default_loop_factory,
                 engine_factory: EngineFactory = default_engine_factory, ext_root: str | Path = OGUN_ROOT,
                 toolsmith_factory: ToolSmithFactory = default_toolsmith_factory,
                 updater_factory: UpdaterFactory | None = None):
        self.loop_factory = loop_factory
        self.engine_factory = engine_factory
        self.toolsmith_factory = toolsmith_factory
        self.updater_factory = updater_factory
        self.tool_requests: list[ToolNeed] = []
        self.ext_root = Path(ext_root)
        self.queue: queue.Queue[UiMessage] = queue.Queue()
        self.state = State.IDLE
        self.upgrade_state = UpgradeState.IDLE
        self.updating = False
        self.update_status: UpdateStatus | None = None
        self.inference_host: str = ""
        self.server_url: str = ""
        self.server_token: str = ""
        self.pending: PendingUpgrade | None = None
        self.roadmap = Roadmap()
        self.extensions: list[ExtensionRow] = []
        self._cancel = threading.Event()
        self._worker: threading.Thread | None = None
        self.last_outcome: CodingOutcome | None = None
        self._qa_history: list[tuple[str, str]] = []
        self._qa_repo: str = ""

    # ------------------------------------------------------------- commands
    def start(self, req: RunRequest) -> bool:
        if self.state is not State.IDLE or not req.task.strip():
            return False
        self._cancel = threading.Event()
        self.state = State.RUNNING
        self.roadmap = Roadmap()
        self.tool_requests = []
        self._worker = threading.Thread(target=self._run, args=(req, self._cancel), daemon=True, name="ogun-loop")
        self._worker.start()
        return True

    def stop(self) -> None:
        if self.state is State.RUNNING:
            self.state = State.STOPPING
            self._cancel.set()

    def shutdown(self, timeout: float = 15.0) -> bool:
        """Stop a running task and wait for its rollback. True if nothing is left running."""
        self.stop()
        worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join(timeout)
            return not worker.is_alive()
        return True

    def set_remote_config(
        self,
        inference_host: str | None = None,
        server_url: str | None = None,
        server_token: str | None = None,
    ) -> None:
        self.inference_host = (inference_host or "").strip()
        self.server_url = (server_url or "").strip()
        self.server_token = (server_token or "").strip()

    def build_config(self) -> OgunConfig:
        return OgunConfig.from_env().with_inference_host(
            self.inference_host or None,
            server_url=self.server_url or None,
            server_token=self.server_token or None,
        )

    def load_models(self, config: OgunConfig | None = None, probe: Callable[[], HardwareProfile] = hardware.probe) -> None:
        """Probe hardware (remote server if configured, else local) and list installed tags off the UI thread."""
        def work() -> None:
            cfg = config or self.build_config()
            if probe is hardware.probe and cfg.server_url:
                prof = hardware.probe_target(cfg.server_url)
            else:
                prof = probe()
            client = LLMClient(cfg, prof)
            try:
                installed = client.installed_models()
                err = ""
            except LLMError as exc:
                installed, err = [], str(exc)
            preferred = LLMClient.pick_model(prof.model_candidates, installed) or prof.preferred_model
            remote_host = cfg.inference_host or (
                urlparse(cfg.ollama_url).hostname if cfg.is_remote_inference else None
            )
            self.queue.put(UiMessage("models", {"profile": prof, "installed": installed,
                                                "preferred": preferred, "error": err,
                                                "remote_host": remote_host}))
        threading.Thread(target=work, daemon=True, name="ogun-models").start()

    def warm_up(self) -> None:
        """Load the default coding model in the background when the app opens, so the first task starts quickly."""
        def work() -> None:
            cfg = self.build_config()
            prof = hardware.probe_target(cfg.server_url)
            client = LLMClient(cfg, prof)
            try:
                installed = client.installed_models()
            except LLMError:
                return
            if client.model in installed:
                client.fit_context()
                client.preload()
        threading.Thread(target=work, daemon=True, name="ogun-warmup").start()

    def load_extensions(self) -> None:
        """(Re)read ogun.mcp.json, plugins/ and skills/ off the UI thread. Starts nothing."""
        def work() -> None:
            try:
                bridge = ExtensionBridge.from_root(self.ext_root, Workspace(self.ext_root))
                rows = bridge.inventory()
            except Exception as exc:  # noqa: BLE001 - show the problem instead of an empty list
                rows = [ExtensionRow("mcp", "(load)", "error", f"{type(exc).__name__}: {exc}")]
            self.queue.put(UiMessage("extensions", rows))
        threading.Thread(target=work, daemon=True, name="ogun-extensions").start()

    # -------------------------------------------------------------- upgrades
    def propose_upgrade(self, model: str | None = None) -> bool:
        """Ask for one reasoning upgrade on a worker thread. Never applies anything."""
        if self.upgrade_state is not UpgradeState.IDLE:
            return False
        self.upgrade_state = UpgradeState.PROPOSING

        def work() -> None:
            try:
                engine = self.engine_factory(model)
                note = ""
                try:
                    proposal = engine.propose_upgrade()
                except LLMError as exc:
                    engine.llm = None  # model offline: fall back to the evidence-based proposal
                    note = f"Model unavailable ({exc}); proposal made from failure logs only."
                    proposal = engine.propose_upgrade()
                self.queue.put(UiMessage("proposal", PendingUpgrade(engine, proposal,
                                                                    engine.preview_diff(proposal), note)))
            except Exception as exc:  # noqa: BLE001
                self.queue.put(UiMessage("upgrade_error", f"Could not propose an upgrade: {type(exc).__name__}: {exc}"))
        threading.Thread(target=work, daemon=True, name="ogun-propose").start()
        return True

    def propose_tool(self, need: ToolNeed, model: str | None = None) -> bool:
        """Ask the model to write a tool on a worker thread. Never writes or runs it."""
        if self.upgrade_state is not UpgradeState.IDLE:
            return False
        self.upgrade_state = UpgradeState.PROPOSING

        def work() -> None:
            try:
                smith = self.toolsmith_factory(model)
                proposal = smith.propose_tool(need)
                self.queue.put(UiMessage("proposal", PendingUpgrade(smith, proposal, smith.preview_diff(proposal),
                                                                    kind="tool")))
            except LLMError as exc:
                self.queue.put(UiMessage("upgrade_error", f"Writing a tool needs the model: {exc}"))
            except Exception as exc:  # noqa: BLE001
                self.queue.put(UiMessage("upgrade_error", f"Could not write the tool: {type(exc).__name__}: {exc}"))
        threading.Thread(target=work, daemon=True, name="ogun-toolsmith").start()
        return True

    def approve_upgrade(self) -> bool:
        """The user clicked Approve: apply with user_approved=True and verify, on a worker thread."""
        pending = self.pending
        if self.upgrade_state is not UpgradeState.AWAITING or pending is None or not pending.proposal.valid:
            return False
        self.upgrade_state = UpgradeState.APPLYING

        def work() -> None:
            try:
                result = pending.decide(user_approved=True)
            except UpgradeStale as exc:
                result = UpgradeResult(False, False, message=str(exc))
            except Exception as exc:  # noqa: BLE001
                result = UpgradeResult(False, False, message=f"{type(exc).__name__}: {exc}")
            self.queue.put(UiMessage("upgrade_result", result))
        threading.Thread(target=work, daemon=True, name="ogun-apply").start()
        return True

    def reject_upgrade(self) -> None:
        """The user clicked Reject (or closed the dialog). Nothing is written; the refusal is logged."""
        pending = self.pending
        if pending is not None and self.upgrade_state is UpgradeState.AWAITING:
            try:
                pending.decide(user_approved=False)
            except UpgradeRejected:
                pass  # expected: this records the refusal in the evolution log
        if self.upgrade_state is UpgradeState.AWAITING:
            self.pending = None
            self.upgrade_state = UpgradeState.IDLE
            self.queue.put(UiMessage("upgrade_rejected", None))

    # --------------------------------------------------------- app updates
    def _make_updater(self, server_url: str | None = None,
                      server_token: str | None = None) -> OgunUpdater | RemoteUpdaterClient:
        url = (server_url or "").strip() or None
        tok = (server_token or "").strip() or None
        if self.updater_factory is not None:
            return self.updater_factory(url, tok)
        if url:
            return RemoteUpdaterClient(url, token=tok)
        return OgunUpdater(self.ext_root)

    def check_for_updates(self, server_url: str | None = None, server_token: str | None = None,
                          *, fetch: bool = True) -> bool:
        """Check local git or a remote Ogun server for newer commits off the UI thread."""
        if self.updating:
            return False
        self.updating = True

        def work() -> None:
            try:
                updater = self._make_updater(server_url, server_token)
                status = updater.check(fetch=fetch) if isinstance(updater, RemoteUpdaterClient) else updater.status(fetch=fetch)
                self.queue.put(UiMessage("update_status", status))
            except Exception as exc:  # noqa: BLE001
                self.queue.put(UiMessage("update_error", f"Update check failed: {exc}"))
        threading.Thread(target=work, daemon=True, name="ogun-update-check").start()
        return True

    def apply_app_update(self, server_url: str | None = None, server_token: str | None = None,
                         *, run_smoke_checks: bool = True) -> bool:
        """Pull, verify, and (for remote servers) hot-restart Ogun on a daemon thread."""
        if self.updating:
            return False
        url = (server_url or "").strip() or None
        if not url and self.state is not State.IDLE:
            self.queue.put(UiMessage("update_error", "Stop the running task before updating local Ogun."))
            return False
        self.updating = True

        def work() -> None:
            try:
                updater = self._make_updater(url, server_token)
                outcome = updater.apply(run_smoke_checks=run_smoke_checks)
                self.queue.put(UiMessage("update_result", outcome))
            except Exception as exc:  # noqa: BLE001
                self.queue.put(UiMessage("update_error", f"Update failed: {exc}"))
        threading.Thread(target=work, daemon=True, name="ogun-update-apply").start()
        return True

    def rollback_app_update(self, server_url: str | None = None, server_token: str | None = None,
                            *, target_sha: str | None = None) -> bool:
        """Roll back local Ogun or a remote Ogun server to the last known-good commit."""
        if self.updating:
            return False
        url = (server_url or "").strip() or None
        if not url and self.state is not State.IDLE:
            self.queue.put(UiMessage("update_error", "Stop the running task before rolling back local Ogun."))
            return False
        self.updating = True

        def work() -> None:
            try:
                updater = self._make_updater(url, server_token)
                outcome = updater.rollback(target_sha=target_sha)
                self.queue.put(UiMessage("update_result", outcome))
            except Exception as exc:  # noqa: BLE001
                self.queue.put(UiMessage("update_error", f"Rollback failed: {exc}"))
        threading.Thread(target=work, daemon=True, name="ogun-update-rollback").start()
        return True

    # --------------------------------------------------------------- worker
    def _run(self, req: RunRequest, cancel: threading.Event) -> None:
        loop: CodingLoop | None = None
        try:
            if req.repo != self._qa_repo:
                self._qa_history.clear()
                self._qa_repo = req.repo
            loop = self.loop_factory(req, lambda ev: self.queue.put(UiMessage("event", ev)), cancel)
            if hasattr(loop, "answer_history"):
                loop.answer_history = list(self._qa_history)
            outcome = loop.run(req.task, req.files)
            if outcome.final_response:
                self._qa_history.append((req.task, (outcome.summary or outcome.final_response)[:1200]))
                self._qa_history = self._qa_history[-4:]
            self.shutdown_extensions(loop)
            self.queue.put(UiMessage("done", outcome))
        except LLMError as exc:
            self.queue.put(UiMessage("error", f"{exc}{start_hint(exc)}"))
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
        """Called from the UI thread (root.after). Never blocks. Updates controller state."""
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
            elif msg.kind == "event":
                self.roadmap.apply(msg.payload)
                ev: LoopEvent = msg.payload
                if ev.step is Step.TOOL_REQUEST and isinstance(ev.data.get("need"), dict):
                    need = ToolNeed(**ev.data["need"])
                    if all(n.name != need.name for n in self.tool_requests):
                        self.tool_requests.append(need)
            elif msg.kind == "extensions":
                self.extensions = list(msg.payload)
            elif msg.kind == "proposal":
                pending: PendingUpgrade = msg.payload
                if pending.proposal.valid:
                    self.pending, self.upgrade_state = pending, UpgradeState.AWAITING
                else:
                    self.pending, self.upgrade_state = None, UpgradeState.IDLE
            elif msg.kind in ("upgrade_result", "upgrade_error"):
                self.pending, self.upgrade_state = None, UpgradeState.IDLE
            elif msg.kind == "update_status":
                self.updating = False
                self.update_status = msg.payload
            elif msg.kind in ("update_result", "update_error"):
                self.updating = False
            out.append(msg)
        return out
