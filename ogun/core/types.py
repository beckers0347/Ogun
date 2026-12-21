"""Shared dataclasses with no domain logic."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Role = Literal["system", "user", "assistant", "tool"]


@dataclass(frozen=True)
class Message:
    role: Role
    content: str
    images: tuple[str, ...] = ()  # optional base64-encoded images for multimodal models

    def to_dict(self) -> dict[str, object]:
        d: dict[str, object] = {"role": self.role, "content": self.content}
        if self.images:
            d["images"] = list(self.images)
        return d


@dataclass(frozen=True)
class HardwareProfile:
    tier: int
    physical_cores: int
    ram_gb: float
    vram_gb: float
    gpu_name: str | None
    model_candidates: tuple[str, ...]
    num_ctx: int
    num_thread: int

    @property
    def preferred_model(self) -> str:
        return self.model_candidates[0]


@dataclass(frozen=True)
class CommandResult:
    args: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    duration_s: float
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out

    @property
    def output(self) -> str:
        return (self.stdout + ("\n" + self.stderr if self.stderr else "")).strip()


@dataclass
class PatchResult:
    ok: bool
    applied: int = 0
    files: list[str] = field(default_factory=list)
    error: str = ""
    rolled_back: bool = False
    created: list[str] = field(default_factory=list)
    diffs: dict[str, str] = field(default_factory=dict)  # path -> unified diff


@dataclass
class CodingOutcome:
    success: bool
    attempts: int
    files_changed: list[str] = field(default_factory=list)
    verify_output: str = ""
    final_response: str = ""
    history: list[str] = field(default_factory=list)
    cancelled: bool = False
    streamed: bool = False  # final_response was already shown token by token
    summary: str = ""  # closing message in plain words: what changed, assumptions, how it was checked
    notes: list[str] = field(default_factory=list)  # caveats the user must see (e.g. no behavior tests)
