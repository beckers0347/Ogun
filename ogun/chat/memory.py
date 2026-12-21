"""Conversation memory, token-budgeted context assembly, persistent sessions,
cross-session user memory, and local preference (DPO) feedback logging.

Stdlib + ``ogun.core.types`` only.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ogun.core.types import Message

DEFAULT_STORAGE_DIR = Path.home() / ".ogun" / "chat"
_SAFE_ID = re.compile(r"[^a-zA-Z0-9_-]+")


def approx_tokens(text: str) -> int:
    """Fast conservative token estimate (~3.6 chars/token for mixed English/code)."""
    if not text:
        return 0
    return max(1, int(len(text) / 3.6) + 1)


@dataclass
class ChatTurn:
    role: str  # "user" | "assistant" | "tool"
    content: str
    thinking: str = ""
    timestamp: float = field(default_factory=time.time)
    images: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_message(self) -> Message:
        return Message(
            role=self.role,  # type: ignore[arg-type]
            content=self.content,
            images=tuple(self.images),
        )


@dataclass
class ChatSession:
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    title: str = "New Chat"
    style: str = "balanced"
    custom_instructions: str = ""
    summary: str = ""
    turns: list[ChatTurn] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def add_turn(
        self,
        role: str,
        content: str,
        thinking: str = "",
        images: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ChatTurn:
        turn = ChatTurn(
            role=role,
            content=content,
            thinking=thinking,
            images=list(images or []),
            metadata=dict(metadata or {}),
        )
        self.turns.append(turn)
        self.updated_at = time.time()
        if self.title == "New Chat" and role == "user" and content.strip():
            first_line = content.strip().splitlines()[0]
            self.title = first_line[:60].rstrip() + ("..." if len(first_line) > 60 else "")
        return turn

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "title": self.title,
            "style": self.style,
            "custom_instructions": self.custom_instructions,
            "summary": self.summary,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "turns": [asdict(t) for t in self.turns],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChatSession:
        turns = [
            ChatTurn(
                role=str(t.get("role", "user")),
                content=str(t.get("content", "")),
                thinking=str(t.get("thinking", "")),
                timestamp=float(t.get("timestamp", 0.0)),
                images=list(t.get("images") or []),
                metadata=dict(t.get("metadata") or {}),
            )
            for t in (data.get("turns") or [])
            if isinstance(t, dict)
        ]
        return cls(
            session_id=str(data.get("session_id") or uuid.uuid4().hex[:12]),
            title=str(data.get("title") or "Untitled Chat"),
            style=str(data.get("style") or "balanced"),
            custom_instructions=str(data.get("custom_instructions") or ""),
            summary=str(data.get("summary") or ""),
            turns=turns,
            created_at=float(data.get("created_at", time.time())),
            updated_at=float(data.get("updated_at", time.time())),
        )

    def to_markdown(self) -> str:
        lines = [f"# {self.title}", ""]
        if self.summary:
            lines += [f"> **Summary**: {self.summary}", ""]
        for t in self.turns:
            header = "User" if t.role == "user" else "Ogun" if t.role == "assistant" else "Tool"
            lines.append(f"## {header}")
            if t.thinking:
                lines.append(f"<details><summary>Thinking</summary>\n\n{t.thinking}\n\n</details>\n")
            lines.append(t.content)
            lines.append("")
        return "\n".join(lines).strip() + "\n"


def fit_history_to_budget(
    turns: list[ChatTurn],
    budget_tokens: int,
    keep_recent: int = 4,
) -> tuple[list[ChatTurn], list[ChatTurn]]:
    """Split turns into ``(evicted_older, kept_recent)`` so ``kept_recent`` fits ``budget_tokens``.

    Always keeps at least the most recent user turn if present.
    """
    if not turns:
        return [], []
    budget = max(256, budget_tokens)
    kept_rev: list[ChatTurn] = []
    used = 0
    for idx, turn in enumerate(reversed(turns)):
        cost = approx_tokens(turn.content) + 8
        if kept_rev and used + cost > budget and idx >= keep_recent:
            break
        if kept_rev and used + cost > budget and used > budget * 0.9:
            break
        kept_rev.append(turn)
        used += cost
    kept = list(reversed(kept_rev))
    evicted = turns[: len(turns) - len(kept)]
    return evicted, kept


class SessionStore:
    """JSON-backed persistence for chat sessions, cross-session user memory, and DPO feedback."""

    def __init__(self, root: str | Path | None = None):
        self.root = Path(root) if root is not None else DEFAULT_STORAGE_DIR
        self.sessions_dir = self.root / "sessions"
        self.memory_file = self.root / "user_memory.json"
        self.feedback_file = self.root / "dpo_pairs.jsonl"

    def _session_path(self, session_id: str) -> Path:
        clean = _SAFE_ID.sub("_", session_id.strip()) or "default"
        return self.sessions_dir / f"{clean}.json"

    def save(self, session: ChatSession) -> Path:
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        session.updated_at = time.time()
        path = self._session_path(session.session_id)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(session.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
        return path

    def load(self, session_id: str) -> ChatSession | None:
        path = self._session_path(session_id)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return ChatSession.from_dict(data)
        except (OSError, ValueError):
            return None

    def delete(self, session_id: str) -> bool:
        path = self._session_path(session_id)
        if path.exists():
            path.unlink()
            return True
        return False

    def list_sessions(self, limit: int = 30) -> list[dict[str, Any]]:
        if not self.sessions_dir.exists():
            return []
        rows: list[dict[str, Any]] = []
        for p in self.sessions_dir.glob("*.json"):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                rows.append({
                    "session_id": data.get("session_id", p.stem),
                    "title": data.get("title", "Untitled"),
                    "turns": len(data.get("turns") or []),
                    "updated_at": float(data.get("updated_at", p.stat().st_mtime)),
                    "style": data.get("style", "balanced"),
                })
            except (OSError, ValueError):
                continue
        rows.sort(key=lambda r: r["updated_at"], reverse=True)
        return rows[:limit]

    # -------------------------------------------------------- cross-session memory
    def list_memories(self) -> list[str]:
        if not self.memory_file.exists():
            return []
        try:
            data = json.loads(self.memory_file.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [str(x) for x in data if str(x).strip()]
        except (OSError, ValueError):
            pass
        return []

    def add_memory(self, fact: str) -> list[str]:
        clean = fact.strip()
        items = self.list_memories()
        if clean and clean not in items:
            items.append(clean)
            self.root.mkdir(parents=True, exist_ok=True)
            self.memory_file.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
        return items

    def remove_memory(self, index: int) -> bool:
        items = self.list_memories()
        if 0 <= index < len(items):
            items.pop(index)
            self.root.mkdir(parents=True, exist_ok=True)
            self.memory_file.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
            return True
        return False

    # -------------------------------------------------------- local DPO feedback
    def record_preference(self, prompt: str, chosen: str, rejected: str, source: str = "local_chat") -> Path:
        """Save a preference pair for ``ogun.chat.training.curate`` to merge into DPO training."""
        self.root.mkdir(parents=True, exist_ok=True)
        row = {
            "source": source,
            "prompt": prompt.strip(),
            "chosen": chosen.strip(),
            "rejected": rejected.strip(),
            "timestamp": time.time(),
        }
        with open(self.feedback_file, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        return self.feedback_file
