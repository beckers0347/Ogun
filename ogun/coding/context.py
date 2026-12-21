"""Fit dynamic context into the model's window.

Everything here goes in the TAIL of the user message (the system prompt and the
fixed instruction header stay byte-identical). Each section gets a share of the
character budget derived from ``num_ctx``; whatever a section does not use flows
to the file contents, which come last. Truncation keeps the head and tail of a
section and says how much was cut, so the model knows it is not seeing all of it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .extensions_bridge import truncate

CHARS_PER_TOKEN = 3.5

# Maximum share of the budget per section title; unknown titles get DEFAULT_SHARE.
SHARES: dict[str, float] = {
    "What a short request needs": 0.15,
    "What the inspection found": 0.15,
    "Project": 0.06,
    "Stack": 0.06,
    "Completed milestones": 0.12,
    "Plan": 0.10,
    "Skills": 0.10,
    "Tools": 0.06,
    "Tool results": 0.15,
    "Repo map": 0.12,
    "Callers and impacts": 0.05,
}
DEFAULT_SHARE = 0.08
MIN_FILE_CHARS = 1500


@dataclass(frozen=True)
class ContextBudget:
    num_ctx: int = 8192
    reply_tokens: int = 2048    # room left for the model's answer
    system_tokens: int = 600    # the static system prompt

    @property
    def chars(self) -> int:
        usable = self.num_ctx - self.reply_tokens - self.system_tokens
        return max(4000, int(usable * CHARS_PER_TOKEN))


Section = tuple[str, str]


def fit_sections(sections: Sequence[Section], budget_chars: int) -> tuple[list[Section], int]:
    """Truncate each section to its share. Returns (sections, characters used)."""
    out: list[Section] = []
    used = 0
    for title, text in sections:
        text = (text or "").strip()
        if not text:
            continue
        limit = max(400, int(budget_chars * SHARES.get(title, DEFAULT_SHARE)))
        clipped, _ = truncate(text, limit)
        out.append((title, clipped))
        used += len(clipped) + len(title) + 6
    return out, used


def fit_files(files: dict[str, str], budget_chars: int) -> dict[str, str]:
    """Share the remaining budget across files; large files keep head and tail."""
    if not files:
        return {}
    per_file = max(MIN_FILE_CHARS, budget_chars // len(files))
    return {path: truncate(text, per_file)[0] for path, text in files.items()}


def render_sections(sections: Sequence[Section]) -> str:
    return "\n\n".join(f"## {title}\n{text}" for title, text in sections if text)
