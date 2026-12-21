"""Persistent learned corrections & self-growth store for Ogun.

Lives in ``ogun.core`` so both ``ogun.coding`` and ``ogun.chat`` (plus ``ogun.ui``)
can share learned lessons and DPO preference pairs without violating layer boundaries.

When the user tells Ogun an answer was incorrect and asks it to find the right
answer and fix whatever caused the mistake, Ogun:
1. Investigates (web search / repo files / tools) to verify the correct answer,
2. Diagnoses the root cause and distills a concrete prevention rule,
3. Persists a ``Lesson`` to ``~/.ogun/lessons.jsonl`` and a DPO pair to
   ``~/.ogun/chat/dpo_pairs.jsonl`` so future turns inject the lesson immediately
   and future fine-tuning runs learn from it permanently.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

DEFAULT_LESSONS_PATH = Path.home() / ".ogun" / "lessons.jsonl"
DEFAULT_DPO_PATH = Path.home() / ".ogun" / "chat" / "dpo_pairs.jsonl"

_WORD_RE = re.compile(r"[a-z0-9][a-z0-9_.-]{2,}", re.I)
_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "your", "you", "was", "were",
    "are", "have", "has", "had", "not", "but", "what", "when", "where", "which", "who",
    "how", "why", "can", "could", "should", "would", "will", "about", "into", "then",
    "than", "also", "just", "make", "sure", "find", "look", "answer", "incorrect",
    "wrong", "correct", "fix", "whatever", "caused", "give",
})

# Matches prompts where the user explicitly tells Ogun its previous answer was wrong
# and asks it to look up / verify the right answer and/or fix the cause.
_WRONG_SIGNAL = re.compile(
    r"\b(?:your\s+(?:last\s+|previous\s+)?(?:answer|response|reply|info|information)\s+(?:was|is)\s+"
    r"(?:incorrect|wrong|inaccurate|outdated|false|mistaken)"
    r"|that(?:'s|\s+is|\s+was)\s+(?:incorrect|wrong|inaccurate|not\s+right|outdated|false)"
    r"|you\s+(?:got\s+(?:that|it)\s+wrong|were\s+wrong|are\s+wrong|answered\s+incorrectly|gave\s+(?:me\s+)?(?:the\s+|an?\s+)?(?:wrong|incorrect)\s+answer)"
    r"|(?:incorrect|wrong)\s+answer)\b",
    re.I,
)
_INVESTIGATE_OR_FIX = re.compile(
    r"\b(?:find|look\s*(?:up|and\s+find)?|search|research|verify|check|fix|correct|learn|remember|grow|"
    r"update|prevent|caused\s+you)\b",
    re.I,
)
_FIX_CAUSE_SIGNAL = re.compile(
    r"\b(?:fix\s+(?:whatever|what|why|the\s+(?:cause|bug|issue|problem|reason))|"
    r"caused\s+you\s+to\s+(?:give|answer|say|get)|"
    r"fix\s+yourself|update\s+your\s+(?:code|prompts?|tools?|rules?))\b",
    re.I,
)


def is_correction_request(text: str) -> bool:
    """True when the user is telling Ogun its prior answer was wrong and wants it corrected/fixed."""
    clean = (text or "").strip()
    if not clean:
        return False
    return bool(_WRONG_SIGNAL.search(clean) and _INVESTIGATE_OR_FIX.search(clean))


def wants_root_cause_fix(text: str) -> bool:
    """True when the user specifically asked Ogun to fix whatever caused the wrong answer."""
    return bool(_FIX_CAUSE_SIGNAL.search(text or ""))


def _tokens(text: str) -> set[str]:
    return {w.lower() for w in _WORD_RE.findall(text or "") if w.lower() not in _STOPWORDS}


@dataclass(frozen=True)
class Lesson:
    question: str
    wrong_answer: str
    correct_answer: str
    root_cause: str
    fix_rule: str
    source: str = "coding"  # "coding" | "chat"
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Lesson | None:
        q = str(data.get("question") or "").strip()
        correct = str(data.get("correct_answer") or "").strip()
        rule = str(data.get("fix_rule") or "").strip()
        if not (q or correct or rule):
            return None
        return cls(
            question=q,
            wrong_answer=str(data.get("wrong_answer") or "").strip(),
            correct_answer=correct,
            root_cause=str(data.get("root_cause") or "").strip(),
            fix_rule=rule,
            source=str(data.get("source") or "coding"),
            timestamp=float(data.get("timestamp") or 0.0),
        )


class LessonStore:
    """Append-only JSONL store for Ogun's self-corrected lessons + DPO pairs."""

    def __init__(
        self,
        lessons_path: str | Path | None = None,
        dpo_path: str | Path | None = None,
    ):
        self.lessons_path = Path(lessons_path) if lessons_path is not None else DEFAULT_LESSONS_PATH
        self.dpo_path = Path(dpo_path) if dpo_path is not None else DEFAULT_DPO_PATH

    def record(self, lesson: Lesson, record_dpo: bool = True) -> Lesson:
        """Persist ``lesson`` and optionally append a DPO preference pair."""
        self.lessons_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.lessons_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(lesson.to_dict(), ensure_ascii=False) + "\n")
        if record_dpo and lesson.question and lesson.correct_answer and lesson.wrong_answer:
            self.dpo_path.parent.mkdir(parents=True, exist_ok=True)
            row = {
                "source": f"self_correction:{lesson.source}",
                "prompt": lesson.question,
                "chosen": lesson.correct_answer,
                "rejected": lesson.wrong_answer,
                "root_cause": lesson.root_cause,
                "timestamp": lesson.timestamp,
            }
            with open(self.dpo_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        return lesson

    def list_lessons(self, limit: int = 50) -> list[Lesson]:
        """Return up to ``limit`` most recent lessons (newest last)."""
        if not self.lessons_path.exists():
            return []
        lessons: list[Lesson] = []
        try:
            with open(self.lessons_path, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(data, dict):
                        item = Lesson.from_dict(data)
                        if item is not None:
                            lessons.append(item)
        except OSError:
            return []
        return lessons[-limit:] if limit > 0 else lessons

    def relevant_lessons(self, query: str, limit: int = 4) -> list[Lesson]:
        """Return lessons most relevant to ``query``, falling back to most recent general rules."""
        all_lessons = self.list_lessons(limit=200)
        if not all_lessons:
            return []
        q_toks = _tokens(query)
        scored: list[tuple[int, float, Lesson]] = []
        for item in all_lessons:
            haystack = _tokens(f"{item.question} {item.correct_answer} {item.root_cause} {item.fix_rule}")
            overlap = len(q_toks & haystack) if q_toks else 0
            if overlap > 0:
                scored.append((overlap, item.timestamp, item))
        scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
        picked = [item for _, _, item in scored[:limit]]
        # Always include the latest 1-2 general prevention rules if slots remain.
        if len(picked) < min(2, len(all_lessons)):
            for item in reversed(all_lessons):
                if item not in picked and item.fix_rule:
                    picked.append(item)
                if len(picked) >= min(2, limit):
                    break
        return picked[:limit]

    def format_prompt_block(self, query: str, limit: int = 4) -> str:
        """Render relevant learned lessons for injection into system/user prompts."""
        items = self.relevant_lessons(query, limit=limit)
        if not items:
            return ""
        lines = ["Learned corrections from past mistakes (do NOT repeat these errors):"]
        for item in items:
            rule = item.fix_rule or item.correct_answer
            fact = f" — Verified fact: {item.correct_answer[:240]}" if item.correct_answer and item.fix_rule else ""
            lines.append(f"- {rule[:240]}{fact}")
        return "\n".join(lines)
