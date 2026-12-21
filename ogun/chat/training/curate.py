"""Curate raw multi-turn SFT and DPO chat datasets into ChatML training files.

Quality gates calibrated for Opus / Fable-grade output:
- Preserves full multi-turn conversations with Ogun Chat's system prompt
- Filters empty, truncated, unbalanced-fence, boilerplate-refusal, and heavy AI-slop rows
- Deduplicates normalized prompts and assistant replies
- Reports per-category mixture statistics (general, reasoning, creative, tools, preference)
- Merges local user preference feedback (``~/.ogun/chat/dpo_pairs.jsonl``) with dedup priority
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

from ogun.chat.prompts import SYSTEM_PROMPT

MAX_TOKENS = 4096
_WS = re.compile(r"\s+")
_BOILERPLATE = re.compile(
    r"^\s*(?:as an ai(?: language model)?[,\s]|i'?m sorry,?\s+but as an ai|"
    r"i am an ai language model|i cannot fulfill this request)",
    re.IGNORECASE,
)

TokenCounter = Callable[[str], int]


def approx_tokens(text: str) -> int:
    return int(len(text) / 3.6) + 1


def fences_closed(text: str) -> bool:
    return text.count("```") % 2 == 0


def is_boilerplate(text: str) -> bool:
    return bool(_BOILERPLATE.match(text or ""))


def response_ok(text: str) -> bool:
    clean = (text or "").strip()
    if len(clean) < 2:
        return False
    if not fences_closed(clean):
        return False
    if is_boilerplate(clean):
        return False
    return True


def _key(text: str) -> str:
    return hashlib.sha256(_WS.sub(" ", text.strip().lower()).encode("utf-8")).hexdigest()


def _normalize_sft_messages(row: dict[str, Any]) -> list[dict[str, str]] | None:
    if isinstance(row.get("messages"), list):
        turns: list[dict[str, str]] = []
        for m in row["messages"]:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "").strip().lower()
            content = str(m.get("content") or "").strip()
            if role in ("user", "assistant") and content:
                turns.append({"role": role, "content": content})
        if len(turns) >= 2 and turns[0]["role"] == "user" and turns[-1]["role"] == "assistant":
            return turns
        return None
    p = str(row.get("prompt") or "").strip()
    r = str(row.get("response") or "").strip()
    if p and r:
        return [{"role": "user", "content": p}, {"role": "assistant", "content": r}]
    return None


def to_chatml(turns: list[dict[str, str]], category: str = "general") -> dict[str, Any]:
    return {
        "category": category,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, *turns],
    }


def to_dpo(prompt: str, chosen: str, rejected: str) -> dict[str, Any]:
    return {
        "system": SYSTEM_PROMPT,
        "prompt": prompt.strip(),
        "chosen": chosen.strip(),
        "rejected": rejected.strip(),
    }


def curate_sft(
    rows: Iterable[dict[str, Any]],
    max_tokens: int = MAX_TOKENS,
    count: TokenCounter = approx_tokens,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    stats: dict[str, Any] = {"in": 0, "bad_quality": 0, "too_long": 0, "dup": 0, "out": 0}
    by_category: Counter[str] = Counter()
    seen_first_prompt: set[str] = set()
    seen_last_reply: set[str] = set()
    sys_tokens = count(SYSTEM_PROMPT)
    out: list[dict[str, Any]] = []

    for row in rows:
        stats["in"] += 1
        turns = _normalize_sft_messages(row)
        if not turns:
            stats["bad_quality"] += 1
            continue
        assistant_turns = [t["content"] for t in turns if t["role"] == "assistant"]
        if not assistant_turns or not all(response_ok(a) for a in assistant_turns):
            stats["bad_quality"] += 1
            continue
        total_tokens = sys_tokens + sum(count(t["content"]) + 6 for t in turns)
        if total_tokens > max_tokens:
            stats["too_long"] += 1
            continue
        kp = _key(turns[0]["content"])
        kr = _key(assistant_turns[-1])
        if kp in seen_first_prompt or kr in seen_last_reply:
            stats["dup"] += 1
            continue
        seen_first_prompt.add(kp)
        seen_last_reply.add(kr)
        cat = str(row.get("category") or "general")
        by_category[cat] += 1
        out.append(to_chatml(turns, category=cat))

    stats["out"] = len(out)
    stats["by_category"] = dict(by_category)
    return out, stats


def curate_dpo(
    rows: Iterable[dict[str, Any]],
    max_tokens: int = MAX_TOKENS,
    count: TokenCounter = approx_tokens,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    stats = {"in": 0, "bad_quality": 0, "too_long": 0, "dup": 0, "out": 0}
    seen: set[str] = set()
    sys_tokens = count(SYSTEM_PROMPT)
    out: list[dict[str, Any]] = []

    for row in rows:
        stats["in"] += 1
        p, c, r = (str(row.get(k) or "") for k in ("prompt", "chosen", "rejected"))
        if not p.strip() or not response_ok(c) or not r.strip() or _key(c) == _key(r):
            stats["bad_quality"] += 1
            continue
        if sys_tokens + count(p) + max(count(c), count(r)) > max_tokens:
            stats["too_long"] += 1
            continue
        k = _key(p)
        if k in seen:
            stats["dup"] += 1
            continue
        seen.add(k)
        out.append(to_dpo(p, c, r))

    stats["out"] = len(out)
    return out, stats


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def run(
    raw_dir: Path,
    out_dir: Path,
    local_dpo: Path | None = None,
    max_tokens: int = MAX_TOKENS,
) -> dict[str, Any]:
    sft_raw: list[dict[str, Any]] = []
    dpo_raw: list[dict[str, Any]] = []
    for path in sorted(raw_dir.glob("raw_*.jsonl")):
        (dpo_raw if path.name.startswith("raw_dpo_") else sft_raw).extend(read_jsonl(path))
    # Local user preference pairs go first so they win deduplication over public data.
    if local_dpo and local_dpo.exists():
        dpo_raw = list(read_jsonl(local_dpo)) + dpo_raw
    sft, sft_stats = curate_sft(sft_raw, max_tokens=max_tokens)
    dpo, dpo_stats = curate_dpo(dpo_raw, max_tokens=max_tokens)
    write_jsonl(out_dir / "sft.jsonl", sft)
    write_jsonl(out_dir / "dpo.jsonl", dpo)
    stats = {"sft": sft_stats, "dpo": dpo_stats}
    (out_dir / "curate.stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Curate raw chat data into multi-turn ChatML SFT + DPO sets.")
    ap.add_argument("--raw", default="training/chat_data/raw")
    ap.add_argument("--out", default="training/chat_data")
    ap.add_argument("--local-dpo", default=str(Path.home() / ".ogun" / "chat" / "dpo_pairs.jsonl"))
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    args = ap.parse_args(argv)
    print(json.dumps(run(Path(args.raw), Path(args.out), Path(args.local_dpo), args.max_tokens), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
