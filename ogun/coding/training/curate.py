"""Normalize raw rows into ChatML SFT and DPO sets with the Ogun coding system prompt.

Steps: clean -> drop broken code blocks -> length budget -> dedupe prompts and
solutions -> merge local fail-to-pass recovery pairs (dpo_pairs.jsonl).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

from ogun.coding.prompts import SYSTEM_PROMPT

MAX_TOKENS = 2048
_FENCE = re.compile(r"```([^\n`]*)\n(.*?)```", re.DOTALL)
_WS = re.compile(r"\s+")

TokenCounter = Callable[[str], int]


def approx_tokens(text: str) -> int:
    """~3.5 chars per token for code-heavy text; pass a real tokenizer for exact budgets."""
    return int(len(text) / 3.5) + 1


def fences_closed(text: str) -> bool:
    return text.count("```") % 2 == 0


def python_blocks_valid(text: str) -> bool:
    for lang, body in _FENCE.findall(text):
        if lang.strip().lower() in ("python", "py", "python3"):
            try:
                ast.parse(body)
            except SyntaxError:
                return False
    return True


_REFUSAL = re.compile(r"^\s*(i'?m sorry|i am sorry|i can(?:no|')t|i am unable|i'?m unable|as an ai)", re.IGNORECASE)


def is_refusal(text: str) -> bool:
    """Ogun never refuses coding work, so refusal-style answers are not training targets."""
    return bool(_REFUSAL.match(text or ""))


def code_ok(text: str) -> bool:
    return bool(text and text.strip()) and fences_closed(text) and python_blocks_valid(text)


def _key(text: str) -> str:
    return hashlib.sha256(_WS.sub(" ", text.strip().lower()).encode("utf-8")).hexdigest()


def to_chatml(prompt: str, response: str) -> dict[str, Any]:
    return {"messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": prompt.strip()},
                         {"role": "assistant", "content": response.strip()}]}


def to_dpo(prompt: str, chosen: str, rejected: str) -> dict[str, Any]:
    return {"system": SYSTEM_PROMPT, "prompt": prompt.strip(), "chosen": chosen.strip(), "rejected": rejected.strip()}


def curate_sft(rows: Iterable[dict], max_tokens: int = MAX_TOKENS,
               count: TokenCounter = approx_tokens) -> tuple[list[dict], dict[str, int]]:
    stats = {"in": 0, "bad_code": 0, "too_long": 0, "dup": 0, "out": 0}
    seen_p: set[str] = set()
    seen_r: set[str] = set()
    sys_tokens = count(SYSTEM_PROMPT)
    out = []
    for row in rows:
        stats["in"] += 1
        p, r = str(row.get("prompt") or ""), str(row.get("response") or "")
        if not p.strip() or not code_ok(r) or is_refusal(r):
            stats["bad_code"] += 1
            continue
        if sys_tokens + count(p) + count(r) > max_tokens:
            stats["too_long"] += 1
            continue
        kp, kr = _key(p), _key(r)
        if kp in seen_p or kr in seen_r:
            stats["dup"] += 1
            continue
        seen_p.add(kp)
        seen_r.add(kr)
        out.append(to_chatml(p, r))
    stats["out"] = len(out)
    return out, stats


def curate_dpo(rows: Iterable[dict], max_tokens: int = MAX_TOKENS,
               count: TokenCounter = approx_tokens) -> tuple[list[dict], dict[str, int]]:
    stats = {"in": 0, "bad_code": 0, "too_long": 0, "dup": 0, "out": 0}
    seen: set[str] = set()
    sys_tokens = count(SYSTEM_PROMPT)
    out = []
    for row in rows:
        stats["in"] += 1
        p, c, r = (str(row.get(k) or "") for k in ("prompt", "chosen", "rejected"))
        if not p.strip() or not code_ok(c) or not r.strip() or _key(c) == _key(r):
            stats["bad_code"] += 1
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


def read_jsonl(path: Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def run(raw_dir: Path, out_dir: Path, local_dpo: Path | None = None, max_tokens: int = MAX_TOKENS) -> dict:
    sft_raw: list[dict] = []
    dpo_raw: list[dict] = []
    for path in sorted(raw_dir.glob("raw_*.jsonl")):
        (dpo_raw if path.name.startswith("raw_dpo_") else sft_raw).extend(read_jsonl(path))
    # Local recovery pairs go first so they win dedup against public data.
    if local_dpo and local_dpo.exists():
        dpo_raw = list(read_jsonl(local_dpo)) + dpo_raw
    sft, sft_stats = curate_sft(sft_raw, max_tokens)
    dpo, dpo_stats = curate_dpo(dpo_raw, max_tokens)
    write_jsonl(out_dir / "sft.jsonl", sft)
    write_jsonl(out_dir / "dpo.jsonl", dpo)
    stats = {"sft": sft_stats, "dpo": dpo_stats}
    (out_dir / "curate.stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Curate raw coding data into ChatML SFT + DPO sets.")
    ap.add_argument("--raw", default="training/data/raw")
    ap.add_argument("--out", default="training/data")
    ap.add_argument("--local-dpo", default="training/data/dpo_pairs.jsonl")
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    args = ap.parse_args()
    print(json.dumps(run(Path(args.raw), Path(args.out), Path(args.local_dpo), args.max_tokens), indent=2))


if __name__ == "__main__":
    main()
