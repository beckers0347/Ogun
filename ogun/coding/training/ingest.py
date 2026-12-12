"""Stream, score-filter and sample open coding datasets without downloading full archives.

Each source has a normalizer that maps a raw row to one of two raw shapes:
    SFT: {"source", "prompt", "response"}
    DPO: {"source", "prompt", "chosen", "rejected"}
Field names differ between dataset revisions, so normalizers try several and skip
rows they cannot read. Run with ``--limit 5`` first to check a source.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

Row = dict[str, Any]


def _first(row: Row, *keys: str) -> Any:
    for k in keys:
        v = row.get(k)
        if v not in (None, "", []):
            return v
    return None


def _float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def norm_opencodeinstruct(row: Row, min_score: float) -> Row | None:
    if _float(_first(row, "average_test_score", "score"), 1.0) < min_score:
        return None
    p, r = _first(row, "input", "instruction", "prompt"), _first(row, "output", "response")
    return {"prompt": p, "response": r} if p and r else None


def norm_codeforces(row: Row, min_score: float) -> Row | None:
    # open-r1/codeforces ships problems plus a prose editorial (no reference code);
    # about 60% of problems have one. Problem -> editorial teaches algorithmic reasoning.
    desc = _first(row, "description", "problem", "statement")
    sol = _first(row, "solution", "generation", "editorial")
    if not desc or not sol:
        return None
    parts = [row.get("title") or "", desc]
    for k in ("input_format", "output_format"):
        if row.get(k):
            parts.append(f"{k.replace('_', ' ').title()}:\n{row[k]}")
    return {"prompt": "\n\n".join(p for p in parts if p), "response": sol}


def norm_self_oss(row: Row, min_score: float) -> Row | None:
    p, r = _first(row, "instruction", "prompt"), _first(row, "response", "output")
    return {"prompt": p, "response": r} if p and r else None


_REFUSAL = re.compile(r"^\s*(i'?m sorry|i am sorry|sorry,|i can(?:no|')t|i am unable|i'?m unable|"
                      r"i don'?t have (?:the )?(?:capability|ability|access))", re.IGNORECASE)


def is_refusal(text: str) -> bool:
    return bool(_REFUSAL.match(text or ""))


def norm_hermes(row: Row, min_score: float) -> Row | None:
    """NousResearch/hermes-function-calling-v1: conversations=[{from, value}], first human->gpt pair."""
    turns = row.get("conversations") or []
    system = next((t["value"] for t in turns if t.get("from") == "system"), "")
    for i, t in enumerate(turns):
        if t.get("from") == "human" and i + 1 < len(turns) and turns[i + 1].get("from") == "gpt":
            user, reply = t.get("value", ""), turns[i + 1].get("value", "")
            if not user or not reply or is_refusal(reply):
                return None
            prompt = f"{system.strip()}\n\n{user.strip()}" if system else user
            return {"prompt": prompt, "response": reply}
    return None


_GLAIVE_TURN = re.compile(r"(USER|ASSISTANT|FUNCTION RESPONSE):\s*(.*?)(?=\n+(?:USER|ASSISTANT|FUNCTION RESPONSE):|\Z)",
                          re.DOTALL)


def norm_glaive(row: Row, min_score: float) -> Row | None:
    """glaiveai/glaive-function-calling-v2: 'system' text + 'chat' text with USER:/ASSISTANT: turns.
    Takes the first USER->ASSISTANT pair; refusals are dropped."""
    system = re.sub(r"^\s*SYSTEM:\s*", "", row.get("system") or "")
    turns = [(r, v.replace("<|endoftext|>", "").strip()) for r, v in _GLAIVE_TURN.findall(row.get("chat") or "")]
    for i, (role, text) in enumerate(turns):
        if role == "USER" and i + 1 < len(turns) and turns[i + 1][0] == "ASSISTANT":
            reply = turns[i + 1][1]
            if not text or not reply or is_refusal(reply):
                return None
            prompt = f"{system.strip()}\n\nRequest: {text}" if system.strip() else text
            return {"prompt": prompt, "response": reply}
    return None


def norm_code_pref(row: Row, min_score: float) -> Row | None:
    p = _first(row, "input", "prompt", "instruction")
    c, r = _first(row, "accepted", "chosen"), _first(row, "rejected")
    return {"prompt": p, "chosen": c, "rejected": r} if p and c and r and c != r else None


@dataclass(frozen=True)
class Source:
    name: str
    kind: str  # "sft" or "dpo"
    normalize: Callable[[Row, float], Row | None]
    split: str = "train"
    config: str | None = None
    max_rows: int = 20_000
    min_score: float = 0.0


SOURCES: tuple[Source, ...] = (
    Source("nvidia/OpenCodeInstruct", "sft", norm_opencodeinstruct, max_rows=40_000, min_score=0.9),
    Source("open-r1/codeforces", "sft", norm_codeforces, max_rows=10_000),
    Source("bigcode/self-oss-instruct-sc2-exec-filter-50k", "sft", norm_self_oss, max_rows=20_000),
    Source("NousResearch/hermes-function-calling-v1", "sft", norm_hermes, config="func_calling_singleturn",
           max_rows=10_000),
    Source("glaiveai/glaive-function-calling-v2", "sft", norm_glaive, max_rows=15_000),
    Source("Vezora/Code-Preference-Pairs", "dpo", norm_code_pref, max_rows=15_000),
)


def reservoir(rows: Iterator[Row], k: int, seed: int = 7) -> list[Row]:
    """Uniform sample of k rows from a stream of unknown length, in one pass."""
    rng = random.Random(seed)
    out: list[Row] = []
    for i, row in enumerate(rows):
        if i < k:
            out.append(row)
        else:
            j = rng.randint(0, i)
            if j < k:
                out[j] = row
    return out


def stream_source(src: Source, scan_limit: int, loader: Callable[..., Any] | None = None) -> Iterator[Row]:
    if loader is None:
        from datasets import load_dataset  # lazy: heavy import

        loader = load_dataset
    ds = loader(src.name, src.config, split=src.split, streaming=True)
    for i, raw in enumerate(ds):
        if i >= scan_limit:
            break
        rec = src.normalize(raw, src.min_score)
        if rec:
            rec["source"] = src.name
            yield rec


def ingest(out_dir: Path, limit: int | None = None, scan_factor: int = 3,
           loader: Callable[..., Any] | None = None, only: set[str] | None = None) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for src in SOURCES:
        if only and src.name not in only:
            continue
        k = min(limit, src.max_rows) if limit else src.max_rows
        try:
            rows = reservoir(stream_source(src, scan_limit=k * scan_factor, loader=loader), k)
        except Exception as exc:  # gated/offline/renamed dataset must not kill the run
            print(f"[skip] {src.name}: {exc}")
            counts[src.name] = 0
            continue
        path = out_dir / f"raw_{src.kind}_{src.name.replace('/', '__')}.jsonl"
        with open(path, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        counts[src.name] = len(rows)
        print(f"[ok] {src.name}: {len(rows)} rows -> {path.name}")
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description="Stream and sample open coding datasets.")
    ap.add_argument("--out", default="training/data/raw")
    ap.add_argument("--limit", type=int, default=None, help="rows per source (default: per-source cap)")
    ap.add_argument("--only", nargs="*", help="dataset names to include")
    args = ap.parse_args()
    ingest(Path(args.out), args.limit, only=set(args.only) if args.only else None)


if __name__ == "__main__":
    main()
