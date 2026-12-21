"""Stream, normalize, and reservoir-sample a broad mix of ungated open-source chat datasets.

Covers every dimension of Opus / Fable-level conversational quality:
- General multi-turn dialogue & instruction following
- Deep chain-of-thought reasoning, math & science
- Creative writing & prose craft
- Function/tool calling
- Preference alignment (DPO)

Normalized output shapes:
    SFT: {"source", "category", "messages": [{"role": "user"|"assistant", "content": "..."}, ...]}
    DPO: {"source", "category", "prompt": "...", "chosen": "...", "rejected": "..."}

Run ``python -m ogun.chat.training.ingest --limit 5`` first to verify live sources.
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

PRESET_SCALE: dict[str, float] = {
    "quick": 0.05,     # ~30k rows total: fast smoke / local experiment
    "standard": 0.35,  # ~220k rows total: strong 7B-14B QLoRA run
    "max": 1.0,        # ~630k+ rows total: maximum open-source coverage
}

_ROLE_MAP = {
    "human": "user",
    "user": "user",
    "prompter": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "model": "assistant",
    "bot": "assistant",
    "system": "system",
}

_GLAIVE_TURN = re.compile(
    r"(USER|ASSISTANT|FUNCTION RESPONSE):\s*(.*?)(?=\n+(?:USER|ASSISTANT|FUNCTION RESPONSE):|\Z)",
    re.DOTALL,
)

_REFUSAL = re.compile(
    r"^\s*(?:i'?m sorry|i am sorry|sorry,|i can(?:no|')t|i am unable|i'?m unable|"
    r"as an ai(?: language model)?[,\s])",
    re.IGNORECASE,
)


def _first(row: Row, *keys: str) -> Any:
    for k in keys:
        v = row.get(k)
        if v not in (None, "", []):
            return v
    return None


def _is_refusal(text: str) -> bool:
    return bool(_REFUSAL.match(text or ""))


def _clean_turns(raw_turns: list[Any]) -> list[dict[str, str]]:
    """Normalize heterogeneous ``messages`` / ``conversations`` lists into alternating user/assistant turns."""
    out: list[dict[str, str]] = []
    for item in raw_turns:
        if not isinstance(item, dict):
            continue
        role_raw = str(item.get("role") or item.get("from") or "").strip().lower()
        role = _ROLE_MAP.get(role_raw)
        if role not in ("user", "assistant"):
            continue
        content = str(item.get("content") or item.get("value") or "").strip()
        if not content:
            continue
        # Merge consecutive same-role turns cleanly or skip leading assistant turns.
        if not out and role != "user":
            continue
        if out and out[-1]["role"] == role:
            out[-1]["content"] = (out[-1]["content"] + "\n\n" + content).strip()
        else:
            out.append({"role": role, "content": content})
    # Ensure conversation ends with an assistant reply.
    while out and out[-1]["role"] != "assistant":
        out.pop()
    return out


# ---------------------------------------------------------------- SFT normalizers
def norm_messages(row: Row) -> Row | None:
    """Generic multi-turn normalizer for ``messages`` or ``conversations`` datasets."""
    raw = _first(row, "messages", "conversations", "conversation")
    if not isinstance(raw, list):
        return None
    turns = _clean_turns(raw)
    if len(turns) < 2:
        return None
    return {"messages": turns}


def norm_prompt_response(row: Row) -> Row | None:
    """Normalizer for single-turn instruction/response datasets (MetaMath, OpenMath, WritingPrompts, etc.)."""
    p = _first(row, "prompt", "instruction", "query", "question", "problem", "input")
    r = _first(row, "response", "output", "answer", "generated_solution", "story", "completion")
    if not p or not r:
        return None
    p_s, r_s = str(p).strip(), str(r).strip()
    if not p_s or not r_s:
        return None
    # Append optional context/input field when dataset uses instruction + input.
    extra = row.get("input") if row.get("instruction") and row.get("input") else None
    if extra and str(extra).strip():
        p_s = f"{p_s}\n\n{str(extra).strip()}"
    return {"messages": [{"role": "user", "content": p_s}, {"role": "assistant", "content": r_s}]}


def norm_openthoughts(row: Row) -> Row | None:
    """OpenThoughts / Bespoke-Stratos reasoning traces (conversations or problem+reasoning+solution)."""
    if isinstance(row.get("conversations"), list) or isinstance(row.get("messages"), list):
        return norm_messages(row)
    p = _first(row, "problem", "question", "prompt")
    sol = _first(row, "deepseek_solution", "solution", "response", "answer")
    reasoning = _first(row, "deepseek_reasoning", "reasoning", "thought")
    if not p or not sol:
        return None
    reply = f"<think>\n{str(reasoning).strip()}\n</think>\n\n{str(sol).strip()}" if reasoning else str(sol).strip()
    return {"messages": [{"role": "user", "content": str(p).strip()}, {"role": "assistant", "content": reply}]}


def norm_capybara(row: Row) -> Row | None:
    """LDJnr/Capybara: ``conversation`` is a list of ``{"input": ..., "output": ...}`` dicts."""
    conv = row.get("conversation")
    if not isinstance(conv, list):
        return norm_messages(row)
    turns: list[dict[str, str]] = []
    for pair in conv:
        if not isinstance(pair, dict):
            continue
        u = str(pair.get("input") or "").strip()
        a = str(pair.get("output") or "").strip()
        if u and a:
            turns.append({"role": "user", "content": u})
            turns.append({"role": "assistant", "content": a})
    return {"messages": turns} if len(turns) >= 2 else None


def norm_hermes_tools(row: Row) -> Row | None:
    """NousResearch/hermes-function-calling-v1 multi-turn or single-turn tool use."""
    turns = row.get("conversations") or []
    if not isinstance(turns, list):
        return None
    system = next((str(t.get("value") or "").strip() for t in turns if isinstance(t, dict) and t.get("from") == "system"), "")
    cleaned = _clean_turns(turns)
    if len(cleaned) < 2 or _is_refusal(cleaned[-1]["content"]):
        return None
    if system:
        cleaned[0]["content"] = f"{system}\n\n{cleaned[0]['content']}"
    return {"messages": cleaned}


def norm_glaive_tools(row: Row) -> Row | None:
    """glaiveai/glaive-function-calling-v2: USER/ASSISTANT/FUNCTION RESPONSE chat transcript."""
    system = re.sub(r"^\s*SYSTEM:\s*", "", str(row.get("system") or "")).strip()
    raw_turns = [
        (r, v.replace("<|endoftext|>", "").strip())
        for r, v in _GLAIVE_TURN.findall(str(row.get("chat") or ""))
    ]
    msgs: list[dict[str, str]] = []
    for role, text in raw_turns:
        if not text:
            continue
        if role == "USER":
            msgs.append({"role": "user", "content": text})
        elif role == "ASSISTANT":
            if _is_refusal(text):
                return None
            msgs.append({"role": "assistant", "content": text})
        elif role == "FUNCTION RESPONSE" and msgs:
            msgs.append({"role": "user", "content": f"<tool_result>\n{text}\n</tool_result>"})
    while msgs and msgs[-1]["role"] != "assistant":
        msgs.pop()
    if len(msgs) < 2:
        return None
    if system:
        msgs[0]["content"] = f"{system}\n\n{msgs[0]['content']}"
    return {"messages": msgs}


# ---------------------------------------------------------------- DPO normalizers
def _extract_last_assistant(val: Any) -> tuple[str, str]:
    """Handle both plain string and list-of-message-dicts DPO fields."""
    if isinstance(val, str):
        return "", val.strip()
    if isinstance(val, list):
        prompt_parts: list[str] = []
        reply = ""
        for item in val:
            if not isinstance(item, dict):
                continue
            role = _ROLE_MAP.get(str(item.get("role") or item.get("from") or "").lower())
            content = str(item.get("content") or item.get("value") or "").strip()
            if not content:
                continue
            if role == "user":
                prompt_parts.append(content)
            elif role == "assistant":
                reply = content
        return "\n\n".join(prompt_parts), reply
    return "", ""


def norm_dpo(row: Row) -> Row | None:
    """Universal DPO normalizer supporting UltraFeedback, Tulu-3, Capybara-DPO, Orca-DPO, PairRM."""
    prompt = str(_first(row, "prompt", "question", "instruction", "input") or "").strip()
    chosen_raw = _first(row, "chosen", "accepted")
    rejected_raw = _first(row, "rejected")
    p_c, chosen = _extract_last_assistant(chosen_raw)
    _, rejected = _extract_last_assistant(rejected_raw)
    if not prompt:
        prompt = p_c
    if not prompt or not chosen or not rejected or chosen == rejected:
        return None
    return {"prompt": prompt, "chosen": chosen, "rejected": rejected}


@dataclass(frozen=True)
class Source:
    name: str
    kind: str  # "sft" or "dpo"
    category: str  # "general" | "reasoning" | "creative" | "tools" | "preference"
    normalize: Callable[[Row], Row | None]
    split: str = "train"
    config: str | None = None
    max_rows: int = 30_000


# Comprehensive, ungated open-source chat training catalog (~630k+ rows at preset="max").
SOURCES: tuple[Source, ...] = (
    # --- General multi-turn & frontier instruction following ---
    Source("HuggingFaceH4/ultrachat_200k", "sft", "general", norm_messages, split="train_sft", max_rows=60_000),
    Source("HuggingFaceTB/smoltalk", "sft", "general", norm_messages, config="all", max_rows=60_000),
    Source("allenai/tulu-3-sft-mixture", "sft", "general", norm_messages, max_rows=60_000),
    Source("teknium/OpenHermes-2.5", "sft", "general", norm_messages, max_rows=50_000),
    Source("Open-Orca/SlimOrca", "sft", "general", norm_messages, max_rows=40_000),
    Source("Magpie-Align/Magpie-Pro-300K-Filtered", "sft", "general", norm_messages, max_rows=40_000),
    Source("WizardLMTeam/WizardLM_evol_instruct_V2_196k", "sft", "general", norm_messages, max_rows=30_000),
    Source("LDJnr/Capybara", "sft", "general", norm_capybara, max_rows=16_000),
    # --- Deep chain-of-thought reasoning, math & logic ---
    Source("open-thoughts/OpenThoughts-114k", "sft", "reasoning", norm_openthoughts, max_rows=40_000),
    Source("bespokelabs/Bespoke-Stratos-17k", "sft", "reasoning", norm_openthoughts, max_rows=17_000),
    Source("meta-math/MetaMathQA", "sft", "reasoning", norm_prompt_response, max_rows=30_000),
    Source("nvidia/OpenMathInstruct-2", "sft", "reasoning", norm_prompt_response, max_rows=30_000),
    # --- Creative writing & prose craft ---
    Source("euclaise/writingprompts", "sft", "creative", norm_prompt_response, max_rows=20_000),
    # --- Tool calling & grounded assistant use ---
    Source("NousResearch/hermes-function-calling-v1", "sft", "tools", norm_hermes_tools,
           config="func_calling_singleturn", max_rows=10_000),
    Source("glaiveai/glaive-function-calling-v2", "sft", "tools", norm_glaive_tools, max_rows=15_000),
    # --- Frontier preference alignment (DPO) ---
    Source("HuggingFaceH4/ultrafeedback_binarized", "dpo", "preference", norm_dpo,
           split="train_prefs", max_rows=40_000),
    Source("allenai/llama-3.1-tulu-3-8b-preference-mixture", "dpo", "preference", norm_dpo, max_rows=40_000),
    Source("argilla/distilabel-capybara-dpo-7k-binarized", "dpo", "preference", norm_dpo, max_rows=7_500),
    Source("argilla/distilabel-intel-orca-dpo-pairs", "dpo", "preference", norm_dpo, max_rows=12_000),
    Source("snorkelai/Snorkel-Mistral-PairRM-DPO-Dataset", "dpo", "preference", norm_dpo, max_rows=15_000),
)


def reservoir(rows: Iterator[Row], k: int, seed: int = 7) -> list[Row]:
    """Uniform sample of ``k`` rows from a stream of unknown length, in one pass."""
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
        from datasets import load_dataset  # lazy: optional heavy dependency

        loader = load_dataset
    ds = loader(src.name, src.config, split=src.split, streaming=True)
    for i, raw in enumerate(ds):
        if i >= scan_limit:
            break
        rec = src.normalize(raw)
        if rec:
            rec["source"] = src.name
            rec["category"] = src.category
            yield rec


def ingest(
    out_dir: Path,
    limit: int | None = None,
    preset: str = "standard",
    scan_factor: int = 2,
    loader: Callable[..., Any] | None = None,
    only: set[str] | None = None,
    categories: set[str] | None = None,
) -> dict[str, int]:
    """Stream and sample open-source chat datasets into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    scale = PRESET_SCALE.get(preset, 0.35)
    counts: dict[str, int] = {}
    for src in SOURCES:
        if only and src.name not in only:
            continue
        if categories and src.category not in categories:
            continue
        target = max(1, int(src.max_rows * scale))
        k = min(limit, src.max_rows) if limit is not None else target
        try:
            rows = reservoir(stream_source(src, scan_limit=max(k * scan_factor, k + 50), loader=loader), k)
        except Exception as exc:  # noqa: BLE001 - gated/offline/renamed dataset must not abort the run
            print(f"[skip] {src.name}: {exc}")
            counts[src.name] = 0
            continue
        path = out_dir / f"raw_{src.kind}_{src.name.replace('/', '__')}.jsonl"
        with open(path, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        counts[src.name] = len(rows)
        print(f"[ok] {src.name} ({src.category}): {len(rows)} rows -> {path.name}")
    manifest = {
        "preset": preset,
        "total_rows": sum(counts.values()),
        "sources": counts,
    }
    (out_dir / "ingest_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return counts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stream and sample open-source chat datasets for Ogun Chat.")
    ap.add_argument("--out", default="training/chat_data/raw")
    ap.add_argument("--preset", choices=tuple(PRESET_SCALE), default="standard",
                    help="quick (~30k), standard (~220k), or max (~630k+)")
    ap.add_argument("--limit", type=int, default=None, help="override exact max rows per source")
    ap.add_argument("--only", nargs="*", help="specific Hugging Face dataset names to include")
    ap.add_argument("--categories", nargs="*", choices=("general", "reasoning", "creative", "tools", "preference"),
                    help="subset of dataset categories to include")
    args = ap.parse_args(argv)
    ingest(
        Path(args.out),
        limit=args.limit,
        preset=args.preset,
        only=set(args.only) if args.only else None,
        categories=set(args.categories) if args.categories else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
