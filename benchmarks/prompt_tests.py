"""Run 5 tiered difficulty & vagueness prompts through Ogun's live ChatController."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ogun.ui.chat_controller import ChatController, ChatSendRequest  # noqa: E402

PROMPTS = [
    {
        "id": "tier1_easy_ultra_vague",
        "difficulty": "Tier 1 (Easy / Ultra-Vague)",
        "prompt": "my laptop fan won't stop screaming",
    },
    {
        "id": "tier2_moderate_vague_math",
        "difficulty": "Tier 2 (Moderate / Practical Math & Trade-off)",
        "prompt": "thinking about taking a 18k car loan at 7.9% for 5 years vs putting 4k down and doing 4 years, is it worth stretching my monthly budget?",
    },
    {
        "id": "tier3_hard_vague_debug",
        "difficulty": "Tier 3 (Hard / Vague Production Debugging)",
        "prompt": "our python api gets super slow every afternoon around 2pm and then randomly 502s until we restart it",
    },
    {
        "id": "tier4_very_hard_precise_code",
        "difficulty": "Tier 4 (Very Hard / Multi-Constraint Code & Self-Test)",
        "prompt": (
            "Design a thread-safe in-memory TTL LRU cache in Python with O(1) get/put and lazy + active expiration, "
            "without external packages. Include edge-case handling (capacity=0, updating existing keys, monotonic clock "
            "vs wall clock), and write a short self-test proving every guarantee. Keep the explanation outside code "
            "under 120 words."
        ),
    },
    {
        "id": "tier5_extreme_vague_strategy",
        "difficulty": "Tier 5 (Extreme / Ultra-Vague High-Stakes Strategy)",
        "prompt": (
            "been offered a founding engineer role at a 4-person seed startup for 1.2% equity and 35k less cash than "
            "my current senior job where i'm kinda bored, should i jump?"
        ),
    },
]


def main() -> None:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "benchmarks" / "prompt_tests_v1.json"
    results = []
    for item in PROMPTS:
        t0 = time.time()
        with tempfile.TemporaryDirectory(prefix="ogun-pt-", ignore_cleanup_errors=True) as tmp:
            os.environ["USERPROFILE"] = os.environ["HOME"] = tmp
            ctl = ChatController(storage_dir=Path(tmp) / "sessions")
            ctl.send(ChatSendRequest(item["prompt"]))
            ctl._worker.join()
            msgs = ctl.drain()
            done = [m.payload for m in msgs if m.kind == "done"]
            err = [m.payload for m in msgs if m.kind == "error"]
            secs = round(time.time() - t0, 1)
            if done:
                d = done[0]
                row = {
                    **item,
                    "secs": secs,
                    "model": ctl.last_model,
                    "effort": d.effort_used,
                    "tools": d.tool_calls,
                    "revised": d.revised,
                    "reply": d.reply,
                }
            else:
                row = {**item, "secs": secs, "error": str(err)[:400], "reply": ""}
            results.append(row)
            print(f"[{item['id']}] {secs}s effort={row.get('effort')} tools={row.get('tools')} rev={row.get('revised')} len={len(row['reply'])}", flush=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"SAVED {out_path}", flush=True)


if __name__ == "__main__":
    main()
