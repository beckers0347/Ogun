"""Tests for Ogun Chat's open-source training pipeline (ingest, curate, train_and_export)."""

from __future__ import annotations

import json

from ogun.chat.prompts import SYSTEM_PROMPT
from ogun.chat.training import curate, ingest
from ogun.chat.training.train_and_export import (
    SAFE_ENV,
    ChatTrainConfig,
    build_grpo_dataset,
    build_modelfile,
    grpo_reward_batch,
    plan,
    verifiable_chat_reward,
)


def test_chat_dataset_catalog_coverage_and_presets():
    assert len(ingest.SOURCES) >= 18
    categories = {s.category for s in ingest.SOURCES}
    assert {"general", "reasoning", "creative", "tools", "preference"}.issubset(categories)
    assert ingest.PRESET_SCALE["quick"] < ingest.PRESET_SCALE["standard"] < ingest.PRESET_SCALE["max"] == 1.0


def test_all_normalizers():
    m = ingest.norm_messages({"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello."}]})
    assert m and len(m["messages"]) == 2

    pr = ingest.norm_prompt_response({"instruction": "Solve 2+2", "response": "4."})
    assert pr and pr["messages"][1]["content"] == "4."

    ot = ingest.norm_openthoughts({"problem": "Find x", "deepseek_reasoning": "Check algebra", "deepseek_solution": "x = 3"})
    assert ot and "<think>" in ot["messages"][1]["content"] and "x = 3" in ot["messages"][1]["content"]

    cap = ingest.norm_capybara({"conversation": [{"input": "Q1", "output": "A1"}, {"input": "Q2", "output": "A2"}]})
    assert cap and len(cap["messages"]) == 4

    hm = ingest.norm_hermes_tools({
        "conversations": [
            {"from": "system", "value": "Tools: calc"},
            {"from": "human", "value": "2+2?"},
            {"from": "gpt", "value": "<tool_call>{\"name\": \"calc\"}</tool_call>"},
        ]
    })
    assert hm and "Tools: calc" in hm["messages"][0]["content"]

    gl = ingest.norm_glaive_tools({
        "system": "SYSTEM: You have tools.",
        "chat": "USER: Time?\n\nASSISTANT: <functioncall> {\"name\": \"clock\"} <|endoftext|>\n",
    })
    assert gl and "You have tools." in gl["messages"][0]["content"]

    dpo = ingest.norm_dpo({
        "prompt": "Explain gravity",
        "chosen": [{"role": "user", "content": "Explain gravity"}, {"role": "assistant", "content": "Spacetime curvature."}],
        "rejected": [{"role": "user", "content": "Explain gravity"}, {"role": "assistant", "content": "Things fall."}],
    })
    assert dpo and dpo["chosen"] == "Spacetime curvature." and dpo["rejected"] == "Things fall."


def test_ingest_streams_and_skips_unreachable_sources(tmp_path):
    def fake_loader(name, config, split, streaming):
        assert streaming is True
        if name == "HuggingFaceH4/ultrachat_200k":
            return iter([
                {"messages": [{"role": "user", "content": f"Q{i}"}, {"role": "assistant", "content": f"Answer {i}."}]}
                for i in range(10)
            ])
        if name == "HuggingFaceH4/ultrafeedback_binarized":
            return iter([{"prompt": "p1", "chosen": "Good answer.", "rejected": "Weak answer."}])
        raise RuntimeError("offline")

    counts = ingest.ingest(tmp_path, limit=4, loader=fake_loader)
    assert counts["HuggingFaceH4/ultrachat_200k"] == 4
    assert counts["HuggingFaceH4/ultrafeedback_binarized"] == 1
    assert counts["allenai/tulu-3-sft-mixture"] == 0
    assert (tmp_path / "ingest_manifest.json").exists()


def test_curate_multiturn_sft_and_dpo_with_local_priority(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    sft_rows = [
        {"category": "general", "messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello there."}]},
        {"category": "general", "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Dup prompt."}]},
        {"category": "reasoning", "messages": [{"role": "user", "content": "Bad"}, {"role": "assistant", "content": "As an AI language model, I cannot."}]},
        {"category": "reasoning", "messages": [{"role": "user", "content": "Fence"}, {"role": "assistant", "content": "```python\nx=1"}]},
    ]
    (raw / "raw_sft_mix.jsonl").write_text("\n".join(json.dumps(r) for r in sft_rows) + "\n", encoding="utf-8")
    (raw / "raw_dpo_mix.jsonl").write_text(
        json.dumps({"prompt": "Summarize Stoicism", "chosen": "Public chosen.", "rejected": "Public rejected."}) + "\n",
        encoding="utf-8",
    )
    local_dpo = tmp_path / "local_dpo.jsonl"
    local_dpo.write_text(
        json.dumps({"prompt": "summarize   stoicism", "chosen": "Local user preferred.", "rejected": "Public chosen."}) + "\n",
        encoding="utf-8",
    )

    stats = curate.run(raw, tmp_path / "out", local_dpo=local_dpo)
    assert stats["sft"]["out"] == 1 and stats["sft"]["bad_quality"] == 2 and stats["sft"]["dup"] == 1
    assert stats["dpo"]["out"] == 1 and stats["dpo"]["dup"] == 1

    sft_out = [json.loads(x) for x in (tmp_path / "out" / "sft.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sft_out[0]["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    dpo_out = [json.loads(x) for x in (tmp_path / "out" / "dpo.jsonl").read_text(encoding="utf-8").splitlines()]
    assert dpo_out[0]["chosen"] == "Local user preferred."


def test_train_config_reward_oracle_and_modelfile(tmp_path):
    cfg = ChatTrainConfig()
    assert "coder" not in cfg.base_model.lower()
    assert cfg.ollama_name == "ogun-chat" and cfg.lora_r == 32
    assert SAFE_ENV["TORCH_COMPILE_DISABLE"] == "1"

    p = plan(cfg)
    assert any("DPO" in s for s in p["steps"]) and any("GRPO" in s for s in p["steps"])

    mf = build_modelfile("/m/ogun-chat.gguf")
    assert "FROM /m/ogun-chat.gguf" in mf and "PARAMETER temperature 0.7" in mf and SYSTEM_PROMPT.splitlines()[0] in mf

    good = "<think>Check the key factors carefully before replying.</think>Clear, concrete, well-structured answer."
    bad = "Sure! Great question! As an AI language model, let's delve into the tapestry of this topic"
    r_good = verifiable_chat_reward(good, prompt="Explain this clearly")
    r_bad = verifiable_chat_reward(bad, prompt="Explain this clearly")
    assert r_good > r_bad and grpo_reward_batch([good, bad], prompt=["p", "p"]) == [r_good, r_bad]

    (tmp_path / "dpo.jsonl").write_text(json.dumps({"prompt": "Compare two philosophies."}) + "\n", encoding="utf-8")
    grpo_path = build_grpo_dataset(tmp_path)
    assert grpo_path.exists() and "Compare two philosophies." in grpo_path.read_text(encoding="utf-8")
