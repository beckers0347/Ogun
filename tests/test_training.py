import json

from ogun.coding.prompts import SYSTEM_PROMPT
from ogun.coding.training import curate, ingest
from ogun.coding.training.train_and_export import SAFE_ENV, TrainConfig, build_modelfile, plan

GOOD = "Here:\n```python\ndef f():\n    return 1\n```"


def test_sft_chatml_and_filters():
    rows = [
        {"prompt": "Write f", "response": GOOD},
        {"prompt": "write   F", "response": GOOD + " "},           # duplicate prompt (normalized)
        {"prompt": "Other", "response": GOOD},                       # duplicate solution
        {"prompt": "Unclosed", "response": "```python\nx = 1\n"},    # unclosed fence
        {"prompt": "Invalid", "response": "```python\ndef (:\n```"},  # bad python
        {"prompt": "Long", "response": "```\n" + "x" * 20000 + "\n```"},
    ]
    out, stats = curate.curate_sft(rows)
    assert len(out) == 1
    msgs = out[0]["messages"]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"] and msgs[0]["content"] == SYSTEM_PROMPT
    assert stats == {"in": 6, "bad_code": 2, "too_long": 1, "dup": 2, "out": 1}


def test_dpo_curation_and_local_merge(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    pub = {"prompt": "Fix bug", "chosen": GOOD, "rejected": "```python\nreturn 2\n```"}
    (raw / "raw_dpo_x.jsonl").write_text(json.dumps(pub) + "\n", encoding="utf-8")
    (raw / "raw_sft_x.jsonl").write_text(json.dumps({"prompt": "p", "response": GOOD}) + "\n", encoding="utf-8")
    local = tmp_path / "dpo_pairs.jsonl"
    local.write_text(json.dumps({"prompt": "fix   bug", "chosen": GOOD + "\n# local", "rejected": "bad"}) + "\n"
                     + json.dumps({"prompt": "Local only", "chosen": GOOD, "rejected": "bad"}) + "\n", encoding="utf-8")
    stats = curate.run(raw, tmp_path / "out", local)
    assert stats["dpo"]["out"] == 2 and stats["dpo"]["dup"] == 1 and stats["sft"]["out"] == 1
    dpo = [json.loads(line) for line in (tmp_path / "out" / "dpo.jsonl").read_text(encoding="utf-8").splitlines()]
    assert dpo[0]["chosen"].endswith("# local")  # local pair wins dedup
    assert all(d["system"] == SYSTEM_PROMPT for d in dpo)


def test_ingest_streams_with_mock_loader(tmp_path):
    def loader(name, config, split, streaming):
        assert streaming is True
        if name == "nvidia/OpenCodeInstruct":
            return iter([{"input": f"q{i}", "output": GOOD, "average_test_score": "1.0" if i % 2 else "0.2"}
                         for i in range(20)])
        if name == "Vezora/Code-Preference-Pairs":
            return iter([{"input": "p", "accepted": "a", "rejected": "b"}])
        raise RuntimeError("gated")

    counts = ingest.ingest(tmp_path, limit=5, loader=loader)
    assert counts["nvidia/OpenCodeInstruct"] == 5 and counts["Vezora/Code-Preference-Pairs"] == 1
    assert counts["NousResearch/hermes-function-calling-v1"] == 0  # loader error -> skipped, run continues
    assert not any("xlam" in s.name for s in ingest.SOURCES)
    rows = [json.loads(x) for x in (tmp_path / "raw_sft_nvidia__OpenCodeInstruct.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(int(r["prompt"][1:]) % 2 == 1 for r in rows)  # low scores filtered


def test_hermes_normalizer():
    row = {"conversations": [
        {"from": "system", "value": "You are a function calling AI model.\n<tools>[{\"name\": \"w\"}]</tools>"},
        {"from": "human", "value": "weather in Paris?"},
        {"from": "gpt", "value": "<tool_call>\n{\"name\": \"w\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>"},
    ]}
    rec = ingest.norm_hermes(row, 0)
    assert "<tools>" in rec["prompt"] and "weather in Paris?" in rec["prompt"]
    assert rec["response"].startswith("<tool_call>")
    row["conversations"][2]["value"] = "I'm sorry, I can't do that."
    assert ingest.norm_hermes(row, 0) is None


def test_glaive_normalizer():
    row = {"system": "SYSTEM: You are a helpful assistant with access to functions: {\"name\": \"news\"}",
           "chat": "USER: Latest news?\n\n\nASSISTANT: <functioncall> {\"name\": \"news\"} <|endoftext|>\n\n\n"
                   "FUNCTION RESPONSE: {\"h\": []}\n\n\nASSISTANT: Nothing new. <|endoftext|>\n"}
    rec = ingest.norm_glaive(row, 0)
    assert rec["prompt"].startswith("You are a helpful assistant") and "Request: Latest news?" in rec["prompt"]
    assert rec["response"] == '<functioncall> {"name": "news"}'
    row["chat"] = "USER: Book a flight\n\n\nASSISTANT: I'm sorry, but I don't have the capability to book flights."
    assert ingest.norm_glaive(row, 0) is None


def test_curate_drops_refusals():
    out, stats = curate.curate_sft([{"prompt": "x", "response": "I'm sorry, but I can't help with that."}])
    assert out == [] and stats["bad_code"] == 1


def test_modelfile():
    mf = build_modelfile("/m/ogun.gguf", SYSTEM_PROMPT, num_ctx=8192)
    assert mf.startswith("FROM /m/ogun.gguf\n")
    assert "PARAMETER num_ctx 8192" in mf and 'PARAMETER stop "<|im_end|>"' in mf
    assert "<|im_start|>" in mf and SYSTEM_PROMPT.splitlines()[0] in mf


def test_train_defaults_and_dry_run_plan():
    cfg = TrainConfig()
    assert (cfg.lora_r, cfg.lora_alpha, cfg.per_device_train_batch_size, cfg.gradient_accumulation_steps) == (16, 16, 1, 8)
    assert SAFE_ENV["TORCH_COMPILE_DISABLE"] == "1" and SAFE_ENV["UNSLOTH_COMPILE_DISABLE"] == "1"
    assert SAFE_ENV["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    p = plan(cfg)
    assert "gc + empty_cache" in p["steps"] and p["config"]["quantization"] == "q4_k_m"
