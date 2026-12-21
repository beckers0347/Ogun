"""Unsloth 4-bit QLoRA SFT -> DPO -> GRPO -> GGUF + Ollama Modelfile for Ogun Chat.

Defaults to a general-purpose chat base model (``unsloth/Qwen2.5-7B-Instruct-bnb-4bit``),
NOT a coding-only base. Heavy ML dependencies are imported lazily inside ``train()`` so
``--dry-run`` and all unit tests run on any CPU machine.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from ogun.chat.prompts import SYSTEM_PROMPT
from ogun.chat.quality import score_response, split_thinking

SAFE_ENV = {
    "TORCH_COMPILE_DISABLE": "1",
    "UNSLOTH_COMPILE_DISABLE": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "TOKENIZERS_PARALLELISM": "false",
}


def apply_safe_env() -> None:
    for k, v in SAFE_ENV.items():
        os.environ.setdefault(k, v)


@dataclass
class ChatTrainConfig:
    base_model: str = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
    data_dir: str = "training/chat_data"
    out_dir: str = "training/chat_data/exports/ogun-chat"
    ollama_name: str = "ogun-chat"
    max_seq_length: int = 4096
    lora_r: int = 32
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    sft_epochs: float = 1.0
    sft_lr: float = 1.5e-4
    dpo_epochs: float = 1.0
    dpo_lr: float = 5e-6
    dpo_beta: float = 0.1
    use_grpo: bool = True
    grpo_epochs: float = 1.0
    grpo_lr: float = 5e-6
    grpo_num_generations: int = 4
    num_ctx: int = 16384
    quantization: str = "q4_k_m"
    seed: int = 7


def build_modelfile(
    gguf_path: str,
    system_prompt: str = SYSTEM_PROMPT,
    num_ctx: int = 16384,
    temperature: float = 0.7,
) -> str:
    escaped = system_prompt.replace('"""', '\\"\\"\\"')
    return (
        f"FROM {gguf_path}\n"
        f"PARAMETER num_ctx {num_ctx}\n"
        f"PARAMETER temperature {temperature}\n"
        "PARAMETER top_p 0.9\n"
        "PARAMETER repeat_penalty 1.05\n"
        'PARAMETER stop "<|im_end|>"\n'
        'PARAMETER stop "<|endoftext|>"\n'
        'TEMPLATE """{{ if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{ end }}'
        '{{ range .Messages }}<|im_start|>{{ .Role }}\n{{ .Content }}<|im_end|>\n{{ end }}'
        '<|im_start|>assistant\n"""\n'
        f'SYSTEM """{escaped}"""\n'
    )


def free_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def verifiable_chat_reward(completion: str, prompt: str = "", effort: str = "deep") -> float:
    """Deterministic chat quality reward oracle in ``[0.0, 1.0]`` for TRL GRPO.

    Rewards structured, complete, non-sycophantic, cliché-free answers and clean
    ``<think>...</think>`` discipline when reasoning tags are used.
    """
    if not completion or not completion.strip():
        return 0.0
    thinking, answer = split_thinking(completion)
    if not answer:
        return 0.05
    base = score_response(prompt, answer, effort=effort).total
    # Small bonus for well-formed thinking trace paired with a crisp answer.
    if thinking and len(thinking) >= 20 and len(answer) >= 20:
        base = min(1.0, base + 0.05)
    return round(max(0.0, min(1.0, base)), 4)


def grpo_reward_batch(completions: list[str], **kwargs) -> list[float]:
    prompts = kwargs.get("prompt") or [""] * len(completions)
    return [verifiable_chat_reward(c, prompt=str(p)) for c, p in zip(completions, prompts, strict=False)]


def build_grpo_dataset(data_dir: str | Path, out_name: str = "grpo.jsonl", limit: int = 3000) -> Path:
    """Harvest diverse chat prompts from curated DPO & SFT files into a TRL GRPO JSONL set."""
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    out = root / out_name
    seen: set[str] = set()
    rows: list[dict[str, str]] = []
    for src in (root / "dpo.jsonl", root / "sft.jsonl"):
        if not src.exists():
            continue
        with open(src, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if len(rows) >= limit:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                prompt = str(rec.get("prompt") or "").strip()
                if not prompt and isinstance(rec.get("messages"), list):
                    users = [m.get("content", "") for m in rec["messages"] if isinstance(m, dict) and m.get("role") == "user"]
                    prompt = str(users[0]).strip() if users else ""
                if prompt and prompt not in seen:
                    seen.add(prompt)
                    rows.append({"prompt": prompt})
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return out


def plan(cfg: ChatTrainConfig) -> dict:
    data = Path(cfg.data_dir)
    steps = ["load 4-bit chat base", "attach LoRA (r=32)", "multi-turn SFT", "gc + empty_cache", "DPO preference alignment"]
    if cfg.use_grpo:
        steps += ["gc + empty_cache", "GRPO (chat quality reward oracle)"]
    steps += [f"export GGUF {cfg.quantization}", "write Modelfile", f"ollama create {cfg.ollama_name}"]
    return {
        "config": asdict(cfg),
        "env": SAFE_ENV,
        "sft_file": str(data / "sft.jsonl"),
        "sft_exists": (data / "sft.jsonl").exists(),
        "dpo_file": str(data / "dpo.jsonl"),
        "dpo_exists": (data / "dpo.jsonl").exists(),
        "grpo_file": str(data / "grpo.jsonl"),
        "grpo_exists": (data / "grpo.jsonl").exists(),
        "steps": steps,
    }


def train(cfg: ChatTrainConfig) -> Path:  # pragma: no cover - requires CUDA GPU
    apply_safe_env()
    from unsloth import FastLanguageModel, PatchDPOTrainer  # noqa: I001
    from datasets import load_dataset
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    data, out = Path(cfg.data_dir), Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    model, tokenizer = FastLanguageModel.from_pretrained(
        cfg.base_model, max_seq_length=cfg.max_seq_length, load_in_4bit=True, dtype=None,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",
        random_state=cfg.seed,
    )

    sft_ds = load_dataset("json", data_files=str(data / "sft.jsonl"), split="train")
    sft_ds = sft_ds.map(lambda ex: {"text": tokenizer.apply_chat_template(ex["messages"], tokenize=False)})
    SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=sft_ds,
        args=SFTConfig(
            output_dir=str(out / "sft"),
            dataset_text_field="text",
            max_seq_length=cfg.max_seq_length,
            per_device_train_batch_size=cfg.per_device_train_batch_size,
            gradient_accumulation_steps=cfg.gradient_accumulation_steps,
            num_train_epochs=cfg.sft_epochs,
            learning_rate=cfg.sft_lr,
            logging_steps=10,
            save_strategy="no",
            seed=cfg.seed,
            report_to="none",
        ),
    ).train()
    free_memory()

    dpo_path = data / "dpo.jsonl"
    if dpo_path.exists() and dpo_path.stat().st_size > 0:
        PatchDPOTrainer()

        def fmt(ex: dict) -> dict:
            msgs = [
                {"role": "system", "content": ex.get("system") or SYSTEM_PROMPT},
                {"role": "user", "content": ex["prompt"]},
            ]
            return {
                "prompt": tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True),
                "chosen": ex["chosen"],
                "rejected": ex["rejected"],
            }

        dpo_ds = load_dataset("json", data_files=str(dpo_path), split="train").map(fmt)
        DPOTrainer(
            model=model,
            ref_model=None,
            tokenizer=tokenizer,
            train_dataset=dpo_ds,
            args=DPOConfig(
                output_dir=str(out / "dpo"),
                beta=cfg.dpo_beta,
                per_device_train_batch_size=cfg.per_device_train_batch_size,
                gradient_accumulation_steps=cfg.gradient_accumulation_steps,
                num_train_epochs=cfg.dpo_epochs,
                learning_rate=cfg.dpo_lr,
                max_length=cfg.max_seq_length,
                logging_steps=10,
                save_strategy="no",
                seed=cfg.seed,
                report_to="none",
            ),
        ).train()
        free_memory()

    grpo_path = data / "grpo.jsonl"
    if cfg.use_grpo and not grpo_path.exists():
        build_grpo_dataset(data)
    if cfg.use_grpo and grpo_path.exists() and grpo_path.stat().st_size > 0:
        from trl import GRPOConfig, GRPOTrainer

        grpo_ds = load_dataset("json", data_files=str(grpo_path), split="train")
        GRPOTrainer(
            model=model,
            processing_class=tokenizer,
            reward_funcs=[grpo_reward_batch],
            train_dataset=grpo_ds,
            args=GRPOConfig(
                output_dir=str(out / "grpo"),
                num_generations=cfg.grpo_num_generations,
                per_device_train_batch_size=cfg.per_device_train_batch_size,
                gradient_accumulation_steps=cfg.gradient_accumulation_steps,
                num_train_epochs=cfg.grpo_epochs,
                learning_rate=cfg.grpo_lr,
                logging_steps=10,
                save_strategy="no",
                seed=cfg.seed,
                report_to="none",
            ),
        ).train()
        free_memory()

    model.save_pretrained_gguf(str(out / "gguf"), tokenizer, quantization_method=cfg.quantization)
    ggufs = sorted((out / "gguf").glob("*.gguf")) or sorted(out.glob("*.gguf"))
    gguf = ggufs[-1] if ggufs else out / "gguf" / "unsloth.Q4_K_M.gguf"
    modelfile = out / "Modelfile"
    modelfile.write_text(build_modelfile(str(gguf.resolve()), SYSTEM_PROMPT, cfg.num_ctx), encoding="utf-8")
    print(f"Modelfile written: {modelfile}\nRegister it with:  ollama create {cfg.ollama_name} -f \"{modelfile}\"")
    return modelfile


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="QLoRA SFT + DPO + GRPO and GGUF export for Ogun Chat.")
    ap.add_argument("--dry-run", action="store_true", help="print the training plan; load nothing")
    ap.add_argument("--base-model")
    ap.add_argument("--data-dir")
    ap.add_argument("--out-dir")
    ap.add_argument("--ollama-name")
    ap.add_argument("--no-grpo", action="store_true")
    args = ap.parse_args(argv)
    cfg = ChatTrainConfig()
    for k in ("base_model", "data_dir", "out_dir", "ollama_name"):
        if getattr(args, k):
            setattr(cfg, k, getattr(args, k))
    if args.no_grpo:
        cfg.use_grpo = False
    if args.dry_run:
        print(json.dumps(plan(cfg), indent=2))
        return 0
    train(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
