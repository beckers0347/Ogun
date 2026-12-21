"""Unsloth 4-bit QLoRA SFT + DPO, then GGUF (q4_k_m) export and an Ollama Modelfile.

Crash-safe defaults are applied before torch is imported. Nothing heavy is
imported at module level, so ``--dry-run`` and the unit tests run on any CPU box.
"""

from __future__ import annotations

import argparse
import ast
import gc
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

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
class TrainConfig:
    # Qwen3-Coder's smallest release is a 30B MoE, which does not fit 4-bit QLoRA on
    # consumer GPUs; the 7B Qwen2.5-Coder base is the practical default. Override freely.
    base_model: str = "unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit"
    data_dir: str = "training/data"
    out_dir: str = "training/data/exports/ogun-coder"
    ollama_name: str = "ogun-coder"
    max_seq_length: int = 2048
    lora_r: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    sft_epochs: float = 1.0
    sft_lr: float = 2e-4
    dpo_epochs: float = 1.0
    dpo_lr: float = 5e-6
    dpo_beta: float = 0.1
    use_grpo: bool = True
    grpo_epochs: float = 1.0
    grpo_lr: float = 5e-6
    grpo_num_generations: int = 4
    num_ctx: int = 8192
    quantization: str = "q4_k_m"
    seed: int = 7


def build_modelfile(gguf_path: str, system_prompt: str, num_ctx: int = 8192, temperature: float = 0.2) -> str:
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


def verifiable_code_reward(
    completion: str,
    task: str = "",
    base_files: dict[str, str] | None = None,
    test_command: list[str] | None = None,
) -> float:
    """Deterministic RLVR reward oracle in [0.0, 1.0] powered by Ogun's own Patcher, AST, and DiffCritic."""
    from ogun.core.edits import Patcher, parse_blocks
    from ogun.core.workspace import Workspace
    from ogun.reasoning.critic import DiffCritic

    blocks = parse_blocks(completion)
    if not blocks:
        return 0.0
    reward = 0.20  # valid SEARCH/REPLACE format
    with tempfile.TemporaryDirectory(prefix="ogun-grpo-") as tmp:
        ws = Workspace(tmp)
        for rel, body in (base_files or {}).items():
            ws.write(rel, body)
        patcher = Patcher(ws)
        res = patcher.apply(blocks)
        if not res.ok:
            return reward * 0.5
        reward += 0.20  # clean patch application
        py_files = [f for f in res.files if f.endswith(".py") and ws.exists(f)]
        syntax_ok = True
        for rel in py_files:
            src = ws.read(rel)
            try:
                ast.parse(src, filename=rel)
                compile(src, rel, "exec", dont_inherit=True)
            except SyntaxError:
                syntax_ok = False
                break
        if syntax_ok:
            reward += 0.25
        diff = "".join(res.diffs.values())
        critique = DiffCritic().review(diff, task or "implement requested code")
        if critique.approved:
            reward += 0.20
        else:
            reward -= min(0.25, 0.15 * len(critique.blockers))
        if test_command and syntax_ok:
            cmd_res = ws.run(test_command, timeout=30.0)
            if cmd_res.ok:
                reward += 0.15
        elif syntax_ok and critique.approved:
            reward += 0.15
    return round(max(0.0, min(1.0, reward)), 4)


def grpo_reward_batch(completions: list[str], **kwargs) -> list[float]:
    """TRL GRPOTrainer-compatible batch reward function using Ogun's verifiable code oracle."""
    tasks = kwargs.get("task") or [""] * len(completions)
    return [verifiable_code_reward(c, task=str(t)) for c, t in zip(completions, tasks, strict=False)]


def build_grpo_dataset(data_dir: str | Path, out_name: str = "grpo.jsonl", limit: int = 2000) -> Path:
    """Harvest coding prompts from Ogun's DPO pairs and failure logs into a TRL GRPO JSONL dataset."""
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    out = root / out_name
    seen: set[str] = set()
    rows: list[dict[str, str]] = []
    for src in (root / "dpo_pairs.jsonl", root / "dpo.jsonl", root / "sft.jsonl"):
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
                    user_msgs = [m.get("content", "") for m in rec["messages"] if isinstance(m, dict) and m.get("role") == "user"]
                    prompt = str(user_msgs[-1]).strip() if user_msgs else ""
                if prompt and prompt not in seen:
                    seen.add(prompt)
                    rows.append({"prompt": prompt, "task": prompt[:240]})
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return out


def plan(cfg: TrainConfig) -> dict:
    data = Path(cfg.data_dir)
    steps = ["load 4-bit base", "attach LoRA", "SFT", "gc + empty_cache", "DPO"]
    if cfg.use_grpo:
        steps += ["gc + empty_cache", "GRPO (RLVR verifiable reward)"]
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


def train(cfg: TrainConfig) -> Path:  # pragma: no cover - needs a CUDA GPU
    apply_safe_env()
    from unsloth import FastLanguageModel, PatchDPOTrainer  # noqa: I001  (must import before trl)
    from datasets import load_dataset
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    from ogun.coding.prompts import SYSTEM_PROMPT

    data, out = Path(cfg.data_dir), Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    model, tokenizer = FastLanguageModel.from_pretrained(
        cfg.base_model, max_seq_length=cfg.max_seq_length, load_in_4bit=True, dtype=None)
    model = FastLanguageModel.get_peft_model(
        model, r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=cfg.seed)

    sft_ds = load_dataset("json", data_files=str(data / "sft.jsonl"), split="train")
    sft_ds = sft_ds.map(lambda ex: {"text": tokenizer.apply_chat_template(ex["messages"], tokenize=False)})
    SFTTrainer(
        model=model, tokenizer=tokenizer, train_dataset=sft_ds,
        args=SFTConfig(output_dir=str(out / "sft"), dataset_text_field="text",
                       max_seq_length=cfg.max_seq_length,
                       per_device_train_batch_size=cfg.per_device_train_batch_size,
                       gradient_accumulation_steps=cfg.gradient_accumulation_steps,
                       num_train_epochs=cfg.sft_epochs, learning_rate=cfg.sft_lr,
                       logging_steps=10, save_strategy="no", seed=cfg.seed, report_to="none"),
    ).train()
    free_memory()

    dpo_path = data / "dpo.jsonl"
    if dpo_path.exists() and dpo_path.stat().st_size > 0:
        PatchDPOTrainer()

        def fmt(ex: dict) -> dict:
            msgs = [{"role": "system", "content": ex.get("system") or SYSTEM_PROMPT},
                    {"role": "user", "content": ex["prompt"]}]
            return {"prompt": tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True),
                    "chosen": ex["chosen"], "rejected": ex["rejected"]}

        dpo_ds = load_dataset("json", data_files=str(dpo_path), split="train").map(fmt)
        DPOTrainer(
            model=model, ref_model=None, tokenizer=tokenizer, train_dataset=dpo_ds,
            args=DPOConfig(output_dir=str(out / "dpo"), beta=cfg.dpo_beta,
                           per_device_train_batch_size=cfg.per_device_train_batch_size,
                           gradient_accumulation_steps=cfg.gradient_accumulation_steps,
                           num_train_epochs=cfg.dpo_epochs, learning_rate=cfg.dpo_lr,
                           max_length=cfg.max_seq_length, logging_steps=10, save_strategy="no",
                           seed=cfg.seed, report_to="none"),
        ).train()
        free_memory()

    grpo_path = data / "grpo.jsonl"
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
    ap = argparse.ArgumentParser(description="QLoRA SFT + DPO and GGUF export for Ogun.")
    ap.add_argument("--dry-run", action="store_true", help="print the plan; load nothing")
    ap.add_argument("--base-model")
    ap.add_argument("--data-dir")
    ap.add_argument("--out-dir")
    args = ap.parse_args(argv)
    cfg = TrainConfig()
    for k in ("base_model", "data_dir", "out_dir"):
        if getattr(args, k):
            setattr(cfg, k, getattr(args, k))
    if args.dry_run:
        print(json.dumps(plan(cfg), indent=2))
        return 0
    train(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
