# Ogun

A local, coding-only assistant on the Qwen coder model family. It runs on anything from an
8 GB CPU-only laptop to a GPU workstation, with no required third-party Python packages.

## Layout

```
ogun/
  core/       model tiering, hardware probe, LLM transport, workspace primitives, shared types
  coding/     coding engine (imports only ogun.core)
    training/ dataset ingest -> curation -> QLoRA SFT + DPO -> GGUF + Modelfile
  ui/         desktop app (tkinter); controller.py holds the testable, tkinter-free logic
  cli.py      entry point (a future ogun/chat package plugs in as another --mode)
tests/        fast CPU tests, LLM mocked
```

Layer rules (enforced by `python -m ogun.coding.boundary_check` and the tests):
`core` imports no other ogun layer; `coding` imports only `core`; `ui` may use `core` and
`coding`; a future `chat` must not import `coding` or `ui`.

## Hardware tiers

| Tier | Machine | Model candidates (first installed wins) | num_ctx |
|---|---|---|---|
| 1 | under 16 GB RAM, no 6 GB GPU | qwen3-coder:3b, qwen2.5-coder:3b | 4096 |
| 2 | 16–24 GB RAM or 6–8 GB VRAM | qwen3-coder:7b, qwen2.5-coder:7b | 8192 |
| 3 | 32 GB+ RAM or 12 GB+ VRAM | qwen3-coder:30b-a3b, qwen3-coder:14b, qwen3-coder:30b, qwen2.5-coder:14b | 16384 |

`num_thread` is capped at physical cores. For a smaller, cache-friendly KV cache, start the
Ollama server with `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0`.

## Desktop app

Double-click `Launch_Ogun.bat` (or run `python -m ogun.ui`, or `python -m ogun.cli --gui`).

- Pick the project folder, choose an installed model (the hardware tier picks a default), and
  optionally set a verify command such as `python -m pytest -q`.
- Type a task and press Enter (Shift+Enter for a new line). The left pane streams the model's
  reply; the right pane shows files read, the diffs applied, and syntax / ruff / test results for
  each attempt and repair turn.
- Stop cancels between steps or mid-reply and rolls changes back. The window never blocks: all
  work runs on a background thread.

## Use

```
python -m ogun.cli --profile
python -m ogun.cli --repo path/to/project "make parse_args accept --verbose" --test "python -m pytest -q"
python -m ogun.cli --repo path/to/project            # interactive
```

Each task runs Read -> Plan -> Patch -> Verify. Edits are exact SEARCH/REPLACE blocks applied
all-or-nothing. Verification is `ast.parse`, then `ruff` (if installed), then your test command.
A failure starts a fresh two-message repair turn with line-numbered code and the exact error, at
temperature 0.2 -> 0.3 -> 0.45. If every attempt fails, all changes are rolled back (`--keep-failed` to keep them).

Environment overrides: `OGUN_MODEL`, `OGUN_NUM_CTX`, `OGUN_BACKEND=openai`, `OGUN_OLLAMA_URL`, `OGUN_OPENAI_URL`.

## Training

```
pip install datasets
python -m ogun.coding.training.ingest --limit 5        # check each source first
python -m ogun.coding.training.ingest
python -m ogun.coding.training.curate
python -m ogun.cli --train-dry-run
pip install unsloth trl
python -m ogun.coding.training.train_and_export
ollama create ogun-coder -f training/data/exports/ogun-coder/Modelfile
```

Sources (all ungated, no Hugging Face token needed):

| Dataset | Use |
|---|---|
| nvidia/OpenCodeInstruct | SFT, rows with average_test_score >= 0.9 |
| open-r1/codeforces | SFT, problem -> editorial (prose reasoning; ~60% of problems have one) |
| bigcode/self-oss-instruct-sc2-exec-filter-50k | SFT, execution-filtered instructions |
| NousResearch/hermes-function-calling-v1 (func_calling_singleturn) | SFT, tool calls |
| glaiveai/glaive-function-calling-v2 | SFT, tool calls (refusals dropped) |
| Vezora/Code-Preference-Pairs | DPO, working vs buggy code |

Refusal-style answers are dropped during curation. Local fail-to-pass pairs in
`training/data/dpo_pairs.jsonl` are merged into the DPO set. All data under `training/data/` is git-ignored.

## Tests

```
python -m pytest -q
```
