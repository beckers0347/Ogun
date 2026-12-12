# Ogun

A local, coding-only assistant on the Qwen coder model family. It runs on anything from an
8 GB CPU-only laptop to a GPU workstation, with no required third-party Python packages.

## Layout

```
ogun/
  core/       model tiering, hardware probe, LLM transport, workspace primitives, shared types,
              MCP client, plugin and skill registries, layer boundary check
  coding/     coding engine (imports only ogun.core)
    training/ dataset ingest -> curation -> QLoRA SFT + DPO -> GGUF + Modelfile
  ui/         desktop app (tkinter); controller.py holds the testable, tkinter-free logic
  cli.py      entry point (a future ogun/chat package plugs in as another --mode)
plugins/      drop-in Python tool plugins (see plugins/README.md)
skills/       markdown skills (SKILL.md)
tests/        fast CPU tests, LLM mocked
```

Layers form a one-way graph, enforced by `python -m ogun.core.boundary_check` and the tests:

```
core  ->  reasoning  ->  coding  ->  ui / cli
```

`core` imports no other ogun layer; `reasoning` imports `core`; `coding` imports `core` and
`reasoning`; `ui` and `cli` may use all three. A future `chat` sits beside `coding` and may not
import it. Any new layer must be registered in `ogun/core/boundary_check.py`.

## Reasoning layer (`ogun/reasoning/`)

Planning and review logic, importing only `ogun.core`. Not yet wired into the coding loop or the app.

| Module | Does |
|---|---|
| `interpreter.py` | `GoalInterpreter`: request -> `ProjectSpecification` (complexity, subsystems in dependency order, small milestones sized to the context window, integration checks). Placeholder deliverables are removed; a deterministic decomposition is used when the model's JSON is unusable. |
| `researcher.py` | `TechnicalResearcher`: probes Python, installed packages, tools and the repo; picks an installed library, stdlib module or zero-dependency fallback for every subsystem. Lists MCP servers, plugins and skills without starting them. |
| `planner.py` | `ExecutionPlanner`: task or milestone -> `ExecutionPlan` (target files, caller impacts, edge cases, extensions, verification steps). |
| `evaluator.py` | `CandidateEvaluator`: deterministic Best-of-N scoring (syntax, lint, tests, plan); N is 1 on tier 1/2 and 2 on tier 3. |
| `critic.py` | `DiffCritic`: read-only review that blocks TODO stubs, empty or `NotImplementedError` functions and unrequested deletions. |
| `self_evolve.py` | `SelfEvolutionEngine`: proposes one SEARCH/REPLACE improvement to `ogun/reasoning/`, `skills/` or `plugins/` from failure logs. Applying it requires `user_approved=True`; it then runs pytest, ruff and the boundary check and rolls back on any failure. Attempts are logged to `.ogun/evolution_log.jsonl`. |

## Extensions: MCP servers, plugins, skills

All three load lazily, and none of them adds text to the static system prompt.

- **MCP** (`ogun/core/mcp.py`): servers are listed in `ogun.mcp.json` (`mcpServers`, same
  shape as other MCP hosts). stdio, Streamable HTTP and legacy SSE servers are supported. Reading
  the config starts nothing; a server is launched or connected the first time one of its tools
  is listed or called, and `MCPRegistry.shutdown_all()` stops them.
- **Plugins** (`ogun/core/plugins.py`): `plugins/<name>/plugin.json` + `plugin.py` with
  `@ogun_tool` functions. Manifests are read at startup; code is imported on first use. See
  [plugins/README.md](plugins/README.md).
- **Skills** (`ogun/core/skills.py`): `skills/<name>/SKILL.md` with `name`, `description`,
  `triggers`, `allowed_tools` frontmatter. Only the frontmatter is read at startup; the body and
  extra files load on `/skill <name>` or when the triggers match a task. Starter skill:
  `skills/refactor-safe`.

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
