# Ogun

A local, coding-only assistant on the Qwen coder model family. It runs on anything from an
8 GB CPU-only laptop to a GPU workstation, with no required third-party Python packages.

## Layout

```
ogun/
  core/       model tiering, hardware probe, LLM transport, workspace primitives, shared types,
              MCP client, plugin and skill registries, layer boundary check
  reasoning/  goal interpreter, researcher, planner, evaluator, critic, self-evolution (imports core)
  coding/     repo map, extension bridge, milestone coding loop (imports core and reasoning)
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

With 32 GB+ RAM and `qwen3.6:35b-a3b-coding` installed, the desktop apps use that one model for chat and coding
(images still go to a vision model). It is split between GPU and CPU, and swapping it out for a smaller model costs
minutes when the models are on a hard disk. The apps load it in the background when they open. A trained `ogun-chat`
model takes over chat when installed.

`num_thread` is capped at physical cores. For a smaller, cache-friendly KV cache, start the
Ollama server with `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0`.

## Desktop app

Double-click `Launch_Ogun.bat` (or run `python -m ogun.ui`, or `python -m ogun.cli --gui`).

- Pick the project folder, choose an installed model (the hardware tier picks a default), and
  optionally set a verify command such as `python -m pytest -q`.
- Type a task and press Enter (Shift+Enter for a new line). Scope picks Auto, Quick edit or
  Build in milestones. The left pane streams the model's reply. The right pane has three tabs:
  - **Roadmap & Plan**: the milestone checklist (pending / active / verified / failed), the
    chosen stack, the current plan's files, steps and edge cases, repairs so far and the critic's
    verdict.
  - **Verification & Critic**: files read, diffs applied, syntax / ruff / test results for each
    attempt, repair turns and anything the critic blocked.
  - **Extensions**: configured MCP servers, plugins and skills with their status. Reload re-reads
    them; Use skill (or double-click) puts `/skill <name>` in front of your prompt.
- **Review Reasoning Upgrade** asks Ogun for one improvement to `ogun/reasoning/`, `skills/` or
  `plugins/` based on its failure logs, and shows the target, rationale and diff. Nothing changes
  unless you click **Approve & Apply**; Ogun then runs pytest, ruff and the boundary check and
  rolls back if any fails. Reject (or closing the dialog) changes nothing. Every decision is logged
  in `.ogun/evolution_log.jsonl`.
- Stop cancels between steps or mid-reply and rolls back the unfinished work (verified milestones
  are kept). The window never blocks: all work runs on background threads, and closing the window
  waits for a stop or an upgrade check to finish so nothing is left half-applied.

## Use

```
python -m ogun.cli --profile
python -m ogun.cli --repo path/to/project "make parse_args accept --verbose" --test "python -m pytest -q"
python -m ogun.cli --repo path/to/project            # interactive
python -m ogun.cli --list-mcp --list-plugins --list-skills
python -m ogun.cli --propose-upgrade                 # shows the diff, applies only if you answer y
```

Each task runs Interpret -> (Research) -> Plan -> Patch -> Verify -> Debug/Modify -> Critique:

- **Quick edits** (`--scope single`, or what `auto` picks for small tasks): plan, ask for exact
  SEARCH/REPLACE edits (applied all-or-nothing), verify with `ast.parse` + `compile`, `ruff` (if
  installed) and your test command. A failure starts a fresh two-message repair turn with
  line-numbered code and the exact error, at temperature 0.2 -> 0.3 -> 0.45. A passing change
  must also get past the diff critic (no `# TODO` stubs, empty functions or unrequested
  deletions). If every attempt fails, the changes are rolled back (`--keep-failed` keeps them).
- **Whole programs** (`--scope milestones`, or what `auto` picks for "build me a program that
  can A, B and C"): the interpreter splits the request into small milestones, the researcher
  picks the stack once, and each milestone is planned, written, tested (the test files it
  creates run with pytest), repaired and reviewed before the next starts. Later milestones see
  short summaries of earlier ones plus a ranked repo map, never the earlier transcripts. A final
  integration run executes every test the build created. If a milestone fails, it is rolled
  back and the verified ones are kept.
- **Short requests** ("it's slow, fix it", "make me a todo app"): with a reasoning model, Ogun treats the words
  as a symptom and first checks every function against its own docstring and usage text (the list of planned changes).
  After the checks pass, the model writes about ten trial inputs and `ogun/coding/side_by_side.py` runs the old and
  the new Python code on them, plus variations and, for command line tools, damaged input files (byte order mark, old
  encoding, empty, cut off, missing). A reviewer then judges only what really differs or still crashes. Trials run on
  copies in a temporary folder with time limits. That is not a sandbox: code that writes outside its folder still does,
  so code using network, processes or deletion never gets made-up input. An app with no language
  named becomes one self-contained `index.html`; its scripts are parsed with `node --check` when Node is installed,
  but the page is not opened in a browser.
- **Thinking limits**: on short requests a reply that is still hidden reasoning after a set length is asked for again
  without thinking, and direct replies have a maximum length, so one stuck reply cannot hold up a job for long.
- **Closing message**: a finished run ends with a short report: what was wrong or built, what was assumed and how it
  was checked.
- **Best-of-N**: tier 3 machines try 2 candidates per attempt and keep the best-scoring one
  (`--candidates N` overrides).
- **Prompt size**: every prompt is fitted to the model's context window (`num_ctx` from the
  hardware tier). File contents, tool output and summaries are cut head-and-tail with a marker.
- **Extensions**: skills apply on `/skill name` or when their triggers match; plugin and MCP
  tools are offered only when the plan selects them (or the task names `plugin:x` / `mcp:y`).
  The model calls them with `<tool_call>{...}</tool_call>`; results come back truncated in a
  fresh turn. `--no-extensions` turns this off.

### Repo map

`ogun/coding/repo_map.py` indexes Python (with `ast`) and C/C++, TypeScript/JavaScript, Rust,
C# and Lua. With `pip install tree-sitter-language-pack` and `python -m ogun.cli --fetch-grammars`
(a one-time download) those languages are parsed with tree-sitter; otherwise a regex extractor
is used, and any parse error falls back per file. Indexing never downloads anything. Files and
symbols are ranked by how many other files reference them, boosted by names in the task, and
shown to the model as signature outlines within a token budget (`build_ranked_context`).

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

## Ogun ChatBot (`ogun/chat/`)

Standalone conversational assistant built from scratch on `ogun/core` only (zero imports from `ogun/coding` or `ogun/reasoning`, verified by `python -m ogun.core.boundary_check` and `tests/test_chat.py`).

### Use

```
python -m ogun.chat                                    # interactive chat REPL
python -m ogun.chat "Compare Stoicism and Pragmatism"  # one-shot
python -m ogun.cli --mode chat --effort deep --style deep
python -m ogun.cli --mode chat --gui                   # desktop ChatBot app (or Launch_Ogun_Chat.bat)
```

Features:
- **Adaptive effort routing** (`auto` / `quick` / `standard` / `deep`): simple turns stream immediately; complex prompts use deep thinking (`<think>` separation), optional Best-of-N scoring (`--candidates N`), and editorial Critique -> Revise refinement.
- **Conversation memory**: token-budgeted context assembly with automatic rolling summarization, persistent JSON sessions (`/sessions`, `/load`, `/export`), and cross-session user memory (`/remember`, `/memory`, `/forget`).
- **Self-edit**: with a reasoning model, `standard` answers are drafted, edited once against a checklist and only then
  shown (`ChatConfig.review_efforts`; an empty tuple turns it off). Plain lookups skip it.
- **Checked figures**: money and percentage questions go through the calculator (including `savings`, `savings_table`
  and `loan_payment`); the self-edit is given any figure the calculator did not produce, to remove or replace it.
- **Safe built-in tools**: AST-based `calculator` (no `eval`), `datetime_now`, `read_document`, plus optional `ogun.core` plugins/MCP/skills.
- **Local DPO feedback loop**: `/retry` + `/good` or `/bad` (or 👍 / 👎 in the desktop app) saves preference pairs to `~/.ogun/chat/dpo_pairs.jsonl`.

### Chat Training (20 ungated open-source datasets)

```
pip install datasets
python -m ogun.chat.training.ingest --limit 5              # verify each source first
python -m ogun.chat.training.ingest --preset standard      # quick (~30k), standard (~220k), max (~630k+)
python -m ogun.chat.training.curate
python -m ogun.chat --train-dry-run
pip install unsloth trl
python -m ogun.chat.training.train_and_export
ollama create ogun-chat -f training/chat_data/exports/ogun-chat/Modelfile
```

Streams from 20 ungated Hugging Face datasets across **general multi-turn chat** (`ultrachat_200k`, `smoltalk`, `tulu-3-sft-mixture`, `OpenHermes-2.5`, `SlimOrca`, `Magpie-Pro-300K-Filtered`, `WizardLM_evol_instruct_V2_196k`, `Capybara`), **deep reasoning & math** (`OpenThoughts-114k`, `Bespoke-Stratos-17k`, `MetaMathQA`, `OpenMathInstruct-2`), **creative writing** (`writingprompts`), **tool calling** (`hermes-function-calling-v1`, `glaive-function-calling-v2`), and **DPO preference alignment** (`ultrafeedback_binarized`, `tulu-3-8b-preference-mixture`, `distilabel-capybara-dpo-7k-binarized`, `distilabel-intel-orca-dpo-pairs`, `Snorkel-Mistral-PairRM-DPO-Dataset`), followed by Unsloth 4-bit QLoRA **SFT -> DPO -> GRPO** and GGUF + Ollama `Modelfile` export.

## Tests

```
python -m pytest -q
```
