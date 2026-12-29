# Handoff: Ogun compared with Opus 5.5 and Fable 5.2 (2026-12-21)

The goal was for Ogun to code and chat better than Opus 5.5 and Fable 5.2 on vague prompts, changing only this folder
and staying fully local. **That goal is not met.** Ogun improved a lot on its own baseline but still trails both.

## Results

Model: `qwen3.6:35b-a3b-coding`.

Chat, blind scores by three Claude judges (Claude judging Claude may favour Opus and Fable):

| Prompts | Ogun before | Ogun after | Opus | Fable |
|---|---|---|---|---|
| 8 tuning prompts (version 7) | 4.19 | 6.58 | 7.21 | 8.23 |
| All 16 prompts, before changes | 4.52 | not judged | 7.46 | 8.27 |

Coding, hidden tests: Opus and Fable each solved 7 of 7 tasks (43/43 tests) in 13-47 s per task.

Ogun version 14, one run of every task: **4 of 7 solved, 40/43 tests**.

| Task | Kind | Hidden tests | Time |
|---|---|---|---|
| slow | tuning | 6/6 | 295 s |
| totals | tuning | 4/5 | 199 s |
| search | tuning | 6/6 | 200 s |
| crash | tuning | 10/10 | 890 s |
| clean | unseen | 5/6 | 2125 s |
| dates | unseen | 5/6 | 717 s |
| numbers | partly unseen | 4/4 | 461 s |
| todo | tuning | no tests; page not opened | 231 s |
| password | unseen | no tests; page not opened | 753 s |

- The coding baseline is incomplete: only "slow" was tried (5/6, stopped unfinished after about 37 minutes).
- "crash" scored 7-8/10 on versions 8 and 10-13, and "totals" 5/5 on versions 8 and 10. Results vary between runs, so
  one run of version 14 is weak evidence either way.
- "numbers" is only partly unseen: an earlier routing fix was made knowing its prompt.
- Times were measured while Roblox Studio, Unreal and other apps used the GPU (about 5-40 tokens/s instead of about
  48). Even on a quiet machine, version 10 needed 60-309 s where Opus and Fable needed 13-47 s.
- The 8 unseen chat prompts were answered in 25-121 s per reply. **They have not been judged.**

## Problems found in version 14, not fixed

1. **The review undoes correct fixes.** In "totals" and "dates" the first edit was right. The second look then reported
   the planned change as a defect (for example, 10% off at exactly 100), and the repair reverted it. In "dates" it also
   rewrote the docstring to match. Start here: drop review findings that contradict a planned FIX line, and never let
   a repair change a docstring that served as the specification. Code: `_second_look` in `ogun/coding/loop.py`,
   `SECOND_LOOK_SYSTEM` in `ogun/coding/prompts.py`.
   **Fixed after version 14, not yet re-run on the benchmark:** `_reverts_planned` drops a finding on a planned
   function that asks for the original result back; `keep_docstrings` puts back rewritten docstrings after a repair
   on an inspected short request (skipped when the request mentions docs or comments); both prompts say the same.
   Tests: `tests/test_review_keeps_planned_fixes.py`, built from v14's real "totals" and "dates" findings.
   Re-run as v15 (one run each): totals 5/5 (1992 s), dates 6/6 (400 s), up from 4/5 and 5/6. In "dates" the guard
   dropped one `days_left` finding that would have reverted the fix. Results in `bench\runs\v15`, log `bench\v15.log`.
2. **"Clean this up" changed behaviour.** It sorted the results, skipped incomplete users, raised an error for odd
   values and returned `[]` instead of `None`. The inspection's list of fixes should not apply to a cleanup.
   **Fixed in 9d2833f, not yet run on the benchmark:** cleanup requests get a KEEP/TIDY inspection with no FIX lines,
   their own guidance, and a review where every changed side-by-side case is a defect. Tests:
   `tests/test_cleanup_keeps_behaviour.py`. Three "clean" runs on 2026-12-21 never reached the code: Ollama could not
   load the model. Loads took 11-76 s in the morning, 233 s at 14:52, and failed from 15:02 on, even with
   OLLAMA_LOAD_TIMEOUT=20m. Free RAM had fallen to about 16 GB, with ComfyUI (started by KeyFrame OS) holding about
   27 GB; the model needs about 12 GB of system RAM on top of the GPU.
3. **The password manager stores passwords as plain text** in the browser. Its report says so, but it should encrypt
   them or refuse. Do not use that page for real passwords.

## What changed

See README.md for behaviour. Main places:

- `ogun/chat/`: new system prompt with examples, self-edit pass, calculator savings and loan functions, thinking limits.
- `ogun/coding/loop.py`, `prompts.py`: short requests are inspected first, reviewed afterwards and end with a report.
- `ogun/coding/side_by_side.py` (new): runs old and new code on the same inputs, including damaged files. It works on
  copies in a temporary folder but is not a sandbox.
- `ogun/core/edits.py`: a sentence above an edit block is no longer taken as a file name.
- `ogun/core/llm_client.py`: thinking and reply length limits, model warm-up. The desktop apps load the 22 GB model at
  launch.

## State

- Nothing is committed. The folder already held a lot of uncommitted work before this started, and the two are mixed.
- Full test suite on version 14: 421 passed, 1 skipped; lint and layer checks clean. `tests/test_milestone_loop.py` takes
  over 100 s on a busy machine.
- The working copy is version 14 plus this file.

## Not done

- No blind judging of version 14's chat answers, or of any version's code quality.
- Chat was changed slightly after version 7 (length and wording rules) and has not been judged since.
- Known chat weaknesses: thin or generic answers, assuming one cause too early, odd claims now and then.
- The version 14 to-do and password pages were not opened in a browser. Version 8's to-do page was: adding, ticking and
  unticking worked.
- Generated pages are parsed but never opened in a browser by Ogun.

## Files outside this folder

Benchmark, results and snapshots are in the session's temporary folder, which a cleanup can delete:
`C:\Users\Shane Becker\AppData\Local\Temp\claude\s\686656232464\scratchpad`

- `bench\run.py`, `bench\judge.py`: run and judge. `bench\runs\<version>`: answers. `bench\v14.log`: last run.
- `ogun_base`, `uncommitted_before.patch`: this folder as it was before these changes.
- `ogun_v14`: the version tested last.
