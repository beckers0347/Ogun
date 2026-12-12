---
name: refactor-safe
description: Restructure code without changing behavior, with tests and callers checked before and after.
triggers: [refactor, restructure, extract, rename, "clean up", "split up", deduplicate, consolidate]
allowed_tools: [repo_map, patcher, run_tests, ruff]
---

# Refactor without changing behavior

Goal: the code is easier to work with afterwards, and nothing observable changed.

1. **Pin current behavior first.** Find the tests that cover the code. If none exist,
   add a small characterization test in a separate SEARCH/REPLACE block that asserts
   what the code does today, including odd results. Do not "fix" anything while refactoring.
2. **Find every caller.** Use the callers and impacts list in the context. Every public
   name you rename, move or re-sign must be updated at each call site in the same change,
   or kept as a thin alias that forwards to the new name.
3. **Move in small steps.** Prefer extract-function, rename and move over rewrites. Keep
   signatures, return types, exceptions raised, side effects and ordering identical.
4. **Keep the public surface.** Module-level names others import (`__all__`, re-exports)
   stay importable from their old location.
5. **Verify.** The same tests must pass before and after with no edits to their
   assertions (only new tests may be added). Syntax and ruff must be clean.

Stop and say so if the requested change cannot be done without changing behavior.
See `checklist.md` for the review checklist.
