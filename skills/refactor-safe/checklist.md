# Refactor review checklist

- [ ] Same tests pass before and after; no assertion edited
- [ ] Every caller of a renamed or moved name updated, or an alias kept
- [ ] Public imports still work from the old module path
- [ ] Default argument values unchanged
- [ ] Exceptions: same types raised under the same conditions
- [ ] No new I/O, logging or global state
- [ ] Diff contains no unrelated formatting churn
