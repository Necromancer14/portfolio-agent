# CONTEXT

Project state for Portfolio Agent. Spec: docs/BUILD_PLAN.md. Update at the end of each module.

## Status
- Module 0 in progress. Step 1 (repo layout, README, CONTEXT) done.

## Decisions
- Branch is `main` (already renamed).
- No Makefile in Module 0. Decide at Module 1 step 10 (`make index` / `make eval`).

## File map
Layout follows "Repository layout" in docs/BUILD_PLAN.md (Architecture). Folders hold `.gitkeep` until code lands.

## Commands
Filled in at the end of Module 0 (test, lint, typecheck, run, make index, make eval).

## Open items
- **Labelled eval data, due before Module 10.** Maaz to supply, in this order:
  1. 25 factual questions with expected answers
  2. 40 retrieval questions labelled with the expected source chunks
  3. 10 job descriptions
