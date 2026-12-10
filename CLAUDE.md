# Portfolio Agent

Spec: docs/BUILD_PLAN.md. State: CONTEXT.md. Read CONTEXT.md, then only "Engineering rules" and the current module's section of the plan (find it with grep "## Module N"). Never read the whole plan or whole repo.
If CONTEXT.md doesn't exist, create it in Module 0.
Order of work: 0, 1, 2, 3, 8 (steps 1-3, 5-7), 9, 4, 5, 6, 7, 8b (step 4), 10, 11, 12.

## Rules
- One module at a time. Do not touch code for other modules.
- Test-first: write the module's T-tests from its table, run them and show them failing, then write the smallest code that passes, then run the full suite.
- A module is done only when all its T-tests pass, plus ruff, mypy, eslint, tsc. Eval and Manual tests: mark them (pytest marker `eval`) and list them for Maaz; do not run real model calls in CI.
- Never invent tool names, endpoints, library APIs, config keys or facts about Maaz. If unsure, check the installed package source or docs, or ask.
- Follow the plan as written. Ask before any structural change, new dependency, new service or new file outside the plan's layout.
- Free tiers only. Never add a paid service.
- Secrets only in .env (gitignored) and the platform dashboards. Keep .env.example with key names, no values. Never log or trace secrets.
- Work one step at a time and stop after each step with: what changed, test results, next step.
- End of module: update CONTEXT.md (decisions, file map, commands), then stop.
- Read files with the Read/Grep/Glob tools, not cat/ls/grep. Shell commands: one per call, run from backend/, no cd chains or pipes, starting with .venv/Scripts/python.exe -m for pytest, ruff, mypy, pip.
- If a change adds or makes required any env var, say so in the step summary with the exact name and whether Render or Vercel needs it before the push.

## Commands
Details in CONTEXT.md. Backend from `backend/` with `.venv/Scripts/python.exe -m ...`; frontend from `frontend/`.
- test: `python -m pytest -m "not eval"` (backend); `npm test` and `npm run test:bundle` (frontend)
- lint: `python -m ruff check .` (backend); `npm run lint` (frontend)
- typecheck: `python -m mypy` (backend); `npm run typecheck` (frontend)
- run: `python -m uvicorn app.main:app --reload` (backend, needs `backend/.env`); `npm run dev` (frontend)
- make index, make eval: not defined yet (Module 1 step 10)
