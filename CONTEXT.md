# CONTEXT

Project state for Portfolio Agent. Spec: docs/BUILD_PLAN.md. Update at the end of each module.

## Status
- Module 0 in progress. Steps 1-7 done; step 8 CORS code done, deploy (Render, Vercel, T0.7) pending, done by Maaz in dashboards.

## Decisions
- Branch is `main` (already renamed).
- Budget: cap is on tokens (in+out); a call that would exceed it raises `BudgetExceeded` and records nothing. Day = UTC date, clock injected. Cost is passed in, no prices in code. `DATABASE_URL` defaults to local SQLite.
- Fake model reports usage via `AIMessage.usage_metadata`. `bind_tools` and streaming on the fake: add in Module 3.
- CORS: `create_app()` in `main.py` adds `CORSMiddleware` (GET, POST, Content-Type) from `ALLOWED_ORIGINS` (comma-separated, default `http://localhost:3000`), read by a separate `CorsSettings` so it works before startup validation. T9.8 stays in Module 9.
- Version in `/health`: `GIT_SHA`, else `RENDER_GIT_COMMIT` cut to 7 chars, else `git rev-parse --short HEAD`, else `dev`.
- CI actions: checkout@v4 (Node 24 major not verified), setup-python@v6, setup-node@v5.
- No Makefile in Module 0. Decide at Module 1 step 10 (`make index` / `make eval`).

## File map
Layout follows "Repository layout" in docs/BUILD_PLAN.md (Architecture). Folders hold `.gitkeep` until code lands.
- `backend/pyproject.toml` deps (pinned), ruff, mypy, pytest config. Venv: `backend/.venv` (Python 3.12).
- `backend/app/main.py` FastAPI app, `/health`, lifespan loads settings.
- `backend/app/config.py` `Settings`, `load_settings()`, `CorsSettings`.
- `backend/app/budget.py` `Budget.charge()`, `BudgetExceeded`, `Usage` table (SQLAlchemy).
- `backend/tests/fakes.py` `FakeChatModel`, `FakeReply`.
- `backend/tests/conftest.py` dummy env, runs tests in an empty temp dir.
- `backend/.env.example` setting names, no values.

## Commands
Filled in at the end of Module 0 (test, lint, typecheck, run, make index, make eval).

## Open items
- **Unexplained vitest failure (Module 0 step 6):** once, running the full frontend suite right after the T0.8 leak check, both test files failed with "no tests"; the error was not captured and two later runs passed. If it happens again, capture the full error output.
- **Module 11 (Neon):** `Budget.charge()` has a race on the first insert of a new UTC day: two processes can both insert the day row and one fails on the primary key. Left as is for Module 0. Add a retry or an upsert when moving to Neon Postgres.
- **Labelled eval data, due before Module 10.** Maaz to supply, in this order:
  1. 25 factual questions with expected answers
  2. 40 retrieval questions labelled with the expected source chunks
  3. 10 job descriptions
