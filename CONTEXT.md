# CONTEXT

Project state for Portfolio Agent. Spec: docs/BUILD_PLAN.md. Update at the end of each module.

## Status
- **Module 0 done** (T0.1 to T0.8 pass; T0.7 checked by Maaz on the deployed UI, which showed backend version `4d5d0ee`). Next module: 1.

## Deployment
- UI (Vercel): https://portfolio-agent-wheat.vercel.app
- Backend (Render): https://portfolio-agent-api-dqgh.onrender.com
- **Render** (Python web service, free tier): root directory `backend`; build `pip install .`; start `uvicorn app.main:app --host 0.0.0.0 --port $PORT`; env `PYTHON_VERSION=3.12.10`; auto-deploy after CI passes; build filter `backend/**`. Free tier sleeps after 15 min idle (first request about a minute) and has no persistent disk, so the local SQLite budget resets on restart (Neon in Module 11).
- **Vercel** (Hobby): root directory `frontend`, framework Next.js. `NEXT_PUBLIC_API_URL` is inlined at build time, so redeploy after changing it.
- **Env var names** (names only, values live in the dashboards):
  - Render: `PYTHON_VERSION`, `GEMINI_API_KEY`, `GEMINI_MODEL`, `DAILY_TOKEN_BUDGET`, `ALLOWED_ORIGINS` (must equal the Vercel origin, no trailing slash). `RENDER_GIT_COMMIT` is set by Render itself. Any other variable Maaz added in the dashboard is not recorded here.
  - Vercel: `NEXT_PUBLIC_API_URL` (public, the Render URL).
- New backend keys in later modules (Groq, LangSmith, GitHub, Telegram, Resend, Neon) must be added on Render when their module lands.

## Decisions
- Branch is `main` (already renamed).
- Budget: cap is on tokens (in+out); a call that would exceed it raises `BudgetExceeded` and records nothing. Day = UTC date, clock injected. Cost is passed in, no prices in code. `DATABASE_URL` defaults to local SQLite.
- Fake model reports usage via `AIMessage.usage_metadata`. `bind_tools` and streaming on the fake: add in Module 3.
- CORS: `create_app()` in `main.py` adds `CORSMiddleware` (GET, POST, Content-Type) from `ALLOWED_ORIGINS` (comma-separated, default `http://localhost:3000`), read by a separate `CorsSettings` so it works before startup validation. T9.8 stays in Module 9.
- Version in `/health`: `GIT_SHA`, else `RENDER_GIT_COMMIT` cut to 7 chars, else `git rev-parse --short HEAD`, else `dev`.
- CI actions: checkout@v4 (Node 24 major not verified), setup-python@v6, setup-node@v5.
- No Makefile in Module 0. Decide at Module 1 step 10 (`make index` / `make eval`).

- **Plan change (Module 1, blocklist):** the blocklist removes only the sentence containing a blocked term, applied to the markdown before chunking (`Blocklist.scrub`). A table row, list item, code line, or a sentence that cannot be isolated (no end punctuation) loses the whole line. A term in a heading, `section_path`, path or url drops the whole chunk (`Blocklist.filter`, kept as the safety net, which is what T1.5 relies on). Matching is whole-word, case-insensitive, with optional plural or possessive (`s`, `'s`), and multi-word terms match across whitespace. Terms are referred to by number only, never printed. T1.4 is now: blocked sentence removed, rest kept, no fragment of the term survives. T1.5 is unchanged.

## File map
Layout follows "Repository layout" in docs/BUILD_PLAN.md (Architecture). Folders hold `.gitkeep` until code lands.
- `backend/pyproject.toml` deps (pinned), ruff, mypy, pytest config. Venv: `backend/.venv` (Python 3.12).
- `backend/app/main.py` FastAPI app, `/health`, lifespan loads settings.
- `backend/app/config.py` `Settings`, `load_settings()`, `CorsSettings`.
- `backend/app/budget.py` `Budget.charge()`, `BudgetExceeded`, `Usage` table (SQLAlchemy).
- `backend/tests/fakes.py` `FakeChatModel`, `FakeReply`.
- `backend/tests/conftest.py` dummy env, runs tests in an empty temp dir.
- `backend/.env.example` setting names, no values.
- `backend/tests/unit/` `test_health.py` (T0.1), `test_config.py` (T0.2), `test_budget.py` (T0.3, T0.4), `test_fake_model.py` (T0.5), `test_cors.py`, `test_version.py`.
- `frontend/components/Health.tsx` fetches `/health`, shows the version (T0.6 in `frontend/tests/health.test.tsx`).
- `frontend/tests/bundle.test.ts` builds the UI and scans `.next` for key names and key-shaped strings (T0.8).
- `frontend/app/` `layout.tsx`, `page.tsx`. `frontend/.env.example` has `NEXT_PUBLIC_API_URL`.
- `.github/workflows/ci.yml` backend job (ruff, mypy, pytest) and frontend job (npm ci, lint, typecheck, test, test:bundle).

## Commands
Backend, from `backend/` (venv `backend/.venv`, Python 3.12; first time: `py -3.12 -m venv .venv` then `.venv/Scripts/python.exe -m pip install -e ".[dev]"`):
- test: `.venv/Scripts/python.exe -m pytest -m "not eval"`
- lint: `.venv/Scripts/python.exe -m ruff check .`
- typecheck: `.venv/Scripts/python.exe -m mypy`
- run: `.venv/Scripts/python.exe -m uvicorn app.main:app --reload` (needs `backend/.env` with the required keys, see `.env.example`)

Frontend, from `frontend/` (first time: `npm ci`):
- test: `npm test` (fast); `npm run test:bundle` (T0.8, runs `next build`, about 40 s)
- lint: `npm run lint`
- typecheck: `npm run typecheck`
- run: `npm run dev` (copy `.env.example` to `.env.local`)

`make index` and `make eval`: not defined yet. Decide at Module 1 step 10.

## Open items
- **Unexplained vitest failure (Module 0 step 6):** once, running the full frontend suite right after the T0.8 leak check, both test files failed with "no tests"; the error was not captured and two later runs passed. If it happens again, capture the full error output.
- **Module 11 (Neon):** `Budget.charge()` has a race on the first insert of a new UTC day: two processes can both insert the day row and one fails on the primary key. Left as is for Module 0. Add a retry or an upsert when moving to Neon Postgres.
- **Labelled eval data, due before Module 10.** Maaz to supply, in this order:
  1. 25 factual questions with expected answers
  2. 40 retrieval questions labelled with the expected source chunks
  3. 10 job descriptions
