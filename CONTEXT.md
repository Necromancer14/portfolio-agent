# CONTEXT

Project state for Portfolio Agent. Spec: docs/BUILD_PLAN.md. Update at the end of each module.

## Status
- **Module 0 done** (T0.1 to T0.8 pass; T0.7 checked by Maaz on the deployed UI, which showed backend version `4d5d0ee`).
- **Module 1 in progress: steps 1 to 7 done**, committed on `main` locally (not pushed, so CI has not run these tests yet). T1.1 to T1.8 and T1.10 pass; T1.5 runs when `BLOCKLIST` is set (it was run locally and passed). **Waiting on Maaz:** label the chunks in `backend/content/chunks_to_label.tsv` (55 chunks; gitignored) with the 40 retrieval questions. Then steps 8 (tune threshold, write T1.9 as an `eval` test), 9 (rerank decision) and 10 (wire `make index` freshness into CI) follow.

## Deployment
- UI (Vercel): https://portfolio-agent-wheat.vercel.app
- Backend (Render): https://portfolio-agent-api-dqgh.onrender.com
- **Render** (Python web service, free tier): root directory `backend`; build `pip install .`; start `uvicorn app.main:app --host 0.0.0.0 --port $PORT`; env `PYTHON_VERSION=3.12.10`; auto-deploy after CI passes; build filter `backend/**`. Free tier sleeps after 15 min idle (first request about a minute) and has no persistent disk, so the local SQLite budget resets on restart (Neon in Module 11).
- **Vercel** (Hobby): root directory `frontend`, framework Next.js. `NEXT_PUBLIC_API_URL` is inlined at build time, so redeploy after changing it.
- **Env var names** (names only, values live in the dashboards):
  - Render: `PYTHON_VERSION`, `GEMINI_API_KEY`, `GEMINI_MODEL`, `DAILY_TOKEN_BUDGET`, `ALLOWED_ORIGINS` (must equal the Vercel origin, no trailing slash). `RENDER_GIT_COMMIT` is set by Render itself. Any other variable Maaz added in the dashboard is not recorded here.
  - Vercel: `NEXT_PUBLIC_API_URL` (public, the Render URL).
- New backend keys in later modules (Groq, LangSmith, GitHub, Telegram, Resend, Neon) must be added on Render when their module lands. Module 2 also needs `GEMINI_EMBED_MODEL` on Render.

## Decisions
- Branch is `main` (already renamed).
- Budget: cap is on tokens (in+out); a call that would exceed it raises `BudgetExceeded` and records nothing. Day = UTC date, clock injected. Cost is passed in, no prices in code. `DATABASE_URL` defaults to local SQLite.
- Fake model reports usage via `AIMessage.usage_metadata`. `bind_tools` and streaming on the fake: add in Module 3.
- CORS: `create_app()` in `main.py` adds `CORSMiddleware` (GET, POST, Content-Type) from `ALLOWED_ORIGINS` (comma-separated, default `http://localhost:3000`), read by a separate `CorsSettings` so it works before startup validation. T9.8 stays in Module 9.
- Version in `/health`: `GIT_SHA`, else `RENDER_GIT_COMMIT` cut to 7 chars, else `git rev-parse --short HEAD`, else `dev`.
- CI actions: checkout@v4 (Node 24 major not verified), setup-python@v6, setup-node@v5.
- Makefile (repo root) has thin `index` and `eval` targets that call `python -m`. `PY` defaults to the Windows venv path; override on Linux (`make PY=python index`). On Windows Maaz runs the `python -m` commands directly.

### Module 1 decisions (retrieval)
- **Sources** (`backend/content/sources.toml`, each repo pinned to a full commit sha; fetched from raw.githubusercontent.com with httpx, no token): portfolio (`index.html`, `README.md`, 7 `projects/*/README.md`), invoice-desk (`README.md`, `docs/CASE_STUDY.md`), feedback-agent (`README.md`, `docs/architecture.md`, `results/RESULTS.md`), plus `backend/content/extra.md` (facts written by Maaz only; currently headings only, so it adds no chunk). To update a source: new sha from `git ls-remote`, edit the toml, run the indexer.
- `index.html` is converted to markdown with the standard library. The Patterns section is filled by script, so its data (`var D=[...]`) is read from the JSON in the page. Chunk urls point to the live page (`page_urls` in sources.toml), markdown to the GitHub blob at the pinned sha.
- **Chunking** (`chunk.py`): split at H1 to H3 headings; tables and code fences stay whole; chunk ids look like `invoice-desk-readme-md-07` (source, file, running number: stable for a given pin, so labels stay valid until a source is re-pinned). Target 300 to 600 tokens, 50-token overlap on mid-section splits. Small sections merge forward, so a merged chunk's `section_path` is its first section. A short chunk is filled by splitting the next block. Chunks of headings only are not emitted. The only chunks under 300 tokens are final chunks of a document.
- **Token counts are approximate: chars / 4**, no tokenizer dependency.
- **Blocklist**: see the plan change above. Terms come from `BLOCKLIST` (env or `backend/.env`, comma-separated), never committed, referred to by number only in any output. CI reads the GitHub secret `BLOCKLIST` (added). Public email in the content is kept on purpose.
- **Embeddings**: `google-genai==3.8.0` (runtime dependency, as is `httpx`). Model from `GEMINI_EMBED_MODEL` (`gemini-embedding-001`, set in `backend/.env`; required only by `IndexSettings` for indexing, not for app startup). Chunks use task type `RETRIEVAL_DOCUMENT`, queries `RETRIEVAL_QUERY`; both use output dimension 768 (`EMBED_DIM`). Model id and dimension are stored in the index `meta` table and checked on load (`VectorIndexMismatch`). The embedded text is `section_path` + blank line + chunk text. Rate limits (429) and 5xx are retried with backoff.
- **Cost**: chunk embeddings are built once, at indexing. Each uncached question costs one query-embedding call (needed for vector search); the Module 2 answer cache covers repeats.
- **Index** (`backend/content/index.sqlite`, committed; `.sqlite` is not covered by the `*.db` ignore rule, so no exception was needed): tables `chunks`, `chunks_fts` (FTS5, porter stemming, section_path and text), `vectors` (float32 blobs), `meta` (source commit and file list per source, `extra_sha256`, embedding model and dimension, chunk count, approximate tokens). Deploy uses the committed file as is. Freshness (`check_fresh`, T1.10) compares those values with `sources.toml` and `extra.md` by content, never by timestamp; the `extra.md` hash ignores CRLF vs LF.
- **Retrieval** (`fuse.py`): BM25 top 10 plus cosine top 10, reciprocal rank fusion with k = 60, top `max_chunks`; then the gate: if the best fused chunk's cosine to the question is under the threshold, return nothing. **The threshold 0.5 (`RELEVANCE_THRESHOLD`) is a placeholder.** One informal check with real embeddings (8 questions, not a tuning run): relevant questions scored 0.67 to 0.80, unrelated ones 0.48 to 0.53, so the tuned value will probably sit near 0.6. Decide in step 8 on the labelled set. BM25 field weights are untuned (equal).
- **Tests in CI**: the committed-index tests (`test_index_committed.py`) fail, not skip, when `CI` is set and the index or the `BLOCKLIST` secret is missing; on a laptop they skip with a message. T1.5 locally needs `BLOCKLIST` in the shell environment (tests run from a temp dir, so `.env` is not read).
- **Real index numbers**: 55 chunks, about 21,000 tokens (chars/4), about 0.6 MB.
- **Finding (step 9): cross-encoder reranker tried and rejected.** Model `cross-encoder/ms-marco-MiniLM-L6-v2` (Apache-2.0, revision `233902d25c44`), file `onnx/model_quint8_avx2.onnx` (23 MB), via `onnxruntime` + `tokenizers`, installed in the venv only and uninstalled afterwards (never in `pyproject.toml`). It reranked the union of BM25 top 10 and vector top 10 (11 to 19 candidates), single-threaded, on the 39 in-scope questions. Gates: recall at 4 >= 0.9 and >= vector alone; app peak memory < 350 MB; rerank < 300 ms per question. Results: recall at 4 was 0.795 (whole candidate list in one call) or 0.846 (one pair per call; padding changes the quantized scores), against 0.897 for vector alone and 0.872 for plan fusion. It fixed 2 fusion misses but broke up to 5, and still missed certifications and education. Peak memory: 1,877 MB in one call, 216 MB one pair at a time (app alone 77 MB). Latency: median about 6 s, p95 about 7.9 s per question on the laptop. Recall and latency gates failed, so no reranker. A likely cause: the model is trained on short web passages, and our chunks are long, mixed-topic sections.
- **Module 2 must**: add `GEMINI_EMBED_MODEL` to Render and to startup settings (the query embedding runs on Render), and open the index at `backend/content/index.sqlite` with `Retriever` (it loads all vectors once).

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
- `backend/app/retrieval/`: `ingest.py` (fetch at pinned sha, `build_index`, `check_fresh`, chunk export, CLI), `chunk.py` (html to markdown, chunking), `blocklist.py`, `bm25.py` (tables, FTS5 search), `vectors.py` (`GeminiEmbedder`, cosine, vector storage, `meta`), `fuse.py` (RRF, `Retriever`).
- `backend/content/`: `sources.toml`, `extra.md`, `index.sqlite` (committed), `chunks_to_label.tsv` (gitignored).
- `backend/app/config.py` also has `CorsSettings`, `BlocklistSettings`, `IndexSettings`, `load_index_settings()`.
- Module 1 tests in `backend/tests/unit/`: `test_ingest.py`, `test_chunk.py` (T1.1 to T1.3), `test_blocklist.py` (T1.4, T1.5 against the index), `test_bm25.py` (T1.6), `test_fuse.py` (T1.7, T1.8), `test_vectors.py`, `test_index_build.py` (T1.3 on a built index, T1.10, settings, export), `test_index_committed.py` (T1.2, T1.3, T1.5, T1.10 on the real index). `tests/fakes.py` has `FakeEmbedder`.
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

Indexing, from `backend/` (needs `GEMINI_API_KEY`, `GEMINI_EMBED_MODEL`, `BLOCKLIST` in `backend/.env`; makes real embedding calls):
- rebuild the index: `.venv/Scripts/python.exe -m app.retrieval.ingest` (then commit `content/index.sqlite`; `make index` is the same)
- chunk list to label: `.venv/Scripts/python.exe -m app.retrieval.ingest export`
- eval tests (real model calls, never in CI): `.venv/Scripts/python.exe -m pytest -m eval` (`make eval`). None exist yet; T1.9 is written after the labelled set arrives.

## Open items
- **Unexplained vitest failure (Module 0 step 6):** once, running the full frontend suite right after the T0.8 leak check, both test files failed with "no tests"; the error was not captured and two later runs passed. If it happens again, capture the full error output.
- **Module 11 (Neon):** `Budget.charge()` has a race on the first insert of a new UTC day: two processes can both insert the day row and one fails on the primary key. Left as is for Module 0. Add a retry or an upsert when moving to Neon Postgres.
- **Module 1 steps 8 to 10 wait for labels.** Maaz labels `backend/content/chunks_to_label.tsv` (ids stay valid until a source is re-pinned or the chunker changes; re-export after any such change). Eval and manual tests for Maaz: T1.9 (recall at 4 on the 40 questions, fusion at least as good as the better single index) is an `eval` test not yet written. No manual tests in this module.
- **Labelled eval data, due before Module 10.** Maaz to supply, in this order:
  1. 25 factual questions with expected answers
  2. 40 retrieval questions labelled with the expected source chunks
  3. 10 job descriptions
