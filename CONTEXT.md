# CONTEXT

Project state for Portfolio Agent. Spec: docs/BUILD_PLAN.md. Update at the end of each module.

## Status
- **Module 0 done** (T0.1 to T0.8 pass; T0.7 checked by Maaz on the deployed UI, which showed backend version `4d5d0ee`).
- **Module 1 done** (steps 1 to 10; T1.1 to T1.8 and T1.10 pass in the unit suite, T1.9 passes as an `eval` test run locally with real embeddings). Committed on `main` locally, not pushed, so CI has not run the Module 1 tests yet. T1.5 runs when `BLOCKLIST` is set (run locally, passed).
- **Module 2 done.** T2.1 to T2.8 pass in the unit suite (187 passed, ruff and mypy clean). Eval run by Maaz: 6/6 pass (T2.9, T2.10, T2.11); Maaz checked the T2.11 report: 0 claims contradict a source. Traces visible in LangSmith. Next per CLAUDE.md order: 3.

## Deployment
- UI (Vercel): https://portfolio-agent-wheat.vercel.app
- Backend (Render): https://portfolio-agent-api-dqgh.onrender.com
- **Render** (Python web service, free tier): root directory `backend`; build `pip install .`; start `uvicorn app.main:app --host 0.0.0.0 --port $PORT`; env `PYTHON_VERSION=3.12.10`; auto-deploy after CI passes; build filter `backend/**`. Free tier sleeps after 15 min idle (first request about a minute) and has no persistent disk, so the local SQLite budget resets on restart (Neon in Module 11).
- **Vercel** (Hobby): root directory `frontend`, framework Next.js. `NEXT_PUBLIC_API_URL` is inlined at build time, so redeploy after changing it.
- **Env var names** (names only, values live in the dashboards):
  - Render: `PYTHON_VERSION`, `GEMINI_API_KEY`, `GEMINI_MODEL`, `GEMINI_EMBED_MODEL` (set by Maaz, Module 2; required at startup), `DAILY_TOKEN_BUDGET`, `ALLOWED_ORIGINS` (must equal the Vercel origin, no trailing slash). `RENDER_GIT_COMMIT` is set by Render itself. Any other variable Maaz added in the dashboard is not recorded here.
  - Vercel: `NEXT_PUBLIC_API_URL` (public, the Render URL).
- New backend keys in later modules (Groq, LangSmith, GitHub, Telegram, Resend, Neon) must be added on Render when their module lands. `LANGSMITH_*` are not needed on Render in Module 2 (tracing is for evals and manual checks).

## Decisions
- Branch is `main` (already renamed).
- Budget: cap is on tokens (in+out); a call that would exceed it raises `BudgetExceeded` and records nothing. Day = UTC date, clock injected. Cost is passed in, no prices in code. `DATABASE_URL` defaults to local SQLite.
- Fake model reports usage via `AIMessage.usage_metadata`. `bind_tools` and streaming on the fake: add in Module 3.
- CORS: `create_app()` in `main.py` adds `CORSMiddleware` (GET, POST, Content-Type) from `ALLOWED_ORIGINS` (comma-separated, default `http://localhost:3000`), read by a separate `CorsSettings` so it works before startup validation. T9.8 stays in Module 9.
- Version in `/health`: `GIT_SHA`, else `RENDER_GIT_COMMIT` cut to 7 chars, else `git rev-parse --short HEAD`, else `dev`.
- CI actions: checkout@v4 (Node 24 major not verified), setup-python@v6, setup-node@v5.
- Makefile (repo root) has thin `index` and `eval` targets that call `python -m`. `PY` defaults to the Windows venv path; override on Linux (`make PY=python index`). On Windows Maaz runs the `python -m` commands directly.

### Module 1 decisions (retrieval)
- **Sources** (`backend/content/sources.toml`, each repo pinned to a full commit sha; fetched from raw.githubusercontent.com with httpx, no token): portfolio (`index.html`, `README.md`, 7 `projects/*/README.md`), invoice-desk (`README.md`, `docs/CASE_STUDY.md`), feedback-agent (`README.md`, `docs/architecture.md`, `results/RESULTS.md`), plus `backend/content/extra.md` (facts written by Maaz only; now one chunk, `extra-extra-md-00`, Availability: 15 days' notice). Portfolio pinned at `23ddfd6` (job title "Consultant, AI Business Applications" everywhere). To update a source: new sha from `git ls-remote`, edit the toml, run the indexer.
- `index.html` is converted to markdown with the standard library. The Patterns section is filled by script, so its data (`var D=[...]`) is read from the JSON in the page. Chunk urls point to the live page (`page_urls` in sources.toml), markdown to the GitHub blob at the pinned sha.
- **Chunking** (`chunk.py`): split at H1 to H3 headings; tables and code fences stay whole; chunk ids look like `invoice-desk-readme-md-07` (source, file, running number: stable for a given pin, so labels stay valid until a source is re-pinned). Target 300 to 600 tokens, 50-token overlap on mid-section splits. Small sections merge forward, so a merged chunk's `section_path` is its first section. A short chunk is filled by splitting the next block. Chunks of headings only are not emitted. The only chunks under 300 tokens are final chunks of a document.
- **Token counts are approximate: chars / 4**, no tokenizer dependency.
- **Blocklist**: see the plan change above. Terms come from `BLOCKLIST` (env or `backend/.env`, comma-separated), never committed, referred to by number only in any output. CI reads the GitHub secret `BLOCKLIST` (added). Public email in the content is kept on purpose.
- **Embeddings**: `google-genai==3.8.0` (runtime dependency, as is `httpx`). Model from `GEMINI_EMBED_MODEL` (`gemini-embedding-001`, set in `backend/.env`; required only by `IndexSettings` for indexing, not for app startup). Chunks use task type `RETRIEVAL_DOCUMENT`, queries `RETRIEVAL_QUERY`; both use output dimension 768 (`EMBED_DIM`). Model id and dimension are stored in the index `meta` table and checked on load (`VectorIndexMismatch`). The embedded text is `section_path` + blank line + chunk text. Rate limits (429) and 5xx are retried with backoff.
- **Cost**: chunk embeddings are built once, at indexing. Each uncached question costs one query-embedding call (needed for vector search); the Module 2 answer cache covers repeats.
- **Index** (`backend/content/index.sqlite`, committed; `.sqlite` is not covered by the `*.db` ignore rule, so no exception was needed): tables `chunks`, `chunks_fts` (FTS5, porter stemming, section_path and text), `vectors` (float32 blobs), `meta` (source commit and file list per source, `extra_sha256`, embedding model and dimension, chunk count, approximate tokens). Deploy uses the committed file as is. Freshness (`check_fresh`, T1.10) compares those values with `sources.toml` and `extra.md` by content, never by timestamp; the `extra.md` hash ignores CRLF vs LF.
- **Retrieval** (`fuse.py`): BM25 top `BM25_DEPTH` (5) plus cosine top `POOL` (10), reciprocal rank fusion with k = 60, top `max_chunks` (4); then the gate: if the best fused chunk's cosine to the question is under `RELEVANCE_THRESHOLD`, return nothing. BM25 depth, threshold and max chunks are `Retriever` parameters with these module defaults (no env setting). BM25 field weights are untuned (equal).
- **Plan change (Module 1 step 8, BM25 depth):** the plan says top 10 from each index; BM25 now contributes its top 5. Reason: with 10, fusion (recall at 4 = 0.872 on the 39 main questions) was below vector alone (0.897), because a chunk ranked 1st by vectors but outside the BM25 top 10 loses to chunks found by both lists (e.g. "certifications" stems to match the certificate-of-insurance chunks). Depth 5 was picked on the main set, then checked on 10 held-out questions labelled and committed before measuring (`8729a6c`). Held-out: 10/10 for depth 5, depth 10 and vector alone (no difference there, so the held-out set shows no harm rather than a gain). All 49 in-scope questions: depth 5 = 47/49 = 0.959, depth 10 = 44/49 = 0.898, vector alone = 45/49 = 0.918. Adoption gates set by Maaz (held-out >= vector and >= plan fusion; combined >= 0.9) passed.
- **Threshold 0.55** (set in step 8 from all negatives, with depth 5): the 10 out-of-scope questions score at most 0.5475 ("Write me a poem about the sea"); the lowest in-scope question scores 0.5532 ("Would he come to an interview in another Saudi city?"). Margin: +0.0025 above the highest negative, 0.0032 below the lowest positive, so it is thin. The earlier pick 0.56 (from depth 10) would block that in-scope question under depth 5. Watch it in Module 2 (abstain decisions) and re-check whenever the index, labels or fusion change (rerun `pytest -m eval`). The two misses at depth 5 (answer not in top 4) are "How does he trace and monitor the invoice agent?" and "How does he make an agent's answers traceable?" (vague label).
- **Tests in CI**: the committed-index tests (`test_index_committed.py`) fail, not skip, when `CI` is set and the index or the `BLOCKLIST` secret is missing; on a laptop they skip with a message. T1.5 locally needs `BLOCKLIST` in the shell environment (tests run from a temp dir, so `.env` is not read).
- **Real index numbers**: 55 chunks, about 21,000 tokens (chars/4), about 0.6 MB.
- **Finding (step 9): cross-encoder reranker tried and rejected.** Model `cross-encoder/ms-marco-MiniLM-L6-v2` (Apache-2.0, revision `233902d25c44`), file `onnx/model_quint8_avx2.onnx` (23 MB), via `onnxruntime` + `tokenizers`, installed in the venv only and uninstalled afterwards (never in `pyproject.toml`). It reranked the union of BM25 top 10 and vector top 10 (11 to 19 candidates), single-threaded, on the 39 in-scope questions. Gates: recall at 4 >= 0.9 and >= vector alone; app peak memory < 350 MB; rerank < 300 ms per question. Results: recall at 4 was 0.795 (whole candidate list in one call) or 0.846 (one pair per call; padding changes the quantized scores), against 0.897 for vector alone and 0.872 for plan fusion. It fixed 2 fusion misses but broke up to 5, and still missed certifications and education. Peak memory: 1,877 MB in one call, 216 MB one pair at a time (app alone 77 MB). Latency: median about 6 s, p95 about 7.9 s per question on the laptop. Recall and latency gates failed, so no reranker. A likely cause: the model is trained on short web passages, and our chunks are long, mixed-topic sections.

### Module 2 decisions (Research agent)
- **Model**: `langchain-google-genai==4.5.4` (Maaz chose it over 4.6.0; adds `filetype` 1.2.0). `gemini_chat_model(settings)` builds `ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=0, max_retries=2)`; no model id in code. Structured output: `with_structured_output(Answer, include_raw=True, method="json_schema")` (Gemini's native `response_json_schema`, checked in the installed source); returns `{raw, parsed, parsing_error}`. `FakeChatModel.with_structured_output` returns the same dict shape by parsing its scripted text as JSON.
- **Schema**: `Claim{text, chunk_ids}`, `Answer{status, claims, follow_ups}` as in the plan. Empty `chunk_ids` is dropped by the citation check (not a parse failure); `follow_ups` is cut to 3.
- **Flow** (`ResearchAgent.ask`): cache lookup, retrieve, no chunks -> abstain with no model call, one structured call, citation check, number check, no claims left -> abstain, cache store. A parse failure abstains and is not cached. Abstain message has a fixed text with the contact link `https://necromancer14.github.io/maazmahmoodfazal-portfolio/#contact` (`<section id="contact">` in index.html at the pinned commit, linked from the nav).
- **Checks** (`guards/output.py`, pure functions reusable by Modules 4 and 9): `check_citations` drops a claim with no id or any id not retrieved. `check_numbers` is strict: every number in a claim must be in the chunks that claim cites (section_path + text). Kinds: percent (`95%` = `95 percent` = `95 per cent`), money (`$`/USD/SAR/EUR/GBP, before or after), duration (number + second to year, `15-day` = `15 days`), plain. Commas removed, trailing `+` ignored. Number words ("six") are not read, so "6 years" against "six years" is dropped. A letter just before a number is allowed (index.html glues labels to numbers, e.g. "Oz70% less"); a hyphen or digit before is not (chunk ids like `md-07`).
- **Cache**: table `answer_cache` on `DATABASE_URL` (own SQLAlchemy base). Key = sha256(normalised question + index version); normalise = NFKC, casefold, single spaces, no trailing `?!.`. 24 h TTL, clock injected. `index_version` = sha256 of the index `meta` rows.
- **Trace events** (`TraceEvent{kind, data}`, in `ResearchReply.trace`): `retrieve` (chunk ids, per-chunk fused and cosine scores, best cosine), `model` (tokens in/out from `usage_metadata`, latency ms), `check` (kept and dropped claims with reasons). A cache hit emits only `cache`. Module 3 moves `TraceEvent` into graph state.
- **Plan change (Module 1 code, agreed)**: `Retrieval` gained `scores: list[ChunkScore]` (chunk id, fused, cosine), default empty.
- **Startup** (`main.py` lifespan): `GEMINI_EMBED_MODEL` now required; opens `INDEX_PATH` (default `content/index.sqlite`, relative to `backend/`) read-only, builds the `Retriever` (loads vectors once), the agent, the cache; refuses to start if the index is missing or its embedding model differs. No network at startup.
- **Tracing**: `langsmith_tracing(settings)` wraps `tracing_v2_enabled` with `langsmith.Client(api_key=...)` and `LANGSMITH_PROJECT`, only when `LANGSMITH_API_KEY` is set. Only eval tests and manual checks use it. The test conftest clears every `LANGSMITH_*`/`LANGCHAIN_*` tracing switch.
- **Packaging fixed**: `pyproject` finds every `app` subpackage (namespace packages) and ships `app/prompts/*.md`. Checked with `pip install .` in a fresh venv, run from outside `backend/`.
- **Budget**: model calls are not charged against the daily budget yet; agreed to do it in Module 3.
- **Finding (Module 2 eval): completeness gap.** Answers are grounded (no contradictions, citations and numbers valid) but the model omits some of the listed expected facts (report lines marked MISSING). Not a Module 2 gate; measure completeness in Module 10.
- **Finding (Module 2 eval): threshold margin.** The weakest in-scope cosine is 0.5532 against the 0.55 threshold (margin 0.0032), the same value as Module 1's lowest in-scope question. No golden question abstained (T2.11 passed). Re-check whenever the index, labels or fusion change.
- **Eval review (Maaz)**: T2.9 accepts the 95% claim citing any of the COI write-up chunks, `portfolio-index-html-00/01`, `portfolio-readme-md-01/02`. Industries row: either 5 or 7 accepted as a count (`accepted_numbers`), named industries are what is checked. TELUS row expects "15 minutes to 3" or "3 minutes".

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
- `backend/tests/eval/`: `retrieval_labels.jsonl`, `retrieval_labels_holdout.jsonl` (+ `questions_holdout.txt`, its source), `test_retrieval_recall.py` (T1.9, `eval` marker). `questions_draft.txt` is Maaz's untracked draft.
- Module 2: `backend/app/agents/research.py` (schema, prompt loading, `ResearchAgent`, `AnswerCache`, `index_version`, `gemini_chat_model`, `langsmith_tracing`, `TraceEvent`), `backend/app/guards/output.py` (citation and number checks), `backend/app/prompts/research.md` (system prompt). Tests: `tests/unit/test_research.py` (T2.1 to T2.7 and wiring), `tests/unit/test_output_guard.py` (checks), `tests/unit/test_golden_facts.py` (golden quotes match the index, runs in CI), `tests/unit/test_config.py` (startup), `tests/integration/test_research_flow.py` (T2.8), `tests/eval/test_research_eval.py` (T2.9 to T2.11), `tests/eval/factual_golden.jsonl` (25 questions, reviewed by Maaz). `tests/fakes.py` adds `FakeRetriever` and structured output on `FakeChatModel`.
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
- eval tests (real model calls, never in CI): `.venv/Scripts/python.exe -m pytest -m eval` (`make eval`). T1.9 (`tests/eval/test_retrieval_recall.py`): about 59 query-embedding calls, about 30 s; needs `GEMINI_API_KEY` and `GEMINI_EMBED_MODEL` in `backend/.env` or the environment.
- Research evals (T2.9 to T2.11, real Gemini calls): `.venv/Scripts/python.exe -m pytest -m eval -s tests/eval/test_research_eval.py`. 27 questions, each one query embedding plus one chat call, no cache; `EVAL_PAUSE_S` (default 4) between questions. Needs the four required keys in `backend/.env`; `LANGSMITH_API_KEY` and `LANGSMITH_PROJECT` there turn on tracing. `-s` prints the T2.11 report (claims, dropped claims, expected facts found or missing, quotes) for the contradiction check.

## Open items
- **Unexplained vitest failure (Module 0 step 6):** once, running the full frontend suite right after the T0.8 leak check, both test files failed with "no tests"; the error was not captured and two later runs passed. If it happens again, capture the full error output.
- **Module 11 (Neon):** `Budget.charge()` has a race on the first insert of a new UTC day: two processes can both insert the day row and one fails on the primary key. Left as is for Module 0. Add a retry or an upsert when moving to Neon Postgres.
- **Retrieval labels and chunk ids:** labels name chunk ids, which stay valid until a source is re-pinned or the chunker changes. After a re-pin: rebuild, remap labels by chunk content (not position), rerun `pytest -m eval`. Eval tests for Maaz: T1.9 (`pytest -m eval`). No manual tests in Module 1.
- **Step 10** needed no new code: `make index` rebuilds, and T1.10 on the committed index (`test_committed_index_matches_its_sources`) runs in CI under `pytest -m "not eval"` and fails with the rebuild message when the index does not match `sources.toml` or `extra.md`.
- **Module 3 carries over**: charge model calls against the daily token budget. **Module 10**: measure answer completeness (expected facts covered), per the Module 2 finding. Threshold margin is thin (0.5532 vs 0.55): watch it.
- **Labelled eval data, due before Module 10.** Maaz to supply, in this order:
  1. ~~25 factual questions with expected answers~~ drafted from the labels and reviewed: `tests/eval/factual_golden.jsonl`
  2. ~~40 retrieval questions labelled with the expected source chunks~~ done: `tests/eval/retrieval_labels.jsonl` (49: 39 in scope, 10 out of scope; the Nestmed question was dropped, no source mentions it) and `retrieval_labels_holdout.jsonl` (10 in scope). Module 10 merges them into `golden.jsonl`.
  3. 10 job descriptions
