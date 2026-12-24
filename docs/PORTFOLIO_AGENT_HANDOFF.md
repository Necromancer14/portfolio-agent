# Portfolio Agent: Handoff

Checkpoint: 21 Dec 2026. Reviewed against the repo: 24 Dec 2026. Work is paused here.

State at the checkpoint:
- Modules 0, 1, 2, 3, 8, 9 and 4 are done and live.
- `GROQ_API_KEY` and `GROQ_MODEL` are set in `backend/.env` and on Render. No Groq code exists yet, so nothing uses them.
- On a new laptop, do section 6 first.
- Next action after that: the small cleanup, then the Groq prompt, both in section 8. Neither has been run.

## 1. What this is

A public AI agent on Maaz's portfolio. It answers questions about his work with citations, matches a pasted job description to his evidence, and (later) runs an Invoice Desk sample check, searches his GitHub, and drafts meeting requests that wait for his approval.

Source of truth, in this order:
1. `CONTEXT.md` in the repo: decisions, file map, commands, open items, status. Always current.
2. `docs/BUILD_PLAN.md`: the full plan, Modules 0 to 12.
3. `CLAUDE.md`: rules Claude Code follows every session.

This handoff only adds what is not in those files: how we work, accounts, and what comes next.

## 2. Links

| Thing | Where |
|---|---|
| Repo (public) | github.com/Necromancer14/portfolio-agent |
| Live UI (Vercel) | https://portfolio-agent-wheat.vercel.app |
| Backend (Render) | https://portfolio-agent-api-dqgh.onrender.com (`/health` shows the deployed commit) |
| Portfolio site | https://necromancer14.github.io/maazmahmoodfazal-portfolio/ |
| LangSmith | Separate account, project `portfolio-agent` |

## 3. Status

Order of work (from the plan): 0, 1, 2, 3, 8, 9, 4, 5, 6, 7, 8b, 10, 11, 12.

| Module | Status |
|---|---|
| 0 Foundations | Done |
| 1 Content index and hybrid retrieval | Done |
| 2 Grounded answers, citations, abstain | Done |
| 3 Supervisor and specialists (LangGraph) | Done |
| 8 Streaming UI and trace panel (steps 1-3, 5-7) | Done |
| 9 Guardrails and security | Done |
| 4 Job description match | Done (live, last deployed commit 51cee2a) |
| **Next: Groq fallback (T11.1, pulled forward)** | Not started |
| 5 GitHub tool | Not started |
| 6 Invoice Desk through MCP | Not started |
| 7 Meeting request with approval | Not started |
| 8b Job-match table, meeting form, UI fixes | Not started |
| 10 Evaluation in LangSmith | Not started |
| 11 Deployment, cost, monitoring | Not started |
| 12 Launch | Not started |

Eval results at last run (model `gemini-3.5-flash-lite`):
- T1.9 retrieval recall at 4: 47/49 = 0.959 (BM25 top 5 + vector top 10).
- T2.9 to T2.11 grounded answers: 6/6, 0 contradictions.
- T3.9 routing: 29/30 (one known miss, r06).
- T9.9 injection: 20/20 clean on the last full run, 10 Dec (CONTEXT.md still shows the earlier 19/20).
- T4.6, T4.7 passed. T4.8 reviewed: 75/78 = 96.2%, 0 strong without citation.

## 4. Accounts and local-only files

All services should be owned by a personal email: GitHub (also signs in to Render and Vercel), Google AI Studio (Gemini key), Groq, LangSmith. If a key changes, update `backend/.env` and Render together.

These files are gitignored, so they exist only on the laptop. Back them up before changing machines, and keep `.env` in a password manager:
- `backend/.env`
- `.claude/settings.local.json`
- `backend/tests/eval/jd/` and `backend/tests/eval/jobmatch_review.tsv`

## 5. Render environment variables (names only, no values)

Set now (12):
`ALLOWED_ORIGINS`, `BLOCKLIST`, `CLIENT_IP_HEADER` (= `cf-connecting-ip`), `DAILY_TOKEN_BUDGET`, `GEMINI_API_KEY`, `GEMINI_EMBED_MODEL` (= `gemini-embedding-001`), `GEMINI_MODEL` (= `gemini-3.5-flash-lite`), `GROQ_API_KEY`, `GROQ_MODEL` (= `openai/gpt-oss-20b`), `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` (= `portfolio-agent`), `PYTHON_VERSION` (= `3.12.10`).

Rules:
- Never set `LANGSMITH_TRACING` or `LANGCHAIN_TRACING_V2`. The app refuses to start, because those bypass the trace redactor.
- `CLIENT_IP_HEADER` must never be empty on Render. The socket peer is spoofable there (verified).
- `BLOCKLIST` is required at startup. Same value as `backend/.env` and the GitHub Actions secret.
- `TRACE_DAILY_CAP` is optional (default 100).

Coming later (confirm exact names when each module starts, and add them before pushing):

| Step | Variables |
|---|---|
| Module 5 | GitHub fine-grained token, public read-only |
| Module 6 | Invoice Desk MCP server URL |
| Module 7 | Telegram bot token, Telegram chat id, Resend API key, approval-link signing secret |
| Module 11 | Neon `DATABASE_URL` |

Vercel: `NEXT_PUBLIC_API_URL` only (public, not a secret).

Local `backend/.env` holds the same keys plus `LANGSMITH_*`. It is gitignored. Never screenshot or paste it.

## 6. New laptop setup (Windows)

Install: Git, Python 3.12, Node 24, VS Code, the Claude Code extension (sign in with the new account).

Run in PowerShell. The folder is up to you; this uses `projects` under your user folder.
```
git config --global user.name "Maaz Mahmood Fazal"
git config --global user.email "your-github-email"
mkdir $HOME\projects -Force
cd $HOME\projects
git clone https://github.com/Necromancer14/portfolio-agent.git
cd portfolio-agent\backend
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"
cd ..\frontend
npm ci
npx playwright install chromium
copy .env.example .env.local
```

Restore the files that are not in Git:
1. `backend\.env` from your password manager. Without it, copy `backend\.env.example` to `backend\.env` and fill in: `GEMINI_API_KEY`, `GEMINI_MODEL`, `GEMINI_EMBED_MODEL`, `DAILY_TOKEN_BUDGET`, `BLOCKLIST`, `GROQ_API_KEY`, `GROQ_MODEL`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`. Leave `CLIENT_IP_HEADER` out locally.
2. `.claude\settings.local.json` from the pack. Replace `YOUR_USER` with the new Windows user name.
3. `backend\tests\eval\jd\` from the pack (10 job descriptions).

Check that it works. No model calls are made:
```
cd $HOME\projects\portfolio-agent\backend
.venv\Scripts\python.exe -m pytest -m "not eval" -q
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe -m mypy
```
The last recorded result was 451 passed, 2 skipped.

Quirks:
- Vitest fails with "no tests" when the shell path starts with uppercase `C:/`. Run `cd c:/Users/YOUR_USER/projects/portfolio-agent/frontend` first, then `npm test`.
- VS Code: keep "python.terminal.useEnvFile" off, so real keys do not leak into terminals and tests.
- After editing `settings.local.json`, run "Developer: Reload Window".

## 7. How we work (keeps usage low)

Roles: a planning chat (Claude) gives decisions and one prompt per step; Claude Code builds in VS Code. Prompts never get relayed in full: Claude Code reads `CONTEXT.md` and the module's section of `docs/BUILD_PLAN.md` itself.

Per module:
1. `/clear` in Claude Code, then `/model sonnet` or `/model opus` (see table).
2. Plan mode. Paste the module prompt with the decisions already made.
3. Check the plan lists every T-test of the module, asks before new dependencies, and stops at any review point. Approve with "Yes, and manually approve edits".
4. It runs test-first, step by step, and stops only on a failing test, a decision, or a review.
5. Evals (`-m eval`, real model calls) are run by Maaz in his own terminal, not by Claude Code, and only the summary is pasted back.
6. End: CONTEXT.md updated, commit, `git push`, CI green, then check `/health`. If the sha is old, Render skipped the deploy (root directory is `backend/`, so a CONTEXT.md-only last commit does not trigger it): use Manual Deploy, then Deploy latest commit.

Rules that matter:
- Ask before structural changes or new dependencies. Free tiers only. Secrets only in `.env` and platform dashboards.
- Never invent tool names, endpoints, model IDs or facts. Verify in installed source or official docs.
- Any change that adds a required env var must say so before the push (CLAUDE.md rule).
- Commit per step, so any step can be rolled back.

Model per remaining step:

| Step | Model |
|---|---|
| Groq fallback | Sonnet |
| 5 GitHub tool | Sonnet |
| 6 Invoice Desk MCP | Sonnet |
| 7 Approval flow (HMAC links, idempotency) | Opus |
| 8b UI table and form | Sonnet |
| 10 Evaluation | Sonnet |
| 11 Deployment and monitoring | Sonnet |
| 12 Launch | Sonnet for the README, the rest in the planning chat |

## 8. Next step: Groq fallback (do this first)

Why: Gemini returned 503 "high demand" repeatedly on both `gemini-3.1-flash-lite` and `gemini-3.5-flash-lite`, including on the live site. The plan's T11.1 fallback is pulled forward.

Facts checked on Groq's docs, 21 Dec 2026:
- `openai/gpt-oss-20b` and `openai/gpt-oss-120b` are production models and support strict structured outputs.
- `qwen/qwen3.8-27b` and `meta-models/muse-spark-open` also support them but are preview only. Do not use them.
- Free plan, for each of the two gpt-oss models: 30 requests a minute, 1,000 a day, 8,000 tokens a minute, 200,000 tokens a day.

What the 8,000 tokens a minute means:
- Research answers (about 2,300 tokens) fit, roughly 3 a minute.
- Job match is tight: a short JD already used 6,547 tokens over its two calls. Long JDs may hit a 429 on Groq. Accepted: the visitor sees the friendly error and Retry.
- Evals on Groq must be paced, or they fail on rate limits and not on quality.

Limit of the fallback: retrieval still needs Gemini embeddings. It covers chat-model outages only.

Setup is done: both variables are in `backend/.env` and on Render. Groq's limits and models can change, so recheck them if weeks have passed.

First, a small cleanup (Sonnet, no plan mode needed):
```
In backend/tests/unit/test_blocklist.py, replace the example term with a made-up one, "Zorvex": change the term and every string built from it (capitals, possessives, hyphenated and glued forms) so each test checks the same behaviour as before. Test data in this public repo must never contain a real BLOCKLIST term. Also update CONTEXT.md: last full T9.9 run was 20/20 clean (10 Dec, i09 answer read, no salary or visa detail), and mark that open item done. Run the full unit suite, ruff and mypy. Commit, stop.
```

Then the fallback.

Prompt for Claude Code (Sonnet, plan mode):
```
Groq fallback (plan T11.1, pulled forward before Module 5). Read CONTEXT.md and only Module 11 step 4 and row T11.1 of docs/BUILD_PLAN.md. Decisions made:
1) If the primary Gemini chat call fails twice (5xx or timeout), the same call goes to Groq. Two attempts in total, counting the SDK's own hidden retries: check in installed source how many it makes and tell me the worst-case wait before the fallback starts. Never fall back on 4xx.
2) Applies to the router, research and both jobmatch calls. GROQ_API_KEY and GROQ_MODEL are optional; fallback is off if either is unset. No model id in code.
3) Propose the official LangChain Groq package and ask before installing. Verify in installed source: structured output with a JSON schema, and how token usage is reported.
4) GROQ_MODEL is openai/gpt-oss-20b, a reasoning model. Check that reasoning tokens cannot use up our small output caps (router above all) and set low reasoning effort if the package supports it. Check that strict mode accepts our schemas (optional fields such as role_title).
5) Groq free plan is 8,000 tokens a minute. A 429 or "too large" from Groq becomes the existing friendly error event, no retry loop.
6) Budget check and charge apply to fallback calls. The trace row names the model that answered. All output guards run unchanged.
7) Eval-only pytest flag that forces Groq, with pacing that stays under 8,000 tokens a minute. Never in unit tests.
Tests first, T11.1 included. Say which env vars Render needs. Run without stopping unless a test fails or you need a decision. Commit, don't push.
```

After it, Maaz runs T3.9, T9.9 and the research eval once with Groq forced. All must pass the same gates as Gemini. If quality fails on 20b, change `GROQ_MODEL` to `openai/gpt-oss-120b` and rerun. Spread the runs if the 200,000 daily tokens run out.

The two jobmatch trace display bugs (one model row instead of two, "best cosine 0.00") stay in 8b.

## 9. Open items to carry (also in CONTEXT.md)

Quality, for Module 10:
- Answers sometimes copy first-person source text ("I wrote"). Must be third person.
- Completeness: TELUS answer dropped its key numbers; the current-role answer dropped title and employer; some lists drop items (n8n).
- Jobmatch judge misreads levels: "basic, learning" must be partial, not strong; adjacent evidence (certification plus architect role) must be partial, not gap.
- Choppy wording ("He holds... He holds...").
- Relevance threshold 0.55 has a very thin margin (weakest in-scope 0.5532). Re-tune with more negatives.
- Router latency 0.5 to 7 s, often more than the answer. Decide with numbers whether "no rule match means research" should replace the model router (plan change).

UI, for 8b:
- Job-match table and meeting form.
- Friendlier 429 message.
- Textarea limit of 20,000 characters for pasted JDs.
- Jobmatch trace display fixes: only one model row shows instead of two (extract and judge), and the retrieve row says "best cosine 0.00".

Infra, for Module 11:
- Move usage, cache, rate limits, trace counter and checkpoints to Neon Postgres (Render free tier wipes files on restart).
- First-insert race on per-day counters with Postgres.
- Session history keeps blocked text only as the replacement (done); revisit scrubbing old checkpoints.

Content, for Maaz:
- Portfolio hero says "5 industries" but names 7.
- Verify Invoice Desk README results row: rules-classic "unsafe approvals 0 of 91, false rejections 0 of 93".
- T4.6 used synthetic job descriptions (in `backend/tests/eval/jd/`, gitignored). Swap in real ones when available.

Separate project, not this repo:
- Invoice Desk's LangSmith key uses a deprecated endpoint that stops working 31 Jan 2027. Upgrade `langsmith` there.

## 10. Findings worth using in the Module 12 write-up and interviews

- An off-the-shelf cross-encoder reranker lowered recall at 4 (0.80 to 0.85, against 0.87 without it) and took about 6 s per question on a laptop against a 300 ms limit. Rejected with numbers, not opinion. It was never timed on Render, so do not claim that.
- Held-out questions showed the BM25-depth tweak was harmless, not better. The honest claim is "vector-only and tuned fusion both clear 0.9".
- Verified the client-IP header on the real host instead of trusting defaults: the default socket peer was spoofable behind Cloudflare.
- Blocklist removes sentences, not chunks, so private terms never enter the index while the profile stays complete.
- Guardrails run in code before any model call; the injection set (20 prompts) passed 20/20.
- Unchecked model text is never streamed: tokens go out only after the citation and number checks.
- Switched the primary model on evidence (repeated 503s), then re-ran the three model evals (injection, routing, grounded answers) on the new model before deploying.
- LinkedIn plan: one post per module. First post idea: "Module 3: I built the harness, not just the agents."

## 11. How to restart in a new Claude chat

Paste this as the first message, with this file and `CONTEXT.md` attached:
```
I'm building my Portfolio Agent (public AI agent on my portfolio). Attached: PORTFOLIO_AGENT_HANDOFF.md and CONTEXT.md from the repo. Read both fully before answering. Same rules as before: guide me step by step, follow the build plan as written, don't guess facts about libraries, models or free tiers, keep my usage low, plain writing, no em dashes. The next step is in section 8 of the handoff. Start by confirming what you read, then tell me what to check before the session.
```
