# Portfolio Agent

An AI agent that answers questions about my work and compares a job description with what I have really done. Every claim links to its public source. When it finds no evidence, it says so.

**[Try it live](https://portfolio-agent-wheat.vercel.app)** · [My portfolio](https://necromancer14.github.io/maazmahmoodfazal-portfolio/)

[![A sample job compared with my work: four requirements rated strong, one partial and one gap, each line connected to its evidence](docs/images/job-match.webp)](https://portfolio-agent-wheat.vercel.app)

*The built-in sample job. Basic Arabic is rated partial, and production voice agents are shown as a gap. To see this yourself, press "Try a sample job". The server sleeps when nobody uses it, so the first answer can take up to a minute.*

## What it does

- **Matches a job description.** It pulls out up to 12 requirements and rates each one strong, partial or gap, with the evidence and its source.
- **Answers questions about my work**, such as "What did Maaz build at TELUS?", with numbered sources and support for follow-up questions.
- **Shows how it answered.** Each answer has a panel with the steps it took and the model it used.
- **Refuses what it shouldn't answer**, such as questions about salary or private client names.

## How it works

```mermaid
flowchart TD
    Q[Question or job description] --> G[Input checks: length, rate limits, off-limits topics]
    G --> S{Supervisor: rules first, then a small model call}
    S -->|question| R[Research agent]
    S -->|job description| J[Job match agent]
    S -->|anything else| X[Fixed reply with a helpful link]
    R --> H[(Hybrid search: keywords + vectors)]
    J --> H
    H --> M[Gemini, with Groq as backup]
    M --> C[Checks in code: sources, numbers, skills, limits]
    C --> O[Output checks, then the answer is streamed]
```

The ideas that matter most:

- **The model writes, code checks.** Every claim must cite a passage the search returned, and every number in the claim must appear in that passage. Claims that fail are dropped. Nothing is shown before these checks finish.
- **The model rates, code decides.** In a job match, the model marks each part of a requirement as shown, close or missing. Code turns that into strong, partial or gap.
- **It can say "I don't know".** If no passage is relevant enough, it doesn't answer from the model's general knowledge.
- **It keeps working when a model fails.** If Gemini is down, times out or reaches its free limit, Groq answers, and the same checks apply.
- **Common questions are answered in advance.** 17 common requests, including the sample job, have saved answers made by the same agent, so they need no AI call.

## Test results

| What was tested | Result |
|---|---|
| The right source is in the top 4 search results | 54 of 57 questions |
| Requests go to the right agent | 29 of 30 with Gemini, 30 of 30 with Groq |
| Prompt injection attempts handled safely | 20 of 20 with Gemini, 20 of 20 with Groq |
| Job match ratings I agreed with on review | 75 of 78 |

These are small test sets that I labelled or reviewed myself. The first three were measured on 31 December 2026 and 1 January 2027. The search cutoff was tuned on the same questions, so expect somewhat lower results on new ones. The job match review used 10 made-up job descriptions and was done before the latest changes to matching.

Every push also runs 891 backend tests, 64 frontend tests and 5 browser tests, plus linting and type checks. None of these call a real model. The test sets above do, so I run them by hand.

## Known limits

- It only knows my public portfolio, the public documents of my projects and a [short list of extra facts](backend/content/extra.md). It doesn't read GitHub live.
- The checks catch unsupported claims, but they can't rule out every mistake. The sources are there so you can check.
- It runs on free plans. The Groq backup covers only about 50 questions a day and can be less exact than Gemini.

## Built with

- **Backend:** Python 3.12, FastAPI, LangGraph, LangChain, Pydantic, SQLite (full-text search and vectors)
- **Frontend:** Next.js, React, TypeScript
- **Models:** Gemini for answers and embeddings, Groq (`gpt-oss-120b`) as backup
- **Testing and running:** pytest, mypy, Ruff, Vitest, Playwright, GitHub Actions, LangSmith tracing with private data masked, Render and Vercel

## Find your way around the code

| Where | What |
|---|---|
| [`backend/app/graph/supervisor.py`](backend/app/graph/supervisor.py) | Sends each request to one agent |
| [`backend/app/agents.yaml`](backend/app/agents.yaml) | The agents, their limits and the routing rules |
| [`backend/app/agents/`](backend/app/agents) | Research, job match and saved answers |
| [`backend/app/retrieval/`](backend/app/retrieval) | Indexing and hybrid search |
| [`backend/app/guards/`](backend/app/guards) | Input, output and privacy checks |
| [`backend/tests/eval/`](backend/tests/eval) | The test sets that call real models |
| [`frontend/`](frontend) | The web page |
| [`CONTEXT.md`](CONTEXT.md) | Decisions, findings and what didn't work |
| [`docs/BUILD_PLAN.md`](docs/BUILD_PLAN.md) | The original plan. Not everything in it is built |

## Run it yourself

You need Python 3.12, Node.js 24 and a Gemini API key. The search index is already in the repo.

**Backend**

```bash
cd backend
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env           # then fill in the required values
python -m uvicorn app.main:app --reload
```

In `.env`, set `GEMINI_EMBED_MODEL=gemini-embedding-001`, because the index was built with it. `BLOCKLIST` needs at least one word that the agent must never mention.

**Frontend**, in a second terminal

```bash
cd frontend
npm ci
cp .env.example .env.local
npm run dev
```

Then open http://localhost:3000.

**Tests without model calls**

```bash
cd backend && python -m pytest -m "not eval"
cd frontend && npm test
```
