# Portfolio Agent

A portfolio assistant that answers questions about Maaz's public work, with citations and abstention when it has no source. Next.js UI, FastAPI backend, LangGraph supervisor with specialist agents.

- Spec: [docs/BUILD_PLAN.md](docs/BUILD_PLAN.md)
- Project state, decisions and commands: [CONTEXT.md](CONTEXT.md)

## Layout
- `backend/` FastAPI app (`app/`), indexed source files (`content/`), tests (`tests/`)
- `frontend/` Next.js app
- `.github/workflows/` CI and eval workflows
