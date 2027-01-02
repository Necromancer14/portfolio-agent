import os
import sqlite3
import subprocess
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import create_engine
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.agents.research import AnswerCache, chat_model, index_version
from app.agents.saved import load_saved
from app.api.chat import make_chunk_lookup
from app.api.chat import router as chat_router
from app.budget import Budget
from app.config import CorsSettings, load_settings
from app.graph.harness import Deps, load_agents
from app.graph.state import make_checkpointer
from app.graph.supervisor import build_graph
from app.guards.input import InputGuard, RateLimiter, SessionTurns
from app.guards.output import OutputGuard, load_prompt_texts
from app.guards.redact import TraceCounter, TraceGate, trace_callbacks, untraced_routes
from app.guards.topics import OffLimits, about_maaz_off_limits
from app.retrieval.blocklist import Blocklist, parse_terms
from app.retrieval.fuse import Retriever
from app.retrieval.names import load_names
from app.retrieval.vectors import GeminiEmbedder

GLOBAL_TRACING_SWITCHES = ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING",
                           "LANGCHAIN_TRACING_V2")


# The backend serves only JSON and server-sent events, so nothing may be loaded, framed or
# sniffed. HSTS: Render serves HTTPS only (TLS ends at its load balancer).
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
    "Strict-Transport-Security": "max-age=31536000",
}
_RAW_SECURITY_HEADERS = [(k.lower().encode(), v.encode()) for k, v in SECURITY_HEADERS.items()]


class SecurityHeadersMiddleware:
    """Pure ASGI middleware (does not buffer, so SSE still streams): adds SECURITY_HEADERS to
    every HTTP response start."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                names = {k for k, _ in _RAW_SECURITY_HEADERS}
                kept = [(k, v) for k, v in message.get("headers", []) if k.lower() not in names]
                message["headers"] = kept + _RAW_SECURITY_HEADERS
            await send(message)

        await self.app(scope, receive, send_with_headers)


def get_version() -> str:
    """GIT_SHA, else RENDER_GIT_COMMIT cut to 7 chars, else `git rev-parse --short HEAD`,
    else "dev"."""
    sha = os.environ.get("GIT_SHA")
    if sha:
        return sha
    render_sha = os.environ.get("RENDER_GIT_COMMIT")
    if render_sha:
        return render_sha[:7]
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "dev"
    return result.stdout.strip() or "dev"


def check_tracing_switches() -> None:
    """Refuse to start when a global tracing switch is on: it would trace through langsmith's
    default client, which has no redactor. /chat traces only through the trace gate."""
    on = [s for s in GLOBAL_TRACING_SWITCHES if os.environ.get(s, "").strip().lower() == "true"]
    if on:
        raise RuntimeError(
            f"Unset {', '.join(on)}: tracing must go through the redacting client "
            "(set LANGSMITH_API_KEY and LANGSMITH_PROJECT only)"
        )


# A query embedding normally takes well under 1 s. The SDK also sends this to the server as its
# deadline, and the Gemini API refuses deadlines under 10 s, so do not go lower.
EMBED_TIMEOUT_S = 10


def open_index(path: Path) -> sqlite3.Connection:
    """The index, read-only, for all request threads. cached_statements=0: with the cache, two
    threads running the same SQL share one statement and get errors or each other's rows (8
    threads: 1,938 of 2,000 searches failed; without it, none)."""
    return sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True,
                           check_same_thread=False, cached_statements=0)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = load_settings()  # refuses to start if a required key is missing
    app.state.settings = settings
    # Refuses to start if agents.yaml is invalid; the error names the agent and the field.
    agents = load_agents(settings.agents_path, settings.max_tool_calls)
    terms = parse_terms(settings.blocklist.get_secret_value())
    if not terms:
        raise RuntimeError("Invalid or missing environment variables: BLOCKLIST (no terms)")
    blocklist = Blocklist(terms)
    app.state.off_limits = OffLimits(blocklist, agents.rules)
    app.state.output_guard = OutputGuard(
        load_prompt_texts(agents), blocklist, {"jobmatch": about_maaz_off_limits}
    )
    check_tracing_switches()
    path = Path(settings.index_path)
    if not path.is_file():
        raise RuntimeError(f"Index not found at {path} (set INDEX_PATH or run the indexer)")
    con = open_index(path)
    checkpoints = sqlite3.connect(settings.checkpoint_path, check_same_thread=False)
    engine = create_engine(settings.database_url)
    try:
        embedder = GeminiEmbedder(
            settings.gemini_api_key.get_secret_value(), settings.gemini_embed_model,
            retry_delays=(1,), timeout_s=EMBED_TIMEOUT_S,
        )
        # Loads every vector once; raises VectorIndexMismatch if GEMINI_EMBED_MODEL differs
        # from the model the index was built with.
        retriever = Retriever(
            con, embedder, max_chunks=settings.max_chunks, keyword_fallback=True
        )
        app.state.index_version = index_version(con)
        deps = Deps(
            model_for=lambda limits: chat_model(
                settings, limits.max_output_tokens, limits.timeout_s
            ),
            retriever=retriever,
            cache=AnswerCache(engine),
            saved=load_saved(Path(settings.saved_answers_path), app.state.index_version),
            index_version=app.state.index_version,
            names=load_names(con),
            budget=Budget(engine, settings.daily_token_budget),
            tools={},  # tool implementations land with their modules (5, 6, 7)
            max_tool_calls=settings.max_tool_calls,
        )
        # [] callbacks without LANGSMITH_API_KEY; TRACE_DAILY_CAP counted on DATABASE_URL.
        app.state.trace_gate = TraceGate(
            trace_callbacks(settings), agents.rules, untraced_routes(agents),
            TraceCounter(engine, settings.trace_daily_cap),
        )
        app.state.input_guard = InputGuard(
            RateLimiter(engine, settings.rate_limit_per_min),
            SessionTurns(engine, settings.session_turn_limit),
            settings.client_ip_header,
        )
        app.state.graph = build_graph(agents, deps, make_checkpointer(checkpoints))
        app.state.chunk_lookup = make_chunk_lookup(con)
        yield
    finally:
        con.close()
        checkpoints.close()
        engine.dispose()


def create_app() -> FastAPI:
    application = FastAPI(title="Portfolio Agent", lifespan=lifespan)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=CorsSettings().origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
    # Added last, so it is the outermost layer: CORS rejections and errors get the headers too.
    application.add_middleware(SecurityHeadersMiddleware)

    application.include_router(chat_router)

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": get_version()}

    return application


app = create_app()
