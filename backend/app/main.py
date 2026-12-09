import os
import sqlite3
import subprocess
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import create_engine

from app.agents.research import AnswerCache, ResearchAgent, gemini_chat_model, index_version
from app.config import CorsSettings, load_settings
from app.retrieval.fuse import Retriever
from app.retrieval.vectors import GeminiEmbedder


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


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = load_settings()  # refuses to start if a required key is missing
    app.state.settings = settings
    path = Path(settings.index_path)
    if not path.is_file():
        raise RuntimeError(f"Index not found at {path} (set INDEX_PATH or run the indexer)")
    con = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True,
                          check_same_thread=False)
    engine = create_engine(settings.database_url)
    try:
        embedder = GeminiEmbedder(
            settings.gemini_api_key.get_secret_value(), settings.gemini_embed_model
        )
        # Loads every vector once; raises VectorIndexMismatch if GEMINI_EMBED_MODEL differs
        # from the model the index was built with.
        retriever = Retriever(con, embedder, max_chunks=settings.max_chunks)
        app.state.index_version = index_version(con)
        app.state.research = ResearchAgent(
            retriever,
            gemini_chat_model(settings),
            cache=AnswerCache(engine),
            index_version=app.state.index_version,
        )
        yield
    finally:
        con.close()
        engine.dispose()


def create_app() -> FastAPI:
    application = FastAPI(title="Portfolio Agent", lifespan=lifespan)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=CorsSettings().origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": get_version()}

    return application


app = create_app()
