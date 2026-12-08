import os
import subprocess
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import CorsSettings, load_settings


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
    app.state.settings = load_settings()  # refuses to start if a required key is missing
    yield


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
