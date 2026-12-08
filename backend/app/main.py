import os
import subprocess

from fastapi import FastAPI


def get_version() -> str:
    """GIT_SHA from env, else local `git rev-parse --short HEAD`, else "dev"."""
    sha = os.environ.get("GIT_SHA")
    if sha:
        return sha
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


app = FastAPI(title="Portfolio Agent")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": get_version()}
