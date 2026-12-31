import os
import sqlite3
from pathlib import Path

import pytest

from app.config import Settings

# Environment switches that turn LangSmith tracing on by themselves (langsmith reads the
# LANGSMITH_ and LANGCHAIN_ forms). Unit and integration tests never trace.
TRACING_SWITCHES = [
    f"{prefix}_{name}"
    for prefix in ("LANGSMITH", "LANGCHAIN")
    for name in ("TRACING", "TRACING_V2", "API_KEY", "PROJECT")
]

# App startup opens the committed index (read-only, no network). Tests run from an empty temp
# dir, so point INDEX_PATH at it, with the embedding model it was built with.
BACKEND = Path(__file__).resolve().parents[1]
COMMITTED_INDEX = BACKEND / "content" / "index.sqlite"


def _committed_embed_model() -> str:
    if not COMMITTED_INDEX.is_file():
        return "test-embed"  # startup tests then fail naming the missing index
    con = sqlite3.connect(f"file:{COMMITTED_INDEX.as_posix()}?mode=ro", uri=True)
    try:
        row = con.execute("select value from meta where key = 'embed_model'").fetchone()
    finally:
        con.close()
    return str(row[0]) if row else "test-embed"


COMMITTED_EMBED_MODEL = _committed_embed_model()

# App startup requires BLOCKLIST (Module 9). The real terms (shell env, or the CI secret) are
# kept when set, because T1.5 scans the committed index with them; otherwise a dummy term
# lets the app start. T1.5 runs only with the real terms: see has_real_blocklist().
DUMMY_BLOCKLIST = "Zzdummyblockedterm"
_REAL_BLOCKLIST = os.environ.get("BLOCKLIST", "").strip()


def has_real_blocklist() -> bool:
    return bool(_REAL_BLOCKLIST)


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--update-event-schema",
        action="store_true",
        help="rewrite frontend/lib/events.schema.json from app/api/events.py (T8.6)",
    )
    parser.addoption(
        "--fresh",
        action="store_true",
        help="T4.8 eval: delete tests/eval/jobmatch_review.tsv and rerun every job description",
    )
    # Not "--trace": pytest's own --trace (debugger at test start) already has that name.
    parser.addoption(
        TRACE_OPTION,
        action="store_true",
        help="eval tests send LangSmith traces (off by default, to save the trace budget)",
    )
    parser.addoption(
        FORCE_GROQ_OPTION,
        action="store_true",
        help="eval tests use Groq (GROQ_API_KEY, GROQ_MODEL) for every chat call, paced for its "
             "free plan; without it they use Gemini alone, never the fallback",
    )


TRACE_OPTION = "--langsmith-trace"
FORCE_GROQ_OPTION = "--force-groq"


def eval_settings(trace: bool) -> Settings:
    """Settings for eval tests from backend/.env (or the environment). Without
    --langsmith-trace the LangSmith key is dropped, so nothing is traced."""
    settings = Settings(_env_file=BACKEND / ".env")  # type: ignore[call-arg]
    return settings if trace else settings.model_copy(update={"langsmith_api_key": None})


@pytest.fixture(autouse=True)
def required_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Valid dummy settings for every test; run from an empty dir so no real .env is read."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "test-model")
    monkeypatch.setenv("GEMINI_EMBED_MODEL", COMMITTED_EMBED_MODEL)
    monkeypatch.setenv("DAILY_TOKEN_BUDGET", "1000")
    monkeypatch.setenv("INDEX_PATH", str(COMMITTED_INDEX))
    if not _REAL_BLOCKLIST:
        monkeypatch.setenv("BLOCKLIST", DUMMY_BLOCKLIST)
    for name in TRACING_SWITCHES:
        monkeypatch.delenv(name, raising=False)
