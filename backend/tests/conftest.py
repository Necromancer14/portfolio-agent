from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def required_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Valid dummy settings for every test; run from an empty dir so no real .env is read."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "test-model")
    monkeypatch.setenv("DAILY_TOKEN_BUDGET", "1000")
