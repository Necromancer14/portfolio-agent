import pytest
from fastapi.testclient import TestClient

from app.main import app


def test_t0_2_startup_fails_naming_missing_gemini_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T0.2: start the app with GEMINI_API_KEY unset -> startup fails naming the key."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        with TestClient(app):
            pass
