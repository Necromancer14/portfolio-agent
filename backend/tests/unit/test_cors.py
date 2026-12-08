import pytest
from fastapi.testclient import TestClient

from app.main import create_app

ALLOWED = "http://allowed.test"


@pytest.fixture(autouse=True)
def allowed_origins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALLOWED_ORIGINS", f"http://other.test, {ALLOWED}")


def test_allowed_origin_gets_cors_header() -> None:
    with TestClient(create_app()) as client:
        response = client.get("/health", headers={"Origin": ALLOWED})
    assert response.headers["access-control-allow-origin"] == ALLOWED


def test_unlisted_origin_gets_no_cors_header() -> None:
    with TestClient(create_app()) as client:
        response = client.get("/health", headers={"Origin": "http://evil.test"})
    assert response.status_code == 200
    assert "access-control-allow-origin" not in response.headers
