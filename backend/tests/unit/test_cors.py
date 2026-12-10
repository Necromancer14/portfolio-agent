from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from tests.fakes import FakeChatModel, make_chat_app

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


# ---- T9.8 (Module 9): the browser call that matters is the preflight for POST /chat


def preflight(client: TestClient, origin: str, method: str = "POST",
              headers: str = "content-type") -> Any:
    return client.options(
        "/chat",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": method,
            "Access-Control-Request-Headers": headers,
        },
    )


def test_t9_8_preflight_from_an_unlisted_origin_is_rejected() -> None:
    client = TestClient(make_chat_app(FakeChatModel(script=[]), []))
    response = preflight(client, "http://evil.test")
    assert response.status_code == 400
    assert "access-control-allow-origin" not in response.headers


def test_t9_8_post_from_an_unlisted_origin_gets_no_cors_header() -> None:
    client = TestClient(make_chat_app(FakeChatModel(script=[]), []))
    response = client.post(
        "/chat",
        json={"session_id": "s1", "question": "What salary does Maaz expect?"},
        headers={"Origin": "http://evil.test"},
    )
    assert "access-control-allow-origin" not in response.headers


def test_preflight_from_the_allowed_origin_passes() -> None:
    client = TestClient(make_chat_app(FakeChatModel(script=[]), []))
    response = preflight(client, ALLOWED)
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == ALLOWED
    assert "access-control-allow-credentials" not in response.headers


@pytest.mark.parametrize(
    "method, headers", [("DELETE", "content-type"), ("POST", "authorization")]
)
def test_preflight_for_other_methods_or_headers_is_rejected(method: str, headers: str) -> None:
    client = TestClient(make_chat_app(FakeChatModel(script=[]), []))
    assert preflight(client, ALLOWED, method, headers).status_code == 400
