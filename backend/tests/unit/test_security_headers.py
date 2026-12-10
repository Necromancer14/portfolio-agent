"""Module 9 step 5: security headers on every backend response (JSON API and SSE only, so the
policy is as strict as it gets: nothing may be loaded, framed or sniffed)."""

import pytest
from fastapi.testclient import TestClient

from app.main import SECURITY_HEADERS
from tests.fakes import FakeChatModel, make_chat_app

EXPECTED = {
    "x-content-type-options": "nosniff",
    "x-frame-options": "DENY",
    "referrer-policy": "no-referrer",
    "content-security-policy": "default-src 'none'; frame-ancestors 'none'",
    "strict-transport-security": "max-age=31536000",
}


def test_the_header_set_is_the_agreed_one() -> None:
    assert {k.lower(): v for k, v in SECURITY_HEADERS.items()} == EXPECTED


def client() -> TestClient:
    return TestClient(make_chat_app(FakeChatModel(script=[]), []))


@pytest.mark.parametrize(
    "call",
    [
        lambda c: c.get("/health"),
        lambda c: c.post("/chat", json={"session_id": "s1", "question": "What salary?"}),
        lambda c: c.post("/chat", json={"session_id": "s1"}),  # 422
        lambda c: c.get("/nowhere"),  # 404
        lambda c: c.options(
            "/chat",
            headers={"Origin": "http://evil.test", "Access-Control-Request-Method": "POST"},
        ),  # rejected preflight
    ],
)
def test_every_response_carries_the_security_headers(call: object) -> None:
    response = call(client())  # type: ignore[operator]
    for name, value in EXPECTED.items():
        assert response.headers.get(name) == value, name


def test_headers_are_not_duplicated_on_a_streamed_response() -> None:
    response = client().post("/chat", json={"session_id": "s1", "question": "What salary?"})
    assert response.headers["content-type"].startswith("text/event-stream")
    assert len(response.headers.get_list("x-content-type-options")) == 1
