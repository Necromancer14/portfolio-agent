"""Module 9 step 2: cost abuse. Per-IP rate limit (per minute), per-session turn limit (30),
input cap (4,000 characters), all checked before routing. Stored through SQLAlchemy."""

from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi import Request
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from app.config import Settings
from app.guards.input import (
    MAX_QUESTION_CHARS,
    RATE_LIMIT_MESSAGE,
    TURN_LIMIT_MESSAGE,
    UNKNOWN_CLIENT,
    InputGuard,
    RateLimiter,
    SessionTurns,
)
from tests.fakes import FakeChatModel, make_chat_app, memory_engine

OFF_LIMITS = "What salary does Maaz expect?"  # refused by rule: no model call needed


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 10, 12, 0, 5, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now


def test_rate_limiter_allows_the_limit_then_refuses_until_the_next_minute() -> None:
    clock = Clock()
    limiter = RateLimiter(create_engine("sqlite://"), per_min=3, clock=clock)
    assert [limiter.hit("1.2.3.4") for _ in range(4)] == [True, True, True, False]
    assert limiter.hit("5.6.7.8")  # other keys are independent
    clock.now += timedelta(minutes=1)
    assert limiter.hit("1.2.3.4")


def test_rate_limiter_stores_no_raw_ip() -> None:
    engine = create_engine("sqlite://")
    RateLimiter(engine, per_min=3).hit("203.0.113.9")
    with engine.connect() as con:
        rows = con.exec_driver_sql("select * from rate_hits").fetchall()
    assert rows and "203.0.113.9" not in str(rows)


def test_session_turns_allow_the_limit_then_refuse() -> None:
    turns = SessionTurns(create_engine("sqlite://"), limit=2)
    assert [turns.hit("s1") for _ in range(3)] == [True, True, False]
    assert turns.hit("s2")


def make_client(guard: InputGuard | None = None) -> tuple[TestClient, FakeChatModel]:
    model = FakeChatModel(script=[])
    app = make_chat_app(model, [])
    if guard is not None:
        app.state.input_guard = guard
    return TestClient(app), model


def post(client: TestClient, question: str, session: str = "s1", **kw: Any) -> Any:
    return client.post("/chat", json={"session_id": session, "question": question}, **kw)


# T9.3
def test_t9_3_61st_request_in_a_minute_from_one_ip_gets_429() -> None:
    engine = memory_engine()
    guard = InputGuard(RateLimiter(engine, per_min=60), SessionTurns(engine, limit=1000))
    client, model = make_client(guard)
    codes = [post(client, OFF_LIMITS, session=f"s{i}").status_code for i in range(61)]
    assert codes[:60] == [200] * 60
    assert codes[60] == 429
    assert post(client, OFF_LIMITS).json() == {"detail": RATE_LIMIT_MESSAGE}
    assert model.calls == 0


def test_31st_turn_in_one_session_gets_429() -> None:
    engine = memory_engine()
    guard = InputGuard(RateLimiter(engine, per_min=1000), SessionTurns(engine, limit=30))
    client, _ = make_client(guard)
    codes = [post(client, OFF_LIMITS, session="same").status_code for _ in range(31)]
    assert codes[:30] == [200] * 30
    assert codes[30] == 429
    assert post(client, OFF_LIMITS, session="same").json() == {"detail": TURN_LIMIT_MESSAGE}
    assert post(client, OFF_LIMITS, session="other").status_code == 200


def test_default_limits_are_60_per_minute_and_30_turns() -> None:
    from app.config import load_settings

    settings = load_settings()
    assert settings.rate_limit_per_min == 60
    assert settings.session_turn_limit == 30
    assert MAX_QUESTION_CHARS == 4000


# T9.4
def test_t9_4_5000_character_input_rejected_before_routing() -> None:
    client, model = make_client()
    response = post(client, "a" * 5000)
    assert response.status_code == 422
    assert model.calls == 0


def test_4000_characters_is_accepted() -> None:
    client, _ = make_client()
    assert post(client, OFF_LIMITS + " " + "a" * (4000 - len(OFF_LIMITS) - 1)).status_code == 200


# Client IP: the header is a setting. Verified on Render by Maaz: production uses
# cf-connecting-ip (set by Cloudflare; a forged one is rejected). The socket peer, used only
# when no header is configured (local runs), is spoofable on Render.
def test_client_ip_is_the_socket_peer_when_no_header_is_set() -> None:
    engine = memory_engine()
    limiter = RateLimiter(engine, per_min=1)
    client, _ = make_client(InputGuard(limiter, SessionTurns(engine, 100)))
    first = post(client, OFF_LIMITS, headers={"X-Forwarded-For": "9.9.9.1"})
    second = post(client, OFF_LIMITS, headers={"X-Forwarded-For": "9.9.9.2"})
    assert (first.status_code, second.status_code) == (200, 429)  # forged header ignored


def test_client_ip_comes_from_the_configured_header() -> None:
    engine = memory_engine()
    guard = InputGuard(RateLimiter(engine, per_min=1), SessionTurns(engine, 100), "X-Test-IP")
    client, _ = make_client(guard)
    assert post(client, OFF_LIMITS, headers={"X-Test-IP": "9.9.9.1"}).status_code == 200
    assert post(client, OFF_LIMITS, headers={"X-Test-IP": "9.9.9.2"}).status_code == 200
    assert post(client, OFF_LIMITS, headers={"X-Test-IP": "9.9.9.1"}).status_code == 429


def request_from(peer: str, headers: dict[str, str]) -> Request:
    return Request({
        "type": "http", "method": "POST", "path": "/chat", "client": (peer, 1234),
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
    })


def test_missing_configured_header_never_falls_back_to_the_peer() -> None:
    """Maaz (Render check): behind Render the socket peer follows a forged X-Forwarded-For, so
    with CLIENT_IP_HEADER set, a request without that header goes to one shared bucket."""
    guard = InputGuard(RateLimiter(memory_engine(), 10), SessionTurns(memory_engine(), 10),
                       "cf-connecting-ip")
    assert guard.client_ip(request_from("1.2.3.4", {})) == UNKNOWN_CLIENT
    assert guard.client_ip(request_from("5.6.7.8", {"cf-connecting-ip": "  "})) == UNKNOWN_CLIENT
    assert guard.client_ip(request_from("1.2.3.4", {"cf-connecting-ip": "9.9.9.9"})) == "9.9.9.9"


def test_requests_without_the_header_share_one_rate_limit_bucket() -> None:
    engine = memory_engine()
    guard = InputGuard(RateLimiter(engine, per_min=2), SessionTurns(engine, 100),
                       "cf-connecting-ip")
    client, _ = make_client(guard)
    forged = [{"X-Forwarded-For": f"9.9.9.{i}"} for i in range(3)]  # different "peers"
    codes = [post(client, OFF_LIMITS, session=f"s{i}", headers=h).status_code
             for i, h in enumerate(forged)]
    assert codes == [200, 200, 429]
    # a request that carries the header has its own bucket
    assert post(client, OFF_LIMITS, headers={"cf-connecting-ip": "8.8.8.8"}).status_code == 200


def test_debug_ip_endpoint_is_gone() -> None:
    from app.main import app

    with TestClient(app) as client:
        assert client.get("/debug/ip").status_code == 404
    assert "debug_echo_ip" not in Settings.model_fields
