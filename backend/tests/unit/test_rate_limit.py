"""Module 9 step 2: cost abuse. Per-IP rate limit (per minute), per-session turn limit (30),
input cap (4,000 characters), all checked before routing. Stored through SQLAlchemy."""

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from app.guards.input import (
    MAX_QUESTION_CHARS,
    RATE_LIMIT_MESSAGE,
    TURN_LIMIT_MESSAGE,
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


# Client IP behind a proxy: the header is a setting, verified on Render by Maaz.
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


@pytest.mark.parametrize("flag", [None, "false"])
def test_debug_ip_echo_is_off_by_default(monkeypatch: pytest.MonkeyPatch, flag: str | None) -> None:
    if flag is not None:
        monkeypatch.setenv("DEBUG_ECHO_IP", flag)
    from app.main import app

    with TestClient(app) as client:
        assert client.get("/debug/ip").status_code == 404


def test_debug_ip_echo_shows_only_ip_headers_when_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEBUG_ECHO_IP", "true")
    from app.main import app

    with TestClient(app) as client:
        body = client.get(
            "/debug/ip", headers={"X-Forwarded-For": "1.1.1.1", "Authorization": "Bearer x"}
        ).json()
    assert body["peer"] == "testclient"
    assert body["headers"]["x-forwarded-for"] == "1.1.1.1"
    assert "authorization" not in body["headers"]
