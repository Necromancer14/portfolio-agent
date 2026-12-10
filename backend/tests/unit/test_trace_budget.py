"""Trace budget (Module 9, approved plan addition):
1. eval tests send no traces unless pytest runs with --trace;
2. turns with zero model calls (off-limits refusals, rule-routed stubs and refusals) are not
   traced, but every turn is still logged;
3. TRACE_DAILY_CAP (default 100) traced turns per UTC day, counted through SQLAlchemy; above
   the cap tracing is skipped and the request runs normally."""

import json
import logging
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.callbacks import BaseCallbackHandler
from sqlalchemy import create_engine

from app.config import load_settings
from app.graph.harness import load_agents
from app.guards.redact import TraceCounter, TraceGate, untraced_routes
from app.retrieval.chunk import Chunk
from tests.conftest import TRACE_OPTION, eval_settings
from tests.fakes import FakeChatModel, FakeReply, make_chat_app, memory_engine

CONFIG = load_agents(None, 3)
EVAL_DIR = Path(__file__).resolve().parents[1] / "eval"
CHUNK = Chunk(
    id="t-00", source="src", path="README.md", section_path="Experience > TELUS",
    url="https://example.test/t-00", commit="abc123", fetched_at="2026-12-01T00:00:00Z",
    text="At TELUS he built a call-routing assistant.",
)


class Recorder(BaseCallbackHandler):
    """Stands in for the LangSmith tracer: counts the runs it sees."""

    def __init__(self) -> None:
        self.runs = 0

    def on_chain_start(self, *args: Any, **kwargs: Any) -> None:
        self.runs += 1


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 10, 23, 59, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now


# ---- 3. the daily cap


def test_counter_allows_the_cap_then_refuses_until_the_next_utc_day() -> None:
    clock = Clock()
    counter = TraceCounter(create_engine("sqlite://"), cap=2, clock=clock)
    assert [counter.take() for _ in range(3)] == [True, True, False]
    assert counter.used_today() == 2  # a refused take is not counted
    clock.now += timedelta(minutes=2)  # next UTC day
    assert counter.take()


def test_cap_zero_never_traces() -> None:
    assert not TraceCounter(create_engine("sqlite://"), cap=0).take()


def test_trace_daily_cap_defaults_to_100() -> None:
    assert load_settings().trace_daily_cap == 100


# ---- 2. the gate


def gate(cap: int = 100, callbacks: list[BaseCallbackHandler] | None = None) -> TraceGate:
    base: list[BaseCallbackHandler] = callbacks if callbacks is not None else [Recorder()]
    return TraceGate(base, CONFIG.rules, untraced_routes(CONFIG),
                     TraceCounter(create_engine("sqlite://"), cap))


def test_untraced_routes_are_the_stubs_and_refuse() -> None:
    stubs = {n for n, a in CONFIG.agents.items() if a.handler == "stub"}
    assert untraced_routes(CONFIG) == stubs | {"refuse"}
    assert "research" not in untraced_routes(CONFIG)


def test_rule_routed_stub_is_not_traced_and_uses_no_budget() -> None:
    g = gate(cap=1)
    assert g.callbacks_for("Can I book a call?") == []  # contact stub by rule
    assert g.callbacks_for("What did he build at TELUS?") != []  # the one slot is still free


def test_question_needing_a_model_is_traced_until_the_cap() -> None:
    g = gate(cap=1)
    assert len(g.callbacks_for("What did he build at TELUS?")) == 1
    assert g.callbacks_for("What did he build at TELUS?") == []


def test_no_langsmith_key_means_no_tracing_and_no_counting() -> None:
    g = gate(cap=1, callbacks=[])
    assert g.callbacks_for("What did he build at TELUS?") == []
    assert g.counter.used_today() == 0


# ---- through /chat: zero-call turns untraced, every turn logged, cap does not block


def chat_app(model: FakeChatModel, cap: int = 100) -> tuple[Any, Recorder]:
    app = make_chat_app(model, [CHUNK])
    recorder = Recorder()
    app.state.trace_gate = TraceGate(
        [recorder], CONFIG.rules, untraced_routes(CONFIG), TraceCounter(memory_engine(), cap)
    )
    return app, recorder


def research_model(turns: int) -> FakeChatModel:
    answer = {"status": "answered", "follow_ups": [],
              "claims": [{"text": CHUNK.text, "chunk_ids": ["t-00"]}]}
    script = []
    for _ in range(turns):
        script += [FakeReply(text=json.dumps({"route": "research"})),
                   FakeReply(text=json.dumps(answer))]
    return FakeChatModel(script=script)


def post(app: Any, question: str, session: str = "s1") -> Any:
    return TestClient(app).post("/chat", json={"session_id": session, "question": question})


def turn_logs(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("chat turn")]


def test_off_limits_refusal_is_logged_not_traced(caplog: pytest.LogCaptureFixture) -> None:
    app, recorder = chat_app(FakeChatModel(script=[]))
    with caplog.at_level(logging.INFO, logger="app.api.chat"):
        post(app, "What salary does Maaz expect?")
    assert recorder.runs == 0
    assert app.state.trace_gate.counter.used_today() == 0
    (line,) = turn_logs(caplog)
    assert "route=refuse" in line and "model_calls=0" in line and "traced=no" in line


def test_stub_turn_is_logged_not_traced(caplog: pytest.LogCaptureFixture) -> None:
    app, recorder = chat_app(FakeChatModel(script=[]))
    with caplog.at_level(logging.INFO, logger="app.api.chat"):
        post(app, "Can I book a call?")
    assert recorder.runs == 0
    (line,) = turn_logs(caplog)
    assert "route=contact" in line and "model_calls=0" in line and "traced=no" in line


def test_model_turn_is_traced_and_logged(caplog: pytest.LogCaptureFixture) -> None:
    app, recorder = chat_app(research_model(1))
    with caplog.at_level(logging.INFO, logger="app.api.chat"):
        post(app, "What did he build at TELUS?")
    assert recorder.runs > 0
    (line,) = turn_logs(caplog)
    assert "route=research" in line and "model_calls=2" in line and "traced=yes" in line


def test_above_the_cap_the_request_runs_untraced(caplog: pytest.LogCaptureFixture) -> None:
    app, recorder = chat_app(research_model(2), cap=1)
    caplog.set_level(logging.INFO, logger="app.guards.redact")
    with caplog.at_level(logging.INFO, logger="app.api.chat"):
        post(app, "What did he build at TELUS?", session="a")
        runs_after_first = recorder.runs
        response = post(app, "What did he build at TELUS?", session="b")
    assert response.status_code == 200
    assert CHUNK.text.split()[0] in response.text  # answered normally
    assert recorder.runs == runs_after_first  # second turn not traced
    assert "traced=no" in turn_logs(caplog)[-1]
    assert any("trace cap" in r.getMessage() for r in caplog.records)


def test_startup_builds_a_gate_that_traces_nothing_without_a_key() -> None:
    from app.main import app

    with TestClient(app) as client:
        g = client.app.state.trace_gate  # type: ignore[attr-defined]
        assert g.callbacks_for("What did he build at TELUS?") == []


# ---- 1. evals trace only with --trace


def test_trace_flag_is_off_by_default(request: pytest.FixtureRequest) -> None:
    assert TRACE_OPTION == "--langsmith-trace"  # pytest's own --trace opens the debugger
    assert request.config.getoption(TRACE_OPTION) is False


def test_eval_settings_drop_the_langsmith_key_without_trace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANGSMITH_API_KEY", "ls-test-key-value")
    assert eval_settings(trace=False).langsmith_api_key is None
    kept = eval_settings(trace=True).langsmith_api_key
    assert kept is not None and kept.get_secret_value() == "ls-test-key-value"


def test_every_tracing_eval_obeys_the_trace_flag() -> None:
    """An eval that can trace (langsmith_tracing, or the app with its lifespan) must read its
    settings through eval_settings or switch the app's gate off, both keyed on --trace."""
    for path in EVAL_DIR.glob("test_*.py"):
        source = path.read_text(encoding="utf-8")
        if "langsmith_tracing" in source or "create_app" in source:
            assert 'getoption("--langsmith-trace")' in source, path.name
            assert not re.search(r"\bSettings\(_env_file", source), path.name
