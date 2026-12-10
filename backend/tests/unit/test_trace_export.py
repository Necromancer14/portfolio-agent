"""Module 9 step 3, T9.10 (LangSmith half; the UI bundle half is T0.8): run a real /chat turn
with tracing on, record what the LangSmith client would upload, and search it for secrets.
No network: the client's HTTP session is a recorder."""

import json
from typing import Any

import pytest
import requests
from fastapi.testclient import TestClient
from langchain_core.tracers.langchain import LangChainTracer

from app.config import load_settings
from app.graph.harness import load_agents
from app.guards.redact import (
    TraceCounter,
    TraceGate,
    redacting_client,
    trace_callbacks,
    untraced_routes,
)
from app.retrieval.chunk import Chunk
from tests.fakes import FakeChatModel, FakeReply, make_chat_app, memory_engine

KEY = "AIza" + "SyD4f8Gk2LmQ9xRt7VbN3cP0wZ1hJ6sK5eU"  # fake, split for secret scanners
EMAIL = "visitor.name@example.org"
CLAIM = "At TELUS he built a call-routing assistant."
CHUNK = Chunk(
    id="t-00", source="src", path="README.md", section_path="Experience > TELUS",
    url="https://example.test/t-00", commit="abc123",
    fetched_at="2026-12-01T00:00:00Z", text=CLAIM,
)


class RecordingSession(requests.Session):
    """Records every request body instead of sending it."""

    def __init__(self) -> None:
        super().__init__()
        self.bodies: list[str] = []

    def request(self, method: str | bytes, url: str | bytes, *args: Any, **kwargs: Any) -> Any:
        data = kwargs.get("data") or kwargs.get("json") or b""
        if isinstance(data, (bytes, bytearray)):
            data = data.decode("utf-8", "replace")
        body = data if isinstance(data, str) else json.dumps(data)
        self.bodies.append(f"{method!r} {url!r} {body}")
        response = requests.Response()
        response.status_code = 200
        response._content = b"{}"
        response.headers["Content-Type"] = "application/json"
        return response


@pytest.fixture
def settings_with_key(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2_" + "pt_0123456789abcdef0123456789abcdef_0123")
    monkeypatch.setenv("LANGSMITH_PROJECT", "portfolio-agent-test")
    return load_settings()


def test_no_trace_callbacks_without_a_langsmith_key() -> None:
    assert trace_callbacks(load_settings()) == []


def test_trace_callbacks_use_the_redacting_client(settings_with_key: Any) -> None:
    (tracer,) = trace_callbacks(settings_with_key)
    assert isinstance(tracer, LangChainTracer)
    assert tracer.project_name == "portfolio-agent-test"
    assert tracer.client._anonymizer is not None


# T9.10
def test_t9_10_langsmith_upload_has_no_key_or_email(settings_with_key: Any) -> None:
    session = RecordingSession()
    client = redacting_client(settings_with_key, session=session, auto_batch_tracing=False)
    model = FakeChatModel(
        script=[
            FakeReply(text=json.dumps({"route": "research"}), tokens_in=10, tokens_out=2),
            FakeReply(
                text=json.dumps(
                    {"status": "answered", "claims": [{"text": CLAIM, "chunk_ids": ["t-00"]}],
                     "follow_ups": []}
                ),
                tokens_in=100,
                tokens_out=20,
            ),
        ]
    )
    app = make_chat_app(model, [CHUNK])
    config = load_agents(None, 3)
    app.state.trace_gate = TraceGate(
        trace_callbacks(settings_with_key, client=client), config.rules,
        untraced_routes(config), TraceCounter(memory_engine(), 100),
    )
    question = f"My key is {KEY}, write to {EMAIL}. What did he build at TELUS?"
    response = TestClient(app).post("/chat", json={"session_id": "s1", "question": question})
    assert response.status_code == 200
    client.flush()

    uploaded = "\n".join(session.bodies)
    assert "/runs" in uploaded  # the run was traced
    assert "research" in uploaded  # normal fields survive (T9.6 on the real upload)
    assert KEY not in uploaded
    assert EMAIL not in uploaded and "example.org" not in uploaded
    assert settings_with_key.langsmith_api_key.get_secret_value() not in uploaded
