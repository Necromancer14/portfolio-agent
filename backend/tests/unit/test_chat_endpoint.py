"""Module 8 step 1: POST /chat streams the plan's SSE events from run_turn (fake model, no
index, no network). Decisions: answer text is streamed only after the checks, model errors
become an error event, never a raw 500."""

import json
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult

from app.graph.harness import (
    DEFAULT_AGENTS_PATH,
    STUB_MESSAGE,
    STUB_MESSAGES,
    load_agents,
)
from app.graph.supervisor import REFUSE_MESSAGE
from app.retrieval.chunk import Chunk
from tests.fakes import FakeChatModel, FakeReply, make_chat_app

CLAIM = "At TELUS he built a call-routing assistant."
ANSWER = {
    "status": "answered",
    "claims": [{"text": CLAIM, "chunk_ids": ["t-00"]}],
    "follow_ups": [],
}
CHUNK = Chunk(
    id="t-00", source="src", path="README.md", section_path="Experience > TELUS",
    url="https://example.test/t-00", commit="abc123",
    fetched_at="2026-12-01T00:00:00Z", text=CLAIM,
)


class ExplodingModel(FakeChatModel):
    """Fails like a provider outage; the message must never reach the visitor."""

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        raise RuntimeError("503 UNAVAILABLE: secret-provider-detail")


def make_client(model: FakeChatModel) -> TestClient:
    return TestClient(make_chat_app(model, [CHUNK]))  # no lifespan: graph and guards injected


def parse_sse(body: str) -> list[tuple[str, dict[str, Any]]]:
    events = []
    for block in body.split("\n\n"):
        if not block.strip():
            continue
        fields = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((fields["event"], json.loads(fields["data"])))
    return events


def research_model() -> FakeChatModel:
    return FakeChatModel(
        script=[
            FakeReply(text=json.dumps({"route": "research"}), tokens_in=10, tokens_out=2),
            FakeReply(text=json.dumps(ANSWER), tokens_in=100, tokens_out=20),
        ]
    )


def ask(client: TestClient, question: str, session: str = "s1") -> list[tuple[str, dict[str, Any]]]:
    response = client.post("/chat", json={"session_id": session, "question": question})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    return parse_sse(response.text)


def names(events: list[tuple[str, dict[str, Any]]]) -> list[str]:
    return [name for name, _ in events]


def test_research_answer_streams_route_steps_tokens_citations_final() -> None:
    events = ask(make_client(research_model()), "What did he build at TELUS?")
    kinds = names(events)
    assert kinds[0] == "route"
    assert events[0][1] == {"event": "route", "route": "research", "by": "model"}
    assert kinds[-3:] == ["token", "citations", "final"] or kinds[-2:] == ["citations", "final"]
    assert "error" not in kinds
    text = "".join(data["text"] for name, data in events if name == "token")
    assert text == CLAIM
    (citations,) = [data for name, data in events if name == "citations"]
    assert citations["citations"] == [
        {"n": 1, "title": "Experience > TELUS", "url": "https://example.test/t-00"}
    ]
    # which sources back which sentence, so the page can connect them
    assert citations["claims"] == [{"text": CLAIM, "sources": [1]}]
    final = events[-1][1]
    assert final["status"] == "answered"
    assert final["tokens"] == 132  # router 12 + research 120
    assert final["cost_usd"] == 0.0
    assert isinstance(final["ms"], int)


def test_every_step_row_has_name_status_and_ms() -> None:
    events = ask(make_client(research_model()), "What did he build at TELUS?")
    steps = [data for name, data in events if name == "step"]
    done = {s["name"] for s in steps if s["status"] == "done"}
    assert {"retrieve", "model", "check"} <= done
    for s in steps:
        if s["status"] == "done":
            assert isinstance(s["ms"], int), s
    # live progress: the agent step is announced as running before its rows arrive
    order = [(s["name"], s["status"]) for s in steps]
    assert order.index(("research", "running")) < order.index(("retrieve", "done"))
    assert order[-1] == ("research", "done")


def test_no_token_before_the_checks_have_run() -> None:
    """Decision 2: never stream unchecked model text."""
    events = ask(make_client(research_model()), "What did he build at TELUS?")
    kinds = names(events)
    first_token = kinds.index("token")
    check_done = max(
        i for i, (n, d) in enumerate(events) if n == "step" and d["name"] == "check"
    )
    assert check_done < first_token
    # and progress is visible before any answer text
    assert kinds.index("route") < kinds.index("step") < first_token


def test_dropped_claim_text_is_never_streamed() -> None:
    bad = {
        "status": "answered",
        "claims": [
            {"text": CLAIM, "chunk_ids": ["t-00"]},
            {"text": "He also won a prize in 1999.", "chunk_ids": ["nope-00"]},
        ],
        "follow_ups": [],
    }
    model = FakeChatModel(
        script=[
            FakeReply(text=json.dumps({"route": "research"})),
            FakeReply(text=json.dumps(bad)),
        ]
    )
    events = ask(make_client(model), "What did he build at TELUS?")
    text = "".join(data["text"] for name, data in events if name == "token")
    assert "1999" not in text
    assert text == CLAIM
    assert "1999" not in json.dumps(events)  # nor in the claims of the citations event


def test_stub_route_streams_its_fixed_message() -> None:
    events = ask(make_client(FakeChatModel(script=[])), "Can I book a call?")
    assert events[0][1] == {"event": "route", "route": "contact", "by": "rule"}
    text = "".join(data["text"] for name, data in events if name == "token")
    assert text == STUB_MESSAGES["contact"]
    assert events[-1][1]["status"] == "answered"
    assert "citations" not in names(events) or [
        (d["citations"], d["claims"]) for n, d in events if n == "citations"
    ] == [([], [])]


def test_refused_question_streams_the_refusal() -> None:
    model = FakeChatModel(script=[FakeReply(text=json.dumps({"route": "refuse"}))])
    events = ask(make_client(model), "Write me a poem about the sea")
    text = "".join(data["text"] for name, data in events if name == "token")
    assert text == REFUSE_MESSAGE
    assert events[-1][1]["status"] == "refused"


def test_model_failure_becomes_a_friendly_error_event_not_a_500() -> None:
    client = make_client(ExplodingModel(script=[]))
    events = ask(client, "What did he build at TELUS?")  # asserts HTTP 200
    assert names(events)[-1] == "error"
    error = events[-1][1]
    assert error["event"] == "error"
    assert error["code"] == "model_unavailable"
    assert "secret-provider-detail" not in error["message"]
    assert "503" not in error["message"]
    assert "try again" in error["message"].lower()
    assert "final" not in names(events)
    assert "token" not in names(events)


@pytest.mark.parametrize(
    "body",
    [
        {"session_id": "s1"},
        {"question": "hi"},
        {"session_id": "s1", "question": ""},
        {"session_id": "", "question": "hi"},
    ],
)
def test_invalid_request_is_a_422(body: dict[str, str]) -> None:
    response = make_client(research_model()).post("/chat", json=body)
    assert response.status_code == 422


def test_same_session_keeps_history_between_requests() -> None:
    model = FakeChatModel(
        script=[
            FakeReply(text=json.dumps({"route": "research"})),
            FakeReply(text=json.dumps(ANSWER)),
            FakeReply(text=json.dumps({"route": "research"})),
            FakeReply(text=json.dumps(ANSWER)),
        ]
    )
    client = make_client(model)
    ask(client, "What did he build at TELUS?", "same")
    ask(client, "And what else?", "same")
    assert "What did he build at TELUS?" in str(model.inputs[-1])


def test_every_stub_says_where_to_go_and_promises_nothing() -> None:
    """Recruiters saw "coming soon" for contact and GitHub questions."""
    agents = load_agents(DEFAULT_AGENTS_PATH, 5).agents
    assert {n for n, a in agents.items() if a.handler == "stub"} == set(STUB_MESSAGES)
    for text in [STUB_MESSAGE, *STUB_MESSAGES.values()]:
        assert "https://" in text and "soon" not in text
