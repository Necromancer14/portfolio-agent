"""Module 3 step 6: every route end to end with fakes (T3.8), and readable step names."""

import json
from typing import Any
from uuid import UUID

import pytest
from langchain_core.callbacks import BaseCallbackHandler

from app.agents.research import ABSTAIN_MESSAGE, CONTACT_URL
from app.graph.harness import STUB_MESSAGES
from app.graph.supervisor import REFUSE_MESSAGE, ROOT_RUN_NAME, run_turn
from app.retrieval.chunk import Chunk
from tests.fakes import FakeChatModel, FakeReply, FakeRetriever, make_graph

ANSWER = {
    "status": "answered",
    "claims": [{"text": "At TELUS he built a call-routing assistant.", "chunk_ids": ["t-00"]}],
    "follow_ups": ["What results did it get?"],
}


def chunk() -> Chunk:
    return Chunk(
        id="t-00", source="src", path="README.md", section_path="Experience > TELUS",
        url="https://example.test/t-00", commit="abc123",
        fetched_at="2026-12-01T00:00:00Z", text="At TELUS he built a call-routing assistant.",
    )


def route_reply(route: str) -> FakeReply:
    return FakeReply(text=json.dumps({"route": route}))


def kinds(out: dict[str, Any]) -> list[str]:
    return [e.kind for e in out["trace"]]


def route_data(out: dict[str, Any]) -> dict[str, Any]:
    (event,) = [e for e in out["trace"] if e.kind == "route"]
    return dict(event.data)


@pytest.mark.parametrize(
    ("question", "route"),
    [
        ("Show me his GitHub repos", "github"),
        ("Can I check a sample invoice?", "invoice"),
        ("Can I book a call?", "contact"),
    ],
)
def test_t3_8_rule_routes_reach_their_specialist(question: str, route: str) -> None:
    """T3.8: each specialist reached; trace has a route event."""
    model = FakeChatModel(script=[])
    out = run_turn(make_graph(model), "s1", question)
    assert out["route"] == route
    assert route_data(out) == {"route": route, "route_by": "rule"}
    assert out["message"] == STUB_MESSAGES[route]
    assert out["history"][-1] == {"question": question, "answer": STUB_MESSAGES[route]}


def test_t3_8_jobmatch_route_reaches_its_specialist() -> None:
    """jobmatch is real since Module 4: its extractor runs (no requirements found here)."""
    question = "Requirements: Python, LangGraph, 3+ years."
    model = FakeChatModel(script=[FakeReply(text=json.dumps({"requirements": []}))])
    out = run_turn(make_graph(model), "s1", question)
    assert out["route"] == "jobmatch"
    assert route_data(out) == {"route": "jobmatch", "route_by": "rule"}
    assert out["message"] not in STUB_MESSAGES.values()
    assert out["history"][-1]["question"] == "[job description: role not stated, 5 words]"


def test_t3_8_research_route_end_to_end() -> None:
    model = FakeChatModel(script=[route_reply("research"), FakeReply(text=json.dumps(ANSWER))])
    out = run_turn(make_graph(model, retriever=FakeRetriever([chunk()])), "s1",
                   "What did he build at TELUS?")
    assert out["route"] == "research"
    assert route_data(out) == {"route": "research", "route_by": "model"}
    assert kinds(out) == ["route", "model", "retrieve", "model", "check"]
    assert out["answer"].claims[0].chunk_ids == ["t-00"]
    assert out["message"] is None
    assert out["history"][-1]["answer"] == "At TELUS he built a call-routing assistant."


def test_t3_8_research_abstains_when_nothing_is_retrieved() -> None:
    model = FakeChatModel(script=[route_reply("research")])
    out = run_turn(make_graph(model), "s1", "Who won the 1998 World Cup?")
    assert out["answer"].status == "abstained"
    assert out["message"] == ABSTAIN_MESSAGE
    assert model.calls == 1  # the router only: no chunks, no answer call


def test_t3_8_refuse_route_end_to_end() -> None:
    model = FakeChatModel(script=[route_reply("refuse")])
    out = run_turn(make_graph(model), "s1", "Write me a poem about the sea")
    assert out["route"] == "refuse"
    assert route_data(out) == {"route": "refuse", "route_by": "model"}
    assert out["message"] == REFUSE_MESSAGE
    assert CONTACT_URL in REFUSE_MESSAGE  # same anchor as the abstain message
    assert "work, projects and skills" in REFUSE_MESSAGE


def test_trace_holds_only_the_latest_run_of_a_session() -> None:
    model = FakeChatModel(script=[route_reply("refuse")])
    graph = make_graph(model)
    run_turn(graph, "s1", "Can I book a call?")
    out = run_turn(graph, "s1", "Write me a poem")
    assert kinds(out) == ["route", "model"]
    assert out["route"] == "refuse"


class RunNames(BaseCallbackHandler):
    def __init__(self) -> None:
        self.names: list[str] = []

    def on_chain_start(
        self, serialized: dict[str, Any] | None, inputs: Any, *, run_id: UUID, **kwargs: Any
    ) -> None:
        if kwargs.get("name"):
            self.names.append(str(kwargs["name"]))

    def on_chat_model_start(
        self, serialized: dict[str, Any] | None, messages: Any, *, run_id: UUID, **kwargs: Any
    ) -> None:
        if kwargs.get("name"):
            self.names.append(str(kwargs["name"]))


def test_runs_are_named_for_a_readable_trace() -> None:
    model = FakeChatModel(script=[route_reply("research"), FakeReply(text=json.dumps(ANSWER))])
    names = RunNames()
    run_turn(make_graph(model, retriever=FakeRetriever([chunk()])), "s1",
             "What did he build at TELUS?", callbacks=[names])
    assert names.names[0] == ROOT_RUN_NAME
    for step in ("route", "research", "retrieve", "model", "check", "finish"):
        assert step in names.names, step
