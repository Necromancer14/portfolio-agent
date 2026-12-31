"""Module 3 step 5: only the last 3 turns of history reach any model call (T3.6)."""

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from sqlalchemy import create_engine

from app.agents.research import AnswerCache, ResearchAgent, stands_alone
from app.graph.harness import DEFAULT_AGENTS_PATH
from app.graph.supervisor import run_turn
from app.retrieval.chunk import Chunk
from tests.fakes import FakeChatModel, FakeReply, FakeRetriever, make_graph

ANSWER = {
    "status": "answered",
    "claims": [{"text": "He built an invoice agent.", "chunk_ids": ["c-00"]}],
    "follow_ups": [],
}


def chunk() -> Chunk:
    return Chunk(
        id="c-00", source="src", path="README.md", section_path="Doc > Section",
        url="https://example.test/c-00", commit="abc123",
        fetched_at="2026-12-01T00:00:00Z", text="He built an invoice agent.",
    )


def route_reply(route: str) -> FakeReply:
    return FakeReply(text=json.dumps({"route": route}))


def questions_in(messages: list[BaseMessage]) -> list[str]:
    return [str(m.content) for m in messages if isinstance(m, HumanMessage)]


def six_turns(graph: Any, model: FakeChatModel) -> None:
    """Six turns on one session, each routed by the model to refuse (one call each)."""
    model.script.extend(route_reply("refuse") for _ in range(6))
    for i in range(1, 7):
        run_turn(graph, "s1", f"Question number {i}")


def test_t3_6_router_input_has_only_the_last_three_turns() -> None:
    """T3.6: a conversation of 6 turns -> the model input contains only the last 3."""
    model = FakeChatModel(script=[])
    graph = make_graph(model)
    six_turns(graph, model)
    model.script.append(route_reply("refuse"))
    run_turn(graph, "s1", "Question number 7")

    router_input = model.inputs[-1]
    asked = questions_in(router_input)
    assert asked == [f"Question number {i}" for i in (4, 5, 6, 7)]
    assert sum(isinstance(m, AIMessage) for m in router_input) == 3


def test_t3_6_research_input_has_only_the_last_three_turns() -> None:
    model = FakeChatModel(script=[])
    graph = make_graph(model, retriever=FakeRetriever([chunk()]))
    six_turns(graph, model)
    model.script += [route_reply("research"), FakeReply(text=json.dumps(ANSWER))]
    out = run_turn(graph, "s1", "What did he build?")
    assert out["answer"].status == "answered"

    research_input = model.inputs[-1]
    asked = questions_in(research_input)
    assert asked[:3] == [f"Question number {i}" for i in (4, 5, 6)]
    assert "What did he build?" in asked[3]  # the chunks message ends with the question
    assert len(asked) == 4


def test_t3_6_tool_agent_input_has_only_the_last_three_turns(tmp_path: Path) -> None:
    data = yaml.safe_load(DEFAULT_AGENTS_PATH.read_text(encoding="utf-8"))
    prompt = tmp_path / "p.md"
    prompt.write_text("Answer.", encoding="utf-8")
    data["agents"]["github"].update(handler="tools", prompt=str(prompt))
    path = tmp_path / "agents.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")

    model = FakeChatModel(script=[])
    graph = make_graph(model, config_path=path)
    six_turns(graph, model)
    model.script.append(FakeReply(text="Two repos."))
    run_turn(graph, "s1", "Show me his GitHub repos")
    asked = questions_in(model.inputs[-1])
    assert asked == [*(f"Question number {i}" for i in (4, 5, 6)), "Show me his GitHub repos"]


def test_history_in_state_is_kept_to_three_turns() -> None:
    model = FakeChatModel(script=[])
    graph = make_graph(model)
    six_turns(graph, model)
    state = graph.get_state({"configurable": {"thread_id": "s1"}}).values
    assert [t["question"] for t in state["history"]] == [
        f"Question number {i}" for i in (4, 5, 6)
    ]


def test_sessions_do_not_share_history() -> None:
    model = FakeChatModel(script=[route_reply("refuse"), route_reply("refuse")])
    graph = make_graph(model)
    run_turn(graph, "s1", "Question number 1")
    run_turn(graph, "s2", "Question number 2")
    assert questions_in(model.inputs[-1]) == ["Question number 2"]


def test_tool_agent_messages_do_not_carry_over_to_the_next_run(tmp_path: Path) -> None:
    data = yaml.safe_load(DEFAULT_AGENTS_PATH.read_text(encoding="utf-8"))
    prompt = tmp_path / "p.md"
    prompt.write_text("Answer.", encoding="utf-8")
    data["agents"]["github"].update(handler="tools", prompt=str(prompt))
    path = tmp_path / "agents.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")

    model = FakeChatModel(script=[FakeReply(text="First."), FakeReply(text="Second.")])
    graph = make_graph(model, config_path=path)
    run_turn(graph, "s1", "Show me his GitHub repos")
    out = run_turn(graph, "s1", "Which repo is newest on GitHub?")
    assert out["message"] == "Second."
    second_input = model.inputs[-1]
    assert not any(isinstance(m, ToolMessage) for m in second_input)
    assert questions_in(second_input) == [
        "Show me his GitHub repos",
        "Which repo is newest on GitHub?",
    ]


def test_research_skips_the_cache_when_history_is_present() -> None:
    model = FakeChatModel(script=[FakeReply(text=json.dumps(ANSWER)) for _ in range(3)])
    agent = ResearchAgent(
        FakeRetriever([chunk()]), model, cache=AnswerCache(create_engine("sqlite://")),
        index_version="v1",
    )
    history = [{"question": "Who is he?", "answer": "An engineer."}]
    agent.ask("What did he build?", history)
    again = agent.ask("What did he build?", history)
    assert again.cached is False
    assert model.calls == 2  # no cache get or put with history
    agent.ask("What did he build?")  # no history: answered and cached
    assert agent.ask("What did he build?").cached is True
    assert model.calls == 3


@pytest.mark.parametrize(("question", "alone"), [
    ("What did Maaz build at TELUS?", True),
    ("What has Maaz put into production on Azure?", True),
    ("What problem does Invoice Desk solve?", True),
    ("What were the results?", False),
    ("What did he build?", False),
    ("Did he build it with LangGraph?", False),
    ("Which other projects use UiPath?", False),
    ("And what about at TELUS?", False),
    ("What about the Azure project?", False),
    ("Why Azure?", False),
    ("Where does Maaz live?", False),  # only his own name
])
def test_which_questions_stand_alone(question: str, alone: bool) -> None:
    assert stands_alone(question) is alone


def test_a_question_that_stands_alone_is_asked_without_the_earlier_turns() -> None:
    """Live finding: TELUS was "not covered" when it came after a question about Azure."""
    model = FakeChatModel(script=[FakeReply(text=json.dumps(ANSWER)) for _ in range(2)])
    agent = ResearchAgent(
        FakeRetriever([chunk()]), model, cache=AnswerCache(create_engine("sqlite://")),
        index_version="v1",
    )
    history = [{"question": "What runs on Azure?", "answer": "IT support agents."}]
    agent.ask("What did Maaz build at TELUS?", history)
    assert len(questions_in(model.inputs[0])) == 1
    assert agent.ask("What did Maaz build at TELUS?", history).cached is True
    agent.ask("What were the results?", history)
    assert len(questions_in(model.inputs[1])) == 2
