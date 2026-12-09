"""Module 3 step 6: every model call is checked against the daily budget before it runs and
charged after it (carried over from Module 2)."""

import json
from pathlib import Path

import pytest
from sqlalchemy import create_engine

from app.budget import Budget, BudgetExceeded
from app.graph.harness import BUDGET_MESSAGE, COMING_SOON_MESSAGE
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


def budget(tmp_path: Path, cap: int) -> Budget:
    return Budget(create_engine(f"sqlite:///{(tmp_path / 'b.db').as_posix()}"), cap)


def test_check_and_record(tmp_path: Path) -> None:
    b = budget(tmp_path, 100)
    b.check()
    b.record(80, 30)  # past the cap: spent tokens are still counted
    assert b.used_today() == 110
    with pytest.raises(BudgetExceeded):
        b.check()


def test_both_model_calls_are_charged_with_their_actual_usage(tmp_path: Path) -> None:
    b = budget(tmp_path, 1000)
    model = FakeChatModel(
        script=[
            FakeReply(text=json.dumps({"route": "research"}), tokens_in=40, tokens_out=5),
            FakeReply(text=json.dumps(ANSWER), tokens_in=100, tokens_out=20),
        ]
    )
    graph = make_graph(model, retriever=FakeRetriever([chunk()]), budget=b)
    out = run_turn(graph, "s1", "What did he build?")
    assert out["answer"].status == "answered"
    assert b.used_today() == 165


def test_over_budget_the_router_is_not_called(tmp_path: Path) -> None:
    b = budget(tmp_path, 100)
    b.record(100, 0)
    model = FakeChatModel(script=[])
    out = run_turn(make_graph(model, budget=b), "s1", "What did he build?")
    assert out["message"] == BUDGET_MESSAGE
    assert model.calls == 0
    assert [e.kind for e in out["trace"]] == ["budget"]


def test_budget_used_up_by_the_router_stops_the_specialist_call(tmp_path: Path) -> None:
    b = budget(tmp_path, 50)
    model = FakeChatModel(
        script=[FakeReply(text=json.dumps({"route": "research"}), tokens_in=40, tokens_out=20)]
    )
    graph = make_graph(model, retriever=FakeRetriever([chunk()]), budget=b)
    out = run_turn(graph, "s1", "What did he build?")
    assert out["message"] == BUDGET_MESSAGE
    assert model.calls == 1  # the router only
    assert out["answer"] is None


def test_rule_routes_to_a_stub_need_no_budget(tmp_path: Path) -> None:
    b = budget(tmp_path, 10)
    b.record(10, 0)
    out = run_turn(make_graph(FakeChatModel(script=[]), budget=b), "s1", "Can I book a call?")
    assert out["message"] == COMING_SOON_MESSAGE
