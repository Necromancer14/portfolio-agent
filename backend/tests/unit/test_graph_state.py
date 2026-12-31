"""Module 3 step 1: graph state, history cut, trace reducer, SQLite checkpointer."""

import sqlite3
from pathlib import Path

from langgraph.graph import END, START, StateGraph

from app.agents.jobmatch import JobMatch, RequirementMatch
from app.agents.research import Answer, Claim, TraceEvent
from app.graph.state import (
    MAX_HISTORY_TURNS,
    RESET_TRACE,
    RunState,
    Turn,
    last_turns,
    make_checkpointer,
    merge_trace,
)


def turns(n: int) -> list[Turn]:
    return [Turn(question=f"q{i}", answer=f"a{i}") for i in range(1, n + 1)]


def test_last_turns_keeps_only_the_last_three() -> None:
    assert MAX_HISTORY_TURNS == 3
    assert last_turns(turns(6)) == turns(6)[3:]
    assert last_turns(turns(2)) == turns(2)
    assert last_turns([]) == []


def test_trace_reducer_appends_new_events() -> None:
    a, b = TraceEvent("route", {"route": "x"}), TraceEvent("model", {"tokens_in": 1})
    assert merge_trace([a], [b]) == [a, b]


def test_trace_reducer_takes_a_subgraph_list_that_extends_the_current_one() -> None:
    # A subgraph sharing the key returns its whole list (parent events first): no duplicates.
    a, b = TraceEvent("route", {"route": "x"}), TraceEvent("model", {"tokens_in": 1})
    assert merge_trace([a], [a, b]) == [a, b]


def test_trace_reducer_resets_at_the_start_of_a_run() -> None:
    a, b = TraceEvent("route", {"route": "x"}), TraceEvent("model", {"tokens_in": 1})
    assert merge_trace([a], [RESET_TRACE]) == []
    assert merge_trace([a], [RESET_TRACE, b]) == [b]


JOB_MATCH = JobMatch(
    role_title="AI Engineer",
    matches=[RequirementMatch(requirement="Python", verdict="strong",
                              evidence=[Claim(text="He built X.", chunk_ids=["c-00"])])],
    summary="A fit.",
)


def _graph(path: Path) -> object:
    def answer(state: RunState) -> RunState:
        claim = Claim(text="He built X.", chunk_ids=["c-00"])
        return {
            "answer": Answer(status="answered", claims=[claim], follow_ups=[]),
            "job_match": JOB_MATCH,
            "trace": [TraceEvent("route", {"route": "research", "route_by": "rule"})],
        }

    builder = StateGraph(RunState)
    builder.add_node("answer", answer)
    builder.add_edge(START, "answer")
    builder.add_edge("answer", END)
    con = sqlite3.connect(path, check_same_thread=False)
    return builder.compile(checkpointer=make_checkpointer(con))


def test_state_round_trips_through_the_sqlite_checkpointer(tmp_path: Path) -> None:
    db = tmp_path / "checkpoints.db"
    cfg = {"configurable": {"thread_id": "s1"}}
    graph = _graph(db)
    graph.invoke(  # type: ignore[attr-defined]
        {"session_id": "s1", "question": "q", "history": turns(2), "trace": [RESET_TRACE]}, cfg
    )

    reopened = _graph(db)  # a new connection and saver on the same file
    values = reopened.get_state(cfg).values  # type: ignore[attr-defined]
    assert values["history"] == turns(2)
    assert values["answer"] == Answer(
        status="answered", claims=[Claim(text="He built X.", chunk_ids=["c-00"])], follow_ups=[]
    )
    assert values["job_match"] == JOB_MATCH
    assert values["trace"] == [TraceEvent("route", {"route": "research", "route_by": "rule"})]
