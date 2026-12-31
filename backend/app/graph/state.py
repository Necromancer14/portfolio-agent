"""Graph state (`RunState`), the history cut, and the SQLite checkpointer."""

import sqlite3
from typing import Annotated, Literal, TypedDict

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver

from app.agents.jobmatch import JobMatch, RequirementMatch
from app.agents.research import Answer, Claim, TraceEvent

MAX_HISTORY_TURNS = 3
# Marker that clears the trace: each run on a thread starts with it, so a thread's trace holds
# only its latest run.
RESET_TRACE = TraceEvent("reset", {})


class Turn(TypedDict):
    question: str
    answer: str


def last_turns(history: list[Turn], n: int = MAX_HISTORY_TURNS) -> list[Turn]:
    return list(history[-n:]) if n > 0 else []


def merge_trace(left: list[TraceEvent], right: list[TraceEvent]) -> list[TraceEvent]:
    """Reducer for `RunState.trace`. A node returns only its new events, which are appended.
    A subgraph that shares the key returns its whole list (the parent's events first), which is
    taken as is, not appended a second time. A list starting with RESET_TRACE replaces it."""
    if right[:1] == [RESET_TRACE]:
        return list(right[1:])
    if left and right[: len(left)] == left:
        return list(right)
    return left + right


class RunState(TypedDict, total=False):
    session_id: str
    question: str
    history: list[Turn]  # last MAX_HISTORY_TURNS turns only
    route: str  # an agent name from agents.yaml, or "refuse"
    route_by: Literal["rule", "model"]
    tool_calls: int  # guard state: capped per agent and by MAX_TOOL_CALLS
    answer: Answer | None
    job_match: JobMatch | None  # the job match table; None on every other route
    message: str | None  # fixed texts (abstain, limit, coming soon) or a tool agent's reply
    trace: Annotated[list[TraceEvent], merge_trace]


# Our own types stored in checkpoints. Listing them keeps deserialization to known types
# (langgraph otherwise allows any type with a warning).
CHECKPOINT_TYPES: list[type] = [Answer, Claim, TraceEvent, JobMatch, RequirementMatch]


def make_checkpointer(con: sqlite3.Connection) -> SqliteSaver:
    """A SQLite checkpointer on `con` (opened with check_same_thread=False; the saver locks)."""
    serde = JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_TYPES)
    return SqliteSaver(con, serde=serde)
