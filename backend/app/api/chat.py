"""POST /chat: one question in, the plan's SSE events out (Module 8).

Progress events (route, step) stream as the graph runs. The answer text is streamed in token
events only after the specialist has finished, so after its citation and number checks: model
text that has not been checked is never sent."""

import json
import logging
import re
import sqlite3
import time
from collections.abc import Callable, Iterator
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, StringConstraints

from app.agents.research import ABSTAIN_MESSAGE, Answer, TraceEvent
from app.api.events import (
    Citation,
    CitationsEvent,
    ErrorEvent,
    FinalEvent,
    RouteEvent,
    StepEvent,
    TokenEvent,
)
from app.graph.harness import BUDGET_MESSAGE, COMING_SOON_MESSAGE
from app.graph.supervisor import answer_text, stream_turn
from app.retrieval.chunk import Chunk

logger = logging.getLogger(__name__)
router = APIRouter()

ERROR_CODE = "model_unavailable"
ERROR_MESSAGE = "The assistant is temporarily unavailable. Please try again in a moment."
WORDS_PER_TOKEN_EVENT = 3

ChunkLookup = Callable[[str], Chunk | None]


class ChatRequest(BaseModel):
    session_id: Annotated[str, StringConstraints(min_length=1, max_length=100)]
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def make_chunk_lookup(con: sqlite3.Connection) -> ChunkLookup:
    def lookup(chunk_id: str) -> Chunk | None:
        row = con.execute(
            "select id, source, path, section_path, url, commit_sha, fetched_at, text "
            "from chunks where id = ?",
            (chunk_id,),
        ).fetchone()
        return Chunk(*row) if row is not None else None

    return lookup


def sse(event: BaseModel) -> str:
    name = event.model_dump()["event"]
    return f"event: {name}\ndata: {json.dumps(event.model_dump(), ensure_ascii=False)}\n\n"


def _ms(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)


def step_for(event: TraceEvent) -> StepEvent | None:
    """One trace row for a trace event, or None for events with no row (the route event is
    sent as its own event)."""
    d = event.data
    if event.kind == "retrieve":
        found = len(d.get("chunk_ids", []))
        return StepEvent(name="retrieve", status="done", ms=d.get("ms"),
                         detail=f"{found} chunk(s), best cosine {d.get('best_cosine', 0):.2f}")
    if event.kind == "model":
        name = "router" if d.get("node") == "route" else "model"
        return StepEvent(name=name, status="done", ms=d.get("latency_ms"),
                         detail=f"{d.get('tokens_in', 0)} in, {d.get('tokens_out', 0)} out tokens")
    if event.kind == "check":
        detail = f"kept {len(d.get('kept', []))}, dropped {len(d.get('dropped', []))}"
        return StepEvent(name="check", status="done", ms=d.get("ms"), detail=detail)
    if event.kind == "cache":
        return StepEvent(name="cache", status="done", ms=0, detail="answered from cache")
    if event.kind == "tool":
        skipped = d.get("skipped", False)
        return StepEvent(name=f"tool: {d.get('name', '')}", status="failed" if skipped else "done",
                         detail="skipped (limit reached)" if skipped else None)
    if event.kind == "limit":
        return StepEvent(name="limit", status="done", detail="tool-call limit reached")
    if event.kind == "budget":
        return StepEvent(name="budget", status="failed", detail="daily budget used up")
    return None


def new_events(whole: list[TraceEvent], before: list[TraceEvent]) -> list[TraceEvent]:
    """A subgraph returns its whole trace, earlier events first; keep only the new ones."""
    return whole[len(before):] if whole[: len(before)] == before else whole


Status = Literal["answered", "abstained", "refused", "unavailable"]


def status_for(route: str, answer: Answer | None, message: str | None) -> Status:
    if route == "refuse":
        return "refused"
    if message in (COMING_SOON_MESSAGE, BUDGET_MESSAGE):
        return "unavailable"
    if message == ABSTAIN_MESSAGE or (answer is not None and answer.status == "abstained"):
        return "abstained"
    return "answered"


def token_pieces(text: str) -> list[str]:
    words = re.findall(r"\S+\s*", text)
    n = WORDS_PER_TOKEN_EVENT
    return ["".join(words[i : i + n]) for i in range(0, len(words), n)]


def citations_for(answer: Answer | None, lookup: ChunkLookup) -> list[Citation]:
    ids: list[str] = []
    for claim in answer.claims if answer is not None else []:
        ids += [c for c in claim.chunk_ids if c not in ids]
    found = [(cid, lookup(cid)) for cid in ids]
    return [
        Citation(n=n, title=chunk.section_path, url=chunk.url)
        for n, chunk in enumerate((c for _, c in found if c is not None), start=1)
    ]


def run_chat(graph: Any, lookup: ChunkLookup, req: ChatRequest) -> Iterator[BaseModel]:
    started = time.perf_counter()
    route_trace: list[TraceEvent] = []
    agent_trace: list[TraceEvent] = []
    route = ""
    answer: Answer | None = None
    message: str | None = None
    node_start = started
    for node, update in stream_turn(graph, req.session_id, req.question):
        if node == "route":
            route = update["route"]
            route_trace = list(update["trace"])
            yield RouteEvent(route=route or "budget", by=update["route_by"])
            for ev in route_trace:
                if (step := step_for(ev)) is not None:
                    yield step
            if route:
                yield StepEvent(name=route, status="running")
            node_start = time.perf_counter()
        elif node != "finish":
            # the specialist (or the refuse node) has finished: its checks have run
            agent_trace = new_events(list(update.get("trace", route_trace)), route_trace)
            answer, message = update.get("answer"), update.get("message")
            for ev in agent_trace:
                if (step := step_for(ev)) is not None:
                    yield step
            yield StepEvent(name=node, status="done", ms=_ms(node_start))
    text = message if message is not None else answer_text(answer)
    for piece in token_pieces(text):
        yield TokenEvent(text=piece)
    yield CitationsEvent(citations=citations_for(answer, lookup))
    tokens = sum(
        int(e.data.get("tokens_in", 0)) + int(e.data.get("tokens_out", 0))
        for e in [*route_trace, *agent_trace]
        if e.kind == "model"
    )
    yield FinalEvent(
        status=status_for(route, answer, message),
        tokens=tokens,
        cost_usd=0.0,  # no prices in code (Module 0 decision)
        ms=_ms(started),
    )


@router.post("/chat")
def chat(body: ChatRequest, request: Request) -> StreamingResponse:
    graph = request.app.state.graph
    lookup: ChunkLookup = request.app.state.chunk_lookup

    def events() -> Iterator[str]:
        try:
            for event in run_chat(graph, lookup, body):
                yield sse(event)
        except Exception as exc:  # any failure becomes a friendly event, never a raw 500
            logger.error("chat failed: %s", type(exc).__name__)  # type only: no secrets
            yield sse(ErrorEvent(code=ERROR_CODE, message=ERROR_MESSAGE))

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
