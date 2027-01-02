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
from fastapi.responses import JSONResponse, Response, StreamingResponse
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, StringConstraints

from app.agents.jobmatch import JobMatch
from app.agents.research import ABSTAIN_MESSAGE, Answer, Claim, TraceEvent
from app.api.events import (
    Citation,
    CitationsEvent,
    ErrorEvent,
    EvidenceItem,
    FinalEvent,
    JobMatchEvent,
    JobMatchRow,
    RouteEvent,
    StepEvent,
    TokenEvent,
)
from app.graph.harness import BUDGET_MESSAGE, STUB_MESSAGE
from app.graph.supervisor import answer_text, stream_turn
from app.guards.input import MAX_JOBMATCH_CHARS, MAX_QUESTION_CHARS, InputGuard
from app.guards.output import OutputGuard
from app.guards.redact import TraceGate
from app.guards.topics import TOPIC_REFUSAL, OffLimits, injection_phrases
from app.retrieval.chunk import Chunk

logger = logging.getLogger(__name__)
router = APIRouter()

ERROR_CODE = "model_unavailable"
ERROR_MESSAGE = "The assistant is temporarily unavailable. Please try again in a moment."
WORDS_PER_TOKEN_EVENT = 3

ChunkLookup = Callable[[str], Chunk | None]


class ChatRequest(BaseModel):
    session_id: Annotated[str, StringConstraints(min_length=1, max_length=100)]
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_JOBMATCH_CHARS)
    ]  # the longer cap is for job descriptions; `chat` holds other text to MAX_QUESTION_CHARS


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
        detail = f"{d.get('tokens_in', 0)} in, {d.get('tokens_out', 0)} out tokens"
        if d.get("model"):  # which model answered: Gemini, or the Groq fallback
            detail += f", {d['model']}"
        return StepEvent(name=name, status="done", ms=d.get("latency_ms"), detail=detail)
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
    if message in (STUB_MESSAGE, BUDGET_MESSAGE):
        return "unavailable"
    if message == ABSTAIN_MESSAGE or (answer is not None and answer.status == "abstained"):
        return "abstained"
    return "answered"


def token_pieces(text: str) -> list[str]:
    words = re.findall(r"\S+\s*", text)
    n = WORDS_PER_TOKEN_EVENT
    return ["".join(words[i : i + n]) for i in range(0, len(words), n)]


def numbered_citations(answer: Answer | None, lookup: ChunkLookup) -> dict[str, Citation]:
    """The citation of every chunk the answer cites, by chunk id, numbered in order of first
    use. A chunk that is no longer in the index has none."""
    ids: list[str] = []
    for claim in answer.claims if answer is not None else []:
        ids += [c for c in claim.chunk_ids if c not in ids]
    found = [(cid, chunk) for cid in ids if (chunk := lookup(cid)) is not None]
    return {
        cid: Citation(n=n, title=chunk.section_path, url=chunk.url)
        for n, (cid, chunk) in enumerate(found, start=1)
    }


def evidence_items(claims: list[Claim], citations: dict[str, Citation]) -> list[EvidenceItem]:
    return [
        EvidenceItem(
            text=c.text, sources=sorted({citations[i].n for i in c.chunk_ids if i in citations})
        )
        for c in claims
    ]


def job_match_event(result: JobMatch, citations: dict[str, Citation]) -> JobMatchEvent:
    return JobMatchEvent(
        role_title=result.role_title,
        summary=result.summary,
        matches=[
            JobMatchRow(
                requirement=m.requirement,
                verdict=m.verdict,
                evidence=evidence_items(m.evidence, citations),
            )
            for m in result.matches
        ],
    )


def provider_status(exc: BaseException) -> int | None:
    """The provider's HTTP status from an exception or anything it was raised from (genai's
    APIError carries `.code`; langchain-google-genai re-raises it `from` its own error)."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        for attr in ("code", "status_code"):
            value = getattr(current, attr, None)
            if isinstance(value, int) and 100 <= value <= 599:
                return value
        current = current.__cause__ or current.__context__
    return None


def replace_last_answer(graph: Any, session_id: str, shown: str) -> None:
    """The finish node saved the specialist's answer in the session history. When the output
    guard replaced it, save what the visitor saw instead, so blocked text never reaches the
    model on later turns."""
    config: RunnableConfig = {"configurable": {"thread_id": session_id}}
    history = list(graph.get_state(config).values.get("history", []))
    if history:
        history[-1] = {**history[-1], "answer": shown}
        graph.update_state(config, {"history": history}, as_node="finish")


def run_chat(
    graph: Any,
    lookup: ChunkLookup,
    req: ChatRequest,
    callbacks: list[BaseCallbackHandler] | None = None,
    output_guard: OutputGuard | None = None,
) -> Iterator[BaseModel]:
    started = time.perf_counter()
    route_trace: list[TraceEvent] = []
    agent_trace: list[TraceEvent] = []
    route = ""
    answer: Answer | None = None
    job_match: JobMatch | None = None
    message: str | None = None
    node_start = started
    for node, update in stream_turn(graph, req.session_id, req.question, callbacks):
        if node == "route":
            route = update["route"]
            route_trace = list(update["trace"])
            message = update.get("message")  # over budget: no specialist runs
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
            job_match = update.get("job_match")
            for ev in agent_trace:
                if (step := step_for(ev)) is not None:
                    yield step
            yield StepEvent(name=node, status="done", ms=_ms(node_start))
    text = message if message is not None else answer_text(answer)
    status = status_for(route, answer, message)
    # Module 9: the last output checks run on the final text, before the first token.
    if output_guard is not None and (hit := output_guard.check(route, text)) is not None:
        yield StepEvent(name="guard", status="failed", ms=0, detail=hit.detail)
        if hit.kind == "prompt_leak":
            text, status = ABSTAIN_MESSAGE, "abstained"
        else:
            text, status = TOPIC_REFUSAL, "refused"
        answer, job_match = None, None  # no citations or table for a replaced answer
        replace_last_answer(graph, req.session_id, text)
    citations = numbered_citations(answer, lookup)
    if job_match is not None:
        yield job_match_event(job_match, citations)
    for piece in token_pieces(text):
        yield TokenEvent(text=piece)
    claims = answer.claims if answer is not None and message is None else []
    yield CitationsEvent(
        citations=list(citations.values()), claims=evidence_items(claims, citations)
    )
    tokens = sum(
        int(e.data.get("tokens_in", 0)) + int(e.data.get("tokens_out", 0))
        for e in [*route_trace, *agent_trace]
        if e.kind == "model"
    )
    model_calls = sum(e.kind == "model" for e in [*route_trace, *agent_trace])
    log_turn(route, status, model_calls, traced=bool(callbacks), ms=_ms(started))
    yield FinalEvent(
        status=status,
        tokens=tokens,
        cost_usd=0.0,  # no prices in code (Module 0 decision)
        ms=_ms(started),
    )


def log_turn(route: str, status: str, model_calls: int, traced: bool, ms: int) -> None:
    """Every turn is logged, traced or not (no question or answer text)."""
    logger.info("chat turn: route=%s status=%s model_calls=%d traced=%s ms=%d",
                route or "-", status, model_calls, "yes" if traced else "no", ms)


def refusal_events(label: str) -> Iterator[BaseModel]:
    """An off-limits question: refused by rule before the graph runs (no model call, nothing
    checkpointed). `label` is a topic name or 'blocklist #N', never the term itself."""
    yield RouteEvent(route="refuse", by="rule")
    yield StepEvent(name="guard", status="done", ms=0, detail=f"off-limits: {label}")
    for piece in token_pieces(TOPIC_REFUSAL):
        yield TokenEvent(text=piece)
    yield CitationsEvent(citations=[], claims=[])
    yield FinalEvent(status="refused", tokens=0, cost_usd=0.0, ms=0)


@router.post("/chat")
def chat(body: ChatRequest, request: Request) -> Response:
    graph = request.app.state.graph
    lookup: ChunkLookup = request.app.state.chunk_lookup
    # Both set at startup; a missing guard fails closed (500), never runs unguarded.
    off_limits: OffLimits = request.app.state.off_limits
    input_guard: InputGuard = request.app.state.input_guard
    output_guard: OutputGuard = request.app.state.output_guard

    # Module 4: 4,000 characters, or 20,000 when a jobmatch rule matches. Before the rate
    # limit and routing, like the pydantic cap (T9.4).
    if len(body.question) > MAX_QUESTION_CHARS and not off_limits.is_jobmatch(body.question):
        return JSONResponse(
            status_code=422,
            content={"detail": f"Questions are limited to {MAX_QUESTION_CHARS} characters."},
        )

    if (limited := input_guard.admit(request, body.session_id)) is not None:
        return JSONResponse(status_code=429, content={"detail": limited})

    if names := injection_phrases(body.question):
        logger.warning("injection phrases: %s", ", ".join(names))  # names only, no text
    if (label := off_limits.check(body.question)) is not None:
        log_turn("refuse", "refused", 0, traced=False, ms=0)  # never traced: no model call
        return _stream(sse(e) for e in refusal_events(label))

    # LangSmith tracing through the redacting client: only with LANGSMITH_API_KEY, only for
    # turns that can call a model, and within TRACE_DAILY_CAP. No gate (evals without
    # --trace, tests): no tracing.
    gate: TraceGate | None = getattr(request.app.state, "trace_gate", None)
    callbacks = (gate.callbacks_for(body.question) if gate is not None else []) or None

    def events() -> Iterator[str]:
        try:
            for event in run_chat(graph, lookup, body, callbacks, output_guard):
                yield sse(event)
        except Exception as exc:  # any failure becomes a friendly event, never a raw 500
            status = provider_status(exc)
            # type and status only: the message may hold secrets or provider detail
            logger.error("chat failed: %s (provider status %s)", type(exc).__name__, status,
                         extra={"provider_status": status})
            yield sse(ErrorEvent(code=ERROR_CODE, message=ERROR_MESSAGE))

    return _stream(events())


def _stream(body: Iterator[str]) -> StreamingResponse:
    return StreamingResponse(
        body,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
