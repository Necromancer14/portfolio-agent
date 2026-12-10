"""Research agent: answers only from retrieved chunks, cites a chunk id for every claim, and
abstains when retrieval finds nothing relevant."""

import hashlib
import json
import sqlite3
import time
import unicodedata
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from functools import cache
from pathlib import Path
from typing import Any, Literal, Protocol

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tracers.context import tracing_v2_enabled
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, field_validator
from sqlalchemy import Engine, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from app.budget import BudgetLike, utc_now
from app.config import Settings
from app.guards.output import check_citations, check_numbers
from app.guards.redact import redacting_client
from app.retrieval.chunk import Chunk
from app.retrieval.fuse import Retrieval

MAX_FOLLOW_UPS = 3
PROMPT_FILE = Path(__file__).resolve().parents[1] / "prompts" / "research.md"
# The "Get in touch" section of the live portfolio: <section id="contact"> in index.html at the
# pinned commit (23ddfd6), linked from the page's own nav as href="#contact".
CONTACT_URL = "https://necromancer14.github.io/maazmahmoodfazal-portfolio/#contact"
ABSTAIN_MESSAGE = (
    "I can only answer from Maaz's public portfolio and project write-ups, and they don't "
    f"cover that. You can ask him directly: {CONTACT_URL}"
)


class Claim(BaseModel):
    text: str
    chunk_ids: list[str]  # at least one; an empty list fails the citation check


class Answer(BaseModel):
    status: Literal["answered", "abstained"]
    claims: list[Claim]
    follow_ups: list[str]  # at most MAX_FOLLOW_UPS; extra ones are cut, not rejected

    @field_validator("follow_ups")
    @classmethod
    def _cut_follow_ups(cls, value: list[str]) -> list[str]:
        return value[:MAX_FOLLOW_UPS]


@cache
def system_prompt() -> str:
    return PROMPT_FILE.read_text(encoding="utf-8")


def format_chunks(chunks: list[Chunk]) -> str:
    return "\n\n".join(f"[{c.id}] {c.section_path}\n{c.text}" for c in chunks)


History = Sequence[Mapping[str, object]]  # turns: {"question": str, "answer": str}


def history_messages(history: History) -> list[BaseMessage]:
    """Earlier turns as user and assistant messages. The caller cuts history to the last 3."""
    messages: list[BaseMessage] = []
    for turn in history:
        messages += [HumanMessage(str(turn["question"])), AIMessage(str(turn["answer"]))]
    return messages


def build_messages(
    question: str,
    chunks: list[Chunk],
    history: History = (),
    system: str | None = None,
) -> list[BaseMessage]:
    """System prompt (static), earlier turns if any, then one user message with the chunks and
    the question."""
    body = f"Chunks:\n\n{format_chunks(chunks)}\n\nQuestion: {question}"
    return [
        SystemMessage(system if system is not None else system_prompt()),
        *history_messages(history),
        HumanMessage(body),
    ]


class RetrieverLike(Protocol):
    def retrieve(self, question: str) -> Retrieval: ...


@dataclass(frozen=True)
class TraceEvent:
    """One step of a run, for the UI's trace panel. Kept in the graph state (`RunState.trace`).
    `reset` is a marker the graph uses to clear the trace at the start of a run."""

    kind: Literal[
        "cache", "retrieve", "model", "check", "route", "tool", "limit", "budget", "reset"
    ]
    data: dict[str, Any]


@dataclass
class ResearchReply:
    answer: Answer
    message: str | None = None  # the fixed abstain message, with the contact link
    cached: bool = False
    trace: list[TraceEvent] = field(default_factory=list)


ABSTAINED = Answer(status="abstained", claims=[], follow_ups=[])


def reply_for(answer: Answer, trace: list[TraceEvent], cached: bool = False) -> ResearchReply:
    message = ABSTAIN_MESSAGE if answer.status == "abstained" else None
    return ResearchReply(answer, message, cached, trace)


def _claim_data(claim: Claim, reason: str | None = None) -> dict[str, Any]:
    data: dict[str, Any] = {"text": claim.text, "chunk_ids": claim.chunk_ids}
    if reason is not None:
        data["reason"] = reason
    return data


# ---- answer cache


def normalise_question(question: str) -> str:
    """NFKC, case-folded, single spaces, no trailing ?, ! or full stop."""
    text = " ".join(unicodedata.normalize("NFKC", question).casefold().split())
    return text.rstrip("?!. ")


def index_version(con: sqlite3.Connection) -> str:
    """sha256 of the index's meta table (source commits, extra.md hash, embedding model and
    dimension, chunk count): changes whenever the index is rebuilt from other content."""
    rows = sorted(con.execute("select key, value from meta").fetchall())
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


class _CacheBase(DeclarativeBase):
    pass


class CachedAnswer(_CacheBase):
    __tablename__ = "answer_cache"

    key: Mapped[str] = mapped_column(String, primary_key=True)  # sha256(question, version)
    index_version: Mapped[str] = mapped_column(String)
    answer_json: Mapped[str] = mapped_column(Text)
    created_at: Mapped[str] = mapped_column(String)  # ISO time, UTC


class AnswerCache:
    """Answers by normalised question and index version, kept for `ttl` (default 24 hours)."""

    def __init__(
        self,
        engine: Engine,
        ttl: timedelta = timedelta(hours=24),
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self._engine = engine
        self._ttl = ttl
        self._clock = clock
        _CacheBase.metadata.create_all(engine)

    @staticmethod
    def key(question: str, version: str) -> str:
        return hashlib.sha256(f"{normalise_question(question)}\n{version}".encode()).hexdigest()

    def get(self, question: str, version: str) -> Answer | None:
        with Session(self._engine) as session:
            row = session.get(CachedAnswer, self.key(question, version))
            if row is None:
                return None
            if self._clock() - datetime.fromisoformat(row.created_at) >= self._ttl:
                return None
            return Answer.model_validate_json(row.answer_json)

    def put(self, question: str, version: str, answer: Answer) -> None:
        with Session(self._engine) as session, session.begin():
            session.merge(
                CachedAnswer(
                    key=self.key(question, version),
                    index_version=version,
                    answer_json=answer.model_dump_json(),
                    created_at=self._clock().astimezone(UTC).isoformat(),
                )
            )


# ---- the real model and tracing


def gemini_chat_model(
    settings: Settings,
    max_output_tokens: int | None = None,
    timeout_s: float | None = None,
) -> ChatGoogleGenerativeAI:
    """The production chat model. The model id comes only from GEMINI_MODEL. Temperature 0:
    answers should restate the chunks, not vary. Two retries keep a failing call cheap.
    Per-agent limits (agents.yaml) set max_output_tokens and timeout (fields checked in
    langchain-google-genai 4.5.4 _common.py)."""
    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.gemini_api_key,
        temperature=0,
        max_retries=2,
        max_output_tokens=max_output_tokens,
        timeout=timeout_s,
    )


@contextmanager
def langsmith_tracing(settings: Settings) -> Iterator[None]:
    """Trace model runs to LangSmith inside this block, only if LANGSMITH_API_KEY is set.
    Used by eval tests and manual checks, never by unit tests (their env has no key)."""
    if settings.langsmith_api_key is None:
        yield
        return
    client = redacting_client(settings)  # Module 9: every upload is redacted
    with tracing_v2_enabled(project_name=settings.langsmith_project, client=client):
        yield


# ---- the agent


class ResearchAgent:
    def __init__(
        self,
        retriever: RetrieverLike,
        model: BaseChatModel,
        cache: AnswerCache | None = None,
        index_version: str = "",
        budget: BudgetLike | None = None,
        system: str | None = None,
    ) -> None:
        self._retriever = retriever
        self._model = model
        self._cache = cache
        self._index_version = index_version
        self._budget = budget
        self._system = system

    def ask(self, question: str, history: History = ()) -> ResearchReply:
        """Answer `question`. With earlier turns, the model sees them and the answer cache is
        skipped (its key is the question alone). Raises BudgetExceeded, before any model call,
        when today's budget is used up."""
        cache = self._cache if not history else None
        if cache is not None:
            hit = cache.get(question, self._index_version)
            if hit is not None:
                return reply_for(hit, [TraceEvent("cache", {"hit": True})], cached=True)
        trace: list[TraceEvent] = []
        answer, cacheable = self._answer(question, history, trace)
        if cacheable and cache is not None:
            cache.put(question, self._index_version, answer)
        return reply_for(answer, trace)

    def _answer(
        self, question: str, history: History, trace: list[TraceEvent]
    ) -> tuple[Answer, bool]:
        """The checked answer, and whether it may be cached (not after a parse failure).
        Appends retrieve, model and check events to `trace`. Retrieve, model and check run as
        named runnables, so a LangSmith trace shows them as steps."""
        start = time.perf_counter()
        retrieval: Retrieval = RunnableLambda(self._retriever.retrieve, name="retrieve").invoke(
            question
        )
        trace.append(
            TraceEvent(
                "retrieve",
                {
                    "chunk_ids": [c.id for c in retrieval.chunks],
                    "scores": [asdict(s) for s in retrieval.scores],
                    "best_cosine": retrieval.best_cosine,
                    "ms": round((time.perf_counter() - start) * 1000),
                },
            )
        )
        if not retrieval.chunks:
            return ABSTAINED, True  # nothing relevant: no model call

        # json_schema: Gemini's native structured output (response_json_schema); the fake
        # model ignores it. Checked in langchain-google-genai 4.5.4 chat_models.py.
        structured = self._model.with_structured_output(
            Answer, include_raw=True, method="json_schema"
        ).with_config(run_name="model")
        if self._budget is not None:
            self._budget.check()  # raises BudgetExceeded: no model call
        start = time.perf_counter()
        out = structured.invoke(
            build_messages(question, retrieval.chunks, history, self._system)
        )
        latency_ms = round((time.perf_counter() - start) * 1000)
        raw = out.get("raw") if isinstance(out, dict) else None
        usage = raw.usage_metadata if isinstance(raw, AIMessage) else None
        parsed = out.get("parsed") if isinstance(out, dict) else None
        tokens_in = usage["input_tokens"] if usage else 0
        tokens_out = usage["output_tokens"] if usage else 0
        if self._budget is not None:
            self._budget.record(tokens_in, tokens_out)
        trace.append(
            TraceEvent(
                "model",
                {"tokens_in": tokens_in, "tokens_out": tokens_out, "latency_ms": latency_ms},
            )
        )

        if not isinstance(parsed, Answer):
            bad = {"kept": [], "dropped": [], "error": "unparseable output", "ms": 0}
            trace.append(TraceEvent("check", bad))
            return ABSTAINED, False
        check_start = time.perf_counter()
        checked: tuple[Answer, TraceEvent] = RunnableLambda(_check, name="check").invoke(
            (parsed, retrieval.chunks)
        )
        answer, event = checked
        check_ms = round((time.perf_counter() - check_start) * 1000)
        trace.append(TraceEvent(event.kind, {**event.data, "ms": check_ms}))
        return answer, True


def _check(args: tuple[Answer, list[Chunk]]) -> tuple[Answer, TraceEvent]:
    """Citation and number checks. The answer keeps only grounded claims; none left means
    abstain."""
    parsed, chunks = args
    # The model sees each chunk as section_path plus text, so numbers may come from either.
    texts = {c.id: f"{c.section_path}\n{c.text}" for c in chunks}
    claims = parsed.claims if parsed.status == "answered" else []
    cited = check_citations(claims, texts.keys())
    grounded = check_numbers(cited.kept, texts)
    event = TraceEvent(
        "check",
        {
            "model_status": parsed.status,
            "kept": [_claim_data(c) for c in grounded.kept],
            "dropped": [_claim_data(d.claim, d.reason) for d in cited.dropped + grounded.dropped],
        },
    )
    if not grounded.kept:
        return ABSTAINED, event
    return parsed.model_copy(update={"claims": grounded.kept}), event
