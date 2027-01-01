"""Research agent: answers only from retrieved chunks, cites a chunk id for every claim, and
abstains when retrieval finds nothing relevant."""

import hashlib
import json
import logging
import re
import sqlite3
import time
import unicodedata
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime, timedelta
from functools import cache
from itertools import zip_longest
from pathlib import Path
from typing import Any, Literal, Protocol

import groq
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.tracers.context import tracing_v2_enabled
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import Engine, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from app.budget import BudgetLike, utc_now
from app.config import Settings
from app.guards.output import (
    LIMIT_CHUNK,
    WORKBAY,
    check_citations,
    check_limits,
    check_numbers,
    check_skills,
    check_wording,
    missing_denial,
    missing_limits,
    third_person,
)
from app.guards.redact import redacting_client
from app.retrieval.chunk import Chunk
from app.retrieval.fuse import Retrieval
from app.retrieval.names import Names, Skills

logger = logging.getLogger(__name__)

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

    @field_validator("chunk_ids")
    @classmethod
    def _bare_ids(cls, value: list[str]) -> list[str]:
        """The prompt shows chunks as `[id]`, and gpt-oss often cites them with the brackets.
        Only the brackets go: the id itself must still match a retrieved chunk."""
        return [i.strip().removeprefix("[").removesuffix("]") for i in value]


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


NO_NAMES = Names()
_REFERS_BACK = frozenset(
    "it its that this those these they them their there then both one ones same other another "
    "more else also instead former latter first second".split()
)
_CONTINUES = re.compile(r"\s*(?:and|but|so|or|what about|how about)\b", re.IGNORECASE)
_HIS_NAMES = frozenset({"Maaz", "Mahmood", "Fazal", "I"})


def stands_alone(question: str, names: Names = NO_NAMES) -> bool:
    """True when the question needs no earlier turn: it names something (one of `names`, in any
    case, or a capitalised word that is not the first word or his own name) and does not refer
    back. Live finding: "What did Maaz build at TELUS?" was answered on its own, but the model
    abstained every time it came after a question about Azure. When unsure this is False, and
    the history is sent."""
    words = re.findall(r"\w+", question)
    if len(words) < 4 or _CONTINUES.match(question):
        return False
    if any(w.lower() in _REFERS_BACK for w in words):
        return False
    if names.in_question(question):
        return True
    return any(w not in _HIS_NAMES and w != w.lower() for w in words[1:])


def topic_of(history: History, names: Names) -> str:
    """What a follow-up such as "What were the results?" is about, as text to search with: the
    questions since the last one that stands alone, plus the projects the last answer names
    when those questions name none."""
    questions: list[str] = []
    for turn in reversed(history):
        questions.insert(0, str(turn["question"]))
        if stands_alone(questions[0], names):
            break
    topic = " ".join(questions)
    if history and not names.projects_in(topic):
        projects = names.projects_in(str(history[-1]["answer"]))
        topic = " ".join([topic, *projects[:2]])
    return topic


# Short questions that miss their chunk: "Where did he study?" scores below the relevance gate, and
# "Is he certified?" finds project pages. The section's own words are added to the search only.
_SECTION_WORDS = (
    # not the certificate of insurance agent
    (re.compile(r"\b(?:certified|certifications?|certificates?\s+(?:does|has)\s+(?:he|maaz))\b",
                re.IGNORECASE), "Certifications and education"),
    (re.compile(r"\b(?:where\s+did\b.*\bstudy|degrees?|universit|graduat|educat)",
                re.IGNORECASE), "Education: degree and university"),
    (re.compile(r"\b(?:job\s+title|employer|(?:current|present)(?:ly)?\s+(?:job|role|position"
                r"|employ\w*|work\w*)|where\s+does\s+(?:he|maaz)\s+work)\b", re.IGNORECASE),
     "Experience: job titles, companies and dates of each role"),
)


def search_text(question: str) -> str:
    """The question, plus the name of the section that answers it when the question is vague."""
    return " ".join([question, *(w for pattern, w in _SECTION_WORDS if pattern.search(question))])


def merge(first: Retrieval, second: Retrieval) -> Retrieval:
    """Two searches as one: all their chunks in turn, without repeats. Cutting the list lost
    the certifications when they were asked for after TELUS."""
    scores = {s.chunk_id: s for r in (second, first) for s in r.scores}
    chunks: dict[str, Chunk] = {}
    for pair in zip_longest(first.chunks, second.chunks):
        for chunk in pair:
            if chunk is not None:
                chunks.setdefault(chunk.id, chunk)
    return Retrieval(
        list(chunks.values()),
        max(first.best_cosine, second.best_cosine),
        [scores[i] for i in chunks if i in scores],
        keyword_only=first.keyword_only or second.keyword_only,
    )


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
    answers should restate the chunks, not vary. max_retries=2 is two attempts in total
    (google-genai counts the first call), each with its own timeout, 1 to 2 s apart.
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


# Groq counts a reasoning model's hidden reasoning as output, so a small cap (the router's 64)
# could be used up before any JSON is written.
GROQ_MIN_OUTPUT_TOKENS = 1024


# Groq's 400 codes for "the model did not write the JSON it was asked for". Seen with strict
# schemas too (first --force-groq run of T3.9), so not a fault in the request.
GROQ_BAD_OUTPUT_CODES = ("output_parse_failed", "json_validate_failed")
GROQ_RETRY_TEMPERATURE = 0.3  # above 0, so the second try is not the same text again


def is_groq_bad_output(exc: groq.BadRequestError) -> bool:
    error = exc.body.get("error") if isinstance(exc.body, dict) else None
    return isinstance(error, dict) and error.get("code") in GROQ_BAD_OUTPUT_CODES


class GroqInput(HumanMessage):
    """A message with a shorter version for Groq's free plan. Only GroqChatModel reads that one;
    any other model gets `content`. Both fields are left out when the message is serialised."""

    groq_text: str = Field(exclude=True)
    groq_max_tokens: int = Field(exclude=True)


def read_groq_input(reply: object) -> bool:
    """Whether the model that wrote `reply` was sent the shorter version."""
    return isinstance(reply, AIMessage) and bool(reply.response_metadata.get("groq_input"))


class GroqChatModel(ChatGroq):
    """ChatGroq that sends the short version of a GroqInput, and asks once more when Groq
    rejects the model's own output. Nothing else is retried: a 429 or "too large" goes straight
    to the friendly error. Groq reports no usage for the rejected try, so the budget is charged
    for the second one only."""

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        last = messages[-1]
        if isinstance(last, GroqInput):
            cap = min(last.groq_max_tokens, self.max_tokens or last.groq_max_tokens)
            short = [*messages[:-1], HumanMessage(last.groq_text)]
            result = self._generate(short, stop, run_manager, **{**kwargs, "max_tokens": cap})
            result.generations[0].message.response_metadata["groq_input"] = True
            return result
        try:
            return super()._generate(messages, stop, run_manager, **kwargs)
        except groq.BadRequestError as exc:
            if not is_groq_bad_output(exc):
                raise
            logger.warning("Groq rejected its model's output; asking once more")
            kwargs["temperature"] = GROQ_RETRY_TEMPERATURE
            return super()._generate(messages, stop, run_manager, **kwargs)


def groq_chat_model(
    settings: Settings,
    max_output_tokens: int | None = None,
    timeout_s: float | None = None,
) -> ChatGroq:
    """The fallback chat model. The model id comes only from GROQ_MODEL, which must be a
    reasoning model that takes `reasoning_effort` (openai/gpt-oss-20b or -120b). No SDK
    retries: a 429 or "too large" from the free plan becomes the friendly error event."""
    if not groq_configured(settings):
        raise RuntimeError("GROQ_API_KEY and GROQ_MODEL are not both set")
    return GroqChatModel(
        model=settings.groq_model or "",
        api_key=settings.groq_api_key,
        temperature=0,
        max_retries=0,
        max_tokens=max(max_output_tokens, GROQ_MIN_OUTPUT_TOKENS) if max_output_tokens else None,
        timeout=timeout_s,
        reasoning_effort="low",
        model_kwargs={"include_reasoning": False},
    )


def groq_configured(settings: Settings) -> bool:
    key = settings.groq_api_key
    return bool(settings.groq_model and key is not None and key.get_secret_value())


def chat_model(
    settings: Settings,
    max_output_tokens: int | None = None,
    timeout_s: float | None = None,
) -> BaseChatModel:
    """Gemini, with Groq behind it when GROQ_API_KEY and GROQ_MODEL are both set."""
    primary = gemini_chat_model(settings, max_output_tokens, timeout_s)
    if not groq_configured(settings):
        return primary
    fallback = groq_chat_model(settings, max_output_tokens, timeout_s)
    return FallbackChatModel(primary=primary, fallback=fallback)


def outage_status(exc: BaseException) -> int | str | None:
    """The status of a 5xx or a 429 (Gemini's free limit is used up), or the class name of a
    timeout or failed connection; None for anything else. No other 4xx: those are our request or
    key. google-genai uses httpx or its fork httpx2, so those classes are matched by name."""
    from app.api.chat import provider_status  # lazy: chat imports this module

    status = provider_status(exc)
    if status is not None:
        return status if status >= 500 or status == 429 else None
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        for cls in type(current).__mro__:
            if cls.__module__.split(".")[0] in ("httpx", "httpx2") and cls.__name__ in (
                "TimeoutException", "ConnectError"
            ):
                return cls.__name__
        current = current.__cause__ or current.__context__
    return None


def answered_by(reply: object) -> dict[str, str]:
    """{"model": name} for a `model` trace event, or {} when the reply does not name one."""
    name = reply.response_metadata.get("model_name") if isinstance(reply, AIMessage) else None
    return {"model": str(name)} if name else {}


class FallbackChatModel(BaseChatModel):
    """Sends each call to `primary` and, only when that is an outage, the same call to
    `fallback`. Callers check the budget before the call and charge the reply's own usage, and
    every output check runs on the reply, whichever model wrote it."""

    primary: BaseChatModel
    fallback: BaseChatModel

    @property
    def _llm_type(self) -> str:
        return "fallback-chat-model"

    def _either(
        self, primary: Runnable[Any, Any], fallback: Runnable[Any, Any]
    ) -> Runnable[Any, Any]:
        def run(messages: Any) -> Any:
            try:
                return primary.invoke(messages)
            except Exception as exc:
                status = outage_status(exc)
                if status is None:
                    raise
                # type and status only: the message may hold provider detail
                logger.warning("primary model failed: %s (provider status %s); using the fallback",
                               type(exc).__name__, status)
                return fallback.invoke(messages)

        return RunnableLambda(run)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        if stop is not None:
            kwargs["stop"] = stop
        model = self._either(self.primary.bind(**kwargs), self.fallback.bind(**kwargs))
        return ChatResult(generations=[ChatGeneration(message=model.invoke(messages))])

    def bind_tools(self, tools: Any, **kwargs: Any) -> Runnable[LanguageModelInput, AIMessage]:
        return self._either(
            self.primary.bind_tools(tools, **kwargs), self.fallback.bind_tools(tools, **kwargs)
        )

    def with_structured_output(
        self, schema: Any, *, include_raw: bool = False, **kwargs: Any
    ) -> Runnable[LanguageModelInput, Any]:
        """`strict` goes to the fallback only: Groq then guarantees JSON that fits the schema."""
        return self._either(
            self.primary.with_structured_output(schema, include_raw=include_raw, **kwargs),
            self.fallback.with_structured_output(
                schema, include_raw=include_raw, strict=True, **kwargs
            ),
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
        names: Names = NO_NAMES,
    ) -> None:
        self._retriever = retriever
        self._model = model
        self._cache = cache
        self._index_version = index_version
        self._budget = budget
        self._system = system
        self._names = names

    def ask(self, question: str, history: History = ()) -> ResearchReply:
        """Answer `question`. A question that stands alone is answered without the earlier turns.
        Any other sees them, and skips the answer cache (its key is the question alone).
        Raises BudgetExceeded, before any model call, when today's budget is used up."""
        if stands_alone(question, self._names):
            history = ()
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

    def _retrieve(self, args: tuple[str, History]) -> Retrieval:
        """A follow-up is searched with its topic and by itself: it may also be a new topic. When
        the topic names a project, the write-ups of other projects are left out: live, "What were
        the results?" after TELUS listed the figures of four projects as one."""
        question, history = args
        alone = self._retriever.retrieve(search_text(question))
        if not history:
            return alone
        topic = topic_of(history, self._names)
        both = f"{topic} {question}"
        found = merge(self._retriever.retrieve(both), alone)
        projects = self._names.projects_in(both)  # "what about Invoice Desk?" names a new one
        if not projects:
            return found
        chunks = [c for c in found.chunks if not self._names.is_other_project(c, projects)]
        ids = {c.id for c in chunks}
        return replace(found, chunks=chunks, scores=[s for s in found.scores if s.chunk_id in ids])

    def _answer(
        self, question: str, history: History, trace: list[TraceEvent]
    ) -> tuple[Answer, bool]:
        """The checked answer, and whether it may be cached (not after a parse failure or a
        keyword-only search).
        Appends retrieve, model and check events to `trace`. Retrieve, model and check run as
        named runnables, so a LangSmith trace shows them as steps."""
        start = time.perf_counter()
        retrieval: Retrieval = RunnableLambda(self._retrieve, name="retrieve").invoke(
            (question, history)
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
            return ABSTAINED, not retrieval.keyword_only  # nothing relevant: no model call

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
                {"tokens_in": tokens_in, "tokens_out": tokens_out, "latency_ms": latency_ms,
                 **answered_by(raw)},
            )
        )

        if not isinstance(parsed, Answer):
            bad = {"kept": [], "dropped": [], "error": "unparseable output", "ms": 0}
            trace.append(TraceEvent("check", bad))
            return ABSTAINED, False
        check_start = time.perf_counter()
        checked: tuple[Answer, TraceEvent] = RunnableLambda(_check, name="check").invoke(
            (parsed, retrieval.chunks, question, self._names.skills)
        )
        answer, event = checked
        check_ms = round((time.perf_counter() - check_start) * 1000)
        trace.append(TraceEvent(event.kind, {**event.data, "ms": check_ms}))
        return answer, not retrieval.keyword_only


def with_limits(claims: Sequence[Claim], dropped: Sequence[Claim] = ()) -> list[Claim]:
    """The claims, plus Maaz's limit for each topic (Kubernetes, Workbay) they mention without
    it. When every claim said too much and was dropped, the limit alone is the answer."""
    said = " ".join(c.text for c in claims)
    text = said or " ".join(c.text for c in dropped)
    return [
        *claims, *(Claim(text=t, chunk_ids=[LIMIT_CHUNK]) for t in missing_limits(text, said))
    ]


def _with_source(claim: Claim, texts: Mapping[str, str]) -> Claim:
    """The claim, citing one more retrieved chunk when that chunk has the count in words that the
    cited ones lack: "two working agents" is in another Workbay section than the rest."""
    missing = [d.reason.split(": ")[1] for d in check_numbers([claim], texts).dropped]
    if not missing or re.search(r"\d", missing[0]):
        return claim
    for cid in texts:
        more = Claim(text=claim.text, chunk_ids=[*claim.chunk_ids, cid])
        if check_numbers([more], texts).kept:
            return more
    return claim


_TRY = re.compile(r"\b(?:try|see|demo|link|visit)\b", re.IGNORECASE)
_DEMO_URL = re.compile(r"https://workbay-demo\.pages\.dev")


def _demo_link(question: str, claims: Sequence[Claim], texts: Mapping[str, str]) -> list[Claim]:
    """The address of the Workbay demo, when the question asks to try it and no claim gives it."""
    said = " ".join(c.text for c in claims)
    if not (WORKBAY.search(question) and _TRY.search(question) and WORKBAY.search(said)):
        return []
    found = [(cid, m[0]) for cid, text in texts.items() if (m := _DEMO_URL.search(text))]
    if not found or found[0][1] in said:
        return []
    return [Claim(text=f"The demo is at {found[0][1]}.", chunk_ids=[found[0][0]])]


def _check(args: tuple[Answer, list[Chunk], str, Skills]) -> tuple[Answer, TraceEvent]:
    """Citation, number, skill and limit checks. The answer keeps only grounded claims; none left
    means abstain."""
    parsed, chunks, question, skills = args
    # The model sees each chunk as section_path plus text, so numbers may come from either.
    texts = {c.id: f"{c.section_path}\n{c.text}" for c in chunks}
    claims = parsed.claims if parsed.status == "answered" else []
    cited = check_citations(claims, texts.keys())
    grounded = check_numbers([_with_source(c, texts) for c in cited.kept], texts)
    worded = check_wording(grounded.kept)
    linked = check_skills(worded.kept, skills)
    limited = check_limits(linked.kept)
    kept = with_limits(
        [Claim(text=third_person(c.text), chunk_ids=c.chunk_ids) for c in limited.kept],
        [d.claim for d in limited.dropped],
    )
    kept += _demo_link(question, kept, texts)
    said = " ".join(c.text for c in kept)
    kept += [Claim(text=t, chunk_ids=[LIMIT_CHUNK]) for t in missing_denial(question, said)]
    dropped = (cited.dropped + grounded.dropped + worded.dropped + linked.dropped
               + limited.dropped)
    event = TraceEvent(
        "check",
        {
            "model_status": parsed.status,
            "kept": [_claim_data(c) for c in kept],
            "dropped": [_claim_data(d.claim, d.reason) for d in dropped],
        },
    )
    if not kept:
        return ABSTAINED, event
    return parsed.model_copy(update={"claims": kept}), event
