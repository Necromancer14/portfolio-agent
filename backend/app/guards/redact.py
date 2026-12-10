"""Trace redactor (Module 9): masks key-shaped strings, emails, configured secret values and
BLOCKLIST names before anything is uploaded to LangSmith.

The redactor is the LangSmith client's `anonymizer`, which the installed client applies to run
inputs, outputs, errors and metadata. Tested both ways: secrets masked, and normal trace fields
(rule names, routes, chunk ids, session UUIDs) left alone. The generic rule needs 32+
characters with upper case, lower case and a digit and no hyphen, so hyphenated ids and
lowercase hex hashes survive.
"""

import logging
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Protocol

import requests
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.tracers.langchain import LangChainTracer
from langsmith import Client
from sqlalchemy import Engine, Integer, String
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from app.budget import utc_now
from app.config import Settings
from app.retrieval.blocklist import Blocklist, parse_terms

if TYPE_CHECKING:
    from app.graph.harness import Rule

logger = logging.getLogger(__name__)

KEY_MASK = "[key]"
EMAIL_MASK = "[email]"
SECRET_MASK = "[secret]"
_MIN_SECRET_LEN = 8  # shorter configured values are not masked by value (too many false hits)

_EDGE_L = r"(?<![A-Za-z0-9_\-])"
_EDGE_R = r"(?![A-Za-z0-9_\-])"
KEY_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/\-]{16,}=*"),
    re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"),  # JWT
    re.compile(_EDGE_L + r"AIza[0-9A-Za-z_\-]{30,}" + _EDGE_R),  # Google API key
    re.compile(_EDGE_L + r"sk-[A-Za-z0-9_\-]{16,}" + _EDGE_R),
    re.compile(_EDGE_L + r"gsk_[A-Za-z0-9]{16,}" + _EDGE_R),  # Groq
    re.compile(_EDGE_L + r"lsv2_[A-Za-z0-9_]{16,}" + _EDGE_R),  # LangSmith
    re.compile(_EDGE_L + r"(?:gh[pousr]_|github_pat_)[A-Za-z0-9_]{20,}" + _EDGE_R),  # GitHub
    re.compile(r"\b\d{6,12}:[A-Za-z0-9_\-]{30,}" + _EDGE_R),  # Telegram bot token
    # generic: 32+ chars with upper, lower and a digit, no hyphen
    re.compile(
        _EDGE_L
        + r"(?=[A-Za-z0-9_+/]*[A-Z])(?=[A-Za-z0-9_+/]*[a-z])(?=[A-Za-z0-9_+/]*\d)"
        + r"[A-Za-z0-9_+/]{32,}=*"
        + _EDGE_R
    ),
]
EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}")


def make_redactor(
    secrets: Iterable[str] = (), blocklist: Blocklist | None = None
) -> Callable[[Any], Any]:
    """A function that returns a copy of a JSON-like value with every string redacted."""
    values = sorted({s for s in secrets if len(s) >= _MIN_SECRET_LEN}, key=len, reverse=True)

    def text(s: str) -> str:
        for value in values:
            s = s.replace(value, SECRET_MASK)
        for pattern in KEY_PATTERNS:
            s = pattern.sub(KEY_MASK, s)
        s = EMAIL_PATTERN.sub(EMAIL_MASK, s)
        if blocklist is not None:
            s = blocklist.redact(s)
        return s

    def walk(value: Any) -> Any:
        if isinstance(value, str):
            return text(value)
        if isinstance(value, dict):
            return {k: walk(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [walk(v) for v in value]
        return value

    return walk


def settings_redactor(settings: Settings) -> Callable[[Any], Any]:
    """The redactor for this app: every configured secret value, and the BLOCKLIST names."""
    secrets = [
        s.get_secret_value()
        for s in (settings.gemini_api_key, settings.groq_api_key, settings.langsmith_api_key)
        if s is not None
    ]
    terms = parse_terms(settings.blocklist.get_secret_value())
    return make_redactor(secrets, Blocklist(terms) if terms else None)


def redacting_client(
    settings: Settings, session: requests.Session | None = None, **kwargs: Any
) -> Client:
    """A LangSmith client that redacts everything it uploads. Needs LANGSMITH_API_KEY."""
    if settings.langsmith_api_key is None:
        raise RuntimeError("LANGSMITH_API_KEY is not set")
    return Client(
        api_key=settings.langsmith_api_key.get_secret_value(),
        anonymizer=settings_redactor(settings),
        session=session,
        **kwargs,
    )


class _TraceBase(DeclarativeBase):
    pass


class TraceDay(_TraceBase):
    """Traced turns per UTC day."""

    __tablename__ = "trace_days"

    day: Mapped[str] = mapped_column(String, primary_key=True)  # ISO date, UTC
    count: Mapped[int] = mapped_column(Integer, default=0)


class TraceCounter:
    """TRACE_DAILY_CAP: at most `cap` traced turns per UTC day. take() claims one slot, or
    returns False (and counts nothing) when the day's cap is reached."""

    def __init__(
        self, engine: Engine, cap: int, clock: Callable[[], datetime] = utc_now
    ) -> None:
        self._engine = engine
        self._cap = cap
        self._clock = clock
        _TraceBase.metadata.create_all(engine)

    def _today(self) -> str:
        return self._clock().astimezone(UTC).date().isoformat()

    def used_today(self) -> int:
        with Session(self._engine) as session:
            row = session.get(TraceDay, self._today())
            return 0 if row is None else row.count

    def take(self) -> bool:
        day = self._today()
        with Session(self._engine) as session, session.begin():
            row = session.get(TraceDay, day)
            if row is None:
                row = TraceDay(day=day, count=0)
                session.add(row)
            if row.count >= self._cap:
                return False
            row.count += 1
            return True


class _AgentLike(Protocol):
    @property
    def handler(self) -> str: ...


class _ConfigLike(Protocol):
    @property
    def agents(self) -> Mapping[str, _AgentLike]: ...


def untraced_routes(config: _ConfigLike) -> set[str]:
    """Routes that make no model call: stubs (fixed text) and the refuse node."""
    return {name for name, agent in config.agents.items() if agent.handler == "stub"} | {
        "refuse"
    }


class TraceGate:
    """Decides per /chat turn whether it is traced. Not traced: no LANGSMITH_API_KEY; a
    question whose routing rule sends it to a route with no model call; or the day's
    TRACE_DAILY_CAP is reached (the turn still runs). Off-limits refusals never reach it.
    Cache hits are still traced: whether the cache answers is known only during the run."""

    def __init__(
        self,
        callbacks: list[BaseCallbackHandler],
        rules: "Sequence[Rule]",
        untraced: set[str],
        counter: TraceCounter,
    ) -> None:
        self.callbacks = callbacks
        self._rules = list(rules)
        self._untraced = untraced
        self.counter = counter

    def callbacks_for(self, question: str) -> list[BaseCallbackHandler]:
        if not self.callbacks:
            return []
        from app.graph.supervisor import match_rule  # lazy: supervisor imports this module

        if match_rule(question, self._rules) in self._untraced:
            return []
        if not self.counter.take():
            logger.info("trace cap reached: turn not traced")
            return []
        return self.callbacks


def trace_callbacks(
    settings: Settings, client: Client | None = None
) -> list[BaseCallbackHandler]:
    """Callbacks that trace a /chat run to LangSmith through the redacting client, or [] when
    LANGSMITH_API_KEY is not set (no tracing)."""
    if settings.langsmith_api_key is None:
        return []
    tracer = LangChainTracer(
        project_name=settings.langsmith_project,
        client=client if client is not None else redacting_client(settings),
    )
    return [tracer]
