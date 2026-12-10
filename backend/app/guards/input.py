"""Input guard limits (Module 9): input length cap, per-IP rate limit, per-session turn limit.

Counts are stored through SQLAlchemy on DATABASE_URL (SQLite now, Neon in Module 11). The IP
is stored only as a sha256 hash. The client IP comes from CLIENT_IP_HEADER (production:
cf-connecting-ip, verified on Render behind Cloudflare). Without that setting the socket peer is
used, which is spoofable on Render (a forged X-Forwarded-For sets it).
"""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from fastapi import Request
from sqlalchemy import Engine, Integer, String, delete, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from app.agents.research import CONTACT_URL
from app.budget import utc_now

MAX_QUESTION_CHARS = 4000
MAX_JOBMATCH_CHARS = 20000  # a pasted job description (text that matches a jobmatch rule)
UNKNOWN_CLIENT = "unknown"  # one shared rate-limit bucket for requests without a client IP
RATE_LIMIT_MESSAGE = "Too many requests. Please wait a minute and try again."
TURN_LIMIT_MESSAGE = (
    "This conversation has reached its limit. Reload the page to start a new one, or contact "
    f"Maaz directly: {CONTACT_URL}"
)


class Base(DeclarativeBase):
    pass


class RateHit(Base):
    __tablename__ = "rate_hits"

    key: Mapped[str] = mapped_column(String, primary_key=True)  # sha256 of the IP
    window: Mapped[int] = mapped_column(Integer, primary_key=True)  # minutes since epoch
    count: Mapped[int] = mapped_column(Integer, default=0)


class SessionTurn(Base):
    __tablename__ = "session_turns"

    session_id: Mapped[str] = mapped_column(String, primary_key=True)
    count: Mapped[int] = mapped_column(Integer, default=0)


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class RateLimiter:
    """Fixed one-minute windows per key. hit() counts the request and says if it is allowed."""

    def __init__(
        self, engine: Engine, per_min: int, clock: Callable[[], datetime] = utc_now
    ) -> None:
        self._engine = engine
        self._per_min = per_min
        self._clock = clock
        Base.metadata.create_all(engine)

    def hit(self, key: str) -> bool:
        window = int(self._clock().timestamp() // 60)
        hashed = _hash(key)
        with Session(self._engine) as session, session.begin():
            session.execute(delete(RateHit).where(RateHit.window < window))  # old windows
            row = session.get(RateHit, (hashed, window))
            if row is None:
                row = RateHit(key=hashed, window=window, count=0)
                session.add(row)
            row.count += 1
            return row.count <= self._per_min


class SessionTurns:
    """Turns per session id; hit() counts the turn and says if it is allowed."""

    def __init__(self, engine: Engine, limit: int) -> None:
        self._engine = engine
        self._limit = limit
        Base.metadata.create_all(engine)

    def hit(self, session_id: str) -> bool:
        with Session(self._engine) as session, session.begin():
            row = session.scalars(
                select(SessionTurn).where(SessionTurn.session_id == session_id)
            ).first()
            if row is None:
                row = SessionTurn(session_id=session_id, count=0)
                session.add(row)
            row.count += 1
            return row.count <= self._limit


@dataclass
class InputGuard:
    rate: RateLimiter
    turns: SessionTurns
    ip_header: str = ""  # CLIENT_IP_HEADER; empty means the socket peer

    def client_ip(self, request: Request) -> str:
        """The configured header's value. If the header is configured but missing, one shared
        UNKNOWN_CLIENT bucket: never the socket peer, which a forged X-Forwarded-For sets on
        Render. The peer is used only when no header is configured (local runs)."""
        if self.ip_header:
            return request.headers.get(self.ip_header, "").strip() or UNKNOWN_CLIENT
        return request.client.host if request.client is not None else UNKNOWN_CLIENT

    def admit(self, request: Request, session_id: str) -> str | None:
        """None if the request may go on, else the message for a 429. A request refused by
        the IP limit does not use a session turn."""
        if not self.rate.hit(self.client_ip(request)):
            return RATE_LIMIT_MESSAGE
        if not self.turns.hit(session_id):
            return TURN_LIMIT_MESSAGE
        return None
