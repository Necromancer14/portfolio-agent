from collections.abc import Callable
from datetime import UTC, datetime
from typing import Protocol

from sqlalchemy import Engine, Float, Integer, String, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column


class BudgetExceeded(Exception):
    """Raised when a call would take today's tokens above the daily budget."""


class Base(DeclarativeBase):
    pass


class Usage(Base):
    """One row per UTC day."""

    __tablename__ = "usage"

    day: Mapped[str] = mapped_column(String, primary_key=True)  # ISO date, UTC
    tokens_in: Mapped[int] = mapped_column(Integer, default=0)
    tokens_out: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)


def utc_now() -> datetime:
    return datetime.now(UTC)


class BudgetLike(Protocol):
    """What model-calling code needs: check before a call, record after it."""

    def check(self) -> None: ...

    def record(self, tokens_in: int, tokens_out: int, cost_usd: float = 0.0) -> None: ...


class Budget:
    """Daily token budget. The cap is on tokens; cost is recorded as given."""

    def __init__(
        self,
        engine: Engine,
        daily_budget: int,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self._engine = engine
        self._daily_budget = daily_budget
        self._clock = clock
        Base.metadata.create_all(engine)

    def _today(self) -> str:
        return self._clock().astimezone(UTC).date().isoformat()

    def used_today(self) -> int:
        """Tokens (in + out) recorded today."""
        with Session(self._engine) as session:
            row = session.get(Usage, self._today())
            return 0 if row is None else row.tokens_in + row.tokens_out

    def check(self) -> None:
        """Before a model call: raise BudgetExceeded if today's tokens already reach the cap."""
        if self.used_today() >= self._daily_budget:
            raise BudgetExceeded(f"Daily token budget of {self._daily_budget} is used up")

    def record(self, tokens_in: int, tokens_out: int, cost_usd: float = 0.0) -> None:
        """After a model call: add its actual usage, even past the cap (the tokens are spent;
        the next check() then refuses). No prices in code: cost is passed in."""
        day = self._today()
        with Session(self._engine) as session, session.begin():
            row = session.scalars(select(Usage).where(Usage.day == day).with_for_update()).first()
            if row is None:
                row = Usage(day=day, tokens_in=0, tokens_out=0, cost_usd=0.0)
                session.add(row)
            row.tokens_in += tokens_in
            row.tokens_out += tokens_out
            row.cost_usd += cost_usd

    def charge(self, tokens_in: int, tokens_out: int, cost_usd: float) -> None:
        """Add one call to today's usage, or raise BudgetExceeded and record nothing."""
        day = self._clock().astimezone(UTC).date().isoformat()
        with Session(self._engine) as session, session.begin():
            row = session.scalars(select(Usage).where(Usage.day == day).with_for_update()).first()
            if row is None:
                row = Usage(day=day, tokens_in=0, tokens_out=0, cost_usd=0.0)
                session.add(row)
            if row.tokens_in + row.tokens_out + tokens_in + tokens_out > self._daily_budget:
                raise BudgetExceeded(
                    f"Daily token budget of {self._daily_budget} would be exceeded"
                )
            row.tokens_in += tokens_in
            row.tokens_out += tokens_out
            row.cost_usd += cost_usd
