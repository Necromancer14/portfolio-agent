from collections.abc import Callable
from datetime import UTC, datetime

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
