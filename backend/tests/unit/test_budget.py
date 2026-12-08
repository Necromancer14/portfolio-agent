from datetime import UTC, datetime
from pathlib import Path

import pytest
from sqlalchemy import Engine, create_engine, select
from sqlalchemy.orm import Session

from app.budget import Budget, BudgetExceeded, Usage

BUDGET = 1000


class FakeClock:
    """Settable clock so tests never use real time."""

    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


@pytest.fixture
def engine(tmp_path: Path) -> Engine:
    return create_engine(f"sqlite:///{tmp_path / 'test.db'}")


def _rows(engine: Engine) -> dict[str, Usage]:
    with Session(engine) as session:
        return {row.day: row for row in session.scalars(select(Usage))}


def test_t0_3_charge_up_to_budget_then_raises_and_row_matches_totals(engine: Engine) -> None:
    """T0.3: charge() up to the budget, then once more -> BudgetExceeded; row matches totals."""
    clock = FakeClock(datetime(2026, 1, 1, 12, 0, tzinfo=UTC))
    budget = Budget(engine, daily_budget=BUDGET, clock=clock)

    budget.charge(tokens_in=300, tokens_out=200, cost_usd=0.01)
    budget.charge(tokens_in=300, tokens_out=200, cost_usd=0.01)  # exactly 1000: allowed

    with pytest.raises(BudgetExceeded):
        budget.charge(tokens_in=1, tokens_out=0, cost_usd=0.5)

    row = _rows(engine)["2026-01-01"]
    assert (row.tokens_in, row.tokens_out) == (600, 400)
    assert row.cost_usd == pytest.approx(0.02)  # the refused call recorded nothing


def test_t0_4_new_utc_day_starts_at_zero(engine: Engine) -> None:
    """T0.4: budget on a new day -> counter starts at zero."""
    clock = FakeClock(datetime(2026, 1, 1, 23, 59, tzinfo=UTC))
    budget = Budget(engine, daily_budget=BUDGET, clock=clock)
    budget.charge(tokens_in=600, tokens_out=400, cost_usd=0.02)
    with pytest.raises(BudgetExceeded):
        budget.charge(tokens_in=1, tokens_out=0, cost_usd=0.0)

    clock.now = datetime(2026, 1, 2, 0, 0, tzinfo=UTC)
    budget.charge(tokens_in=10, tokens_out=5, cost_usd=0.001)

    rows = _rows(engine)
    assert (rows["2026-01-02"].tokens_in, rows["2026-01-02"].tokens_out) == (10, 5)
    assert (rows["2026-01-01"].tokens_in, rows["2026-01-01"].tokens_out) == (600, 400)
