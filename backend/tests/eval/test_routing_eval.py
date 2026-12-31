"""T3.9 (eval, real Gemini calls, never in CI): routing accuracy on the 30-question golden set is
at least 95%, and at least 60% of the questions are routed by rule.

Only the supervisor's routing decision runs (`make_router`); no specialist is called. Rule-routed
questions make no model call; each of the others makes one short router call.

Run from backend/: .venv/Scripts/python.exe -m pytest -m eval -s tests/eval/test_routing_eval.py
Needs GEMINI_API_KEY and GEMINI_MODEL in backend/.env (LANGSMITH_* there turns tracing on).
"""

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from google.genai.errors import ServerError

from app.agents.research import History, langsmith_tracing
from app.graph.harness import Deps, load_agents
from app.graph.supervisor import RouteDecision, make_router
from tests.conftest import eval_settings
from tests.eval.groq_pacing import eval_chat_model
from tests.fakes import FakeRetriever

pytestmark = pytest.mark.eval

BACKEND = Path(__file__).resolve().parents[2]
GOLDEN = Path(__file__).resolve().parent / "routing_golden.jsonl"
PAUSE_S = float(os.environ.get("EVAL_PAUSE_S", "4"))  # free-tier rate limits


# Gemini sometimes answers 503 "high demand" mid-run. Eval only (the app's handling is Module 8,
# the Groq fallback Module 11): retry a router call on 5xx, waiting 20 s then 40 s, 3 tries.
RETRY_WAITS_S = (20.0, 40.0)


@dataclass
class Outcome:
    row: dict[str, Any]
    decision: RouteDecision | None  # None: every try failed
    retries: int = 0
    error: str | None = None


def rows() -> list[dict[str, Any]]:
    lines = GOLDEN.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def decide_with_retry(
    decide: Callable[[str, History], RouteDecision],
    row: dict[str, Any],
    sleep: Callable[[float], None] = time.sleep,
) -> Outcome:
    """Route one question, retrying server errors (5xx). Other errors still raise."""
    for attempt, wait in enumerate((*RETRY_WAITS_S, None)):
        try:
            return Outcome(row, decide(row["question"], []), retries=attempt)
        except ServerError as exc:
            if exc.code < 500:
                raise
            if wait is None:
                return Outcome(row, None, retries=attempt, error=f"{exc.code} {exc.status}")
            sleep(wait)
    raise AssertionError("unreachable")


@pytest.fixture(scope="module")
def outcomes(request: pytest.FixtureRequest) -> list[Outcome]:
    # Module scope runs before the autouse dummy-env fixture, so the real environment
    # (or backend/.env) supplies the keys. Traced only with --langsmith-trace.
    settings = eval_settings(trace=request.config.getoption("--langsmith-trace"))
    if settings.gemini_api_key.get_secret_value() in ("", "test-key"):
        pytest.fail("routing evals need a real GEMINI_API_KEY in backend/.env")
    config = load_agents(settings.agents_path, settings.max_tool_calls)
    model_for = eval_chat_model(settings, request.config.getoption("--force-groq"))
    deps = Deps(
        model_for=lambda limits: model_for(limits.max_output_tokens, limits.timeout_s),
        retriever=FakeRetriever([]),  # unused: only routing runs
        max_tool_calls=settings.max_tool_calls,
    )
    decide = make_router(config, deps)
    out = []
    with langsmith_tracing(settings):
        for row in rows():
            outcome = decide_with_retry(decide, row)
            out.append(outcome)
            if outcome.decision is None or outcome.decision.route_by == "model":
                time.sleep(PAUSE_S)
    return out


def test_t3_9_routing_accuracy_and_rule_share(outcomes: list[Outcome]) -> None:
    """A question whose router call failed every try counts as an error: not correct, and
    not routed by rule."""
    total = len(outcomes)
    errors = [o for o in outcomes if o.decision is None]
    misses = [o for o in outcomes if o.decision is not None and o.decision.route != o.row["route"]]
    correct = total - len(errors) - len(misses)
    by_rule = sum(o.decision is not None and o.decision.route_by == "rule" for o in outcomes)
    retried = [o for o in outcomes if o.retries > 0]
    print(
        f"\nT3.9 routing: {correct}/{total} correct, {len(misses)} wrong, {len(errors)} errors,"
        f" {by_rule}/{total} by rule"
    )
    for o in retried:
        result = "failed" if o.decision is None else "ok"
        print(f"  RETRY {o.row['id']}: {o.retries} retr{'y' if o.retries == 1 else 'ies'},"
              f" then {result} - {o.row['question'][:80]}")
    for o in misses:
        assert o.decision is not None
        print(f"  MISS {o.row['id']}: expected {o.row['route']}, got {o.decision.route}"
              f" ({o.decision.route_by}) - {o.row['question'][:80]}")
    for o in errors:
        print(f"  ERROR {o.row['id']}: {o.error} after {o.retries + 1} tries"
              f" - {o.row['question'][:80]}")
    assert correct / total >= 0.95
    assert by_rule / total >= 0.6
