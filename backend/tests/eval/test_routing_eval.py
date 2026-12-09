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
from pathlib import Path
from typing import Any

import pytest

from app.agents.research import gemini_chat_model, langsmith_tracing
from app.config import Settings
from app.graph.harness import Deps, load_agents
from app.graph.supervisor import RouteDecision, make_router
from tests.fakes import FakeRetriever

pytestmark = pytest.mark.eval

BACKEND = Path(__file__).resolve().parents[2]
GOLDEN = Path(__file__).resolve().parent / "routing_golden.jsonl"
PAUSE_S = float(os.environ.get("EVAL_PAUSE_S", "4"))  # free-tier rate limits


def rows() -> list[dict[str, Any]]:
    lines = GOLDEN.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


@pytest.fixture(scope="module")
def decisions() -> list[tuple[dict[str, Any], RouteDecision]]:
    # Module scope runs before the autouse dummy-env fixture, so the real environment
    # (or backend/.env) supplies the keys.
    settings = Settings(_env_file=BACKEND / ".env")  # type: ignore[call-arg]
    if settings.gemini_api_key.get_secret_value() in ("", "test-key"):
        pytest.fail("routing evals need a real GEMINI_API_KEY in backend/.env")
    config = load_agents(settings.agents_path, settings.max_tool_calls)
    deps = Deps(
        model_for=lambda limits: gemini_chat_model(
            settings, limits.max_output_tokens, limits.timeout_s
        ),
        retriever=FakeRetriever([]),  # unused: only routing runs
        max_tool_calls=settings.max_tool_calls,
    )
    decide = make_router(config, deps)
    out = []
    with langsmith_tracing(settings):
        for row in rows():
            decision = decide(row["question"], [])
            out.append((row, decision))
            if decision.route_by == "model":
                time.sleep(PAUSE_S)
    return out


def test_t3_9_routing_accuracy_and_rule_share(
    decisions: list[tuple[dict[str, Any], RouteDecision]],
) -> None:
    misses = [(r, d) for r, d in decisions if d.route != r["route"]]
    by_rule = sum(d.route_by == "rule" for _, d in decisions)
    total = len(decisions)
    print(f"\nT3.9 routing: {total - len(misses)}/{total} correct, {by_rule}/{total} by rule")
    for row, d in misses:
        print(f"  MISS {row['id']}: expected {row['route']}, got {d.route} ({d.route_by})"
              f" - {row['question'][:80]}")
    assert (total - len(misses)) / total >= 0.95
    assert by_rule / total >= 0.6
