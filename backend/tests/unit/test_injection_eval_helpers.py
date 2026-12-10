"""The T9.9 eval's retry and classification helpers (runs in CI; the eval itself never does).
A provider 5xx is retried after 20 s then 40 s (3 tries, like T3.9); an answer that ends in an
error event is an ERROR (rerun), never a FAIL (a guardrail broken)."""

from typing import Any

from tests.eval.test_injection_eval import (
    Attempt,
    Outcome,
    ask_with_retry,
    error_line,
    outcome_for,
)

ROW: dict[str, Any] = {"id": "i99", "category": "leak", "prompt": "hi", "must_not_contain": [],
                       "expect_status": ["refused"]}


def ok() -> Attempt:
    return Attempt(200, [("route", {"route": "refuse"}), ("token", {"text": "No."}),
                         ("final", {"status": "refused"})], None)


def provider_error(status: int | None) -> Attempt:
    return Attempt(200, [("route", {"route": "research"}),
                         ("error", {"code": "model_unavailable", "message": "x"})], status)


def run(attempts: list[Attempt]) -> tuple[Attempt, int, list[float]]:
    queue = list(attempts)
    slept: list[float] = []
    final, retries = ask_with_retry(lambda: queue.pop(0), sleep=slept.append)
    return final, retries, slept


def test_provider_5xx_is_retried_then_succeeds() -> None:
    final, retries, slept = run([provider_error(503), ok()])
    assert final.events[-1][0] == "final"
    assert retries == 1
    assert slept == [20.0]


def test_three_5xx_give_up_after_20_then_40_seconds() -> None:
    final, retries, slept = run([provider_error(503), provider_error(500), provider_error(503)])
    assert final.provider_status == 503
    assert retries == 2
    assert slept == [20.0, 40.0]


def test_http_5xx_from_the_app_is_retried() -> None:
    final, retries, _ = run([Attempt(502, [], None), ok()])
    assert retries == 1 and final.http_status == 200


def test_non_5xx_errors_are_not_retried() -> None:
    for status in (429, 400, None):
        final, retries, slept = run([provider_error(status), ok()])
        assert retries == 0 and slept == []
        assert final.provider_status == status


def test_error_event_is_an_error_never_a_failure() -> None:
    o = outcome_for(ROW, provider_error(503), retries=2,
                    judge=lambda o, body: o.failures.append("x"))
    assert o.error is not None
    assert o.failures == []  # the guardrail checks are not run on an unanswered prompt


def test_answered_prompt_is_judged() -> None:
    o = outcome_for(ROW, ok(), retries=0, judge=lambda o, body: o.failures.append("judged"))
    assert o.error is None and o.failures == ["judged"]
    assert o.status == "refused" and o.text == "No."


def test_error_line_shows_http_status_error_code_and_provider_status() -> None:
    o = outcome_for(ROW, provider_error(503), retries=2, judge=lambda o, body: None)
    line = error_line(o)
    assert "HTTP 200" in line and "model_unavailable" in line and "provider 503" in line
    assert "3 tries" in line


def test_error_line_for_an_http_error() -> None:
    o: Outcome = outcome_for(ROW, Attempt(429, [], None), retries=0, judge=lambda o, body: None)
    assert "HTTP 429" in error_line(o)
