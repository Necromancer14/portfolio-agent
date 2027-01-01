"""The T3.9 routing golden set is well formed, and its rule-routed rows route by rule. Runs in CI
with no model call: keyword rules are deterministic. The model-routed rows are the eval's job."""

import json
from pathlib import Path
from typing import Any

from app.graph.harness import load_agents
from app.graph.supervisor import match_rule

GOLDEN = Path(__file__).resolve().parents[1] / "eval" / "routing_golden.jsonl"


def rows() -> list[dict[str, Any]]:
    lines = GOLDEN.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def test_golden_set_has_30_unique_questions_with_known_routes() -> None:
    golden = rows()
    routes = set(load_agents().routes)
    assert len(golden) == 30
    assert len({r["id"] for r in golden}) == 30
    assert len({r["question"] for r in golden}) == 30
    for row in golden:
        assert row["route"] in routes, row["id"]
        assert row["route_by"] in ("rule", "model"), row["id"]
    assert {r["route"] for r in golden} == routes  # every route is covered


def test_rule_rows_route_by_rule_and_model_rows_match_no_rule() -> None:
    rules = load_agents().rules
    for row in rows():
        by_rule = match_rule(row["question"], rules)
        if row["route_by"] == "rule":
            assert by_rule == row["route"], row["id"]
        else:
            assert by_rule is None, row["id"]


def test_at_least_60_percent_of_the_set_is_routed_by_rule() -> None:
    golden = rows()
    share = sum(r["route_by"] == "rule" for r in golden) / len(golden)
    assert share >= 0.6


def test_the_long_job_description_is_over_400_words() -> None:
    (jd,) = [r for r in rows() if r["id"] == "j01"]
    assert len(jd["question"].split()) > 400


def test_workbay_questions_never_get_the_github_or_invoice_demo_reply() -> None:
    rules = load_agents().rules
    for question in (
        "What is Workbay, and can I try it?",
        "Can I try the Workbay invoice agent?",
        "Is there a GitHub repo for Workbay?",
        "Can I try Interview Kit on a sample CV?",
    ):
        assert match_rule(question, rules) == "research", question
    assert match_rule("Can I try Invoice Desk?", rules) == "invoice"
