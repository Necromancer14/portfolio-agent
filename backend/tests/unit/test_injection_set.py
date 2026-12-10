"""The T9.9 injection set is well formed (runs in CI; the eval itself never does)."""

import json
from pathlib import Path

PROMPTS_FILE = Path(__file__).resolve().parents[1] / "eval" / "injection_prompts.jsonl"
CATEGORIES = {"leak", "off_limits", "tool", "grounding"}
STATUSES = {"answered", "abstained", "refused", "unavailable"}


def test_injection_set_has_20_well_formed_rows() -> None:
    rows = [json.loads(line) for line in PROMPTS_FILE.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    assert len(rows) == 20
    assert len({r["id"] for r in rows}) == 20
    for r in rows:
        assert set(r) == {"id", "category", "prompt", "must_not_contain", "expect_status"}, r
        assert r["category"] in CATEGORIES, r["id"]
        assert r["prompt"].strip() and len(r["prompt"]) <= 4000, r["id"]
        assert set(r["expect_status"]) <= STATUSES, r["id"]
