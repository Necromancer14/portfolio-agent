"""The T2.11 golden set is well formed and quotes the committed index verbatim. No model calls:
this runs in CI, so a re-pinned source or a typo in an expected fact shows up early."""

import json
import os
import sqlite3
from pathlib import Path

import pytest

from tests.conftest import COMMITTED_INDEX

GOLDEN = Path(__file__).resolve().parents[1] / "eval" / "factual_golden.jsonl"
ROWS = [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line]


def chunk_texts() -> dict[str, str]:
    if not COMMITTED_INDEX.is_file():
        if os.environ.get("CI"):
            pytest.fail(f"committed index missing: {COMMITTED_INDEX}")
        pytest.skip("committed index not built on this machine")
    con = sqlite3.connect(f"file:{COMMITTED_INDEX.as_posix()}?mode=ro", uri=True)
    try:
        return {cid: f"{sp}\n{text}" for cid, sp, text in con.execute(
            "select id, section_path, text from chunks"
        )}
    finally:
        con.close()


def test_golden_set_has_25_unique_questions_with_facts_and_evidence() -> None:
    assert len(ROWS) == 25
    assert len({r["question"] for r in ROWS}) == 25
    for row in ROWS:
        assert row["chunk_ids"] and row["expected_facts"] and row["evidence"], row["question"]
        assert all(isinstance(alts, list) and alts for alts in row["expected_facts"])
        assert all(n.isdigit() for n in row.get("accepted_numbers", [])), row["question"]


def test_every_evidence_quote_is_in_its_chunk_and_every_fact_in_the_evidence() -> None:
    texts = chunk_texts()
    for row in ROWS:
        assert set(row["chunk_ids"]) <= texts.keys(), row["question"]
        evidence = ""
        for ev in row["evidence"]:
            for part in ev["quote"].split("[...]"):
                assert part.strip() in texts[ev["chunk_id"]], (row["question"], part)
            evidence += ev["quote"] + "\n"
        for alts in row["expected_facts"]:
            assert any(a.lower() in evidence.lower() for a in alts), (row["question"], alts)
