"""The T4.8 review-sheet scorer (the eval itself is in tests/eval/test_jobmatch_eval.py)."""

from pathlib import Path

from tests.eval.jobmatch_review import evidence_summary, score, write_review


def sheet(
    tmp_path: Path, agree: list[str], strong_evidence: str = "He builds agents. [c1]"
) -> Path:
    path = tmp_path / "review.tsv"
    rows = [
        ("jd01", "Python", "strong", strong_evidence),
        ("jd01", "Voice agent", "gap", ""),
        ("jd02", "RAG", "partial", "Built retrieval. [c2, c3]"),
        ("jd02", "Azure", "gap", ""),
    ]
    write_review(rows, path)
    lines = path.read_text(encoding="utf-8").splitlines()
    out = [lines[0]] + [f"{ln}{a}" for ln, a in zip(lines[1:], agree, strict=True)]
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return path


def test_sheet_has_an_empty_agree_column_and_nothing_counts_before_review(tmp_path: Path) -> None:
    path = tmp_path / "r.tsv"
    write_review([("jd01", "Python", "gap", "")], path)
    assert path.read_text(encoding="utf-8").splitlines()[0] == (
        "jd\trequirement\tverdict\tevidence\tagree"
    )
    result = score(path)
    assert (result.rows, result.reviewed, result.passed) == (1, 0, False)


def test_agreement_is_computed_from_the_filled_column(tmp_path: Path) -> None:
    result = score(sheet(tmp_path, ["y", "y", "y", "n"]))
    assert (result.reviewed, result.agreed, result.agreement) == (4, 3, 75.0)
    assert not result.passed  # under 90%


def test_ninety_percent_or_more_with_every_row_reviewed_passes(tmp_path: Path) -> None:
    assert score(sheet(tmp_path, ["y", "Y", "yes", "y"])).passed


def test_unreviewed_and_unreadable_rows_do_not_pass(tmp_path: Path) -> None:
    assert not score(sheet(tmp_path, ["y", "y", "y", ""])).passed
    assert score(sheet(tmp_path, ["y", "y", "y", "maybe"])).unreadable == 1


def test_a_strong_row_without_a_citation_is_counted_and_fails(tmp_path: Path) -> None:
    result = score(sheet(tmp_path, ["y"] * 4, strong_evidence=""))
    assert result.strong_without_citation == 1
    assert not result.passed


def test_evidence_summary_lists_claims_with_their_chunk_ids() -> None:
    claims = [("He builds agents.", ["a", "b"]), ("Uses\tPython.", ["c"])]
    assert evidence_summary(claims) == "He builds agents. [a, b] | Uses Python. [c]"
    assert evidence_summary([]) == ""
