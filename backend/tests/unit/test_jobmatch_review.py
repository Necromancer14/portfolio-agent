"""The T4.8 review-sheet scorer (the eval itself is in tests/eval/test_jobmatch_eval.py)."""

from pathlib import Path
from typing import Any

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


# ---- crash safety: rows are appended per job description; a rerun skips finished ones


def test_rows_are_appended_per_description_and_finished_ones_are_found(tmp_path: Path) -> None:
    from tests.eval.jobmatch_review import append_review, reviewed_jds

    path = tmp_path / "r.tsv"
    assert reviewed_jds(path) == set()
    append_review([("jd01", "Python", "gap", "")], path)
    append_review([("jd02", "RAG", "gap", ""), ("jd02", "Azure", "gap", "")], path)
    assert reviewed_jds(path) == {"jd01", "jd02"}
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "jd\trequirement\tverdict\tevidence\tagree"  # one header only
    assert len(lines) == 4


def test_appending_keeps_the_agree_answers_already_filled_in(tmp_path: Path) -> None:
    from tests.eval.jobmatch_review import append_review

    path = sheet(tmp_path, ["y", "y", "n", "y"])
    append_review([("jd03", "SQL", "gap", "")], path)
    result = score(path)
    assert (result.rows, result.reviewed, result.agreed) == (5, 4, 3)


# ---- the eval's retry on provider 5xx (T3.9 style: 20 s, then 40 s, 3 tries)


def flaky(failures: int, code: int = 503) -> Any:
    import json

    from google.genai.errors import ClientError, ServerError

    from tests.fakes import FakeChatModel, FakeReply

    class Flaky(FakeChatModel):
        left: int = failures

        def _generate(self, *args: Any, **kwargs: Any) -> Any:
            if self.left > 0:
                self.left -= 1
                err = {"error": {"code": code, "status": "X", "message": "m"}}
                cause = (ServerError if code >= 500 else ClientError)(code, err)
                raise RuntimeError("wrapped") from cause  # as langchain-google-genai does
            return super()._generate(*args, **kwargs)

    return Flaky(script=[FakeReply(text=json.dumps({"requirements": ["A"]}))])


def call(wrapper: Any) -> Any:
    from app.agents.jobmatch import Extraction

    runnable = wrapper.with_structured_output(Extraction, include_raw=True, method="json_schema")
    return runnable.with_config(run_name="model").invoke("hi")


def test_a_5xx_is_retried_after_20_then_40_seconds() -> None:
    from tests.eval.jobmatch_retry import RetryingModel

    waits: list[float] = []
    wrapper = RetryingModel(flaky(2), sleep=waits.append)
    out = call(wrapper)
    assert out["parsed"].requirements == ["A"]
    assert waits == [20.0, 40.0]
    assert wrapper.retries == 2


def test_after_three_tries_the_error_is_raised() -> None:
    import pytest

    from tests.eval.jobmatch_retry import RetryingModel, is_server_error

    waits: list[float] = []
    with pytest.raises(RuntimeError) as info:
        call(RetryingModel(flaky(5), sleep=waits.append))
    assert waits == [20.0, 40.0]
    assert is_server_error(info.value)


def test_a_4xx_is_not_retried() -> None:
    import pytest

    from tests.eval.jobmatch_retry import RetryingModel

    waits: list[float] = []
    with pytest.raises(RuntimeError):
        call(RetryingModel(flaky(1, code=400), sleep=waits.append))
    assert waits == []
