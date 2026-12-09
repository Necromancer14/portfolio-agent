"""Output guard checks (Module 2): citations and numbers, on claims alone."""

import pytest

from app.agents.research import Claim
from app.guards.output import check_citations, check_numbers, extract_numbers


def claim(text: str, *ids: str) -> Claim:
    return Claim(text=text, chunk_ids=list(ids))


# ---- citations


def test_t2_2_claim_citing_an_unretrieved_chunk_is_dropped() -> None:
    good = claim("Alpha is fast.", "a-00")
    bad = claim("Alpha is cheap.", "zzz-99")
    result = check_citations([good, bad], {"a-00", "b-03"})
    assert result.kept == [good]
    assert [d.claim for d in result.dropped] == [bad]
    assert "zzz-99" in result.dropped[0].reason


def test_claim_with_one_valid_and_one_invalid_id_is_dropped() -> None:
    mixed = claim("Alpha is fast.", "a-00", "zzz-99")
    assert check_citations([mixed], {"a-00"}).kept == []


def test_claim_with_no_chunk_ids_is_dropped() -> None:
    result = check_citations([claim("Alpha is fast.")], {"a-00"})
    assert result.kept == []
    assert result.dropped[0].reason == "no citation"


def test_t2_3_all_claims_failing_leaves_nothing() -> None:
    result = check_citations([claim("x", "q-1"), claim("y", "q-2")], {"a-00"})
    assert result.kept == []
    assert len(result.dropped) == 2


# ---- numbers


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("covers 95% of requests", {("percent", "95")}),
        ("covers 95 percent of requests", {("percent", "95")}),
        ("covers 95 per cent", {("percent", "95")}),
        ("85.9% accuracy", {("percent", "85.9")}),
        ("from 70% to 97%", {("percent", "70"), ("percent", "97")}),
        ("1,000 users", {("plain", "1000")}),
        ("1000 users", {("plain", "1000")}),
        ("100+ processes across 30+ projects", {("plain", "100"), ("plain", "30")}),
        ("15 days' notice", {("duration", "15", "day")}),
        ("a 15-day notice", {("duration", "15", "day")}),
        ("6+ years", {("duration", "6", "year")}),
        ("from 15 to 3 minutes", {("plain", "15"), ("duration", "3", "minute")}),
        ("$1,000", {("money", "1000", "USD")}),
        ("USD 1000", {("money", "1000", "USD")}),
        ("SAR 500", {("money", "500", "SAR")}),
        ("500 SAR", {("money", "500", "SAR")}),
        ("2016 to 2020", {("plain", "2016"), ("plain", "2020")}),
        ("six years and no digits", set()),
        ("chunk invoice-desk-readme-md-07", set()),
        # index.html text glues labels to numbers ("Oz70% less", "cards85% faster")
        ("Email Procedure BotAgentic email triage. Oz70% less", {("percent", "70")}),
        ("processing70% to 97% efficiency", {("percent", "70"), ("percent", "97")}),
    ],
)
def test_extract_numbers(text: str, expected: set[tuple[str, ...]]) -> None:
    assert extract_numbers(text) == expected


CHUNKS = {
    "a-00": "Alpha covers 95 percent of requests for 1000 users.",
    "b-03": "Beta took 3 weeks.",
}


def test_t2_4_claim_with_a_number_not_in_its_chunk_is_dropped() -> None:
    wrong = claim("Alpha covers 97% of requests.", "a-00")
    result = check_numbers([wrong], CHUNKS)
    assert result.kept == []
    assert "97%" in result.dropped[0].reason


def test_t2_5_claim_with_numbers_present_in_its_chunk_is_kept() -> None:
    right = claim("Alpha covers 95% of requests for 1,000 users.", "a-00")
    assert check_numbers([right], CHUNKS).kept == [right]


def test_claim_without_numbers_is_kept() -> None:
    plain = claim("Alpha handles requests.", "a-00")
    assert check_numbers([plain], CHUNKS).kept == [plain]


def test_number_from_an_uncited_chunk_does_not_count() -> None:
    borrowed = claim("Alpha took 3 weeks.", "a-00")
    assert check_numbers([borrowed], CHUNKS).kept == []


def test_number_cited_across_two_chunks_is_kept() -> None:
    both = claim("Alpha covers 95% and Beta took 3 weeks.", "a-00", "b-03")
    assert check_numbers([both], CHUNKS).kept == [both]


def test_same_number_with_another_unit_or_kind_is_dropped() -> None:
    assert check_numbers([claim("Beta took 3 months.", "b-03")], CHUNKS).kept == []
    assert check_numbers([claim("Alpha covers 95 users.", "a-00")], CHUNKS).kept == []
