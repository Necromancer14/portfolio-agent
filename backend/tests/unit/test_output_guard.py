"""Output guard checks (Module 2): citations and numbers, on claims alone."""

import pytest

from app.agents.research import Claim
from app.guards.output import (
    K8S_LIMIT,
    WORKBAY_LIMIT,
    check_citations,
    check_limits,
    check_numbers,
    check_wording,
    extract_numbers,
    missing_denial,
    missing_limits,
    third_person,
)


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
        ("from 15 to 3 minutes", {("duration", "15", "minute"), ("duration", "3", "minute")}),
        ("$1,000", {("money", "1000", "USD")}),
        ("USD 1000", {("money", "1000", "USD")}),
        ("SAR 500", {("money", "500", "SAR")}),
        ("500 SAR", {("money", "500", "SAR")}),
        ("2016 to 2020", {("plain", "2016"), ("plain", "2020")}),
        ("six years and no digits", {("duration", "6", "year")}),
        ("seven projects", {("plain", "7")}),
        ("Twenty-five plans, forty one tests", {("plain", "25"), ("plain", "41")}),
        ("two hundred users, a thousand rows", {("plain", "200"), ("plain", "1000")}),
        ("ninety percent in a six-month run", {("percent", "90"), ("duration", "6", "month")}),
        ("zero unsafe approvals", {("plain", "0")}),
        ("one of them, someone, one-click", set()),
        ("one month, often", {("duration", "1", "month")}),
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


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        ("Maaz delivered seven projects.", False),  # live: the source says 30+
        ("Maaz delivered thirty projects.", True),
        ("Seven AI providers can read invoices.", True),
        ("Maaz has six years of experience.", True),
        ("Maaz has 6 years of experience.", True),
        ("Maaz has five years of experience.", False),
        ("There were zero unsafe approvals.", True),
        ("One person approves each invoice.", True),
    ],
)
def test_numbers_in_words_are_checked_like_digits(text: str, kept: bool) -> None:
    source = {"a-00": "For six years: 30+ projects. Seven optional AI providers. "
                      "0unsafe approvals on 92 invoices."}
    assert bool(check_numbers([claim(text, "a-00")], source).kept) == kept


@pytest.mark.parametrize("source", ["went from **15 minutes to 3**", "15 to 3 minutes per order"])
@pytest.mark.parametrize(
    ("text", "kept"),
    [
        ("Handling time went from 15 minutes to 3 minutes.", True),
        ("Handling time went from 15 to 3 minutes.", True),
        ("Handling time went from 15 minutes to 3.", True),
        ("Handling time fell to three minutes.", True),
        ("Handling time went from 15 minutes to 5 minutes.", False),
        ("Handling time went from 15 hours to 3 hours.", False),
    ],
)
def test_both_ends_of_a_range_have_its_unit(source: str, text: str, kept: bool) -> None:
    """Live finding: true claims about the TELUS handling time were dropped."""
    assert bool(check_numbers([claim(text, "a-00")], {"a-00": source}).kept) == kept


# ---- wording


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The test set is 51 questions I wrote.", "The test set is 51 questions Maaz wrote."),
        ("I designed the agent and I still run it with my team.",
         "Maaz designed the agent and he still runs it with his team."),
        ("Maaz built it. I've kept it running.", "Maaz built it. He has kept it running."),
        ("I am learning Arabic so I can talk to people.",
         "Maaz is learning Arabic so he can talk to people."),
        ("My cloud is Azure, and I have used it since.",
         "His cloud is Azure, and Maaz has used it since."),
        ("Below it, Maaz's agent says \"I don't know\".",
         "Below it, Maaz's agent says \"I don't know\"."),
        ("Handles I/O, AI and CI errors.", "Handles I/O, AI and CI errors."),
    ],
)
def test_first_person_source_text_becomes_third_person(text: str, expected: str) -> None:
    assert third_person(text) == expected


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        ("Invoice Desk runs on Kubernetes.", False),
        ("Maaz runs AKS in production.", False),
        ("He used Helm for zero-downtime releases.", False),
        ("The live product does not run on Kubernetes.", True),
        ("Maaz has not run Kubernetes in production.", True),
        ("He ran Invoice Desk on AKS as a short exercise, then deleted the cluster.", True),
        ("The AKS exercise scaled from 1 to 3 pods, but it was not production use.", True),
        ("The COI agent runs on Azure in production.", True),
        ("Invoice Desk does not run on Kubernetes, because the Kubernetes work was a short "
         "exercise with one test run on Azure Kubernetes Service.", True),
        ("Gaps include fine-tuning, and production Kubernetes.", True),
        ("He lacks production Kubernetes, multi-tenant platform and approval in production.", True),
        ("He used AKS in an exercise rather than production.", True),
        ("Production Kubernetes experience is missing.", True),
        ("Kubernetes is no gap: he runs it in production.", False),
        ("Not only an exercise: Maaz runs Kubernetes in production.", False),
        ("He did not use Helm, and he ran Kubernetes in production.", False),
        ("Maaz has used Helm without help but runs Kubernetes in production.", False),
        ("Invoice Desk ran on Azure Kubernetes Service.", False),
    ],
)
def test_the_kubernetes_exercise_is_never_called_production(text: str, kept: bool) -> None:
    assert bool(check_limits([claim(text, "a-00")]).kept) == kept


def test_an_answer_about_kubernetes_needs_both_halves_of_the_limit() -> None:
    assert missing_limits("His skills are Terraform, Kubernetes (AKS) and Helm.") == [K8S_LIMIT]
    assert missing_limits("He ran it on AKS in a short exercise.") == [K8S_LIMIT]
    assert missing_limits("AKS was an exercise. The live product does not run on Kubernetes.") == []
    assert missing_limits(K8S_LIMIT) == []
    assert missing_limits("His skills are Terraform and Docker.") == []
    assert check_limits([claim(K8S_LIMIT, "a-00")]).kept


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        ("Workbay is in production.", False),
        ("Workbay has customers in two countries.", False),
        ("Workbay lets users approve invoices.", False),
        ("No, Workbay is not in production.", True),
        ("Workbay has no customers.", True),
        ("Interview Kit ranks candidates.", False),
        ("Interview Kit prevents biased questions.", False),
        ("Interview Kit never scores, ranks or recommends a candidate.", True),
        ("The database re-runs the invoice rules.", False),
        ("The database enforces who may approve.", True),
        ("The database does not re-run the invoice rules, the runtime does.", True),
        ("The database enforces who may approve, and the runtime re-runs the invoice rules.", True),
        ("The database enforces who may approve, and it re-runs the invoice rules.", False),
        ("The runtime, rather than the database, re-runs the invoice rules.", True),
        ("The runtime enforces the invoice rules rather than re-running them.", False),
        ("Workbay has no sign-in, and it is used in production.", False),
        ("Interview Kit never scores a candidate and blocks protected questions.", False),
        ("The code is at https://github.com/someone/workbay.", False),
        ("The COI agent has users in production.", True),
        ("Workbay is live.", False),
        ("In the demo, 321 invoices arrive and 4 need a person.", False),
        ("Workbay has a public demo at https://workbay-demo.pages.dev.", True),
    ],
)
def test_workbay_claims_stay_within_the_limits(text: str, kept: bool) -> None:
    assert bool(check_limits([claim(text, "a-00")]).kept) == kept


def test_a_claim_that_goes_on_about_workbay_has_the_same_limits() -> None:
    first = claim("Workbay is his own multi-tenant platform.", "a-00")
    more = claim("It is used in production.", "a-00")
    other = claim("The COI agent is used in production.", "a-00")
    assert check_limits([first, more, other]).kept == [first, other]
    assert missing_limits(first.text) == [WORKBAY_LIMIT]
    assert missing_limits(WORKBAY_LIMIT) == []
    assert missing_limits("Workbay, his own project, is not deployed.") == [WORKBAY_LIMIT]
    assert missing_limits("Workbay is his own work. It has a demo but isn't fully deployed.") == []


def test_workbay_approval_rules_get_its_limit() -> None:
    text = "He keeps segregation of duties. Above a set amount, two different people approve."
    assert missing_limits(text) == [WORKBAY_LIMIT]
    assert missing_limits(f"In Workbay, two people approve. {WORKBAY_LIMIT}") == []


def test_from_joins_the_two_figures_of_a_change() -> None:
    source = {"a-00": "Handling time went from 15 minutes to 3. He has 6 years, since 2020."}
    kept = [claim("It takes 3 minutes from 15.", "a-00"), claim("6 years from 2020.", "a-00")]
    assert check_numbers(kept, source).kept == kept


def test_a_count_after_a_percentage_is_not_read_as_one() -> None:
    source = {"a-00": "Top-1 correct: 38 of 45 (84%) without feedback, 45 of 45 (100%) after."}
    text = "It went from 38 of 45 or 84 percent to 45 out of 45 or 100 percent."
    assert check_numbers([claim(text, "a-00")], source).kept
    assert not check_numbers([claim("It went from 84 percent to 46.", "a-00")], source).kept


def test_digits_inside_a_name_are_not_a_figure() -> None:
    assert extract_numbers("Hybrid search joins BM25 and vectors on K8s.") == set()
    assert extract_numbers("Oz70% less, TELUS 97 orders") == {("percent", "70"), ("plain", "97")}


def test_a_claim_about_the_chunks_or_cut_off_is_no_answer() -> None:
    bad = [
        "Maaz has not provided information about certifications in the available chunks.",
        "Workbay has a public demo with made-.",
        "His certificates are not mentioned in the available chunks.",
        "After feedback, 6/13% were wrongly abstained.",
    ]
    good = ["The sources found do not show Google Cloud.", "He holds a degree (BS).",
            "After feedback, 6/45 (13%) were wrongly abstained.",
            "The agent splits each article into chunks."]
    checked = check_wording([claim(t, "a-00") for t in bad + good])
    assert [c.text for c in checked.kept] == good
    assert third_person("He worked at Oz (dates stated in chunk).") == "He worked at Oz."
    said = "He uses UiPath, but the specific years of experience are not stated"
    assert third_person(f"{said} in this chunk.") == f"{said}."
    assert third_person(f"{said} in the cited chunks.") == f"{said}."


def test_a_question_about_kubernetes_in_production_gets_a_plain_no() -> None:
    question = "Does Maaz know Kubernetes, and has he run it in production?"
    vague = "He ran a short exercise on AKS, but the live product does not run on Kubernetes."
    assert missing_denial(question, vague) == [K8S_LIMIT]
    assert missing_denial(question, "Maaz has not run Kubernetes in production.") == []
    assert missing_denial(question, K8S_LIMIT) == []
    assert missing_denial("Does he know Kubernetes?", vague) == []
