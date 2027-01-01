"""Module 4: job description match (T4.1 to T4.5, T4.11). Fake model and fake retriever only."""

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import BaseMessage

from app.agents.jobmatch import (
    HISTORY_QUERY,
    MAX_JD_WORDS,
    MAX_REQUIREMENTS,
    PROFILE_QUERIES,
    UNCHECKED_TEXT,
    Extraction,
    JobMatchAgent,
    cut_words,
    without_plans,
)
from app.budget import BudgetExceeded
from app.guards.output import WORKBAY_LIMIT
from app.retrieval.chunk import Chunk
from app.retrieval.fuse import Retrieval
from tests.fakes import FakeChatModel, FakeReply

INDEX = Path(__file__).resolve().parents[2] / "content" / "index.sqlite"


def chunk(cid: str, text: str) -> Chunk:
    return Chunk(cid, "src", "p.md", f"Section {cid}", f"https://example.com/{cid}", "abc123",
                 "2026-01-01", text)


class MapRetriever:
    """Chunks per requirement text (none for an unknown one); counts calls."""

    def __init__(self, by_requirement: dict[str, list[Chunk]]) -> None:
        self.by_requirement = by_requirement
        self.calls: list[str] = []

    def retrieve(self, question: str) -> Retrieval:
        self.calls.append(question)
        chunks = self.by_requirement.get(question, [])
        return Retrieval(list(chunks), 0.9 if chunks else 0.0)


def extraction(reqs: list[str], title: str | None = "AI Engineer") -> FakeReply:
    body = {"role_title": title, "requirements": reqs}
    return FakeReply(text=json.dumps(body), tokens_in=100, tokens_out=20)


def match(req: str, verdict: str, *claims: tuple[str, list[str]]) -> dict[str, Any]:
    """A judge row whose one part gives `verdict`."""
    evidence = [{"text": t, "chunk_ids": ids} for t, ids in claims]
    level = {"strong": "shown", "partial": "close", "gap": "missing"}[verdict]
    return {"requirement": req, "evidence": evidence, "parts": [{"asked": req, "level": level}]}


def judged(matches: list[dict[str, Any]], summary: str = "A good fit.") -> FakeReply:
    return FakeReply(text=json.dumps({"matches": matches, "summary": summary}),
                     tokens_in=300, tokens_out=80)


def human_text(call: list[BaseMessage]) -> str:
    return str(call[-1].content)


PY = chunk("c-py", "Maaz builds agents in Python and LangGraph.")
VOICE = chunk("c-gap", "Maaz has not built a production voice agent.")


# ---- T4.1: the job description is cut before call 1


def test_cut_words_keeps_the_first_2000() -> None:
    text = " ".join(f"w{i}" for i in range(3000))
    cut = cut_words(text)
    assert len(cut.split()) == MAX_JD_WORDS == 2000
    assert cut.split()[-1] == "w1999"
    assert cut_words("short text") == "short text"


def test_t4_1_3000_word_description_is_cut_to_2000_before_call_1() -> None:
    jd = " ".join(f"w{i}" for i in range(3000))
    model = FakeChatModel(script=[extraction([])])
    JobMatchAgent(MapRetriever({}), model).run(jd)
    sent = human_text(model.inputs[0])
    assert re.search(r"\bw1999\b", sent)
    assert not re.search(r"\bw2000\b", sent)


# ---- T4.2: at most 12 requirements


def test_t4_2_twenty_requirements_keep_the_first_12() -> None:
    reqs = [f"Requirement {i}" for i in range(20)]
    retriever = MapRetriever({})
    model = FakeChatModel(script=[extraction(reqs)])
    result = JobMatchAgent(retriever, model).run("jd").result
    assert MAX_REQUIREMENTS == 12
    assert [m.requirement for m in result.matches] == reqs[:12]
    assert retriever.calls == reqs[:12]


# ---- T4.3: no chunk, no model question


def test_t4_3_requirement_without_chunks_is_a_gap_the_model_is_not_asked_about() -> None:
    retriever = MapRetriever({"Python": [PY]})
    model = FakeChatModel(script=[
        extraction(["Python", "Production voice agent"]),
        judged([match("Python", "strong", ("He builds agents in Python.", ["c-py"]))]),
    ])
    result = JobMatchAgent(retriever, model).run("jd").result
    judge_input = human_text(model.inputs[1])
    assert "Python" in judge_input
    assert "Production voice agent" not in judge_input
    by_req = {m.requirement: m for m in result.matches}
    assert by_req["Production voice agent"].verdict == "gap"
    assert by_req["Production voice agent"].evidence == []
    assert by_req["Python"].verdict == "strong"


def test_when_every_requirement_is_a_gap_the_judge_is_not_called() -> None:
    model = FakeChatModel(script=[extraction(["A", "B"])])
    reply = JobMatchAgent(MapRetriever({}), model).run("jd")
    assert model.calls == 1
    assert [m.verdict for m in reply.result.matches] == ["gap", "gap"]


def test_top_two_chunks_per_requirement_and_duplicates_sent_once() -> None:
    extra = [chunk("c-3", "third"), chunk("c-4", "fourth")]
    retriever = MapRetriever({"A": [PY, VOICE, *extra], "B": [PY]})
    model = FakeChatModel(script=[extraction(["A", "B"]), judged([])])
    JobMatchAgent(retriever, model).run("jd")
    judge_input = human_text(model.inputs[1])
    assert judge_input.count("[c-py]") == 1  # shared by A and B, sent once
    assert "[c-gap]" in judge_input
    assert "[c-3]" not in judge_input and "[c-4]" not in judge_input


# ---- T4.4: a verdict needs a valid citation


def test_t4_4_strong_with_an_invalid_chunk_id_becomes_gap() -> None:
    retriever = MapRetriever({"Python": [PY]})
    model = FakeChatModel(script=[
        extraction(["Python"]),
        judged([match("Python", "strong", ("He builds agents.", ["c-invented"]))]),
    ])
    reply = JobMatchAgent(retriever, model).run("jd")
    only = reply.result.matches[0]
    assert (only.verdict, only.evidence) == ("gap", [])
    assert reply.answer.claims == []


def test_partial_without_any_citation_becomes_gap() -> None:
    retriever = MapRetriever({"Python": [PY]})
    model = FakeChatModel(script=[
        extraction(["Python"]),
        judged([match("Python", "partial", ("He builds agents.", []))]),
    ])
    assert JobMatchAgent(retriever, model).run("jd").result.matches[0].verdict == "gap"


def test_a_number_that_is_not_in_the_cited_chunk_drops_the_claim_and_the_verdict() -> None:
    retriever = MapRetriever({"Python": [PY]})
    model = FakeChatModel(script=[
        extraction(["Python"]),
        judged([match("Python", "strong", ("He has 9 years of Python.", ["c-py"]))]),
    ])
    assert JobMatchAgent(retriever, model).run("jd").result.matches[0].verdict == "gap"


def test_a_valid_verdict_keeps_its_evidence_and_feeds_the_answer_claims() -> None:
    retriever = MapRetriever({"Python": [PY], "Voice": [VOICE]})
    model = FakeChatModel(script=[
        extraction(["Python", "Voice"]),
        judged([
            match("Python", "strong", ("He builds agents in Python.", ["c-py"])),
            match("Voice", "gap"),
        ]),
    ])
    reply = JobMatchAgent(retriever, model).run("jd")
    python, voice = reply.result.matches
    assert python.verdict == "strong" and python.evidence[0].chunk_ids == ["c-py"]
    assert voice.verdict == "gap"
    assert [c.chunk_ids for c in reply.answer.claims] == [["c-py"]]
    assert reply.answer.status == "answered"
    assert "Python" in reply.message and "Strong match" in reply.message
    assert reply.result.role_title == "AI Engineer"


def test_a_judge_answer_missing_a_requirement_makes_it_a_gap() -> None:
    retriever = MapRetriever({"A": [PY], "B": [VOICE]})
    model = FakeChatModel(script=[
        extraction(["A", "B"]),
        judged([match("A", "strong", ("He builds agents in Python.", ["c-py"]))]),
    ])
    verdicts = [m.verdict for m in JobMatchAgent(retriever, model).run("jd").result.matches]
    assert verdicts == ["strong", "gap"]


def test_an_unparseable_judge_reply_makes_every_requirement_a_gap() -> None:
    retriever = MapRetriever({"A": [PY]})
    model = FakeChatModel(script=[extraction(["A"]), FakeReply(text="not json")])
    reply = JobMatchAgent(retriever, model).run("jd")
    assert [m.verdict for m in reply.result.matches] == ["gap"]


def test_an_unparseable_extraction_asks_the_visitor_to_paste_again() -> None:
    model = FakeChatModel(script=[FakeReply(text="not json")])
    reply = JobMatchAgent(MapRetriever({}), model).run("jd")
    assert model.calls == 1
    assert reply.result.matches == []
    assert "requirements" in reply.message.lower()


def test_the_summary_is_checked_for_numbers_not_in_the_chunks() -> None:
    retriever = MapRetriever({"A": [PY]})
    model = FakeChatModel(script=[
        extraction(["A"]),
        judged([match("A", "strong", ("He builds agents in Python.", ["c-py"]))],
               summary="He has 12 years of experience."),
    ])
    reply = JobMatchAgent(retriever, model).run("jd")
    assert "12 years" not in reply.result.summary
    assert "12 years" not in reply.message


# ---- T4.5: exactly two model calls


def test_t4_5_one_run_makes_exactly_two_model_calls() -> None:
    retriever = MapRetriever({"A": [PY], "B": [PY], "C": []})
    model = FakeChatModel(script=[
        extraction(["A", "B", "C"]),
        judged([match("A", "strong", ("He builds agents in Python.", ["c-py"]))]),
    ])
    JobMatchAgent(retriever, model).run("jd")
    assert model.calls == 2
    # a third call would raise: the fake's script holds exactly two replies


# ---- T4.11: budget is checked before and charged after both calls


class FakeBudget:
    def __init__(self, exhausted_after: int | None = None) -> None:
        self.events: list[str] = []
        self.recorded: list[tuple[int, int]] = []
        self._exhausted_after = exhausted_after

    def check(self) -> None:
        self.events.append("check")
        if self._exhausted_after is not None and len(self.recorded) >= self._exhausted_after:
            raise BudgetExceeded("used up")

    def record(self, tokens_in: int, tokens_out: int, cost_usd: float = 0.0) -> None:
        self.events.append("record")
        self.recorded.append((tokens_in, tokens_out))


def test_t4_11_budget_is_checked_and_charged_on_both_calls() -> None:
    budget = FakeBudget()
    model = FakeChatModel(script=[
        extraction(["A"]),
        judged([match("A", "strong", ("He builds agents in Python.", ["c-py"]))]),
    ])
    JobMatchAgent(MapRetriever({"A": [PY]}), model, budget=budget).run("jd")
    assert budget.events == ["check", "record", "check", "record"]
    assert budget.recorded == [(100, 20), (300, 80)]


def test_t4_11_over_budget_before_call_1_makes_no_call() -> None:
    model = FakeChatModel(script=[])
    with pytest.raises(BudgetExceeded):
        JobMatchAgent(MapRetriever({}), model, budget=FakeBudget(exhausted_after=0)).run("jd")
    assert model.calls == 0


def test_t4_11_over_budget_before_call_2_makes_no_second_call() -> None:
    model = FakeChatModel(script=[extraction(["A"])])
    with pytest.raises(BudgetExceeded):
        JobMatchAgent(MapRetriever({"A": [PY]}), model, budget=FakeBudget(exhausted_after=1)).run(
            "jd"
        )
    assert model.calls == 1


def test_iqama_is_never_listed_as_a_requirement() -> None:
    """The content leaves out his status, so a verdict on it would be a false gap."""
    model = FakeChatModel(script=[extraction(["Python", "Transferable iqama"]),
                                  judged([match("Python", "strong", ("Uses Python.", ["c-py"]))])])
    reply = JobMatchAgent(MapRetriever({"Python": [PY]}), model).run("jd")
    assert [m.requirement for m in reply.result.matches] == ["Python"]
    assert "iqama" not in reply.message.lower()


@pytest.mark.parametrize(
    "line",
    ["Send your CV and your GitHub", "Please submit your resume", "Apply with a CV",
     "Share your updated portfolio"],
)
def test_how_to_apply_is_not_a_requirement(line: str) -> None:
    assert Extraction(requirements=["Python", line]).requirements == ["Python"]


@pytest.mark.parametrize(
    "line",
    ["Provide application support", "Share knowledge with your team", "Send email campaigns",
     "Experience with GitHub Actions", "Build a CV parsing pipeline"],
)
def test_real_requirements_are_kept(line: str) -> None:
    assert Extraction(requirements=[line]).requirements == [line]


def test_a_requirement_with_years_also_gets_the_job_history() -> None:
    """The dated roles ranked too low for "4+ years of UiPath" and never reached the judge."""
    tools, roles = chunk("c-tools", "Uses UiPath."), chunk("c-roles", "RPA Developer, 2020-2026.")
    reqs = ["4+ years of UiPath", "3 years of SQL", "UiPath", "9 years of COBOL"]
    retriever = MapRetriever({reqs[0]: [tools], reqs[1]: [roles], reqs[2]: [tools],
                              HISTORY_QUERY: [roles]})
    model = FakeChatModel(script=[extraction(reqs), judged([match(r, "gap") for r in reqs[:3]])])
    JobMatchAgent(retriever, model).run("jd")
    sent = human_text(model.inputs[1])
    assert "1. 4+ years of UiPath (chunks: c-tools, c-roles)" in sent
    assert "2. 3 years of SQL (chunks: c-roles)" in sent  # not listed twice
    assert "3. UiPath (chunks: c-tools)" in sent
    assert "COBOL" not in sent  # nothing found for the skill itself: still a gap
    assert retriever.calls.count(HISTORY_QUERY) == 1


def test_plans_are_not_shown_to_the_judge() -> None:
    """The judge reported "Run the evaluation set in CI" (a plan on the site) as experience."""
    whole = (
        "### Prove it works\n\nPractices I follow\n\n- Build the answer key first.\n\n"
        "At larger scale, I would add\n\n- Run the evaluation set in CI.\n\n"
        "Applied in: Invoice Desk\n\n### Next pattern\n\nPractices I follow\n\n- Cap tool calls."
        "\n\nAt larger scale, I would add\n\n- Queues for parallel runs."
    )
    tail = "and keep rollback.\n- Swap the provider.\n\nApplied in: Workbay\n\n### More\n\nText."
    kept = without_plans(chunk("c", whole)).text
    for text in ("Build the answer key", "Applied in: Invoice Desk", "Cap tool calls"):
        assert text in kept
    assert "in CI" not in kept and "Queues" not in kept
    assert without_plans(chunk("c", tail)).text == "Applied in: Workbay\n\n### More\n\nText."
    normal = "### A\n\nPractices I follow\n\n- One.\n\nApplied in: X"
    assert without_plans(chunk("c", normal)).text == normal
    assert without_plans(PY) == PY


def test_no_plan_from_the_committed_index_reaches_the_judge() -> None:
    con = sqlite3.connect(INDEX)
    rows = con.execute("select id, text from chunks where text like '%Applied in:%'").fetchall()
    con.close()
    assert rows
    for cid, text in rows:
        kept = without_plans(chunk(cid, text)).text
        assert "I would add" not in kept, cid


@pytest.mark.parametrize(
    "claim, shown",
    [
        ("Maaz lists UiPath among his tools, but the 4+ years are not stated.",
         "Maaz lists UiPath among his tools."),
        ("Used UiPath from 2020 to 2026, which is over 5 years.", "Used UiPath from 2020 to 2026."),
        ("Has 4+ years of UiPath.", "The cited source mentions UiPath."),
        ("While Maaz worked with UiPath, 4 years are not stated.",
         "The cited source mentions UiPath."),
    ],
)
def test_an_unsupported_number_never_turns_shown_skill_into_a_gap(claim: str, shown: str) -> None:
    """Live finding: the number check dropped all UiPath evidence and the row became a gap."""
    req = "4+ years of UiPath"
    tools = chunk("c-t", "UiPath, REFramework. RPA Developer, 2020 to 2026.")
    model = FakeChatModel(script=[extraction([req]),
                                  judged([match(req, "strong", (claim, ["c-t"]))])])
    reply = JobMatchAgent(MapRetriever({req: [tools]}), model).run("jd")
    (row,) = reply.result.matches
    assert (row.verdict, [c.text for c in row.evidence]) == ("partial", [shown])
    assert reply.trace[-1].data["dropped"][0]["text"] == claim


def test_a_claim_is_never_cut_inside_a_number() -> None:
    """"More than 1,000 files" must not become "more than 1"."""
    req = "Document automation"
    model = FakeChatModel(script=[extraction([req]), judged([
        match(req, "strong", ("Maaz processed more than 1,000 files.", ["c-t"]))])])
    retriever = MapRetriever({req: [chunk("c-t", "Processed 1 file type.")]})
    (row,) = JobMatchAgent(retriever, model).run("jd").result.matches
    assert (row.verdict, row.evidence) == ("gap", [])


def test_dates_from_a_chunk_that_never_names_the_skill_are_not_evidence() -> None:
    """Live finding: "UiPath from 2020 to 2026" cited a job history that never says UiPath."""
    req = "4+ years of UiPath"
    tools, roles = chunk("c-t", "Tools: UiPath."), chunk("c-r", "RPA Developer, 2020 to 2026.")
    retriever = MapRetriever({req: [tools], HISTORY_QUERY: [roles]})
    bad, good = "Used UiPath from 2020 to 2026.", "RPA Developer from 2020 to 2026."

    def texts(*claims: tuple[str, list[str]]) -> list[str]:
        model = FakeChatModel(script=[extraction([req]), judged([match(req, "partial", *claims)])])
        (row,) = JobMatchAgent(retriever, model).run("jd").result.matches
        assert row.verdict == "partial"
        return [c.text for c in row.evidence]

    assert texts((bad, ["c-r"]), (good, ["c-r"])) == [good]
    assert texts((bad, ["c-r", "c-t"])) == [bad]
    assert texts((bad, ["c-r"])) == ["The cited source mentions UiPath."]


def test_years_without_a_named_skill_keep_a_neutral_claim() -> None:
    req = "4+ years in automation"
    model = FakeChatModel(script=[
        extraction([req]), judged([match(req, "strong", ("Has 4 years.", ["c-py"]))])])
    (row,) = JobMatchAgent(MapRetriever({req: [PY]}), model).run("jd").result.matches
    assert (row.verdict, row.evidence[0].text) == ("partial", UNCHECKED_TEXT)


def test_the_judge_is_told_how_many_matches_to_return() -> None:
    model = FakeChatModel(script=[extraction(["Python", "RAG"]), judged([])])
    JobMatchAgent(MapRetriever({"Python": [PY], "RAG": [PY]}), model).run("jd")
    assert "Requirements (2, so return 2 matches):" in human_text(model.inputs[1])


def test_a_known_gap_is_never_turned_into_a_neutral_claim() -> None:
    req = "PII masking"
    gaps = chunk("c-g", "- Maaz has not yet shipped production PII masking.")
    model = FakeChatModel(script=[
        extraction([req]), judged([match(req, "strong", ("Built 9 PII tools.", ["c-g"]))])])
    (row,) = JobMatchAgent(MapRetriever({req: [gaps]}), model).run("jd").result.matches
    assert row.verdict == "gap"


def test_one_unknown_source_does_not_drop_a_claim_with_a_valid_one() -> None:
    """Live finding: one wrong id among three turned a strong row into a gap."""
    def row(claim: str, ids: list[str]) -> Any:
        model = FakeChatModel(script=[
            extraction(["Python"]), judged([match("Python", "strong", (claim, ids))])])
        return JobMatchAgent(MapRetriever({"Python": [PY]}), model).run("jd").result.matches[0]

    good = row("Builds agents in Python.", ["c-py", "made-up"])
    assert (good.verdict, good.evidence[0].chunk_ids) == ("strong", ["c-py"])
    assert row("Builds agents in Python.", ["made-up"]).verdict == "gap"
    assert row("Has 9 years of Python.", ["c-py", "made-up"]).verdict == "gap"


# ---- steadier verdicts: the judge rates parts, code sets the verdict


@pytest.mark.parametrize(
    ("levels", "verdict"),
    [
        (["shown"], "strong"),
        (["shown", "shown"], "strong"),
        (["shown", "missing"], "partial"),
        (["close"], "partial"),
        (["close", "missing"], "partial"),
        (["missing", "missing"], "gap"),
        ([], "gap"),
    ],
)
def test_the_verdict_follows_from_the_parts(levels: list[str], verdict: str) -> None:
    row = match("Python", "strong", ("Builds agents in Python.", ["c-py"]))
    row["parts"] = [{"asked": f"part {i}", "level": v} for i, v in enumerate(levels)]
    model = FakeChatModel(script=[extraction(["Python"]), judged([row])])
    (only,) = JobMatchAgent(MapRetriever({"Python": [PY]}), model).run("jd").result.matches
    assert only.verdict == verdict
    assert bool(only.evidence) == (verdict != "gap")


SPOKEN = chunk("c-lang", "English (fluent), Arabic (basic, learning), Urdu (native).")


@pytest.mark.parametrize(
    ("req", "verdict"),
    [
        ("Arabic language skills", "partial"),
        ("Arabic and English language skills", "partial"),
        ("Advanced English", "strong"),
        ("Arabic or English", "strong"),
        ("Basic Arabic", "strong"),
    ],
)
def test_a_basic_level_is_never_a_strong_match(req: str, verdict: str) -> None:
    model = FakeChatModel(script=[
        extraction([req]), judged([match(req, "strong", ("Speaks the language.", ["c-lang"]))])])
    reply = JobMatchAgent(MapRetriever({req: [SPOKEN]}), model).run("jd")
    assert reply.result.matches[0].verdict == verdict
    # the judge's summary was written for "strong", so it goes when code lowers the verdict
    assert (reply.result.summary == "A good fit.") == (verdict == "strong")


def test_the_profile_is_searched_once_and_offered_for_every_requirement() -> None:
    skills, gaps = chunk("c-skills", "Certificates: REFramework."), chunk("c-gaps", "Not built: X.")
    retriever = MapRetriever({"Python": [PY], "RPA standards": [PY],
                              PROFILE_QUERIES[0]: [skills, VOICE], PROFILE_QUERIES[1]: [gaps]})
    row = match("RPA standards", "partial", ("Holds a REFramework certificate.", ["c-skills"]))
    model = FakeChatModel(script=[
        extraction(["Python", "RPA standards"]), judged([match("Python", "gap"), row]),
        extraction(["Python"]), judged([match("Python", "gap")])])
    agent = JobMatchAgent(retriever, model)
    reply = agent.run("jd")
    agent.run("another jd")
    assert [retriever.calls.count(q) for q in PROFILE_QUERIES] == [1, 1]
    assert "Chunks to check for every requirement: c-skills, c-gaps" in human_text(model.inputs[1])
    assert "[c-gap]" not in human_text(model.inputs[1])  # the best chunk of each search only
    assert [m.verdict for m in reply.result.matches] == ["gap", "partial"]


def test_evidence_and_summary_are_in_the_third_person() -> None:
    model = FakeChatModel(script=[
        extraction(["Python"]),
        judged([match("Python", "strong", ("I build agents in Python.", ["c-py"]))],
               summary="I fit well.")])
    result = JobMatchAgent(MapRetriever({"Python": [PY]}), model).run("jd").result
    assert result.matches[0].evidence[0].text == "Maaz builds agents in Python."
    assert result.summary == "Maaz fits well."


def test_a_keyword_only_profile_search_is_not_kept() -> None:
    class Down(MapRetriever):
        def retrieve(self, question: str) -> Retrieval:
            return Retrieval(super().retrieve(question).chunks, 0.0, keyword_only=True)

    retriever = Down({"Python": [PY]})
    one = [extraction(["Python"]), judged([match("Python", "gap")])]
    agent = JobMatchAgent(retriever, FakeChatModel(script=one + one))
    agent.run("jd")
    agent.run("jd")
    assert [retriever.calls.count(q) for q in PROFILE_QUERIES] == [2, 2]


@pytest.mark.parametrize(
    ("req", "verdict"),
    [
        ("Experience with Kubernetes", "partial"),
        ("Helm charts", "partial"),
        ("Running services on Kubernetes in production", "gap"),
        ("Experience with Terraform", "strong"),
    ],
)
def test_kubernetes_is_at_most_exercise_experience(req: str, verdict: str) -> None:
    source = chunk("c-aks", "Short exercise on AKS (Kubernetes) with Helm and Terraform.")
    text = "He used AKS, Helm and Terraform in a short exercise."
    model = FakeChatModel(script=[
        extraction([req]), judged([match(req, "strong", (text, ["c-aks"]))])])
    result = JobMatchAgent(MapRetriever({req: [source]}), model).run("jd").result
    (row,) = result.matches
    assert (row.verdict, bool(row.evidence)) == (verdict, verdict != "gap")
    told = " ".join([*(c.text for c in row.evidence), result.summary])
    assert told.count("does not run on Kubernetes") == 1  # the limit, wherever it is mentioned


@pytest.mark.parametrize(
    ("req", "claims", "verdict"),
    [
        ("Production multi-tenant experience", ["Built Workbay, a multi-tenant platform."],
         "partial"),
        ("Multi-tenant design", ["Built Workbay, a multi-tenant platform."], "strong"),
        ("Human approval in production", ["Built approvals in Workbay.", "Runs the COI agent."],
         "strong"),
    ],
)
def test_workbay_alone_is_not_production_experience(
    req: str, claims: list[str], verdict: str
) -> None:
    model = FakeChatModel(script=[
        extraction([req]), judged([match(req, "strong", *((c, ["c-py"]) for c in claims))])])
    (row,) = JobMatchAgent(MapRetriever({req: [PY]}), model).run("jd").result.matches
    assert row.verdict == verdict
    assert row.evidence[-1].text == WORKBAY_LIMIT


def test_workbay_evidence_is_known_by_its_section() -> None:
    req = "Production database security"
    own = Chunk("c-own", "src", "p.md", "Selected work > My own agent platform", "https://e.com",
                "abc123", "2026-01-01", "Row-level security tests.")
    model = FakeChatModel(script=[
        extraction([req]), judged([match(req, "strong", ("Tests row security.", ["c-own"]))])])
    (row,) = JobMatchAgent(MapRetriever({req: [own]}), model).run("jd").result.matches
    assert row.verdict == "partial"


def test_years_with_tools_are_strong_only_when_a_source_states_them() -> None:
    req = "4+ years of UiPath and SQL"
    both = ("Works with UiPath and SQL.", ["c-t"])
    for text, verdict in [
        ("UiPath and SQL.\nOver six years of projects.", "partial"),
        ("Six years of UiPath and SQL.", "strong"),
    ]:
        model = FakeChatModel(script=[extraction([req]), judged([match(req, "strong", both)])])
        retriever = MapRetriever({req: [chunk("c-t", text)]})
        (row,) = JobMatchAgent(retriever, model).run("jd").result.matches
        assert row.verdict == verdict


@pytest.mark.parametrize(
    ("req", "text", "verdict"),
    [
        ("Define standards for REFramework", "Built on REFramework.", "partial"),
        ("Define standards for REFramework", "He has never used REFramework.", "gap"),
        ("Experience with PyTorch", "Built on REFramework.", "gap"),
        ("Fine-tuning OpenAI models", "Uses OpenAI.", "gap"),
        ("Fine-tuning LLMs", "Uses LLMs.", "gap"),
    ],
)
def test_a_tool_he_used_is_never_a_gap(req: str, text: str, verdict: str) -> None:
    model = FakeChatModel(script=[extraction([req]), judged([match(req, "gap")])])
    retriever = MapRetriever({req: [chunk("c-t", text)]})
    (row,) = JobMatchAgent(retriever, model).run("jd").result.matches
    assert row.verdict == verdict


def test_a_name_from_another_chunk_we_sent_adds_that_chunk() -> None:
    req = "Experience with RAG"
    project, skills = chunk("c-p", "A help-desk agent."), chunk("c-s", "Skills: RAG.")
    model = FakeChatModel(script=[extraction([req]), judged([
        match(req, "strong", ("He lists RAG in his skills.", ["c-p"]))])])
    retriever = MapRetriever({req: [project, skills]})
    (row,) = JobMatchAgent(retriever, model).run("jd").result.matches
    assert (row.verdict, row.evidence[0].chunk_ids) == ("strong", ["c-p", "c-s"])


@pytest.mark.parametrize(
    ("summary", "kept"),
    [
        ("Strong in production approval. His Kubernetes work was an exercise rather than "
         "production use.", True),
        ("He knows Kubernetes. It runs in production.", False),
        ("He runs Kubernetes in production. He knows Python.", False),
    ],
)
def test_a_summary_is_held_to_the_limits_by_sentence(summary: str, kept: bool) -> None:
    model = FakeChatModel(script=[
        extraction(["Python"]),
        judged([match("Python", "strong", ("Builds agents in Python.", ["c-py"]))], summary)])
    result = JobMatchAgent(MapRetriever({"Python": [PY]}), model).run("jd").result
    assert result.summary.startswith(summary) == kept
