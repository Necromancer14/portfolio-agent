"""Three checks in code: a listed skill is never a plain gap, a month with a year must be in the
cited section, and so must years joined to a skill."""

import json
import sqlite3
from pathlib import Path

import pytest

from app.agents.jobmatch import JobMatch, JobMatchAgent
from app.agents.research import Claim
from app.guards.output import check_numbers, check_years
from app.retrieval.chunk import Chunk
from app.retrieval.names import Skills, load_names
from tests.fakes import FakeChatModel, FakeReply
from tests.unit.test_jobmatch import MapRetriever, chunk

INDEX = Path(__file__).resolve().parents[2] / "content" / "index.sqlite"
SKILLS_SECTION = "portfolio-readme-md-05"
OTHER = chunk("c-other", "A help-desk agent with keyword retrieval.")


@pytest.fixture(scope="module")
def skills() -> Skills:
    return load_names(sqlite3.connect(f"file:{INDEX.as_posix()}?mode=ro", uri=True)).skills


def run(skills: Skills, req: str, level: str = "missing", claim: str | list[str] = "",
        source: Chunk = OTHER, summary: str = "The only gap is this.") -> JobMatch:
    claims = [claim] if isinstance(claim, str) else claim
    evidence = [{"text": c, "chunk_ids": [source.id]} for c in claims if c]
    row = {"requirement": req, "evidence": evidence, "parts": [{"asked": req, "level": level}]}
    model = FakeChatModel(script=[
        FakeReply(text=json.dumps({"role_title": None, "requirements": [req]})),
        FakeReply(text=json.dumps({"matches": [row], "summary": summary})),
    ])
    return JobMatchAgent(MapRetriever({req: [source]}), model, skills=skills).run("jd").result


@pytest.mark.parametrize("req", ["RAG and vector search.", "Strong SQL skills.",
                                 "Knowledge of Terraform.", "Docker or Podman",
                                 "Experience with RAG.", "Experience with Docker."])
def test_a_listed_skill_is_partial_and_cites_the_skills_section(skills: Skills, req: str) -> None:
    result = run(skills, req)
    (row,) = result.matches
    assert row.verdict == "partial"
    assert [c.chunk_ids for c in row.evidence] == [[SKILLS_SECTION]]
    assert row.evidence[0].text.startswith("Maaz lists ")
    assert "only gap" not in result.summary  # the judge wrote that for its own verdict


@pytest.mark.parametrize("req", [
    "Hands-on experience with RAG.", "Proven experience with SQL.", "SQL experience.",
    "Strong experience with Docker.", "Extensive experience with SQL.",
    "Experience building RAG systems.", "Experience with RAG in production.",
    "Experience with Kubernetes.", "Experience with voice agents in Python.",
    "Senior experience with Python.", "Experience with leading Python teams.",
    "RAG in production.", "5+ years of Python.", "Expert in Python.",
    "Kubernetes and Helm.", "Voice agents built with Python.", "PII masking in Python.",
    "Machine learning with Python.", "Fine-tuning OpenAI models.",
    "Fluent Arabic.", "Arabic language skills.", "PyTorch.",
])
def test_other_gaps_stay_gaps(skills: Skills, req: str) -> None:
    (row,) = run(skills, req).matches
    assert (row.verdict, row.evidence) == ("gap", [])


def test_a_verdict_above_gap_is_not_touched(skills: Skills) -> None:
    claim = "He built a help-desk agent with keyword retrieval."
    (row,) = run(skills, "RAG.", "shown", claim).matches
    assert row.verdict == "strong" and row.evidence[0].text == claim


JOBS = "| Nov 2020 to Nov 2022 | RPA Developer |\nBS Software Engineering, 2016 to 2020"


@pytest.mark.parametrize(("text", "kept"), [
    ("He worked as a developer from Nov 2020.", True),
    ("He worked as a developer from November 2020 to Nov. 2022.", True),
    ("He studied until 2020.", True),
    ("His roles date from Feb 2020 onward.", False),  # 2020 is there, but not February
    ("His roles date from February, 2020.", False),
    ("He started in 2019.", False),
    ("His Marketing 2020 plan was a study project.", True),  # not March
])
def test_a_date_must_be_in_the_cited_section(text: str, kept: bool) -> None:
    claim = Claim(text=text, chunk_ids=["jobs"])
    assert bool(check_numbers([claim], {"jobs": JOBS}).kept) == kept


def test_a_wrong_date_never_reaches_the_visitor(skills: Skills) -> None:
    (row,) = run(skills, "4+ years of automation.", "shown",
                 "The experience summary lists dates from Feb 2020 onward.",
                 chunk("c-jobs", JOBS)).matches
    assert row.verdict == "partial" and "2020" not in row.evidence[0].text


WORK = ("For six years I have built and supported automation. "
        "Today that means AI agents on Azure.\nHe has three years of UiPath behind him.")


@pytest.mark.parametrize(("text", "kept"), [
    ("Six years of experience building AI agents on Azure, from discovery to production.", False),
    ("He has 6 years of experience with Python.", False),
    ("For six years, he has built AI agents.", False),
    ("He has six years of UiPath.", False),  # three are stated
    ("He has 3 years of UiPath.", True),
    ("He has three years of UiPath and Python.", False),  # not of Python
    ("He has six years of experience and uses Python.", True),
    ("He has six years of experience; he builds AI agents.", True),
    ("He has six years of automation work.", True),
    ("He builds AI agents with Python.", True),
])
def test_years_of_a_skill_need_one_sentence_that_says_so(
    skills: Skills, text: str, kept: bool
) -> None:
    claim = Claim(text=text, chunk_ids=["work"])
    assert bool(check_years([claim], {"work": WORK}, skills).kept) == kept


def test_years_of_a_skill_never_reach_the_visitor(skills: Skills) -> None:
    result = run(skills, "3+ years building AI systems.", "shown",
                 "Six years of experience building AI agents on Azure.", chunk("c-work", WORK))
    (row,) = result.matches
    assert row.verdict == "partial" and "ix years" not in row.evidence[0].text


@pytest.mark.parametrize(("req", "verdict"), [
    ("3+ years building AI systems.", "partial"),
    ("Building AI systems.", "strong"),  # asks for no years
])
def test_a_dropped_years_claim_caps_a_requirement_that_asks_for_years(
    skills: Skills, req: str, verdict: str
) -> None:
    other = "He built and supported automation."
    said = ["Six years of experience building AI agents on Azure.", other]
    (row,) = run(skills, req, "shown", said, chunk("c-work", WORK)).matches
    assert (row.verdict, [c.text for c in row.evidence]) == (verdict, [other])


@pytest.mark.parametrize(("summary", "kept"), [
    ("He has six years of automation work.", True),
    ("He has six years of experience building AI agents.", False),
])
def test_the_summary_has_the_same_rule(skills: Skills, summary: str, kept: bool) -> None:
    claim = "He built and supported automation."
    result = run(skills, "Automation work.", "shown", claim, chunk("c-work", WORK), summary)
    assert (summary in result.summary) == kept


def history() -> Chunk:
    con = sqlite3.connect(f"file:{INDEX.as_posix()}?mode=ro", uri=True)
    (text,) = con.execute("select text from chunks where id = ?", [SKILLS_SECTION]).fetchone()
    return chunk(SKILLS_SECTION, text)


NOT_STATED = "He has held RPA roles, but the years of experience are not stated."
ROLES = "Maaz held RPA and automation roles from November 2020 to February 2026."


@pytest.mark.parametrize("req", [
    "4+ years in software or automation", "At least 4 years of experience in RPA.",
    "5+ years of RPA/automation experience", "3-5 years in business process automation",
    "Minimum 3 years' hands-on experience with robotic process automation",
])
def test_dated_roles_answer_years_in_automation(skills: Skills, req: str) -> None:
    summary = "The years of experience are not stated."
    result = run(skills, req, "close", NOT_STATED, history(), summary)
    (row,) = result.matches
    assert (row.verdict, [c.text for c in row.evidence]) == ("strong", [ROLES])
    assert row.evidence[0].chunk_ids == [SKILLS_SECTION]
    assert check_numbers(row.evidence, {SKILLS_SECTION: history().text}).kept
    assert "not stated" not in result.summary


@pytest.mark.parametrize("req", [
    "6+ years of automation", "3-6 years in RPA", "4+ years of UiPath and SQL",
    "4+ years in automation with UiPath", "4+ years in RPA or automation using Python",
    "4+ years in test automation", "4+ years of software engineering",
    "4+ years in software and automation", "4+ years of AI automation",
    "4+ years of RPA in banking", "4+ years leading automation teams",
    "4+ years of production automation", "5+ years of experience, 2 in Kubernetes",
])
def test_other_years_are_left_to_the_judge(skills: Skills, req: str) -> None:
    (row,) = run(skills, req, "close", NOT_STATED, history()).matches
    assert row.verdict == "partial"
    assert ROLES not in [c.text for c in row.evidence]


def test_short_or_undated_roles_do_not_count(skills: Skills) -> None:
    jobs = ("| Nov 2020 to Nov 2022 | RPA Developer | Oz |\n"
            "| Nov 2022 to Nov 2026 | Consultant | Oz |\n| Nov 2026 to present | RPA Lead | Oz |")
    (row,) = run(skills, "3+ years of RPA", "close", NOT_STATED, chunk("c-jobs", jobs)).matches
    assert row.verdict == "partial"


PYTHON = "Maaz used Python in Invoice Desk."
LISTED = "Maaz lists Python among the tools he works with."


@pytest.mark.parametrize("req", ["Strong Python", "Strong Python skills.", "Python",
                                 "Proven hands-on experience with Python."])
@pytest.mark.parametrize(("level", "claim"), [("close", LISTED), ("missing", "")])
def test_python_alone_is_strong_with_invoice_desk(
    skills: Skills, req: str, level: str, claim: str
) -> None:
    (row,) = run(skills, req, level, claim, history()).matches
    assert row.verdict == "strong" and row.evidence[0].text == PYTHON
    assert not any("Workbay" in c.text for c in row.evidence)


@pytest.mark.parametrize("req", ["Expert Python", "5+ years of Python", "Python and Django",
                                 "Python in production", "Clean, testable Python code"])
def test_more_than_python_is_left_to_the_judge(skills: Skills, req: str) -> None:
    (row,) = run(skills, req, "close", LISTED, history()).matches
    assert row.verdict == "partial" and row.evidence[0].text != PYTHON


@pytest.mark.parametrize(("text", "kept"), [
    ("Maaz worked with UiPath and SQL across his roles from November 2020 to February 2026.",
     False),
    ("He has used UiPath since 2020.", False),
    ("He has used UiPath since 2024.", True),
    ("He held RPA roles from November 2020 to February 2026.", True),
    ("He held RPA roles from November 2020; he works with UiPath.", True),
])
def test_job_dates_are_not_dates_of_a_skill(skills: Skills, text: str, kept: bool) -> None:
    source = {"jobs": f"{history().text}\nHe has used UiPath since 2024."}
    assert bool(check_years([Claim(text=text, chunk_ids=["jobs"])], source, skills).kept) == kept


def test_years_with_a_tool_show_where_he_used_it(skills: Skills) -> None:
    said = "Maaz worked with UiPath and SQL across his roles from November 2020 to February 2026."
    (row,) = run(skills, "4+ years of UiPath and SQL", "close", said, history()).matches
    assert row.verdict == "partial" and "2020" not in row.evidence[0].text
    assert row.evidence[0].text.startswith("Maaz used UiPath in ")


@pytest.mark.parametrize(("req", "said"), [("Strong Python", False),
                                           ("Porting Python code to TypeScript", True)])
def test_the_port_to_typescript_is_told_only_when_asked(
    skills: Skills, req: str, said: bool
) -> None:
    ported = "His Python invoice agent was later ported to TypeScript."
    source = chunk("c-port", f"{history().text}\n{ported}")
    (row,) = run(skills, req, "shown", [LISTED, ported], source).matches
    assert (ported in [c.text for c in row.evidence]) == said
    assert LISTED in [c.text for c in row.evidence]
