"""Skills and projects: no claim links a skill to a project for which the content does not list
it (Maaz, 1 January 2027). The links are read from the committed index."""

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from app.agents.jobmatch import JobMatchAgent
from app.agents.research import Claim, ResearchAgent
from app.guards.output import check_skills
from app.retrieval.chunk import Chunk
from app.retrieval.names import Skills, load_names
from tests.fakes import FakeChatModel, FakeReply, FakeRetriever

INDEX = Path(__file__).resolve().parents[2] / "content" / "index.sqlite"
# What the live site said on 1 January 2027
LIVE = ("Python is used in multiple projects such as Invoice Desk and the private Workbay "
        "platform.")


@pytest.fixture(scope="module")
def con() -> sqlite3.Connection:
    return sqlite3.connect(f"file:{INDEX.as_posix()}?mode=ro", uri=True)


@pytest.fixture(scope="module")
def skills(con: sqlite3.Connection) -> Skills:
    return load_names(con).skills


def test_skills_are_read_per_project(skills: Skills) -> None:
    assert {"Python", "FastAPI", "LangGraph"} <= skills.uses["invoice desk"].keys()
    assert {"TypeScript", "Supabase", "SQL"} <= skills.uses["workbay"].keys()
    assert not {"Python", "LangGraph", "UiPath", "pgvector"} & skills.uses["workbay"].keys()
    assert "Python" in skills.listed


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        (LIVE, False),
        ("Workbay uses Python.", False),
        ("Workbay is his own platform, built with Python.", False),
        ("Maaz built Workbay with LangGraph.", False),
        ("Interview Kit runs on Azure.", False),
        ("The TELUS bot was written in Java.", False),
        ("He used PostgreSQL with pgvector for Invoice Desk and Workbay.", False),
        ("The backend of Invoice Desk is Python with FastAPI.", True),
        ("He uses Python in Invoice Desk and TypeScript in Workbay.", True),
        ("Maaz knows Python and built Workbay.", True),
        ("Workbay does not use Python.", True),
        ("Workbay's Invoice Desk agent was ported from his Python project to TypeScript, and the "
         "Python tests served as the specification.", True),
        ("The TELUS bot runs on UiPath with REFramework.", True),
        ("Maaz lists Python among his languages.", True),
    ],
)
def test_a_skill_is_linked_only_to_projects_that_list_it(
    skills: Skills, text: str, kept: bool
) -> None:
    assert bool(check_skills([Claim(text=text, chunk_ids=["a"])], skills).kept) == kept


def test_a_claim_that_goes_on_about_a_project_is_checked_too(skills: Skills) -> None:
    first = Claim(text="Workbay is his own platform.", chunk_ids=["a"])
    more = Claim(text="It is written in Python.", chunk_ids=["a"])
    other = Claim(text="He writes Python.", chunk_ids=["a"])
    assert check_skills([first, more, other], skills).kept == [first, other]


def chunks(con: sqlite3.Connection, *ids: str) -> list[Chunk]:
    return [Chunk(*con.execute(
        "select id, source, path, section_path, url, commit_sha, fetched_at, text from chunks "
        "where id = ?", (i,)).fetchone()) for i in ids]


@pytest.mark.parametrize(
    "said",
    [[LIVE], ["Maaz built Workbay, his own multi-tenant platform."], ["Workbay uses Python."],
     [LIVE, "The backend of Invoice Desk is Python with FastAPI."]],
)
def test_a_job_that_asks_for_python_never_gets_workbay_as_proof(
    con: sqlite3.Connection, skills: Skills, said: list[str]
) -> None:
    found = chunks(con, "portfolio-readme-md-03", "portfolio-index-html-03")
    ids = [c.id for c in found]
    evidence = [{"text": t, "chunk_ids": ids} for t in said]
    row: dict[str, Any] = {"requirement": "Strong Python", "evidence": evidence,
                           "parts": [{"asked": "Python", "level": "shown"}]}
    model = FakeChatModel(script=[
        FakeReply(text=json.dumps({"role_title": None, "requirements": ["Strong Python"]})),
        FakeReply(text=json.dumps({"matches": [row], "summary": f"A good fit. {LIVE}"})),
    ])
    reply = JobMatchAgent(FakeRetriever(found), model, skills=skills).run("jd")
    (match,) = reply.result.matches
    assert match.verdict == "strong"
    assert "Invoice Desk" in match.evidence[0].text and "Python" in match.evidence[0].text
    assert "workbay" not in reply.message.lower()


def test_an_answer_never_says_that_workbay_uses_python(con: sqlite3.Connection) -> None:
    found = chunks(con, "portfolio-readme-md-03")
    said = {"status": "answered", "follow_ups": [], "claims": [
        {"text": "Workbay uses Python.", "chunk_ids": [found[0].id]},
        {"text": "Workbay is built with TypeScript and React.", "chunk_ids": [found[0].id]}]}
    agent = ResearchAgent(FakeRetriever(found), FakeChatModel(script=[
        FakeReply(text=json.dumps(said))]), names=load_names(con))
    text = " ".join(c.text for c in agent.ask("What is Workbay built with?").answer.claims)
    assert "Python" not in text and "TypeScript" in text
