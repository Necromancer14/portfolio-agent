"""Names in the index, and how research uses them to follow a chat."""

import json
import sqlite3

import pytest

from app.agents.research import Claim, ResearchAgent, merge, stands_alone, topic_of
from app.guards.output import check_skills
from app.retrieval import bm25
from app.retrieval.chunk import Chunk
from app.retrieval.fuse import ChunkScore, Retrieval
from app.retrieval.names import Names, load_names, load_skills
from tests.conftest import COMMITTED_INDEX
from tests.fakes import FakeChatModel, FakeReply


def chunk(cid: str, path: str, title: str, text: str, source: str = "portfolio") -> Chunk:
    return Chunk(cid, source, path, title, "u", "c", "t", text)


CHUNKS = [
    chunk("telus", "projects/T/README.md", "TELUS Business Connect: order processing",
          "An order bot. The results were fast, built with UiPath and Azure, Render."),
    chunk("desk", "README.md", "Invoice Desk > Results", "It uses UiPath, Azure, Render, orders.",
          source="invoice-desk"),
    chunk("page", "index.html", "What I work with", "The Results page. Orders, bots."),
]


@pytest.fixture(scope="module")
def names() -> Names:
    con = sqlite3.connect(":memory:")
    bm25.create_tables(con)
    bm25.insert_chunks(con, CHUNKS)
    return load_names(con)


def test_names_are_project_titles_and_always_capitalised_words(names: Names) -> None:
    assert names.projects == {"telus business connect", "telus", "invoice desk"}
    assert names.words == {"uipath", "azure"}  # not "results" (also in lower case), nor "render"


@pytest.mark.parametrize(("question", "alone"), [
    ("what did maaz build at telus?", True),
    ("what problem does invoice desk solve", True),
    ("does he know uipath well", True),
    ("did he build it at telus?", False),
    ("what were the results?", False),
    ("where did he study?", False),
])
def test_names_count_in_lower_case(names: Names, question: str, alone: bool) -> None:
    assert stands_alone(question, names) is alone


def turn(question: str, answer: str = "An order bot.") -> dict[str, object]:
    return {"question": question, "answer": answer}


def test_the_topic_of_a_follow_up(names: Names) -> None:
    telus, results = turn("What did he build at telus?"), turn("What were the results?")
    assert topic_of([turn("Who is he?"), telus], names) == "What did he build at telus?"
    assert topic_of([telus, results], names) == (
        "What did he build at telus? What were the results?"
    )
    which = turn("Which project was the fastest?", "TELUS Business Connect, then Invoice Desk.")
    assert topic_of([which], names) == (
        "Which project was the fastest? telus business connect invoice desk"
    )


def test_merge_takes_turns_without_repeats() -> None:
    def found(*ids: str, cosine: float) -> Retrieval:
        by_id = {c.id: c for c in CHUNKS}
        return Retrieval([by_id[i] for i in ids], cosine, [ChunkScore(i, 1.0, cosine) for i in ids])

    both = merge(found("telus", "page", cosine=0.6), found("desk", "telus", cosine=0.7))
    assert [c.id for c in both.chunks] == ["telus", "desk", "page"]
    assert [s.chunk_id for s in both.scores] == ["telus", "desk", "page"]
    assert both.best_cosine == 0.7


class ByWord:
    """Finds the TELUS chunk only when the search names TELUS."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def retrieve(self, question: str) -> Retrieval:
        self.calls.append(question)
        return Retrieval([CHUNKS[0 if "telus" in question.lower() else 1]], 0.9)


def test_a_follow_up_is_searched_with_its_topic(names: Names) -> None:
    """Live finding: "What were the results?" after TELUS never saw the TELUS project."""
    good = {"status": "answered", "claims": [{"text": "An order bot.", "chunk_ids": ["telus"]}],
            "follow_ups": []}
    retriever = ByWord()
    model = FakeChatModel(script=[FakeReply(text=json.dumps(good)) for _ in range(2)])
    agent = ResearchAgent(retriever, model, names=names)
    history = [turn("what did he build at telus?")]
    reply = agent.ask("What were the results?", history)
    assert reply.answer.claims[0].chunk_ids == ["telus"]
    assert retriever.calls == [
        "What were the results?", "what did he build at telus? What were the results?",
    ]
    agent.ask("what problem does invoice desk solve", history)
    assert len(retriever.calls) == 3  # names its own topic: one search, no history


def test_a_follow_up_leaves_out_the_write_ups_of_other_projects(names: Names) -> None:
    """Live finding: "What were the results?" after TELUS mixed in three other projects."""
    class All:
        def retrieve(self, question: str) -> Retrieval:
            return Retrieval(list(CHUNKS), 0.9, [ChunkScore(c.id, 1.0, 0.9) for c in CHUNKS])

    model = FakeChatModel(script=[FakeReply(text=json.dumps({"status": "abstained"}))] * 3)
    agent = ResearchAgent(All(), model, names=names)
    reply = agent.ask("What were the results?", [turn("what did he build at telus?")])
    assert reply.trace[0].data["chunk_ids"] == ["telus", "page"]  # the general page stays
    assert [s["chunk_id"] for s in reply.trace[0].data["scores"]] == ["telus", "page"]
    reply = agent.ask("what about invoice desk?", [turn("what did he build at telus?")])
    assert reply.trace[0].data["chunk_ids"] == ["telus", "desk", "page"]  # both are named
    reply = agent.ask("What were the results?", [turn("Who is he?", "An engineer.")])
    assert reply.trace[0].data["chunk_ids"] == ["telus", "desk", "page"]  # no project meant


PORTED = (
    "Workbay's invoice agent was ported from my Python project to TypeScript, with the Python "
    "tests serving as the specification."
)


def test_a_ported_or_denied_skill_is_not_listed_for_the_project() -> None:
    # Maaz: "Never say that Workbay uses Python, and don't count it as Python experience."
    con = sqlite3.connect(":memory:")
    bm25.create_tables(con)
    bm25.insert_chunks(con, [
        chunk("wb", "index.html", "Own work > Workbay",
              f"## Workbay\n\n{PORTED} Workbay's code is TypeScript, not Python.",
              source="workbay"),
        chunk("id", "README.md", "Invoice Desk", "# Invoice Desk\n\nInvoice Desk uses Python.",
              source="invoice-desk"),
        chunk("sk", "README.md", "What I work with",
              "## What I work with\n\n- **Languages:** Python, TypeScript"),
    ])
    skills = load_skills(con, frozenset({"workbay", "invoice desk"}))
    assert set(skills.uses["workbay"]) == {"TypeScript"}
    assert "Python" in skills.uses["invoice desk"]


@pytest.mark.parametrize(
    ("text", "requirement", "kept"),
    [
        ("Workbay uses Python.", "", False),
        (PORTED.replace("my", "his"), "", True),
        (PORTED.replace("my", "his"), "Strong Python", False),
        ("Python is used in his Invoice Desk product.", "Strong Python", True),
    ],
)
def test_the_committed_index_never_makes_workbay_python_proof(
    text: str, requirement: str, kept: bool
) -> None:
    if not COMMITTED_INDEX.is_file():
        pytest.skip("committed index not built on this machine")
    con = sqlite3.connect(f"file:{COMMITTED_INDEX.as_posix()}?mode=ro", uri=True)
    skills = load_names(con).skills
    con.close()
    checked = check_skills([Claim(text=text, chunk_ids=["x"])], skills, requirement)
    assert bool(checked.kept) is kept
