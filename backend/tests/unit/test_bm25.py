import sqlite3

import pytest

from app.retrieval.bm25 import create_tables, fts_query, insert_chunks, search
from app.retrieval.chunk import Chunk


def make(cid: str, source: str, section: str, text: str) -> Chunk:
    return Chunk(cid, source, "a.md", section, f"https://x/{cid}", "c" * 40, "t", text)


FIXTURE = [
    make(
        "invoice-desk-readme-00",
        "invoice-desk",
        "invoice-desk > Architecture: the LangGraph version",
        "The review flow is a LangGraph graph. Human review uses an interrupt so the graph "
        "pauses until a person decides, and the pause survives a server restart.",
    ),
    make(
        "portfolio-readme-03",
        "portfolio",
        "Patterns",
        "I build agents with LangGraph and LangChain and trace them with LangSmith.",
    ),
    make(
        "feedback-agent-readme-01",
        "feedback-agent",
        "feedback-agent > Design",
        "A help-desk agent answers from a knowledge base. A person can interrupt and correct "
        "an answer with a thumbs down.",
    ),
    make(
        "portfolio-coi-00",
        "portfolio",
        "Certificate of insurance agent",
        "An agent on Azure AI Foundry classifies requests and a servicer approves each "
        "certificate before it goes out.",
    ),
]


@pytest.fixture
def con() -> sqlite3.Connection:
    c = sqlite3.connect(":memory:")
    create_tables(c)
    insert_chunks(c, FIXTURE)
    return c


# T1.6
def test_langgraph_interrupt_ranks_invoice_desk_first(con: sqlite3.Connection) -> None:
    hits = search(con, "LangGraph interrupt")
    assert hits[0].id == "invoice-desk-readme-00"
    assert {h.id for h in hits} >= {"portfolio-readme-03", "feedback-agent-readme-01"}


def test_scores_are_best_first(con: sqlite3.Connection) -> None:
    hits = search(con, "LangGraph interrupt")
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_limit_applies(con: sqlite3.Connection) -> None:
    assert len(search(con, "LangGraph interrupt agent", limit=2)) == 2


def test_section_path_is_searchable(con: sqlite3.Connection) -> None:
    assert search(con, "certificate of insurance")[0].id == "portfolio-coi-00"


def test_stemming_matches_plurals(con: sqlite3.Connection) -> None:
    assert "portfolio-coi-00" in [h.id for h in search(con, "certificates")]


def test_no_match_returns_empty(con: sqlite3.Connection) -> None:
    assert search(con, "best pizza in Riyadh") == []


@pytest.mark.parametrize(
    "question",
    ['"unbalanced', "AND OR NOT", "NEAR(", "col:term", "a* b-c", "(((", "it's", "", "   ", "?!"],
)
def test_odd_questions_never_raise(con: sqlite3.Connection, question: str) -> None:
    assert isinstance(search(con, question), list)


def test_fts_query_quotes_every_token_and_joins_with_or() -> None:
    assert fts_query('What is "LangGraph"?') == '"What" OR "is" OR "LangGraph"'
    assert fts_query("?!") is None


def test_insert_rejects_duplicate_ids(con: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        insert_chunks(con, [FIXTURE[0]])


def test_chunks_table_has_the_columns_t15_reads(con: sqlite3.Connection) -> None:
    row = con.execute("select id, section_path, text from chunks limit 1").fetchone()
    assert row[0] == "invoice-desk-readme-00"
