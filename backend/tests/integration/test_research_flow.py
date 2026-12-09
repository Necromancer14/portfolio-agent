"""T2.8: the Research agent end to end with real retrieval (fake embeddings), the real cache
and checks, and the fake chat model. No network."""

import json
import sqlite3

from sqlalchemy import create_engine

from app.agents.research import AnswerCache, ResearchAgent, index_version
from app.retrieval import bm25, vectors
from app.retrieval.chunk import Chunk
from app.retrieval.fuse import Retriever
from tests.fakes import FakeChatModel, FakeEmbedder, FakeReply

CHUNKS = [
    Chunk(
        "coi-00",
        "portfolio",
        "README.md",
        "Certificate of insurance agent",
        "https://x/coi-00",
        "c" * 40,
        "t",
        "The agent classifies insurance requests and covers 95% of them; "
        "a servicer approves each certificate.",
    ),
    Chunk(
        "invoice-00",
        "invoice-desk",
        "README.md",
        "Invoice Desk > Architecture",
        "https://x/invoice-00",
        "c" * 40,
        "t",
        "The review flow is a LangGraph graph with a human review interrupt.",
    ),
]
QUESTION = "How many insurance requests does the certificate agent cover?"


def make_index(embedder: FakeEmbedder) -> sqlite3.Connection:
    con = sqlite3.connect(":memory:")
    bm25.create_tables(con)
    vectors.create_vector_tables(con)
    bm25.insert_chunks(con, CHUNKS)
    vecs = embedder.embed_documents([f"{c.section_path}\n\n{c.text}" for c in CHUNKS])
    vectors.insert_vectors(
        con, embedder.model_id, embedder.dim, {c.id: v for c, v in zip(CHUNKS, vecs, strict=True)}
    )
    return con


def test_t2_8_full_path_emits_retrieve_model_check_in_order() -> None:
    embedder = FakeEmbedder()
    con = make_index(embedder)
    reply_text = json.dumps(
        {
            "status": "answered",
            "claims": [
                {"text": "The agent covers 95% of insurance requests.", "chunk_ids": ["coi-00"]},
                {"text": "It covers 97% of emails.", "chunk_ids": ["coi-00"]},
            ],
            "follow_ups": ["Who approves certificates?"],
        }
    )
    model = FakeChatModel(script=[FakeReply(text=reply_text, tokens_in=120, tokens_out=40)])
    agent = ResearchAgent(
        Retriever(con, embedder),
        model,
        cache=AnswerCache(create_engine("sqlite:///cache.db")),
        index_version=index_version(con),
    )

    reply = agent.ask(QUESTION)

    assert [e.kind for e in reply.trace] == ["retrieve", "model", "check"]
    retrieve, model_event, check = reply.trace
    assert "coi-00" in retrieve.data["chunk_ids"]
    assert [s["chunk_id"] for s in retrieve.data["scores"]] == retrieve.data["chunk_ids"]
    assert retrieve.data["best_cosine"] >= 0.55
    assert model_event.data["tokens_in"] == 120 and model_event.data["tokens_out"] == 40
    assert model_event.data["latency_ms"] >= 0
    assert [c["text"] for c in check.data["kept"]] == [
        "The agent covers 95% of insurance requests."
    ]
    assert [c["text"] for c in check.data["dropped"]] == ["It covers 97% of emails."]
    assert "97%" in check.data["dropped"][0]["reason"]
    assert reply.answer.status == "answered"

    again = agent.ask(QUESTION)
    assert [e.kind for e in again.trace] == ["cache"]
    assert model.calls == 1


def test_no_chunks_trace_has_retrieve_only() -> None:
    embedder = FakeEmbedder()
    con = make_index(embedder)
    agent = ResearchAgent(Retriever(con, embedder), FakeChatModel(script=[]))
    reply = agent.ask("best pizza in Riyadh")
    assert [e.kind for e in reply.trace] == ["retrieve"]
    assert reply.trace[0].data["chunk_ids"] == []
