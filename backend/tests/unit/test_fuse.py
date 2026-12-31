import sqlite3
from typing import Any

import pytest

from app.retrieval import bm25, vectors
from app.retrieval.bm25 import Hit
from app.retrieval.chunk import Chunk
from app.retrieval.fuse import (
    BM25_DEPTH,
    EMBED_PAUSE_S,
    KEYWORD_ONLY_CHUNKS,
    RELEVANCE_THRESHOLD,
    Retriever,
    fuse,
    rrf,
)
from tests.fakes import FakeEmbedder


# T1.7. Hand computation, k = 60, ranks start at 1:
#   keyword list [a, b, c], vector list [b, d, a]
#   a = 1/61 + 1/63 = 0.032266     b = 1/62 + 1/61 = 0.032522
#   c = 1/63        = 0.015873     d = 1/62        = 0.016129
#   order: b, a, d, c
def test_rrf_matches_the_hand_computed_order_and_scores() -> None:
    result = rrf([["a", "b", "c"], ["b", "d", "a"]])
    assert [r[0] for r in result] == ["b", "a", "d", "c"]
    scores = dict(result)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 63)
    assert scores["c"] == pytest.approx(1 / 63)
    assert scores["d"] == pytest.approx(1 / 62)
    assert round(scores["b"], 6) == 0.032522 and round(scores["a"], 6) == 0.032266


def test_rrf_default_k_is_60() -> None:
    assert dict(rrf([["x"]]))["x"] == pytest.approx(1 / 61)
    assert dict(rrf([["x"]], k=10))["x"] == pytest.approx(1 / 11)


def test_rrf_ties_break_by_best_rank_then_id() -> None:
    # p and q each appear once at the same rank in different lists: tie, so id decides
    assert [r[0] for r in rrf([["q"], ["p"]])] == ["p", "q"]


def test_rrf_handles_empty_lists() -> None:
    assert rrf([[], []]) == []
    assert [r[0] for r in rrf([["a"], []])] == ["a"]


def test_fuse_takes_the_top_n_from_each_list_and_returns_top_max() -> None:
    kw = [Hit(f"k{i}", 10.0 - i) for i in range(12)]
    vec = [Hit(f"v{i}", 1.0 - i / 100) for i in range(12)]
    out = fuse(kw, vec, pool=10, limit=4)
    assert len(out) == 4
    assert {o for o, _ in out} <= {f"k{i}" for i in range(10)} | {f"v{i}" for i in range(10)}
    assert all(cid not in ("k10", "k11", "v10", "v11") for cid, _ in out)


# Step 8 (plan change): BM25 contributes only its top BM25_DEPTH (5) hits; vectors keep 10.
def test_fuse_takes_the_top_5_bm25_hits_and_top_10_vector_hits_by_default() -> None:
    kw = [Hit(f"k{i}", 10.0 - i) for i in range(12)]
    vec = [Hit(f"v{i}", 1.0 - i / 100) for i in range(12)]
    ids = {cid for cid, _ in fuse(kw, vec, limit=100)}
    assert BM25_DEPTH == 5
    assert ids == {f"k{i}" for i in range(5)} | {f"v{i}" for i in range(10)}


def test_fuse_bm25_depth_is_a_parameter() -> None:
    kw = [Hit(f"k{i}", 10.0 - i) for i in range(12)]
    ids = {cid for cid, _ in fuse(kw, [], limit=100, bm25_depth=10)}
    assert ids == {f"k{i}" for i in range(10)}


# T1.8
def chunk(cid: str, section: str, text: str) -> Chunk:
    return Chunk(cid, "s", "a.md", section, f"https://x/{cid}", "c" * 40, "t", text)


CHUNKS = [
    chunk(
        "invoice-desk-00",
        "invoice-desk > Architecture",
        "The review flow is a LangGraph graph with a human review interrupt that pauses "
        "until a person decides.",
    ),
    chunk(
        "portfolio-00",
        "Patterns",
        "Agents built with LangGraph and LangChain, traced with LangSmith.",
    ),
    chunk(
        "coi-00",
        "Certificate of insurance agent",
        "An agent on Azure classifies insurance requests and a servicer approves each certificate.",
    ),
]


def make_con(embedder: FakeEmbedder) -> sqlite3.Connection:
    con = sqlite3.connect(":memory:")
    bm25.create_tables(con)
    vectors.create_vector_tables(con)
    bm25.insert_chunks(con, CHUNKS)
    vecs = embedder.embed_documents([f"{c.section_path}\n\n{c.text}" for c in CHUNKS])
    vectors.insert_vectors(
        con, embedder.model_id, embedder.dim, {c.id: v for c, v in zip(CHUNKS, vecs, strict=True)}
    )
    embedder.document_calls.clear()
    return con


def test_relevant_question_returns_chunks_best_first() -> None:
    emb = FakeEmbedder()
    result = Retriever(make_con(emb), emb).retrieve("LangGraph review interrupt")
    assert result.chunks[0].id == "invoice-desk-00"
    assert result.best_cosine >= RELEVANCE_THRESHOLD
    assert len(result.chunks) <= 4


def test_each_returned_chunk_has_its_fused_score_and_cosine() -> None:
    emb = FakeEmbedder()
    con = make_con(emb)
    question = "LangGraph review interrupt"
    result = Retriever(con, emb, threshold=0.0).retrieve(question)
    assert [s.chunk_id for s in result.scores] == [c.id for c in result.chunks]
    fused = [s.fused for s in result.scores]
    assert fused == sorted(fused, reverse=True)
    vecs = vectors.load_vectors(con, emb.model_id, emb.dim)
    query = emb.embed_query(question)
    for s in result.scores:
        assert s.cosine == pytest.approx(vectors.cosine(query, vecs[s.chunk_id]))
    assert result.scores[0].cosine == pytest.approx(result.best_cosine)


def test_gated_or_blank_retrieval_has_no_scores() -> None:
    emb = FakeEmbedder()
    retriever = Retriever(make_con(emb), emb)
    assert retriever.retrieve("best pizza in Riyadh").scores == []
    assert retriever.retrieve("   ").scores == []


def test_unrelated_question_returns_no_chunks() -> None:
    emb = FakeEmbedder()
    result = Retriever(make_con(emb), emb).retrieve("best pizza in Riyadh")
    assert result.chunks == []
    assert result.best_cosine < RELEVANCE_THRESHOLD


def test_threshold_is_a_parameter() -> None:
    emb = FakeEmbedder()
    r = Retriever(make_con(emb), emb, threshold=0.99)
    assert r.retrieve("LangGraph review interrupt").chunks == []


def test_retriever_asks_bm25_for_bm25_depth_hits(monkeypatch: pytest.MonkeyPatch) -> None:
    emb = FakeEmbedder()
    con = make_con(emb)
    asked: list[int] = []
    real_search = bm25.search

    def spy(c: sqlite3.Connection, question: str, limit: int = 10) -> list[Hit]:
        asked.append(limit)
        return real_search(c, question, limit)

    monkeypatch.setattr(bm25, "search", spy)
    Retriever(con, emb).retrieve("LangGraph review interrupt")
    Retriever(con, emb, bm25_depth=2).retrieve("LangGraph review interrupt")
    assert asked == [BM25_DEPTH, 2]


def test_max_chunks_limits_the_result() -> None:
    emb = FakeEmbedder()
    r = Retriever(make_con(emb), emb, max_chunks=1, threshold=0.0)
    assert len(r.retrieve("LangGraph agent").chunks) == 1


def test_each_question_costs_one_query_embedding_and_no_document_embeddings() -> None:
    emb = FakeEmbedder()
    r = Retriever(make_con(emb), emb)
    r.retrieve("LangGraph review interrupt")
    r.retrieve("best pizza in Riyadh")
    assert len(emb.query_calls) == 2
    assert emb.document_calls == []


def test_blank_question_returns_nothing_without_an_embedding_call() -> None:
    emb = FakeEmbedder()
    result = Retriever(make_con(emb), emb).retrieve("   ")
    assert result.chunks == [] and emb.query_calls == []


def test_retriever_fails_loudly_when_the_embedder_does_not_match_the_index() -> None:
    emb = FakeEmbedder()
    con = make_con(emb)

    class Other(FakeEmbedder):
        model_id = "another-model"

    with pytest.raises(vectors.VectorIndexMismatch):
        Retriever(con, Other())

    class WrongDim(FakeEmbedder):
        dim = 8

    with pytest.raises(vectors.VectorIndexMismatch):
        Retriever(con, WrongDim())


def test_chunks_carry_citation_metadata() -> None:
    emb = FakeEmbedder()
    c: Any = Retriever(make_con(emb), emb).retrieve("LangGraph review interrupt").chunks[0]
    assert c.url == "https://x/invoice-desk-00" and c.section_path and c.commit


class DownEmbedder(FakeEmbedder):
    """Fails every query embedding while `down`."""

    down = True

    def embed_query(self, text: str) -> list[float]:
        vector = super().embed_query(text)
        if self.down:
            raise vectors.EmbeddingUnavailable("ServerError")
        return vector


def test_keyword_search_answers_while_embeddings_are_down() -> None:
    """Live finding: a stuck embedding call left the visitor with no answer and no error."""
    emb, now = DownEmbedder(), [100.0]
    retriever = Retriever(make_con(emb), emb, keyword_fallback=True, clock=lambda: now[0])
    result = retriever.retrieve("What about the LangGraph review interrupt?")
    assert result.chunks[0].id == "invoice-desk-00"
    assert result.keyword_only and [s.cosine for s in result.scores] == [0.0] * len(result.chunks)
    assert retriever.retrieve("What is it about him?").chunks == []  # common words only

    retriever.retrieve("LangGraph")
    assert len(emb.query_calls) == 1  # paused: no new timeout for each requirement
    emb.down = False
    now[0] += EMBED_PAUSE_S
    assert not retriever.retrieve("LangGraph review interrupt").keyword_only


def test_a_keyword_only_search_returns_more_chunks() -> None:
    """Its ranking is weaker: on the live site the Azure answer missed the main project."""
    emb = DownEmbedder()
    con = make_con(emb)
    bm25.insert_chunks(con, [
        Chunk(f"extra-{i}", "s", "p", "Extra", "u", "c", "t", f"Zebra number {i}")
        for i in range(12)
    ])
    vectors.insert_vectors(con, emb.model_id, emb.dim,
                           {f"extra-{i}": [1.0] * emb.dim for i in range(12)})
    result = Retriever(con, emb, keyword_fallback=True).retrieve("zebra")
    assert len(result.chunks) == KEYWORD_ONLY_CHUNKS


def test_without_the_fallback_an_embedding_outage_is_raised() -> None:
    emb = DownEmbedder()
    with pytest.raises(vectors.EmbeddingUnavailable):
        Retriever(make_con(emb), emb).retrieve("LangGraph")
