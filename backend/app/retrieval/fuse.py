"""Hybrid retrieval: keyword (BM25) and vector (cosine) rankings merged by reciprocal rank
fusion, then a relevance gate on the best result's cosine similarity."""

import sqlite3
from dataclasses import dataclass

from app.retrieval import bm25, vectors
from app.retrieval.bm25 import Hit
from app.retrieval.chunk import Chunk

RRF_K = 60
POOL = 10  # top results taken from each index before fusing
# PLACEHOLDER. Chosen on the labelled 40-question set in step 8; do not rely on this value.
RELEVANCE_THRESHOLD = 0.5


def rrf(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Reciprocal rank fusion: score = sum of 1 / (k + rank), ranks start at 1.
    Best first; ties go to the better single rank, then to the id, so order is deterministic."""
    scores: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, 1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            best_rank[cid] = min(best_rank.get(cid, rank), rank)
    order = sorted(scores, key=lambda c: (-scores[c], best_rank[c], c))
    return [(c, scores[c]) for c in order]


def fuse(
    keyword: list[Hit], vector: list[Hit], pool: int = POOL, limit: int = 4
) -> list[tuple[str, float]]:
    """Fuse the top `pool` of each ranked list and return the top `limit` as (id, score)."""
    return rrf([[h.id for h in keyword[:pool]], [h.id for h in vector[:pool]]])[:limit]


@dataclass(frozen=True)
class Retrieval:
    chunks: list[Chunk]  # best first; empty means abstain
    best_cosine: float  # cosine similarity of the best fused chunk (0.0 if none)


class Retriever:
    """Holds an open index. Vectors are loaded once; each question costs one query embedding."""

    def __init__(
        self,
        con: sqlite3.Connection,
        embedder: vectors.Embedder,
        max_chunks: int = 4,
        threshold: float = RELEVANCE_THRESHOLD,
    ) -> None:
        self._con = con
        self._embedder = embedder
        self._max_chunks = max_chunks
        self._threshold = threshold
        # Raises VectorIndexMismatch if the index used another model or dimension.
        self._vectors = vectors.load_vectors(con, embedder.model_id, embedder.dim)

    def _load(self, ids: list[str]) -> list[Chunk]:
        chunks = []
        for cid in ids:
            row = self._con.execute(
                "select id, source, path, section_path, url, commit_sha, fetched_at, text "
                "from chunks where id = ?",
                (cid,),
            ).fetchone()
            chunks.append(Chunk(*row))
        return chunks

    def retrieve(self, question: str) -> Retrieval:
        if not question.strip():
            return Retrieval([], 0.0)
        keyword = bm25.search(self._con, question, POOL)
        query = self._embedder.embed_query(question)
        semantic = vectors.rank_by_cosine(query, self._vectors, POOL)
        fused = fuse(keyword, semantic, POOL, self._max_chunks)
        if not fused:
            return Retrieval([], 0.0)
        best = vectors.cosine(query, self._vectors[fused[0][0]])
        if best < self._threshold:
            return Retrieval([], best)
        return Retrieval(self._load([cid for cid, _ in fused]), best)
