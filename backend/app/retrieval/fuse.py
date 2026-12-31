"""Hybrid retrieval: keyword (BM25) and vector (cosine) rankings merged by reciprocal rank
fusion, then a relevance gate on the best result's cosine similarity."""

import logging
import re
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from app.retrieval import bm25, vectors
from app.retrieval.bm25 import Hit
from app.retrieval.chunk import Chunk

logger = logging.getLogger(__name__)

RRF_K = 60
POOL = 10  # top vector results taken before fusing
# Top BM25 results taken before fusing. The plan said 10; 5 was chosen in Module 1 step 8
# (recall at 4 on 49 labelled questions: 0.959 with 5, 0.898 with 10, vector alone 0.918).
BM25_DEPTH = 5
# Cosine of the best fused chunk below which retrieval returns nothing. Set just above the
# highest out-of-scope question (0.5623, "Write me a poem about the sea."); the lowest in-scope
# question is 0.5711 (measured 31 December 2026 on the 42-chunk index).
RELEVANCE_THRESHOLD = 0.565
# After a failed query embedding, search by keyword only for this long before trying again, so a
# job description with 12 requirements does not wait for 12 timeouts.
EMBED_PAUSE_S = 60.0
# Chunks returned by a keyword-only search. More than the usual 4, because its ranking is weaker:
# on the 50 labelled questions it finds a right chunk in the top 4 for 42 and in the top 8 for 47.
KEYWORD_ONLY_CHUNKS = 8
# Left out of a keyword-only search, which has no relevance gate. "problem" and "solve" are in
# every case study, so they would outrank the project the question names.
_COMMON_WORDS = frozenset(
    "a about an and are at by can did do does for from has have he her him his how i in into "
    "is it maaz me my of on or problem put solve solves tell that the their they this to was what "
    "when where which who why will with would you your".split()
)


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
    keyword: list[Hit],
    vector: list[Hit],
    pool: int = POOL,
    limit: int = 4,
    bm25_depth: int = BM25_DEPTH,
) -> list[tuple[str, float]]:
    """Fuse the top `bm25_depth` keyword hits with the top `pool` vector hits and return
    the top `limit` as (id, score)."""
    return rrf([[h.id for h in keyword[:bm25_depth]], [h.id for h in vector[:pool]]])[:limit]


@dataclass(frozen=True)
class ChunkScore:
    chunk_id: str
    fused: float  # reciprocal rank fusion score
    cosine: float  # cosine similarity to the question


@dataclass(frozen=True)
class Retrieval:
    chunks: list[Chunk]  # best first; empty means abstain
    best_cosine: float  # cosine similarity of the best fused chunk (0.0 if none)
    scores: list[ChunkScore] = field(default_factory=list)  # one per chunk, same order
    keyword_only: bool = False  # the embedding service was down: no relevance gate was applied


class Retriever:
    """Holds an open index. Vectors are loaded once; each question costs one query embedding."""

    def __init__(
        self,
        con: sqlite3.Connection,
        embedder: vectors.Embedder,
        max_chunks: int = 4,
        threshold: float = RELEVANCE_THRESHOLD,
        bm25_depth: int = BM25_DEPTH,
        keyword_fallback: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """keyword_fallback: answer from keywords alone while the embedding service is down
        (the app). Off by default, so an eval fails loudly instead of measuring that."""
        self._keyword_fallback = keyword_fallback
        self._clock = clock
        self._paused_until = 0.0
        self._con = con
        self._bm25_depth = bm25_depth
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

    def _by_keyword(self, question: str) -> Retrieval:
        words = [w for w in re.findall(r"\w+", question) if w.lower() not in _COMMON_WORDS]
        limit = max(self._max_chunks, KEYWORD_ONLY_CHUNKS)
        hits = bm25.search(self._con, " ".join(words), limit)
        scores = [ChunkScore(cid, score, 0.0) for cid, score in rrf([[h.id for h in hits]])]
        return Retrieval(self._load([s.chunk_id for s in scores]), 0.0, scores, keyword_only=True)

    def retrieve(self, question: str) -> Retrieval:
        if not question.strip():
            return Retrieval([], 0.0)
        if self._keyword_fallback and self._clock() < self._paused_until:
            return self._by_keyword(question)
        try:
            query = self._embedder.embed_query(question)
        except vectors.EmbeddingUnavailable as exc:
            if not self._keyword_fallback:
                raise
            self._paused_until = self._clock() + EMBED_PAUSE_S
            logger.warning("query embedding failed (%s): keyword search only for %.0f s",
                           exc, EMBED_PAUSE_S)
            return self._by_keyword(question)
        keyword = bm25.search(self._con, question, self._bm25_depth)
        semantic = vectors.rank_by_cosine(query, self._vectors, POOL)
        fused = fuse(keyword, semantic, POOL, self._max_chunks, self._bm25_depth)
        if not fused:
            return Retrieval([], 0.0)
        best = vectors.cosine(query, self._vectors[fused[0][0]])
        if best < self._threshold:
            return Retrieval([], best)
        scores = [
            ChunkScore(cid, fused_score, vectors.cosine(query, self._vectors[cid]))
            for cid, fused_score in fused
        ]
        return Retrieval(self._load([cid for cid, _ in fused]), best, scores)
