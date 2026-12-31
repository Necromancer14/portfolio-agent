"""Vector side of retrieval: Gemini embeddings, SQLite storage, cosine ranking.

Chunk embeddings are computed once at indexing (RETRIEVAL_DOCUMENT); each question costs one
query embedding (RETRIEVAL_QUERY). Both use the same model and the same output dimension, which
is recorded in the index metadata and checked on load, so a mismatch fails loudly instead of
returning meaningless similarities.
"""

import math
import sqlite3
import struct
import time
from collections.abc import Callable, Mapping
from typing import Any, Protocol

from google import genai
from google.genai import errors, types

from app.retrieval.bm25 import Hit

EMBED_DIM = 768  # one output dimension for documents and queries (gemini-embedding-001)
_DOCUMENT_TASK = "RETRIEVAL_DOCUMENT"
_QUERY_TASK = "RETRIEVAL_QUERY"


class VectorIndexMismatch(RuntimeError):
    """The index was built with a different embedding model or dimension."""


class EmbeddingUnavailable(RuntimeError):
    """The embedding service is down, over quota or too slow: not a fault in our request."""


def _is_outage(exc: Exception) -> bool:
    """A 5xx, a 429, a timeout or a failed connection. google-genai uses httpx or its fork
    httpx2, so those classes are matched by name."""
    if isinstance(exc, errors.APIError):
        return isinstance(exc, errors.ServerError) or exc.code == 429
    return any(
        c.__module__.split(".")[0] in ("httpx", "httpx2")
        and c.__name__ in ("TimeoutException", "NetworkError")
        for c in type(exc).__mro__
    )


class Embedder(Protocol):
    model_id: str
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class GeminiEmbedder:
    def __init__(
        self,
        api_key: str,
        model: str,
        dim: int = EMBED_DIM,
        *,
        client: Any = None,
        batch_size: int = 50,
        retry_delays: tuple[float, ...] = (5, 15, 30, 60),
        sleep: Callable[[float], None] = time.sleep,
        timeout_s: float | None = None,
    ) -> None:
        """The defaults suit the indexer, which can wait. The app passes a short timeout_s and
        retry_delays, because a visitor is waiting."""
        self.model_id = model
        self.dim = dim
        self._client = client or genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=round(timeout_s * 1000)) if timeout_s else None,
        )
        self._batch_size = batch_size
        self._retry_delays = retry_delays
        self._sleep = sleep

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        config = types.EmbedContentConfig(task_type=task_type, output_dimensionality=self.dim)
        for attempt in range(len(self._retry_delays) + 1):
            try:
                response = self._client.models.embed_content(
                    model=self.model_id, contents=texts, config=config
                )
                break
            except (errors.ClientError, errors.ServerError) as exc:
                retryable = isinstance(exc, errors.ServerError) or exc.code == 429
                if not retryable or attempt == len(self._retry_delays):
                    raise
                self._sleep(self._retry_delays[attempt])
        vectors = [list(e.values or []) for e in response.embeddings or []]
        if len(vectors) != len(texts):
            raise ValueError(f"asked for {len(texts)} embeddings, got {len(vectors)}")
        for v in vectors:
            if len(v) != self.dim:
                raise ValueError(f"embedding dimension is {len(v)}, expected {self.dim}")
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self._batch_size):
            out.extend(self._embed(texts[i : i + self._batch_size], _DOCUMENT_TASK))
        return out

    def embed_query(self, text: str) -> list[float]:
        """Raises EmbeddingUnavailable when the service is the problem."""
        try:
            return self._embed([text], _QUERY_TASK)[0]
        except Exception as exc:
            if _is_outage(exc):
                raise EmbeddingUnavailable(type(exc).__name__) from exc
            raise


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def rank_by_cosine(query: list[float], vectors: Mapping[str, list[float]], limit: int) -> list[Hit]:
    """Top `limit` chunk ids by cosine similarity, best first."""
    hits = [Hit(cid, cosine(query, v)) for cid, v in vectors.items()]
    return sorted(hits, key=lambda h: h.score, reverse=True)[:limit]


# ---- storage: float32 blobs in SQLite, plus the index metadata table

_SCHEMA = """
create table meta (key text primary key, value text not null);
create table vectors (chunk_id text primary key, vector blob not null);
"""


def create_vector_tables(con: sqlite3.Connection) -> None:
    con.executescript(_SCHEMA)


def set_meta(con: sqlite3.Connection, key: str, value: str) -> None:
    con.execute("insert or replace into meta values (?, ?)", (key, value))


def get_meta(con: sqlite3.Connection, key: str) -> str | None:
    row = con.execute("select value from meta where key = ?", (key,)).fetchone()
    return None if row is None else str(row[0])


def insert_vectors(
    con: sqlite3.Connection, model_id: str, dim: int, vectors: Mapping[str, list[float]]
) -> None:
    for cid, v in vectors.items():
        if len(v) != dim:
            raise ValueError(f"vector for {cid} has dimension {len(v)}, expected {dim}")
    with con:
        for cid, v in vectors.items():
            con.execute(
                "insert into vectors values (?, ?)", (cid, struct.pack(f"<{dim}f", *v))
            )
        set_meta(con, "embed_model", model_id)
        set_meta(con, "embed_dim", str(dim))


def load_vectors(con: sqlite3.Connection, model_id: str, dim: int) -> dict[str, list[float]]:
    """Load every vector; raise VectorIndexMismatch if the index used another model or size."""
    stored_model, stored_dim = get_meta(con, "embed_model"), get_meta(con, "embed_dim")
    if stored_model != model_id:
        raise VectorIndexMismatch(
            f"index was built with embedding model {stored_model!r}, now using {model_id!r}"
        )
    if stored_dim != str(dim):
        raise VectorIndexMismatch(
            f"index embedding dimension is {stored_dim}, now using {dim}"
        )
    return {
        cid: list(struct.unpack(f"<{dim}f", blob))
        for cid, blob in con.execute("select chunk_id, vector from vectors")
    }
