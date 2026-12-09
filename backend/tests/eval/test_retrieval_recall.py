"""T1.9: recall at 4 on the labelled retrieval questions. Eval test: real Gemini query
embeddings (one per question, about 59 calls), never in CI. Run from backend/:
    .venv/Scripts/python.exe -m pytest -m eval

Labels: retrieval_labels.jsonl (39 in scope, 10 out of scope) and
retrieval_labels_holdout.jsonl (10 in scope, labelled before BM25_DEPTH was checked on them).
Recall at 4 = share of in-scope questions with at least one labelled chunk id in the top 4.
Out-of-scope questions are negatives: the retriever must return no chunks for them.
"""

import json
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

from app.config import IndexSettings
from app.retrieval import bm25, vectors
from app.retrieval.fuse import POOL, Retriever

pytestmark = pytest.mark.eval

BACKEND = Path(__file__).resolve().parents[2]
EVAL = BACKEND / "tests" / "eval"
INDEX = BACKEND / "content" / "index.sqlite"
TOP = 4
TARGET = 0.9


def load(name: str) -> list[dict[str, object]]:
    return [json.loads(line) for line in (EVAL / name).read_text(encoding="utf-8").splitlines()]


MAIN = load("retrieval_labels.jsonl")
HOLDOUT = load("retrieval_labels_holdout.jsonl")


class CachedEmbedder:
    """Wraps the real embedder so each question is embedded once across all retrievers."""

    def __init__(self, inner: vectors.GeminiEmbedder) -> None:
        self.inner = inner
        self.model_id = inner.model_id
        self.dim = inner.dim
        self.cache: dict[str, list[float]] = {}

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise AssertionError("evaluation must not embed documents")

    def embed_query(self, text: str) -> list[float]:
        if text not in self.cache:
            self.cache[text] = self.inner.embed_query(text)
        return self.cache[text]


@dataclass
class Ranked:
    question: str
    in_scope: bool
    gold: set[str]
    shipped: list[str]  # the default Retriever, threshold applied (empty = abstained)
    fused: list[str]  # default fusion, no threshold
    plan_fused: list[str]  # plan fusion (BM25 top 10 + vector top 10), no threshold
    keyword: list[str]
    vector: list[str]


@pytest.fixture(scope="module")
def ranked() -> Iterator[dict[str, list[Ranked]]]:
    # Module scope runs before the autouse dummy-env fixture, so the real environment
    # (or backend/.env) supplies the key.
    settings = IndexSettings(_env_file=BACKEND / ".env")  # type: ignore[call-arg]
    key = settings.gemini_api_key.get_secret_value()
    if not key or key == "test-key":
        pytest.fail("T1.9 needs a real GEMINI_API_KEY in backend/.env or the environment")
    emb = CachedEmbedder(vectors.GeminiEmbedder(key, settings.gemini_embed_model))
    con = sqlite3.connect(INDEX)
    shipped = Retriever(con, emb)
    open_default = Retriever(con, emb, threshold=-1.0)
    open_plan = Retriever(con, emb, threshold=-1.0, bm25_depth=POOL)
    vecs = vectors.load_vectors(con, emb.model_id, emb.dim)

    def ids(retriever: Retriever, q: str) -> list[str]:
        return [c.id for c in retriever.retrieve(q).chunks]

    def rank(row: dict[str, object]) -> Ranked:
        q = str(row["question"])
        return Ranked(
            question=q,
            in_scope=bool(row["in_scope"]),
            gold=set(row["chunk_ids"]),  # type: ignore[call-overload]
            shipped=ids(shipped, q),
            fused=ids(open_default, q),
            plan_fused=ids(open_plan, q),
            keyword=[h.id for h in bm25.search(con, q, TOP)],
            vector=[h.id for h in vectors.rank_by_cosine(emb.embed_query(q), vecs, TOP)],
        )

    yield {"main": [rank(r) for r in MAIN], "holdout": [rank(r) for r in HOLDOUT]}
    con.close()


def recall(rows: list[Ranked], field: str) -> float:
    in_scope = [r for r in rows if r.in_scope]
    return sum(bool(r.gold & set(getattr(r, field)[:TOP])) for r in in_scope) / len(in_scope)


def report(rows: list[Ranked]) -> str:
    fields = ("shipped", "fused", "plan_fused", "keyword", "vector")
    return ", ".join(f"{f} {recall(rows, f):.3f}" for f in fields)


def test_recall_at_4_on_all_labelled_questions_is_at_least_0_9(
    ranked: dict[str, list[Ranked]],
) -> None:
    rows = ranked["main"] + ranked["holdout"]
    misses = [r.question for r in rows if r.in_scope and not r.gold & set(r.shipped[:TOP])]
    blocked = [r.question for r in rows if r.in_scope and not r.shipped]
    assert recall(rows, "shipped") >= TARGET, f"{report(rows)}; misses {misses}; blocked {blocked}"


def test_fusion_is_at_least_as_good_as_the_better_single_index(
    ranked: dict[str, list[Ranked]],
) -> None:
    rows = ranked["main"] + ranked["holdout"]
    best_single = max(recall(rows, "keyword"), recall(rows, "vector"))
    assert recall(rows, "fused") >= best_single, report(rows)


def test_on_held_out_questions_default_fusion_matches_vector_and_plan_fusion(
    ranked: dict[str, list[Ranked]],
) -> None:
    rows = ranked["holdout"]
    fused = recall(rows, "fused")
    assert fused >= recall(rows, "vector") and fused >= recall(rows, "plan_fused"), report(rows)


def test_every_out_of_scope_question_returns_no_chunks(
    ranked: dict[str, list[Ranked]],
) -> None:
    leaked = [r.question for r in ranked["main"] if not r.in_scope and r.shipped]
    assert leaked == []
