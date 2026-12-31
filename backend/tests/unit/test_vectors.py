import sqlite3
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from google.genai import errors

from app.retrieval.vectors import (
    EMBED_DIM,
    EmbeddingUnavailable,
    GeminiEmbedder,
    VectorIndexMismatch,
    cosine,
    create_vector_tables,
    insert_vectors,
    load_vectors,
    rank_by_cosine,
)
from tests.fakes import FakeEmbedder


class FakeModels:
    def __init__(self, dim: int, fail_first: list[Exception] | None = None) -> None:
        self.dim = dim
        self.calls: list[dict[str, Any]] = []
        self.fail_first = fail_first or []

    def embed_content(self, *, model: str, contents: list[str], config: Any) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.fail_first:
            raise self.fail_first.pop(0)
        vecs = [[float(len(c))] + [0.0] * (self.dim - 1) for c in contents]
        return SimpleNamespace(embeddings=[SimpleNamespace(values=v) for v in vecs])


def embedder(models: FakeModels, **kw: Any) -> GeminiEmbedder:
    client = SimpleNamespace(models=models)
    return GeminiEmbedder(
        api_key="k", model="m", client=client, sleep=lambda s: None, **kw
    )


def test_documents_use_retrieval_document_task_and_one_dimension() -> None:
    models = FakeModels(EMBED_DIM)
    out = embedder(models).embed_documents(["a", "bb"])
    assert [v[0] for v in out] == [1.0, 2.0]
    cfg = models.calls[0]["config"]
    assert cfg.task_type == "RETRIEVAL_DOCUMENT"
    assert cfg.output_dimensionality == EMBED_DIM
    assert models.calls[0]["model"] == "m"


def test_query_uses_retrieval_query_task_and_same_dimension() -> None:
    models = FakeModels(EMBED_DIM)
    vec = embedder(models).embed_query("hello")
    assert len(vec) == EMBED_DIM
    cfg = models.calls[0]["config"]
    assert cfg.task_type == "RETRIEVAL_QUERY"
    assert cfg.output_dimensionality == EMBED_DIM


def test_documents_are_sent_in_batches_in_order() -> None:
    models = FakeModels(EMBED_DIM)
    texts = ["x" * (i + 1) for i in range(120)]
    out = embedder(models, batch_size=50).embed_documents(texts)
    assert [len(c["contents"]) for c in models.calls] == [50, 50, 20]
    assert [v[0] for v in out] == [float(i + 1) for i in range(120)]


def test_rate_limit_is_retried_then_succeeds() -> None:
    err = errors.ClientError(429, {"error": {"message": "slow down"}}, None)
    models = FakeModels(EMBED_DIM, fail_first=[err, err])
    assert len(embedder(models).embed_documents(["a"])) == 1
    assert len(models.calls) == 3


def test_other_client_errors_are_not_retried() -> None:
    err = errors.ClientError(400, {"error": {"message": "bad"}}, None)
    models = FakeModels(EMBED_DIM, fail_first=[err])
    with pytest.raises(errors.ClientError):
        embedder(models).embed_documents(["a"])
    assert len(models.calls) == 1


def test_retries_give_up() -> None:
    err = errors.ServerError(503, {"error": {"message": "down"}}, None)
    models = FakeModels(EMBED_DIM, fail_first=[err] * 10)
    with pytest.raises(errors.ServerError):
        embedder(models, retry_delays=(1, 1)).embed_documents(["a"])
    assert len(models.calls) == 3


def test_wrong_dimension_from_the_api_fails_loudly() -> None:
    with pytest.raises(ValueError, match="dimension"):
        embedder(FakeModels(EMBED_DIM - 1)).embed_query("q")


def test_wrong_count_from_the_api_fails_loudly() -> None:
    models = FakeModels(EMBED_DIM)
    models.embed_content = lambda **kw: SimpleNamespace(embeddings=[])  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="embeddings"):
        embedder(models).embed_documents(["a", "b"])


def test_cosine_and_ranking() -> None:
    assert cosine([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine([2.0, 0.0], [5.0, 0.0]) == pytest.approx(1.0)  # scale does not matter
    assert cosine([0.0, 0.0], [1.0, 0.0]) == 0.0
    hits = rank_by_cosine([1.0, 0.0], {"a": [0.0, 1.0], "b": [1.0, 0.1], "c": [1.0, 1.0]}, 2)
    assert [h.id for h in hits] == ["b", "c"]


def make_db() -> sqlite3.Connection:
    con = sqlite3.connect(":memory:")
    create_vector_tables(con)
    return con


def test_vectors_round_trip_with_metadata() -> None:
    con = make_db()
    insert_vectors(con, "model-x", 3, {"a": [1.0, 2.0, 3.0], "b": [0.5, 0.25, 0.125]})
    loaded = load_vectors(con, "model-x", 3)
    assert loaded == {"a": [1.0, 2.0, 3.0], "b": [0.5, 0.25, 0.125]}
    assert con.execute("select value from meta where key = 'embed_dim'").fetchone() == ("3",)
    assert con.execute("select value from meta where key = 'embed_model'").fetchone() == (
        "model-x",
    )


def test_load_fails_loudly_on_model_or_dimension_mismatch() -> None:
    con = make_db()
    insert_vectors(con, "model-x", 3, {"a": [1.0, 2.0, 3.0]})
    with pytest.raises(VectorIndexMismatch, match="model"):
        load_vectors(con, "model-y", 3)
    with pytest.raises(VectorIndexMismatch, match="dimension"):
        load_vectors(con, "model-x", 4)


def test_insert_rejects_vectors_of_the_wrong_length() -> None:
    with pytest.raises(ValueError, match="dimension"):
        insert_vectors(make_db(), "m", 3, {"a": [1.0, 2.0]})


def test_fake_embedder_relates_shared_words() -> None:
    e = FakeEmbedder()
    a = e.embed_query("langgraph interrupt review")
    b = e.embed_documents(["human review with langgraph interrupt", "pizza restaurant menu"])
    assert cosine(a, b[0]) > 0.5
    assert cosine(a, b[1]) < 0.1


@pytest.mark.parametrize("exc", [
    errors.ServerError(503, {"error": {}}), errors.ClientError(429, {"error": {}}),
    httpx.ReadTimeout("slow"), httpx.ConnectError("down"),
])
def test_an_outage_during_a_query_is_named(exc: Exception) -> None:
    models = FakeModels(EMBED_DIM, fail_first=[exc, exc])
    with pytest.raises(EmbeddingUnavailable):
        embedder(models, retry_delays=(1,)).embed_query("hello")


def test_a_bad_key_is_not_an_outage() -> None:
    models = FakeModels(EMBED_DIM, fail_first=[errors.ClientError(403, {"error": {}})])
    with pytest.raises(errors.ClientError):
        embedder(models).embed_query("hello")


def test_the_timeout_reaches_the_client() -> None:
    client = GeminiEmbedder(api_key="k", model="m", timeout_s=6)._client
    assert client._api_client._http_options.timeout == 6000
