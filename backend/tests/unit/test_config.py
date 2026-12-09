import os

import pytest
from fastapi.testclient import TestClient
from langgraph.graph.state import CompiledStateGraph

from app.config import load_settings
from app.main import app
from app.retrieval.vectors import VectorIndexMismatch
from tests.conftest import COMMITTED_INDEX, TRACING_SWITCHES


def test_t0_2_startup_fails_naming_missing_gemini_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T0.2: start the app with GEMINI_API_KEY unset -> startup fails naming the key."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        with TestClient(app):
            pass


def test_startup_fails_naming_missing_gemini_embed_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Query embeddings run on the server, so the embedding model is required at startup."""
    monkeypatch.delenv("GEMINI_EMBED_MODEL", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_EMBED_MODEL"):
        with TestClient(app):
            pass


def test_langsmith_settings_are_optional() -> None:
    settings = load_settings()
    assert settings.langsmith_api_key is None
    assert settings.langsmith_project is None


def test_tracing_switches_are_cleared_in_unit_tests() -> None:
    assert not [name for name in TRACING_SWITCHES if name in os.environ]


def test_startup_fails_naming_a_missing_index(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INDEX_PATH", "nowhere/index.sqlite")
    with pytest.raises(RuntimeError, match="nowhere"):
        with TestClient(app):
            pass


def test_startup_fails_when_the_embed_model_does_not_match_the_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_EMBED_MODEL", "some-other-embed-model")
    with pytest.raises(VectorIndexMismatch):
        with TestClient(app):
            pass


def test_startup_opens_the_index_and_builds_the_supervisor_graph() -> None:
    # conftest points INDEX_PATH at the committed index, with its embedding model.
    assert os.environ["INDEX_PATH"] == str(COMMITTED_INDEX)
    with TestClient(app) as client:  # no network: building clients makes no calls
        graph = client.app.state.graph  # type: ignore[attr-defined]
        assert isinstance(graph, CompiledStateGraph)
        assert {"route", "research", "jobmatch", "github", "invoice", "contact"} <= set(
            graph.nodes
        )
        assert len(client.app.state.index_version) == 64  # type: ignore[attr-defined]
