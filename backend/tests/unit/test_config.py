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


@pytest.mark.parametrize("value", [None, "", " , ,"])
def test_startup_fails_naming_a_missing_or_empty_blocklist(
    monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    """Module 9: the input guard refuses private names from BLOCKLIST, so it must be set
    (fail closed). The error names the variable, never a term."""
    if value is None:
        monkeypatch.delenv("BLOCKLIST", raising=False)
    else:
        monkeypatch.setenv("BLOCKLIST", value)
    with pytest.raises(RuntimeError, match="BLOCKLIST"):
        with TestClient(app):
            pass


def test_startup_builds_the_off_limits_guard() -> None:
    with TestClient(app) as client:
        assert client.app.state.off_limits.check("What salary does he expect?") == "salary"  # type: ignore[attr-defined]


@pytest.mark.parametrize("switch", ["LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"])
def test_startup_refuses_global_tracing_switches(
    monkeypatch: pytest.MonkeyPatch, switch: str
) -> None:
    """Module 9: these switches trace through langsmith's default client, which has no
    redactor. Tracing is on only through LANGSMITH_API_KEY and the redacting client."""
    monkeypatch.setenv(switch, "true")
    with pytest.raises(RuntimeError, match=switch):
        with TestClient(app):
            pass


def test_startup_builds_no_trace_callbacks_without_a_key() -> None:
    with TestClient(app) as client:
        assert client.app.state.trace_callbacks == []  # type: ignore[attr-defined]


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
