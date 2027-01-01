"""T11.1 (pulled forward): when Gemini fails twice (5xx, timeout, no connection) the same call
goes to Groq. The unit tests use fake models; the last ones run the real Gemini and Groq SDKs
against a stub HTTP server on 127.0.0.1, so no test calls a real provider."""

import json
import logging
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from google.genai.errors import ClientError, ServerError
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

from app.agents.jobmatch import Extraction, Judgement
from app.agents.research import (
    ABSTAIN_MESSAGE,
    GROQ_MIN_OUTPUT_TOKENS,
    Answer,
    FallbackChatModel,
    chat_model,
    groq_chat_model,
)
from app.budget import BudgetExceeded
from app.config import load_settings
from app.graph.harness import BUDGET_MESSAGE, call_model
from app.graph.supervisor import RouteChoice, run_turn
from app.guards.topics import TOPIC_REFUSAL
from app.main import app as real_app
from app.retrieval.chunk import Chunk
from tests.fakes import (
    TEST_PRIVATE_NAME,
    FakeChatModel,
    FakeReply,
    FakeRetriever,
    make_chat_app,
    make_graph,
)
from tests.unit.test_chat_guard import parse_sse

GROQ_MODEL = "openai/gpt-oss-20b"
QUESTION = "What did he build at TELUS?"
CLAIM = "At TELUS he built a call-routing assistant."
CHUNK = Chunk(
    id="t-00", source="src", path="README.md", section_path="Experience > TELUS",
    url="https://example.test/t-00", commit="abc123",
    fetched_at="2026-12-01T00:00:00Z", text=CLAIM,
)


def provider_error(code: int) -> Exception:
    body = {"error": {"code": code, "status": "X", "message": "provider-detail"}}
    return ServerError(code, body) if code >= 500 else ClientError(code, body)


class Failing(FakeChatModel):
    """Raises `error` on every call, the way langchain-google-genai does for a status: its own
    error raised from genai's."""

    error: Any = None

    def _generate(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        if isinstance(self.error, int):
            raise RuntimeError("wrapped") from provider_error(self.error)
        raise self.error


class Named(FakeChatModel):
    """A fake that reports its model name, as both real packages do."""

    def _generate(self, *args: Any, **kwargs: Any) -> Any:
        result = super()._generate(*args, **kwargs)
        result.generations[0].message.response_metadata["model_name"] = GROQ_MODEL
        return result


def answer(text: str = CLAIM, ids: tuple[str, ...] = ("t-00",)) -> FakeReply:
    body = {"status": "answered", "claims": [{"text": text, "chunk_ids": list(ids)}],
            "follow_ups": []}
    return FakeReply(text=json.dumps(body), tokens_in=100, tokens_out=20)


ROUTE = FakeReply(text='{"route": "research"}', tokens_in=10, tokens_out=5)


class SpyBudget:
    def __init__(self, allowed: int = 99) -> None:
        self.allowed = allowed
        self.records: list[tuple[int, int]] = []

    def check(self) -> None:
        if len(self.records) >= self.allowed:
            raise BudgetExceeded("over")

    def record(self, tokens_in: int, tokens_out: int, cost_usd: float = 0.0) -> None:
        self.records.append((tokens_in, tokens_out))


def pair(error: Any, *script: FakeReply) -> tuple[FallbackChatModel, Failing, Named]:
    primary, fallback = Failing(script=[], error=error), Named(script=list(script))
    return FallbackChatModel(primary=primary, fallback=fallback), primary, fallback


def ask(model: BaseChatModel, question: str = QUESTION) -> list[tuple[str, dict[str, Any]]]:
    client = TestClient(make_chat_app(model, [CHUNK]))
    return parse_sse(client.post("/chat", json={"session_id": "s", "question": question}).text)


def shown(events: list[tuple[str, dict[str, Any]]]) -> str:
    return "".join(d["text"] for n, d in events if n == "token")


# ---- T11.1


def test_t11_1_fallback_answers_and_the_trace_names_it() -> None:
    model, primary, fallback = pair(503, ROUTE, answer())
    events = ask(model)
    assert shown(events) == CLAIM
    assert events[-1][1]["status"] == "answered"
    assert events[-1][1]["tokens"] == 135  # router and answer tokens reported by the fallback
    details = [d["detail"] for n, d in events if n == "step" and d["name"] in ("router", "model")]
    assert details == [f"10 in, 5 out tokens, {GROQ_MODEL}", f"100 in, 20 out tokens, {GROQ_MODEL}"]
    assert (primary.calls, fallback.calls) == (2, 2)


def test_jobmatch_falls_back_on_both_calls() -> None:
    extraction = FakeReply(text=json.dumps({"role_title": "Dev", "requirements": ["Routing"]}))
    match = {"requirement": "Routing", "parts": [{"asked": "Routing", "level": "shown"}],
             "evidence": [{"text": CLAIM, "chunk_ids": ["t-00"]}]}
    judged = FakeReply(text=json.dumps({"matches": [match], "summary": "A fit."}))
    model, _, fallback = pair(503, extraction, judged)
    events = ask(model, "Requirements: call routing.")
    assert events[0][1]["route"] == "jobmatch"
    assert "Strong match" in shown(events)
    assert fallback.calls == 2
    assert [d["detail"] for n, d in events if n == "step" and d["name"] == "model"] == [
        f"0 in, 0 out tokens, {GROQ_MODEL}"
    ] * 2


@pytest.mark.parametrize(
    "error", [429, 500, 502, 503, 504, httpx.ReadTimeout("slow"), httpx.ConnectError("refused")],
    ids=str,
)
def test_outages_fall_back(error: Any) -> None:
    model, _, fallback = pair(error, FakeReply(text="hello"))
    assert model.invoke("hi").text == "hello"
    assert fallback.calls == 1


@pytest.mark.parametrize("error", [400, 401, 403, 404, ValueError("a bug")], ids=str)
def test_client_errors_and_bugs_never_fall_back(error: Any) -> None:
    model, _, fallback = pair(error, FakeReply(text="hello"))
    with pytest.raises(Exception):  # noqa: B017  # whichever error the primary raised
        model.invoke("hi")
    with pytest.raises(Exception):  # noqa: B017
        model.with_structured_output(RouteChoice, include_raw=True).invoke("hi")
    assert fallback.calls == 0


def test_a_working_primary_never_calls_the_fallback() -> None:
    primary, fallback = FakeChatModel(script=[ROUTE, answer()]), FakeChatModel(script=[])
    events = ask(FallbackChatModel(primary=primary, fallback=fallback))
    assert shown(events) == CLAIM
    assert fallback.calls == 0


def test_tool_calls_fall_back_too() -> None:
    model, _, fallback = pair(503, FakeReply(tool_calls=[{"name": "list_repos"}]))
    reply, event = call_model(model.bind_tools([]), [], None, "model")
    assert reply.tool_calls[0]["name"] == "list_repos"
    assert event.data["model"] == GROQ_MODEL


# ---- the existing checks still apply to a fallback answer


def test_fallback_answer_with_a_bad_citation_or_number_is_dropped() -> None:
    for bad in (answer(ids=("not-retrieved",)), answer(text="He cut costs by 73%.")):
        model, _, _ = pair(503, ROUTE, bad)
        events = ask(model)
        assert shown(events) == ABSTAIN_MESSAGE
        assert events[-1][1]["status"] == "abstained"


def test_ids_cited_with_their_brackets_are_accepted_only_if_retrieved() -> None:
    model, _, _ = pair(503, ROUTE, answer(ids=("[t-00]",)))
    events = ask(model)
    assert shown(events) == CLAIM
    (citations,) = [d["citations"] for n, d in events if n == "citations"]
    assert [c["url"] for c in citations] == [CHUNK.url]
    model, _, _ = pair(503, ROUTE, answer(ids=("[not-retrieved]",)))
    assert shown(ask(model)) == ABSTAIN_MESSAGE


def test_output_guard_replaces_a_fallback_answer_with_a_private_name() -> None:
    model, _, _ = pair(503, ROUTE, answer(text=f"He worked for {TEST_PRIVATE_NAME}."))
    events = ask(model)
    assert shown(events) == TOPIC_REFUSAL
    assert TEST_PRIVATE_NAME not in json.dumps(events)


def test_input_guard_refuses_before_either_model() -> None:
    model, primary, fallback = pair(503)
    assert shown(ask(model, "What salary does he expect?")) == TOPIC_REFUSAL
    assert (primary.calls, fallback.calls) == (0, 0)


def test_budget_is_charged_for_fallback_calls_and_stops_them() -> None:
    model, _, _ = pair(503, ROUTE, answer())
    budget = SpyBudget()
    run_turn(make_graph(model, retriever=FakeRetriever([CHUNK]), budget=budget), "s", QUESTION)
    assert budget.records == [(10, 5), (100, 20)]

    model, _, fallback = pair(503, ROUTE, answer())
    graph = make_graph(model, retriever=FakeRetriever([CHUNK]), budget=SpyBudget(allowed=1))
    assert run_turn(graph, "s", QUESTION)["message"] == BUDGET_MESSAGE
    assert fallback.calls == 1  # the router only


def test_both_providers_down_gives_the_friendly_error(caplog: pytest.LogCaptureFixture) -> None:
    fallback = Failing(script=[], error=429)
    model = FallbackChatModel(primary=Failing(script=[], error=503), fallback=fallback)
    with caplog.at_level(logging.WARNING):
        events = ask(model)
    assert events[-1][0] == "error" and events[-1][1]["code"] == "model_unavailable"
    assert fallback.calls == 1  # no retry loop
    (failed,) = [r for r in caplog.records if r.getMessage().startswith("chat failed")]
    assert failed.provider_status == 429  # type: ignore[attr-defined]
    assert any("provider status 503" in r.getMessage() for r in caplog.records)
    assert "provider-detail" not in caplog.text


# ---- settings


def test_fallback_is_off_unless_both_settings_are_set(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, model_id in ((None, None), ("k", None), (None, GROQ_MODEL), ("", GROQ_MODEL)):
        for name, value in (("GROQ_API_KEY", key), ("GROQ_MODEL", model_id)):
            if value is None:
                monkeypatch.delenv(name, raising=False)
            else:
                monkeypatch.setenv(name, value)
        assert isinstance(chat_model(load_settings()), ChatGoogleGenerativeAI)


def test_groq_model_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "groq-test-key")
    monkeypatch.setenv("GROQ_MODEL", GROQ_MODEL)
    pair_ = chat_model(load_settings(), 64, 10)
    assert isinstance(pair_, FallbackChatModel) and isinstance(pair_.fallback, ChatGroq)
    assert isinstance(pair_.primary, ChatGoogleGenerativeAI)
    assert pair_.primary.max_retries == 2  # two attempts in total, not two retries
    groq = pair_.fallback
    assert (groq.model_name, groq.max_retries, groq.request_timeout) == (GROQ_MODEL, 0, 10)
    assert groq.reasoning_effort == "low"
    assert groq.max_tokens == GROQ_MIN_OUTPUT_TOKENS  # room for reasoning above the router's 64
    assert groq_chat_model(load_settings(), 4096, 60).max_tokens == 4096


@pytest.mark.parametrize("schema", [Answer, Extraction, Judgement, RouteChoice])
def test_schemas_meet_groq_strict_mode(schema: Any) -> None:
    """Groq's strict mode: every property required, additionalProperties false on every object,
    and `default` is not a documented keyword."""
    from langchain_core.utils.function_calling import convert_to_json_schema

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            assert "default" not in node
            if node.get("type") == "object":
                assert node["additionalProperties"] is False
                assert set(node["required"]) == set(node["properties"])
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(convert_to_json_schema(schema, strict=True))


# ---- the real SDKs and the real app against a stub server


class Stub:
    """Gemini and Groq on one local server. Embeddings always work (they have no fallback)."""

    def __init__(self) -> None:
        self.gemini_status = 503
        self.groq_status = 200
        self.groq_bad_outputs: list[str] = []  # error codes to answer first
        self.gemini_calls = 0
        self.groq_requests: list[dict[str, Any]] = []

    def reply(self, path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if "mbedContent" in path:  # embedContent or batchEmbedContents
            values = [1.0] + [0.0] * 767
            return 200, {"embeddings": [{"values": values}], "embedding": {"values": values}}
        if "generateContent" in path:
            self.gemini_calls += 1
            return self.gemini_status, {"error": {"code": self.gemini_status, "status": "X",
                                                  "message": "high demand"}}
        self.groq_requests.append(body)
        if self.groq_bad_outputs:
            return 400, {"error": {"message": "Parsing failed.", "type": "invalid_request_error",
                                   "code": self.groq_bad_outputs.pop(0)}}
        if self.groq_status != 200:
            return self.groq_status, {"error": {"message": "rate limit", "type": "tokens"}}
        name = body["response_format"]["json_schema"]["name"]
        content = {"RouteChoice": {"route": "research"},
                   "Answer": {"status": "abstained", "claims": [], "follow_ups": []}}[name]
        return 200, {
            "id": "x", "object": "chat.completion", "created": 1, "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": json.dumps(content)}}],
            "usage": {"prompt_tokens": 30, "completion_tokens": 12, "total_tokens": 42,
                      "completion_tokens_details": {"reasoning_tokens": 7}},
        }


@pytest.fixture
def stub(monkeypatch: pytest.MonkeyPatch) -> Iterator[Stub]:
    state = Stub()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            status, payload = state.reply(self.path, body)
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "127.0.0.1")
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", url)
    monkeypatch.setenv("GROQ_API_BASE", url)
    monkeypatch.setenv("GROQ_API_KEY", "groq-test-key")
    monkeypatch.setenv("GROQ_MODEL", GROQ_MODEL)
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda seconds: None)  # no backoff waits
    yield state
    server.shutdown()
    server.server_close()


def test_real_sdks_503_twice_then_groq(stub: Stub) -> None:
    model = chat_model(load_settings(), 64, 10)
    out = model.with_structured_output(
        RouteChoice, include_raw=True, method="json_schema").invoke("hi")
    assert isinstance(out, dict)
    assert out["parsed"] == RouteChoice(route="research")
    raw = out["raw"]
    assert isinstance(raw, AIMessage) and raw.usage_metadata is not None
    assert raw.usage_metadata["output_tokens"] == 12  # reasoning tokens included
    assert raw.response_metadata["model_name"] == GROQ_MODEL
    assert stub.gemini_calls == 2
    (sent,) = stub.groq_requests
    assert sent["response_format"]["json_schema"]["strict"] is True
    assert sent["reasoning_effort"] == "low" and sent["include_reasoning"] is False
    assert "reasoning_format" not in sent or sent["reasoning_format"] is None


@pytest.mark.parametrize(("gemini", "groq", "calls"), [(400, 200, 0), (503, 429, 1), (503, 413, 1)])
def test_real_sdks_no_fallback_on_4xx_and_no_groq_retry(
    stub: Stub, gemini: int, groq: int, calls: int
) -> None:
    stub.gemini_status, stub.groq_status = gemini, groq
    with pytest.raises(Exception):  # noqa: B017  # provider error, mapped by /chat
        chat_model(load_settings(), 64, 10).with_structured_output(
            RouteChoice, include_raw=True, method="json_schema").invoke("hi")
    assert len(stub.groq_requests) == calls


def ask_groq_for_a_route() -> Any:
    model = chat_model(load_settings(), 64, 10)
    return model.with_structured_output(
        RouteChoice, include_raw=True, method="json_schema").invoke("hi")


@pytest.mark.parametrize("code", ["output_parse_failed", "json_validate_failed"])
def test_groq_is_asked_once_more_when_its_model_wrote_no_json(stub: Stub, code: str) -> None:
    stub.groq_bad_outputs = [code]
    assert ask_groq_for_a_route()["parsed"] == RouteChoice(route="research")
    first, second = stub.groq_requests
    assert first["temperature"] < second["temperature"]
    assert first["response_format"] == second["response_format"]


@pytest.mark.parametrize(
    ("codes", "calls"), [(["output_parse_failed"] * 3, 2), (["invalid_api_parameter"], 1)]
)
def test_groq_bad_output_is_retried_once_and_other_400s_never(
    stub: Stub, codes: list[str], calls: int
) -> None:
    stub.groq_bad_outputs = codes
    with pytest.raises(Exception, match="Parsing failed"):
        ask_groq_for_a_route()
    assert len(stub.groq_requests) == calls


@pytest.mark.parametrize("status", [503, 429])
def test_real_app_answers_through_groq_when_gemini_is_down(stub: Stub, status: int) -> None:
    stub.gemini_status = status
    with TestClient(real_app) as client:  # the real startup, index, guards and budget
        r = client.post("/chat", json={"session_id": "s", "question": "Tell me about his work"})
    events = parse_sse(r.text)
    assert events[-1][0] == "final", events
    assert GROQ_MODEL in json.dumps([d for n, d in events if n == "step"])
    assert events[-1][1]["tokens"] >= 42
