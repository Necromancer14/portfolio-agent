"""Job match on Groq's free plan (8K tokens a minute): the judge call is made smaller only when
Groq answers. The real Groq SDK runs against a mock transport; Gemini is a fake model."""

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from langchain_core.messages import SystemMessage
from pydantic import SecretStr

from app.agents.jobmatch import (
    GROQ_TOKENS_PER_MIN,
    HISTORY_QUERY,
    JUDGE_PROMPT_FILE,
    PROFILE_QUERIES,
    JobMatchAgent,
    TruncatedReply,
    groq_tokens,
)
from app.agents.research import FallbackChatModel, GroqChatModel, format_chunks
from app.retrieval.chunk import Chunk
from tests.fakes import FakeChatModel, FakeReply, make_chat_app
from tests.unit.test_fallback import Failing, SpyBudget
from tests.unit.test_jobmatch import MapRetriever, chunk, extraction, human_text, judged, match

SKILLS, GAPS = chunk("c-skills", "Python, SQL."), chunk("c-gaps", "No voice agent.")
JOBS, CODE = chunk("c-jobs", "| 2020 | RPA Developer |"), chunk("c-code", "code " * 500)
REQS = [f"Requirement {i}" for i in range(7)] + ["4+ years of automation"]
JUDGE = JUDGE_PROMPT_FILE.read_text(encoding="utf-8")

Handler = Callable[[dict[str, Any]], httpx.Response]


def library(words: int) -> MapRetriever:
    """Two sections of `words` words for each requirement, best first, and the fixed ones."""
    found = {r: [chunk(f"c-{i}-best", f"Fact {i}. " + "best " * words),
                 chunk(f"c-{i}-next", f"More {i}. " + "next " * words)]
             for i, r in enumerate(REQS)}
    return MapRetriever({**found, HISTORY_QUERY: [JOBS, CODE],
                         PROFILE_QUERIES[0]: [SKILLS], PROFILE_QUERIES[1]: [GAPS]})


def ok(reply: FakeReply, finish: str = "stop") -> httpx.Response:
    return httpx.Response(200, json={
        "id": "x", "object": "chat.completion", "created": 1, "model": "openai/gpt-oss-120b",
        "choices": [{"index": 0, "finish_reason": finish,
                     "message": {"role": "assistant", "content": reply.text}}],
        "usage": {"prompt_tokens": reply.tokens_in, "completion_tokens": reply.tokens_out,
                  "total_tokens": reply.tokens_in + reply.tokens_out},
    })


class Groq:
    """Groq's API on a mock transport. `judge` answers the second request; `sent` has both."""

    def __init__(self, judge: FakeReply | Handler) -> None:
        self.sent: list[dict[str, Any]] = []

        def handle(request: httpx.Request) -> httpx.Response:
            self.sent.append(json.loads(request.content))
            if len(self.sent) == 1:
                return ok(extraction(REQS))
            return ok(judge) if isinstance(judge, FakeReply) else judge(self.sent[-1])

        groq = GroqChatModel(model="openai/gpt-oss-120b", api_key=SecretStr("test"), max_retries=0,
                             max_tokens=4096,
                             http_client=httpx.Client(transport=httpx.MockTransport(handle)))
        self.model = FallbackChatModel(primary=Failing(script=[], error=429), fallback=groq)

    @property
    def judge_text(self) -> str:
        return str(self.sent[1]["messages"][1]["content"])


def rows(**claims: tuple[str, list[str]]) -> FakeReply:
    """Every requirement a gap, except `r<i>`: shown, by that claim."""
    return judged([match(r, "strong", claims[f"r{i}"]) if f"r{i}" in claims else match(r, "gap")
                   for i, r in enumerate(REQS)])


def has(text: str, chunk_id: str) -> bool:
    return f"[{chunk_id}]" in text


def test_an_oversized_request_is_trimmed_to_the_limit_on_groq() -> None:
    groq = Groq(rows())
    JobMatchAgent(library(300), groq.model).run("jd")
    judge = groq.sent[1]
    size = sum(groq_tokens(m["content"]) for m in judge["messages"])
    extraction_used = 100 + 20  # the same minute
    assert size + judge["max_tokens"] + extraction_used <= GROQ_TOKENS_PER_MIN
    assert has(groq.judge_text, "c-0-next")  # as many as fit, in order
    assert not has(groq.judge_text, "c-6-next")
    assert groq.sent[0]["max_tokens"] == 4096  # the extraction call is as before


def test_every_requirement_keeps_its_best_section_and_the_fixed_ones_stay() -> None:
    """Even when they alone are over the limit: then Groq decides, and no rule is cut."""
    groq = Groq(rows())
    JobMatchAgent(library(700), groq.model).run("jd")
    text = groq.judge_text
    assert all(has(text, f"c-{i}-best") for i in range(len(REQS)))
    assert all(has(text, c.id) for c in (SKILLS, GAPS, JOBS))
    assert "next" not in text and not has(text, CODE.id)  # nor named on a requirement's line
    assert "8. 4+ years of automation (chunks: c-7-best, c-jobs)" in text
    assert text.endswith("Chunks to check for every requirement: c-skills, c-gaps")
    assert groq.sent[1]["messages"][0]["content"] == JUDGE
    assert len(groq.sent) == 2  # one judge call


def test_a_request_that_fits_keeps_every_section() -> None:
    groq = Groq(rows())
    JobMatchAgent(library(5), groq.model).run("jd")
    assert all(has(groq.judge_text, f"c-{i}-{k}") for i in range(8) for k in ("best", "next"))
    assert groq.sent[1]["max_tokens"] == 800 + 200 * len(REQS)


def test_the_gemini_request_is_unchanged() -> None:
    gemini = FakeChatModel(script=[extraction(REQS), rows(r0=("More 0.", ["c-0-next"]))])
    unused = Failing(script=[], error=500)
    reply = JobMatchAgent(
        library(180), FallbackChatModel(primary=gemini, fallback=unused)).run("jd")
    found = library(180).by_requirement
    ordered = [c for r in REQS for c in found[r]] + [JOBS, CODE, SKILLS, GAPS]
    lines = [f"{i + 1}. {r} (chunks: c-{i}-best, c-{i}-next" for i, r in enumerate(REQS)]
    lines[7] += ", c-jobs, c-code"
    assert human_text(gemini.inputs[1]) == (
        f"Chunks:\n\n{format_chunks(ordered)}\n\nRequirements (8, so return 8 matches):\n"
        + "\n".join(f"{line})" for line in lines)
        + "\n\nChunks to check for every requirement: c-skills, c-gaps")
    assert gemini.inputs[1][0] == SystemMessage(JUDGE)
    # the short version is not part of the message that is traced or serialised
    assert "groq" not in json.dumps(gemini.inputs[1][1].model_dump())
    assert reply.result.matches[0].evidence[0].chunk_ids == ["c-0-next"]
    assert unused.calls == 0


def test_a_claim_citing_a_dropped_section_is_rejected() -> None:
    groq = Groq(rows(r0=("More 0.", ["c-0-next"]), r1=("Fact 1.", ["c-1-best"])))
    budget = SpyBudget()
    reply = JobMatchAgent(library(700), groq.model, budget=budget).run("jd")
    first, second = reply.result.matches[:2]
    assert (first.verdict, first.evidence) == ("gap", [])
    assert second.evidence[0].chunk_ids == ["c-1-best"]
    assert "c-0-next" not in {i for c in reply.answer.claims for i in c.chunk_ids}
    (check,) = [e for e in reply.trace if e.kind == "check"]
    assert check.data["dropped"][0]["chunk_ids"] == ["c-0-next"]
    assert budget.records == [(100, 20), (300, 80)]


def jd_events(groq: Groq) -> list[tuple[str, Any]]:
    from fastapi.testclient import TestClient

    from tests.unit.test_chat_guard import parse_sse

    chunks: list[Chunk] = [chunk("c-0-best", "Fact 0. " + "best " * 50)]
    response = TestClient(make_chat_app(groq.model, chunks)).post("/chat", json={
        "session_id": "s", "question": "Job description:\nRequirements:\n- Python\n- RAG"})
    assert response.status_code == 200
    return parse_sse(response.text)


@pytest.mark.parametrize("status", [413, 429])
def test_still_too_large_gives_the_normal_error(status: int) -> None:
    groq = Groq(lambda body: httpx.Response(status, json={"error": {
        "message": "Request too large", "type": "tokens", "code": "rate_limit_exceeded"}}))
    events = jd_events(groq)
    assert events[-1][0] == "error" and events[-1][1]["code"] == "model_unavailable"
    assert len(groq.sent) == 2  # not sent again


def test_a_cut_off_groq_answer_gives_the_normal_error() -> None:
    """The text is whole JSON here: LangChain can repair a cut one, so only the finish reason
    tells."""
    events = jd_events(Groq(lambda body: ok(rows(), finish="length")))
    assert events[-1][0] == "error" and events[-1][1]["code"] == "model_unavailable"
    assert "Requirement 0" not in json.dumps(events)


def test_a_cut_off_gemini_answer_is_not_shown_either() -> None:
    class CutOff(FakeChatModel):
        def _generate(self, *args: Any, **kwargs: Any) -> Any:
            result = super()._generate(*args, **kwargs)
            if self.calls == 2:
                result.generations[0].message.response_metadata["finish_reason"] = "MAX_TOKENS"
            return result

    budget = SpyBudget()
    model = CutOff(script=[extraction(REQS), rows()])
    with pytest.raises(TruncatedReply):
        JobMatchAgent(library(5), model, budget=budget).run("jd")
    assert len(budget.records) == 2  # it was used, so it is charged


def test_arabic_text_counts_more_tokens_than_english() -> None:
    assert groq_tokens("خبرة في الأتمتة") > groq_tokens("automation work")
