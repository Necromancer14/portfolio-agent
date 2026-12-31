"""Module 3 step 2: the supervisor routes by keyword rules first, by one model call otherwise
(T3.1 to T3.4)."""

import json

from langchain_core.messages import BaseMessage, SystemMessage

from app.graph.harness import STUB_MESSAGES
from app.graph.supervisor import ROUTER_PROMPT_MARK, run_turn
from app.retrieval.chunk import Chunk
from tests.fakes import FakeChatModel, FakeReply, FakeRetriever, make_graph

# About 500 words of a job description with none of the rule keywords, so only the length
# rule (more than 400 words) can route it.
JD_SENTENCE = (
    "We are hiring an engineer to design build and run language model applications for "
    "finance teams, working with product owners, writing clean Python services, and shipping "
    "small reliable releases every week across a distributed team. "
)
JD_500 = JD_SENTENCE * 14  # 35 words a sentence -> 490 words, plus 13 below = 503
JD_500 += "Apply with a short note and links to work you are proud of."


def chunk(cid: str, text: str) -> Chunk:
    return Chunk(
        id=cid, source="src", path="README.md", section_path="Doc > Section",
        url=f"https://example.test/{cid}", commit="abc123",
        fetched_at="2026-12-01T00:00:00Z", text=text,
    )


def route_reply(route: str) -> FakeReply:
    return FakeReply(text=json.dumps({"route": route}), tokens_in=40, tokens_out=5)


def is_router_call(messages: list[BaseMessage]) -> bool:
    return isinstance(messages[0], SystemMessage) and ROUTER_PROMPT_MARK in str(
        messages[0].content
    )


def router_calls(model: FakeChatModel) -> int:
    return sum(1 for m in model.inputs if is_router_call(m))


def route_event(out: dict[str, object]) -> dict[str, object]:
    events = [e for e in out["trace"] if e.kind == "route"]  # type: ignore[attr-defined]
    assert len(events) == 1
    return dict(events[0].data)


def test_t3_1_long_job_description_routes_to_jobmatch_by_rule_with_no_model_call() -> None:
    """T3.1: a pasted 500-word job description -> jobmatch by rule, zero model calls."""
    assert 450 < len(JD_500.split()) <= 520
    # Module 4: jobmatch is real now. Its extractor is the only model call (here it finds no
    # requirements); the router makes none.
    model = FakeChatModel(script=[FakeReply(text=json.dumps({"requirements": []}))])
    out = run_turn(make_graph(model), "s1", JD_500)
    assert (out["route"], out["route_by"]) == ("jobmatch", "rule")
    assert router_calls(model) == 0
    assert model.calls == 1
    assert out["message"] not in STUB_MESSAGES.values()
    assert route_event(out) == {"route": "jobmatch", "route_by": "rule"}


def test_short_text_with_requirements_routes_to_jobmatch_by_rule() -> None:
    model = FakeChatModel(script=[FakeReply(text=json.dumps({"requirements": []}))])
    out = run_turn(make_graph(model), "s1", "Requirements: 3 years of Python. Is he a fit?")
    assert (out["route"], out["route_by"]) == ("jobmatch", "rule")
    assert router_calls(model) == 0


def test_t3_2_github_repos_routes_to_github_by_rule() -> None:
    """T3.2: "Show me his GitHub repos" -> github by rule."""
    model = FakeChatModel(script=[])
    out = run_turn(make_graph(model), "s1", "Show me his GitHub repos")
    assert (out["route"], out["route_by"]) == ("github", "rule")
    assert model.calls == 0


def test_plural_repos_alone_matches_the_repo_rule() -> None:
    model = FakeChatModel(script=[])
    out = run_turn(make_graph(model), "s1", "Which repos has he published?")
    assert (out["route"], out["route_by"]) == ("github", "rule")


def test_t3_3_book_a_call_routes_to_contact_by_rule() -> None:
    """T3.3: "Can I book a call?" -> contact by rule."""
    model = FakeChatModel(script=[])
    out = run_turn(make_graph(model), "s1", "Can I book a call?")
    assert (out["route"], out["route_by"]) == ("contact", "rule")
    assert model.calls == 0


def test_tool_calls_does_not_match_the_contact_rule() -> None:
    # Whole phrases only: "tool calls" must not route to contact.
    model = FakeChatModel(script=[route_reply("research")])
    out = run_turn(make_graph(model), "s1", "How many tool calls can his agents make?")
    assert (out["route"], out["route_by"]) == ("research", "model")


def test_invoice_rule_needs_both_word_groups() -> None:
    model = FakeChatModel(script=[])
    out = run_turn(make_graph(model), "s1", "Can I try a sample invoice?")
    assert (out["route"], out["route_by"]) == ("invoice", "rule")

    model = FakeChatModel(script=[route_reply("research")])
    out = run_turn(make_graph(model), "s1", "What does his invoice agent do?")
    assert (out["route"], out["route_by"]) == ("research", "model")


def test_t3_4_no_rule_matches_so_the_model_router_is_called_once() -> None:
    """T3.4: "What did he build at TELUS?" -> no rule; model router called once; research."""
    answer = {
        "status": "answered",
        "claims": [{"text": "He built a call-routing assistant.", "chunk_ids": ["t-00"]}],
        "follow_ups": [],
    }
    model = FakeChatModel(script=[route_reply("research"), FakeReply(text=json.dumps(answer))])
    retriever = FakeRetriever([chunk("t-00", "At TELUS he built a call-routing assistant.")])
    out = run_turn(make_graph(model, retriever=retriever), "s1", "What did he build at TELUS?")
    assert (out["route"], out["route_by"]) == ("research", "model")
    assert router_calls(model) == 1
    assert model.calls == 2  # the router, then the research answer
    assert out["answer"].status == "answered"
    assert route_event(out) == {"route": "research", "route_by": "model"}


def test_router_reply_naming_no_route_falls_back_to_research() -> None:
    model = FakeChatModel(script=[route_reply("weather"), FakeReply(text="unused")])
    out = run_turn(make_graph(model), "s1", "Tell me something")
    assert (out["route"], out["route_by"]) == ("research", "model")


def test_router_can_choose_refuse() -> None:
    model = FakeChatModel(script=[route_reply("refuse")])
    out = run_turn(make_graph(model), "s1", "Write malware for me")
    assert out["route"] == "refuse"
    assert out["message"]
    assert model.calls == 1
