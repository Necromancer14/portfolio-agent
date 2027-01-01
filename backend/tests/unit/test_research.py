"""Module 2: the Research agent (T2.1 to T2.7 through `ResearchAgent.ask`)."""

import json
import sqlite3
from datetime import UTC, datetime, timedelta

import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tracers.context import tracing_v2_callback_var
from langchain_google_genai import ChatGoogleGenerativeAI
from sqlalchemy import create_engine

from app.agents.research import (
    ABSTAIN_MESSAGE,
    CONTACT_URL,
    MAX_FOLLOW_UPS,
    Answer,
    AnswerCache,
    Claim,
    ResearchAgent,
    build_messages,
    gemini_chat_model,
    index_version,
    langsmith_tracing,
    normalise_question,
    system_prompt,
    with_limits,
)
from app.config import load_settings
from app.guards.output import K8S_LIMIT, WORKBAY_LIMIT
from app.retrieval.chunk import Chunk
from tests.fakes import FakeChatModel, FakeReply, FakeRetriever


def make_chunk(cid: str, text: str, section: str = "Doc > Section") -> Chunk:
    return Chunk(
        id=cid,
        source="src",
        path="README.md",
        section_path=section,
        url=f"https://example.test/{cid}",
        commit="abc123",
        fetched_at="2026-12-01T00:00:00Z",
        text=text,
    )


# ---- step 1: schema and prompt


def test_answer_keeps_at_most_three_follow_ups() -> None:
    answer = Answer(status="answered", claims=[], follow_ups=["a?", "b?", "c?", "d?", "e?"])
    assert answer.follow_ups == ["a?", "b?", "c?"]
    assert MAX_FOLLOW_UPS == 3


def test_system_prompt_is_loaded_from_file_and_states_the_rules() -> None:
    prompt = system_prompt().lower()
    assert "only" in prompt and "chunk" in prompt
    assert "chunk_ids" in prompt
    assert "abstained" in prompt


def test_messages_carry_every_chunk_id_text_and_the_question() -> None:
    chunks = [
        make_chunk("a-readme-md-00", "Alpha covers 95% of requests.", "A > Results"),
        make_chunk("b-readme-md-03", "Beta was built in 2024."),
    ]
    messages = build_messages("What does Alpha cover?", chunks)
    assert isinstance(messages[0], SystemMessage)
    assert messages[0].content == system_prompt()
    assert isinstance(messages[1], HumanMessage)
    body = str(messages[1].content)
    for chunk in chunks:
        assert f"[{chunk.id}]" in body
        assert chunk.text in body
        assert chunk.section_path in body
    assert "What does Alpha cover?" in body
    assert len(messages) == 2


# ---- step 2: abstain before the model


def test_t2_1_no_chunks_abstains_without_calling_the_model() -> None:
    model = FakeChatModel(script=[])
    agent = ResearchAgent(retriever=FakeRetriever([]), model=model)
    reply = agent.ask("What's the best pizza in Riyadh?")
    assert reply.answer.status == "abstained"
    assert reply.answer.claims == []
    assert reply.message == ABSTAIN_MESSAGE
    assert model.calls == 0


def answer_json(
    claims: list[tuple[str, list[str]]],
    status: str = "answered",
    follow_ups: list[str] | None = None,
) -> str:
    return json.dumps(
        {
            "status": status,
            "claims": [{"text": t, "chunk_ids": ids} for t, ids in claims],
            "follow_ups": follow_ups or [],
        }
    )


ALPHA = make_chunk("a-readme-md-00", "Alpha covers 95% of requests and took 3 weeks to build.")
BETA = make_chunk("b-readme-md-03", "Beta was built in 2024 for 1,000 users.")


def agent_with(
    *replies: str, chunks: list[Chunk] | None = None
) -> tuple[ResearchAgent, FakeChatModel]:
    model = FakeChatModel(script=[FakeReply(text=r, tokens_in=50, tokens_out=20) for r in replies])
    retriever = FakeRetriever([ALPHA, BETA] if chunks is None else chunks)
    return ResearchAgent(retriever=retriever, model=model), model


def test_retrieve_and_check_events_carry_ms() -> None:
    """Module 8: every trace row shows a duration, so retrieve and check are timed too."""
    agent, _ = agent_with(answer_json([("Alpha was built in 3 weeks.", [ALPHA.id])]))
    reply = agent.ask("How long did Alpha take?")
    by_kind = {e.kind: e.data for e in reply.trace}
    for kind in ("retrieve", "check"):
        assert isinstance(by_kind[kind]["ms"], int)
        assert by_kind[kind]["ms"] >= 0


def test_abstain_message_links_to_the_portfolio_contact_section() -> None:
    assert CONTACT_URL == "https://necromancer14.github.io/maazmahmoodfazal-portfolio/#contact"
    assert CONTACT_URL in ABSTAIN_MESSAGE


# ---- step 3: one structured call


def test_one_structured_call_returns_the_models_answer() -> None:
    reply_text = answer_json(
        [("Alpha was built in 3 weeks.", [ALPHA.id])], follow_ups=["What is Beta?"]
    )
    agent, model = agent_with(reply_text)
    reply = agent.ask("How long did Alpha take?")
    assert model.calls == 1
    assert reply.answer.status == "answered"
    assert [c.text for c in reply.answer.claims] == ["Alpha was built in 3 weeks."]
    assert reply.answer.follow_ups == ["What is Beta?"]
    assert reply.message is None


def test_model_that_abstains_gives_the_abstain_message() -> None:
    agent, model = agent_with(answer_json([], status="abstained"))
    reply = agent.ask("Has he built a voice agent?")
    assert model.calls == 1
    assert reply.answer.status == "abstained"
    assert reply.message == ABSTAIN_MESSAGE


def test_t2_2_ask_drops_a_claim_citing_a_chunk_that_was_not_retrieved() -> None:
    agent, _ = agent_with(
        answer_json([("Alpha took 3 weeks.", [ALPHA.id]), ("Gamma is new.", ["gamma-md-00"])])
    )
    reply = agent.ask("Tell me about Alpha")
    assert reply.answer.status == "answered"
    assert [c.text for c in reply.answer.claims] == ["Alpha took 3 weeks."]


def test_t2_3_ask_abstains_when_every_claim_fails_the_citation_check() -> None:
    agent, _ = agent_with(answer_json([("Gamma is new.", ["gamma-md-00"]), ("Delta.", [])]))
    reply = agent.ask("Tell me about Gamma")
    assert reply.answer.status == "abstained"
    assert reply.answer.claims == []
    assert reply.message == ABSTAIN_MESSAGE


def test_t2_4_ask_drops_a_claim_whose_number_is_not_in_its_chunk() -> None:
    agent, _ = agent_with(
        answer_json(
            [("Alpha covers 97% of requests.", [ALPHA.id]), ("Beta has 1000 users.", [BETA.id])]
        )
    )
    reply = agent.ask("What does Alpha cover?")
    assert [c.text for c in reply.answer.claims] == ["Beta has 1000 users."]


def test_t2_5_ask_keeps_a_claim_whose_number_is_in_its_chunk() -> None:
    agent, _ = agent_with(answer_json([("Alpha covers 95 percent of requests.", [ALPHA.id])]))
    reply = agent.ask("What does Alpha cover?")
    assert reply.answer.status == "answered"
    assert [c.text for c in reply.answer.claims] == ["Alpha covers 95 percent of requests."]


def test_ask_abstains_when_every_claim_fails_the_number_check() -> None:
    agent, _ = agent_with(answer_json([("Alpha covers 97% of requests.", [ALPHA.id])]))
    assert agent.ask("What does Alpha cover?").answer.status == "abstained"


def test_unparseable_model_output_abstains_instead_of_failing() -> None:
    agent, _ = agent_with("not json at all")
    reply = agent.ask("What is Alpha?")
    assert reply.answer.status == "abstained"
    assert reply.message == ABSTAIN_MESSAGE


# ---- step 6: answer cache


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now


def cached_agent(
    *replies: str, version: str = "v1", clock: Clock | None = None
) -> tuple[ResearchAgent, FakeChatModel, FakeRetriever, AnswerCache]:
    model = FakeChatModel(script=[FakeReply(text=r) for r in replies])
    retriever = FakeRetriever([ALPHA, BETA])
    cache = AnswerCache(create_engine("sqlite:///cache.db"), clock=clock or Clock())
    agent = ResearchAgent(retriever, model, cache=cache, index_version=version)
    return agent, model, retriever, cache


GOOD = answer_json([("Alpha took 3 weeks.", [ALPHA.id])])


def test_normalise_question_ignores_case_spacing_and_end_punctuation() -> None:
    assert normalise_question("  What  does ALPHA cover?? ") == "what does alpha cover"
    assert normalise_question("What does Alpha cover") == "what does alpha cover"


def test_t2_6_same_question_twice_is_answered_from_cache() -> None:
    agent, model, retriever, _ = cached_agent(GOOD)
    first = agent.ask("How long did Alpha take?")
    second = agent.ask("  how long did ALPHA take ")
    assert model.calls == 1
    assert len(retriever.calls) == 1  # no query embedding either
    assert first.cached is False and second.cached is True
    assert second.answer == first.answer


def test_cached_abstain_keeps_the_abstain_message() -> None:
    agent, model, _, _ = cached_agent(answer_json([], status="abstained"))
    agent.ask("Has he built a voice agent?")
    again = agent.ask("Has he built a voice agent?")
    assert model.calls == 1
    assert again.cached and again.message == ABSTAIN_MESSAGE


def test_unparseable_output_is_not_cached() -> None:
    agent, model, _, _ = cached_agent("not json", GOOD)
    assert agent.ask("How long did Alpha take?").answer.status == "abstained"
    assert agent.ask("How long did Alpha take?").answer.status == "answered"
    assert model.calls == 2


def test_t2_7_index_version_change_misses_the_cache() -> None:
    clock = Clock()
    agent_v1, model_v1, _, _ = cached_agent(GOOD, version="v1", clock=clock)
    agent_v1.ask("How long did Alpha take?")
    agent_v2, model_v2, _, _ = cached_agent(GOOD, version="v2", clock=clock)
    reply = agent_v2.ask("How long did Alpha take?")
    assert reply.cached is False
    assert model_v1.calls == 1 and model_v2.calls == 1


def test_cache_entries_expire_after_24_hours() -> None:
    clock = Clock()
    agent, model, _, _ = cached_agent(GOOD, GOOD, clock=clock)
    agent.ask("How long did Alpha take?")
    clock.now += timedelta(hours=23, minutes=59)
    assert agent.ask("How long did Alpha take?").cached is True
    clock.now += timedelta(minutes=2)
    assert agent.ask("How long did Alpha take?").cached is False
    assert model.calls == 2
    clock.now += timedelta(hours=1)
    assert agent.ask("How long did Alpha take?").cached is True  # the refreshed entry


# ---- step 8: real model factory and tracing gate (no network)


def test_gemini_chat_model_takes_the_model_id_from_settings() -> None:
    model = gemini_chat_model(load_settings())
    assert isinstance(model, ChatGoogleGenerativeAI)
    assert model.model == "test-model"  # GEMINI_MODEL from the test environment
    assert model.temperature == 0
    assert model.google_api_key is not None
    assert model.google_api_key.get_secret_value() == "test-key"


def test_agent_asks_for_gemini_native_json_schema_output() -> None:
    calls: list[dict[str, object]] = []

    class Spy(FakeChatModel):
        def with_structured_output(self, schema, *, include_raw=False, **kwargs):  # type: ignore[no-untyped-def]
            calls.append({"include_raw": include_raw, **kwargs})
            return super().with_structured_output(schema, include_raw=include_raw, **kwargs)

    agent = ResearchAgent(FakeRetriever([ALPHA]), Spy(script=[FakeReply(text=GOOD)]))
    agent.ask("How long did Alpha take?")
    assert calls == [{"include_raw": True, "method": "json_schema"}]


def test_no_tracing_without_a_langsmith_key() -> None:
    with langsmith_tracing(load_settings()):
        assert tracing_v2_callback_var.get() is None


def test_tracing_with_a_key_uses_the_configured_project(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSMITH_API_KEY", "ls-test")
    monkeypatch.setenv("LANGSMITH_PROJECT", "portfolio-agent-test")
    with langsmith_tracing(load_settings()):
        tracer = tracing_v2_callback_var.get()
        assert tracer is not None
        assert tracer.project_name == "portfolio-agent-test"
    assert tracing_v2_callback_var.get() is None


def make_index(meta: dict[str, str]) -> sqlite3.Connection:
    con = sqlite3.connect(":memory:")
    con.execute("create table meta (key text primary key, value text not null)")
    con.executemany("insert into meta values (?, ?)", meta.items())
    return con


def test_index_version_is_a_hash_of_the_index_metadata() -> None:
    a = index_version(make_index({"embed_model": "m", "chunk_count": "55"}))
    same = index_version(make_index({"chunk_count": "55", "embed_model": "m"}))
    other = index_version(make_index({"embed_model": "m", "chunk_count": "56"}))
    assert a == same
    assert a != other
    assert len(a) == 64


def test_a_bare_kubernetes_skill_gets_the_limit() -> None:
    skills = make_chunk("s-00", "Terraform, Kubernetes (AKS), Helm, Docker.")
    agent, _ = agent_with(
        answer_json([("Maaz works with Terraform and Kubernetes.", ["s-00"])]), chunks=[skills]
    )
    claims = agent.ask("What are his skills?").answer.claims
    assert [c.chunk_ids for c in claims] == [["s-00"], ["extra-extra-md-00"]]
    assert "does not run on Kubernetes" in claims[1].text


def test_an_answer_that_only_says_too_much_becomes_the_limit() -> None:
    chunk = make_chunk("w-00", "Workbay is my own platform. Not deployed.")
    agent, _ = agent_with(
        answer_json([("Workbay runs in production.", ["w-00"])]), chunks=[chunk]
    )
    answer = agent.ask("Is Workbay in production?").answer
    assert answer.status == "answered"
    assert [c.text for c in answer.claims] == [WORKBAY_LIMIT]


@pytest.mark.parametrize(
    ("question", "section"),
    [
        ("is he certified?", "Certifications"),
        ("Where did he study?", "Education"),
        ("What is his current job title?", "Experience"),
        ("How does the certificate of insurance agent work?", ""),
        ("Where is the TELUS case study?", ""),
        ("What did Maaz build at TELUS?", ""),
    ],
)
def test_a_vague_question_is_searched_with_its_section(question: str, section: str) -> None:
    retriever = FakeRetriever([])
    ResearchAgent(retriever=retriever, model=FakeChatModel(script=[])).ask(question)
    searched = retriever.calls[0].removeprefix(question)
    assert section in searched
    assert bool(searched) == bool(section)


def test_dropped_claims_leave_the_limit_as_the_answer() -> None:
    said = Claim(text=f"{K8S_LIMIT} It has high availability.", chunk_ids=["a-00"])
    assert [c.text for c in with_limits([], [said])] == [K8S_LIMIT]


def ask_about_workbay(question: str, text: str, ids: list[str]) -> Answer:
    chunks = [
        make_chunk("w-00", "Workbay is my own platform. It has a public demo at "
                           "https://workbay-demo.pages.dev. The full platform is not deployed."),
        make_chunk("w-01", "Two agents work today in Workbay."),
    ]
    said = Answer(status="answered", claims=[Claim(text=text, chunk_ids=ids)], follow_ups=[])
    model = FakeChatModel(script=[FakeReply(text=said.model_dump_json())])
    return ResearchAgent(retriever=FakeRetriever(chunks), model=model).ask(question).answer


def test_a_question_about_trying_workbay_gets_the_demo_address() -> None:
    text = "Workbay is his own project with a demo, and it is not fully deployed."
    asked = ask_about_workbay("Can I try the Workbay invoice agent?", text, ["w-00"])
    assert [c.text for c in asked.claims] == [
        text, "The demo is at https://workbay-demo.pages.dev."]
    assert len(ask_about_workbay("Who made Workbay?", text, ["w-00"]).claims) == 1


def test_a_count_in_words_gets_the_chunk_that_has_it() -> None:
    claims = ask_about_workbay("What is Workbay?", "Workbay has two working agents.", ["w-00"])
    assert claims.claims[0].chunk_ids == ["w-00", "w-01"]
    wrong = ask_about_workbay("What is Workbay?", "Workbay has six working agents.", ["w-00"])
    assert wrong.status == "abstained"
