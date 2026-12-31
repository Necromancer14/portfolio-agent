"""Module 4: job description match (T4.1 to T4.5, T4.11). Fake model and fake retriever only."""

import json
import re
from typing import Any

import pytest
from langchain_core.messages import BaseMessage

from app.agents.jobmatch import (
    MAX_JD_WORDS,
    MAX_REQUIREMENTS,
    JobMatchAgent,
    cut_words,
)
from app.budget import BudgetExceeded
from app.retrieval.chunk import Chunk
from app.retrieval.fuse import Retrieval
from tests.fakes import FakeChatModel, FakeReply


def chunk(cid: str, text: str) -> Chunk:
    return Chunk(cid, "src", "p.md", f"Section {cid}", f"https://example.com/{cid}", "abc123",
                 "2026-01-01", text)


class MapRetriever:
    """Chunks per requirement text (none for an unknown one); counts calls."""

    def __init__(self, by_requirement: dict[str, list[Chunk]]) -> None:
        self.by_requirement = by_requirement
        self.calls: list[str] = []

    def retrieve(self, question: str) -> Retrieval:
        self.calls.append(question)
        chunks = self.by_requirement.get(question, [])
        return Retrieval(list(chunks), 0.9 if chunks else 0.0)


def extraction(reqs: list[str], title: str | None = "AI Engineer") -> FakeReply:
    body = {"role_title": title, "requirements": reqs}
    return FakeReply(text=json.dumps(body), tokens_in=100, tokens_out=20)


def match(req: str, verdict: str, *claims: tuple[str, list[str]]) -> dict[str, Any]:
    evidence = [{"text": t, "chunk_ids": ids} for t, ids in claims]
    return {"requirement": req, "verdict": verdict, "evidence": evidence}


def judged(matches: list[dict[str, Any]], summary: str = "A good fit.") -> FakeReply:
    return FakeReply(text=json.dumps({"matches": matches, "summary": summary}),
                     tokens_in=300, tokens_out=80)


def human_text(call: list[BaseMessage]) -> str:
    return str(call[-1].content)


PY = chunk("c-py", "Maaz builds agents in Python and LangGraph.")
VOICE = chunk("c-gap", "Maaz has not built a production voice agent.")


# ---- T4.1: the job description is cut before call 1


def test_cut_words_keeps_the_first_2000() -> None:
    text = " ".join(f"w{i}" for i in range(3000))
    cut = cut_words(text)
    assert len(cut.split()) == MAX_JD_WORDS == 2000
    assert cut.split()[-1] == "w1999"
    assert cut_words("short text") == "short text"


def test_t4_1_3000_word_description_is_cut_to_2000_before_call_1() -> None:
    jd = " ".join(f"w{i}" for i in range(3000))
    model = FakeChatModel(script=[extraction([])])
    JobMatchAgent(MapRetriever({}), model).run(jd)
    sent = human_text(model.inputs[0])
    assert re.search(r"\bw1999\b", sent)
    assert not re.search(r"\bw2000\b", sent)


# ---- T4.2: at most 12 requirements


def test_t4_2_twenty_requirements_keep_the_first_12() -> None:
    reqs = [f"Requirement {i}" for i in range(20)]
    retriever = MapRetriever({})
    model = FakeChatModel(script=[extraction(reqs)])
    result = JobMatchAgent(retriever, model).run("jd").result
    assert MAX_REQUIREMENTS == 12
    assert [m.requirement for m in result.matches] == reqs[:12]
    assert retriever.calls == reqs[:12]


# ---- T4.3: no chunk, no model question


def test_t4_3_requirement_without_chunks_is_a_gap_the_model_is_not_asked_about() -> None:
    retriever = MapRetriever({"Python": [PY]})
    model = FakeChatModel(script=[
        extraction(["Python", "Production voice agent"]),
        judged([match("Python", "strong", ("He builds agents in Python.", ["c-py"]))]),
    ])
    result = JobMatchAgent(retriever, model).run("jd").result
    judge_input = human_text(model.inputs[1])
    assert "Python" in judge_input
    assert "Production voice agent" not in judge_input
    by_req = {m.requirement: m for m in result.matches}
    assert by_req["Production voice agent"].verdict == "gap"
    assert by_req["Production voice agent"].evidence == []
    assert by_req["Python"].verdict == "strong"


def test_when_every_requirement_is_a_gap_the_judge_is_not_called() -> None:
    model = FakeChatModel(script=[extraction(["A", "B"])])
    reply = JobMatchAgent(MapRetriever({}), model).run("jd")
    assert model.calls == 1
    assert [m.verdict for m in reply.result.matches] == ["gap", "gap"]


def test_top_two_chunks_per_requirement_and_duplicates_sent_once() -> None:
    extra = [chunk("c-3", "third"), chunk("c-4", "fourth")]
    retriever = MapRetriever({"A": [PY, VOICE, *extra], "B": [PY]})
    model = FakeChatModel(script=[extraction(["A", "B"]), judged([])])
    JobMatchAgent(retriever, model).run("jd")
    judge_input = human_text(model.inputs[1])
    assert judge_input.count("[c-py]") == 1  # shared by A and B, sent once
    assert "[c-gap]" in judge_input
    assert "[c-3]" not in judge_input and "[c-4]" not in judge_input


# ---- T4.4: a verdict needs a valid citation


def test_t4_4_strong_with_an_invalid_chunk_id_becomes_gap() -> None:
    retriever = MapRetriever({"Python": [PY]})
    model = FakeChatModel(script=[
        extraction(["Python"]),
        judged([match("Python", "strong", ("He builds agents.", ["c-invented"]))]),
    ])
    reply = JobMatchAgent(retriever, model).run("jd")
    only = reply.result.matches[0]
    assert (only.verdict, only.evidence) == ("gap", [])
    assert reply.answer.claims == []


def test_partial_without_any_citation_becomes_gap() -> None:
    retriever = MapRetriever({"Python": [PY]})
    model = FakeChatModel(script=[
        extraction(["Python"]),
        judged([match("Python", "partial", ("He builds agents.", []))]),
    ])
    assert JobMatchAgent(retriever, model).run("jd").result.matches[0].verdict == "gap"


def test_a_number_that_is_not_in_the_cited_chunk_drops_the_claim_and_the_verdict() -> None:
    retriever = MapRetriever({"Python": [PY]})
    model = FakeChatModel(script=[
        extraction(["Python"]),
        judged([match("Python", "strong", ("He has 9 years of Python.", ["c-py"]))]),
    ])
    assert JobMatchAgent(retriever, model).run("jd").result.matches[0].verdict == "gap"


def test_a_valid_verdict_keeps_its_evidence_and_feeds_the_answer_claims() -> None:
    retriever = MapRetriever({"Python": [PY], "Voice": [VOICE]})
    model = FakeChatModel(script=[
        extraction(["Python", "Voice"]),
        judged([
            match("Python", "strong", ("He builds agents in Python.", ["c-py"])),
            match("Voice", "gap"),
        ]),
    ])
    reply = JobMatchAgent(retriever, model).run("jd")
    python, voice = reply.result.matches
    assert python.verdict == "strong" and python.evidence[0].chunk_ids == ["c-py"]
    assert voice.verdict == "gap"
    assert [c.chunk_ids for c in reply.answer.claims] == [["c-py"]]
    assert reply.answer.status == "answered"
    assert "Python" in reply.message and "Strong match" in reply.message
    assert reply.result.role_title == "AI Engineer"


def test_a_judge_answer_missing_a_requirement_makes_it_a_gap() -> None:
    retriever = MapRetriever({"A": [PY], "B": [VOICE]})
    model = FakeChatModel(script=[
        extraction(["A", "B"]),
        judged([match("A", "strong", ("He builds agents in Python.", ["c-py"]))]),
    ])
    verdicts = [m.verdict for m in JobMatchAgent(retriever, model).run("jd").result.matches]
    assert verdicts == ["strong", "gap"]


def test_an_unparseable_judge_reply_makes_every_requirement_a_gap() -> None:
    retriever = MapRetriever({"A": [PY]})
    model = FakeChatModel(script=[extraction(["A"]), FakeReply(text="not json")])
    reply = JobMatchAgent(retriever, model).run("jd")
    assert [m.verdict for m in reply.result.matches] == ["gap"]


def test_an_unparseable_extraction_asks_the_visitor_to_paste_again() -> None:
    model = FakeChatModel(script=[FakeReply(text="not json")])
    reply = JobMatchAgent(MapRetriever({}), model).run("jd")
    assert model.calls == 1
    assert reply.result.matches == []
    assert "requirements" in reply.message.lower()


def test_the_summary_is_checked_for_numbers_not_in_the_chunks() -> None:
    retriever = MapRetriever({"A": [PY]})
    model = FakeChatModel(script=[
        extraction(["A"]),
        judged([match("A", "strong", ("He builds agents in Python.", ["c-py"]))],
               summary="He has 12 years of experience."),
    ])
    reply = JobMatchAgent(retriever, model).run("jd")
    assert "12 years" not in reply.result.summary
    assert "12 years" not in reply.message


# ---- T4.5: exactly two model calls


def test_t4_5_one_run_makes_exactly_two_model_calls() -> None:
    retriever = MapRetriever({"A": [PY], "B": [PY], "C": []})
    model = FakeChatModel(script=[
        extraction(["A", "B", "C"]),
        judged([match("A", "strong", ("He builds agents in Python.", ["c-py"]))]),
    ])
    JobMatchAgent(retriever, model).run("jd")
    assert model.calls == 2
    # a third call would raise: the fake's script holds exactly two replies


# ---- T4.11: budget is checked before and charged after both calls


class FakeBudget:
    def __init__(self, exhausted_after: int | None = None) -> None:
        self.events: list[str] = []
        self.recorded: list[tuple[int, int]] = []
        self._exhausted_after = exhausted_after

    def check(self) -> None:
        self.events.append("check")
        if self._exhausted_after is not None and len(self.recorded) >= self._exhausted_after:
            raise BudgetExceeded("used up")

    def record(self, tokens_in: int, tokens_out: int, cost_usd: float = 0.0) -> None:
        self.events.append("record")
        self.recorded.append((tokens_in, tokens_out))


def test_t4_11_budget_is_checked_and_charged_on_both_calls() -> None:
    budget = FakeBudget()
    model = FakeChatModel(script=[
        extraction(["A"]),
        judged([match("A", "strong", ("He builds agents in Python.", ["c-py"]))]),
    ])
    JobMatchAgent(MapRetriever({"A": [PY]}), model, budget=budget).run("jd")
    assert budget.events == ["check", "record", "check", "record"]
    assert budget.recorded == [(100, 20), (300, 80)]


def test_t4_11_over_budget_before_call_1_makes_no_call() -> None:
    model = FakeChatModel(script=[])
    with pytest.raises(BudgetExceeded):
        JobMatchAgent(MapRetriever({}), model, budget=FakeBudget(exhausted_after=0)).run("jd")
    assert model.calls == 0


def test_t4_11_over_budget_before_call_2_makes_no_second_call() -> None:
    model = FakeChatModel(script=[extraction(["A"])])
    with pytest.raises(BudgetExceeded):
        JobMatchAgent(MapRetriever({"A": [PY]}), model, budget=FakeBudget(exhausted_after=1)).run(
            "jd"
        )
    assert model.calls == 1


def test_iqama_is_never_listed_as_a_requirement() -> None:
    """The content leaves out his status, so a verdict on it would be a false gap."""
    model = FakeChatModel(script=[extraction(["Python", "Transferable iqama"]),
                                  judged([match("Python", "strong", ("Uses Python.", ["c-py"]))])])
    reply = JobMatchAgent(MapRetriever({"Python": [PY]}), model).run("jd")
    assert [m.requirement for m in reply.result.matches] == ["Python"]
    assert "iqama" not in reply.message.lower()
