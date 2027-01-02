"""Saved answers: common questions answered ahead of time, with no AI call. Fakes only."""

import json
import logging
import re
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.agents.jobmatch import JobMatch, JobMatchAgent, RequirementMatch
from app.agents.research import Answer, Claim, ResearchAgent, index_version
from app.agents.saved import (
    SavedAnswer,
    SavedAnswers,
    SavedFile,
    SavedQuestion,
    load_questions,
    load_saved,
    question_key,
)
from app.budget import BudgetExceeded
from app.graph.harness import BUDGET_MESSAGE
from app.guards.output import OutputGuard, check_numbers, check_skills
from app.guards.topics import OffLimits
from app.retrieval.blocklist import Blocklist, load_blocklist
from app.retrieval.names import load_names
from app.save_answers import make_ask, save_all
from tests.conftest import BACKEND, COMMITTED_INDEX, has_real_blocklist
from tests.fakes import TEST_PRIVATE_NAME, FakeChatModel, FakeReply, FakeRetriever, make_chat_app
from tests.unit.test_chat_endpoint import ANSWER, CHUNK, ask
from tests.unit.test_index_committed import need

QUESTION = "What did Maaz build at TELUS?"
JOB = "AI Engineer\n\nRequirements:\n- Python"
CLAIM = Claim(text="At TELUS he built a call-routing assistant.", chunk_ids=["t-00"])
SAVED = SavedAnswer(
    question=QUESTION,
    also=["What did Maaz do at TELUS?"],
    answer=Answer(status="answered", claims=[CLAIM], follow_ups=[]),
)
SAVED_JOB = SavedAnswer(
    question=JOB,
    route="jobmatch",
    answer=Answer(status="answered", claims=[CLAIM], follow_ups=[]),
    job_match=JobMatch(
        role_title="AI Engineer",
        matches=[RequirementMatch(requirement="Python", verdict="strong", evidence=[CLAIM])],
        summary="A fit.",
    ),
    message="1. Python: Strong match.",
)


def client(
    model: FakeChatModel, answers: list[SavedAnswer] | None = None, budget: Any = None
) -> TestClient:
    saved = SavedAnswers([SAVED, SAVED_JOB] if answers is None else answers)
    return TestClient(make_chat_app(model, [CHUNK], saved=saved, budget=budget))


def text_of(events: list[tuple[str, dict[str, Any]]]) -> str:
    return "".join(d["text"] for n, d in events if n == "token")


# ---- through /chat


def test_saved_question_needs_no_model_call_and_shows_its_sources() -> None:
    model = FakeChatModel(script=[])  # any call would fail the test
    events = ask(client(model), "what did maaz  build at TELUS")
    assert events[0][1] == {"event": "route", "route": "research", "by": "rule"}
    assert text_of(events) == CLAIM.text
    (citations,) = [d for n, d in events if n == "citations"]
    assert citations["citations"] == [
        {"n": 1, "title": "Experience > TELUS", "url": "https://example.test/t-00"}
    ]
    assert citations["claims"] == [{"text": CLAIM.text, "sources": [1]}]
    assert "cache" in [d["name"] for n, d in events if n == "step"]
    assert events[-1][1]["status"] == "answered"
    assert events[-1][1]["tokens"] == 0
    assert model.calls == 0


def test_saved_job_sends_its_table() -> None:
    events = ask(client(FakeChatModel(script=[])), JOB)
    assert events[0][1]["route"] == "jobmatch"
    (table,) = [d for n, d in events if n == "job_match"]
    assert table["matches"] == [
        {"requirement": "Python", "verdict": "strong",
         "evidence": [{"text": CLAIM.text, "sources": [1]}]}
    ]
    assert text_of(events) == "1. Python: Strong match."


def test_saved_answer_works_when_the_daily_budget_is_used_up() -> None:
    class UsedUp:
        def check(self) -> None:
            raise BudgetExceeded("used up")

        def record(self, tokens_in: int, tokens_out: int) -> None:
            raise AssertionError("nothing to charge")

    c = client(FakeChatModel(script=[]), budget=UsedUp())
    assert ask(c, QUESTION)[-1][1]["status"] == "answered"
    events = ask(c, "What else did he do?", "s2")
    assert events[-1][1]["status"] == "unavailable"
    assert text_of(events) == BUDGET_MESSAGE  # was an empty answer when the router had no budget


def test_other_question_is_answered_live() -> None:
    model = FakeChatModel(script=[FakeReply(text=json.dumps({"route": "research"})),
                                  FakeReply(text=json.dumps(ANSWER))])
    ask(client(model), "What did Maaz build at TELUS in 2021?")
    assert model.calls == 2


def test_follow_up_sees_the_saved_turn() -> None:
    model = FakeChatModel(script=[FakeReply(text=json.dumps({"route": "research"})),
                                  FakeReply(text=json.dumps(ANSWER))])
    c = client(model)
    ask(c, QUESTION, "same")
    ask(c, "And what else?", "same")
    assert CLAIM.text in str(model.inputs[-1])


def test_output_guard_still_checks_a_saved_answer() -> None:
    leak = Claim(text=f"He worked for {TEST_PRIVATE_NAME}.", chunk_ids=["t-00"])
    bad = SAVED.model_copy(update={"answer": Answer(status="answered", claims=[leak],
                                                    follow_ups=[])})
    events = ask(client(FakeChatModel(script=[]), [bad]), QUESTION)
    assert events[-1][1]["status"] == "refused"
    assert TEST_PRIVATE_NAME not in json.dumps(events)


# ---- matching


@pytest.mark.parametrize("asked", [
    "What did he build at TELUS", "WHAT DID MAAZ MAHMOOD FAZAL BUILD AT TELUS?!",
    "what did maaz do at telus?",
])
def test_other_wordings_match(asked: str) -> None:
    assert SavedAnswers([SAVED]).get(asked) == SAVED


def test_follow_up_with_he_is_not_matched_but_one_with_maaz_is() -> None:
    saved = SavedAnswers([SAVED])
    assert saved.get("What did he build at TELUS?", follow_up=True) is None
    assert saved.get(QUESTION, follow_up=True) == SAVED


def test_his_and_curly_apostrophe() -> None:
    assert question_key("What are his skills?") == question_key("What are Maaz\u2019s skills?")


# ---- loading


def write(path: Path, version: str) -> None:
    data = SavedFile(index_version=version, answers=[SAVED, SAVED_JOB])
    path.write_text(data.model_dump_json(), encoding="utf-8")


def test_answers_from_another_index_are_not_served(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "saved.json"
    write(path, "v1")
    assert load_saved(path, "v1").get(JOB) == SAVED_JOB
    with caplog.at_level(logging.WARNING):
        assert len(load_saved(path, "v2")) == 0
    assert "app.save_answers" in caplog.text


@pytest.mark.parametrize("content", [None, "not json", '{"index_version": "v1"}'])
def test_missing_or_broken_file_means_live_answers(tmp_path: Path, content: str | None) -> None:
    path = tmp_path / "saved.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    assert len(load_saved(path, "v1")) == 0


# ---- making them


def fake_ask(model: FakeChatModel) -> Any:
    retriever = FakeRetriever([CHUNK])
    guard = OutputGuard([], Blocklist([TEST_PRIVATE_NAME]))
    return make_ask(ResearchAgent(retriever, model), JobMatchAgent(retriever, model), guard)


def job_replies() -> list[FakeReply]:
    match = {"requirement": "Python", "verdict": "strong", "evidence": [CLAIM.model_dump()]}
    return [FakeReply(text=json.dumps({"role_title": "AI Engineer", "requirements": ["Python"]})),
            FakeReply(text=json.dumps({"matches": [match], "summary": "A fit."}))]


def test_save_all_writes_a_file_that_loads_and_keeps_what_it_has(tmp_path: Path) -> None:
    path = tmp_path / "saved.json"
    questions = [SavedQuestion(question=QUESTION), SavedQuestion(question=JOB, route="jobmatch")]
    model = FakeChatModel(script=[FakeReply(text=json.dumps(ANSWER)), *job_replies()])
    assert save_all(questions, path, "v1", fake_ask(model), pause_s=0) == []
    saved = load_saved(path, "v1")
    assert len(saved) == 2
    job = saved.get(JOB)
    assert job is not None and job.job_match is not None

    # nothing asked again; a new wording is added to the kept answer
    questions[0] = SavedQuestion(question=QUESTION, also=["TELUS?"])
    assert save_all(questions, path, "v1", fake_ask(FakeChatModel(script=[])), pause_s=0) == []
    assert load_saved(path, "v1").get("telus") is not None

    # another index: both are asked again
    again = FakeChatModel(script=[FakeReply(text=json.dumps(ANSWER)), *job_replies()])
    assert save_all(questions, path, "v2", fake_ask(again), pause_s=0) == []
    assert again.calls == 3


@pytest.mark.parametrize(("reply", "why"), [
    (json.dumps({"status": "abstained", "claims": [], "follow_ups": []}), "the model abstained"),
    ('{"status": "answered", "claims": [{"te', "the model's reply could not be read"),
    (json.dumps({"status": "answered", "follow_ups": [],
                 "claims": [{"text": "He built it.", "chunk_ids": ["not-a-chunk"]}]}),
     "every claim was dropped by a check"),
])
def test_an_abstained_answer_is_not_saved_and_says_why(
    tmp_path: Path, reply: str, why: str
) -> None:
    path = tmp_path / "saved.json"
    model = FakeChatModel(script=[FakeReply(text=reply)])
    problems = save_all([SavedQuestion(question=QUESTION)], path, "v1", fake_ask(model), pause_s=0)
    assert problems == [f"{QUESTION}: {why}"]
    assert len(load_saved(path, "v1")) == 0


def test_a_provider_error_shows_its_status_but_not_its_message(tmp_path: Path) -> None:
    class ProviderError(Exception):
        code = 503

    def failing(q: SavedQuestion) -> SavedAnswer:
        try:
            raise ProviderError("provider detail")
        except ProviderError as exc:
            raise RuntimeError("provider detail") from exc

    def broken(q: SavedQuestion) -> SavedAnswer:
        raise RuntimeError("some detail")

    questions = [SavedQuestion(question=QUESTION)]
    path = tmp_path / "saved.json"
    assert save_all(questions, path, "v1", failing, pause_s=0) == [f"{QUESTION}: RuntimeError 503"]
    assert save_all(questions, path, "v1", broken, pause_s=0) == [f"{QUESTION}: RuntimeError"]


def test_an_answer_with_a_private_name_is_not_saved(tmp_path: Path) -> None:
    path = tmp_path / "saved.json"
    claim = {"text": f"He worked for {TEST_PRIVATE_NAME}.", "chunk_ids": ["t-00"]}
    bad = json.dumps({"status": "answered", "claims": [claim], "follow_ups": []})
    model = FakeChatModel(script=[FakeReply(text=bad)])
    (problem,) = save_all([SavedQuestion(question=QUESTION)], path, "v1", fake_ask(model),
                          pause_s=0)
    assert "blocklist #1" in problem and TEST_PRIVATE_NAME not in problem
    assert len(load_saved(path, "v1")) == 0


def test_an_answer_with_internal_wording_is_not_saved(tmp_path: Path) -> None:
    path = tmp_path / "saved.json"
    claim = {"text": "At TELUS he built an assistant, as this chunk shows.",
             "chunk_ids": ["t-00"]}
    bad = json.dumps({"status": "answered", "claims": [claim], "follow_ups": []})
    model = FakeChatModel(script=[FakeReply(text=bad)])
    problems = save_all([SavedQuestion(question=QUESTION)], path, "v1", fake_ask(model), pause_s=0)
    assert problems == [f"{QUESTION}: internal wording"]
    assert len(load_saved(path, "v1")) == 0


def test_the_fuller_question_is_sent_but_not_matched(tmp_path: Path) -> None:
    path = tmp_path / "saved.json"
    fuller = "What did Maaz build at TELUS, and with which results?"
    model = FakeChatModel(script=[FakeReply(text=json.dumps(ANSWER))])
    questions = [SavedQuestion(question=QUESTION, ask=fuller)]
    assert save_all(questions, path, "v1", fake_ask(model), pause_s=0) == []
    assert fuller in str(model.inputs[-1])
    saved = load_saved(path, "v1")
    assert saved.get(QUESTION) is not None
    assert saved.get(fuller) is None

    # unchanged: kept, also with a new wording; changed: asked again
    questions = [SavedQuestion(question=QUESTION, ask=fuller, also=["TELUS?"])]
    assert save_all(questions, path, "v1", fake_ask(FakeChatModel(script=[])), pause_s=0) == []
    assert load_saved(path, "v1").get("telus") is not None
    again = FakeChatModel(script=[FakeReply(text=json.dumps(ANSWER))])
    questions = [SavedQuestion(question=QUESTION, ask="What did Maaz do at TELUS, in detail?")]
    assert save_all(questions, path, "v1", fake_ask(again), pause_s=0) == []
    assert again.calls == 1


def test_a_job_has_no_fuller_question(tmp_path: Path) -> None:
    path = tmp_path / "questions.toml"
    path.write_text('[[question]]\nroute = "jobmatch"\nquestion = "A job"\nask = "More"\n',
                    encoding="utf-8")
    with pytest.raises(ValueError, match="ask"):
        load_questions(path)


def test_again_asks_only_the_matching_questions(tmp_path: Path) -> None:
    path = tmp_path / "saved.json"
    questions = [SavedQuestion(question=QUESTION), SavedQuestion(question="Who is Maaz?")]
    first = FakeChatModel(script=[FakeReply(text=json.dumps(ANSWER))] * 2)
    save_all(questions, path, "v1", fake_ask(first), pause_s=0)
    model = FakeChatModel(script=[FakeReply(text=json.dumps(ANSWER))])
    assert save_all(questions, path, "v1", fake_ask(model), again="telus", pause_s=0) == []
    assert model.calls == 1
    assert len(load_saved(path, "v1")) == 2


# ---- the committed files


CONTENT = BACKEND / "content"
QUESTIONS = load_questions(CONTENT / "saved_questions.toml")


def test_every_quick_question_and_the_sample_job_are_listed() -> None:
    """The page's own buttons must never cost an AI call."""
    site = (BACKEND.parent / "frontend" / "lib" / "site.ts").read_text(encoding="utf-8")
    sample = re.search(r"SAMPLE_JOB = `([^`]+)`", site)
    starters = re.search(r"STARTERS = \[(.*?)\];", site, re.DOTALL)
    assert sample and starters
    on_page = [sample[1], *re.findall(r'"([^"]+)"', starters[1])]
    assert len(on_page) >= 2
    listed = {question_key(t) for q in QUESTIONS for t in (q.question, *q.also)}
    assert [t for t in on_page if question_key(t) not in listed] == []


def test_no_saved_question_is_off_limits() -> None:
    texts = [t for q in QUESTIONS for t in (q.question, *q.also)]
    assert [t for t in texts if OffLimits(None).check(t) is not None] == []


def test_committed_answers_are_complete_current_and_supported() -> None:
    path = CONTENT / "saved_answers.json"
    need(path.is_file(), "content/saved_answers.json is missing; run: python -m app.save_answers")
    con = sqlite3.connect(f"file:{COMMITTED_INDEX.as_posix()}?mode=ro", uri=True)
    version = index_version(con)
    texts = {r[0]: f"{r[1]}\n{r[2]}" for r in
             con.execute("select id, section_path, text from chunks")}
    skills = load_names(con).skills
    con.close()
    data = SavedFile.model_validate_json(path.read_text(encoding="utf-8"))
    assert data.index_version == version, "outdated: run python -m app.save_answers"
    assert [SavedQuestion(question=a.question, also=a.also, route=a.route, ask=a.ask)
            for a in data.answers] == QUESTIONS, "run python -m app.save_answers"
    for a in data.answers:
        assert a.answer.status == "answered" and a.answer.claims, a.question
        assert (a.job_match is not None) == (a.route == "jobmatch"), a.question
        cited = {i for c in a.answer.claims for i in c.chunk_ids}
        assert cited and cited <= texts.keys(), a.question
        assert check_numbers(a.answer.claims, texts).dropped == [], a.question
        assert check_skills(a.answer.claims, skills).dropped == [], a.question
        for m in a.job_match.matches if a.job_match else []:
            assert check_skills(m.evidence, skills, m.requirement).dropped == [], m.requirement


def test_committed_answers_have_no_blocklisted_terms() -> None:
    path = CONTENT / "saved_answers.json"
    need(path.is_file(), "content/saved_answers.json is missing; run: python -m app.save_answers")
    need(has_real_blocklist(), "BLOCKLIST is not set; set it to run this check")
    hits = load_blocklist().matches(path.read_text(encoding="utf-8"))
    assert hits == [], f"blocklisted terms (by number) in the saved answers: {hits}"
