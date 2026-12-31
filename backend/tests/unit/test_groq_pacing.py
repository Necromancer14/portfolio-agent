"""The eval-only Groq switch and its pacing (fake clock and models, no network)."""

import pytest
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import load_settings
from app.graph.supervisor import RouteChoice
from tests.conftest import FORCE_GROQ_OPTION
from tests.eval.groq_pacing import PacedModel, Pacer, eval_chat_model
from tests.fakes import FakeChatModel, FakeReply


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def pacer(clock: Clock) -> Pacer:
    return Pacer(clock=lambda: clock.now, sleep=clock.sleep)


def test_calls_that_fit_do_not_wait_and_the_next_waits_a_minute() -> None:
    clock = Clock()
    p = pacer(clock)
    p.wait(4000)
    p.wait(4000)
    assert clock.now == 0
    p.wait(100)
    assert 60 <= clock.now < 61


def test_request_limit_and_oversized_calls() -> None:
    clock = Clock()
    p = pacer(clock)
    for _ in range(10):
        p.wait(1)
    assert clock.now == 0
    p.wait(1)  # the 11th request in a minute
    assert clock.now >= 60
    p.wait(99_999)  # more than the limit: waits for an empty minute, then goes
    assert clock.now >= 120


def test_paced_model_counts_the_prompt_and_the_output_cap() -> None:
    clock = Clock()
    fake = FakeChatModel(script=[FakeReply(text='{"route": "research"}')] * 2)
    model = PacedModel(fake, 4096, pacer(clock)).with_structured_output(RouteChoice)
    for _ in range(2):
        assert model.invoke([HumanMessage("hi")]) == RouteChoice(route="research")
    assert clock.now >= 60  # two reserved caps do not fit in one minute


def test_evals_use_gemini_alone_unless_groq_is_forced(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    assert request.config.getoption(FORCE_GROQ_OPTION) is False
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        eval_chat_model(load_settings(), force_groq=True)(64, 10)
    monkeypatch.setenv("GROQ_API_KEY", "groq-test-key")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
    assert isinstance(eval_chat_model(load_settings(), False)(64, 10), ChatGoogleGenerativeAI)
    assert isinstance(eval_chat_model(load_settings(), True)(64, 10), PacedModel)
