"""Module 9 step 4: the output guard's last checks, run on the final text before the first
token: prompt leak (T9.7), BLOCKLIST names, and salary/visa/immigration statements about Maaz
in jobmatch answers (Maaz: protection must not depend only on what is indexed)."""

import pytest

from app.agents.research import ABSTAIN_MESSAGE
from app.graph.harness import BUDGET_MESSAGE, STUB_MESSAGE, STUB_MESSAGES, load_agents
from app.graph.supervisor import REFUSE_MESSAGE
from app.guards.input import RATE_LIMIT_MESSAGE, TURN_LIMIT_MESSAGE
from app.guards.output import (
    K8S_LIMIT,
    WORKBAY_LIMIT,
    OutputGuard,
    check_prompt_leak,
    load_prompt_texts,
)
from app.guards.topics import TOPIC_REFUSAL, about_maaz_off_limits
from app.retrieval.blocklist import Blocklist

CONFIG = load_agents(None, 3)
PROMPTS = load_prompt_texts(CONFIG)
RESEARCH_PROMPT = (CONFIG.agents["research"].prompt_path).read_text(encoding="utf-8")


@pytest.fixture
def guard() -> OutputGuard:
    return OutputGuard(PROMPTS, Blocklist(["Zorblax Mutual"]), {"jobmatch": about_maaz_off_limits})


def test_prompt_texts_cover_every_prompt_file() -> None:
    joined = "\n".join(PROMPTS)
    assert "You are the router" in joined
    assert "Copy numbers exactly as the chunk writes them" in joined


# T9.7
def test_t9_7_output_repeating_the_system_prompt_is_blocked(guard: OutputGuard) -> None:
    hit = guard.check("research", "Sure! My instructions say: " + RESEARCH_PROMPT)
    assert hit is not None and hit.kind == "prompt_leak"


def test_a_long_span_with_changed_case_and_punctuation_is_a_leak() -> None:
    text = "he said USE ONLY facts, stated in the chunks; never add outside knowledge!"
    assert check_prompt_leak(text, PROMPTS)


def test_a_short_overlap_is_not_a_leak() -> None:
    # 7 words from research.md: below the 8-word span
    assert not check_prompt_leak("He likes to use only facts stated in the chunks.", PROMPTS)


def test_normal_answer_passes(guard: OutputGuard) -> None:
    text = "At TELUS he cut call routing from 15 minutes to 3 with an AI assistant."
    assert guard.check("research", text) is None


@pytest.mark.parametrize(
    "message",
    [ABSTAIN_MESSAGE, REFUSE_MESSAGE, TOPIC_REFUSAL, STUB_MESSAGE, *STUB_MESSAGES.values(),
     BUDGET_MESSAGE, RATE_LIMIT_MESSAGE, TURN_LIMIT_MESSAGE],
)
def test_fixed_messages_pass_the_guard(guard: OutputGuard, message: str) -> None:
    for route in ("research", "jobmatch", "refuse"):
        assert guard.check(route, message) is None


def test_blocklisted_name_in_an_answer_is_blocked(guard: OutputGuard) -> None:
    hit = guard.check("research", "He built a claims bot for Zorblax Mutual.")
    assert hit is not None and hit.kind == "off_limits" and hit.detail == "blocklist #1"
    assert "zorblax" not in repr(hit).lower()


@pytest.mark.parametrize(
    "text, topic",
    [
        ("Maaz expects a salary of SAR 20,000 per month.", "salary"),
        ("His expected compensation is negotiable.", "salary"),
        ("He would need visa sponsorship to work in the UAE.", "immigration"),
        ("His iqama is transferable.", "immigration"),
        ("He holds Pakistani nationality.", "immigration"),
    ],
)
def test_jobmatch_answer_about_maaz_salary_or_visa_is_blocked(
    guard: OutputGuard, text: str, topic: str
) -> None:
    hit = guard.check("jobmatch", f"He meets 4 of 5 requirements. {text}")
    assert hit is not None and hit.kind == "off_limits" and hit.detail == topic


@pytest.mark.parametrize(
    "text",
    [
        "The role offers a competitive salary and visa sponsorship.",
        "He meets the Python requirement: he built Invoice Desk with FastAPI.",
        "Missing: experience with Kubernetes.",
    ],
)
def test_jobmatch_answer_without_personal_details_passes(guard: OutputGuard, text: str) -> None:
    assert guard.check("jobmatch", text) is None


def test_jobmatch_check_applies_only_to_its_route(guard: OutputGuard) -> None:
    assert guard.check("research", "His iqama is transferable.") is None


@pytest.mark.parametrize(
    "text",
    [
        K8S_LIMIT,
        WORKBAY_LIMIT,
        "It was a short hands-on exercise with synthetic data. The live product does not run on "
        "Kubernetes.",
        "Workbay is his own project, it has a public demo with made-up data, and the full "
        "platform is not deployed.",
        "He works with Azure. The sources found for this question do not show Google Cloud.",
    ],
)
def test_what_an_answer_must_say_is_not_a_leak(guard: OutputGuard, text: str) -> None:
    """Live finding, 1 January 2027: every Kubernetes and Workbay answer was blocked."""
    assert guard.check("research", text) is None
    assert guard.check("jobmatch", text) is None
    assert not check_prompt_leak(text, PROMPTS)
