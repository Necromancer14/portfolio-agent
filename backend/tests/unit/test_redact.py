"""Module 9 step 3: the trace redactor, tested both ways (the Invoice Desk lesson): secrets and
emails are masked, and normal trace fields (rule names, routes, chunk ids) are left alone."""

from typing import Any

import pytest

from app.guards.redact import make_redactor
from app.retrieval.blocklist import Blocklist

# Fake keys, split so secret scanners do not flag the repo; the runtime values are key-shaped.
GEMINI_LIKE = "AIza" + "SyD4f8Gk2LmQ9xRt7VbN3cP0wZ1hJ6sK5eU"
SECRET_VALUE = "my-configured-secret-value-123"


@pytest.fixture
def redact() -> Any:
    return make_redactor(secrets=[SECRET_VALUE], blocklist=Blocklist(["Zorblax Mutual"]))


# T9.5
def test_t9_5_api_key_and_email_are_both_masked(redact: Any) -> None:
    trace = {
        "inputs": {"question": f"my key is {GEMINI_LIKE}, mail me at jane.doe+x@example.co.uk"},
        "outputs": {"messages": [{"content": f"key={GEMINI_LIKE}"}]},
    }
    out = redact(trace)
    text = str(out)
    assert GEMINI_LIKE not in text
    assert "jane.doe" not in text and "example.co.uk" not in text
    assert "[key]" in text and "[email]" in text


@pytest.mark.parametrize(
    "secret",
    [
        GEMINI_LIKE,
        "sk-" + "proj-Abc123Def456Ghi789Jkl012",
        "gsk_" + "8hF3kLm9Pq2Rs5Tv7Wx1Yz4Ab6Cd8Ef0",
        "lsv2_" + "pt_0123456789abcdef0123456789abcdef_0123456789",
        "ghp_" + "aBcDeFgHiJkLmNoPqRsTuVwXyZ0123456789",
        "github_pat_" + "11ABCDEFG0123456789_abcdefghijklmnopqrstuvwxyz",
        "Bearer " + "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjMifQ.s1gnatureXyz",
        "123456789:" + "AAH1bCdEfGhIjKlMnOpQrStUvWxYz012345",  # Telegram bot token shape
        "Xk9mQ2rT7vB4nL8pW3zH6jF1cD5gS0aYqE",  # generic: mixed case and digits, 32+
        SECRET_VALUE,  # an exact configured secret, whatever its shape
    ],
)
def test_key_shaped_strings_are_masked(redact: Any, secret: str) -> None:
    out = redact({"text": f"value: {secret} end"})["text"]
    assert secret not in out
    assert out.startswith("value: ") and out.endswith(" end")


def test_blocklisted_names_are_masked_by_number(redact: Any) -> None:
    assert redact({"q": "work for zorblax mutual"}) == {"q": "work for [term #1]"}


# T9.6
def test_t9_6_normal_trace_fields_are_not_masked(redact: Any) -> None:
    trace = {
        "name": "portfolio-agent",
        "route": "research",
        "route_by": "rule",
        "rules": ["jobmatch", "github", "invoice", "contact", "refuse"],
        "steps": ["route", "retrieve", "model", "check", "finish", "tools", "limit", "respond"],
        "chunk_ids": ["invoice-desk-readme-md-07", "portfolio-index-html-00", "extra-extra-md-00"],
        "session_id": "3f2b8c1e-9a4d-4e6f-b7c2-1d0e5f6a7b8c",
        "thread_id": "3f2b8c1e-9a4d-4e6f-b7c2-1d0e5f6a7b8c",
        "model": "gemini-2.5-flash-lite",
        "index_version": "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
        "commit": "23ddfd6",
        "url": "https://necromancer14.github.io/maazmahmoodfazal-portfolio/#contact",
        "scores": [{"fused": 0.0328, "cosine": 0.71}],
        "tokens_in": 1234,
        "status": "answered",
        "text": "At TELUS he cut call routing from 15 minutes to 3 with an AI assistant.",
        "ok": True,
        "none": None,
    }
    assert redact(trace) == trace


def test_redactor_handles_nested_lists_and_non_strings(redact: Any) -> None:
    trace = {"a": [[{"b": GEMINI_LIKE}], 3, 1.5, None, True]}
    out = redact(trace)
    assert out == {"a": [[{"b": "[key]"}], 3, 1.5, None, True]}
