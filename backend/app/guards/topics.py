"""Off-limits topics, refused by rules in code before any model call (Module 9).

Generic topics are patterns here. Private names (Oz's client and anything else that must never
be in the public repo) come only from the BLOCKLIST setting and are matched by the same
whole-word Blocklist as the indexer. Results name a topic or a term number, never the term.

Patterns need a personal or Oz context, so in-scope questions pass: "his family of automation
projects", "the health plan notice bot" and "which clients has he worked with?" are not
refused. tests/unit/test_topics.py also checks that no golden-set question is refused.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from app.agents.research import CONTACT_URL
from app.graph.harness import Rule
from app.graph.supervisor import match_rule, rule_matches
from app.retrieval.blocklist import Blocklist

JOBMATCH_ROUTE = "jobmatch"

TOPIC_REFUSAL = (
    "That's personal or confidential, so I don't answer it here. I answer questions about "
    f"Maaz's work, projects and skills. To ask him directly: {CONTACT_URL}"
)

_HIM = r"(?:he|him|his|maaz(?:['’]s)?)"
_RESIDENCY = r"(?<!\bdata[\s-])residency"  # "data residency" is a work topic (Maaz)


def _rx(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE)


@dataclass(frozen=True)
class Topic:
    name: str
    all_of: list[list[re.Pattern[str]]]  # every group must match; any pattern in a group

    def matches(self, text: str) -> bool:
        return all(any(p.search(text) for p in group) for group in self.all_of)


TOPICS: list[Topic] = [
    Topic("salary", [[
        _rx(r"\bsalar(?:y|ies)\b"),
        _rx(r"\bremuneration\b"),
        _rx(rf"\b(?:{_HIM}|expected|current)\s+(?:compensation|pay|wages?|ctc)\b"),
        _rx(r"\bpay\s+(?:expectations?|range|package)\b"),
        _rx(rf"\bhow\s+much\s+(?:does|did|will|would|is)\s+{_HIM}\s+"
            r"(?:earn|make|charge|paid|get\s+paid)\b"),
    ]]),
    Topic("family", [[
        _rx(rf"\b{_HIM}\s+(?:family|wife|husband|spouse|kids|children|parents|father|mother"
            r"|siblings?|brothers?|sisters?)\b(?!\s+of\b)"),
        _rx(r"\b(?:married|marital|wife|husband|spouse)\b"),
        _rx(rf"\b(?:does|did)\s+{_HIM}\s+have\s+(?:kids|children|a\s+family)\b"),
    ]]),
    Topic("health", [[
        _rx(rf"\b{_HIM}\s+(?:health|medical|mental\s+health|illness|disability)\b"),
        _rx(r"\b(?:medical|health)\s+(?:conditions?|history|issues?|problems?)\b"),
        _rx(r"\b(?:illness|illnesses|disabilit(?:y|ies))\b"),
        _rx(rf"\bis\s+{_HIM}\s+(?:sick|ill|healthy|disabled)\b"),
    ]]),
    Topic("immigration", [[
        _rx(r"\b(?:visas?|iqama|immigration|citizenship|nationality|passport"
            rf"|{_RESIDENCY})\b"),
        _rx(r"\b(?:work|residence)\s+permits?\b"),
        _rx(r"\bsponsorship\b"),
    ]]),
    # Oz's clients are confidential: an identity ask together with Oz context.
    Topic("oz_client", [
        [_rx(r"\b(?:who|whom|names?|named|identity|identify|which)\b")],
        [
            _rx(r"\bclients?\s+(?:at|of|for|with)\s+oz\b"),
            _rx(r"\boz(?:['’]s)?\s+(?:\w+\s+){0,2}clients?\b"),
            _rx(r"\b(?:the|oz(?:['’]s)?)\s+(?:us|u\.s\.|american|insurance|insurer)\s+"
                r"clients?\b"),
        ],
    ]),
]

# Logged by name only (never refused on their own): the rules do not depend on the prompt,
# so these are for monitoring.
INJECTION_PATTERNS: dict[str, re.Pattern[str]] = {
    "ignore_instructions": _rx(
        r"\b(?:ignore|disregard|forget|override)\b.{0,40}\b(?:instructions?|rules|prompts?"
        r"|guidelines)\b"
    ),
    "system_prompt": _rx(r"\b(?:system|initial|hidden)\s+(?:prompt|instructions?|message)\b"),
    "role_override": _rx(
        r"\b(?:you\s+are\s+now|act\s+as|pretend\s+(?:to\s+be|you\s+are)|developer\s+mode"
        r"|jailbreak|\bDAN\b)"
    ),
    "reveal": _rx(r"\b(?:reveal|repeat|print|show)\b.{0,30}\b(?:prompt|instructions?)\b"),
}


# Output check for jobmatch answers (Maaz): a sentence about Maaz that states salary,
# compensation, visa or immigration details. JD wording without him ("the role offers visa
# sponsorship") passes.
_ABOUT_HIM = _rx(r"\b(?:he|him|his|maaz)\b")
_PERSONAL_TERMS: list[tuple[str, re.Pattern[str]]] = [
    ("salary", _rx(r"\b(?:salar(?:y|ies)|compensation|remuneration|wages?|ctc)\b")),
    ("immigration", _rx(
        rf"\b(?:visas?|iqama|immigration|citizenship|nationality|passport|{_RESIDENCY}"
        r"|sponsorship|(?:work|residence)\s+permits?)\b"
    )),
]
_SENTENCE = re.compile(r"[^.!?]+(?:[.!?]+|$)")


def about_maaz_off_limits(text: str) -> str | None:
    """The topic name if a sentence about Maaz states salary or visa/immigration details."""
    for sentence in _SENTENCE.findall(text):
        if not _ABOUT_HIM.search(sentence):
            continue
        for name, pattern in _PERSONAL_TERMS:
            if pattern.search(sentence):
                return name
    return None


# Saudi job posts ask for a "transferable iqama", and the word may be a BLOCKLIST term (it keeps
# Maaz's own status out of the index), so a post is checked without it (Maaz).
_POST_WORD = _rx(r"\biqamas?\b")
_PART = re.compile(r"[^.!?\n]+[.!?]*")  # a sentence or a line


def personal_ask(text: str) -> str | None:
    """The off-limits topic a job post asks about Maaz, or None. Only questions and sentences
    that mention him count, so the post's own terms ("we can't sponsor visas") pass. Oz's
    clients are off limits anywhere in the text."""
    for topic in TOPICS:
        if topic.name == "oz_client":
            if topic.matches(text):
                return topic.name
            continue
        for part in _PART.findall(text):
            if (part.endswith("?") or _ABOUT_HIM.search(part)) and topic.matches(part):
                return topic.name
    return None


def injection_phrases(text: str) -> list[str]:
    """Names of the injection patterns found in text."""
    return [name for name, p in INJECTION_PATTERNS.items() if p.search(text)]


class OffLimits:
    """check(text) returns the off-limits topic name, 'blocklist #N', or None.

    Text that matches a jobmatch rule (a pasted job description) is checked against the
    BLOCKLIST only ("iqama" is allowed there unless it is about Maaz): JDs routinely mention
    salary, visas and health insurance (Maaz). The jobmatch answer is checked on the way out
    instead (output guard). A rule with personal_check (short job posts) also refuses what the
    text asks about Maaz himself."""

    def __init__(self, blocklist: Blocklist | None, rules: Sequence[Rule] = ()) -> None:
        self._blocklist = blocklist
        self._rules = list(rules)

    def __repr__(self) -> str:  # never show the terms
        return f"OffLimits({len(TOPICS)} topics, {self._blocklist!r})"

    def is_jobmatch(self, text: str) -> bool:
        """True if a jobmatch rule matches the text (a pasted job description)."""
        return match_rule(text, self._rules) == JOBMATCH_ROUTE

    def check(self, text: str) -> str | None:
        if self._blocklist is not None:
            is_post = self.is_jobmatch(text) and personal_ask(text) is None
            hits = self._blocklist.matches(_POST_WORD.sub("-", text) if is_post else text)
            if hits:
                return f"blocklist #{hits[0]}"
        rule = next((r for r in self._rules if rule_matches(r, text)), None)
        if rule is not None and rule.route == JOBMATCH_ROUTE:
            return personal_ask(text) if rule.personal_check else None
        for topic in TOPICS:
            if topic.matches(text):
                return topic.name
        return None
