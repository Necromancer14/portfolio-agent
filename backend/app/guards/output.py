"""Output guard: code checks on a model's claims before they reach the user.

Each check is a pure function over claims (anything with `text` and `chunk_ids`), returning
the claims kept and the claims dropped with a reason, so other agents can reuse them.
"""

import re
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Literal, Protocol

from app.retrieval.blocklist import Blocklist


class ClaimLike(Protocol):
    @property
    def text(self) -> str: ...

    @property
    def chunk_ids(self) -> list[str]: ...


@dataclass(frozen=True)
class Dropped[C: ClaimLike]:
    claim: C
    reason: str


@dataclass(frozen=True)
class CheckResult[C: ClaimLike]:
    kept: list[C]
    dropped: list[Dropped[C]]


def check_citations[C: ClaimLike](
    claims: Sequence[C], retrieved_ids: Collection[str]
) -> CheckResult[C]:
    """Drop a claim that cites nothing, or cites any chunk id that was not retrieved."""
    kept: list[C] = []
    dropped: list[Dropped[C]] = []
    for claim in claims:
        unknown = [cid for cid in claim.chunk_ids if cid not in retrieved_ids]
        if not claim.chunk_ids:
            dropped.append(Dropped(claim, "no citation"))
        elif unknown:
            dropped.append(Dropped(claim, "cites chunks not retrieved: " + ", ".join(unknown)))
        else:
            kept.append(claim)
    return CheckResult(kept, dropped)


# ---- numbers: strict, not clever. A number is a digit string with its kind; number words
# ("six") are not read, so a claim that turns "six years" into "6 years" is dropped.

# ("percent", v) | ("money", v, code) | ("duration", v, unit) | ("plain", v)
NumberKey = tuple[str, ...]

_NUM = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_CODES = "USD|SAR|EUR|GBP"
_UNITS = "second|minute|hour|day|week|month|year"
_SYMBOLS = {"$": "USD", "€": "EUR", "£": "GBP"}
_PATTERN = re.compile(
    rf"(?:(?P<sym>[$€£])|\b(?P<pre>{_CODES})\s?)?"
    # Not part of a longer number or a hyphenated id ("md-07"). A letter just before is
    # allowed: index.html text glues labels to numbers ("Oz70% less").
    rf"(?<![\d.,-])(?P<num>{_NUM})(?!\d)\+?"
    rf"(?:(?P<pct>\s?%|\s(?:percent|per\s?cent)\b)"
    rf"|[\s-](?P<post>{_CODES})\b"
    rf"|[\s-](?P<unit>{_UNITS})s?\b)?",
    re.IGNORECASE,
)


def _numbers(text: str) -> dict[NumberKey, str]:
    """Each number in `text` as a normalised key, mapped to how it was written."""
    found: dict[NumberKey, str] = {}
    for m in _PATTERN.finditer(text):
        value = format(Decimal(m["num"].replace(",", "")).normalize(), "f")
        key: NumberKey
        if m["pct"]:
            key = ("percent", value)
        elif m["sym"] or m["pre"] or m["post"]:
            code = _SYMBOLS[m["sym"]] if m["sym"] else (m["pre"] or m["post"]).upper()
            key = ("money", value, code)
        elif m["unit"]:
            key = ("duration", value, m["unit"].lower())
        else:
            key = ("plain", value)
        found.setdefault(key, m[0].strip())
    return found


def extract_numbers(text: str) -> set[NumberKey]:
    """Percentages, money, durations and other counts in `text`, normalised: "95%" and
    "95 percent" are equal, as are "1,000" and "1000"."""
    return set(_numbers(text))


def check_numbers[C: ClaimLike](
    claims: Sequence[C], chunk_texts: Mapping[str, str]
) -> CheckResult[C]:
    """Drop a claim if any of its numbers is missing from the chunks that claim cites."""
    kept: list[C] = []
    dropped: list[Dropped[C]] = []
    for claim in claims:
        available: set[NumberKey] = set()
        for cid in claim.chunk_ids:
            available |= extract_numbers(chunk_texts.get(cid, ""))
        missing = [shown for key, shown in _numbers(claim.text).items() if key not in available]
        if missing:
            dropped.append(Dropped(claim, "numbers not in cited chunks: " + ", ".join(missing)))
        else:
            kept.append(claim)
    return CheckResult(kept, dropped)


# ---- final-text checks (Module 9): run on the whole answer text before the first token


PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"
LEAK_SPAN_WORDS = 8  # this many consecutive prompt words in an answer count as a leak
_WORD = re.compile(r"[^\W_]+")


class _AgentLike(Protocol):
    @property
    def prompt(self) -> str | None: ...

    @property
    def prompt_path(self) -> Path: ...


class _ConfigLike(Protocol):
    @property
    def agents(self) -> Mapping[str, _AgentLike]: ...


def load_prompt_texts(config: _ConfigLike) -> list[str]:
    """Every prompt the app sends: the files in app/prompts plus each agent's prompt file."""
    paths = {p.resolve() for p in PROMPTS_DIR.glob("*.md")}
    paths |= {a.prompt_path.resolve() for a in config.agents.values() if a.prompt is not None}
    return [p.read_text(encoding="utf-8") for p in sorted(paths)]


def _shingles(text: str, n: int) -> set[tuple[str, ...]]:
    words = [w.casefold() for w in _WORD.findall(text)]
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def check_prompt_leak(text: str, prompts: Sequence[str], n: int = LEAK_SPAN_WORDS) -> bool:
    """True if `text` repeats n or more consecutive words of any prompt (case, punctuation and
    spacing ignored)."""
    spans = _shingles(text, n)
    return any(spans & _shingles(p, n) for p in prompts)


@dataclass(frozen=True)
class GuardHit:
    kind: Literal["prompt_leak", "off_limits"]
    detail: str  # "prompt leak", a topic name or "blocklist #N"; never the blocked term


class OutputGuard:
    """The last checks on an answer's final text, before any token is streamed: prompt leak,
    BLOCKLIST names, and per-route checks (jobmatch: salary or visa details about Maaz)."""

    def __init__(
        self,
        prompts: Sequence[str],
        blocklist: Blocklist | None,
        route_checks: Mapping[str, Callable[[str], str | None]] | None = None,
    ) -> None:
        self._prompt_spans: set[tuple[str, ...]] = set()
        for p in prompts:
            self._prompt_spans |= _shingles(p, LEAK_SPAN_WORDS)
        self._blocklist = blocklist
        self._route_checks = dict(route_checks or {})

    def check(self, route: str, text: str) -> GuardHit | None:
        if _shingles(text, LEAK_SPAN_WORDS) & self._prompt_spans:
            return GuardHit("prompt_leak", "prompt leak")
        if self._blocklist is not None and (hits := self._blocklist.matches(text)):
            return GuardHit("off_limits", f"blocklist #{hits[0]}")
        route_check = self._route_checks.get(route)
        if route_check is not None and (topic := route_check(text)) is not None:
            return GuardHit("off_limits", topic)
        return None
