"""Output guard: code checks on a model's claims before they reach the user.

Each check is a pure function over claims (anything with `text` and `chunk_ids`), returning
the claims kept and the claims dropped with a reason, so other agents can reuse them.
"""

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol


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
