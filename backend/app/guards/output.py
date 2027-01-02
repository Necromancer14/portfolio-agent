"""Output guard: code checks on a model's claims before they reach the user.

Each check is a pure function over claims (anything with `text` and `chunk_ids`), returning
the claims kept and the claims dropped with a reason, so other agents can reuse them.
"""

import re
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path
from typing import Literal, Protocol

from app.retrieval.blocklist import Blocklist
from app.retrieval.names import CONCEPTS, Skills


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


# ---- numbers: strict, not clever. A number is a digit string or a number word ("six",
# "twenty-five", "two hundred") with its kind, so "six years" and "6 years" are equal.

# ("percent", v) | ("money", v, code) | ("duration", v, unit) | ("plain", v)
NumberKey = tuple[str, ...]

_NUM = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_ONES = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: i * 10 for i, w in enumerate(
    "twenty thirty forty fifty sixty seventy eighty ninety".split(), start=2)}
_SCALES = {"hundred": 100, "thousand": 1000}
_WORDS = (
    rf"\b(?:(?:{'|'.join(_TENS)})(?:[\s-](?:{'|'.join(list(_ONES)[1:10])}))?"
    rf"|{'|'.join(sorted(_ONES, key=len, reverse=True))}|a(?=\s(?:hundred|thousand)\b))"
    rf"(?:\s(?:hundred|thousand))?\b"
)
_CODES = "USD|SAR|EUR|GBP"
_UNITS = "second|minute|hour|day|week|month|year"
_SYMBOLS = {"$": "USD", "€": "EUR", "£": "GBP"}
_PATTERN = re.compile(
    rf"(?:(?P<sym>[$€£])|\b(?P<pre>{_CODES})\s?)?"
    # Not part of a longer number or a hyphenated id ("md-07"). A letter just before is
    # allowed: index.html text glues labels to numbers ("Oz70% less").
    rf"(?<![\d.,-])(?P<num>(?:{_NUM})(?!\d)|{_WORDS})\+?"
    rf"(?:(?P<pct>\s?%|\s(?:percent|per\s?cent)\b)"
    rf"|[\s-](?P<post>{_CODES})\b"
    rf"|[\s-](?P<unit>{_UNITS})s?\b)?",
    re.IGNORECASE,
)


def _word_value(words: str) -> int:
    total = 0
    for word in re.split(r"[\s-]", words.lower()):
        if word in _SCALES:
            total *= _SCALES[word]
        else:
            total += 1 if word == "a" else _ONES.get(word, _TENS.get(word, 0))
    return total


def _counted(text: str, end: int) -> frozenset[str]:
    """The start of each word the number at `end` may count: "seven AI projects" -> ai, proje."""
    phrase = re.match(r"[^\W\d_]*(?:[\s-]+[^\W\d_]+){0,3}", text[end:])
    words = re.findall(r"[^\W\d_]+", phrase[0].lower()) if phrase else []
    return frozenset(w[:5] for w in words if w not in _SMALL_WORDS)


_SMALL_WORDS = {"a", "an", "and", "are", "at", "by", "for", "from", "in", "is", "of", "on", "or",
                "the", "to", "were", "with"}


@dataclass(frozen=True)
class _Number:
    key: NumberKey
    shown: str  # as written
    in_words: bool
    counted: frozenset[str]
    borrowed: bool = False  # its unit comes from the other end of a range


_IN_NAME = re.compile(r"\b[A-Z]+$")  # capitals right before a digit: part of a name
_RANGE = re.compile(r"\s+(?:to|from)\s+|[-\u2013]", re.IGNORECASE)  # "3 minutes from 15"
_CALENDAR_YEAR = re.compile(r"(?:19|20)\d\d")
_MONTH_YEAR = re.compile(  # "Feb 2020", "February, 2020"
    r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
    r"(?:uary|ruary|ch|il|e|y|ust|t|tember|ober|ember)?\.?,?\s+((?:19|20)\d\d)\b"
)


def _with_unit(number: _Number, other: _Number) -> _Number:
    kind, _, *unit = other.key
    return replace(number, key=(kind, number.key[1], *unit), borrowed=True)


def _numbers(text: str) -> list[_Number]:
    """The numbers in order. Both ends of a range get its unit: "15 minutes to 3" and
    "15 to 3 minutes" say the same."""
    found: list[_Number] = []
    last_end = 0
    for m in _PATTERN.finditer(text):
        in_words = not m["num"][0].isdigit()
        if m[0].isdigit() and _IN_NAME.search(text, 0, m.start()):
            continue  # BM25, K8s
        if m["num"].lower() == "one" and not (m["pct"] or m["unit"]):
            continue  # "one of", "one person": rarely a figure
        amount = _word_value(m["num"]) if in_words else Decimal(m["num"].replace(",", ""))
        value = format(Decimal(amount).normalize(), "f")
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
        number = _Number(key, m[0].strip(), in_words, _counted(text, m.end()))
        if found and _RANGE.fullmatch(text, last_end, m.start()):
            before = found[-1]
            if key[0] == "plain" and before.key[0] != "plain":
                if not _CALENDAR_YEAR.fullmatch(value):  # "6 years from 2020"
                    number = _with_unit(number, before)
            elif key[0] != "plain" and before.key[0] == "plain":
                found[-1] = _with_unit(before, number)
        last_end = m.end()
        found.append(number)
    return found


def extract_numbers(text: str) -> set[NumberKey]:
    """Percentages, money, durations and other counts in `text`, normalised: "95%" and
    "95 percent" are equal, as are "1,000" and "1000"."""
    return {n.key for n in _numbers(text)}


def _grounded(number: _Number, available: Sequence[_Number]) -> bool:
    """The cited chunks have this number. A count in words must also count the same thing:
    live, "seven projects" (the site says 30+) could lean on "Seven optional AI providers"."""
    same = [
        a for a in available
        if a.key == number.key
        # "from 15 to 3" leaves out a unit that the chunk writes once for both
        or (a.borrowed and number.key == ("plain", a.key[1]))
        # "from 84 percent to 45 out of 45": the unit was not for this number
        or (number.borrowed and a.key == ("plain", number.key[1]))
    ]
    if number.in_words and number.key[0] == "plain" and number.counted:
        return any(a.counted & number.counted for a in same)
    return bool(same)


def check_numbers[C: ClaimLike](
    claims: Sequence[C], chunk_texts: Mapping[str, str]
) -> CheckResult[C]:
    """Drop a claim if any of its numbers, or a month with its year, is missing from the chunks
    that claim cites."""
    kept: list[C] = []
    dropped: list[Dropped[C]] = []
    for claim in claims:
        available = [n for cid in claim.chunk_ids for n in _numbers(chunk_texts.get(cid, ""))]
        missing = [n.shown for n in _numbers(claim.text) if not _grounded(n, available)]
        cited = "\n".join(chunk_texts.get(cid, "") for cid in claim.chunk_ids)
        dates = _MONTH_YEAR.findall(cited)
        missing += [" ".join(d) for d in _MONTH_YEAR.findall(claim.text) if d not in dates]
        if missing:
            dropped.append(Dropped(claim, "numbers not in cited chunks: " + ", ".join(missing)))
        else:
            kept.append(claim)
    return CheckResult(kept, dropped)


# ---- limits set by Maaz (31 December 2026) on what may be said about some of his work


@dataclass(frozen=True)
class Limit:
    topic: re.Pattern[str]
    too_much: re.Pattern[str]  # what a claim on the topic may only deny
    sentence: str = ""  # added when an answer has the topic but not all of `stated`
    stated: tuple[re.Pattern[str], ...] = ()


def _re(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE)


KUBERNETES = _re(r"\b(?:kubernetes|k8s|aks|helm)\b")
WORKBAY = _re(r"\b(?:workbay|interview\s+kit)\b")
LIMIT_CHUNK = "extra-extra-md-00"  # the extra facts, where Maaz states these limits
K8S_LIMIT = (
    "Maaz used Kubernetes in a short exercise with synthetic data and one test run, never in "
    "production; "
    "the live product does not run on Kubernetes."
)
WORKBAY_LIMIT = (
    "Workbay is Maaz's own project: it has a public demo with made-up data, "
    "but the full platform is not deployed."
)
_WORKBAY_STATED = (
    WORKBAY, _re(r"\bown\b"), _re(r"\bdemo\b"),
    _re(r"(?:\b(?:not|never)|n['\u2019]t)\b[^.;]*\bdeployed\b|\bundeployed\b"),
)
LIMITS = (
    Limit(
        KUBERNETES,
        _re(r"\bproduction\b|(?<!test )\b(?:runs?|ran|running|hosted|live)\s+on\s+"
            r"(?:[\w-]+\s+){0,3}?(?:kubernetes|k8s|aks|clusters?)\b|\bzero[\s-]downtime\b"
            r"|\bhigh(?:ly)?[\s-]availab|\bingress\b|\breal\s+customers?\b"),
        sentence=K8S_LIMIT,
        stated=(_re(r"\bexercise\b"),
                _re(r"(?:\b(?:not|never)|n['\u2019]t)\b[^.;]*\b(?:kubernetes|aks|production)\b")),
    ),
    Limit(
        WORKBAY,
        _re(r"\bproduction\b|\bcustomers?\b|\busers?\b|\b(?:is|went)\s+live\b|github\.com/\S*workbay"),
        sentence=WORKBAY_LIMIT,
        stated=_WORKBAY_STATED,
    ),
    Limit(_re(r"\binterview\s+kit\b"),
          _re(r"\b(?:scor|rank|recommend|block|prevent)(?:e?s|ed|ing)?\b")),
    # approval rules of Workbay, often told without its name
    Limit(_re(r"\bsegregation\s+of\s+duties\b|\btwo\s+(?:different\s+)?people\b"), _re(r"(?!)"),
          sentence=WORKBAY_LIMIT, stated=_WORKBAY_STATED),
    # a made-up figure from the Workbay demo video: "321 invoices arrive and 4 need a person"
    Limit(_re(r"\binvoices?\b"), _re(r"\b321\b")),
    Limit(_re(r"\bdatabase\b"),
          _re(r"\b(?:database|it)\b(?:(?!\b(?:runtime|not|cannot|never)\b|n['\u2019]t)[^.;])*"
              r"\bre-?(?:runs?|checks?)\b[^.;]*\brules\b")),
    # the runtime does re-run them: twice the model said that it enforces them "rather than
    # re-running them"
    Limit(_re(r"\bruntime\b"),
          _re(r"\b(?:rather than|instead of|without)\s+re-?(?:running|checking)\b")),
)
# A denial counts for its own clause: "has no production use, and he runs it in production" says
# both. Commas and "and" inside a list do not start a clause: "never scores, ranks or blocks".
_CLAUSES = _re(
    r"[.;:]\s|\b(?:but|however|although|though|yet)\b"
    r"|(?:,\s+(?:and\s+)?|\band\s+)(?=(?:now|he|it|its|maaz|the|his|this|which|who|is|was|are|were"
    r"|runs|ran|has|have|had|uses|used|built|works|serves|blocks|prevents|deployed)\b)"
)
_DENIED_BEFORE = _re(
    r"\b(?:not(?!\s+(?:only|just)\b)|never|no|without|lacks?|lacking|gaps?|missing|absent|nor"
    r"|rather\s+than|instead\s+of)\b|n['\u2019]t\b"
)
# "production Kubernetes is a gap", "production use is not shown"
_DENIED_AFTER = _re(
    r"\b(?:is|are|was|were|has|have|does|do|remains?)(?:\s+\w+){0,2}?\s+"
    r"(?:not(?!\s+(?:only|just)\b)|never|missing|absent|gaps?)\b|n['\u2019]t\b"
)


def _says_too_much(limit: Limit, text: str) -> bool:
    """`text` states, and does not deny, something the limit rules out."""
    return any(
        not _DENIED_BEFORE.search(clause[: m.start()])
        and not _DENIED_AFTER.search(clause[m.end() :])
        for clause in _CLAUSES.split(text)
        for m in limit.too_much.finditer(clause)
    )


_GOES_ON = re.compile(r"(?:It|Its|This|The platform)\b")  # still about the claim before


def check_limits[C: ClaimLike](claims: Sequence[C]) -> CheckResult[C]:
    """Drop a claim that says more than Maaz allows about a topic in LIMITS."""
    kept: list[C] = []
    dropped: list[Dropped[C]] = []
    about = ""
    for claim in claims:
        about = f"{about} {claim.text}" if _GOES_ON.match(claim.text) else claim.text
        over = any(
            limit.topic.search(about) and _says_too_much(limit, claim.text) for limit in LIMITS
        )
        if over:
            dropped.append(Dropped(claim, "says more than Maaz's limit on this topic"))
        else:
            kept.append(claim)
    return CheckResult(kept, dropped)


_PRODUCTION = _re(r"\bproduction\b")
_NO_PRODUCTION = _re(r"(?:\b(?:not|never|no)|n['\u2019]t)\b[^.;]*\bproduction\b")


def missing_denial(question: str, text: str) -> list[str]:
    """The limit, when the question asks about Kubernetes in production and the answer never says
    no. Live, the fallback model only said that it was an exercise."""
    asked = KUBERNETES.search(question) and _PRODUCTION.search(question)
    return [K8S_LIMIT] if asked and text and not _NO_PRODUCTION.search(text) else []


def missing_limits(text: str, stated: str | None = None) -> list[str]:
    """The sentences to add to an answer that has a topic in `text` without stating its limit in
    `stated` (the same text when not given)."""
    stated = text if stated is None else stated
    return list(dict.fromkeys(
        limit.sentence for limit in LIMITS
        if limit.sentence and limit.topic.search(text)
        and not all(s.search(stated) for s in limit.stated)
    ))


# ---- skills and projects (Maaz, 1 January 2027): a claim links a skill to a project only when
# the content lists that skill for that project. Live, a job match said "Python is used in
# multiple projects such as Invoice Desk and the private Workbay platform"; Workbay is TypeScript.

_NEW_CLAUSE = _re(
    r"[.;]\s+|,?\s+(?:while|whereas|but)\s+|(?:,\s*)?\band\s+(?=(?:he|it|maaz|built|builds|uses"
    r"|used|wrote|created|designed|developed|implemented|runs|ran|has|is|was|holds|lists|knows)\b)"
)
_NEXT_ITEM = _re(r",?\s+and\s+|,\s+")  # "Python in Invoice Desk and TypeScript in Workbay"
_HIM = _re(r"\s*(?:he|maaz)\b")
_BACK = _re(r"\b(?:it|its|this|there|the\s+(?:platform|project|product|agent|code|backend))\b")
_PORTED = _re(r"\bported\b")  # "ported from his Python project to TypeScript" is true


def _skill_clauses(text: str, skills: Skills) -> list[str]:
    clauses: list[str] = []
    for part in _NEW_CLAUSE.split(text):
        start = 0
        for m in _NEXT_ITEM.finditer(part):
            rest = part[m.end() :]
            if any((s := p.match(rest)) and re.match(r"\s+(?:in|for)\s", rest[s.end() :])
                   for p in skills.patterns.values()):
                clauses.append(part[start : m.start()])
                start = m.end()
        clauses.append(part[start:])
    return clauses


def _wrong_links(text: str, skills: Skills, about: set[str]) -> tuple[list[str], set[str]]:
    """The "skill in project" pairs the content does not list, and the projects last named."""
    wrong: list[str] = []
    for clause in _skill_clauses(text, skills):
        named = skills.projects_in(clause)
        if named or (_HIM.match(clause) and not _BACK.search(clause)):
            about = named
        if _PORTED.search(clause):
            continue
        for skill in sorted(skills.skills_in(clause)):
            m = skills.patterns[skill].search(clause)
            if m and (_DENIED_BEFORE.search(clause[: m.start()])
                      or _DENIED_AFTER.search(clause[m.end() :])):
                continue
            wrong += [f"{skill} in {p}" for p in sorted(about)
                      if skill not in skills.uses.get(p, {})]
    return wrong, about


def check_skills[C: ClaimLike](
    claims: Sequence[C], skills: Skills, requirement: str = ""
) -> CheckResult[C]:
    """Drop a claim that links a skill to a project for which the content does not list it. With a
    job `requirement` that names skills he has, also drop one whose project shows none of them:
    a job that asks for Python must not get Workbay as proof."""
    asked = set(skills.known(requirement)) - CONCEPTS
    kept: list[C] = []
    dropped: list[Dropped[C]] = []
    about: set[str] = set()
    for claim in claims:
        wrong, about = _wrong_links(
            claim.text, skills, about if _GOES_ON.match(claim.text) else set()
        )
        if asked and not wrong:
            wrong = [f"{'/'.join(sorted(asked))} in {p}"
                     for p in sorted(skills.projects_in(claim.text))
                     if not asked & skills.uses.get(p, {}).keys()]
        if wrong:
            dropped.append(Dropped(claim, "not listed for that project: " + ", ".join(wrong)))
        else:
            kept.append(claim)
    return CheckResult(kept, dropped)


# "from November 2020 to February 2026", "since 2020": says how long, like a number of years
_SPAN = _re(r"\b(?:since|from|between)\s+(?:[a-z]{3,9}\.?,?\s+)?((?:19|20)\d\d)\b")
_AI_AGENTS = _re(r"\bagents?\b")
_SENTENCES = re.compile(r"(?<=[.!?])\s+|\n")


def check_years[C: ClaimLike](
    claims: Sequence[C], chunk_texts: Mapping[str, str], skills: Skills
) -> CheckResult[C]:
    """Drop a claim that joins a number of years to a skill or to AI agents in one clause, unless
    one sentence of its chunks joins both. Live, "six years of experience building AI agents on
    Azure" cited "For six years I have ... Today that means agents". The same for a skill and the
    dates of his jobs: "worked with UiPath and SQL from November 2020"."""
    def topics(text: str) -> set[str]:
        return skills.skills_in(text) | ({"AI agents"} if _AI_AGENTS.search(text) else set())

    kept: list[C] = []
    dropped: list[Dropped[C]] = []
    for claim in claims:
        sources = [s for cid in claim.chunk_ids
                   for s in _SENTENCES.split(chunk_texts.get(cid, ""))]
        wrong = [
            f"{n.shown} of {topic}"
            for clause in _NEW_CLAUSE.split(claim.text)
            for n in _numbers(clause) if n.key[-1] == "year"
            for topic in sorted(topics(clause))
            if not any(_grounded(n, _numbers(s)) and topic in topics(s) for s in sources)
        ]
        wrong += [
            f"{year} for {skill}"
            for clause in _NEW_CLAUSE.split(claim.text)
            for year in _SPAN.findall(clause)
            for skill in sorted(skills.skills_in(clause))
            if not any(year in s and skill in skills.skills_in(s) for s in sources)
        ]
        if wrong:
            dropped.append(Dropped(claim, "years not stated for it: " + ", ".join(wrong)))
        else:
            kept.append(claim)
    return CheckResult(kept, dropped)


# ---- wording: the sources are written by Maaz, so a copied sentence says "I wrote"

_ASIDE = _re(r"\s*\([^()]*\bchunks?\b[^()]*\)")  # "(dates stated in chunk)"
# "the years are not stated in this chunk": only the end goes
_IN_CHUNK = _re(
    r"(?<=ed|en|wn|nd)\s+(?:in|by)\s+(?:(?:this|the|these|that|any|its|cited)\s+)+chunks?\b"
)
# Live, "is he certified?" got "Maaz has not provided information ... in the available chunks",
# with his certificates in those chunks. A sentence that stops halfway says nothing either.
_NOT_AN_ANSWER = _re(
    r"\b(?:available|provided|retrieved)\s+chunks?\b"
    r"|\b(?:not\s+provided?|no|lacks?)\s+(?:any\s+)?information\b|[-\u2013(,]\s*\.?\s*$"
    r"|\b\d+/\d+(?:\.\d+)?\s?%"  # "6/13%", garbled from "6/45 (13%)"
)


def check_wording[C: ClaimLike](claims: Sequence[C]) -> CheckResult[C]:
    """Drop a claim about the chunks themselves, and one that is cut off."""
    bad = [bool(_NOT_AN_ANSWER.search(_ASIDE.sub("", c.text))) for c in claims]
    return CheckResult(
        [c for c, b in zip(claims, bad, strict=True) if not b],
        [Dropped(c, "not an answer") for c, b in zip(claims, bad, strict=True) if b],
    )


_QUOTED = re.compile(r"(\"[^\"]*\"|\u201c[^\u201d]*\u201d)")
_FIRST_PERSON = re.compile(
    r"\b(?:I(?P<short>['\u2019](?:m|ve|d|ll))\b"
    r"|I\s+(?P<adverb>(?:also|always|first|never|now|often|still|then|usually)\s+)?"
    r"(?P<verb>[a-z]+)\b(?!['\u2019])"
    r"|(?P<other>[Mm]y|me|[Mm]yself)\b)"
)
_SHORT = {"m": "is", "ve": "has", "d": "would", "ll": "will"}
_OTHER = {"my": "his", "me": "him", "myself": "himself"}
# Verbs that keep their form after "he": past forms not ending in "ed", and modals.
_SAME_FORM = set(
    "was had did made built wrote ran led took kept found chose gave got went saw began left "
    "won held taught brought spent met put set cut can could will would may might must should"
    .split()
)
_CHANGED = {"am": "is", "have": "has", "do": "does", "go": "goes"}


def _he_form(verb: str) -> str:
    if verb in _CHANGED:
        return _CHANGED[verb]
    if verb in _SAME_FORM or (verb.endswith("ed") and verb != "need"):
        return verb
    if re.search(r"(?:s|sh|ch|x|z)$", verb):
        return verb + "es"
    if re.search(r"[^aeiou]y$", verb):
        return verb[:-1] + "ies"
    return verb + "s"


def third_person(text: str) -> str:
    """"I wrote" -> "Maaz wrote", "my own" -> "his own". Quoted words stay as they are, and a
    remark about "the chunk" goes."""
    text = _IN_CHUNK.sub("", _ASIDE.sub("", text))
    named = "maaz" in text.lower()

    def swap(m: re.Match[str]) -> str:
        nonlocal named
        if m["other"]:
            word = _OTHER[m["other"].lower()]
            return word.capitalize() if m["other"][0].isupper() else word
        start = m.start() == 0 or m.string[: m.start()].rstrip().endswith((".", "!", "?"))
        who = ("He" if start else "he") if named else "Maaz"
        named = True
        if m["short"]:
            return f"{who} {_SHORT[m['short'][1:]]}"
        return f"{who} {m['adverb'] or ''}{_he_form(m['verb'])}"

    parts = _QUOTED.split(text)
    return "".join(p if i % 2 else _FIRST_PERSON.sub(swap, p) for i, p in enumerate(parts))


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


_PUBLIC = re.compile(rf"{KUBERNETES.pattern}|{WORKBAY.pattern}", re.IGNORECASE)


def _prompt_shingles(prompt: str, n: int = LEAK_SPAN_WORDS) -> set[tuple[str, ...]]:
    """The word spans of a prompt that no answer may repeat. Its lines about Kubernetes and Workbay
    are left out: they hold Maaz's own public wording, which the answers must give. Live, every
    answer with "the live product does not run on Kubernetes" was blocked as a leak."""
    return _shingles("\n".join(ln for ln in prompt.split("\n") if not _PUBLIC.search(ln)), n)


def check_prompt_leak(text: str, prompts: Sequence[str], n: int = LEAK_SPAN_WORDS) -> bool:
    """True if `text` repeats n or more consecutive words of any prompt (case, punctuation and
    spacing ignored)."""
    spans = _shingles(text, n)
    return any(spans & _prompt_shingles(p, n) for p in prompts)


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
            self._prompt_spans |= _prompt_shingles(p)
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
