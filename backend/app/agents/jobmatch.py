"""Job description match (Module 4): extract requirements (call 1), retrieve per requirement
(code), judge (call 2), then check every verdict in code. At most two model calls per run."""

import calendar
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, Field, field_validator

from app.agents.research import (
    Answer,
    Claim,
    GroqInput,
    RetrieverLike,
    TraceEvent,
    answered_by,
    format_chunks,
    read_groq_input,
    with_limits,
)
from app.budget import BudgetLike
from app.guards.output import (
    KUBERNETES,
    WORKBAY,
    CheckResult,
    Dropped,
    check_citations,
    check_limits,
    check_numbers,
    check_skills,
    check_years,
    extract_numbers,
    missing_limits,
    third_person,
)
from app.retrieval.chunk import Chunk
from app.retrieval.fuse import Retrieval
from app.retrieval.names import WORKBAY as WORKBAY_PROJECT
from app.retrieval.names import Skills

MAX_JD_WORDS = 2000
MAX_REQUIREMENTS = 12
CHUNKS_PER_REQUIREMENT = 2
# "4+ years of X" also needs the dated roles, which its own search often ranks too low.
HISTORY_QUERY = "Work history: job titles, companies and dates of each role"
# Searched once per agent and offered for every requirement: its own search can miss
# the certificate, the spoken language or the known gap that decides it.
PROFILE_QUERIES = (
    "Skills, tools, programming languages, certifications, education and languages spoken",
    "Known gaps: what Maaz has not built, shipped or worked on",
)
# Groq's free plan: one minute holds 8,000 tokens, and a request seems to count its input plus
# its output cap. The extraction call is in the same minute as the judge call.
GROQ_TOKENS_PER_MIN = 8000
GROQ_REQUEST_TOKENS = 150  # the schema and message wrapping, measured at about 131
# Judge output measured on gpt-oss-120b: 194 to 213 tokens per requirement, reasoning included
# (1,918 for nine). The roomy cap is used when it fits, never less than the small one.
GROQ_ROOMY_CAP = (800, 200)  # base, per requirement
GROQ_SMALL_CAP = (600, 170)
PROMPTS = Path(__file__).resolve().parents[1] / "prompts"
EXTRACT_PROMPT_FILE = PROMPTS / "jobmatch_extract.md"
JUDGE_PROMPT_FILE = PROMPTS / "jobmatch_judge.md"

NO_REQUIREMENTS_MESSAGE = (
    "I could not find any requirements in that text. Please paste the full job description, "
    "including its requirements or responsibilities."
)
VERDICT_LABEL = {"strong": "Strong match", "partial": "Partial match", "gap": "Gap"}
# Never judged: the content leaves out Maaz's own status, so a "Gap" here would be wrong.
_NOT_JUDGED = re.compile(r"\biqamas?\b", re.IGNORECASE)
# "Send your CV and your GitHub" is how to apply, not something to match.
_APPLY_STEP = re.compile(
    r"^(?:please\s+)?(?:send|submit|attach|e-?mail|share|include|provide|upload|apply)\b.*"
    r"\b(?:cv|résumé|cover\s+letter|your\s+(?:\w+\s+)?(?:resume|github|portfolio|linkedin"
    r"|application))\b",
    re.IGNORECASE,
)
_YEARS = re.compile(r"\byears?\b", re.IGNORECASE)
# The site lists what he "would add at larger scale" next to what he does. The judge once reported
# such a plan as experience, so it never sees these lists. The list ends at "Applied in:"; a chunk
# can also start in the middle of one, without its heading.
_PLANS_START, _PLANS_END = "At larger scale, I would add", "Applied in:"
# Where a claim can be cut so that the part before an unsupported number still stands.
_CLAUSE = re.compile(
    r"\s*(?:,(?!\d)|[;(\u2013\u2014]|\b(?:but|though|although|which|while|totall?ing)\b)"
)
_OPENS_CLAUSE = re.compile(r"(?:while|though|although)\b", re.IGNORECASE)
# A name in a requirement: UiPath, LangGraph, SQL, AWS (a capital after the first letter).
_NAME = re.compile(r"\b[A-Za-z]+[A-Z][A-Za-z]*\b")
# The tools among them (UiPath, REFramework), without plurals such as LLMs.
_TOOL = re.compile(r"[A-Za-z]*[A-Z][a-z]{2,}")
_FIELDS = frozenset({"AI", "IT", "ML", "RPA", "LLM", "LLMs"})  # not tools: job titles show them
_TRAINING = re.compile(r"\b(?:fine-?\s?tun|train)", re.IGNORECASE)  # using a model is not this
# Asks for more than a listed skill shows, or names a known gap (voice, PII masking, ML). Plain
# "Experience with RAG" does not.
_PLAIN_EXPERIENCE = re.compile(r"^experience\s+with\b", re.IGNORECASE)
_MORE_THAN_LISTED = re.compile(
    r"\b(?:years?|production|experienced?|expert(?:ise)?|advanced|senior|lead(?:ing)?|fluent|native"
    r"|voice|speech|pii|mask(?:ing)?|machine\s+learning|ml)\b",
    re.IGNORECASE,
)
# A row of the work history: "| Nov 2020 to Nov 2022 | RPA Developer |"
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_DATE = rf"(?:{'|'.join(_MONTHS)}) \d{{4}}"
_ROLE_ROW = re.compile(rf"\| ({_DATE}) to ({_DATE}) \| ([^|]+) \|")
_AUTOMATION = re.compile(r"\b(?:rpa|automation)\b", re.IGNORECASE)
# The only words a requirement for years in automation may have; the second set only next to "or".
_YEARS_WORDS = frozenset(
    "at least minimum min of a the in with and to years year s yrs experience professional "
    "relevant proven hands on work working rpa robotic process business workflow automation "
    "automations development".split()
)
_OTHER_FIELDS = frozenset("software engineering it ai technology consulting".split())
# True, but Maaz wants it said only when asked: his Python invoice agent was ported to TypeScript.
_PORT = re.compile(r"\bport(?:ed|ing)\b", re.IGNORECASE)
_PORT_ASKED = re.compile(r"\bport(?:ed|ing)?\b|\bmigrat|\btypescript\b", re.IGNORECASE)
# Python and words that ask for no more than the skill: his live product is written in it.
_PYTHON_WORDS = frozenset(
    "strong solid good excellent proven hands on proficiency proficient knowledge experience "
    "skill skills programming coding in with of the and a python".split()
)
_DENIAL = re.compile(r"\b(?:not|no|never|without|gaps?)\b", re.IGNORECASE)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
MIN_CLAIM_WORDS = 4
# Headings of the Workbay sections on the site and in the README; the text may not name it.
_WORKBAY_SECTION = re.compile(r"workbay|my own agent platform|private project", re.IGNORECASE)
_PRODUCTION = re.compile(r"\bproduction\b", re.IGNORECASE)
UNCHECKED_TEXT = "The cited source shows related work, but the details could not be confirmed."
GAP_TEXT = "No evidence found in the public content."


Verdict = Literal["strong", "partial", "gap"]


class RequirementMatch(BaseModel):
    requirement: str
    verdict: Verdict
    evidence: list[Claim]  # empty when verdict is "gap"


class JobMatch(BaseModel):
    role_title: str | None
    matches: list[RequirementMatch]  # at most MAX_REQUIREMENTS
    summary: str  # 2 sentences, no new facts


def _drop_default(schema: dict[str, Any]) -> None:
    schema.pop("default", None)


class Extraction(BaseModel):
    # no "default" in the JSON schema: Groq's strict mode does not document that keyword
    role_title: str | None = Field(default=None, json_schema_extra=_drop_default)
    requirements: list[str]

    @field_validator("requirements")
    @classmethod
    def _clean(cls, value: list[str]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for item in value:
            text = " ".join(item.split())
            if _NOT_JUDGED.search(text) or _APPLY_STEP.search(text):
                continue
            if text and text.casefold() not in seen:
                seen.add(text.casefold())
                out.append(text)
        return out[:MAX_REQUIREMENTS]


class Part(BaseModel):
    asked: str  # one thing the requirement asks for
    level: Literal["shown", "close", "missing"]


class JudgedMatch(BaseModel):
    """What the judge returns. Code turns the parts into the verdict, so the same findings
    always give the same verdict."""

    requirement: str
    evidence: list[Claim]
    parts: list[Part]


class Judgement(BaseModel):
    matches: list[JudgedMatch]
    summary: str


@dataclass
class JobMatchReply:
    result: JobMatch  # no matches when no requirements could be read
    answer: Answer  # every kept evidence claim: the citations come from here
    message: str  # the rendered text
    trace: list[TraceEvent] = field(default_factory=list)


def cut_words(text: str, limit: int = MAX_JD_WORDS) -> str:
    """The first `limit` words (whitespace-separated); shorter text is returned unchanged."""
    words = text.split()
    return text if len(words) <= limit else " ".join(words[:limit])


def without_plans(chunk: Chunk) -> Chunk:
    """The chunk without its "I would add" lists: plans are not evidence."""
    kept: list[str] = []
    in_plans = False
    in_section = False  # a heading or a list title was seen: the text is not a list's tail
    for line in chunk.text.split("\n"):
        if line.startswith(_PLANS_START):
            in_plans = in_section = True
        elif line.startswith((_PLANS_END, "#")):
            if line.startswith(_PLANS_END) and not in_section:
                kept.clear()
            in_plans, in_section = False, True
        elif line.startswith("Practices I follow"):
            in_section = True
        if not in_plans:
            kept.append(line)
    return replace(chunk, text="\n".join(kept))


def _known_sources(claims: Sequence[Claim], texts: dict[str, str]) -> list[Claim]:
    """Claims without the chunk ids we never sent, when they also cite one we did. The number
    and name checks then use the real sources only."""
    return [
        Claim(text=c.text, chunk_ids=known)
        if (known := [i for i in c.chunk_ids if i in texts]) else c
        for c in claims
    ]


def _has_word(text: str, word: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text, re.IGNORECASE) is not None


def check_names(claims: Sequence[Claim], req: str, texts: dict[str, str]) -> CheckResult[Claim]:
    """Drop a claim that uses a name from the requirement which none of its chunks mentions:
    live, "used UiPath from 2020 to 2026" cited a job history that never says UiPath."""
    names = sorted(set(_NAME.findall(req)))
    kept: list[Claim] = []
    dropped: list[Dropped[Claim]] = []
    for claim in claims:
        cited = "\n".join(texts.get(cid, "") for cid in claim.chunk_ids)
        missing = [n for n in names if _has_word(claim.text, n) and not _has_word(cited, n)]
        if missing:
            dropped.append(Dropped(claim, "names not in cited chunks: " + ", ".join(missing)))
        else:
            kept.append(claim)
    return CheckResult(kept, dropped)


def _with_named_source(claim: Claim, req: str, texts: dict[str, str]) -> Claim:
    """The claim, citing one more chunk we sent when that one has the name the cited ones lack:
    "lists RAG in his skills" cited only the project. Not with a number in the claim: "UiPath
    from 2020" needs the dates and the name in the same place."""
    if not check_names([claim], req, texts).dropped or extract_numbers(claim.text):
        return claim
    for cid in texts:
        more = Claim(text=claim.text, chunk_ids=[*claim.chunk_ids, cid])
        if check_names([more], req, texts).kept:
            return more
    return claim


def _named_source(req: str, ids: Sequence[str], texts: dict[str, str]) -> Claim | None:
    """A claim the code can make itself: a chunk found for the requirement names what it asks,
    in a line that does not say he has not done it."""
    for name in _NAME.findall(req):
        for cid in ids:
            lines = texts.get(cid, "").split("\n")
            if any(_has_word(ln, name) and not _DENIAL.search(ln) for ln in lines):
                return Claim(text=f"The cited source mentions {name}.", chunk_ids=[cid])
    return None


def _skill_source(req: str, skills: Skills) -> Claim | None:
    """A claim the code can make itself: a project that lists a skill the requirement names, or
    the skills list. Invoice Desk first, his live product; never Workbay."""
    for skill in skills.known(req):
        for project in sorted(skills.uses, key=lambda p: (p != "invoice desk", p)):
            if project != WORKBAY_PROJECT and (cid := skills.uses[project].get(skill)):
                name = project.upper() if project in ("ats", "idrf") else project.title()
                return Claim(text=f"Maaz used {skill} in {name}.", chunk_ids=[cid])
        if cid := skills.listed.get(skill):
            return Claim(text=f"Maaz lists {skill} among the tools he works with.",
                         chunk_ids=[cid])
    return None


def _python_proof(req: str, skills: Skills) -> Claim | None:
    """Invoice Desk, when the requirement asks for Python and nothing more. Live, the judge once
    called "Strong Python" partial, with only the skills list as evidence."""
    words = set(re.findall(r"[^\W_]+", req.casefold()))
    if "python" not in words or not words <= _PYTHON_WORDS:
        return None
    return _skill_source(req, skills) if "Python" in skills.uses.get("invoice desk", {}) else None


def _listed_skill(req: str, skills: Skills) -> Claim | None:
    """For a gap: the skills list, when it has a skill the requirement names and that is all the
    requirement asks."""
    asked = _PLAIN_EXPERIENCE.sub("", req)
    if any(p.search(asked) for p in (_MORE_THAN_LISTED, _TRAINING, KUBERNETES)):
        return None
    for skill in skills.known(req):
        if cid := skills.listed.get(skill):
            return Claim(text=f"Maaz lists {skill} among the tools he works with.",
                         chunk_ids=[cid])
    return None


def _years_not_stated(req: str, claims: Sequence[Claim], texts: dict[str, str]) -> bool:
    """The requirement asks for years with a tool ("4+ years of UiPath and SQL"), and no cited
    line gives years for each tool it names."""
    tools = set(_NAME.findall(req)) - _FIELDS
    if not _YEARS.search(req) or not tools:
        return False
    lines = [ln for c in claims for i in c.chunk_ids for ln in texts.get(i, "").split("\n")
             if _YEARS.search(ln)]
    return not all(any(_has_word(ln, t) for ln in lines) for t in tools)


def _automation_months(text: str) -> list[int]:
    """Every month, counted from year 0, that the work history gives to a role with RPA or
    automation in its title. A role "to present" is left out: its end is not stated."""
    months: set[int] = set()
    for first, last, role in _ROLE_ROW.findall(text):
        if _AUTOMATION.search(role):
            start, end = (int(d[-4:]) * 12 + _MONTHS.index(d[:3]) for d in (first, last))
            months.update(range(start, end))
    return sorted(months)


def _automation_years(req: str, texts: dict[str, str]) -> Claim | None:
    """The dated roles, when the requirement asks only for years in automation or RPA ("4+ years
    in software or automation") and the roles cover them. The judge sometimes called those years
    "not stated". A tool, a level or an industry in the requirement leaves it to the judge."""
    options = [set(re.findall(r"[^\W\d_]+", o)) for o in re.split(r"\bor\b|/", req.casefold())]
    numbers = [int(n) for n in re.findall(r"\d+", req)]
    if (
        not _YEARS.search(req) or not numbers
        or not any(o <= _YEARS_WORDS and o & {"automation", "rpa"} for o in options)
        or not all(o <= _YEARS_WORDS | _OTHER_FIELDS for o in options)
    ):
        return None
    for cid, text in texts.items():
        months = _automation_months(text)
        if months and len(months) >= max(numbers) * 12:
            first, end = (f"{calendar.month_name[m % 12 + 1]} {m // 12}"
                          for m in (months[0], months[-1] + 1))
            return Claim(text=f"Maaz held RPA and automation roles from {first} to {end}.",
                         chunk_ids=[cid])
    return None


def _supported_part(
    claim: Claim, req: str, texts: dict[str, str], skills: Skills
) -> Claim | None:
    """The longest start of a claim, cut at a clause, that passes the number and name checks."""
    if _OPENS_CLAUSE.match(claim.text):
        return None  # "While he used X" is not a sentence
    for m in reversed(list(_CLAUSE.finditer(claim.text))):
        text = claim.text[: m.start()].rstrip(" ,;")
        if len(text.split()) < MIN_CLAIM_WORDS:
            return None
        part = Claim(text=f"{text}.", chunk_ids=claim.chunk_ids)
        named = check_names(check_numbers([part], texts).kept, req, texts).kept
        timed = check_years(named, texts, skills).kept
        if check_limits(check_skills(timed, skills, req).kept).kept:
            return part
    return None


def verdict_for(parts: Sequence[Part]) -> Verdict:
    levels = {p.level for p in parts}
    if levels == {"shown"}:
        return "strong"
    return "gap" if levels <= {"missing"} else "partial"


def _basic_level(req: str, claims: Sequence[Claim], texts: dict[str, str]) -> bool:
    """A cited chunk rates something the requirement names as basic: "Arabic (basic, learning)"."""
    if _has_word(req, "basic") or _has_word(req, "or"):
        return False
    cited = "\n".join(texts.get(cid, "") for c in claims for cid in c.chunk_ids)
    return any(re.search(rf"\b{word}\s*\(basic\b", cited, re.IGNORECASE)
               for word in re.findall(r"[^\W\d_]+", req))


def _only_workbay(claims: Sequence[Claim], texts: dict[str, str]) -> bool:
    """All the evidence is Workbay: his own project, so never proof of production experience."""
    def section(cid: str) -> str:
        return texts.get(cid, "").split("\n", 1)[0]

    return all(
        WORKBAY.search(c.text) or all(_WORKBAY_SECTION.search(section(i)) for i in c.chunk_ids)
        for c in claims
    )


def _norm(text: str) -> str:
    return " ".join(text.casefold().split())


class TruncatedReply(RuntimeError):
    """The model ran into its output cap. LangChain can repair cut JSON so that it parses, so
    such a reply is never used; the visitor gets the model_unavailable error."""


def groq_tokens(text: str) -> int:
    """About how many tokens gpt-oss reads `text` as: 4.2 characters each in the measured judge
    calls. Other scripts, such as Arabic, count one per character to be safe."""
    plain = sum(ch.isascii() for ch in text)
    return round(plain / 4.2) + len(text) - plain


def judge_input(
    reqs: Sequence[str],
    found: dict[str, list[str]],
    shared: Sequence[str],
    chunks: dict[str, Chunk],
) -> str:
    """The judge's message with `chunks`. Only their ids are named."""
    lines = [f"{i}. {r} (chunks: {', '.join(c for c in found[r] if c in chunks)})"
             for i, r in enumerate(reqs, start=1)]
    human = (f"Chunks:\n\n{format_chunks(list(chunks.values()))}\n\n"
             f"Requirements ({len(lines)}, so return {len(lines)} matches):\n"
             + "\n".join(lines))
    if shared:
        human += f"\n\nChunks to check for every requirement: {', '.join(shared)}"
    return human


def fit_groq(
    reqs: Sequence[str],
    found: dict[str, list[str]],
    shared: Sequence[str],
    history: Sequence[str],
    chunks: dict[str, Chunk],
    used: int,
) -> tuple[dict[str, Chunk], int]:
    """The chunks to send to Groq and the output cap. Always kept: `shared`, `history` and the
    best chunk of each requirement, even when they are over the limit (Groq then decides). The
    others are added back by rank while they fit. `used`: this minute's other tokens."""
    keep = {*shared, *history, *(found[r][0] for r in reqs)}
    room = GROQ_TOKENS_PER_MIN - GROQ_REQUEST_TOKENS - used
    roomy, small = (base + each * len(reqs) for base, each in (GROQ_ROOMY_CAP, GROQ_SMALL_CAP))

    def picked(ids: set[str]) -> dict[str, Chunk]:
        return {cid: c for cid, c in chunks.items() if cid in ids}

    def size(ids: set[str]) -> int:
        return groq_tokens(judge_input(reqs, found, shared, picked(ids)))

    for rank in range(1, max(len(found[r]) for r in reqs)):
        for r in reqs:
            more = keep | set(found[r][rank:rank + 1])
            if more != keep and size(more) + roomy <= room:
                keep = more
    return picked(keep), max(small, min(roomy, room - size(keep)))


def render(result: JobMatch) -> str:
    lines: list[str] = []
    if result.role_title:
        lines += [f"Role: {result.role_title}", ""]
    for i, m in enumerate(result.matches, start=1):
        # The final full stop keeps the requirement its own sentence for the output guard, which
        # works per sentence: a JD line like "visa sponsorship" must not mix with the next line.
        lines.append(f"{i}. {m.requirement.rstrip('.')}: {VERDICT_LABEL[m.verdict]}.")
        lines += [f"   - {c.text}" for c in m.evidence] or [f"   - {GAP_TEXT}"]
    lines += ["", f"Summary: {result.summary}"]
    return "\n".join(lines)


def fallback_summary(matches: Sequence[RequirementMatch]) -> str:
    count = {v: sum(m.verdict == v for m in matches) for v in ("strong", "partial", "gap")}
    return (
        f"Requirements checked: {len(matches)}. Strong matches: {count['strong']}, "
        f"partial matches: {count['partial']}, gaps: {count['gap']}."
    )


class JobMatchAgent:
    def __init__(
        self,
        retriever: RetrieverLike,
        model: BaseChatModel,
        budget: BudgetLike | None = None,
        extract_system: str | None = None,
        judge_system: str | None = None,
        skills: Skills | None = None,
    ) -> None:
        self._skills = skills or Skills()
        self._retriever = retriever
        self._model = model
        self._budget = budget
        self._fixed: dict[str, list[Chunk]] = {}  # results of the queries that never change
        self._extract_system = extract_system or EXTRACT_PROMPT_FILE.read_text(encoding="utf-8")
        self._judge_system = judge_system or JUDGE_PROMPT_FILE.read_text(encoding="utf-8")

    def _fixed_search(self, query: str) -> list[Chunk]:
        """Same query and index, same result: only the first job description pays for it. A
        keyword-only result is a stopgap while embeddings are down, so it is not kept."""
        if query in self._fixed:
            return self._fixed[query]
        retrieval = self._retriever.retrieve(query)
        if not retrieval.keyword_only:
            self._fixed[query] = retrieval.chunks
        return retrieval.chunks

    def _structured[T: BaseModel](
        self, schema: type[T], system: str, human: HumanMessage, node: str,
        trace: list[TraceEvent],
    ) -> tuple[T | None, AIMessage | None]:
        """One structured model call: the parsed reply, None when it does not parse, and the raw
        one. Budget is checked before (BudgetExceeded: no call) and charged after. Raises
        TruncatedReply when the output was cut off."""
        if self._budget is not None:
            self._budget.check()
        structured = self._model.with_structured_output(
            schema, include_raw=True, method="json_schema"
        ).with_config(run_name="model")
        start = time.perf_counter()
        out = structured.invoke([SystemMessage(system), human])
        latency_ms = round((time.perf_counter() - start) * 1000)
        raw = out.get("raw") if isinstance(out, dict) else None
        raw = raw if isinstance(raw, AIMessage) else None
        usage = raw.usage_metadata if raw is not None else None
        tokens_in = usage["input_tokens"] if usage else 0
        tokens_out = usage["output_tokens"] if usage else 0
        if self._budget is not None:
            self._budget.record(tokens_in, tokens_out)
        trace.append(
            TraceEvent(
                "model",
                {"node": node, "tokens_in": tokens_in, "tokens_out": tokens_out,
                 "latency_ms": latency_ms, **answered_by(raw)},
            )
        )
        # Groq's and Gemini's names for it
        if raw and raw.response_metadata.get("finish_reason") in ("length", "MAX_TOKENS"):
            raise TruncatedReply(f"the {node} reply was cut off")
        parsed = out.get("parsed") if isinstance(out, dict) else None
        return parsed if isinstance(parsed, schema) else None, raw

    def run(self, jd: str) -> JobMatchReply:
        """Raises BudgetExceeded, before the call concerned, when today's budget is used up."""
        trace: list[TraceEvent] = []
        extracted, _ = self._structured(
            Extraction, self._extract_system,
            HumanMessage(f"Job description:\n\n{cut_words(jd)}"), "extract", trace,
        )
        if extracted is None or not extracted.requirements:
            empty = JobMatch(role_title=None, matches=[], summary="")
            return JobMatchReply(
                empty, Answer(status="abstained", claims=[], follow_ups=[]),
                NO_REQUIREMENTS_MESSAGE, trace,
            )
        reqs = extracted.requirements

        start = time.perf_counter()
        found: dict[str, list[Chunk]] = {}
        dated: list[str] = []  # the work history, when a requirement states years
        for req in reqs:
            retrieval: Retrieval = RunnableLambda(
                self._retriever.retrieve, name="retrieve"
            ).invoke(req)
            found[req] = retrieval.chunks[:CHUNKS_PER_REQUIREMENT]
            if found[req] and _YEARS.search(req):
                history = self._fixed_search(HISTORY_QUERY)[:CHUNKS_PER_REQUIREMENT]
                dated = [c.id for c in history[:1]]
                have = {c.id for c in found[req]}
                found[req] = found[req] + [c for c in history if c.id not in have]
        with_chunks = [r for r in reqs if found[r]]
        profile = [
            c for q in PROFILE_QUERIES for c in self._fixed_search(q)[:1]
        ] if with_chunks else []
        unique: dict[str, Chunk] = {}
        for chunks in [*found.values(), profile]:
            for c in chunks:
                unique.setdefault(c.id, without_plans(c))
        shared = list(dict.fromkeys(c.id for c in profile))
        trace.append(
            TraceEvent(
                "retrieve",
                {"chunk_ids": list(unique), "requirements": len(reqs),
                 "gaps": len(reqs) - len(with_chunks),
                 "best_cosine": 0.0, "ms": round((time.perf_counter() - start) * 1000)},
            )
        )

        judged: Judgement | None = None
        ids = {r: [c.id for c in found[r]] for r in reqs}
        if with_chunks:
            used = sum(e.data["tokens_in"] + e.data["tokens_out"]
                       for e in trace if e.kind == "model")
            fitted, cap = fit_groq(with_chunks, ids, shared, dated, unique,
                                   used + groq_tokens(self._judge_system))
            human = GroqInput(
                content=judge_input(with_chunks, ids, shared, unique),
                groq_text=judge_input(with_chunks, ids, shared, fitted),
                groq_max_tokens=cap,
            )
            judged, raw = self._structured(Judgement, self._judge_system, human, "judge", trace)
            if read_groq_input(raw):  # from here on, only what was sent can be cited
                unique = fitted

        matches, kept_claims, dropped, changed = self._verdicts(
            reqs, with_chunks, judged, unique,
            {r: [i for i in ids[r] if i in unique] + shared for r in reqs},
        )
        summary = fallback_summary(matches)
        # The judge wrote its summary for its own findings: not used when a check changed one.
        if judged is not None and not changed and judged.summary.strip() and kept_claims:
            cited = sorted({cid for c in kept_claims for cid in c.chunk_ids if cid in unique})
            texts = {i: f"{unique[i].section_path}\n{unique[i].text}" for i in cited}
            ok = check_numbers([Claim(text=judged.summary.strip(), chunk_ids=cited)], texts)
            if ok.kept:
                ok = check_years(ok.kept, texts, self._skills)
            if ok.kept:
                # by sentence: production work in one is not about Kubernetes in the next
                ok = check_limits([Claim(text=s, chunk_ids=cited)
                                   for s in _SENTENCE_END.split(judged.summary.strip())])
            if ok.kept and not ok.dropped:
                ok = check_skills(ok.kept, self._skills)
            if ok.kept and not ok.dropped:
                summary = third_person(judged.summary.strip())
            else:
                dropped.append({"text": judged.summary, "reason": ok.dropped[0].reason})
        shown = [t for m in matches for t in (m.requirement, *(c.text for c in m.evidence))]
        # a gap row has no evidence to say it
        summary = " ".join([summary, *missing_limits(" ".join([*shown, summary]))])
        trace.append(
            TraceEvent(
                "check",
                {"kept": [{"text": c.text, "chunk_ids": c.chunk_ids} for c in kept_claims],
                 "dropped": dropped, "ms": 0, "role_title": extracted.role_title},
            )
        )
        result = JobMatch(role_title=extracted.role_title, matches=matches, summary=summary)
        answer = Answer(status="answered", claims=kept_claims, follow_ups=[])
        return JobMatchReply(result, answer, render(result), trace)

    def _verdicts(
        self,
        reqs: list[str],
        sent: list[str],
        judged: Judgement | None,
        chunks: dict[str, Chunk],
        found: dict[str, list[str]],
    ) -> tuple[list[RequirementMatch], list[Claim], list[dict[str, object]], bool]:
        """One match per requirement, in order. A requirement that was not sent, that the judge
        skipped, or whose evidence cites nothing we sent is a gap. When the number and name
        checks drop all the evidence, the supported part of a claim is kept ("lists UiPath, but
        the 4+ years are not stated"), or a neutral claim, and the verdict is at most partial. A
        basic level is at most partial too. The last value says if a check changed a verdict."""
        theirs = judged.matches if judged is not None else []
        by_text = {_norm(m.requirement): m for m in theirs}
        by_position = dict(zip(sent, theirs, strict=False)) if len(theirs) == len(sent) else {}
        texts = {cid: f"{c.section_path}\n{c.text}" for cid, c in chunks.items()}
        matches: list[RequirementMatch] = []
        kept_all: list[Claim] = []
        dropped: list[dict[str, object]] = []
        changed = False
        for req in reqs:
            judge = by_text.get(_norm(req)) or by_position.get(req) if req in sent else None
            kept: list[Claim] = []
            verdict = verdict_for(judge.parts) if judge is not None else "gap"
            tools = "" if _TRAINING.search(req) else " ".join(
                t for t in _NAME.findall(req) if _TOOL.fullmatch(t)
            )
            source = _named_source(tools, found.get(req, []), texts) if verdict == "gap" else None
            if judge is not None and source is not None:
                # a tool he has used is never a gap: "define REFramework standards"
                matches.append(RequirementMatch(requirement=req, verdict="partial",
                                                evidence=[source]))
                kept_all.append(source)
                changed = True
                continue
            if judge is not None and verdict != "gap":
                cited = check_citations(_known_sources(judge.evidence, texts), texts.keys())
                grounded = check_numbers(cited.kept, texts)
                named = check_names(
                    [_with_named_source(c, req, texts) for c in grounded.kept], req, texts
                )
                timed = check_years(named.kept, texts, self._skills)
                linked = check_skills(timed.kept, self._skills, req)
                limited = check_limits(linked.kept)
                kept = limited.kept
                if not _PORT_ASKED.search(req):
                    kept = [c for c in kept if not _PORT.search(c.text)] or kept
                failed = grounded.dropped + named.dropped + timed.dropped + limited.dropped
                for d in cited.dropped + linked.dropped + failed:
                    dropped.append({"text": d.claim.text, "chunk_ids": d.claim.chunk_ids,
                                    "reason": d.reason})
                if not kept and (linked.dropped or timed.dropped) and (
                    proof := _skill_source(req, self._skills)
                ):
                    kept = [proof]  # he has the skill; only the project or the dates were wrong
                if not kept and (failed := failed + linked.dropped):
                    parts = [_supported_part(d.claim, req, texts, self._skills) for d in failed]
                    kept = [p for p in parts if p is not None]
                    if not kept and (source := _named_source(req, found[req], texts)):
                        kept = [source]
                    if not kept and _YEARS.search(req):  # it repeated the employer's years
                        kept = [Claim(text=UNCHECKED_TEXT, chunk_ids=failed[0].claim.chunk_ids)]
                    verdict = "partial"
                if verdict == "strong" and (
                    _basic_level(req, kept, texts)
                    or _years_not_stated(req, kept, texts)
                    or (timed.dropped and _YEARS.search(req))
                    or KUBERNETES.search(req)
                    or (_PRODUCTION.search(req) and _only_workbay(kept, texts))
                ):
                    verdict = "partial"
                if KUBERNETES.search(req) and _PRODUCTION.search(req):  # never done
                    kept = []
                kept = with_limits(
                    [Claim(text=third_person(c.text), chunk_ids=c.chunk_ids) for c in kept]
                )
            if judge is not None and verdict != "strong" and (
                sure := _automation_years(req, texts) or _python_proof(req, self._skills)
            ):
                # the other claims stay, except one that says something is missing
                kept = [sure, *(c for c in kept if c.text != UNCHECKED_TEXT
                                 and not _DENIAL.search(c.text))]
                verdict = "strong"
            if not kept and (listed := _listed_skill(req, self._skills)):
                kept, verdict, changed = [listed], "partial", True
            if kept:
                matches.append(RequirementMatch(requirement=req, verdict=verdict,
                                                evidence=kept))
                kept_all += kept
            else:
                verdict = "gap"
                matches.append(RequirementMatch(requirement=req, verdict=verdict, evidence=[]))
            changed |= judge is not None and verdict != verdict_for(judge.parts)
        return matches, kept_all, dropped, changed
