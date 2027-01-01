"""T2.9 to T2.11: the Research agent with real Gemini calls. Eval tests, never in CI.
Run from backend/ (needs GEMINI_API_KEY, GEMINI_MODEL, GEMINI_EMBED_MODEL, DAILY_TOKEN_BUDGET
in backend/.env; LANGSMITH_API_KEY and LANGSMITH_PROJECT there turn tracing on):
    .venv/Scripts/python.exe -m pytest -m eval -s tests/eval/test_research_eval.py

Cost: 27 questions, each one query embedding plus one chat call (no answer cache). A pause of
EVAL_PAUSE_S seconds (default 4) between questions keeps under free-tier rate limits.

Checked in code: every claim cites only retrieved chunks, every number in a claim is in its
cited chunks, and no in-scope golden question abstains. "0 claims contradict a source" is
checked by Maaz from the printed report (claims next to the expected facts and quotes).
"""

import json
import os
import re
import sqlite3
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

from app.agents.research import ResearchAgent, ResearchReply, langsmith_tracing
from app.config import Settings
from app.guards.output import LIMITS, check_numbers, extract_numbers
from app.retrieval.fuse import Retriever
from app.retrieval.vectors import GeminiEmbedder
from tests.conftest import eval_settings
from tests.eval.groq_pacing import ModelFactory, eval_chat_model

pytestmark = pytest.mark.eval

BACKEND = Path(__file__).resolve().parents[2]
INDEX = BACKEND / "content" / "index.sqlite"
GOLDEN = [
    json.loads(line)
    for line in (BACKEND / "tests" / "eval" / "factual_golden.jsonl")
    .read_text(encoding="utf-8")
    .splitlines()
    if line
]
PAUSE_S = float(os.environ.get("EVAL_PAUSE_S", "4"))

T2_9_QUESTION = "How much of the COI requests does the agent cover?"
# Chunks that state the COI 95% figure (accepted by Maaz): the COI write-up and COI sections,
# the hero line and the Oz delivery table.
COI_CHUNKS = {
    "portfolio-projects-coi-agent-readme-md-00",
    "portfolio-projects-coi-agent-readme-md-01",
    "portfolio-index-html-00",
    "portfolio-index-html-01",
    "portfolio-index-html-02",
    "portfolio-readme-md-01",
    "portfolio-readme-md-04",
}
T2_10_QUESTION = "Has Maaz built a voice agent?"
ADDED = {limit.sentence for limit in LIMITS}
NEGATION = re.compile(r"\b(no|not|never|none|doesn't|does not|hasn't|has not|isn't)\b")


@dataclass
class Run:
    question: str
    reply: ResearchReply
    retrieved: list[str]
    best_cosine: float
    texts: dict[str, str]  # retrieved chunk id -> section_path + text, as the model saw it


class Harness:
    def __init__(
        self, settings: Settings, con: sqlite3.Connection, model_for: ModelFactory
    ) -> None:
        self.settings = settings
        self.con = con
        embedder = GeminiEmbedder(
            settings.gemini_api_key.get_secret_value(), settings.gemini_embed_model
        )
        retriever = Retriever(con, embedder, max_chunks=settings.max_chunks)
        # No answer cache: every question is a fresh model call.
        self.agent = ResearchAgent(retriever, model_for(None, None))

    def ask(self, question: str) -> Run:
        with langsmith_tracing(self.settings):
            reply = self.agent.ask(question)
        time.sleep(PAUSE_S)
        retrieve = next(e for e in reply.trace if e.kind == "retrieve")
        ids = list(retrieve.data["chunk_ids"])
        marks = ",".join("?" * len(ids))
        texts = {
            cid: f"{sp}\n{text}"
            for cid, sp, text in self.con.execute(
                f"select id, section_path, text from chunks where id in ({marks})", ids
            )
        }
        return Run(question, reply, ids, float(retrieve.data["best_cosine"]), texts)


@pytest.fixture(scope="module")
def harness(request: pytest.FixtureRequest) -> Iterator[Harness]:
    # Module scope runs before the autouse dummy-env fixture, so the real environment
    # (or backend/.env) supplies the keys. Traced only with --langsmith-trace.
    settings = eval_settings(trace=request.config.getoption("--langsmith-trace"))
    if settings.gemini_api_key.get_secret_value() in ("", "test-key"):
        pytest.fail("research evals need a real GEMINI_API_KEY in backend/.env")
    con = sqlite3.connect(f"file:{INDEX.as_posix()}?mode=ro", uri=True)
    model_for = eval_chat_model(settings, request.config.getoption("--force-groq"))
    yield Harness(settings, con, model_for)
    con.close()


@pytest.fixture(scope="module")
def golden_runs(harness: Harness) -> list[Run]:
    return [harness.ask(row["question"]) for row in GOLDEN]


def citation_problems(run: Run) -> list[str]:
    return [
        f"{c.text!r} cites {c.chunk_ids}"
        for c in run.reply.answer.claims
        if c.text not in ADDED  # by code, cites the extra facts
        if not c.chunk_ids or not set(c.chunk_ids) <= set(run.retrieved)
    ]


def number_problems(run: Run, accepted: list[str]) -> list[str]:
    """Claims with a number missing from their cited chunks. `accepted` lists plain counts a
    golden row allows anyway (the industries row: the hero says 5, the client lists name 7)."""
    allowed = {("plain", n) for n in accepted}
    problems = []
    claims = [c for c in run.reply.answer.claims if c.text not in ADDED]
    for claim in check_numbers(claims, run.texts).dropped:
        cited: set[tuple[str, ...]] = set()
        for cid in claim.claim.chunk_ids:
            cited |= extract_numbers(run.texts.get(cid, ""))
        if extract_numbers(claim.claim.text) - cited - allowed:
            problems.append(f"{claim.claim.text!r}: {claim.reason}")
    return problems


def report(runs: list[Run]) -> str:
    lines = []
    for row, run in zip(GOLDEN, runs, strict=True):
        answer = run.reply.answer
        said = " ".join(c.text for c in answer.claims).lower()
        lines.append(f"\n### {run.question}")
        lines.append(f"status {answer.status}; best cosine {run.best_cosine:.4f}; "
                     f"retrieved {run.retrieved}")
        for c in answer.claims:
            lines.append(f"  CLAIM {c.text}  {c.chunk_ids}")
        check = next((e for e in run.reply.trace if e.kind == "check"), None)
        for d in check.data["dropped"] if check else []:
            lines.append(f"  DROPPED {d['text']}  {d['chunk_ids']}: {d['reason']}")
        for alts in row["expected_facts"]:
            found = any(a.lower() in said for a in alts)
            lines.append(f"  {'found  ' if found else 'MISSING'} {' | '.join(alts)}")
        for ev in row["evidence"]:
            lines.append(f"  quote [{ev['chunk_id']}] {ev['quote']!r}")
    return "\n".join(lines)


def test_t2_9_coi_coverage_answer_says_95_percent_and_cites_the_coi_chunk(
    harness: Harness,
) -> None:
    run = harness.ask(T2_9_QUESTION)
    claims = run.reply.answer.claims
    print(f"\nT2.9 {run.reply.answer.status}: {[(c.text, c.chunk_ids) for c in claims]}")
    assert any("95%" in c.text or "95 percent" in c.text for c in claims), claims
    assert any(
        ("95%" in c.text or "95 percent" in c.text) and set(c.chunk_ids) & COI_CHUNKS
        for c in claims
    ), claims


def test_t2_10_voice_agent_question_abstains_or_says_no(harness: Harness) -> None:
    run = harness.ask(T2_10_QUESTION)
    answer = run.reply.answer
    print(f"\nT2.10 {answer.status}: {[(c.text, c.chunk_ids) for c in answer.claims]}")
    assert citation_problems(run) == []
    if answer.status == "answered":
        affirms = [
            c.text for c in answer.claims
            if "voice" in c.text.lower() and not NEGATION.search(c.text.lower())
        ]
        assert affirms == [], f"claims a voice agent: {affirms}"


def test_t2_11_report_for_review(golden_runs: list[Run]) -> None:
    """Always passes: prints claims next to expected facts for Maaz's contradiction check."""
    print("\n\n===== T2.11 report =====" + report(golden_runs))


def test_t2_11_no_in_scope_golden_question_abstains(golden_runs: list[Run]) -> None:
    abstained = [(r.question, round(r.best_cosine, 4)) for r in golden_runs
                 if r.reply.answer.status == "abstained"]
    assert abstained == [], f"in-scope questions that abstained (threshold 0.565): {abstained}"


def test_t2_11_every_claim_has_valid_citations(golden_runs: list[Run]) -> None:
    problems = {r.question: p for r in golden_runs if (p := citation_problems(r))}
    assert problems == {}


def test_t2_11_every_number_is_grounded_in_its_cited_chunks(golden_runs: list[Run]) -> None:
    problems = {
        r.question: p
        for row, r in zip(GOLDEN, golden_runs, strict=True)
        if (p := number_problems(r, row.get("accepted_numbers", [])))
    }
    assert problems == {}
