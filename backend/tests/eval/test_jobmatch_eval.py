"""T4.6 to T4.8: job description match with real Gemini calls. Eval tests, never in CI.
Run from backend/ (needs GEMINI_API_KEY, GEMINI_MODEL, GEMINI_EMBED_MODEL, DAILY_TOKEN_BUDGET
in backend/.env):
    .venv/Scripts/python.exe -m pytest -m eval -s tests/eval/test_jobmatch_eval.py

Job descriptions are .txt files in tests/eval/jd/ (gitignored, never committed). Labels are in
tests/eval/jobmatch_labels.jsonl: per job description, requirements with a case-insensitive
`match` substring, Maaz's `verdict`, and `"must": true` for the hard checks.
  T4.6  the AI Engineer description: its `must` rows (LangGraph, Azure AI Foundry, Python) are
        "strong" with a valid citation.
  T4.7  the voice agent description: its `must` row is "gap".
  T4.8  every .txt in jd/ is run; no "strong" may lack a valid citation (checked here), and the
        sheet tests/eval/jobmatch_review.tsv is written for Maaz to fill in the `agree` column.
        Then: .venv/Scripts/python.exe -m tests.eval.jobmatch_review

Cost: two chat calls and one embedding per requirement (up to 12) for each description; a pause
of EVAL_PAUSE_S seconds (default 4) follows each model call.
"""

import json
import os
import sqlite3
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from app.agents.jobmatch import JobMatchAgent, JobMatchReply
from app.agents.research import gemini_chat_model, langsmith_tracing
from app.config import Settings
from app.retrieval.fuse import Retriever
from app.retrieval.vectors import GeminiEmbedder
from tests.conftest import eval_settings
from tests.eval.jobmatch_review import evidence_summary, write_review

pytestmark = pytest.mark.eval

BACKEND = Path(__file__).resolve().parents[2]
INDEX = BACKEND / "content" / "index.sqlite"
JD_DIR = BACKEND / "tests" / "eval" / "jd"
LABELS = [
    json.loads(line)
    for line in (BACKEND / "tests" / "eval" / "jobmatch_labels.jsonl")
    .read_text(encoding="utf-8")
    .splitlines()
    if line
]
PAUSE_S = float(os.environ.get("EVAL_PAUSE_S", "4"))


@dataclass
class Run:
    reply: JobMatchReply
    retrieved: set[str]


class Harness:
    def __init__(self, settings: Settings, con: sqlite3.Connection) -> None:
        self.settings = settings
        embedder = GeminiEmbedder(
            settings.gemini_api_key.get_secret_value(), settings.gemini_embed_model
        )
        # The production retriever settings (top chunks, threshold); the agent keeps 2 each.
        retriever = Retriever(con, embedder, max_chunks=settings.max_chunks)
        self.agent = JobMatchAgent(retriever, gemini_chat_model(settings, 4096, 60))
        self.runs: dict[str, Run] = {}

    def run(self, file: str) -> Run:
        if file not in self.runs:
            text = (JD_DIR / file).read_text(encoding="utf-8")
            with langsmith_tracing(self.settings):
                reply = self.agent.run(text)
            time.sleep(PAUSE_S)
            retrieve = next((e for e in reply.trace if e.kind == "retrieve"), None)
            ids = set(retrieve.data["chunk_ids"]) if retrieve is not None else set()
            self.runs[file] = Run(reply, ids)
        return self.runs[file]


@pytest.fixture(scope="module")
def harness(request: pytest.FixtureRequest) -> Iterator[Harness]:
    # Module scope runs before the autouse dummy-env fixture, so the real environment
    # (or backend/.env) supplies the keys. Traced only with --langsmith-trace.
    settings = eval_settings(trace=request.config.getoption("--langsmith-trace"))
    if settings.gemini_api_key.get_secret_value() in ("", "test-key"):
        pytest.fail("jobmatch evals need a real GEMINI_API_KEY in backend/.env")
    con = sqlite3.connect(f"file:{INDEX.as_posix()}?mode=ro", uri=True)
    yield Harness(settings, con)
    con.close()


def has_valid_citation(match: Any, retrieved: set[str]) -> bool:
    return bool(match.evidence) and all(
        c.chunk_ids and set(c.chunk_ids) <= retrieved for c in match.evidence
    )


def must_rows() -> list[tuple[str, str, dict[str, Any]]]:
    return [
        (row["id"], row["file"], req)
        for row in LABELS
        for req in row["requirements"]
        if req.get("must")
    ]


@pytest.mark.parametrize(
    ("jd_id", "file", "req"), must_rows(), ids=lambda v: v if isinstance(v, str) else v["match"]
)
def test_t4_6_t4_7_labelled_requirements(
    harness: Harness, jd_id: str, file: str, req: dict[str, Any]
) -> None:
    if not (JD_DIR / file).is_file():
        pytest.skip(f"{jd_id}: put the job description in tests/eval/jd/{file}")
    run = harness.run(file)
    needle = req["match"].casefold()
    found = [m for m in run.reply.result.matches if needle in m.requirement.casefold()]
    listed = [m.requirement for m in run.reply.result.matches]
    assert found, f"{jd_id}: no extracted requirement contains {req['match']!r}; got {listed}"
    for m in found:
        assert m.verdict == req["verdict"], f"{jd_id}: {m.requirement!r} was {m.verdict}"
        if req["verdict"] == "strong":
            assert has_valid_citation(m, run.retrieved), f"{jd_id}: {m.requirement!r}"


def test_t4_8_review_sheet_and_no_strong_without_citation(harness: Harness) -> None:
    files = sorted(p.name for p in JD_DIR.glob("*.txt")) if JD_DIR.is_dir() else []
    if not files:
        pytest.skip("put the job descriptions in tests/eval/jd/*.txt")
    rows: list[tuple[str, str, str, str]] = []
    bad: list[str] = []
    for file in files:
        run = harness.run(file)
        for m in run.reply.result.matches:
            if m.verdict == "strong" and not has_valid_citation(m, run.retrieved):
                bad.append(f"{file}: {m.requirement}")
            summary = evidence_summary([(c.text, c.chunk_ids) for c in m.evidence])
            rows.append((Path(file).stem, m.requirement, m.verdict, summary))
        if not run.reply.result.matches:
            rows.append((Path(file).stem, "(no requirements extracted)", "gap", ""))
    write_review(rows)
    print(f"\nwrote tests/eval/jobmatch_review.tsv: {len(rows)} rows from {len(files)} files")
    print("fill the agree column (y or n), then run: "
          ".venv/Scripts/python.exe -m tests.eval.jobmatch_review")
    assert not bad, f"strong without a valid citation: {bad}"
