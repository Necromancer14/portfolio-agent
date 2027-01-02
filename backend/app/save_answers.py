"""Ask the real agents every question in content/saved_questions.toml and write
content/saved_answers.json. From backend/, with backend/.env:

    python -m app.save_answers           # only new or outdated questions
    python -m app.save_answers --fresh   # all of them, for example after a prompt change
    python -m app.save_answers --again "TELUS"   # those whose text contains this

Gemini only: no Groq fallback and no keyword-only search, so a saved answer is never a weaker
one. It reads more chunks than a live answer. One that fails, abstains or that the output guard
would replace is not saved (exit code 1), and one that lost a claim to a check is marked. Each
answer is written at once, so a stopped run can go on later. Read every saved answer against the
portfolio before committing the file: every visitor gets it."""

import argparse
import re
import sqlite3
import sys
import time
from collections.abc import Callable
from pathlib import Path

from sqlalchemy import create_engine

from app.agents.jobmatch import JobMatchAgent
from app.agents.research import ResearchAgent, TraceEvent, gemini_chat_model, index_version
from app.agents.saved import SavedAnswer, SavedFile, SavedQuestion, load_questions, question_key
from app.api.chat import provider_status
from app.budget import Budget
from app.config import load_settings
from app.graph.harness import load_agents
from app.graph.supervisor import answer_text
from app.guards.output import OutputGuard, load_prompt_texts
from app.guards.topics import about_maaz_off_limits
from app.retrieval.blocklist import Blocklist, parse_terms
from app.retrieval.fuse import Retriever
from app.retrieval.names import load_names
from app.retrieval.vectors import GeminiEmbedder

QUESTIONS_FILE = "saved_questions.toml"
# A live answer reads 4 chunks (MAX_CHUNKS). Nobody waits for these, so they read more: with 4,
# "How does Maaz keep AI agents under control?" became one sentence.
SAVED_MAX_CHUNKS = 8
PAUSE_S = 5  # between questions, for the free tier's per-minute limits

# Live: "the specific years of experience are not stated in this chunk".
_INTERNAL = re.compile(r"\bchunks?\b", re.IGNORECASE)

Ask = Callable[[SavedQuestion], SavedAnswer]


class NotSaved(RuntimeError):
    """The agent's answer is not good enough to show every visitor."""


def make_ask(research: ResearchAgent, jobmatch: JobMatchAgent, guard: OutputGuard) -> Ask:
    def answer(q: SavedQuestion) -> SavedAnswer:
        if q.route == "jobmatch":
            match = jobmatch.run(q.question)
            if not match.result.matches:
                raise NotSaved("no requirements were read")
            _show_dropped_claims(match.trace)
            return SavedAnswer(**q.model_dump(), answer=match.answer, job_match=match.result,
                               message=match.message)
        reply = research.ask(q.ask or q.question)
        _show_dropped_claims(reply.trace)
        if reply.answer.status != "answered":
            raise NotSaved(_why_abstained(reply.trace))
        return SavedAnswer(**q.model_dump(), answer=reply.answer)

    def ask(q: SavedQuestion) -> SavedAnswer:
        saved = answer(q)
        text = saved.message or answer_text(saved.answer)
        if _INTERNAL.search(text):
            raise NotSaved("internal wording")
        hit = guard.check(q.route, text)
        if hit is not None:
            raise NotSaved(f"stopped by the output guard: {hit.detail}")
        return saved

    return ask


def _why_abstained(trace: list[TraceEvent]) -> str:
    check = next((e.data for e in trace if e.kind == "check"), None)
    if check is None:
        return "nothing relevant was found"  # no model call
    if "error" in check:
        return "the model's reply could not be read"
    if check["dropped"]:
        return "every claim was dropped by a check"
    return "the model abstained"


def _show_dropped_claims(trace: list[TraceEvent]) -> None:
    for event in trace:
        for d in event.data.get("dropped", []) if event.kind == "check" else []:
            print(f"  dropped by a check: {d.get('text')} ({d.get('reason')})", flush=True)


def read_saved(path: Path, version: str) -> dict[str, SavedAnswer]:
    """What the file already holds for this index, by question key."""
    if not path.is_file():
        return {}
    try:
        saved = SavedFile.model_validate_json(path.read_text(encoding="utf-8"))
    except ValueError:
        return {}
    if saved.index_version != version:
        return {}
    return {question_key(a.question): a for a in saved.answers}


def save_all(
    questions: list[SavedQuestion],
    path: Path,
    version: str,
    ask: Ask,
    fresh: bool = False,
    again: str = "",
    pause_s: float = PAUSE_S,
) -> list[str]:
    """Write the answers, in the order of the questions. Returns one line per question that has
    none. `again` also asks those whose question contains it, and a changed `ask` is asked again. A
    question whose new answer is not saved keeps its old one."""
    have = read_saved(path, version)
    problems: list[str] = []
    asked = 0
    for q in questions:
        key = question_key(q.question)
        redo = fresh or (again != "" and again.casefold() in q.question.casefold())
        kept = have.get(key)
        if kept is not None and (kept.route, kept.ask) == (q.route, q.ask) and not redo:
            have[key] = kept.model_copy(update={"question": q.question, "also": q.also})
            continue
        if asked:
            time.sleep(pause_s)
        asked += 1
        name = q.question.splitlines()[0]
        try:
            have[key] = ask(q)
        except Exception as exc:
            if isinstance(exc, NotSaved):
                why = str(exc)
            else:  # type and status only: the message may hold provider detail
                status = provider_status(exc)
                why = type(exc).__name__ + (f" {status}" if status is not None else "")
            problems.append(f"{name}: {why}")
            print(f"not saved  {name} ({why})", flush=True)
            continue
        print(f"saved      {name}", flush=True)
        _write(questions, have, path, version)
    _write(questions, have, path, version)  # also drops questions no longer listed
    return problems


def _write(
    questions: list[SavedQuestion], have: dict[str, SavedAnswer], path: Path, version: str
) -> None:
    keys = [question_key(q.question) for q in questions]
    data = SavedFile(index_version=version, answers=[have[k] for k in keys if k in have])
    path.write_text(data.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Write content/saved_answers.json")
    parser.add_argument("--fresh", action="store_true", help="ask every question again")
    parser.add_argument("--again", default="", help="ask the questions containing this again")
    args = parser.parse_args()

    settings = load_settings()
    config = load_agents(settings.agents_path, settings.max_tool_calls)
    agents = config.agents
    guard = OutputGuard(
        load_prompt_texts(config), Blocklist(parse_terms(settings.blocklist.get_secret_value())),
        {"jobmatch": about_maaz_off_limits},
    )
    out = Path(settings.saved_answers_path)
    con = sqlite3.connect(f"file:{Path(settings.index_path).resolve().as_posix()}?mode=ro",
                          uri=True)
    engine = create_engine(settings.database_url)
    try:
        embedder = GeminiEmbedder(
            settings.gemini_api_key.get_secret_value(), settings.gemini_embed_model
        )
        retriever = Retriever(con, embedder, max_chunks=SAVED_MAX_CHUNKS)
        names = load_names(con)
        budget = Budget(engine, settings.daily_token_budget)
        limits = {n: agents[n].limits for n in ("research", "jobmatch")}
        # twice the live time limit: nobody is waiting, and there is no fallback here
        models = {n: gemini_chat_model(settings, lim.max_output_tokens, 2 * lim.timeout_s)
                  for n, lim in limits.items()}
        ask = make_ask(
            ResearchAgent(retriever, models["research"], budget=budget,
                          system=agents["research"].prompt_path.read_text(encoding="utf-8"),
                          names=names),
            JobMatchAgent(
                retriever, models["jobmatch"], budget=budget,
                judge_system=agents["jobmatch"].prompt_path.read_text(encoding="utf-8"),
                skills=names.skills,
            ),
            guard,
        )
        questions = load_questions(out.with_name(QUESTIONS_FILE))
        problems = save_all(questions, out, index_version(con), ask, args.fresh, args.again)
    finally:
        con.close()
        engine.dispose()
    print(f"{len(questions) - len(problems)} of {len(questions)} questions have a new or kept "
          f"answer in {out}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
