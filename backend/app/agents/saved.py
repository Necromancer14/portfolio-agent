"""Saved answers: common questions answered ahead of time, so they need no AI call.

`content/saved_questions.toml` lists the questions. `python -m app.save_answers` asks the real
agents and writes `content/saved_answers.json` (committed, like the index). A saved answer went
through the same checks as a live one and keeps its chunk ids, so its sources show the same way.
The file names the index it was made from: with any other index nothing is served from it."""

import logging
import re
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.agents.jobmatch import JobMatch
from app.agents.research import Answer, normalise_question

logger = logging.getLogger(__name__)

SavedRoute = Literal["research", "jobmatch"]


class SavedQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1)
    also: list[str] = Field(default_factory=list)  # other wordings with the same answer
    route: SavedRoute = "research"
    # research only: a fuller question for the agent when the answer is made. Never shown, and not
    # matched against what a visitor asks.
    ask: str | None = Field(default=None, min_length=1)


class SavedAnswer(SavedQuestion):
    answer: Answer
    job_match: JobMatch | None = None  # jobmatch only
    message: str | None = None  # jobmatch only: the rendered text


class SavedFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index_version: str
    answers: list[SavedAnswer]


_PRONOUN = re.compile(r"\b(?:he|him|his)\b")


def question_key(question: str) -> str:
    """The question as it is matched: normalised (see `normalise_question`), straight
    apostrophes, and "he", "his" or the full name read as "Maaz"."""
    text = normalise_question(question).replace("\u2019", "'")
    text = re.sub(r"\bmaaz mahmood(?: fazal)?\b", "maaz", text)
    return _PRONOUN.sub(lambda m: "maaz's" if m[0] == "his" else "maaz", text)


def load_questions(path: Path) -> list[SavedQuestion]:
    rows = tomllib.loads(path.read_text(encoding="utf-8"))["question"]
    questions = [SavedQuestion.model_validate(r) for r in rows]
    for q in questions:
        if q.route == "jobmatch" and q.ask is not None:
            raise ValueError(f"`ask` is for research questions only: {q.question[:80]}")
    seen: set[str] = set()
    for text in (t for q in questions for t in (q.question, *q.also)):
        if (key := question_key(text)) in seen:
            raise ValueError(f"listed twice in {path.name}: {text[:80]}")
        seen.add(key)
    return questions


class SavedAnswers:
    def __init__(self, answers: Sequence[SavedAnswer] = ()) -> None:
        self._by_key = {question_key(t): a for a in answers for t in (a.question, *a.also)}

    def __len__(self) -> int:
        return len({id(a) for a in self._by_key.values()})

    def get(self, question: str, follow_up: bool = False) -> SavedAnswer | None:
        """The saved answer to this question, or None. In a follow-up, "he" may carry context
        from earlier turns ("How long has he used it?"), so only a question that names Maaz
        itself matches."""
        if follow_up and _PRONOUN.search(normalise_question(question)):
            return None
        return self._by_key.get(question_key(question))


def load_saved(path: Path, index_version: str) -> SavedAnswers:
    """The saved answers made from this index. A missing, unreadable or outdated file is never
    fatal: every question is then answered live."""
    if not path.is_file():
        logger.warning("no saved answers at %s: every question is answered live", path)
        return SavedAnswers()
    try:
        saved = SavedFile.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:  # ValidationError is a ValueError
        kind = "wrong format" if isinstance(exc, ValidationError) else type(exc).__name__
        logger.error("saved answers not loaded (%s): every question is answered live", kind)
        return SavedAnswers()
    if saved.index_version != index_version:
        logger.warning("saved answers are from another index and not used; "
                       "run: python -m app.save_answers")
        return SavedAnswers()
    return SavedAnswers(saved.answers)
