"""Names in the index: projects, companies and tools. They tell whether a visitor's question
names what it is about, also when it is typed in lower case ("what did he build at telus").
Also which skills the content lists for which project, so that no claim links the two wrongly."""

import re
import sqlite3
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field

from app.retrieval.chunk import Chunk

_WORD = re.compile(r"[^\W_]+")
# A capitalised word in the middle of a sentence or list, or a word with a later capital (TELUS).
_CAPITALISED = re.compile(r"(?:\b[a-z]+,? |, )([A-Z][^\W_]{2,})|\b([A-Z][^\W_]*[A-Z][^\W_]*)")


# Capitalised in the content, but also ordinary words in a question ("did the service work well").
_ORDINARY = frozenset(
    "api apis application blob container cursor feb nov pdf pdfs react readme render service "
    "variance".split()
)


def _plain(text: str) -> str:
    """Lower case, one space between words and at both ends, no punctuation."""
    return f" {' '.join(w.lower() for w in _WORD.findall(text))} "


# Other names of a project in the content or in an answer.
_ALIASES = {
    "telus": "telus business connect", "coi agent": "certificate of insurance agent",
    "interview kit": "workbay", "my own agent platform": "workbay", "workbay": "workbay",
}
WORKBAY = "workbay"
# Tools the content may never name. An answer that links one to a project is wrong too.
_OTHER_SKILLS = (
    "Azure, Java, JavaScript, C#, Rust, PHP, Ruby, Kotlin, Node.js, Vue, Angular, Django, Flask, "
    "AWS, GCP, Google Cloud, Pinecone, Weaviate, Chroma, MongoDB, Redis, MySQL, Snowflake, "
    "Databricks, Kafka, Spark, PyTorch, TensorFlow, Zapier, Selenium, LlamaIndex, CrewAI, AutoGen, "
    "TypeScript, React, FastAPI, Hono, Supabase, Cloudflare Workers, Playwright, pytest, "
    "LangChain, LangGraph, LangSmith, SQLite, PostgreSQL, Postgres, pgvector, BM25, SAP, Excel"
).split(", ")
# Also ordinary words, so only with their capital letter.
_WORDS_TOO = frozenset(
    "Angular Chroma Excel Flask Git Helm Orchestrator React Ruby Rust Spark".split()
)
_NOT_SKILLS = frozenset({"rest apis", "document processing"})
# A project can show these without naming them ("answers from a knowledge base").
CONCEPTS = frozenset({"RAG", "vector search"})
# A project that lists one of these uses the skill too.
_SHOWS = {"SQL": ("PostgreSQL", "Postgres", "SQLite", "MySQL", "Supabase")}
# The title line of a project card: the page glues its parts ("DistrivaltoSAP orders. HachiAi90%").
_CARD = re.compile(r"\b(?:Oz|HachiAi)\d")
_SKILL_LINE = re.compile(r"^- \*\*[^*]+:\*\* (.+)$", re.MULTILINE)  # "- **Languages:** Python, SQL"
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
# A skill a project is said not to use: "ported from my Python project to TypeScript",
# "TypeScript, not Python". Without this, such a line would list Python for Workbay.
_NOT_USED = re.compile(
    r"\bported from\b[^.!?]*?\bto\b|\bnot\s+[\w#+]+"
    r"|\bwith the \w+ tests (?:serving )?as (?:the|its) specification\b",
    re.IGNORECASE,
)


def _skill_pattern(skill: str) -> re.Pattern[str]:
    flags = re.NOFLAG if skill in _WORDS_TOO else re.IGNORECASE
    return re.compile(rf"(?<![\w.]){re.escape(skill)}(?![\w#])", flags)


@dataclass(frozen=True)
class Skills:
    """What the content lists: `uses[project][skill]` is the id of a chunk that says so, and
    `listed[skill]` a chunk with the general skills list."""

    patterns: Mapping[str, re.Pattern[str]] = field(default_factory=dict)
    projects: Mapping[str, str] = field(default_factory=dict)  # name in a text -> project
    uses: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    listed: Mapping[str, str] = field(default_factory=dict)

    def skills_in(self, text: str) -> set[str]:
        """Longest names first, so that "Azure AI Search" is not also "Azure"."""
        found: set[str] = set()
        for skill, pattern in self.patterns.items():
            text, n = pattern.subn(" ", text)
            if n:
                found.add(skill)
        return found

    def projects_in(self, text: str) -> set[str]:
        plain = _plain(text)
        found = {project for name, project in self.projects.items() if f" {name} " in plain}
        # the invoice agent of Workbay has the name of the live product
        return found - {"invoice desk"} if _INSIDE_WORKBAY.search(text) else found

    def known(self, text: str) -> list[str]:
        """The skills in the text that the content shows somewhere, in the order of the text."""
        shown = {*self.listed, *(s for used in self.uses.values() for s in used)}
        return sorted(self.skills_in(text) & shown, key=lambda s: self._at(s, text))

    def _at(self, skill: str, text: str) -> int:
        m = self.patterns[skill].search(text)
        return m.start() if m else len(text)


_INSIDE_WORKBAY = re.compile(
    r"\bworkbay['\u2019]s\s+invoice\s+desk\b"
    r"|\binvoice\s+desk\s+(?:agent\s+)?(?:inside|in|within|of)\s+(?:the\s+)?workbay\b",
    re.IGNORECASE,
)


def _by_project(section: str, text: str, skills: Skills) -> Iterator[tuple[str, str]]:
    """Each line or sentence of a chunk with the one project it is about."""
    first, last = section.split(" > ")[0], section.split(" > ")[-1]
    page = skills.projects_in(first)  # a write-up: every heading is about its project
    owners = page or skills.projects_in(last)
    for line in text.split("\n"):
        if line.startswith("Applied in:"):  # "Workbay (...), Invoice Desk (LangGraph ...)"
            for item in re.split(r"(?<=\)),\s|;\s", line):
                for project in skills.projects_in(item):
                    yield project, item
            continue
        if not page and re.match(r"#{1,3} ", line):
            owners = skills.projects_in(line)
        elif not page and _CARD.search(line):
            owners = {p for n, p in skills.projects.items() if line.lower().startswith(n)}
        start = skills.projects_in(" ".join(_WORD.findall(line)[:3]))
        if len(start or owners) == 1:
            yield next(iter(start or owners)), line
        for sentence in _SENTENCE.split(line):
            named = skills.projects_in(sentence)
            if len(named) == 1:  # with two, it is not clear whose skills they are
                yield next(iter(named)), sentence


def load_skills(con: sqlite3.Connection, projects: frozenset[str]) -> Skills:
    rows = con.execute("select id, section_path, text from chunks order by id").fetchall()
    listed: dict[str, str] = {}
    for cid, _, text in rows:
        for items in _SKILL_LINE.findall(text):
            for item in re.split(r"[,()]| and | with ", items):
                skill = re.sub(r"\s+(?:APIs|CI/CD|tool calling)$", "", item.strip())
                if skill and item.strip().lower() not in _NOT_SKILLS:
                    listed.setdefault(skill, cid)
    names = sorted({*listed, *_OTHER_SKILLS}, key=lambda s: (-len(s), s))
    skills = Skills(
        {s: _skill_pattern(s) for s in names},
        {**{p: p for p in projects}, **_ALIASES},
        listed=listed,
    )
    uses: dict[str, dict[str, str]] = {}
    for cid, section, text in rows:
        for project, part in _by_project(section, text, skills):
            part = _NOT_USED.sub(" ", part)
            for name, pattern in skills.patterns.items():
                if pattern.search(part):
                    uses.setdefault(project, {}).setdefault(name, cid)
    for used in uses.values():
        for skill, others in _SHOWS.items():
            if proof := next((used[o] for o in others if o in used), None):
                used.setdefault(skill, proof)
    return Skills(skills.patterns, skills.projects, uses, listed)


@dataclass(frozen=True)
class Names:
    projects: frozenset[str] = frozenset()  # "invoice desk", "telus business connect", "telus"
    words: frozenset[str] = frozenset()  # "azure", "uipath"
    skills: Skills = field(default_factory=Skills)

    def in_question(self, text: str) -> bool:
        plain = _plain(text)
        return any(f" {n} " in plain for n in self.projects | self.words)

    def projects_in(self, text: str) -> list[str]:
        """The projects `text` names, in the order they appear."""
        plain = _plain(text)
        found = [n for n in self.projects if f" {n} " in plain]
        longest = [n for n in found if not any(n != m and f" {n} " in f" {m} " for m in found)]
        return sorted(longest, key=lambda n: plain.index(f" {n} "))

    def is_other_project(self, chunk: Chunk, projects: list[str]) -> bool:
        """Whether the chunk is about one project that is not in `projects`: its source or one of
        its headings is a project title. False for the general pages, which cover many."""
        parts = [chunk.source, *chunk.section_path.split(" > ")]
        pages = [p for p in (_plain(s.split(":")[0]) for s in parts) if p.strip() in self.projects]
        return bool(pages) and not any(f" {p} " in page for page in pages for p in projects)


def load_names(con: sqlite3.Connection) -> Names:
    """Projects are the titles of the project write-ups (and the all-capitals first word of a
    title). Words are the ones the content always capitalises, in at least two chunks."""
    projects: set[str] = set()
    lower: set[str] = set()
    seen: dict[str, int] = {}
    for source, path, section, text in con.execute(
        "select source, path, section_path, text from chunks"
    ):
        title = section.split(" > ")[0].split(":")[0]
        if path.startswith("projects/") or _plain(title) == _plain(source):
            projects.add(_plain(title).strip())
            first = title.split()[0]
            if len(first) > 2 and first.isupper():
                projects.add(first.lower())
        words = _WORD.findall(text)
        lower |= {w for w in words if w == w.lower()}
        for word in {(a or b).lower() for a, b in _CAPITALISED.findall(text)}:
            seen[word] = seen.get(word, 0) + 1
    words_always_capitalised = {
        w for w, n in seen.items()
        if n >= 2 and len(w) > 2 and w not in lower and w not in _ORDINARY
    }
    return Names(
        frozenset(projects), frozenset(words_always_capitalised),
        load_skills(con, frozenset(projects)),
    )
