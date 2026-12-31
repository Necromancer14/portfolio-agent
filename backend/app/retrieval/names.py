"""Names in the index: projects, companies and tools. They tell whether a visitor's question
names what it is about, also when it is typed in lower case ("what did he build at telus")."""

import re
import sqlite3
from dataclasses import dataclass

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


@dataclass(frozen=True)
class Names:
    projects: frozenset[str] = frozenset()  # "invoice desk", "telus business connect", "telus"
    words: frozenset[str] = frozenset()  # "azure", "uipath"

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
    return Names(frozenset(projects), frozenset(words_always_capitalised))
