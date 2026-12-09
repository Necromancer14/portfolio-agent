"""Keyword index: SQLite FTS5 with BM25 ranking.

`chunks` holds the chunk rows; `chunks_fts` is the search table over section_path and text
(porter stemming, so "certificates" finds "certificate"). Questions are turned into a safe
OR query of quoted words, so user text can never be read as FTS5 syntax.
"""

import re
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass

from app.retrieval.chunk import Chunk

_SCHEMA = """
create table chunks (
    id text primary key,
    source text not null,
    path text not null,
    section_path text not null,
    url text not null,
    commit_sha text not null,
    fetched_at text not null,
    text text not null
);
create virtual table chunks_fts using fts5(
    id unindexed, section_path, text, tokenize = 'porter unicode61'
);
"""


@dataclass(frozen=True)
class Hit:
    id: str
    score: float  # higher is better (negated FTS5 bm25)


def create_tables(con: sqlite3.Connection) -> None:
    con.executescript(_SCHEMA)


def insert_chunks(con: sqlite3.Connection, chunks: Iterable[Chunk]) -> None:
    with con:  # one transaction: all chunks or none
        for c in chunks:
            con.execute(
                "insert into chunks values (?, ?, ?, ?, ?, ?, ?, ?)",
                (c.id, c.source, c.path, c.section_path, c.url, c.commit, c.fetched_at, c.text),
            )
            con.execute(
                "insert into chunks_fts (id, section_path, text) values (?, ?, ?)",
                (c.id, c.section_path, c.text),
            )


def fts_query(question: str) -> str | None:
    """Quote every word and join with OR. None when the question has no words."""
    words = re.findall(r"\w+", question)
    return " OR ".join(f'"{w}"' for w in words) if words else None


def search(con: sqlite3.Connection, question: str, limit: int = 10) -> list[Hit]:
    """Top `limit` chunks by BM25, best first."""
    query = fts_query(question)
    if query is None:
        return []
    rows = con.execute(
        "select id, bm25(chunks_fts) from chunks_fts where chunks_fts match ? "
        "order by bm25(chunks_fts) limit ?",
        (query, limit),
    ).fetchall()
    return [Hit(id=r[0], score=-r[1]) for r in rows]
