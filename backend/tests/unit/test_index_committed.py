"""Checks on the committed index (backend/content/index.sqlite): T1.2, T1.3, T1.5, T1.10.

These need no network and no API key. In CI a missing index (or missing BLOCKLIST secret)
fails the run; on a laptop they skip with a message.
"""

import os
import re
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from app.retrieval.blocklist import load_blocklist
from app.retrieval.chunk import Chunk
from app.retrieval.ingest import check_fresh
from app.retrieval.vectors import get_meta
from tests.conftest import has_real_blocklist
from tests.unit.test_chunk import check_sizes

CONTENT = Path(__file__).resolve().parents[2] / "content"
INDEX = CONTENT / "index.sqlite"


def need(condition: bool, message: str) -> None:
    if condition:
        return
    if os.environ.get("CI"):
        pytest.fail(message + " (this must not be skipped in CI)")
    pytest.skip(message)


@pytest.fixture
def con() -> Iterator[sqlite3.Connection]:
    need(INDEX.exists(), "content/index.sqlite is missing; run: python -m app.retrieval.ingest")
    c = sqlite3.connect(INDEX)
    yield c
    c.close()


def chunks_in(con: sqlite3.Connection) -> list[Chunk]:
    rows = con.execute(
        "select id, source, path, section_path, url, commit_sha, fetched_at, text "
        "from chunks order by rowid"
    ).fetchall()
    return [Chunk(*r) for r in rows]


# T1.2 on the real index
def test_all_chunks_are_300_to_600_tokens_except_a_final_one(con: sqlite3.Connection) -> None:
    check_sizes(chunks_in(con))


# T1.3 on the real index
def test_every_chunk_has_its_metadata(con: sqlite3.Connection) -> None:
    chunks = chunks_in(con)
    assert chunks
    for c in chunks:
        assert c.source and c.url and c.commit and c.section_path and c.text, c.id


# T1.5
def test_index_has_no_blocklisted_terms(con: sqlite3.Connection) -> None:
    need(has_real_blocklist(), "BLOCKLIST is not set; set it to run T1.5")
    bl = load_blocklist()
    hits = []
    for table in ("chunks", "chunks_fts"):
        for cid, section, text in con.execute(f"select id, section_path, text from {table}"):
            found = bl.matches(f"{section}\n{text}")
            if found:
                hits.append((table, cid, found))
    chunk_rows = con.execute("select id, path, url from chunks").fetchall()
    hits += [("chunks", r[0], bl.matches(f"{r[1]}\n{r[2]}")) for r in chunk_rows]
    hits = [h for h in hits if h[2]]
    assert hits == [], f"blocklisted terms (by number) in the index: {hits}"


# Working notes and fill-in-later text that a finished page never contains.
DRAFT = re.compile(
    r"\bdraft\s*\(|\bpost draft\b|\b[XYZ]%|\(fill (?:in|[XYZ])\b|do not post|lorem ipsum"
    r"|\b(?:TODO|TBD|FIXME|WIP)\b",
    re.IGNORECASE,
)


def test_index_has_no_draft_text(con: sqlite3.Connection) -> None:
    rows = con.execute("select id, section_path, text from chunks").fetchall()
    hits = [(r[0], m.group(0)) for r in rows if (m := DRAFT.search(f"{r[1]}\n{r[2]}"))]
    assert hits == [], f"draft text in the index: {hits}"


# T1.10 on the real index: hashes, not timestamps
def test_committed_index_matches_its_sources(con: sqlite3.Connection) -> None:
    problems = check_fresh(INDEX, CONTENT / "sources.toml", CONTENT / "extra.md")
    assert problems == [], "\n".join(problems)


def test_index_records_its_embedding_model_and_dimension(con: sqlite3.Connection) -> None:
    assert get_meta(con, "embed_model")
    assert (get_meta(con, "embed_dim") or "").isdigit()


def test_every_citation_link_is_a_web_address() -> None:
    con = sqlite3.connect(INDEX)
    rows = con.execute("select id, url from chunks").fetchall()
    con.close()
    assert [cid for cid, url in rows if not url.startswith("https://")] == []
