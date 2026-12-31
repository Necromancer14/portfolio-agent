"""Visitors ask at the same moment: searches from many threads share one index connection."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.main import open_index
from app.retrieval import bm25
from app.retrieval.chunk import Chunk


def test_parallel_searches_do_not_mix(tmp_path: Path) -> None:
    path = tmp_path / "index.sqlite"
    con = sqlite3.connect(path)
    bm25.create_tables(con)
    words = [f"word{i}" for i in range(20)]
    bm25.insert_chunks(con, [Chunk(w, "s", "p", "S", "u", "c", "t", f"{w} text") for w in words])
    con.close()

    index = open_index(path)
    asked = words * 50
    with ThreadPoolExecutor(8) as pool:
        found = list(pool.map(lambda w: [h.id for h in bm25.search(index, w)], asked))
    index.close()
    assert found == [[w] for w in asked]
