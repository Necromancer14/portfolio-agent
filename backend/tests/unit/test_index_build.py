import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.config import IndexSettings, load_index_settings
from app.retrieval.blocklist import Blocklist
from app.retrieval.ingest import build_index, check_fresh
from app.retrieval.vectors import get_meta, load_vectors
from tests.fakes import FakeEmbedder

SHA = "c" * 40
PAD = " ".join(f"Plain sentence {i:03d} about agents is fine." for i in range(35))
PAGES = {
    "/O/r/" + SHA + "/README.md": (
        "# Repo\n\n## Design\n\n" + PAD + " We worked with Zorblax last year. " + PAD
        + "\n\n## About Zorblax\n\n" + PAD
    ),
}


def handler(request: httpx.Request) -> httpx.Response:
    body = PAGES.get(request.url.path)
    return httpx.Response(200, text=body) if body else httpx.Response(404)


def setup(tmp_path: Path) -> tuple[Path, Path, Path]:
    sources = tmp_path / "sources.toml"
    sources.write_text(
        f'[[source]]\nname = "demo"\nrepo = "O/r"\ncommit = "{SHA}"\nfiles = ["README.md"]\n'
    )
    extra = tmp_path / "extra.md"
    extra.write_bytes(b"# Extra\n\n## Known gaps\n\nA fixture fact.\n")
    return sources, extra, tmp_path / "index.sqlite"


def build(tmp_path: Path) -> tuple[Path, Path, Path, FakeEmbedder]:
    sources, extra, out = setup(tmp_path)
    emb = FakeEmbedder()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        build_index(
            sources_file=sources,
            extra_file=extra,
            out_path=out,
            embedder=emb,
            blocklist=Blocklist(["zorblax"]),
            client=client,
        )
    return sources, extra, out, emb


def q(path: Path, sql: str) -> list[Any]:
    with closing(sqlite3.connect(path)) as con:
        return con.execute(sql).fetchall()


def test_build_writes_chunks_vectors_and_metadata(tmp_path: Path) -> None:
    _, _, out, emb = build(tmp_path)
    with closing(sqlite3.connect(out)) as con:
        assert get_meta(con, "embed_model") == "fake-embed"
        assert get_meta(con, "embed_dim") == "256"
        assert get_meta(con, "extra_sha256")
        assert SHA in (get_meta(con, "source:demo") or "")
        n = con.execute("select count(*) from chunks").fetchone()[0]
        assert n >= 2 and get_meta(con, "chunk_count") == str(n)
        assert len(load_vectors(con, "fake-embed", 256)) == n
        assert con.execute("select count(*) from chunks_fts").fetchone()[0] == n
    assert sum(len(c) for c in emb.document_calls) == n  # one embedding per chunk, once


# T1.3 on a built index
def test_every_chunk_row_has_its_metadata(tmp_path: Path) -> None:
    _, _, out, _ = build(tmp_path)
    rows = q(out, "select source, url, commit_sha, section_path from chunks")
    assert rows and all(all(col for col in row) for row in rows)
    assert {r[0] for r in rows} == {"demo", "extra"}


def test_blocked_sentence_and_heading_chunk_never_reach_the_index(tmp_path: Path) -> None:
    _, _, out, _ = build(tmp_path)
    for sql in (
        "select text || section_path from chunks",
        "select text || section_path from chunks_fts",
    ):
        assert not any("zorblax" in r[0].lower() for r in q(out, sql))
    kept = q(out, "select count(*) from chunks where text like '%Plain sentence%'")
    assert kept[0][0] >= 1  # the rest of the text is kept


def test_embedded_text_includes_the_section_path(tmp_path: Path) -> None:
    _, _, _, emb = build(tmp_path)
    assert any("Repo > Design" in t for call in emb.document_calls for t in call)


def test_rebuild_replaces_the_file(tmp_path: Path) -> None:
    sources, extra, out, _ = build(tmp_path)
    before = q(out, "select count(*) from chunks")[0][0]
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        build_index(
            sources_file=sources,
            extra_file=extra,
            out_path=out,
            embedder=FakeEmbedder(),
            blocklist=Blocklist(["zorblax"]),
            client=client,
        )
    assert q(out, "select count(*) from chunks")[0][0] == before


# T1.10
def test_fresh_index_has_no_problems(tmp_path: Path) -> None:
    sources, extra, out, _ = build(tmp_path)
    assert check_fresh(out, sources, extra) == []


def test_changed_commit_is_reported_with_a_rebuild_message(tmp_path: Path) -> None:
    sources, extra, out, _ = build(tmp_path)
    sources.write_text(sources.read_text().replace(SHA, "d" * 40))
    problems = check_fresh(out, sources, extra)
    assert problems and "demo" in problems[0]
    assert all("python -m app.retrieval.ingest" in p for p in problems)


def test_changed_file_list_is_reported(tmp_path: Path) -> None:
    sources, extra, out, _ = build(tmp_path)
    sources.write_text(sources.read_text().replace('["README.md"]', '["README.md", "B.md"]'))
    assert check_fresh(out, sources, extra)


def test_added_and_removed_sources_are_reported(tmp_path: Path) -> None:
    sources, extra, out, _ = build(tmp_path)
    sources.write_text(
        sources.read_text()
        + f'\n[[source]]\nname = "new"\nrepo = "O/n"\ncommit = "{SHA}"\nfiles = ["A.md"]\n'
    )
    assert any("new" in p for p in check_fresh(out, sources, extra))


def test_changed_extra_md_is_reported_by_hash(tmp_path: Path) -> None:
    sources, extra, out, _ = build(tmp_path)
    extra.write_bytes(b"# Extra\n\n## Known gaps\n\nA new fact.\n")
    problems = check_fresh(out, sources, extra)
    assert problems and "extra.md" in problems[0]


def test_extra_md_line_endings_do_not_change_the_hash(tmp_path: Path) -> None:
    sources, extra, out, _ = build(tmp_path)
    extra.write_bytes(b"# Extra\r\n\r\n## Known gaps\r\n\r\nA fixture fact.\r\n")
    assert check_fresh(out, sources, extra) == []


def test_touching_files_does_not_make_the_index_stale(tmp_path: Path) -> None:
    sources, extra, out, _ = build(tmp_path)
    extra.touch()
    sources.touch()
    assert check_fresh(out, sources, extra) == []


def test_missing_index_is_reported(tmp_path: Path) -> None:
    sources, extra, out = setup(tmp_path)
    problems = check_fresh(out, sources, extra)
    assert problems and "python -m app.retrieval.ingest" in problems[0]


# indexing settings: required for indexing only
def test_index_settings_need_key_and_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_EMBED_MODEL", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_EMBED_MODEL"):
        load_index_settings()
    monkeypatch.setenv("GEMINI_EMBED_MODEL", "some-embed-model")
    s = load_index_settings()
    assert s.gemini_embed_model == "some-embed-model"
    assert "test-key" not in repr(s)
    assert isinstance(s, IndexSettings)


def test_app_startup_does_not_need_the_embed_model(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.config import load_settings

    monkeypatch.delenv("GEMINI_EMBED_MODEL", raising=False)
    assert load_settings().gemini_model == "test-model"


# chunk export for labelling
def test_export_lists_id_section_path_and_first_line(tmp_path: Path) -> None:
    from app.retrieval.ingest import export_chunk_list

    _, _, out, _ = build(tmp_path)
    tsv = tmp_path / "chunks_to_label.tsv"
    n = export_chunk_list(out, tsv)
    lines = tsv.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "id\tsection_path\tfirst_line"
    assert len(lines) == n + 1 and n >= 2
    rows = [ln.split("\t") for ln in lines[1:]]
    assert all(len(r) == 3 and r[0] and r[1] and r[2] for r in rows)
    assert rows[0][0] == "demo-readme-md-00"


def test_export_flattens_tabs_and_truncates_long_first_lines(tmp_path: Path) -> None:
    from app.retrieval.ingest import export_chunk_list

    _, _, out, _ = build(tmp_path)
    with closing(sqlite3.connect(out)) as con, con:
        con.execute(
            "update chunks set text = ?, section_path = ? where rowid = 1",
            ("\n\n" + "word\tx " * 60, "A\tB"),
        )
    tsv = tmp_path / "x.tsv"
    export_chunk_list(out, tsv)
    first = tsv.read_text(encoding="utf-8").splitlines()[1].split("\t")
    assert len(first) == 3 and first[1] == "A B" and len(first[2]) <= 120
