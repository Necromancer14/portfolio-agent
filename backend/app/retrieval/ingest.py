"""Ingest and index build.

Pulls each public source at its pinned commit (no token), reads the local extra.md, chunks and
scrubs the text, embeds each chunk once, and writes one SQLite file (chunks, FTS5, vectors, and
metadata: source commits, extra.md hash, embedding model and dimension). check_fresh() compares
that metadata with sources.toml and extra.md by content, never by timestamp.

Run from backend/:  python -m app.retrieval.ingest         (rebuild the index)
                    python -m app.retrieval.ingest export  (chunk list to label)
"""

import hashlib
import json
import os
import re
import sqlite3
import tomllib
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import httpx

from app.retrieval import bm25, vectors
from app.retrieval.blocklist import Blocklist, Removal
from app.retrieval.chunk import _HEADING_RE, Chunk, chunk_doc, estimate_tokens

_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


@dataclass(frozen=True)
class Source:
    name: str
    repo: str  # "Owner/name"
    commit: str  # full 40-character sha
    files: list[str]
    page_urls: dict[str, str] = field(default_factory=dict)  # file -> live page, for html
    exclude_sections: dict[str, list[str]] = field(default_factory=dict)  # file -> headings


@dataclass(frozen=True)
class RawDoc:
    source: str
    path: str
    url: str
    commit: str
    fetched_at: str  # ISO 8601, UTC
    text: str
    view_url: str  # human-facing page that chunk urls and citations point to


def raw_url(repo: str, commit: str, path: str) -> str:
    return f"https://raw.githubusercontent.com/{repo}/{commit}/{path}"


def load_sources(path: Path) -> list[Source]:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    sources = []
    for entry in data["source"]:
        if not _SHA_RE.match(entry["commit"]):
            raise ValueError(
                f"source {entry['name']!r}: commit must be a 40-character sha, "
                f"got {entry['commit']!r}"
            )
        sources.append(
            Source(
                name=entry["name"],
                repo=entry["repo"],
                commit=entry["commit"],
                files=list(entry["files"]),
                page_urls=dict(entry.get("page_urls", {})),
                exclude_sections=dict(entry.get("exclude_sections", {})),
            )
        )
    return sources


def drop_sections(text: str, headings: list[str]) -> str:
    """Remove each named markdown section: its heading and everything up to the next heading of
    the same or a higher level. Raises ValueError when a heading is not found, so a renamed
    draft stops the build instead of slipping into the index."""
    for wanted in headings:
        out: list[str] = []
        level = 0  # level of the section being dropped, 0 when keeping
        found = in_fence = False
        for line in text.splitlines(keepends=True):
            if line.lstrip().startswith(("```", "~~~")):
                in_fence = not in_fence
            m = None if in_fence else _HEADING_RE.match(line.rstrip())
            if m and (not level or len(m.group(1)) <= level):
                level = len(m.group(1)) if m.group(2).strip() == wanted else 0
                found = found or bool(level)
            if not level:
                out.append(line)
        if not found:
            raise ValueError(f"exclude_sections: heading {wanted!r} not found")
        text = "".join(out)
    return text


def fetch_source(client: httpx.Client, source: Source, now: datetime | None = None) -> list[RawDoc]:
    """Fetch every file of a source at its pinned commit. Raises RuntimeError on any failure."""
    stamp = (now or datetime.now(UTC)).isoformat()
    docs = []
    for file in source.files:
        url = raw_url(source.repo, source.commit, file)
        try:
            response = client.get(url)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise RuntimeError(f"could not fetch {file} from {source.name} ({url}): {exc}") from exc
        docs.append(
            RawDoc(
                source=source.name,
                path=file,
                url=url,
                commit=source.commit,
                fetched_at=stamp,
                text=drop_sections(response.text, source.exclude_sections.get(file, [])),
                view_url=source.page_urls.get(
                    file, f"https://github.com/{source.repo}/blob/{source.commit}/{file}"
                ),
            )
        )
    return docs


# The page a visitor opens from a citation of extra.md: the file in the public repo.
EXTRA_VIEW_URL = (
    "https://github.com/Necromancer14/portfolio-agent/blob/main/backend/content/extra.md"
)


def fetch_extra(path: Path, now: datetime | None = None) -> RawDoc:
    """Read the local extra.md; its sha256 stands in for a commit."""
    raw = path.read_bytes().replace(b"\r\n", b"\n")  # same hash on Windows and Linux
    return RawDoc(
        source="extra",
        path="extra.md",
        url="content/extra.md",
        commit="sha256:" + hashlib.sha256(raw).hexdigest(),
        fetched_at=(now or datetime.now(UTC)).isoformat(),
        text=raw.decode("utf-8"),
        view_url=EXTRA_VIEW_URL,
    )


# ---------------------------------------------------------------- build the index

_REBUILD = "Rebuild the index: python -m app.retrieval.ingest (from backend/), then commit it."


@dataclass(frozen=True)
class BuildReport:
    chunks: int
    approx_tokens: int
    removals_by_term: dict[int, int]  # term number -> sentences or lines removed
    dropped: int  # chunks dropped whole (term in a heading, section_path, path or url)


def _embed_text(chunk: Chunk) -> str:
    """What gets embedded: the section path gives each chunk its context."""
    return f"{chunk.section_path}\n\n{chunk.text}"


def _sources_meta(source: Source) -> str:
    meta: dict[str, object] = {
        "repo": source.repo, "commit": source.commit, "files": source.files,
    }
    if source.exclude_sections:  # only when set, so other sources' metadata is unchanged
        meta["exclude_sections"] = source.exclude_sections
    return json.dumps(meta)


def build_index(
    *,
    sources_file: Path,
    extra_file: Path,
    out_path: Path,
    embedder: vectors.Embedder,
    blocklist: Blocklist,
    client: httpx.Client,
    now: datetime | None = None,
) -> BuildReport:
    sources = load_sources(sources_file)
    docs = [d for s in sources for d in fetch_source(client, s, now=now)]
    docs.append(fetch_extra(extra_file, now=now))

    removals: list[Removal] = []
    scrub = blocklist.scrubber(removals)
    chunks = [c for d in docs for c in chunk_doc(d, scrub=scrub)]
    result = blocklist.filter(chunks)
    kept = result.kept
    if not kept:
        raise RuntimeError("no chunks to index")
    vecs = embedder.embed_documents([_embed_text(c) for c in kept])

    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    try:
        bm25.create_tables(con)
        vectors.create_vector_tables(con)
        bm25.insert_chunks(con, kept)
        vectors.insert_vectors(
            con, embedder.model_id, embedder.dim, {c.id: v for c, v in zip(kept, vecs, strict=True)}
        )
        tokens = sum(estimate_tokens(c.text) for c in kept)
        with con:
            for s in sources:
                vectors.set_meta(con, f"source:{s.name}", _sources_meta(s))
            vectors.set_meta(con, "extra_sha256", docs[-1].commit.removeprefix("sha256:"))
            vectors.set_meta(con, "chunk_count", str(len(kept)))
            vectors.set_meta(con, "approx_tokens", str(tokens))
            vectors.set_meta(con, "token_estimate", "chars/4, approximate")
    finally:
        con.close()
    os.replace(tmp, out_path)

    by_term: dict[int, int] = {}
    for r in removals:
        for n in r.terms:
            by_term[n] = by_term.get(n, 0) + 1
    return BuildReport(len(kept), tokens, by_term, len(result.dropped))


def check_fresh(index_path: Path, sources_file: Path, extra_file: Path) -> list[str]:
    """Compare the index metadata with sources.toml and extra.md. Empty list means fresh."""
    if not index_path.exists():
        return [f"{index_path.name} does not exist. {_REBUILD}"]
    sources = {s.name: s for s in load_sources(sources_file)}
    problems: list[str] = []
    con = sqlite3.connect(index_path)
    try:
        for name, source in sources.items():
            stored = vectors.get_meta(con, f"source:{name}")
            if stored is None:
                problems.append(f"source {name!r} is not in the index. {_REBUILD}")
            elif json.loads(stored) != json.loads(_sources_meta(source)):
                problems.append(
                    f"source {name!r} changed (commit, file list or excluded sections) since the "
                    f"index was built. {_REBUILD}"
                )
        indexed = {
            str(k)[len("source:") :]
            for (k,) in con.execute("select key from meta where key like 'source:%'")
        }
        for name in sorted(indexed - sources.keys()):
            problems.append(f"source {name!r} was removed from sources.toml. {_REBUILD}")
        current = fetch_extra(extra_file).commit.removeprefix("sha256:")
        if vectors.get_meta(con, "extra_sha256") != current:
            problems.append(f"extra.md changed since the index was built. {_REBUILD}")
    finally:
        con.close()
    return problems


def export_chunk_list(index_path: Path, out_path: Path) -> int:
    """Write id, section_path and the first line of each chunk as a TSV for labelling."""

    def flat(text: str, limit: int) -> str:
        return " ".join(text.split())[:limit]

    con = sqlite3.connect(index_path)
    try:
        rows = con.execute("select id, section_path, text from chunks order by rowid").fetchall()
    finally:
        con.close()
    lines = ["id\tsection_path\tfirst_line"]
    for cid, section, text in rows:
        first = next((ln for ln in text.splitlines() if ln.strip()), "")
        lines.append(f"{cid}\t{flat(section, 200)}\t{flat(first, 120)}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(rows)


def main() -> None:
    import sys

    content = Path(__file__).resolve().parents[2] / "content"
    if sys.argv[1:] == ["export"]:
        n = export_chunk_list(content / "index.sqlite", content / "chunks_to_label.tsv")
        print(f"wrote {n} chunks to content/chunks_to_label.tsv")
        return
    from app.config import load_index_settings
    from app.retrieval.blocklist import load_blocklist

    settings = load_index_settings()
    embedder = vectors.GeminiEmbedder(
        settings.gemini_api_key.get_secret_value(), settings.gemini_embed_model
    )
    blocklist = load_blocklist()
    with httpx.Client(timeout=30) as client:
        report = build_index(
            sources_file=content / "sources.toml",
            extra_file=content / "extra.md",
            out_path=content / "index.sqlite",
            embedder=embedder,
            blocklist=blocklist,
            client=client,
        )
    print(f"indexed {report.chunks} chunks, about {report.approx_tokens} tokens (chars/4)")
    for n, count in sorted(report.removals_by_term.items()):
        print(f"blocklist term #{n}: {count} sentences or lines removed")
    print(f"chunks dropped whole by the blocklist: {report.dropped}")


if __name__ == "__main__":
    main()
