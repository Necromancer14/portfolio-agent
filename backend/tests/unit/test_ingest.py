from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from app.retrieval.ingest import (
    Source,
    drop_sections,
    fetch_extra,
    fetch_source,
    load_sources,
    raw_url,
)

SHA = "a" * 40
NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


def test_raw_url_uses_pinned_sha() -> None:
    assert (
        raw_url("Owner/repo", SHA, "docs/A.md")
        == f"https://raw.githubusercontent.com/Owner/repo/{SHA}/docs/A.md"
    )


def test_load_sources_reads_toml(tmp_path: Path) -> None:
    f = tmp_path / "sources.toml"
    f.write_text(
        f'[[source]]\nname = "s"\nrepo = "O/r"\ncommit = "{SHA}"\nfiles = ["README.md"]\n'
    )
    assert load_sources(f) == [Source(name="s", repo="O/r", commit=SHA, files=["README.md"])]


def test_drop_sections_removes_one_section_and_its_subsections() -> None:
    text = "# A\n\nkeep\n\n## Draft\n\nX% right\n\n### Sub\n\nmore\n\n## Next\n\nkeep too\n"
    assert drop_sections(text, ["Draft"]) == "# A\n\nkeep\n\n## Next\n\nkeep too\n"
    assert drop_sections(text, []) == text


def test_drop_sections_stops_when_the_heading_is_missing() -> None:
    with pytest.raises(ValueError, match="'Draft'"):
        drop_sections("# A\n\ntext\n", ["Draft"])


def test_fetch_source_applies_exclude_sections() -> None:
    src = Source(name="s", repo="O/r", commit=SHA, files=["A.md"], exclude_sections={"A.md": ["D"]})
    transport = httpx.MockTransport(lambda _: httpx.Response(200, text="# A\n\nok\n\n## D\n\nno\n"))
    with httpx.Client(transport=transport) as client:
        assert fetch_source(client, src)[0].text == "# A\n\nok\n\n"


def test_load_sources_rejects_unpinned_commit(tmp_path: Path) -> None:
    f = tmp_path / "sources.toml"
    f.write_text('[[source]]\nname = "s"\nrepo = "O/r"\ncommit = "main"\nfiles = ["a.md"]\n')
    with pytest.raises(ValueError, match="40-character"):
        load_sources(f)


def test_real_sources_file_is_valid() -> None:
    real = Path(__file__).resolve().parents[2] / "content" / "sources.toml"
    sources = load_sources(real)
    assert {s.name for s in sources} == {"portfolio", "invoice-desk", "feedback-agent"}
    portfolio = next(s for s in sources if s.name == "portfolio")
    assert portfolio.page_urls["index.html"].startswith("https://")


def test_fetch_source_records_metadata_and_sends_no_auth() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, text=f"body of {request.url.path}")

    src = Source(name="s", repo="O/r", commit=SHA, files=["README.md", "docs/A.md"])
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        docs = fetch_source(client, src, now=NOW)

    assert [d.path for d in docs] == ["README.md", "docs/A.md"]
    d = docs[1]
    assert d.source == "s"
    assert d.commit == SHA
    assert d.url == f"https://raw.githubusercontent.com/O/r/{SHA}/docs/A.md"
    assert d.view_url == f"https://github.com/O/r/blob/{SHA}/docs/A.md"
    assert d.fetched_at == NOW.isoformat()
    assert d.text == f"body of /O/r/{SHA}/docs/A.md"
    assert all("authorization" not in r.headers for r in seen)


def test_page_url_overrides_view_url_for_html() -> None:
    src = Source(
        name="s",
        repo="O/r",
        commit=SHA,
        files=["index.html"],
        page_urls={"index.html": "https://example.github.io/site/"},
    )
    transport = httpx.MockTransport(lambda r: httpx.Response(200, text="<html></html>"))
    with httpx.Client(transport=transport) as client:
        (doc,) = fetch_source(client, src, now=NOW)
    assert doc.view_url == "https://example.github.io/site/"


def test_fetch_source_fails_loudly_on_http_error() -> None:
    src = Source(name="s", repo="O/r", commit=SHA, files=["missing.md"])
    transport = httpx.MockTransport(lambda r: httpx.Response(404))
    with httpx.Client(transport=transport) as client:
        with pytest.raises(RuntimeError, match="missing.md"):
            fetch_source(client, src, now=NOW)


def test_fetch_extra_uses_content_hash_as_commit(tmp_path: Path) -> None:
    f = tmp_path / "extra.md"
    f.write_bytes(b"# Extra\n\n## Known gaps\n")
    doc = fetch_extra(f, now=NOW)
    assert doc.source == "extra"
    assert doc.path == "extra.md"
    assert doc.view_url.startswith("https://github.com/")
    assert doc.view_url.endswith("/backend/content/extra.md")
    assert doc.commit.startswith("sha256:") and len(doc.commit) == len("sha256:") + 64
    assert doc.text == "# Extra\n\n## Known gaps\n"
    f.write_bytes(b"# Extra\n\n## Known gaps\n\nchanged\n")
    assert fetch_extra(f, now=NOW).commit != doc.commit
