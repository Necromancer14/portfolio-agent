"""Ingest: pull each public source at its pinned commit (no token), plus the local extra.md."""

import hashlib
import re
import tomllib
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import httpx

_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


@dataclass(frozen=True)
class Source:
    name: str
    repo: str  # "Owner/name"
    commit: str  # full 40-character sha
    files: list[str]
    page_urls: dict[str, str] = field(default_factory=dict)  # file -> live page, for html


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
            )
        )
    return sources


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
                text=response.text,
                view_url=source.page_urls.get(
                    file, f"https://github.com/{source.repo}/blob/{source.commit}/{file}"
                ),
            )
        )
    return docs


def fetch_extra(path: Path, now: datetime | None = None) -> RawDoc:
    """Read the local extra.md; its sha256 stands in for a commit."""
    raw = path.read_bytes()
    return RawDoc(
        source="extra",
        path="extra.md",
        url="content/extra.md",
        commit="sha256:" + hashlib.sha256(raw).hexdigest(),
        fetched_at=(now or datetime.now(UTC)).isoformat(),
        text=raw.decode("utf-8"),
        view_url="content/extra.md",
    )
