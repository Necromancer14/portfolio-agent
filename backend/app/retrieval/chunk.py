"""Structure-aware chunking.

Markdown is split on H1 to H3 headings, with tables and code fences kept whole. Chunks aim
for 300 to 600 tokens (estimated as chars / 4, so approximate): small sections merge until
they reach the minimum, long sections are split at block or sentence boundaries with a
50-token overlap. index.html is first converted to the same markdown shape.
"""

from __future__ import annotations

import json
import re
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # ingest imports this module, so import it for type checking only
    from app.retrieval.ingest import RawDoc

MIN_TOKENS = 300
MAX_TOKENS = 600
OVERLAP_TOKENS = 50
_STRUCTURE_LEVELS = 3  # headings H1 to H3 shape section_path and force splits


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    path: str
    section_path: str
    url: str  # view_url#anchor
    commit: str
    fetched_at: str
    text: str


def estimate_tokens(text: str) -> int:
    """Approximate token count: characters / 4, rounded up. No tokenizer dependency."""
    return -(-len(text) // 4)


def _slug(text: str) -> str:
    """GitHub-style heading anchor."""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"[*`_~]", "", text.lower())
    text = re.sub(r"[^\w\s-]", "", text)
    return re.sub(r"\s+", "-", text.strip())


def _id_slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


# ---------------------------------------------------------------- html -> markdown

_VOID = {"br", "img", "hr", "input", "meta", "link", "source", "wbr", "col", "area"}
_SKIP_TAGS = {"script", "style", "svg", "head", "template", "noscript", "button", "nav", "canvas"}
_SKIP_IDS = {"pgraph", "pinfo"}
_BLOCK = {
    "p", "div", "section", "article", "header", "footer", "main", "ul", "ol", "details",
    "summary", "figure", "figcaption", "blockquote", "pre", "dl", "dt", "dd", "aside", "body",
}  # fmt: skip
_CARD_LABEL = "dk-tag"  # a slider card's label ("In production, Oz"), placed above its title
_HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}


def _render_patterns(data: list[dict[str, object]]) -> str:
    parts = []
    for d in data:
        flow = " -> ".join(f"{a} ({b})" for a, b in d.get("n", []))  # type: ignore[attr-defined]
        lines = [f"### {d.get('title', '')}", str(d.get("u", ""))]
        if flow:
            lines.append(f"Flow: {flow}")
        lines.append("Practices I follow\n\n" + "\n".join(f"- {x}" for x in d.get("p", [])))  # type: ignore[attr-defined]
        lines.append(
            "At larger scale, I would add\n\n" + "\n".join(f"- {x}" for x in d.get("s", []))  # type: ignore[attr-defined]
        )
        lines.append(f"Applied in: {d.get('a', '')}")
        parts.append("\n\n".join(x for x in lines if x))
    return "\n\n".join(parts)


def _extract_patterns(html: str) -> str:
    """The patterns section is filled by script from a JSON array `var D=[...]`."""
    for m in re.finditer(r"var D=\[", html):
        try:
            data, _ = json.JSONDecoder().raw_decode(html, m.end() - 1)
            if data:
                return _render_patterns(data)
        except (ValueError, TypeError, AttributeError):
            continue
    return ""


class _Html2Md(HTMLParser):
    def __init__(self, patterns: str) -> None:
        super().__init__()
        self.out: list[str] = []
        self.buf: list[str] = []
        self.patterns = patterns
        self.skip = 0
        self.stack: list[tuple[str, str]] = []  # (tag, id)
        self.heading: tuple[int, str] | None = None
        self.in_li = False
        self.last_li = False
        self.rows: list[list[str]] | None = None
        self.cell: list[str] | None = None
        self.in_label = False
        self.label = ""  # kept until its card's title is written, so it never ends another card

    def _anchor(self) -> str:
        for tag, ident in reversed(self.stack):
            if ident and tag in {"section", "article"}:
                return ident
        return ""

    def _flush(self) -> None:
        text = " ".join("".join(self.buf).split())
        self.buf = []
        if text:
            self.out.append(text)
            self.last_li = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: v or "" for k, v in attrs}
        if self.skip:
            if tag not in _VOID:
                self.skip += 1
            return
        if tag in _SKIP_TAGS or a.get("aria-hidden") == "true" or a.get("id") in _SKIP_IDS:
            self._flush()
            if a.get("id") == "pinfo" and self.patterns:
                self.out.append(self.patterns)
            if tag not in _VOID:
                self.skip = 1
            return
        if tag in _VOID:
            if tag == "br":
                self.buf.append(" ")
            return
        self.stack.append((tag, a.get("id", "")))
        if tag in _HEADINGS:
            self._flush()
            self.heading = (_HEADINGS[tag], a.get("id", "") or self._anchor())
        elif tag == "li":
            self._flush()
            self.in_li = True
        elif tag == "table":
            self._flush()
            self.rows = []
        elif tag == "tr" and self.rows is not None:
            self.rows.append([])
        elif tag in {"td", "th"} and self.rows is not None:
            self.cell = []
        elif tag in _BLOCK:
            self._flush()
            self.in_label = _CARD_LABEL in a.get("class", "").split()

    def handle_endtag(self, tag: str) -> None:
        if self.skip:
            self.skip -= 1
            return
        if tag in _VOID:
            return
        while self.stack and self.stack[-1][0] != tag:
            self.stack.pop()
        if self.stack:
            self.stack.pop()
        if tag in _HEADINGS and self.heading:
            text = " ".join("".join(self.buf).split())
            self.buf = []
            level, ident = self.heading
            self.heading = None
            if text:
                self.out.append("#" * level + " " + text + (f" {{#{ident}}}" if ident else ""))
                self.last_li = False
                if self.label:
                    self.out.append(self.label)
                    self.label = ""
        elif tag == "li":
            text = " ".join("".join(self.buf).split())
            self.buf = []
            self.in_li = False
            if text:
                if self.last_li:
                    self.out[-1] += "\n- " + text
                else:
                    self.out.append("- " + text)
                self.last_li = True
        elif tag in {"td", "th"} and self.cell is not None and self.rows:
            self.rows[-1].append(" ".join("".join(self.cell).split()).replace("|", "/"))
            self.cell = None
        elif tag == "table" and self.rows is not None:
            self._emit_table(self.rows)
            self.rows = None
        elif tag in _BLOCK and self.in_label:
            self.label = " ".join("".join(self.buf).split())
            self.buf = []
            self.in_label = False
        elif tag in _BLOCK:
            self._flush()

    def _emit_table(self, rows: list[list[str]]) -> None:
        rows = [r for r in rows if any(r)]
        if not rows:
            return
        width = max(len(r) for r in rows)
        lines = ["| " + " | ".join(r + [""] * (width - len(r))) + " |" for r in rows]
        lines.insert(1, "| " + " | ".join(["---"] * width) + " |")
        self.out.append("\n".join(lines))
        self.last_li = False

    def handle_data(self, data: str) -> None:
        if self.skip:
            return
        (self.cell if self.cell is not None else self.buf).append(data)


def html_to_markdown(html: str) -> str:
    parser = _Html2Md(_extract_patterns(html))
    parser.feed(html)
    parser.close()
    parser._flush()
    return "\n\n".join(parser.out) + "\n"


# ---------------------------------------------------------------- markdown -> chunks

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)(?:\s*\{#([A-Za-z0-9_-]+)\})?\s*$")


@dataclass
class _Atom:
    text: str
    kind: str  # "heading" | "text" | "table" | "code"
    sep: str  # separator placed before this atom when joined to the previous one
    path: str  # section path in force for this atom
    anchor: str
    level: int = 0  # for headings


def _blocks(text: str) -> list[tuple[str, str]]:
    """Split markdown into (kind, text) blocks; fences and tables stay whole."""
    blocks: list[tuple[str, str]] = []
    para: list[str] = []
    table: list[str] = []
    fence: list[str] | None = None

    def end_para() -> None:
        if para:
            blocks.append(("text", "\n".join(para)))
            para.clear()

    def end_table() -> None:
        if table:
            blocks.append(("table", "\n".join(table)))
            table.clear()

    for line in text.splitlines():
        stripped = line.strip()
        if fence is not None:
            fence.append(line)
            if stripped.startswith(("```", "~~~")):
                blocks.append(("code", "\n".join(fence)))
                fence = None
            continue
        if stripped.startswith(("```", "~~~")):
            end_para()
            end_table()
            fence = [line]
        elif _HEADING_RE.match(line):
            end_para()
            end_table()
            blocks.append(("heading", line))
        elif stripped.startswith("|"):
            end_para()
            table.append(line)
        elif not stripped:
            end_para()
            end_table()
        else:
            end_table()
            para.append(line)
    if fence is not None:
        blocks.append(("code", "\n".join(fence)))
    end_para()
    end_table()
    return blocks


def _split_text(text: str) -> list[tuple[str, str]]:
    """Break an oversized block into (separator, piece) at sentence and line ends."""
    parts = re.split(r"((?<=[.!?])\s+|\n)", text)
    pieces: list[tuple[str, str]] = []
    sep = ""
    for i, part in enumerate(parts):
        if i % 2:
            sep = "\n" if "\n" in part else " "
        elif part:
            pieces.append((sep, part))
            sep = ""
    out: list[tuple[str, str]] = []
    limit = MAX_TOKENS * 4 // 2
    for sep, piece in pieces:  # a single huge sentence: cut at words
        while len(piece) > limit:
            cut = piece.rfind(" ", 0, limit)
            cut = cut if cut > 0 else limit
            out.append((sep, piece[:cut]))
            piece, sep = piece[cut:].lstrip(), " "
        out.append((sep, piece))
    return out


def _atoms(text: str) -> list[_Atom]:
    stack: dict[int, tuple[str, str]] = {}
    atoms: list[_Atom] = []

    def path() -> str:
        return " > ".join(t for _, (t, _a) in sorted(stack.items()))

    def anchor() -> str:
        return stack[max(stack)][1] if stack else ""

    for kind, block in _blocks(text):
        if kind == "heading":
            m = _HEADING_RE.match(block)
            assert m
            level, title, ident = len(m.group(1)), m.group(2).strip(), m.group(3)
            if level <= _STRUCTURE_LEVELS:
                for deeper in [k for k in stack if k >= level]:
                    del stack[deeper]
                stack[level] = (title, ident or _slug(title))
                head = f"{m.group(1)} {title}"
                atoms.append(_Atom(head, "heading", "\n\n", path(), anchor(), level))
            else:
                atoms.append(_Atom(f"{m.group(1)} {title}", "text", "\n\n", path(), anchor()))
        elif kind == "text" and estimate_tokens(block) > MAX_TOKENS:
            for i, (sep, piece) in enumerate(_split_text(block)):
                atoms.append(_Atom(piece, "text", "\n\n" if i == 0 else sep, path(), anchor()))
        else:
            atoms.append(_Atom(block, kind, "\n\n", path(), anchor()))
    return atoms


def _join(atoms: list[_Atom], prefix: str = "") -> str:
    text = prefix
    for i, a in enumerate(atoms):
        text += a.text if (i == 0 and not prefix) else a.sep + a.text
    return text


def _overlap_tail(atoms: list[_Atom]) -> str:
    """About OVERLAP_TOKENS of trailing prose, cut at a word boundary. Never from a table,
    code block or heading."""
    last = atoms[-1]
    if last.kind != "text":
        return ""
    tail = last.text[-OVERLAP_TOKENS * 4 :]
    if len(tail) < len(last.text):
        tail = tail.split(None, 1)[1] if len(tail.split(None, 1)) > 1 else ""
    return tail


def chunk_markdown(doc: RawDoc, markdown: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    file_slug = _id_slug(doc.path)

    def emit(atoms: list[_Atom], prefix: str) -> None:
        body = next((a for a in atoms if a.kind != "heading"), None)
        if body is None:  # headings only: nothing to retrieve
            return
        n = len(chunks)
        chunks.append(
            Chunk(
                id=f"{_id_slug(doc.source)}-{file_slug}-{n:02d}",
                source=doc.source,
                path=doc.path,
                section_path=body.path or doc.path,
                url=doc.view_url + (f"#{body.anchor}" if body.anchor else ""),
                commit=doc.commit,
                fetched_at=doc.fetched_at,
                text=_join(atoms, prefix),
            )
        )

    cur: list[_Atom] = []
    prefix = ""
    queue = deque(_atoms(markdown))
    while queue:
        atom = queue.popleft()
        if cur:
            cur_text = _join(cur, prefix)
            if (
                atom.kind == "heading"
                and atom.level <= _STRUCTURE_LEVELS
                and estimate_tokens(cur_text) >= MIN_TOKENS
            ):
                emit(cur, prefix)
                cur, prefix = [], ""
            elif estimate_tokens(cur_text + atom.sep + atom.text) > MAX_TOKENS:
                if estimate_tokens(cur_text) < MIN_TOKENS and atom.kind == "text":
                    pieces = _split_text(atom.text)
                    if len(pieces) > 1:  # fill the short chunk from the start of this block
                        queue.extendleft(
                            _Atom(t, "text", atom.sep if i == 0 else sep, atom.path, atom.anchor)
                            for i, (sep, t) in reversed(list(enumerate(pieces)))
                        )
                        continue
                carry: list[_Atom] = []
                if cur[-1].kind == "heading" and len(cur) > 1:  # keep a heading with its body
                    carry = [cur.pop()]
                tail = _overlap_tail(cur)
                emit(cur, prefix)
                cur, prefix = carry, ""
                fits = estimate_tokens(tail + atom.sep + atom.text) <= MAX_TOKENS
                if not carry and tail and fits:
                    prefix = tail
        cur.append(atom)
    if cur:
        emit(cur, prefix)
    return chunks


def chunk_doc(doc: RawDoc, scrub: Callable[[str], str] | None = None) -> list[Chunk]:
    """Chunk a document. `scrub` (for example the blocklist) runs on the markdown text
    before it is split, so removed text never reaches a chunk."""
    md = html_to_markdown(doc.text) if doc.path.endswith((".html", ".htm")) else doc.text
    return chunk_markdown(doc, scrub(md) if scrub else md)
