"""Blocklist: drop chunks that contain a blocked term.

Terms come from the BLOCKLIST setting (comma-separated). Matching is whole-word and
case-insensitive, with an optional plural or possessive ending (s, 's). A multi-word term
matches across any whitespace. Terms are never printed or put in error messages: results
refer to a term by its 1-based number.

scrub() removes only the sentence containing a term (or the whole line for a table row, list
item, code line, or a sentence that cannot be isolated). Headings are left alone: a term in a
heading, section_path, path or url is handled by filter(), which drops the whole chunk.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass, field

from app.config import BlocklistSettings
from app.retrieval.chunk import Chunk


def parse_terms(raw: str) -> list[str]:
    """Split a comma-separated string, trim, drop empties and case-insensitive duplicates."""
    seen: set[str] = set()
    terms = []
    for part in raw.split(","):
        term = " ".join(part.split())
        if term and term.lower() not in seen:
            seen.add(term.lower())
            terms.append(term)
    return terms


def _pattern(term: str) -> re.Pattern[str]:
    words = r"\s+".join(re.escape(w) for w in term.split())
    return re.compile(rf"(?<!\w){words}(?:['\u2019]?s)?(?!\w)", re.IGNORECASE)


_LIST_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s")
_FENCE = ("```", "~~~")
_SENTENCE_END = re.compile(r"[.!?][*_)\"'\]\u201d\u2019]*(\s+)")
_TERMINATED = re.compile(r"[.!?][*_)\"'\]\u201d\u2019]*$")


@dataclass(frozen=True)
class Removal:
    terms: list[int]  # 1-based term numbers
    kind: str  # "sentence" or "line"
    text: str = field(repr=False)  # the removed text; contains the term, so never printed


@dataclass(frozen=True)
class ScrubResult:
    text: str
    removed: list[Removal]


@dataclass(frozen=True)
class Dropped:
    chunk: Chunk
    terms: list[int]  # 1-based numbers of the terms that matched


@dataclass(frozen=True)
class FilterResult:
    kept: list[Chunk]
    dropped: list[Dropped]


class Blocklist:
    def __init__(self, terms: list[str]) -> None:
        if not terms:
            raise ValueError("a blocklist needs at least one term")
        self._patterns = [_pattern(t) for t in terms]

    def __len__(self) -> int:
        return len(self._patterns)

    def __repr__(self) -> str:  # never show the terms
        return f"Blocklist({len(self)} terms)"

    def matches(self, text: str) -> list[int]:
        """1-based numbers of the terms found in text."""
        return [i for i, p in enumerate(self._patterns, 1) if p.search(text)]

    def redact(self, text: str) -> str:
        """Replace each blocked term in text with '[term #N]', for safe display."""
        for i, p in enumerate(self._patterns, 1):
            text = p.sub(f"[term #{i}]", text)
        return text

    def _spans(self, text: str) -> list[tuple[int, int]]:
        return [m.span() for p in self._patterns for m in p.finditer(text)]

    def _scrub_paragraph(self, text: str, removed: list[Removal]) -> str | None:
        """Remove blocked sentences from a paragraph. Returns None when nothing is left."""
        spans = self._spans(text)
        if not spans:
            return text
        sentences: list[tuple[int, int, str]] = []  # (start, end, separator after)
        pos = 0
        for m in _SENTENCE_END.finditer(text):
            sentences.append((pos, m.start(1), m.group(1)))
            pos = m.end(1)
        if pos < len(text):
            sentences.append((pos, len(text), ""))
        kept: list[tuple[str, str]] = []
        for start, end, sep in sentences:
            body = text[start:end]
            if not any(a < end and b > start for a, b in spans):
                kept.append((body, sep))
                continue
            if _TERMINATED.search(body.rstrip()):
                removed.append(Removal(self.matches(body), "sentence", body))
                continue
            lines = body.split("\n")  # cannot isolate the sentence: drop only its lines
            keep_lines = [ln for ln in lines if not self.matches(ln)]
            for ln in lines:
                if self.matches(ln):
                    removed.append(Removal(self.matches(ln), "line", ln))
            rest = "\n".join(keep_lines)
            if self.matches(rest) or not rest:  # a term split across lines: drop it all
                if rest:
                    removed.append(Removal(self.matches(body), "sentence", body))
                continue
            kept.append((rest, sep))
        if not kept:
            return None
        return "".join(b + s for b, s in kept[:-1]) + kept[-1][0]

    def scrub(self, text: str) -> ScrubResult:
        """Remove blocked sentences (or whole lines) from markdown text."""
        text = text.replace("\r\n", "\n")
        removed: list[Removal] = []
        out: list[str] = []
        para: list[str] = []
        in_fence = False

        def flush() -> None:
            if para:
                result = self._scrub_paragraph("\n".join(para), removed)
                if result is not None:
                    out.extend(result.split("\n"))
                para.clear()

        for line in text.split("\n"):
            stripped = line.strip()
            if stripped.startswith(_FENCE):
                flush()
                in_fence = not in_fence
                out.append(line)
            elif in_fence:
                hit = self.matches(line)
                if hit:
                    removed.append(Removal(hit, "line", line))
                else:
                    out.append(line)
            elif not stripped or _HEADING_RE.match(line):
                flush()
                out.append(line)
            elif stripped.startswith("|") or _LIST_RE.match(line):
                flush()
                hit = self.matches(line)
                if hit:
                    removed.append(Removal(hit, "line", line))
                else:
                    out.append(line)
            else:
                para.append(line)
        flush()
        result = "\n".join(out)
        if removed:
            result = re.sub(r"\n{3,}", "\n\n", result)
        return ScrubResult(result, removed)

    def scrubber(self, log: list[Removal] | None = None) -> Callable[[str], str]:
        """A text -> text function for chunk_doc; appends what it removes to `log`."""

        def run(text: str) -> str:
            result = self.scrub(text)
            if log is not None:
                log.extend(result.removed)
            return result.text

        return run

    def filter(self, chunks: list[Chunk]) -> FilterResult:
        """Drop chunks with a term in their text, section_path, path or url."""
        kept: list[Chunk] = []
        dropped: list[Dropped] = []
        for c in chunks:
            hit = self.matches("\n".join([c.text, c.section_path, c.path, c.url]))
            if hit:
                dropped.append(Dropped(c, hit))
            else:
                kept.append(c)
        return FilterResult(kept, dropped)


def load_blocklist() -> Blocklist:
    """Load BLOCKLIST through the app settings (environment, then backend/.env)."""
    terms = parse_terms(BlocklistSettings().blocklist.get_secret_value())
    if not terms:
        raise RuntimeError("BLOCKLIST is not set or empty; indexing needs it")
    return Blocklist(terms)
