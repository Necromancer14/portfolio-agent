import sqlite3
from pathlib import Path

import pytest

from app.config import BlocklistSettings
from app.retrieval.blocklist import Blocklist, Removal, load_blocklist, parse_terms
from app.retrieval.chunk import Chunk, chunk_doc
from app.retrieval.ingest import RawDoc
from tests.conftest import has_real_blocklist


def make_chunk(text: str, cid: str = "c-00", section: str = "Sec") -> Chunk:
    return Chunk(
        id=cid,
        source="s",
        path="a.md",
        section_path=section,
        url="u",
        commit="c",
        fetched_at="t",
        text=text,
    )


def test_parse_terms_splits_trims_and_dedupes() -> None:
    assert parse_terms(" Alpha ,beta,, alpha ,  Gamma Delta ") == ["Alpha", "beta", "Gamma Delta"]
    assert parse_terms("") == []


# T1.4
def test_chunk_with_blocked_term_is_dropped() -> None:
    bl = Blocklist(["zorblax"])
    keep = make_chunk("Nothing to see.", "keep")
    drop = make_chunk("We worked with Zorblax last year.", "drop")
    result = bl.filter([keep, drop])
    assert result.kept == [keep]
    assert [d.chunk.id for d in result.dropped] == ["drop"]
    assert result.dropped[0].terms == [1]  # reported by number, never by text


def test_matching_is_whole_word_and_case_insensitive() -> None:
    bl = Blocklist(["Zorvex"])
    assert bl.matches("ZORVEX results") == [1]
    assert bl.matches("a zorvex.") == [1]
    assert bl.matches("zorvex-scale") == [1]
    assert bl.matches("the zorvexentre of it") == []
    assert bl.matches("prezorvex") == []
    assert bl.matches("prezorvexs") == []


def test_simple_plural_and_possessive_forms_match() -> None:
    bl = Blocklist(["Zorvex", "Acme Corp"])
    assert bl.matches("two zorvexs") == [1]
    assert bl.matches("Zorvex's roadmap") == [1]
    assert bl.matches("Zorvex\u2019s roadmap") == [1]
    assert bl.matches("the zorvexs' roadmap") == [1]
    assert bl.matches("acme corps and ZORVEXS") == [1, 2]
    assert bl.matches("zorvexss") == []
    assert bl.matches("zorvexsx") == []


def test_multi_word_terms_match_across_whitespace() -> None:
    bl = Blocklist(["Acme Corp"])
    assert bl.matches("by acme corp today") == [1]
    assert bl.matches("by ACME   corp") == [1]
    assert bl.matches("by acme\ncorp") == [1]
    assert bl.matches("acme corporation") == []
    assert bl.matches("acme") == []


def test_terms_with_regex_characters_are_literal() -> None:
    bl = Blocklist(["c++", "a.b"])
    assert bl.matches("we use c++ here") == [1]
    assert bl.matches("a.b") == [2]
    assert bl.matches("axb") == []


def test_term_numbers_follow_list_order() -> None:
    bl = Blocklist(["one", "two", "three"])
    assert bl.matches("three and one") == [1, 3]


def test_filter_also_checks_section_path_and_path() -> None:
    bl = Blocklist(["secretword"])
    in_section = make_chunk("clean", "x1", section="Secretword > Part")
    in_path = Chunk("x2", "s", "docs/secretword.md", "Sec", "u", "c", "t", "clean")
    clean = make_chunk("clean", "x3")
    result = bl.filter([in_section, in_path, clean])
    assert result.kept == [clean]
    assert [d.chunk.id for d in result.dropped] == ["x1", "x2"]


def test_redact_masks_terms_by_number() -> None:
    bl = Blocklist(["Zorblax", "Acme Corp"])
    assert bl.redact("Zorblax > acme  corp > ok") == "[term #1] > [term #2] > ok"


def test_empty_blocklist_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least one"):
        Blocklist([])


def test_load_blocklist_reads_env_and_never_echoes_terms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BLOCKLIST", "Zorblax, Acme Corp")
    bl = load_blocklist()
    assert len(bl) == 2
    assert "Zorblax" not in repr(bl) and "Zorblax" not in repr(BlocklistSettings())


def test_load_blocklist_fails_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BLOCKLIST", raising=False)
    with pytest.raises(RuntimeError, match="BLOCKLIST"):
        load_blocklist()


# T1.4 (revised): a blocked sentence or line is removed from the text before chunking.
def test_blocked_sentence_is_removed_and_the_rest_kept() -> None:
    bl = Blocklist(["zorblax"])
    text = "First is fine. We worked with Zorblax last year. Third is fine too."
    result = bl.scrub(text)
    assert result.text == "First is fine. Third is fine too."
    assert [(r.terms, r.kind) for r in result.removed] == [([1], "sentence")]


def test_no_fragment_of_the_term_survives() -> None:
    bl = Blocklist(["Acme Corp", "Dr. Smith", "zorblax"])
    text = (
        "Keep one. Built for Acme\nCorp in 2024. Keep two. Reviewed by Dr. Smith, who agreed. "
        "Keep three. The Zorblax's launch was late. Keep four."
    )
    cleaned = bl.scrub(text).text
    assert cleaned == "Keep one. Keep two. Keep three. Keep four."
    low = cleaned.lower()
    for fragment in ["acme", "corp", "smith", "zorblax"]:
        assert fragment not in low
    assert bl.matches(cleaned) == []


def test_bold_lead_sentence_is_isolated() -> None:
    bl = Blocklist(["zorblax"])
    text = "**Lead sentence.** Then Zorblax appears here. Then a safe one."
    assert bl.scrub(text).text == "**Lead sentence.** Then a safe one."


def test_table_row_list_item_and_code_line_are_removed_whole() -> None:
    bl = Blocklist(["zorblax"])
    text = (
        "| name | what |\n|---|---|\n| a | fine |\n| Zorblax | secret |\n| b | fine |\n\n"
        "- keep this\n- drop Zorblax here, however long it runs. Even two sentences.\n"
        "- keep too\n\n```\nsafe line\nuse zorblax here\n```\n"
    )
    result = bl.scrub(text)
    assert result.text == (
        "| name | what |\n|---|---|\n| a | fine |\n| b | fine |\n\n"
        "- keep this\n- keep too\n\n```\nsafe line\n```\n"
    )
    assert [r.kind for r in result.removed] == ["line", "line", "line"]


def test_sentence_without_end_punctuation_removes_only_its_line() -> None:
    bl = Blocklist(["zorblax"])
    text = "Safe line one.\nMentions Zorblax with no full stop\nSafe line three"
    assert bl.scrub(text).text == "Safe line one.\nSafe line three"


def test_headings_are_left_alone_and_the_chunk_is_dropped() -> None:
    bl = Blocklist(["zorblax"])
    body = " ".join(f"Plain sentence number {i:03d} is fine." for i in range(40))
    text = f"## Safe\n\n{body}\n\n## About Zorblax\n\n{body}\n\n## Other\n\n{body}"
    raw = RawDoc("s", "a.md", "raw", "c", "t", text, "https://example.com/a")
    assert "Zorblax" in bl.scrub(text).text  # scrub does not touch headings
    chunks = chunk_doc(raw, scrub=bl.scrubber())
    result = bl.filter(chunks)
    assert {c.section_path for c in result.kept} == {"Safe", "Other"}
    assert all(d.chunk.section_path == "About Zorblax" for d in result.dropped)


def test_text_without_terms_is_unchanged() -> None:
    bl = Blocklist(["zorblax"])
    text = "# T\n\nPlain. Text here.\n\n- a\n- b\n\n| x |\n|---|\n| 1 |\n"
    assert bl.scrub(text).text == text
    assert bl.scrub(text).removed == []


def test_removal_records_never_show_the_removed_text() -> None:
    bl = Blocklist(["zorblax"])
    removal = bl.scrub("Zorblax is here.").removed[0]
    assert "Zorblax" not in repr(removal)
    assert bl.redact(removal.text) == "[term #1] is here."


def test_scrubber_collects_removals() -> None:
    bl = Blocklist(["zorblax"])
    log: list[Removal] = []
    fn = bl.scrubber(log)
    assert fn("Zorblax. Fine.") == "Fine."
    assert len(log) == 1


# T1.5: scans the committed index with the real BLOCKLIST (GitHub secret in CI).
INDEX = Path(__file__).resolve().parents[2] / "content" / "index.sqlite"


def test_index_has_no_blocklisted_terms() -> None:
    if not has_real_blocklist():
        pytest.skip("BLOCKLIST is not set; set it (or the CI secret) to run T1.5")
    if not INDEX.exists():
        pytest.skip("content/index.sqlite does not exist yet (built in step 5)")
    bl = load_blocklist()
    con = sqlite3.connect(INDEX)
    try:
        rows = con.execute("select id, section_path, text from chunks").fetchall()
    finally:
        con.close()
    hits = [(r[0], bl.matches(" ".join(str(x) for x in r))) for r in rows]
    hits = [(cid, terms) for cid, terms in hits if terms]
    assert hits == [], f"blocklisted terms (by number) found in chunks: {hits}"
