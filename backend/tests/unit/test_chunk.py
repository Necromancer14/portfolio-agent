import re

from app.retrieval.chunk import (
    MAX_TOKENS,
    MIN_TOKENS,
    Chunk,
    chunk_doc,
    estimate_tokens,
    html_to_markdown,
)
from app.retrieval.ingest import RawDoc

SHA = "b" * 40
VIEW = f"https://github.com/O/r/blob/{SHA}/a.md"


def para(tokens: int, tag: str) -> str:
    """Plain prose of about `tokens` estimated tokens, in short sentences."""
    sentence = "Sentence {tag} number {i:03d} is plain."  # 31 chars, plus a space
    n = tokens * 4 // 32 + 1
    return " ".join(sentence.format(tag=tag, i=i) for i in range(n))


def doc(text: str, path: str = "a.md", view_url: str = VIEW) -> RawDoc:
    return RawDoc(
        source="s",
        path=path,
        url="raw",
        commit=SHA,
        fetched_at="2026-01-01T00:00:00+00:00",
        text=text,
        view_url=view_url,
    )


def check_sizes(chunks: list[Chunk]) -> None:
    """T1.2 rule: every chunk MIN..MAX tokens, except the final chunk of a document."""
    by_doc: dict[tuple[str, str], list[Chunk]] = {}
    for c in chunks:
        by_doc.setdefault((c.source, c.path), []).append(c)
    for group in by_doc.values():
        for c in group:
            assert estimate_tokens(c.text) <= MAX_TOKENS, c.id
        for c in group[:-1]:
            assert estimate_tokens(c.text) >= MIN_TOKENS, c.id


def test_estimate_tokens_is_chars_over_four() -> None:
    assert estimate_tokens("a" * 400) == 100
    assert estimate_tokens("a" * 401) == 101


# T1.1
def test_splits_on_headings_with_section_paths() -> None:
    text = (
        "# Title\n\n## Alpha\n\n" + para(350, "a")
        + "\n\n### Alpha one\n\n" + para(350, "b")
        + "\n\n## Beta\n\n" + para(350, "c")
    )
    chunks = chunk_doc(doc(text))
    assert [c.section_path for c in chunks] == [
        "Title > Alpha",
        "Title > Alpha > Alpha one",
        "Title > Beta",
    ]
    assert "Sentence b number" not in chunks[0].text
    assert chunks[1].text.startswith("### Alpha one")
    check_sizes(chunks)


def test_table_stays_in_one_chunk() -> None:
    rows = "\n".join(f"| row{i} | value {i} with some words in it |" for i in range(30))
    table = "| name | value |\n|---|---|\n" + rows
    text = "## Data\n\n" + para(500, "a") + "\n\n" + table + "\n\n" + para(400, "b")
    chunks = chunk_doc(doc(text))
    lines = table.splitlines()
    holders = [c for c in chunks if lines[0] in c.text]
    assert len(holders) == 1
    assert all(line in holders[0].text for line in lines)
    check_sizes(chunks)


def test_heading_inside_code_fence_is_not_a_heading() -> None:
    text = "## Real\n\n```bash\n# not a heading\nls\n```\n\n" + para(350, "a")
    chunks = chunk_doc(doc(text))
    assert len(chunks) == 1
    assert chunks[0].section_path == "Real"


def test_small_sections_merge_to_reach_minimum() -> None:
    text = "## One\n\n" + para(60, "a") + "\n\n## Two\n\n" + para(60, "b")
    chunks = chunk_doc(doc(text))
    assert len(chunks) == 1
    assert "## One" in chunks[0].text and "## Two" in chunks[0].text
    assert chunks[0].section_path == "One"


# T1.2
def test_long_section_is_split_with_overlap() -> None:
    text = "## Long\n\n" + para(1700, "a")
    chunks = chunk_doc(doc(text))
    assert len(chunks) >= 3
    check_sizes(chunks)
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        tail = " ".join(prev.text.split()[-4:])
        assert tail in " ".join(nxt.text.split()[:80])  # about 50 tokens of overlap
        assert estimate_tokens(nxt.text) <= MAX_TOKENS


def test_short_chunk_is_filled_by_splitting_the_next_block() -> None:
    items = "\n".join(f"- item {i:03d} with a handful of plain words" for i in range(40))
    text = "## One\n\n" + para(250, "a") + "\n\n## Two\n\n" + items
    assert 400 < estimate_tokens(items) < MAX_TOKENS
    chunks = chunk_doc(doc(text))
    check_sizes(chunks)
    assert "## Two" in chunks[0].text  # heading moved in with the start of its list


def test_a_chunk_of_only_headings_is_not_emitted() -> None:
    assert chunk_doc(doc("# Extra facts\n\n## Known gaps\n")) == []
    chunks = chunk_doc(doc("# Extra\n\n## Known gaps\n\nA real fact.\n"))
    assert len(chunks) == 1 and "A real fact." in chunks[0].text


def test_tiny_document_is_one_short_final_chunk() -> None:
    chunks = chunk_doc(doc("# Tiny\n\nJust a line.\n"))
    assert len(chunks) == 1
    check_sizes(chunks)


# T1.3
def test_metadata_ids_and_anchors() -> None:
    text = "## Alpha\n\n" + para(350, "a") + "\n\n### Alpha one!\n\n" + para(350, "b")
    chunks = chunk_doc(doc(text, path="docs/My Doc.md"))
    ids = [c.id for c in chunks]
    assert len(set(ids)) == len(ids)
    assert ids == [c.id for c in chunk_doc(doc(text, path="docs/My Doc.md"))]  # stable
    assert all(re.fullmatch(r"[a-z0-9-]+", i) for i in ids)
    for c in chunks:
        assert c.source == "s" and c.commit == SHA and c.section_path and c.text
        assert c.path == "docs/My Doc.md"
        assert c.fetched_at == "2026-01-01T00:00:00+00:00"
    assert chunks[0].url == VIEW + "#alpha"
    assert chunks[1].url == VIEW + "#alpha-one"


def test_text_before_any_heading_gets_the_file_path_as_section() -> None:
    chunks = chunk_doc(doc("Intro text before any heading.\n\n## Later\n\n" + para(350, "a")))
    assert chunks[0].section_path == "a.md"
    assert chunks[0].url == VIEW


# HTML
HTML = """<html><head><style>.x{color:red}</style><title>T</title></head><body>
<script>var D=[];</script><nav><a href="#work">Work</a></nav>
<section id="work"><h2 class="sec-title">Work</h2><p>Intro <b>bold</b> text.</p>
<article id="case1"><h3>Case</h3><ul><li>one</li><li>two</li></ul>
<table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></table></article></section>
<section id="patterns"><h2>Patterns</h2>
<div id="pinfo"><h3 id="pt-title"></h3><h4>Practices I follow</h4></div></section>
<script>(function(){var D=[{"k": "doc", "tab": "Document AI", "title": "Doc extraction",
"n": [["Ingest", "text"], ["Review", "person"]], "e": [[0, 1, 0]],
"p": ["practice one"], "a": "applied here", "s": ["scale one"], "h": true,
"u": "use text"}];
function x(){}})();</script></body></html>"""


def test_html_to_markdown_structure() -> None:
    md = html_to_markdown(HTML)
    assert "## Work {#work}" in md
    assert "### Case {#case1}" in md
    assert "Intro bold text." in md
    assert "- one" in md and "- two" in md
    assert "| A | B |" in md and "| --- | --- |" in md and "| 1 | 2 |" in md
    assert "color:red" not in md and "var D" not in md and md.count("Practices I follow") == 1


def test_html_patterns_data_is_rendered() -> None:
    md = html_to_markdown(HTML)
    for expected in ["### Doc extraction", "use text", "practice one", "scale one", "applied here"]:
        assert expected in md
    assert "Ingest" in md and "Review" in md


def test_html_chunks_use_page_url_and_ids() -> None:
    page = "https://example.github.io/site/"
    chunks = chunk_doc(doc(HTML, path="index.html", view_url=page))
    assert chunks[0].url == page + "#work"
    assert chunks[0].section_path == "Work"


def test_a_slider_card_label_stays_with_its_own_card() -> None:
    # "In production, Oz" above the next card's title once read as the end of Workbay's card.
    html = (
        '<ul><li><p class="dk-tag">Own project</p><h3>Workbay</h3><p>My platform.</p></li>'
        '<li><p class="dk-tag">In production, Oz</p><h3>COI agent</h3><p>Emails.</p></li></ul>'
    )
    assert html_to_markdown(html).split("\n\n") == [
        "### Workbay", "Own project", "My platform.",
        "### COI agent", "In production, Oz", "Emails.\n",
    ]
