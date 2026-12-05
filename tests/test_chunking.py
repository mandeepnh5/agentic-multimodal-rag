from src.chunking import _MAX_ATOMIC_CHARS, _recursive_split, chunk_documents


def test_atomic_categories_not_split(make_doc):
    big = "row " * 500
    doc = make_doc(big, category="Table")
    out = chunk_documents([doc], chunk_size=100)
    assert len(out) == 1
    assert out[0].page_content == big


def test_short_doc_passthrough(make_doc):
    doc = make_doc("short text", category="NarrativeText")
    out = chunk_documents([doc], chunk_size=100)
    assert len(out) == 1


def test_long_prose_is_split_with_unique_ids(make_doc):
    text = ". ".join(f"sentence number {i} here" for i in range(200))
    doc = make_doc(text, category="NarrativeText")
    out = chunk_documents([doc], chunk_size=120, chunk_overlap=20)
    assert len(out) > 1
    assert all(len(c.page_content) <= 200 for c in out)
    ids = [c.metadata["chunk_id"] for c in out]
    assert len(ids) == len(set(ids))  # ids unique


def test_recursive_split_hard_window():
    text = "x" * 1000  # no separators
    pieces = _recursive_split(text, size=100, overlap=0)
    assert all(len(p) <= 100 for p in pieces)
    assert "".join(pieces) == text


def test_long_ocr_text_is_split(make_doc):
    """Otherwise the embedding model silently ignores the end of the page."""
    text = " ".join(f"item{i} costs {i} euros." for i in range(700))
    out = chunk_documents([make_doc(text, category="OCR")], chunk_size=1000, chunk_overlap=100)
    assert len(out) > 10
    assert max(len(c.page_content) for c in out) < _MAX_ATOMIC_CHARS
    assert "item699" in out[-1].page_content


def test_long_table_is_split_between_rows_with_header(make_doc):
    rows = "\n".join(f"| item{i} | {i} |" for i in range(600))
    out = chunk_documents([make_doc(f"| Name | Price |\n| --- | --- |\n{rows}",
                                    category="Table")])
    assert len(out) > 1
    for c in out:
        lines = c.page_content.split("\n")
        assert lines[0] == "| Name | Price |"
        assert all(line.startswith("|") and line.endswith("|") for line in lines)
        assert len(c.page_content) <= _MAX_ATOMIC_CHARS
    assert sum(c.page_content.count("| item") for c in out) == 600


def test_oversized_atomic_text_is_still_split(make_doc):
    for text in ("word " * 2000, "| a | b |\n| --- | --- |\n| " + "x" * 9000 + " | y |"):
        out = chunk_documents([make_doc(text, category="Table")])
        assert len(out) > 1
        assert max(len(c.page_content) for c in out) <= _MAX_ATOMIC_CHARS


def test_split_keeps_full_stops():
    pieces = _recursive_split("First sentence here. Second sentence here. Third one", 25, 0)
    assert pieces == ["First sentence here.", "Second sentence here.", "Third one"]
