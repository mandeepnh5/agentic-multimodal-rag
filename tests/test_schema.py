import pytest

from src import schema


def test_make_document_drops_none_and_sets_required():
    d = schema.make_document("hi", source_file="a.pdf", modality="pdf", ordinal=2)
    assert d.page_content == "hi"
    assert d.metadata["source_file"] == "a.pdf"
    assert d.metadata["modality"] == "pdf"
    assert "page" not in d.metadata  # None dropped
    assert d.metadata["chunk_id"].startswith("a.pdf:2:")


def test_make_document_includes_page_and_timestamps_and_extra():
    d = schema.make_document("x", source_file="v.mp4", modality="video", ordinal=0,
                             t_start=12.3, t_end=18.0, extra={"table_idx": 1})
    assert d.metadata["t_start"] == 12.3
    assert d.metadata["t_end"] == 18.0
    assert d.metadata["table_idx"] == 1


def test_chunk_id_is_stable():
    a = schema.make_chunk_id("f", 1, "text")
    b = schema.make_chunk_id("f", 1, "text")
    c = schema.make_chunk_id("f", 2, "text")
    assert a == b and a != c


@pytest.mark.parametrize("meta,expected", [
    ({"source_file": "r.pdf", "page": 12}, "r.pdf (Page 12)"),
    ({"source_file": "a.mp3", "t_start": 734}, "a.mp3 (12:14)"),
    ({"source_file": "d.mp4", "t_start": 63, "t_end": 78}, "d.mp4 (01:03 – 01:18)"),
    ({"source_file": "i.png"}, "i.png"),
    ({"source_file": "long.mp3", "t_start": 3661}, "long.mp3 (1:01:01)"),
])
def test_format_citation(meta, expected):
    assert schema.format_citation(meta) == expected


def test_sanitize_metadata_coerces_and_drops():
    out = schema.sanitize_metadata({"a": 1, "b": None, "c": [1, 2], "d": "x", "e": True})
    assert out == {"a": 1, "c": "[1, 2]", "d": "x", "e": True}
