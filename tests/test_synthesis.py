import pytest

import config
from src import synthesis
from src.synthesis import Evidence


def test_compute_source_type():
    assert synthesis.compute_source_type({"Knowledge Base"}) == "Knowledge Base"
    assert synthesis.compute_source_type({"Internet"}) == "Internet"
    assert synthesis.compute_source_type({"Knowledge Base", "Internet"}) == "Both"
    assert synthesis.compute_source_type(set()) == "Knowledge Base"


def test_is_refusal():
    assert synthesis.is_refusal(config.REFUSAL_STRING)
    assert synthesis.is_refusal(config.REFUSAL_STRING + " The doc lacks it.")
    assert not synthesis.is_refusal("The answer is 42.")


KB = [Evidence("The SR-7 carries 85 kg.", "h.txt", "Knowledge Base", 0.9)]
WEB = [Evidence("external", "T — http://x", "Internet", 0.0)]


@pytest.mark.parametrize("kwargs,expected", [
    ({"groundedness": 0.8}, "High"),                       # clear match, grounded
    ({"groundedness": None}, "High"),                      # grounding not measurable
    ({"groundedness": 0.45}, "Medium"),                    # loosely grounded
    ({"groundedness": 0.2}, "Low"),                        # drifted from evidence
    ({"groundedness": 0.9, "sufficient": False}, "Low"),   # files didn't clearly match
    ({"groundedness": 0.9, "has_unsupported_numbers": True}, "Low"),
])
def test_confidence_rules(kwargs, expected):
    assert synthesis.compute_confidence(KB, False, False, **kwargs) == expected


def test_confidence_refusal_empty_and_web():
    assert synthesis.compute_confidence(KB, False, True) == "Low"
    assert synthesis.compute_confidence([], False, False) == "Low"
    assert synthesis.compute_confidence(WEB, True, False, groundedness=0.9) == "Medium"
    assert synthesis.compute_confidence(KB + WEB, True, False, groundedness=0.9) == "Medium"


def test_collect_sources_dedup():
    ev = [Evidence("a", "f.pdf (Page 1)", "Knowledge Base"),
          Evidence("b", "f.pdf (Page 1)", "Knowledge Base"),
          Evidence("c", "g.pdf (Page 2)", "Knowledge Base")]
    assert synthesis.collect_sources(ev) == ["f.pdf (Page 1)", "g.pdf (Page 2)"]


def test_kb_and_web_evidence_converters(make_chunk):
    ev = synthesis.kb_chunk_to_evidence(make_chunk("hello", page=3, source_file="r.pdf"))
    assert ev.origin == "Knowledge Base" and "r.pdf (Page 3)" == ev.citation
    web = synthesis.web_result_to_evidence({"title": "T", "url": "http://x", "snippet": "s"})
    assert web.origin == "Internet" and web.citation == "T — http://x"


def test_format_answer_block_full():
    ev = [Evidence("t", "r.pdf (Page 1)", "Knowledge Base", 0.8),
          Evidence("t2", "r.pdf (Page 1)", "Knowledge Base", 0.7)]
    out = synthesis.format_answer_block("The payload is 85 kg.", ev,
                                        {"Knowledge Base"}, used_web=False)
    assert out["source_type"] == "Knowledge Base"
    assert out["confidence"] == "High"
    assert out["sources"] == ["r.pdf (Page 1)"]
    assert "Answer: The payload is 85 kg." in out["rendered"]
    assert "Source Type: Knowledge Base" in out["rendered"]
    assert "Confidence: High" in out["rendered"]


def test_format_answer_block_refusal_has_no_sources():
    ev = [Evidence("t", "r.pdf (Page 1)", "Knowledge Base", 0.1)]
    out = synthesis.format_answer_block(config.REFUSAL_STRING, ev, {"Knowledge Base"}, False)
    assert out["refused"] is True
    assert out["sources"] == []
    assert out["confidence"] == "Low"


def test_build_context_block_numbers_entries():
    ev = [Evidence("first", "a (Page 1)", "Knowledge Base"),
          Evidence("second", "b — http://x", "Internet")]
    block = synthesis.build_context_block(ev)
    assert "[1] (source: a (Page 1))" in block
    assert "[2] (source: b — http://x)" in block
