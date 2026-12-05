import config
import pytest

from src.tools.sufficiency import is_relevant, judge_sufficiency, keyword_coverage


def test_no_chunks_insufficient():
    v = judge_sufficiency([])
    assert not v.sufficient


def test_strong_match_sufficient(make_chunk):
    chunks = [make_chunk("a", score=0.9), make_chunk("b", score=0.6)]
    v = judge_sufficiency(chunks)
    assert v.sufficient
    assert v.support_count >= config.SUFFICIENCY_MIN_SUPPORT


def test_below_floor_insufficient(make_chunk):
    v = judge_sufficiency([make_chunk("a", score=0.01)])
    assert not v.sufficient and "floor" in v.reason.lower()


def test_ambiguous_band_insufficient(make_chunk):
    # top above floor but below high
    v = judge_sufficiency([make_chunk("a", score=0.2)])
    assert not v.sufficient


def test_key_words_count_even_when_the_reranker_scores_low(make_chunk):
    """The reranker scored this sign 0.076 though it holds the exact answer."""
    sign = make_chunk("Visitor Check-In\nWiFi network: AuroraGuest\n"
                      "WiFi password: AuroraGuest2024", score=0.076)
    v = judge_sufficiency([sign], "What is the visitor WiFi password?")
    assert v.sufficient and v.coverage == 1.0


@pytest.mark.parametrize("question,passage,expected", [
    ("What is the guest WiFi network?", "WiFi network: AuroraGuest", 1.0),   # inside a word
    ("How much does the SR-7 robot weigh?", "The SR-7 robot carries 85 kg.", 0.75),
    ("Who wrote Hamlet?", "The SR-7 robot carries 85 kg.", 0.0),
    ("?", "anything", 0.0),
])
def test_keyword_coverage(question, passage, expected):
    assert keyword_coverage(question, passage) == expected


def test_current_does_not_force_the_web(make_chunk):
    """"Our current leave policy" is about the user's own files."""
    v = judge_sufficiency([make_chunk("Staff get 27 days of leave.", score=0.95)],
                          "What is our current leave policy?")
    assert v.sufficient


def test_summary_questions_use_the_files(make_chunk):
    v = judge_sufficiency([make_chunk("x", score=0.0)], "Summarize the recording",
                          question_class="SUMMARY")
    assert v.sufficient


def test_is_relevant(make_chunk):
    q = "What is the leave policy?"
    for strict in (True, False):
        assert is_relevant(make_chunk("cooking recipe", score=0.5), "q", strict=strict)
        assert is_relevant(make_chunk("leave policy text", score=0.0), q, strict=strict)
        assert not is_relevant(make_chunk("cooking recipe", score=0.0), q, strict=strict)
        assert not is_relevant(make_chunk("anything at all", score=0.0), "?", strict=strict)


def test_without_web_results_near_misses_still_reach_the_model(make_chunk):
    """Speech recognition wrote "Cloud Code"; the question says "Claude Code"."""
    asr = make_chunk("Cloud Code is an agentic coding tool.", score=0.01)
    assert is_relevant(asr, "What is Claude Code?", strict=False)
    assert not is_relevant(asr, "What is Claude Code and where can you use it?", strict=True)
    talk = make_chunk("Today we are showing the robot.", score=0.01, modality="video")
    q = "What product is demonstrated in the video?"
    assert is_relevant(talk, q, strict=False, modality="video")
    assert not is_relevant(talk, q, strict=False)
