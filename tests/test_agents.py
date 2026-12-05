import pytest

import config
from src.agents import answer_synthesizer as ans
from src.agents import query_analyst as qa
from src.agents import web_researcher as wr
from src.errors import ModelError


# ── QueryAnalyst ──────────────────────────────────────────────────────────────

def test_heuristic_plan():
    plan = qa._heuristic("Who founded it?")
    assert plan["question_class"] == "WHO"
    assert plan["needs_realtime"] is False


def test_query_analysis_fast_path_skips_llm(monkeypatch):
    monkeypatch.setattr(config, "LLM_QUERY_ANALYSIS", False)

    def boom(*a, **k):
        raise AssertionError("LLM should not be called on the fast path")
    monkeypatch.setattr("src.agents.llm.llm_complete", boom)
    plan = qa.run_query_analysis("Who founded Aurora?")
    assert plan["question_class"] == "WHO"


def test_run_query_analysis_merges_json(monkeypatch):
    monkeypatch.setattr(config, "LLM_QUERY_ANALYSIS", True)
    monkeypatch.setattr("src.agents.llm.llm_complete",
                        lambda *a, **k: '{"entities": ["Aurora"], "expanded_query": "Aurora founders", "intent": "lookup"}')
    plan = qa.run_query_analysis("Who founded Aurora?")
    assert plan["entities"] == ["Aurora"]
    assert plan["expanded_query"] == "Aurora founders"
    assert plan["question_class"] == "WHO"  # heuristic preserved


def test_run_query_analysis_realtime_not_downgraded(monkeypatch):
    monkeypatch.setattr(config, "LLM_QUERY_ANALYSIS", True)
    monkeypatch.setattr("src.agents.llm.llm_complete", lambda *a, **k: '{"needs_realtime": false}')
    plan = qa.run_query_analysis("What is the latest news?")
    assert plan["needs_realtime"] is True  # heuristic True wins


def test_run_query_analysis_bad_json_falls_back(monkeypatch):
    monkeypatch.setattr(config, "LLM_QUERY_ANALYSIS", True)
    monkeypatch.setattr("src.agents.llm.llm_complete", lambda *a, **k: "not json at all")
    plan = qa.run_query_analysis("When was it built?")
    assert plan["question_class"] == "WHEN"


def test_run_query_analysis_exception_falls_back(monkeypatch):
    monkeypatch.setattr(config, "LLM_QUERY_ANALYSIS", True)

    def boom(*a, **k):
        raise RuntimeError("llm down")
    monkeypatch.setattr("src.agents.llm.llm_complete", boom)
    plan = qa.run_query_analysis("List the offices")
    assert plan["question_class"] == "LIST"


# ── WebResearcher ──────────────────────────────────────────────────────────────

def test_distill_empty():
    assert wr.distill_web_results("q", []) == []


def test_distill_fast_path_skips_llm(monkeypatch):
    monkeypatch.setattr(config, "LLM_WEB_DISTILL", False)

    def boom(*a, **k):
        raise AssertionError("LLM should not be called on the fast path")
    monkeypatch.setattr("src.agents.llm.llm_complete", boom)
    raw = [{"title": "T", "url": "u", "snippet": "s", "score": 0.5}]
    assert wr.distill_web_results("q", raw) == raw[:config.TAVILY_MAX_RESULTS]


def test_distill_parses_json(monkeypatch):
    monkeypatch.setattr(config, "LLM_WEB_DISTILL", True)
    monkeypatch.setattr("src.agents.llm.llm_complete",
                        lambda *a, **k: '[{"i": 0, "snippet": "relevant bit"}]')
    raw = [{"title": "T", "url": "u", "snippet": "long", "score": 0.5}]
    out = wr.distill_web_results("q", raw)
    assert out == [{"title": "T", "url": "u", "snippet": "relevant bit", "score": 0.5}]


def test_distill_cannot_invent_sources(monkeypatch):
    monkeypatch.setattr(config, "LLM_WEB_DISTILL", True)
    monkeypatch.setattr("src.agents.llm.llm_complete", lambda *a, **k: (
        '[{"i": 0, "title": "Fake", "url": "https://invented.example", "snippet": "ok"},'
        ' {"i": 7, "url": "https://invented.example", "snippet": "no such result"},'
        ' {"i": true, "snippet": "not a number"}]'))
    raw = [{"title": "Real", "url": "https://real.example", "snippet": "s", "score": 0.5}]
    out = wr.distill_web_results("q", raw)
    assert [(r["title"], r["url"]) for r in out] == [("Real", "https://real.example")]


def test_distill_no_json_falls_back(monkeypatch):
    monkeypatch.setattr(config, "LLM_WEB_DISTILL", True)
    monkeypatch.setattr("src.agents.llm.llm_complete", lambda *a, **k: "junk")
    raw = [{"title": "T", "url": "u", "snippet": "s", "score": 0.5}]
    assert wr.distill_web_results("q", raw) == raw[:config.TAVILY_MAX_RESULTS]


def test_distill_exception_falls_back(monkeypatch):
    monkeypatch.setattr(config, "LLM_WEB_DISTILL", True)

    def boom(*a, **k):
        raise RuntimeError("x")
    monkeypatch.setattr("src.agents.llm.llm_complete", boom)
    raw = [{"title": "T", "url": "u", "snippet": "s", "score": 0.5}]
    assert wr.distill_web_results("q", raw) == raw


# ── AnswerSynthesizer ────────────────────────────────────────────────────────────

def test_synthesize_empty_context_refuses():
    assert ans.synthesize_answer_body("q", "   ", "WHAT") == config.REFUSAL_STRING


def test_synthesize_returns_body(monkeypatch):
    monkeypatch.setattr(ans, "llm_complete", lambda *a, **k: "The payload is 85 kg.")
    assert ans.synthesize_answer_body("q", "[1] context", "WHAT") == "The payload is 85 kg."


def test_synthesize_model_failure_is_an_error_not_a_refusal(monkeypatch):
    def boom(*a, **k):
        raise ModelError("Ollama is down")
    monkeypatch.setattr(ans, "llm_complete", boom)
    with pytest.raises(ModelError):
        ans.synthesize_answer_body("q", "[1] ctx", "WHAT")


def test_query_analysis_string_false_is_not_true(monkeypatch):
    monkeypatch.setattr(config, "LLM_QUERY_ANALYSIS", True)
    monkeypatch.setattr("src.agents.llm.llm_complete",
                        lambda *a, **k: '{"needs_realtime": "false"}')
    assert qa.run_query_analysis("Who founded Aurora?")["needs_realtime"] is False
