"""QueryAnalyst node — turns a raw question into a structured retrieval plan.

A regex pre-pass (src.prompts) supplies a reliable question_class and realtime
flag; one optional LLM call enriches it with entities + an expanded query. If the
LLM output can't be parsed, we degrade gracefully to the heuristic result.
"""

from __future__ import annotations

import json
import re

from src.prompts import classify_question, needs_realtime

_JSON_RE = re.compile(r"\{.*\}", re.S)

_SYSTEM = (
    "You are a Query Understanding Specialist. You dissect a question before any "
    "search runs so the retriever and answerer never waste a step. "
    "'latest/current/today' implies live web data."
)


def _heuristic(question: str) -> dict:
    return {
        "intent": "information_retrieval",
        "entities": [],
        "question_class": classify_question(question),
        "expected_answer_type": "text",
        "needs_realtime": needs_realtime(question),
        "expanded_query": question.strip(),
    }


def _parse(raw: str, question: str) -> dict:
    base = _heuristic(question)
    match = _JSON_RE.search(raw or "")
    if not match:
        return base
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return base
    out = dict(base)
    if isinstance(data.get("entities"), list):
        out["entities"] = [str(e) for e in data["entities"]][:12]
    if data.get("expanded_query"):
        out["expanded_query"] = str(data["expanded_query"])
    if data.get("intent"):
        out["intent"] = str(data["intent"])
    if data.get("expected_answer_type"):
        out["expected_answer_type"] = str(data["expected_answer_type"])
    # Never let the LLM downgrade the realtime signal the heuristic raised.
    # `is True`, because a model may return the string "false", which is truthy.
    out["needs_realtime"] = base["needs_realtime"] or data.get("needs_realtime") is True
    return out


def run_query_analysis(question: str) -> dict:
    """Return the structured plan dict for `question`.

    Fast path (default): regex heuristic only — no LLM call, ~halves the call
    count. Set LLM_QUERY_ANALYSIS=1 to enrich entities/expanded-query.
    """
    import config

    if not config.LLM_QUERY_ANALYSIS:
        return _heuristic(question)
    try:
        from src.agents.llm import llm_complete

        prompt = (
            "Analyze this question and return ONLY a JSON object with keys: intent, "
            "entities (array of strings), question_class, expected_answer_type, "
            "needs_realtime (boolean), expanded_query (a search-optimized rewrite). "
            "No prose, no code fences.\n\n"
            f"Question: {question}"
        )
        return _parse(llm_complete(prompt, system=_SYSTEM), question)
    except Exception:
        return _heuristic(question)
