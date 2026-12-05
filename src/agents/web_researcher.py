"""WebResearcher node — distills raw Tavily results into on-topic evidence.

The Tavily call itself is the deterministic WebSearchTool (run by the graph);
this node optionally selects/condenses the passages most relevant to the
question, preserving each source URL for citation. On any failure (or by default)
it returns the raw top results unchanged, so the web branch never crashes.
"""

from __future__ import annotations

import json
import re

import config

_JSON_ARR_RE = re.compile(r"\[.*\]", re.S)

_SYSTEM = (
    "You are an Open-Web Research Agent. You prefer official sites and reputable "
    "publications, extract only what answers the question, and always preserve the "
    "source URL/title for citation. Never include speculation."
)


def distill_web_results(question: str, raw_results: list[dict]) -> list[dict]:
    """Return the most relevant web results [{title, url, snippet, score}]."""
    if not raw_results:
        return []
    fallback = raw_results[: config.TAVILY_MAX_RESULTS]

    # Fast path (default): Tavily snippets are already query-relevant.
    if not config.LLM_WEB_DISTILL:
        return fallback

    try:
        from src.agents.llm import llm_complete

        compact = [
            {"i": i, "title": r.get("title", ""),
             "snippet": (r.get("snippet", "") or "")[:500]}
            for i, r in enumerate(raw_results)
        ]
        prompt = (
            "From the search results below, keep ONLY those relevant to the question and "
            "condense each snippet to the sentences that bear on it. Drop off-topic or "
            "speculative results. Return ONLY a JSON array of objects with keys "
            "i (the result's number) and snippet.\n\n"
            f"Question: {question}\n\nResults:\n{json.dumps(compact)}"
        )
        raw = llm_complete(prompt, system=_SYSTEM)
        match = _JSON_ARR_RE.search(raw or "")
        if not match:
            return fallback
        parsed = json.loads(match.group(0))
        # Title and URL always come from the real search result, so the model
        # can't invent a source.
        cleaned = [
            {**raw_results[o["i"]], "snippet": str(o["snippet"])}
            for o in parsed
            if isinstance(o, dict) and o.get("snippet")
            and type(o.get("i")) is int and 0 <= o["i"] < len(raw_results)
        ]
        return cleaned or fallback
    except Exception:
        return fallback
