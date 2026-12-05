"""Tavily web search with free-tier guardrails.

Guardrails:
- per-session call cap (avoid burning credits during eval loops),
- on-disk response cache keyed by a hash of the query (repeat queries are free
  until the cached result expires),
- top-N trimming.

`web_search(query)` is the deterministic entry point the graph's research node calls.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import config

@dataclass
class WebBudget:
    """Counts Tavily calls against TAVILY_MAX_CALLS_PER_SESSION.

    The app gives each browser session its own budget. Code that doesn't pass
    one shares a single budget for the whole process.
    """
    used: int = 0


_PROCESS_BUDGET = WebBudget()


class WebSearchError(Exception):
    """Raised when web search is unavailable or the call cap is reached."""


def _cache_path(query: str) -> Path:
    cache_dir = Path(config.WEB_CACHE_DIR)
    cache_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(query.strip().lower().encode("utf-8")).hexdigest()[:20]
    return cache_dir / f"{digest}.json"


def _read_cache(query: str) -> list[dict] | None:
    path = _cache_path(query)
    if path.exists():
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
            # Web answers are often about "latest"/"current" facts, so they expire.
            if time.time() - float(entry["ts"]) > config.WEB_CACHE_HOURS * 3600:
                path.unlink(missing_ok=True)
                return None
            return entry["results"]
        except (ValueError, TypeError, KeyError, OSError):
            return None
    return None


def _write_cache(query: str, results: list[dict]) -> None:
    try:
        _cache_path(query).write_text(
            # The file name is a hash; the question itself isn't stored.
            json.dumps({"ts": time.time(), "results": results}),
            encoding="utf-8",
        )
    except OSError:
        pass


def clear_cache() -> None:
    """Delete every saved web result."""
    cache_dir = Path(config.WEB_CACHE_DIR)
    if cache_dir.is_dir():
        for path in cache_dir.glob("*.json"):
            path.unlink(missing_ok=True)


def reset_call_counter() -> None:
    _PROCESS_BUDGET.used = 0


def web_search(query: str, max_results: int | None = None,
               use_cache: bool = True, budget: WebBudget | None = None) -> list[dict]:
    """Return [{title, url, snippet, score}] for `query`.

    Raises WebSearchError if web search is disabled, the key is missing, the call
    fails, or the session call cap is hit (cache hits don't count against the cap).
    """
    budget = budget or _PROCESS_BUDGET
    # Checked here as well as in the flow: when this is off, nothing may reach Tavily.
    if not config.ENABLE_WEB_SEARCH:
        raise WebSearchError("Web search is disabled (ENABLE_WEB_SEARCH=0).")
    max_results = max_results or config.TAVILY_MAX_RESULTS

    if use_cache:
        cached = _read_cache(query)
        if cached is not None:
            return cached[:max_results]

    if not config.TAVILY_API_KEY or not config.TAVILY_API_KEY.startswith("tvly-"):
        raise WebSearchError("No valid Tavily API key configured.")
    if budget.used >= config.TAVILY_MAX_CALLS_PER_SESSION:
        raise WebSearchError(
            f"Tavily session call cap reached ({config.TAVILY_MAX_CALLS_PER_SESSION})."
        )

    try:
        from tavily import TavilyClient

        client = TavilyClient(api_key=config.TAVILY_API_KEY)
        resp = client.search(
            query=query,
            max_results=max_results,
            search_depth="basic",          # 'basic' costs fewer credits than 'advanced'
            include_answer=False,
        )
    except Exception as exc:
        raise WebSearchError(f"Tavily search failed: {exc}") from exc

    budget.used += 1
    results = [
        {
            "title": r.get("title", ""),
            "url": r.get("url", ""),
            "snippet": r.get("content", ""),
            "score": float(r.get("score", 0.0)),
        }
        for r in resp.get("results", [])
    ]
    # Prefer higher-authority/higher-score results first.
    results.sort(key=lambda r: r["score"], reverse=True)
    _write_cache(query, results)
    return results[:max_results]
