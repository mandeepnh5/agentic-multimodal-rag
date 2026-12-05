import pytest

import config
from src.tools import web_search as ws


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WEB_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(config, "ENABLE_WEB_SEARCH", True)
    monkeypatch.setattr(config, "TAVILY_API_KEY", "tvly-test")
    monkeypatch.setattr(config, "TAVILY_MAX_RESULTS", 5)
    monkeypatch.setattr(config, "TAVILY_MAX_CALLS_PER_SESSION", 2)
    ws.reset_call_counter()


def _fake_tavily(monkeypatch, results):
    class FakeClient:
        def __init__(self, api_key=None): pass
        def search(self, **kwargs):
            return {"results": results}
    monkeypatch.setitem(__import__("sys").modules, "tavily",
                        type("m", (), {"TavilyClient": FakeClient}))


def test_disabled_never_calls_tavily_or_uses_the_cache(monkeypatch):
    ws._write_cache("q", [{"title": "cached"}])
    monkeypatch.setattr(config, "ENABLE_WEB_SEARCH", False)

    class NoCalls:
        def __init__(self, api_key=None):
            pytest.fail("Tavily must not be contacted")
    monkeypatch.setitem(__import__("sys").modules, "tavily",
                        type("m", (), {"TavilyClient": NoCalls}))
    for use_cache in (True, False):
        with pytest.raises(ws.WebSearchError, match="disabled"):
            ws.web_search("q", use_cache=use_cache)


def test_missing_key_raises(monkeypatch):
    monkeypatch.setattr(config, "TAVILY_API_KEY", "")
    with pytest.raises(ws.WebSearchError):
        ws.web_search("q", use_cache=False)


def test_search_sorts_and_caches(monkeypatch):
    _fake_tavily(monkeypatch, [
        {"title": "low", "url": "u1", "content": "c1", "score": 0.2},
        {"title": "high", "url": "u2", "content": "c2", "score": 0.9},
    ])
    out = ws.web_search("hello world", use_cache=True)
    assert out[0]["title"] == "high"  # sorted by score desc
    # second call hits cache (does not increment counter)
    ws._PROCESS_BUDGET.used = 999
    cached = ws.web_search("hello world", use_cache=True)
    assert cached[0]["title"] == "high"


def test_call_cap(monkeypatch):
    _fake_tavily(monkeypatch, [{"title": "t", "url": "u", "content": "c", "score": 1.0}])
    ws.web_search("q1", use_cache=False)
    ws.web_search("q2", use_cache=False)
    with pytest.raises(ws.WebSearchError):
        ws.web_search("q3", use_cache=False)  # cap = 2 reached


def test_tavily_exception_wrapped(monkeypatch):
    class BadClient:
        def __init__(self, api_key=None): pass
        def search(self, **k): raise RuntimeError("boom")
    monkeypatch.setitem(__import__("sys").modules, "tavily",
                        type("m", (), {"TavilyClient": BadClient}))
    with pytest.raises(ws.WebSearchError):
        ws.web_search("q", use_cache=False)


def test_corrupt_cache_ignored(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WEB_CACHE_DIR", str(tmp_path))
    path = ws._cache_path("q")
    path.write_text("not json")
    assert ws._read_cache("q") is None


def test_old_cache_entries_expire(monkeypatch):
    monkeypatch.setattr(config, "WEB_CACHE_HOURS", 1)
    ws._write_cache("latest version", [{"title": "t"}])
    assert ws._read_cache("latest version") == [{"title": "t"}]
    now = ws.time.time()
    monkeypatch.setattr(ws.time, "time", lambda: now + 2 * 3600)
    assert ws._read_cache("latest version") is None


def test_cache_doesnt_store_the_question_and_can_be_cleared():
    ws._write_cache("my private question", [{"title": "t"}])
    files = list(ws.Path(config.WEB_CACHE_DIR).glob("*.json"))
    assert len(files) == 1
    assert "private" not in files[0].read_text(encoding="utf-8")
    ws.clear_cache()
    assert not list(ws.Path(config.WEB_CACHE_DIR).glob("*.json"))


def test_expired_entries_are_deleted(monkeypatch):
    monkeypatch.setattr(config, "WEB_CACHE_HOURS", 1)
    ws._write_cache("q", [{"title": "t"}])
    now = ws.time.time()
    monkeypatch.setattr(ws.time, "time", lambda: now + 2 * 3600)
    assert ws._read_cache("q") is None
    assert not ws._cache_path("q").exists()


def test_each_session_has_its_own_limit(monkeypatch):
    _fake_tavily(monkeypatch, [{"title": "t", "url": "u", "content": "c", "score": 1.0}])
    first, second = ws.WebBudget(), ws.WebBudget()
    ws.web_search("q1", use_cache=False, budget=first)
    ws.web_search("q2", use_cache=False, budget=first)
    with pytest.raises(ws.WebSearchError, match="cap"):
        ws.web_search("q3", use_cache=False, budget=first)   # cap = 2 reached
    assert ws.web_search("q3", use_cache=False, budget=second)   # another tab still works
