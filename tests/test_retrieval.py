import sys
import types

import pytest

from langchain_core.documents import Document

import config
from src import retrieval
from src.retrieval import HybridRetriever, _tokenize


class FakeStore:
    def __init__(self, docs, scores):
        self._docs, self._scores = docs, scores

    def similarity_search_with_relevance_scores(self, query, k, filter=None):
        pairs = list(zip(self._docs, self._scores))
        if filter:
            key, val = next(iter(filter.items()))
            pairs = [(d, s) for d, s in pairs if d.metadata.get(key) == val]
        return pairs[:k]

    def similarity_search(self, query, k):
        return self._docs[:k]


class FakeKB:
    """Fake dense store + a simple token-overlap lexical_search (stands in for FTS5)."""
    def __init__(self, docs, scores):
        self.store = FakeStore(docs, scores)
        self._docs = docs

    def count(self):
        return len(self._docs)

    def lexical_search(self, query, k, modality=None):
        qs = set(_tokenize(query))
        scored = []
        for d in self._docs:
            if modality and d.metadata.get("modality") != modality:
                continue
            overlap = len(qs & set(_tokenize(d.page_content)))
            if overlap:
                scored.append((overlap, d))
        scored.sort(key=lambda t: t[0], reverse=True)
        return [d for _, d in scored[:k]]


def _doc(text, cid, modality="text"):
    return Document(page_content=text,
                    metadata={"chunk_id": cid, "source_file": "f.txt", "modality": modality})


@pytest.fixture(autouse=True)
def _reset_reranker():
    retrieval.release_reranker()


def test_tokenize():
    assert _tokenize("Hello, World! 42") == ["hello", "world", "42"]


def test_empty_kb_returns_empty():
    r = HybridRetriever(FakeKB([], []), use_reranker=False)
    assert r.retrieve("anything") == []


def test_hybrid_without_reranker_orders_results():
    docs = [_doc("robot payload eighty five kilograms", "c1"),
            _doc("battery life nine hours", "c2"),
            _doc("unrelated cooking recipe", "c3")]
    r = HybridRetriever(FakeKB(docs, [0.9, 0.5, 0.1]), use_reranker=False)
    out = r.retrieve("robot payload", k=2)
    assert len(out) == 2
    assert out[0].metadata["chunk_id"] == "c1"
    assert out[0].dense_score == 0.9


def test_modality_filter_scopes_results():
    docs = [_doc("robot payload spec", "c1", modality="text"),
            _doc("poster about research titles", "c2", modality="image")]
    r = HybridRetriever(FakeKB(docs, [0.6, 0.5]), use_reranker=False)
    out = r.retrieve("research title", k=5, modality="image")
    assert len(out) == 1
    assert out[0].metadata["chunk_id"] == "c2"


def test_modality_filter_falls_back_when_empty():
    docs = [_doc("only text here", "c1", modality="text")]
    r = HybridRetriever(FakeKB(docs, [0.6]), use_reranker=False)
    # No audio chunks -> falls back to open retrieval rather than returning nothing.
    out = r.retrieve("anything", k=5, modality="audio")
    assert len(out) == 1


def test_reranker_reorders(monkeypatch):
    class FakeCE:
        def __init__(self, name):
            pass

        def predict(self, pairs):
            # Probabilities, like the real model: longest text scores highest.
            return [min(1.0, len(t) / 100) for _, t in pairs]

    monkeypatch.setitem(sys.modules, "sentence_transformers",
                        types.SimpleNamespace(CrossEncoder=FakeCE))
    docs = [_doc("short", "c1"), _doc("a much longer passage of text here", "c2")]
    r = HybridRetriever(FakeKB(docs, [0.8, 0.2]), use_reranker=True)
    out = r.retrieve("query", k=2)
    assert out[0].metadata["chunk_id"] == "c2"  # longest reranked to top
    assert out[0].rerank_score is not None
    assert 0.0 <= out[0].score <= 1.0


def test_reranker_probability_is_used_unchanged(monkeypatch):
    """The model already applies a sigmoid. A second one turned 0.0 into 0.5."""
    class FakeCE:
        def __init__(self, name):
            pass

        def predict(self, pairs):
            return [0.998, 0.0]

    monkeypatch.setitem(sys.modules, "sentence_transformers",
                        types.SimpleNamespace(CrossEncoder=FakeCE))
    docs = [_doc("relevant", "c1"), _doc("irrelevant", "c2")]
    out = HybridRetriever(FakeKB(docs, [0.8, 0.2]), use_reranker=True).retrieve("q", k=2)
    assert [c.score for c in out] == [0.998, 0.0]


def test_search_failure_is_not_hidden():
    class BrokenStore:
        def similarity_search_with_relevance_scores(self, *a, **k):
            raise RuntimeError("search failed")

    kb = FakeKB([_doc("x", "c1")], [0.5])
    kb.store = BrokenStore()
    with pytest.raises(RuntimeError):
        HybridRetriever(kb, use_reranker=False).retrieve("x")


def test_refresh_rebuilds_index():
    docs = [_doc("alpha", "c1")]
    kb = FakeKB(docs, [0.5])
    r = HybridRetriever(kb, use_reranker=False)
    kb._docs = docs + [_doc("beta gamma", "c2")]
    kb.store._docs = kb._docs
    kb.store._scores = [0.5, 0.7]
    r.refresh()
    out = r.retrieve("beta", k=2)
    assert any(c.metadata["chunk_id"] == "c2" for c in out)
