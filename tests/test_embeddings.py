import sys
import types

import pytest

from src.errors import ModelError


def _stub_ollama(monkeypatch, capture):
    class FakeEmb:
        def __init__(self, model=None, base_url=None):
            pass

        def embed_documents(self, texts):
            capture.extend(texts)
            return [[0.0] for _ in texts]

        def embed_query(self, text):
            capture.append(text)
            return [0.0]

    monkeypatch.setitem(sys.modules, "langchain_ollama",
                        types.SimpleNamespace(OllamaEmbeddings=FakeEmb))


def _reset(monkeypatch):
    import src.embeddings as E
    monkeypatch.setattr(E, "_RAW", None)
    monkeypatch.setattr(E, "_PREFIXED", None)
    return E


def test_get_embeddings_cached(monkeypatch):
    E = _reset(monkeypatch)
    _stub_ollama(monkeypatch, [])
    assert E.get_embeddings() is E.get_embeddings()
    assert E.get_raw_embeddings() is E.get_raw_embeddings()


def test_prefixes_applied(monkeypatch):
    E = _reset(monkeypatch)
    cap: list[str] = []
    _stub_ollama(monkeypatch, cap)
    emb = E.get_embeddings()
    emb.embed_documents(["hello"])
    emb.embed_query("world")
    assert cap[0] == "search_document: hello"
    assert cap[1] == "search_query: world"


def test_raw_has_no_prefix(monkeypatch):
    E = _reset(monkeypatch)
    cap: list[str] = []
    _stub_ollama(monkeypatch, cap)
    E.get_raw_embeddings().embed_documents(["plain"])
    assert cap == ["plain"]


def test_embedding_failure_is_a_model_error():
    from src.embeddings import PrefixedEmbeddings

    def refuse(_):
        raise ConnectionError("connection refused")
    emb = PrefixedEmbeddings(types.SimpleNamespace(embed_documents=refuse, embed_query=refuse))
    with pytest.raises(ModelError):
        emb.embed_documents(["a"])
    with pytest.raises(ModelError):
        emb.embed_query("a")
