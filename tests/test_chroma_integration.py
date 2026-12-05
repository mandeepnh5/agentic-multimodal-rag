"""The knowledge base and search against the real Chroma database.

Embeddings are a simple deterministic stand-in (no Ollama needed), so these tests
check storage and search behaviour, not embedding quality. Skipped where Chroma
isn't installed (the CI job installs only the light test dependencies).
"""

import hashlib
import shutil

import pytest

pytest.importorskip("langchain_chroma")

from src.retrieval import HybridRetriever  # noqa: E402
from src.schema import make_document  # noqa: E402
from src.vectorstore import KnowledgeBase  # noqa: E402


class HashEmbeddings:
    """Same text, same vector; different text, a different vector."""

    def _vec(self, text):
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [b / 255 for b in digest[:16]]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


@pytest.fixture
def kb(tmp_path):
    base = KnowledgeBase(persist_dir=str(tmp_path / "kb"), collection="integration",
                         embeddings=HashEmbeddings())
    yield base
    base.close()


def _docs(source, texts, modality="text"):
    return [make_document(t, source_file=source, modality=modality, ordinal=i)
            for i, t in enumerate(texts)]


def test_add_search_replace_and_delete(kb):
    kb.add(_docs("handbook.txt", ["The SR-7 carries 85 kilograms.", "Offices in Rotterdam."]))
    kb.add(_docs("sign.png", ["WiFi password: AuroraGuest2024"], "image"))
    assert kb.count() == 3
    assert kb.source_stats() == [
        {"source_file": "handbook.txt", "modality": "text", "chunks": 2},
        {"source_file": "sign.png", "modality": "image", "chunks": 1}]

    hits = HybridRetriever(kb, use_reranker=False).retrieve("WiFi password", k=2)
    assert hits[0].metadata["source_file"] == "sign.png"

    kb.add(_docs("handbook.txt", ["Rewritten handbook."]))      # replaces the old version
    assert kb.count() == 2
    assert [d.page_content for d in kb.source_chunks("handbook.txt", 10)] == ["Rewritten handbook."]

    kb.delete_source("sign.png")
    assert kb.count() == 1 and kb.sources() == ["handbook.txt"]
    kb.clear()
    assert kb.count() == 0 and kb.sources() == []


def test_large_file_and_large_library(kb):
    """Chroma rejects one call with more than ~5,400 rows, and reading every id
    fails past ~32,000 chunks ("too many SQL variables")."""
    kb.add(_docs("big.txt", [f"row {i}" for i in range(6000)]))
    assert kb.count() == 6000
    assert HybridRetriever(kb, use_reranker=False).retrieve("row 5999", k=1)
    kb.delete_source("big.txt")
    assert kb.count() == 0


def test_chunks_come_back_in_reading_order(kb):
    kb.add(_docs("notes.txt", ["first", "second", "third"]))
    assert [d.page_content for d in kb.source_chunks("notes.txt", 2)] == ["first", "second"]


def test_close_releases_the_folder(tmp_path):
    folder = tmp_path / "kb2"
    base = KnowledgeBase(persist_dir=str(folder), collection="integration",
                         embeddings=HashEmbeddings())
    base.add(_docs("a.txt", ["hello"]))
    HybridRetriever(base, use_reranker=False).retrieve("hello")
    base.close()
    shutil.rmtree(folder)  # fails on Windows if any file were still open
