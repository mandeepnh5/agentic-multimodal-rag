import sys
import types

import pytest

from langchain_core.documents import Document


class FakeChromaStore:
    """Minimal in-memory stand-in for langchain_chroma.Chroma."""
    def __init__(self, **kwargs):
        self._docs: dict[str, Document] = {}
        self._collection = types.SimpleNamespace(count=lambda: len(self._docs))

    def reset_collection(self):
        self._docs.clear()

    fail_on_call = None   # set to N to make the Nth add_documents() call fail

    def add_documents(self, docs, ids=None):
        self.batches = [*getattr(self, "batches", []), len(docs)]
        if self.fail_on_call == len(self.batches):
            raise RuntimeError("embedding server down")
        for d, i in zip(docs, ids):
            self._docs[i] = d

    def delete(self, ids=None, where=None):
        if ids is not None:
            for i in ids:
                self._docs.pop(i, None)
        if where:
            key, val = next(iter(where.items()))
            for i in [i for i, d in self._docs.items() if d.metadata.get(key) == val]:
                self._docs.pop(i, None)

    def get(self, *args, **kwargs):
        # What real Chroma does on a large collection; nothing may depend on it.
        raise RuntimeError("too many SQL variables")


@pytest.fixture
def kb(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "langchain_chroma",
                        types.SimpleNamespace(Chroma=lambda **k: FakeChromaStore(**k)))
    from src.vectorstore import KnowledgeBase
    # Real FTS5 lexical index in a temp dir; fake Chroma for the dense side.
    return KnowledgeBase(persist_dir=str(tmp_path / "kb"), embeddings=object())


def _doc(text, cid, source="f.txt", **extra):
    meta = {"chunk_id": cid, "source_file": source, "modality": "text", **extra}
    return Document(page_content=text, metadata=meta)


def test_add_and_count(kb):
    n = kb.add([_doc("a", "c1"), _doc("b", "c2")])
    assert n == 2
    assert kb.count() == 2


def test_reingest_replaces_source(kb):
    kb.add([_doc("old fact", "c1", source="f.txt")])
    kb.add([_doc("new fact one", "c2", source="f.txt"),
            _doc("new fact two", "c3", source="f.txt")])
    # Lexical store reflects the replacement (no stale 'old' chunk).
    assert kb.lexical.count() == 2
    hits = [d.page_content for d in kb.lexical_search("fact", k=10)]
    assert "old fact" not in hits
    assert set(hits) == {"new fact one", "new fact two"}


def test_lexical_search_bm25(kb):
    kb.add([_doc("the sr7 robot has a payload of 85 kilograms", "c1"),
            _doc("rotterdam office working hours nine to five", "c2")])
    hits = kb.lexical_search("payload kilograms", k=5)
    assert hits and hits[0].metadata["chunk_id"] == "c1"


def test_lexical_modality_filter(kb):
    kb.add([_doc("poster about research titles", "c1", source="p.png", modality="image"),
            _doc("robot payload text", "c2", source="t.txt", modality="text")])
    hits = kb.lexical_search("research robot", k=5, modality="image")
    assert [h.metadata["chunk_id"] for h in hits] == ["c1"]


def test_sources_distinct(kb):
    kb.add([_doc("a", "c1", source="x.txt"), _doc("b", "c2", source="y.txt")])
    assert kb.sources() == ["x.txt", "y.txt"]


def test_clear(kb):
    kb.add([_doc("a", "c1")])
    kb.clear()
    assert kb.count() == 0
    assert kb.lexical.count() == 0
    assert kb.sources() == []


def test_add_empty_returns_zero(kb):
    assert kb.add([]) == 0


def test_failed_update_keeps_the_old_version(kb):
    kb.add([_doc("old fact", "c1"), _doc("unchanged", "c2")])
    kb.store.batches, kb.store.fail_on_call = [], 1
    with pytest.raises(RuntimeError):
        kb.add([_doc("new fact", "c3"), _doc("unchanged", "c2")])
    assert sorted(kb.store._docs) == ["c1", "c2"]
    assert [d.page_content for d in kb.lexical_search("fact", k=5)] == ["old fact"]


def test_partly_stored_update_is_undone(kb):
    kb.add([_doc("old", "old-1")])
    kb.store.batches, kb.store.fail_on_call = [], 2  # first batch works, second fails
    with pytest.raises(RuntimeError):
        kb.add([_doc(f"new {i}", f"n{i}") for i in range(1500)])
    assert list(kb.store._docs) == ["old-1"]


def test_large_files_are_stored_in_batches(kb):
    assert kb.add([_doc(f"row {i}", f"c{i}") for i in range(2500)]) == 2500
    assert kb.store.batches == [1000, 1000, 500]
    assert kb.count() == kb.lexical.count() == 2500


def test_reingest_removes_stale_vectors(kb):
    kb.add([_doc("a", "c1"), _doc("b", "c2")])
    kb.add([_doc("a", "c1")])
    assert list(kb.store._docs) == ["c1"]


def test_delete_one_source(kb):
    kb.add([_doc("a", "c1", source="x.txt"), _doc("b", "c2", source="y.txt")])
    kb.delete_source("x.txt")
    assert list(kb.store._docs) == ["c2"]
    assert kb.source_stats() == [{"source_file": "y.txt", "modality": "text", "chunks": 1}]


def test_lexical_index_is_safe_across_threads(kb):
    from concurrent.futures import ThreadPoolExecutor

    def work(i):
        kb.lexical.add([_doc(f"fact {i}", f"t{i}", source=f"{i}.txt")])
        return len(kb.lexical.search("fact", k=100)) > 0

    with ThreadPoolExecutor(8) as pool:
        assert all(pool.map(work, range(60)))
    assert kb.lexical.count() == 60


def test_close_releases_files(kb, tmp_path):
    import shutil

    closed = []
    kb.store._client = types.SimpleNamespace(close=lambda: closed.append(True))
    kb.close()
    assert closed == [True]
    shutil.rmtree(tmp_path / "kb")  # fails on Windows if lexical.db is still open


def test_delete_removes_vectors_the_keyword_index_lost(kb):
    kb.add([_doc("a", "c1", source="x.txt")])
    kb.lexical.clear()  # simulate the two stores getting out of step
    kb.delete_source("x.txt")
    assert kb.count() == 0


def test_invalid_collection_name_is_a_clear_error(monkeypatch, tmp_path):
    from src.errors import PipelineError
    from src.vectorstore import KnowledgeBase

    monkeypatch.setitem(sys.modules, "langchain_chroma",
                        types.SimpleNamespace(Chroma=lambda **k: FakeChromaStore(**k)))
    with pytest.raises(PipelineError, match="3-512 characters"):
        KnowledgeBase(persist_dir=str(tmp_path), collection="t", embeddings=object())


def test_media_copies_follow_the_library(kb, tmp_path):
    audio = tmp_path / "talk.wav"
    audio.write_bytes(b"RIFFdata")
    kb.add([_doc("hello", "c1", source="talk.wav")])
    kb.save_media(str(audio))
    assert kb.media_path("talk.wav").read_bytes() == b"RIFFdata"
    kb.delete_source("talk.wav")
    assert kb.media_path("talk.wav") is None
    kb.save_media(str(audio))
    kb.clear()
    assert kb.media_path("talk.wav") is None and not kb.media_dir.exists()
