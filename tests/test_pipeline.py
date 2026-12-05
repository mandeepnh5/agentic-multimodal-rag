import types

import pytest

from src.errors import IngestError
from src.pipeline import Pipeline, get_pipeline


class FakeKB:
    def __init__(self):
        self.added = []
        self._sources = []

    def add(self, chunks):
        self.added.extend(chunks)
        return len(chunks)

    def clear(self):
        self.added = []

    def sources(self):
        return self._sources

    def count(self):
        return len(self.added)


class FakeRetriever:
    def __init__(self):
        self.refreshed = 0

    def refresh(self):
        self.refreshed += 1


def _pipe():
    return Pipeline(kb=FakeKB(), retriever=FakeRetriever())


def test_ingest(monkeypatch):
    monkeypatch.setattr("src.pipeline.load_any", lambda p: ["d1", "d2"])
    monkeypatch.setattr("src.pipeline.chunk_documents", lambda docs: ["c1", "c2", "c3"])
    pipe = _pipe()
    summary = pipe.ingest("/x/handbook.pdf")
    assert summary["filename"] == "handbook.pdf"
    assert summary["modality"] == "pdf"
    assert summary["n_chunks"] == 3
    assert pipe.retriever.refreshed == 1


def test_ingest_many_collects_errors(monkeypatch):
    def fake_load(p):
        if "bad" in p:
            raise IngestError("nope")
        return ["d"]
    monkeypatch.setattr("src.pipeline.load_any", fake_load)
    monkeypatch.setattr("src.pipeline.chunk_documents", lambda docs: ["c"])
    pipe = _pipe()
    out = pipe.ingest_many(["/ok.txt", "/bad.txt"])
    assert out[0]["n_chunks"] == 1
    assert "error" in out[1]


def test_ask_empty_raises():
    with pytest.raises(ValueError):
        _pipe().ask("   ")


def test_ask_returns_structured(monkeypatch):
    fake_state = types.SimpleNamespace(
        answer="42", sources=["f.pdf (Page 1)"], source_type="Knowledge Base",
        confidence="High", refused=False, rendered="Answer: 42",
        decision="sufficient", used_web=False, analysis={"question_class": "WHAT"},
        context_texts=["ctx"], context_citations=["f.pdf (Page 1)"], trace=["t"],
        evidence=[], web_error="", unsupported_numbers=[])
    monkeypatch.setattr("src.flow.run_flow", lambda retriever, q, **k: fake_state)
    out = _pipe().ask("What is x?")
    assert out["answer"] == "42"
    assert out["source_type"] == "Knowledge Base"
    assert out["contexts"] == ["ctx"]
    assert "latency_sec" in out


def test_clear_and_helpers():
    pipe = _pipe()
    pipe.kb.added = ["a"]
    pipe.clear()
    assert pipe.chunk_count() == 0
    assert pipe.sources() == []


def test_get_pipeline_singleton(monkeypatch):
    import src.pipeline as P
    monkeypatch.setattr(P, "_PIPELINE", None)
    monkeypatch.setattr(P, "Pipeline", lambda: "INSTANCE")
    assert get_pipeline() == "INSTANCE"
    assert get_pipeline() == "INSTANCE"  # cached


def test_only_one_heavy_model_in_memory(monkeypatch):
    """Ingest drops the reranker first; asking drops Whisper first."""
    calls = []
    monkeypatch.setattr("src.pipeline.release_reranker", lambda: calls.append("drop reranker"))
    monkeypatch.setattr("src.pipeline.release_model", lambda: calls.append("drop whisper"))
    monkeypatch.setattr("src.pipeline.load_any", lambda p: calls.append("load") or ["d"])
    monkeypatch.setattr("src.pipeline.chunk_documents", lambda docs: ["c"])
    pipe = _pipe()
    pipe.ingest("talk.mp3")
    assert calls == ["drop reranker", "load"]

    def fake_flow(retriever, q, **kwargs):
        calls.append("query")
        raise RuntimeError("stop here")
    monkeypatch.setattr("src.flow.run_flow", fake_flow)
    with pytest.raises(RuntimeError):
        pipe.ask("What is x?")
    assert calls[2:] == ["drop whisper", "query"]


def test_file_with_no_text_is_an_error(monkeypatch):
    """A blank image must not look like a successful upload."""
    monkeypatch.setattr("src.pipeline.load_any", lambda p: [])
    with pytest.raises(IngestError, match="No readable text"):
        _pipe().ingest("blank.png")


def test_ingest_returns_notes(monkeypatch):
    from src.errors import add_note

    def load(p):
        add_note("Speech couldn't be transcribed.")
        add_note("Speech couldn't be transcribed.")  # repeats are dropped
        return ["d"]
    monkeypatch.setattr("src.pipeline.load_any", load)
    monkeypatch.setattr("src.pipeline.chunk_documents", lambda docs: ["c"])
    assert _pipe().ingest("a.mp4")["notes"] == ["Speech couldn't be transcribed."]
    add_note("outside an ingest")  # only logged; must not fail


def test_delete_source_and_stats():
    pipe = _pipe()
    deleted = []
    pipe.kb.delete_source = deleted.append
    pipe.kb.source_stats = lambda: [{"source_file": "a", "modality": "text", "chunks": 1}]
    pipe.delete_source("a.txt")
    assert deleted == ["a.txt"]
    assert pipe.source_stats()[0]["chunks"] == 1


def test_failed_file_error_includes_the_details(monkeypatch):
    from src.errors import add_note

    def load(p):
        add_note("ffmpeg: moov atom not found")
        raise IngestError("No speech or on-screen text found in broken.mp4.")
    monkeypatch.setattr("src.pipeline.load_any", load)
    with pytest.raises(IngestError, match="moov atom not found"):
        _pipe().ingest("broken.mp4")


@pytest.mark.parametrize("name,released", [("notes.pdf", False), ("talk.mp3", True),
                                           ("demo.mp4", True), ("sign.png", False)])
def test_reranker_is_only_unloaded_for_audio_and_video(monkeypatch, name, released):
    """Unloading it for every file made the next question ~20 s slower."""
    calls = []
    monkeypatch.setattr("src.pipeline.release_reranker", lambda: calls.append(1))
    monkeypatch.setattr("src.pipeline.load_any", lambda p: ["d"])
    monkeypatch.setattr("src.pipeline.chunk_documents", lambda docs: ["c"])
    _pipe().ingest(name)
    assert bool(calls) is released


@pytest.mark.parametrize("name,kept", [("talk.mp3", True), ("demo.mp4", True), ("notes.pdf", False)])
def test_recordings_are_kept_for_playback(monkeypatch, name, kept):
    saved = []
    monkeypatch.setattr("src.pipeline.load_any", lambda p: ["d"])
    monkeypatch.setattr("src.pipeline.chunk_documents", lambda docs: ["c"])
    pipe = _pipe()
    pipe.kb.save_media = saved.append
    pipe.ingest(name)
    assert saved == ([name] if kept else [])
