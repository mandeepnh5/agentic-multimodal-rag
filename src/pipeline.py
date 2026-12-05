"""Public API: ingest files into the KB and ask agentic questions.

    pipe = get_pipeline()
    pipe.ingest("eval/sample_docs/handbook.pdf")
    result = pipe.ask("Who founded the company?")
    print(result["rendered"])

Used by both the Streamlit app and the evaluation harness.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import config
from src.chunking import chunk_documents
from src.errors import IngestError, PipelineError, collect_notes
from src.loaders import load_any
from src.loaders.audio_loader import release_model
from src.retrieval import HybridRetriever, release_reranker
from src.vectorstore import KnowledgeBase


class Pipeline:
    def __init__(self, kb: KnowledgeBase | None = None,
                 retriever: HybridRetriever | None = None):
        self.kb = kb or KnowledgeBase()
        self.retriever = retriever or HybridRetriever(self.kb)

    # ── ingestion ──────────────────────────────────────────────────────────────

    def ingest(self, file_path: str) -> dict[str, Any]:
        """Load, chunk, embed, and index a single file. Returns a summary dict."""
        ext = Path(file_path).suffix.lower()
        modality = config.modality_for(ext)
        t0 = time.perf_counter()

        # Whisper and the reranker are never loaded together. Text, PDFs and images
        # don't need Whisper, so the reranker stays loaded for the next question.
        if modality in ("audio", "video"):
            release_reranker()
        with collect_notes() as notes:
            try:
                docs = load_any(file_path)
            except IngestError as exc:
                # Notes often hold the real reason (e.g. ffmpeg's error message).
                if notes:
                    raise IngestError(f"{exc} Details: {' '.join(notes)}") from exc
                raise
        chunks = chunk_documents(docs)
        if not chunks:
            raise IngestError(f"No readable text was found in {Path(file_path).name}."
                              + (f" Details: {' '.join(notes)}" if notes else ""))
        n_added = self.kb.add(chunks)
        if modality in ("audio", "video") and hasattr(self.kb, "save_media"):
            self.kb.save_media(file_path)   # voice mode plays clips from this copy
        self.retriever.refresh()

        return {
            "filename": Path(file_path).name,
            "modality": modality,
            "n_documents": len(docs),
            "n_chunks": n_added,
            "ingest_sec": round(time.perf_counter() - t0, 3),
            "notes": notes,
        }

    def ingest_many(self, file_paths: list[str]) -> list[dict[str, Any]]:
        results = []
        for fp in file_paths:
            try:
                results.append(self.ingest(fp))
            except PipelineError as exc:
                results.append({"filename": Path(fp).name, "error": str(exc)})
        return results

    # ── querying ────────────────────────────────────────────────────────────────

    def ask(self, question: str, *, allow_web: bool | None = None,
            on_step: Callable[[str], None] | None = None,
            web_budget=None) -> dict[str, Any]:
        """Answer a question. See run_flow() for `allow_web` and `on_step`."""
        if not question or not question.strip():
            raise ValueError("Question is empty.")

        from src.flow import run_flow

        t0 = time.perf_counter()
        # Whisper stays cached across a batch of uploads; drop it before querying.
        release_model()
        state = run_flow(self.retriever, question.strip(), allow_web=allow_web,
                         on_step=on_step, web_budget=web_budget)
        latency = time.perf_counter() - t0

        return {
            "question": question.strip(),
            "answer": state.answer,
            "sources": state.sources,
            "source_type": state.source_type,
            "confidence": state.confidence,
            "refused": state.refused,
            "rendered": state.rendered,
            "decision": state.decision,
            "used_web": state.used_web,
            "analysis": state.analysis,
            "contexts": state.context_texts,
            "context_citations": state.context_citations,
            "evidence": state.evidence,
            "web_error": state.web_error,
            "unsupported_numbers": state.unsupported_numbers,
            "trace": state.trace,
            "latency_sec": round(latency, 3),
        }

    # ── maintenance ──────────────────────────────────────────────────────────────

    def clear(self) -> None:
        self.kb.clear()
        self.retriever.refresh()

    def delete_source(self, source_file: str) -> None:
        self.kb.delete_source(source_file)
        self.retriever.refresh()

    def sources(self) -> list[str]:
        return self.kb.sources()

    def source_stats(self) -> list[dict[str, Any]]:
        return self.kb.source_stats()

    def chunk_count(self) -> int:
        return self.kb.count()


_PIPELINE: Pipeline | None = None


def get_pipeline() -> Pipeline:
    """Process-wide singleton (the app reuses one KB + retriever)."""
    global _PIPELINE
    if _PIPELINE is None:
        _PIPELINE = Pipeline()
    return _PIPELINE
