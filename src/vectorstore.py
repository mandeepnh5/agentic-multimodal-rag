"""Persistent knowledge base: Chroma (vectors) + SQLite FTS5 (keywords).

Chunk ids come from the file name, position and text, so adding the same file
again replaces its chunks instead of duplicating them. All chunks share one
collection; `modality` and `source_file` metadata are used to filter and cite.
"""

from __future__ import annotations

import gc
import os
import shutil
import threading
from pathlib import Path

from langchain_core.documents import Document

import config
from src.embeddings import get_embeddings
from src.errors import PipelineError
from src.lexical import LexicalIndex
from src.schema import sanitize_metadata

# Chroma rejects more than ~5,400 rows per call, so work in smaller batches.
_BATCH = 1000
# Changes touch two stores; one at a time keeps them in step when two browser
# tabs add or remove files at once.
_WRITE_LOCK = threading.RLock()


def _batches(items: list, size: int = _BATCH):
    for start in range(0, len(items), size):
        yield items[start:start + size]


class KnowledgeBase:
    """Both indexes behind one interface, updated together one file at a time."""

    def __init__(self, persist_dir: str | None = None, collection: str | None = None,
                 embeddings=None):
        from langchain_chroma import Chroma

        persist_dir = persist_dir or config.CHROMA_DIR
        collection = collection or config.COLLECTION_NAME
        problem = config.collection_name_problem(collection)
        if problem:
            raise PipelineError(problem)
        os.makedirs(persist_dir, exist_ok=True)
        self.store = Chroma(
            collection_name=collection,
            embedding_function=embeddings or get_embeddings(),
            persist_directory=persist_dir,
            # Cosine, so relevance scores are plain cosine similarity. Chroma's
            # default (L2) puts them on a different scale from our thresholds.
            collection_configuration={"hnsw": {"space": "cosine"}},
        )
        self.lexical = LexicalIndex(os.path.join(persist_dir, "lexical.db"))
        # Copies of audio and video files, so voice mode can play clips from them.
        self.media_dir = Path(persist_dir) / "media"

    # ── media copies ─────────────────────────────────────────────────────────

    def save_media(self, file_path: str) -> None:
        """Keep a copy of an audio or video file under its own name."""
        self.media_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file_path, self.media_dir / Path(file_path).name)

    def media_path(self, source_file: str) -> Path | None:
        """The stored copy of a file, if there is one."""
        path = self.media_dir / Path(source_file).name
        return path if path.is_file() else None

    # ── ingestion ────────────────────────────────────────────────────────────

    def add(self, chunks: list[Document]) -> int:
        """Add chunks, replacing everything previously stored for the same file(s).

        New chunks are stored before old ones are removed, so if embedding fails
        (e.g. Ollama stops) the previous version of the file is still there.
        """
        if not chunks:
            return 0
        with _WRITE_LOCK:
            return self._add(chunks)

    def _add(self, chunks: list[Document]) -> int:
        sources = {c.metadata["source_file"] for c in chunks if c.metadata.get("source_file")}
        old_ids = {cid for src in sources for cid in self.lexical.chunk_ids(src)}

        docs = [
            Document(page_content=c.page_content, metadata=sanitize_metadata(c.metadata))
            for c in chunks
        ]
        new_ids = [d.metadata["chunk_id"] for d in docs]
        try:
            for batch in _batches(docs):
                self.store.add_documents(batch, ids=[d.metadata["chunk_id"] for d in batch])
        except Exception:
            # Undo a partial update, keeping chunks the old version also uses.
            self._delete_vectors([i for i in new_ids if i not in old_ids])
            raise

        self.lexical.add(docs)
        self._delete_vectors(sorted(old_ids - set(new_ids)))
        return len(docs)

    def _delete_vectors(self, ids: list[str]) -> None:
        for batch in _batches(ids):
            self.store.delete(ids=batch)

    def delete_source(self, source_file: str) -> None:
        """Remove a file's chunks from both indexes."""
        with _WRITE_LOCK:
            self._delete_vectors(self.lexical.chunk_ids(source_file))
            # Also by name, in case vectors exist that the keyword index lost.
            self.store.delete(where={"source_file": source_file})
            self.lexical.delete_source(source_file)
            copy = self.media_path(source_file)
            if copy:
                copy.unlink(missing_ok=True)

    def clear(self) -> None:
        """Remove every chunk from both indexes."""
        # Recreate the collection instead of fetching every id: Chroma's get()
        # fails with "too many SQL variables" above roughly 32k chunks.
        with _WRITE_LOCK:
            self.store.reset_collection()
            self.lexical.clear()
            shutil.rmtree(self.media_dir, ignore_errors=True)

    def close(self) -> None:
        """Release file handles (Windows can't delete a folder that's still open).

        The knowledge base can't be used afterwards.
        """
        self.lexical.close()
        client = getattr(self.store, "_client", None)
        if hasattr(client, "close"):
            client.close()
        # Chroma keeps its files open until the last reference to it is gone.
        self.store = client = None
        gc.collect()

    # ── access ────────────────────────────────────────────────────────────────

    def lexical_search(self, query: str, k: int, modality: str | None = None) -> list[Document]:
        """BM25-ranked Documents from the FTS5 index."""
        return self.lexical.search(query, k, modality)

    def count(self) -> int:
        """Number of indexed chunks (runs on every query, so it must stay cheap)."""
        return self.store._collection.count()

    def sources(self) -> list[str]:
        """Distinct source filenames currently indexed."""
        return self.lexical.sources()

    def source_chunks(self, source_file: str, limit: int) -> list[Document]:
        """A file's first `limit` chunks in reading order."""
        return self.lexical.source_chunks(source_file, limit)

    def source_stats(self) -> list[dict]:
        """One {source_file, modality, chunks} entry per file, sorted by name."""
        return self.lexical.source_stats()
