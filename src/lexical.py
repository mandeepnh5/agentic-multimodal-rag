"""Persistent keyword index using SQLite FTS5 (BM25 ranking).

It survives restarts, is updated one file at a time, and needs no extra package.
Full chunk metadata is stored as JSON, so a keyword-only match can be turned back
into a complete Document (with its page or timestamp) without asking Chroma.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading

from langchain_core.documents import Document

_WORD_RE = re.compile(r"\w+")


def _match_query(query: str) -> str:
    """Build a safe FTS5 MATCH expression: OR of quoted terms.

    Quoting each token neutralises FTS5 operators/punctuation in user text, so a
    query like `what's the SR-7 payload?` can't raise a syntax error.
    """
    terms = _WORD_RE.findall(query.lower())
    return " OR ".join(f'"{t}"' for t in terms)


class LexicalIndex:
    def __init__(self, db_path: str):
        # Streamlit serves each session from its own thread. They share this
        # connection, so the lock keeps one thread's transaction from mixing
        # with another's.
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        with self._lock, self.conn:
            self.conn.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS chunks USING fts5("
                "chunk_id UNINDEXED, source_file UNINDEXED, modality UNINDEXED, "
                "meta UNINDEXED, content, tokenize='porter unicode61')"
            )

    def _query(self, sql: str, params=()) -> list[tuple]:
        with self._lock:
            return self.conn.execute(sql, params).fetchall()

    # ── ingestion (incremental) ────────────────────────────────────────────────

    def add(self, documents: list[Document]) -> int:
        """Insert chunks, replacing existing rows for the same file(s).

        The delete and insert are one transaction: both happen or neither does.
        """
        if not documents:
            return 0
        sources = {d.metadata.get("source_file") for d in documents
                   if d.metadata.get("source_file")}
        rows = [
            (d.metadata.get("chunk_id"), d.metadata.get("source_file"),
             d.metadata.get("modality"), json.dumps(d.metadata), d.page_content)
            for d in documents
        ]
        with self._lock, self.conn:
            self.conn.executemany("DELETE FROM chunks WHERE source_file=?",
                                  [(src,) for src in sources])
            self.conn.executemany(
                "INSERT INTO chunks(chunk_id, source_file, modality, meta, content) "
                "VALUES(?,?,?,?,?)", rows,
            )
        return len(rows)

    def delete_source(self, source_file: str) -> None:
        with self._lock, self.conn:
            self.conn.execute("DELETE FROM chunks WHERE source_file=?", (source_file,))

    def clear(self) -> None:
        with self._lock, self.conn:
            self.conn.execute("DELETE FROM chunks")

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    # ── lookups ────────────────────────────────────────────────────────────────

    def count(self) -> int:
        return self._query("SELECT count(*) FROM chunks")[0][0]

    def chunk_ids(self, source_file: str) -> list[str]:
        """Ids of every chunk stored for a file."""
        return [r[0] for r in self._query(
            "SELECT chunk_id FROM chunks WHERE source_file=?", (source_file,))]

    def source_stats(self) -> list[dict]:
        """One {source_file, modality, chunks} entry per file, sorted by name."""
        rows = self._query(
            "SELECT source_file, min(modality), count(*) FROM chunks "
            "WHERE source_file IS NOT NULL GROUP BY source_file ORDER BY source_file")
        return [{"source_file": s, "modality": m, "chunks": n} for s, m, n in rows]

    def source_chunks(self, source_file: str, limit: int) -> list[Document]:
        """A file's first `limit` chunks, in the order they were added (reading order)."""
        rows = self._query("SELECT meta, content FROM chunks WHERE source_file=? "
                           "ORDER BY rowid LIMIT ?", (source_file, limit))
        return [Document(page_content=content, metadata=json.loads(meta))
                for meta, content in rows]

    def sources(self) -> list[str]:
        """Distinct source filenames, sorted."""
        return [row["source_file"] for row in self.source_stats()]

    # ── retrieval ────────────────────────────────────────────────────────────────

    def search(self, query: str, k: int, modality: str | None = None) -> list[Document]:
        """Top-k BM25-ranked Documents (best first), optionally limited to a modality."""
        match = _match_query(query)
        if not match:
            return []
        sql = "SELECT meta, content FROM chunks WHERE chunks MATCH ?"
        params: list = [match]
        if modality:
            sql += " AND modality=?"
            params.append(modality)
        sql += " ORDER BY bm25(chunks) LIMIT ?"   # bm25(): lower = more relevant
        params.append(k)
        return [Document(page_content=content, metadata=json.loads(meta))
                for meta, content in self._query(sql, params)]
