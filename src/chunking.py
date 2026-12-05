"""Chunking: keep structured/timestamped units atomic, split only long prose.

Loaders already emit reasonably sized units (title-bounded text, tables and rows,
per-segment transcripts). This pass splits anything too long. That matters because
Ollama silently cuts off text past the embedding model's limit, which would make
the rest of a long page unsearchable.
A small self-contained recursive splitter avoids an extra dependency.
"""

from __future__ import annotations

from langchain_core.documents import Document

import config
from src.schema import make_chunk_id

# Units kept whole when possible. OCR isn't one: a scanned page is ordinary prose.
_ATOMIC = frozenset({"Table", "TableRow", "ListItem", "Transcript", "FrameText"})

# ...but even those are split past this length. nomic-embed-text reads at most
# 2,048 tokens, and number-heavy tables can use a token every 1-2 characters.
_MAX_ATOMIC_CHARS = 3000

_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def _recursive_split(text: str, size: int, overlap: int) -> list[str]:
    """Split `text` into <= size pieces, preferring high-level separators."""
    if len(text) <= size:
        return [text]

    for sep in _SEPARATORS:
        if sep == "":
            # Hard character window as the last resort.
            return [text[i:i + size] for i in range(0, len(text), max(1, size - overlap))]
        parts = text.split(sep)
        if len(parts) == 1:
            continue
        chunks: list[str] = []
        current = ""
        for part in parts:
            candidate = part if not current else current + sep + part
            if len(candidate) <= size:
                current = candidate
            else:
                if current:
                    # Keep the full stop that splitting on ". " removed.
                    chunks.append(current + sep.rstrip())
                # The part itself may still be too big -> recurse.
                if len(part) > size:
                    chunks.extend(_recursive_split(part, size, overlap))
                    current = ""
                else:
                    current = part
        if current:
            chunks.append(current)
        # Re-merge tiny trailing fragments by applying overlap stitching.
        return _apply_overlap(chunks, overlap)
    return [text]


def _apply_overlap(chunks: list[str], overlap: int) -> list[str]:
    """Prefix each chunk (after the first) with the tail of the previous one."""
    if overlap <= 0 or len(chunks) <= 1:
        return chunks
    out = [chunks[0]]
    for prev, cur in zip(chunks, chunks[1:]):
        tail = prev[-overlap:]
        out.append((tail + " " + cur).strip())
    return out


def _split_table(text: str, size: int) -> list[str]:
    """Split a Markdown table between rows, repeating the header in each piece."""
    lines = text.split("\n")
    if len(lines) < 3 or set(lines[1]) - set("|- "):
        return []  # not a Markdown table
    header = "\n".join(lines[:2])
    pieces: list[str] = []
    current = header
    for row in lines[2:]:
        if len(current) + 1 + len(row) > size and current != header:
            pieces.append(current)
            current = header
        current += "\n" + row
    pieces.append(current)
    # If one row is too long by itself, fall back to the general splitter.
    return pieces if all(len(p) <= size for p in pieces) else []


def chunk_documents(
    docs: list[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    """Return chunk-sized Documents, preserving metadata and atomic units."""
    size = chunk_size if chunk_size is not None else config.CHUNK_SIZE
    overlap = chunk_overlap if chunk_overlap is not None else config.CHUNK_OVERLAP

    out: list[Document] = []
    for doc in docs:
        category = doc.metadata.get("category")
        text = doc.page_content
        limit = max(size, _MAX_ATOMIC_CHARS) if category in _ATOMIC else size
        if len(text) <= limit:
            out.append(doc)
            continue
        pieces = _split_table(text, limit) if category == "Table" else []
        pieces = pieces or _recursive_split(text, size, overlap)
        source = doc.metadata.get("source_file", "doc")
        base_id = doc.metadata.get("chunk_id", source)
        for i, piece in enumerate(pieces):
            meta = dict(doc.metadata)
            meta["chunk_id"] = make_chunk_id(f"{source}#{base_id}", i, piece)
            out.append(Document(page_content=piece, metadata=meta))
    return out
