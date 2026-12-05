"""Unified document/metadata model shared by every loader and the retriever.

We reuse `langchain_core.documents.Document` (so the Chroma store and the
cross-encoder reranker accept our objects directly) and standardize the
metadata keys every modality must populate.

Metadata keys
-------------
source_file : str   original filename (for citation)
modality    : str   one of pdf | text | image | audio | video
chunk_id    : str   stable per-chunk id (also used as Chroma id)
category    : str   element kind: NarrativeText | Table | TableRow | OCR | Transcript | FrameText ...
page        : int   1-based page number (pdf/text)         — optional
t_start     : float segment start seconds (audio/video)    — optional
t_end       : float segment end seconds (audio/video)      — optional
"""

from __future__ import annotations

import hashlib
from typing import Any

from langchain_core.documents import Document

MODALITIES = ("pdf", "text", "image", "audio", "video")


def make_chunk_id(source_file: str, ordinal: int, text: str) -> str:
    """Stable id from source + position + content hash (dedupe-friendly)."""
    h = hashlib.sha1(f"{source_file}|{ordinal}|{text}".encode("utf-8")).hexdigest()[:16]
    return f"{source_file}:{ordinal}:{h}"


def make_document(
    text: str,
    *,
    source_file: str,
    modality: str,
    ordinal: int,
    category: str = "NarrativeText",
    page: int | None = None,
    t_start: float | None = None,
    t_end: float | None = None,
    extra: dict[str, Any] | None = None,
) -> Document:
    """Construct a Document with standardized metadata. None fields are dropped."""
    meta: dict[str, Any] = {
        "source_file": source_file,
        "modality": modality,
        "category": category,
        "chunk_id": make_chunk_id(source_file, ordinal, text),
    }
    if page is not None:
        meta["page"] = int(page)
    if t_start is not None:
        meta["t_start"] = float(t_start)
    if t_end is not None:
        meta["t_end"] = float(t_end)
    if extra:
        meta.update(extra)
    return Document(page_content=text, metadata=meta)


def _fmt_timestamp(seconds: float) -> str:
    """Seconds -> H:MM:SS or MM:SS."""
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def format_citation(metadata: dict[str, Any]) -> str:
    """Human-readable citation from chunk metadata.

    Examples: 'report.pdf (Page 12)', 'meeting.mp3 (00:12:14)', 'demo.mp4 (01:03 – 01:18)'.
    """
    name = metadata.get("source_file", "unknown")
    if metadata.get("page") is not None:
        return f"{name} (Page {metadata['page']})"
    if metadata.get("t_start") is not None:
        start = _fmt_timestamp(metadata["t_start"])
        if metadata.get("t_end") is not None:
            return f"{name} ({start} – {_fmt_timestamp(metadata['t_end'])})"
        return f"{name} ({start})"
    return name


def sanitize_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Chroma only accepts str/int/float/bool scalars — coerce/drop everything else."""
    clean: dict[str, Any] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            clean[key] = value
        else:
            clean[key] = str(value)
    return clean
