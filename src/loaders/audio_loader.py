"""Audio ingestion via faster-whisper (CTranslate2 backend, int8 — RAM-light).

Each transcription segment becomes one Document carrying t_start/t_end so the
answer can cite a timestamp, e.g. `meeting.mp3 (00:12:14)`.
"""

from __future__ import annotations

import gc
from pathlib import Path

from langchain_core.documents import Document

import config
from src.errors import IngestError
from src.schema import make_document

# Lazily instantiated, module-cached so we don't reload the model per file.
_MODEL_CACHE: dict[str, object] = {}


def _get_model(model_size: str):
    """Load (and cache) a faster-whisper model. int8 keeps memory low on 8 GB."""
    if model_size not in _MODEL_CACHE:
        from faster_whisper import WhisperModel

        from src.model_cache import load_cached_first

        _MODEL_CACHE[model_size] = load_cached_first(
            WhisperModel, model_size, device="cpu", compute_type="int8"
        )
    return _MODEL_CACHE[model_size]


def release_model() -> None:
    """Drop the cached Whisper model so its RAM is freed before query time."""
    if _MODEL_CACHE:
        _MODEL_CACHE.clear()
        gc.collect()


def transcribe(file_path: str, model_size: str | None = None) -> list[dict]:
    """Return raw segments [{text, start, end}] — shared by the video loader."""
    model = _get_model(model_size or config.WHISPER_MODEL)
    try:
        segments, _info = model.transcribe(str(file_path), vad_filter=True)
    except Exception as exc:
        raise IngestError(
            f"Failed to transcribe {Path(file_path).name}. The audio may be "
            f"corrupt or in an unsupported codec. Details: {exc}"
        ) from exc
    return [
        {"text": (s.text or "").strip(), "start": float(s.start), "end": float(s.end)}
        for s in segments
        if (s.text or "").strip()
    ]


def load_audio(file_path: str, model_size: str | None = None) -> list[Document]:
    """Transcribe an audio file into one Document per segment."""
    path = Path(file_path)
    if not path.exists():
        raise IngestError(f"File not found: {path.name}")

    segments = transcribe(str(path), model_size)
    docs = [
        make_document(
            seg["text"], source_file=path.name, modality="audio", ordinal=i,
            category="Transcript", t_start=seg["start"], t_end=seg["end"],
        )
        for i, seg in enumerate(segments)
    ]
    if not docs:
        raise IngestError(f"No speech detected in {path.name}.")
    return docs
