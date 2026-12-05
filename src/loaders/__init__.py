"""Modality dispatch: `load_any(path)` -> list[Document].

Routes a file to the right loader by extension and guarantees every returned
Document carries standardized metadata (see src.schema).
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document

import config
from src.errors import IngestError


def load_any(file_path: str) -> list[Document]:
    """Load any supported file (pdf/text/image/audio/video) into Documents."""
    ext = Path(file_path).suffix.lower()
    modality = config.modality_for(ext)
    if modality is None:
        supported = sorted(e for exts in config.SUPPORTED_EXTENSIONS.values() for e in exts)
        raise IngestError(
            f"Unsupported file type: {ext or '(none)'}. "
            f"Supported: {', '.join(supported)}."
        )

    if modality in ("pdf", "text"):
        from src.loaders.pdf_loader import load_pdf

        return load_pdf(file_path)
    if modality == "image":
        from src.loaders.image_loader import load_image

        return load_image(file_path)
    if modality == "audio":
        from src.loaders.audio_loader import load_audio

        return load_audio(file_path)
    # video
    from src.loaders.video_loader import load_video

    return load_video(file_path)


__all__ = ["load_any"]
