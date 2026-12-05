"""Shared, user-facing errors and non-fatal notes."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

logger = logging.getLogger(__name__)


class PipelineError(Exception):
    """A user-facing error with a friendly, actionable message."""


class IngestError(PipelineError):
    """Raised when a file cannot be ingested (unsupported, corrupt, empty)."""


class ModelError(PipelineError):
    """Raised when a local model can't be reached or fails to run."""


def ollama_error(model: str, exc: Exception) -> ModelError:
    """Explain an Ollama failure, so it's never mistaken for 'no answer found'."""
    return ModelError(
        f"Ollama couldn't run `{model}`. Check that Ollama is running and the model is "
        f"installed (`ollama pull {model}`). Details: {exc}"
    )


# ── Non-fatal notes ─────────────────────────────────────────────────────────
# Part of a file can fail while the rest is fine (e.g. a video's speech). Loaders
# call add_note(); the pipeline collects the notes and shows them to the user.
# A ContextVar keeps notes separate when several sessions ingest at once.

_NOTES: ContextVar[list[str] | None] = ContextVar("ingest_notes", default=None)


def add_note(message: str) -> None:
    """Record something the user should know that didn't stop the file loading."""
    logger.warning(message)
    notes = _NOTES.get()
    if notes is not None and message not in notes:
        notes.append(message)


@contextmanager
def collect_notes() -> Iterator[list[str]]:
    """Collect every add_note() message raised inside the `with` block."""
    notes: list[str] = []
    token = _NOTES.set(notes)
    try:
        yield notes
    finally:
        _NOTES.reset(token)
