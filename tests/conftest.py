"""Shared test fixtures and lightweight stubs for heavy, lazily-imported deps."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.documents import Document  # noqa: E402

from src.retrieval import RetrievedChunk  # noqa: E402


@pytest.fixture
def make_doc():
    def _make(text, **meta):
        meta.setdefault("source_file", "f.txt")
        meta.setdefault("modality", "text")
        meta.setdefault("category", "NarrativeText")
        meta.setdefault("chunk_id", f"f.txt:{abs(hash(text)) % 9999}")
        return Document(page_content=text, metadata=meta)
    return _make


@pytest.fixture
def make_chunk(make_doc):
    def _make(text, score=0.9, **meta):
        return RetrievedChunk(document=make_doc(text, **meta), score=score, dense_score=score)
    return _make


@pytest.fixture
def stub_module(monkeypatch):
    """Inject a fake module into sys.modules for a lazily-imported heavy dep."""
    created = []

    def _stub(name, **attrs):
        mod = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        monkeypatch.setitem(sys.modules, name, mod)
        created.append(name)
        return mod
    return _stub
