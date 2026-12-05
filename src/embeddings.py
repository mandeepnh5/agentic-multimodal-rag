"""Embeddings via Ollama (nomic-embed-text), with task prefixes.

Using Ollama for embeddings keeps everything in one runtime — no second ML
framework loaded for vector encoding.

nomic-embed-text is trained to receive task prefixes — `search_document:` for
indexed chunks and `search_query:` for queries — and applying them measurably
improves asymmetric retrieval. `PrefixedEmbeddings` adds them transparently so
both index-time (`embed_documents`) and query-time (`embed_query`) stay aligned.

`get_embeddings()` returns the prefixed wrapper (used by the vector store and
retriever). `get_raw_embeddings()` returns the bare model — used for the
groundedness check, which is a *symmetric* answer-vs-evidence similarity where a
shared prefix would only add noise.
"""

from __future__ import annotations

import config
from src.errors import ollama_error

_RAW = None
_PREFIXED = None


def _make_ollama_embeddings():
    from langchain_ollama import OllamaEmbeddings

    return OllamaEmbeddings(model=config.EMBED_MODEL, base_url=config.OLLAMA_BASE_URL)


def get_raw_embeddings():
    """Bare Ollama embeddings (no task prefix). For symmetric similarity uses."""
    global _RAW
    if _RAW is None:
        _RAW = _make_ollama_embeddings()
    return _RAW


def get_embeddings():
    """Prefixed embeddings for retrieval (asymmetric query/document)."""
    global _PREFIXED
    if _PREFIXED is None:
        _PREFIXED = PrefixedEmbeddings(get_raw_embeddings())
    return _PREFIXED


class PrefixedEmbeddings:
    """Wrap an embeddings model, prepending document/query task prefixes.

    Implements the LangChain Embeddings interface (`embed_documents`,
    `embed_query`) so Chroma can use it directly.
    """

    def __init__(self, base, doc_prefix: str | None = None, query_prefix: str | None = None):
        self.base = base
        self.doc_prefix = config.EMBED_DOCUMENT_PREFIX if doc_prefix is None else doc_prefix
        self.query_prefix = config.EMBED_QUERY_PREFIX if query_prefix is None else query_prefix

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        try:
            return self.base.embed_documents([self.doc_prefix + t for t in texts])
        except Exception as exc:
            raise ollama_error(config.EMBED_MODEL, exc) from exc

    def embed_query(self, text: str) -> list[float]:
        try:
            return self.base.embed_query(self.query_prefix + text)
        except Exception as exc:
            raise ollama_error(config.EMBED_MODEL, exc) from exc
