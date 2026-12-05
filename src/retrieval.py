"""Hybrid retrieval: BM25 (lexical) + Chroma dense, RRF-fused, optional rerank.

Returns `RetrievedChunk`s carrying the source Document plus scores used both for
ordering and for the downstream sufficiency decision.
"""

from __future__ import annotations

import gc
import re
from dataclasses import dataclass, field
from typing import Any

from langchain_core.documents import Document

import config
from src.vectorstore import KnowledgeBase

_TOKEN_RE = re.compile(r"\w+")
_RRF_K = 60  # standard Reciprocal Rank Fusion constant

_RERANKER = None


@dataclass
class RetrievedChunk:
    document: Document
    score: float                      # primary relevance score in [0, 1]
    dense_score: float = 0.0          # cosine similarity, clamped to [0, 1]
    rerank_score: float | None = None  # cross-encoder probability, if reranked
    components: dict[str, Any] = field(default_factory=dict)

    @property
    def metadata(self) -> dict:
        return self.document.metadata

    @property
    def text(self) -> str:
        return self.document.page_content


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _get_reranker(model_name: str | None = None):
    global _RERANKER
    if _RERANKER is None:
        from sentence_transformers import CrossEncoder

        # Single-label models return probabilities in [0, 1]: predict() has
        # already applied a sigmoid, so callers must not apply another.
        from src.model_cache import load_cached_first

        _RERANKER = load_cached_first(CrossEncoder, model_name or config.RERANKER_MODEL)
    return _RERANKER


def release_reranker() -> None:
    """Free the cross-encoder's RAM (e.g. before a heavy ingest)."""
    global _RERANKER
    if _RERANKER is not None:
        _RERANKER = None
        gc.collect()


class HybridRetriever:
    """Combines BM25 + dense rankings via RRF, then optionally reranks."""

    def __init__(self, kb: KnowledgeBase | None = None, *,
                 use_reranker: bool | None = None, bm25_weight: float | None = None):
        self.kb = kb or KnowledgeBase()
        self.use_reranker = config.USE_RERANKER if use_reranker is None else use_reranker
        self.bm25_weight = config.BM25_WEIGHT if bm25_weight is None else bm25_weight

    def refresh(self) -> None:
        """No-op: the lexical index (FTS5) is persistent and updated on ingest."""

    # ── retrieval ──────────────────────────────────────────────────────────────

    def retrieve(self, query: str, k: int | None = None, pool: int | None = None,
                 modality: str | None = None) -> list[RetrievedChunk]:
        k = k or config.RETRIEVAL_K
        pool = max(k, pool or config.RETRIEVAL_POOL)
        if not query.strip() or self.kb.count() == 0:
            return []

        # 1) Dense candidates with relevance scores in [0, 1]. When a modality is
        # given, scope the search to it (Chroma metadata filter).
        where = {"modality": modality} if modality else None
        dense = self.kb.store.similarity_search_with_relevance_scores(
            query, k=pool, filter=where)
        # If a modality filter yielded nothing (e.g. no such chunks), fall back to open.
        if modality and not dense:
            return self.retrieve(query, k=k, pool=pool, modality=None)
        dense_rank = [d for d, _ in dense]

        def ckey(doc: Document) -> str:
            return doc.metadata.get("chunk_id") or doc.page_content[:80]

        dense_scores = {ckey(d): max(0.0, min(1.0, s)) for d, s in dense}

        # 2) Lexical (BM25 via FTS5), modality-scoped, already ranked best-first.
        lexical_rank = self.kb.lexical_search(query, pool, modality)

        # 3) Reciprocal Rank Fusion over the two ranked lists (keyed by chunk_id).
        fused = self._rrf(lexical_rank, dense_rank, dense_scores, ckey)

        # 4) Optional cross-encoder rerank of the fused pool down to k.
        candidates = fused[:pool]
        if self.use_reranker and candidates:
            return self._rerank(query, candidates, k)
        return candidates[:k]

    def _rrf(self, lexical_rank: list[Document], dense_rank: list[Document],
             dense_scores: dict[str, float], ckey) -> list[RetrievedChunk]:
        bm25_w = self.bm25_weight
        dense_w = 1.0 - bm25_w
        agg: dict[str, dict] = {}

        for rank, doc in enumerate(lexical_rank):
            entry = agg.setdefault(ckey(doc), {"doc": doc, "rrf": 0.0})
            entry["rrf"] += bm25_w / (_RRF_K + rank + 1)
        for rank, doc in enumerate(dense_rank):
            entry = agg.setdefault(ckey(doc), {"doc": doc, "rrf": 0.0})
            entry["rrf"] += dense_w / (_RRF_K + rank + 1)

        ordered = sorted(agg.values(), key=lambda e: e["rrf"], reverse=True)
        out: list[RetrievedChunk] = []
        for e in ordered:
            doc = e["doc"]
            dscore = dense_scores.get(ckey(doc), 0.0)
            out.append(RetrievedChunk(
                document=doc,
                score=dscore,  # provisional; replaced by rerank score if reranking
                dense_score=dscore,
                components={"rrf": e["rrf"]},
            ))
        return out

    def _rerank(self, query: str, candidates: list[RetrievedChunk],
                k: int) -> list[RetrievedChunk]:
        reranker = _get_reranker()
        pairs = [(query, c.text) for c in candidates]
        for c, probability in zip(candidates, reranker.predict(pairs)):
            c.rerank_score = max(0.0, min(1.0, float(probability)))
            c.score = c.rerank_score
        candidates.sort(key=lambda c: c.score, reverse=True)
        return candidates[:k]
