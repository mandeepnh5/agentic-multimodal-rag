"""Context fusion: merge KB + web evidence into one ordered, deduped context.

Priorities (per the master prompt): Knowledge Base first, then web sources.
Near-duplicate passages are dropped (cheap lexical Jaccard — no extra embedding
call), and the result is trimmed to a character budget so a 3B model's context
window isn't overrun.
"""

from __future__ import annotations

import re

from src.synthesis import Evidence, kb_chunk_to_evidence, web_result_to_evidence

_WORD_RE = re.compile(r"\w+")
# Salient tokens whose disagreement signals a factual contradiction: numbers,
# money, percentages, years, dates.
_SALIENT_RE = re.compile(
    r"\$?\d[\d,.]*%?|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\b",
    re.I,
)
_DUP_JACCARD = 0.85        # >= this token-overlap => treat as duplicate
_RELATED_JACCARD = 0.45    # topically about the same thing (for contradiction check)
_CONTEXT_CHAR_BUDGET = 6000


def _tokens(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower()))


def _salient(text: str) -> set[str]:
    return {t.lower().rstrip(".,") for t in _SALIENT_RE.findall(text)}


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if (a or b) else 0.0


def _is_duplicate(toks: set[str], kept: list[Evidence]) -> bool:
    if not toks:
        return True
    return any(_jaccard(toks, _tokens(ev.text)) >= _DUP_JACCARD for ev in kept)


def _contradicts_kb(ev: Evidence, kept: list[Evidence]) -> bool:
    """True if `ev` is on the same topic as a kept KB item but states a different
    salient value (number/date). Used to drop conflicting *web* evidence so the
    KB stays authoritative (KB-priority)."""
    ev_salient = _salient(ev.text)
    if not ev_salient:
        return False
    ev_tokens = _tokens(ev.text)
    for other in kept:
        if other.origin != "Knowledge Base":
            continue
        if _jaccard(ev_tokens, _tokens(other.text)) < _RELATED_JACCARD:
            continue  # not about the same thing
        kb_salient = _salient(other.text)
        if not kb_salient:
            continue
        # Same topic, and each side carries a salient value the other lacks
        # (e.g. 85 vs 90) => conflicting figures. (A purely additive web item,
        # whose salient values are a superset of the KB's, is NOT flagged.)
        # Heuristic limitation: it can't tell which attribute a number belongs
        # to, so distinct numbers for distinct attributes on a closely-related
        # topic may occasionally trip it; KB-priority means we err toward the KB.
        if (ev_salient - kb_salient) and (kb_salient - ev_salient):
            return True
    return False


def fuse_context(kb_chunks: list, web_results: list[dict],
                 char_budget: int = _CONTEXT_CHAR_BUDGET) -> list[Evidence]:
    """Return KB-prioritized Evidence: deduped, contradiction-pruned, budget-trimmed.

    KB evidence comes first, so a later web item that conflicts with a kept KB item
    (same topic, different number/date) is dropped — the KB wins.
    """
    ordered: list[Evidence] = (
        [kb_chunk_to_evidence(c) for c in kb_chunks]
        + [web_result_to_evidence(r) for r in (web_results or [])]
    )

    kept: list[Evidence] = []
    used = 0
    for ev in ordered:
        text = ev.text.strip()
        if not text:
            continue
        if _is_duplicate(_tokens(text), kept):
            continue
        if ev.origin == "Internet" and _contradicts_kb(ev, kept):
            continue  # KB-priority: drop web evidence that contradicts the KB
        if used + len(text) > char_budget and kept:
            break
        kept.append(ev)
        used += len(text)
    return kept
