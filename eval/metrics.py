"""Deterministic metrics for the eval harness: exact key-word and number checks.

No LLM judge and no embedding similarity. With nomic-embed-text, unrelated texts
score cosine 0.54-0.59 and "June 9, 2019" vs "March 3, 2021" scores 0.91, so a
similarity threshold can't tell a right answer from a wrong one. Key words come
from src.tools.sufficiency.key_terms (lower-case, stop words removed).
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

from src.grounding import _numbers, unsupported_numbers
from src.tools.sufficiency import key_terms

# A passage or sentence "covers" a text when it contains this share of its key words.
SUPPORT_THRESHOLD = 0.6
# An answer counts as correct (for calibration) at or above this correctness score.
CORRECT_THRESHOLD = 0.6


def normalize(text: str) -> str:
    """SQuAD-style: lowercase, strip articles + punctuation, collapse whitespace."""
    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def token_f1(pred: str, gold: str) -> float:
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(p), same / len(g)
    return 2 * precision * recall / (precision + recall)


def token_set(text: str) -> set[str]:
    return set(normalize(text).split())


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z(0-9])", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _share(wanted: set[str], text: str) -> float:
    """Share of `wanted` key words that appear in `text`."""
    return len(wanted & key_terms(text)) / len(wanted) if wanted else float("nan")


def answer_correctness(answer: str, gold: str) -> float:
    """Share of the gold answer's key words in the answer, times the share of its
    numbers that the answer states exactly. A wrong number or name scores low."""
    wanted = key_terms(gold)
    if not wanted:
        return float("nan")
    words = _share(wanted, answer)
    gold_numbers = _numbers(gold)
    numbers = (len(gold_numbers & _numbers(answer)) / len(gold_numbers)
               if gold_numbers else 1.0)
    return words * numbers


# ── retrieval ─────────────────────────────────────────────────────────────────

def context_precision(contexts: list[str], gold: str) -> float:
    """Share of retrieved passages that contain most of the gold answer's key words."""
    wanted = key_terms(gold)
    if not contexts or not wanted:
        return float("nan")
    return sum(_share(wanted, c) >= SUPPORT_THRESHOLD for c in contexts) / len(contexts)


def context_recall(contexts: list[str], gold: str) -> float:
    """Share of the gold answer's key words found anywhere in the retrieved passages."""
    wanted = key_terms(gold)
    if not contexts or not wanted:
        return float("nan")
    return _share(wanted, "\n".join(contexts))


def _gold_source_relevance(citations: list[str], gold_sources: list[str]) -> list[int]:
    """1 if a retrieved citation matches any gold source (substring match), else 0."""
    rel = []
    for c in citations:
        hit = any(gs and (gs in c or c in gs) for gs in gold_sources)
        rel.append(1 if hit else 0)
    return rel


def hit_at_k(citations: list[str], gold_sources: list[str]) -> float:
    if not gold_sources:
        return float("nan")
    return 1.0 if any(_gold_source_relevance(citations, gold_sources)) else 0.0


def mrr(citations: list[str], gold_sources: list[str]) -> float:
    if not gold_sources:
        return float("nan")
    rel = _gold_source_relevance(citations, gold_sources)
    for i, r in enumerate(rel, 1):
        if r:
            return 1.0 / i
    return 0.0


def ndcg_at_k(citations: list[str], gold_sources: list[str]) -> float:
    if not gold_sources:
        return float("nan")
    rel = _gold_source_relevance(citations, gold_sources)
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rel))
    # Ideal DCG = best possible ordering of the same relevance labels (sorted desc).
    # This guarantees dcg <= ideal, so the result stays in [0, 1].
    ideal = sum(r / math.log2(i + 2) for i, r in enumerate(sorted(rel, reverse=True)))
    return dcg / ideal if ideal else 0.0


# ── generation ────────────────────────────────────────────────────────────────

def faithfulness(answer_sentences: list[str], contexts: list[str]) -> float:
    """Share of answer sentences supported by one retrieved passage.

    Supported = the passage contains most of the sentence's key words, and every
    number in the sentence appears in the passages.
    """
    if not answer_sentences or not contexts:
        return float("nan")
    supported = 0
    for sent in answer_sentences:
        if unsupported_numbers(sent, contexts):
            continue
        wanted = key_terms(sent)
        if not wanted or max(_share(wanted, c) for c in contexts) >= SUPPORT_THRESHOLD:
            supported += 1
    return supported / len(answer_sentences)


def source_recall(predicted_sources: list[str], gold_sources: list[str]) -> float:
    """Share of the correct sources that the answer lists (substring match)."""
    if not gold_sources:
        return float("nan")
    hits = sum(
        1 for gs in gold_sources
        if any(gs and (gs in ps or ps in gs) for ps in predicted_sources)
    )
    return hits / len(gold_sources)


def source_precision(predicted_sources: list[str], gold_sources: list[str]) -> float:
    """Share of the listed sources that are correct. Listing every file scores low."""
    if not gold_sources or not predicted_sources:
        return float("nan")
    hits = sum(
        1 for ps in predicted_sources
        if any(gs and (gs in ps or ps in gs) for gs in gold_sources)
    )
    return hits / len(predicted_sources)


# ── format compliance ──────────────────────────────────────────────────────────

_NUMBERED = re.compile(r"(?m)^\s*(?:step\s+)?\d+[.)]\s+\S", re.I)
_BULLET = re.compile(r"(?m)^\s*[-*]\s+\S")
_DATE = re.compile(r"\b(19|20)\d{2}\b|\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b", re.I)
_YES_NO = re.compile(r"^\s*[*_`'\"]*\s*(yes|no|partially)\b[\s\-:—]", re.I)
_CONTRAST = re.compile(r"\bwhereas\b|\bwhile\b|\bin contrast\b|\bunlike\b|\bcompared to\b|\b(?:vs|versus)\b", re.I)
_CAUSE = re.compile(r"->|→|\bbecause\b|\bso that\b|\bresults? in\b|\bleads? to\b", re.I)
_WHY = re.compile(r"\bbecause\b|\bdue to\b|\bin order to\b|\bso that\b|\bthe reason\b", re.I)
_NAME = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z.]+)+")


def check_format(answer: str, fmt: str) -> bool | None:
    """Loose shape check for a question-type. None if no check for `fmt`."""
    if not answer:
        return False
    n = len(split_sentences(answer))
    checks = {
        "YES_NO": lambda: bool(_YES_NO.match(answer)),
        "LIST": lambda: bool(_BULLET.search(answer)),
        "SUMMARY": lambda: 4 <= n <= 9,
        "WHEN": lambda: bool(_DATE.search(answer)),
        "HOW": lambda: bool(_NUMBERED.search(answer) or _CAUSE.search(answer)),
        "WHY": lambda: bool(_WHY.search(answer)),
        "COMPARE": lambda: bool(_CONTRAST.search(answer)),
        "WHAT": lambda: 1 <= n <= 6,
        "DEFINE": lambda: n <= 4,
        "WHO": lambda: bool(_NAME.search(answer)),
    }
    fn = checks.get(fmt)
    return fn() if fn else None


# ── confidence calibration ──────────────────────────────────────────────────────

_CONF_VALUE = {"High": 1.0, "Medium": 0.5, "Low": 0.0}


def calibration_error(confidences: list[str], correctness: list[float]) -> float:
    """Expected Calibration Error over the 3 discrete confidence buckets."""
    pairs = [(c, k) for c, k in zip(confidences, correctness) if c in _CONF_VALUE and k == k]
    if not pairs:
        return float("nan")
    total = len(pairs)
    ece = 0.0
    for level in _CONF_VALUE:
        bucket = [k for c, k in pairs if c == level]
        if not bucket:
            continue
        acc = sum(bucket) / len(bucket)
        ece += (len(bucket) / total) * abs(acc - _CONF_VALUE[level])
    return ece


def mean(xs: list[float]) -> float:
    xs = [x for x in xs if x == x]  # drop NaN
    return float(np.mean(xs)) if xs else float("nan")
