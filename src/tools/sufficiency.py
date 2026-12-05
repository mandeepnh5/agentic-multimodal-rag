"""Decide whether the user's files can answer a question (no LLM call).

Two signals, either of which is enough:
- the reranker's score for the best passage, and
- keyword coverage: the share of the question's key words found in one passage.

The second signal matters because the cross-encoder scores short or noisy text
(OCR from a sign, a table row, a speech segment) very low even when it holds the
exact answer: "WiFi password: AuroraGuest2024" scored 0.076.

Words like "current" or "latest" don't force a web search on their own: "our
current leave policy" is a question about the user's own files.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import config

_WORD_RE = re.compile(r"\w+")

# Question and function words that say nothing about the topic.
_STOPWORDS = frozenset("""
a about above after again all am an and any are as at be been being before both but
by can could did do does doing down during each few for from further had has have
having he her here hers him his how i if in into is it its just me more most my no
nor not now of off on once only or other our out over own same she should so some
such than that the their them then there these they this those through to too under
until up very was we were what when where which while who whom why will with would
you your yours many much tell show give list name describe explain please get got
called named mentioned listed say says said according shown according
""".split())


def key_terms(text: str) -> set[str]:
    """Lower-case key words, with a plural "s" removed ("robots" -> "robot")."""
    out = set()
    for word in _WORD_RE.findall(text.lower()):
        if word in _STOPWORDS:
            continue
        out.add(word[:-1] if len(word) > 3 and word.endswith("s") else word)
    return out


def keyword_coverage(question: str, passage: str) -> float:
    """Share of the question's key words that appear in the passage (0-1).

    A key word of four or more letters also counts inside a longer word, so
    "guest" is found in "AuroraGuest".
    """
    wanted = key_terms(question)
    if not wanted:
        return 0.0
    words = key_terms(passage)
    lower = passage.lower()
    found = sum(1 for w in wanted if w in words or (len(w) >= 4 and w in lower))
    return found / len(wanted)


@dataclass
class SufficiencyVerdict:
    sufficient: bool
    reason: str
    top_score: float
    support_count: int
    coverage: float = 0.0


def judge_sufficiency(chunks, question: str = "",
                      question_class: str = "") -> SufficiencyVerdict:
    """Can the retrieved chunks answer `question`?"""
    scores = [float(getattr(c, "score", 0.0)) for c in chunks]
    top = max(scores, default=0.0)
    support = sum(1 for s in scores if s >= config.SUFFICIENCY_TAU_LOW)
    coverage = max((keyword_coverage(question, c.text) for c in chunks), default=0.0)

    def verdict(ok: bool, reason: str) -> SufficiencyVerdict:
        return SufficiencyVerdict(ok, reason, top, support, round(coverage, 3))

    if not chunks:
        return verdict(False, "No relevant chunks retrieved.")
    if question_class == "SUMMARY":
        # "Summarize the recording" is about the user's files by definition.
        return verdict(True, "Summary of the user's own files.")
    if top >= config.SUFFICIENCY_TAU_HIGH and support >= config.SUFFICIENCY_MIN_SUPPORT:
        return verdict(True, "Strong, well-supported KB match.")
    if coverage >= config.KEYWORD_COVERAGE_MIN:
        return verdict(True, "A passage contains the question's key words.")
    if top < config.SUFFICIENCY_TAU_LOW:
        return verdict(False, "Top match below relevance floor.")
    return verdict(False, "Partial/low-confidence KB evidence; seeking corroboration.")


def is_relevant(chunk, question: str, *, strict: bool, modality: str | None = None) -> bool:
    """Worth showing the model when the files didn't clearly answer the question.

    strict (web results are available to use instead): the reranker found it
    relevant, or it holds half the question's key words.
    Not strict (the files are all there is): it shares at least one key word, or
    it's from the media type the question names ("the video"). Speech
    recognition errors ("Cloud Code" for "Claude Code") and paraphrases ("we are
    showing" for "demonstrated") still reach the model, which can decline.
    A question with no key words at all ("?") matches nothing either way.
    """
    if float(getattr(chunk, "score", 0.0)) >= config.SUFFICIENCY_TAU_LOW:
        return True
    coverage = keyword_coverage(question, chunk.text)
    if strict:
        return coverage >= 0.5
    return coverage > 0 or (modality is not None and chunk.metadata.get("modality") == modality)
