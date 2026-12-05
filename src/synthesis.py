"""Assemble the final answer block: Answer / Sources / Source Type / Confidence.

Anti-hallucination guarantee: the LLM produces ONLY the answer body. Citations,
source type, and confidence are computed deterministically here from real
retrieved metadata and the routing outcome — the model can never fabricate them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import config
from src.schema import format_citation


@dataclass
class Evidence:
    """One unit of context handed to the LLM, with its origin for citation."""
    text: str
    citation: str            # e.g. 'report.pdf (Page 12)' or 'Example.com — https://...'
    origin: str              # 'Knowledge Base' | 'Internet'
    score: float = 0.0
    url: str = ""            # web results only


def kb_chunk_to_evidence(chunk) -> Evidence:
    """Convert a RetrievedChunk into Evidence."""
    return Evidence(
        text=chunk.text,
        citation=format_citation(chunk.metadata),
        origin="Knowledge Base",
        score=float(getattr(chunk, "score", 0.0)),
    )


def web_result_to_evidence(result: dict[str, Any]) -> Evidence:
    """Convert a web result {title, url, snippet} into Evidence."""
    title = (result.get("title") or "Web source").strip()
    url = (result.get("url") or "").strip()
    citation = f"{title} — {url}" if url else title
    return Evidence(
        text=(result.get("snippet") or result.get("content") or "").strip(),
        citation=citation,
        origin="Internet",
        score=float(result.get("score", 0.0)),
        url=url,
    )


def build_context_block(evidence: list[Evidence]) -> str:
    """Numbered context with inline citation tags for the grounded prompt."""
    lines = []
    for i, ev in enumerate(evidence, 1):
        lines.append(f"[{i}] (source: {ev.citation})\n{ev.text}")
    return "\n\n".join(lines)


def collect_sources(evidence: list[Evidence]) -> list[str]:
    """Ordered, de-duplicated citation strings."""
    seen: set[str] = set()
    out: list[str] = []
    for ev in evidence:
        if ev.citation not in seen:
            seen.add(ev.citation)
            out.append(ev.citation)
    return out


def compute_source_type(origins: set[str]) -> str:
    """'Knowledge Base' | 'Internet' | 'Both' from the origins actually used."""
    has_kb = "Knowledge Base" in origins
    has_web = "Internet" in origins
    if has_kb and has_web:
        return "Both"
    if has_web:
        return "Internet"
    return "Knowledge Base"


def compute_confidence(evidence: list[Evidence], used_web: bool, is_refusal: bool,
                       groundedness: float | None = None,
                       has_unsupported_numbers: bool = False,
                       sufficient: bool = True) -> str:
    """High / Medium / Low.

    - Low:    a refusal, no evidence, a number that isn't in the evidence, an answer
              that drifted from its evidence, or files that didn't clearly match.
    - Medium: any answer that used web results, or a clear file match whose answer
              is only loosely grounded.
    - High:   a clear file match (`sufficient`, decided by the router) with an
              answer that stays close to its evidence.

    `groundedness` = max cosine(answer, evidence); None if it couldn't be measured.
    Embedding similarity can't tell "85 kg" from "500 kg", hence the number check.
    """
    if is_refusal or not evidence or has_unsupported_numbers:
        return "Low"
    if groundedness is not None and groundedness < config.GROUNDEDNESS_LOW:
        return "Low"
    if used_web:
        return "Medium"
    if not sufficient:
        return "Low"
    if groundedness is None or groundedness >= config.GROUNDEDNESS_MIN:
        return "High"
    return "Medium"


def is_refusal(answer_body: str) -> bool:
    """True if the model issued (something starting with) the canonical refusal."""
    norm = " ".join(answer_body.lower().split())
    ref = " ".join(config.REFUSAL_STRING.lower().split())
    return norm == ref or norm.startswith(ref)


def format_answer_block(answer_body: str, evidence: list[Evidence],
                        origins: set[str], used_web: bool,
                        groundedness: float | None = None,
                        has_unsupported_numbers: bool = False,
                        sufficient: bool = True) -> dict[str, Any]:
    """Return the structured result + a rendered text block."""
    refused = is_refusal(answer_body)
    sources = [] if refused else collect_sources(evidence)
    source_type = compute_source_type(origins) if not refused else "Knowledge Base"
    confidence = compute_confidence(evidence, used_web, refused, groundedness,
                                    has_unsupported_numbers, sufficient)

    lines = [f"Answer: {answer_body.strip()}", ""]
    if sources:
        lines.append("Sources:")
        lines.extend(f" * {s}" for s in sources)
        lines.append("")
    lines.append(f"Source Type: {source_type}")
    lines.append(f"Confidence: {confidence}")
    rendered = "\n".join(lines)

    return {
        "answer": answer_body.strip(),
        "sources": sources,
        "source_type": source_type,
        "confidence": confidence,
        "refused": refused,
        "rendered": rendered,
    }
