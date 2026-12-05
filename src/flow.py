"""LangGraph orchestration of the agentic RAG workflow.

    START → analyze → evaluate ─(router)─► research → finalize → END
                                  └────────────────► finalize → END

Nodes:
  analyze   QueryAnalyst (heuristic by default) + hybrid KB retrieval
  evaluate  deterministic SufficiencyTool → decision + include_kb
  research  Tavily web search + WebResearcher distillation (insufficient branch)
  finalize  ContextFusion + AnswerSynthesizer + deterministic Sources/Type/Confidence

Retrieved chunks (non-serializable) live in the graph state dict in-memory.
`run_flow` returns a `RAGState` pydantic model so callers keep attribute access.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypedDict

from pydantic import BaseModel, Field

import config
from src.agents.answer_synthesizer import synthesize_answer_body
from src.agents.query_analyst import run_query_analysis
from src.agents.web_researcher import distill_web_results
from src.fusion import fuse_context
from src.grounding import unsupported_numbers
from src.prompts import infer_modality_hint
from src.synthesis import build_context_block, format_answer_block, is_refusal
from src.retrieval import RetrievedChunk
from src.tools.sufficiency import is_relevant, judge_sufficiency, key_terms
from src.tools.web_search import WebSearchError, web_search


def _groundedness(answer: str, evidence_texts: list[str]) -> float | None:
    """Max cosine(answer, evidence) — how well the answer is supported.

    Best-effort: one embedding batch via Ollama. Returns None on any failure
    (e.g. embeddings unavailable) so confidence falls back to score-only.
    """
    if not answer.strip() or not evidence_texts:
        return None
    try:
        import numpy as np

        from src.embeddings import get_raw_embeddings

        # Raw (un-prefixed) embeddings: groundedness is a symmetric answer-vs-evidence
        # similarity, so a shared task prefix would only add a common-mode component.
        vecs = np.array(get_raw_embeddings().embed_documents([answer] + evidence_texts))
        a, ctx = vecs[0], vecs[1:]
        na = np.linalg.norm(a)
        if na == 0:
            return None
        sims = ctx @ a / (np.linalg.norm(ctx, axis=1) * na + 1e-9)
        return float(np.max(sims))
    except Exception:
        return None


class RAGState(BaseModel):
    """Structured result returned to callers (pipeline.ask, eval)."""
    question: str = ""
    analysis: dict = Field(default_factory=dict)
    decision: str = ""
    reason: str = ""
    top_score: float = 0.0
    include_kb: bool = False
    used_web: bool = False
    web_results: list = Field(default_factory=list)
    answer: str = ""
    sources: list = Field(default_factory=list)
    source_type: str = ""
    confidence: str = ""
    rendered: str = ""
    refused: bool = False
    context_texts: list = Field(default_factory=list)
    context_citations: list = Field(default_factory=list)
    evidence: list = Field(default_factory=list)   # [{text, citation, origin, score, url}]
    web_error: str = ""                            # why a web search failed, if it did
    unsupported_numbers: list = Field(default_factory=list)
    trace: list = Field(default_factory=list)


class _GraphState(TypedDict, total=False):
    """Internal LangGraph state (mutable dict passed between nodes)."""
    question: str
    analysis: dict
    chunks: list           # list[RetrievedChunk], in-memory only
    decision: str
    reason: str
    top_score: float
    include_kb: bool
    _branch: str
    used_web: bool
    web_results: list
    answer: str
    sources: list
    source_type: str
    confidence: str
    rendered: str
    refused: bool
    context_texts: list
    context_citations: list
    evidence: list
    web_error: str
    unsupported_numbers: list
    hint: str | None
    trace: list


def _merge_chunks(first: list, second: list) -> list:
    """Combine two result lists without duplicates, best score first."""
    merged = {}
    for chunk in [*first, *second]:
        merged.setdefault(chunk.metadata.get("chunk_id") or chunk.text, chunk)
    return sorted(merged.values(), key=lambda c: c.score, reverse=True)


_NAME_WORD_RE = re.compile(r"[a-z]+")


def _summary_chunks(retriever, question: str, hint: str | None) -> tuple[list, list[str]]:
    """Chunks to summarize when the question names a file or a media type.

    "Summarize the handbook" matches aurora_handbook.txt by a word in its name;
    "summarize the recording" matches every audio file. Search can't do this:
    "summarize" matches no text, so it returned another document's contents page.
    Returns ([], []) when nothing is named, or more than three files match.
    """
    kb = getattr(retriever, "kb", None)
    if kb is None or not hasattr(kb, "source_chunks"):
        return [], []
    files = kb.source_stats()
    words = key_terms(question)
    # Files whose names share the most words with the question: "summarize the
    # Aurora handbook" means aurora_handbook.txt, not every aurora_* file.
    overlap = {f["source_file"]: len(words & {
        w for w in _NAME_WORD_RE.findall(Path(f["source_file"]).stem.lower()) if len(w) >= 4})
        for f in files}
    best = max(overlap.values(), default=0)
    named = [name for name, n in overlap.items() if best and n == best]
    if not named and hint:
        named = [f["source_file"] for f in files if f["modality"] == hint]
    if not named or len(named) > 3:
        return [], []
    chunks = [RetrievedChunk(document=doc, score=1.0, components={"summary_of": name})
              for name in named for doc in kb.source_chunks(name, config.SUMMARY_CHUNKS)]
    return chunks, named


def _drop_unrelated(chunks: list, keep=None) -> list:
    """With a strong match, drop passages scored as unrelated.

    Transcript and frame segments from the same file as a kept passage stay: a
    nearby segment often finishes the sentence. `keep` is never dropped: the best
    match in a media type the question names ("the poster"). The reranker scores
    noisy OCR text very low even when it holds the answer.
    """
    if not chunks or max(c.score for c in chunks) < config.SUFFICIENCY_TAU_HIGH:
        return chunks
    kept = [c for c in chunks if c.score >= config.RELEVANCE_FLOOR or c is keep]
    files = {c.metadata.get("source_file") for c in kept}
    return [c for c in chunks if c in kept or (
        c.metadata.get("category") in ("Transcript", "FrameText")
        and c.metadata.get("source_file") in files)]


def _build_graph(retriever, allow_web: bool, on_step: Callable[[str], None],
                 web_budget=None):
    """Compile the LangGraph for one question. Nodes close over the arguments."""
    from langgraph.graph import END, START, StateGraph

    def analyze(state: _GraphState) -> dict:
        on_step("Searching your files")
        q = state["question"]
        analysis = run_query_analysis(q)
        query = analysis.get("expanded_query", q)
        # (#1) If the query seems to name a media type (poster / video / recording),
        # search that type first. Words like "sign" or "track" are ambiguous
        # ("who must sign the form?"), so unless the match is strong, search
        # everything as well.
        hint = named_type = infer_modality_hint(q)
        if analysis.get("question_class") == "SUMMARY":
            chunks, files = _summary_chunks(retriever, q, hint)
            if chunks:
                trace = [f"analyze: class=SUMMARY | reading {', '.join(files)} in order "
                         f"({len(chunks)} chunks)"]
                return {"analysis": analysis, "chunks": chunks, "top_score": 1.0,
                        "hint": named_type, "trace": trace}
        chunks = retriever.retrieve(query, modality=hint)
        named = chunks[0] if hint and chunks else None
        if hint and max((c.score for c in chunks), default=0.0) < config.SUFFICIENCY_TAU_HIGH:
            chunks = _merge_chunks(chunks, retriever.retrieve(query))
            hint = None
        # (#2) Transcript/frame results are short segments — pull more so synthesis
        # sees enough of the recording to answer completely.
        segmented = sum(1 for c in chunks
                        if c.metadata.get("category") in ("Transcript", "FrameText"))
        if chunks and segmented / len(chunks) >= 0.5:
            chunks = _merge_chunks(
                chunks, retriever.retrieve(query, k=config.SEGMENT_K, modality=hint))
        found = len(chunks)
        chunks = _drop_unrelated(chunks, keep=named)
        top = max((float(getattr(c, "score", 0.0)) for c in chunks), default=0.0)
        trace = [f"analyze: class={analysis.get('question_class')} "
                 f"realtime={analysis.get('needs_realtime')} "
                 f"modality={hint or 'any'} | retrieve: "
                 f"{len(chunks)} chunks, top={top:.3f}"
                 f"{f' ({found - len(chunks)} unrelated dropped)' if found > len(chunks) else ''}"]
        return {"analysis": analysis, "chunks": chunks, "top_score": top,
                "hint": named_type, "trace": trace}

    def evaluate(state: _GraphState) -> dict:
        verdict = judge_sufficiency(state["chunks"], state["question"],
                                    state["analysis"].get("question_class", ""))
        decision = "sufficient" if verdict.sufficient else "insufficient"
        branch = "answer" if verdict.sufficient or not allow_web else "web"
        note = (f"route: {decision} ({verdict.reason} keyword coverage "
                f"{verdict.coverage:.2f}) -> {'web' if branch == 'web' else 'answer'}")
        return {"decision": decision, "reason": verdict.reason, "_branch": branch,
                "trace": state.get("trace", []) + [note]}

    def route(state: _GraphState) -> str:
        return state.get("_branch", "answer")  # set by evaluate

    def research(state: _GraphState) -> dict:
        on_step("Searching the web")
        error = ""
        query = state["analysis"].get("expanded_query", state["question"])
        try:
            raw = web_search(query, budget=web_budget)
            results = distill_web_results(state["question"], raw)
            note = f"research: {len(results)} web results"
        except WebSearchError as exc:
            results = []
            error = str(exc)
            note = f"research: web unavailable ({exc})"
        # Only count the web as used if it returned something to use.
        return {"used_web": bool(results), "web_results": results, "web_error": error,
                "trace": state.get("trace", []) + [note]}

    def finalize(state: _GraphState) -> dict:
        on_step("Writing the answer")
        web_results = state.get("web_results", [])
        sufficient = state.get("decision") == "sufficient"
        # A clear match uses every kept passage. Otherwise only the relevant ones
        # are used, with or without web results. If none are relevant and the web
        # gave nothing, the model isn't called: a vague question can't pull an
        # unrelated passage (or instructions planted in a file) into an answer.
        kb_chunks = state["chunks"] if sufficient else [
            c for c in state["chunks"]
            if is_relevant(c, state["question"], strict=bool(web_results),
                           modality=state.get("hint"))]
        # A reworded question ("what should I pack?" for "bring a jacket") matches no
        # key word. Without web results, show the model the two best passages and let
        # it decline if they don't help. A question with no key words ("?") still
        # gets nothing, so it can't pull in unrelated text.
        if not kb_chunks and not web_results and key_terms(state["question"]):
            kb_chunks = state["chunks"][:2]
        evidence = fuse_context(kb_chunks, web_results)
        context_block = build_context_block(evidence)
        cls = state["analysis"].get("question_class", "DEFAULT")
        body = synthesize_answer_body(state["question"], context_block, cls)
        origins = {ev.origin for ev in evidence}
        grounded = None if is_refusal(body) else _groundedness(
            body, [ev.text for ev in evidence])
        # Include source names: a date in a file or page title is real evidence.
        unsupported = [] if is_refusal(body) else unsupported_numbers(
            body, [f"{ev.citation}\n{ev.text}" for ev in evidence], state["question"])
        result = format_answer_block(body, evidence, origins,
                                     state.get("used_web", False), groundedness=grounded,
                                     has_unsupported_numbers=bool(unsupported),
                                     sufficient=sufficient)
        note = (f"finalize: {len(evidence)} evidence | {result['source_type']} | "
                f"{result['confidence']}{' | refused' if result['refused'] else ''}"
                f"{' | numbers not in sources: ' + ', '.join(unsupported) if unsupported else ''}")
        return {
            "answer": result["answer"], "sources": result["sources"],
            "source_type": result["source_type"], "confidence": result["confidence"],
            "refused": result["refused"], "rendered": result["rendered"],
            "context_texts": [ev.text for ev in evidence],
            "context_citations": [ev.citation for ev in evidence],
            "evidence": [vars(ev).copy() for ev in evidence],
            "unsupported_numbers": unsupported,
            "trace": state.get("trace", []) + [note],
        }

    g = StateGraph(_GraphState)
    g.add_node("analyze", analyze)
    g.add_node("evaluate", evaluate)
    g.add_node("research", research)
    g.add_node("finalize", finalize)
    g.add_edge(START, "analyze")
    g.add_edge("analyze", "evaluate")
    g.add_conditional_edges("evaluate", route, {"web": "research", "answer": "finalize"})
    g.add_edge("research", "finalize")
    g.add_edge("finalize", END)
    return g.compile()


def run_flow(retriever, question: str, *, allow_web: bool | None = None,
             on_step: Callable[[str], None] | None = None, web_budget=None) -> RAGState:
    """Run the graph for one question; return the final state as a RAGState.

    `allow_web=False` turns web search off for this question. Nothing can turn it on
    when ENABLE_WEB_SEARCH=0. `on_step` gets a short label as each stage starts.
    `web_budget` (a WebBudget) counts web searches against the per-session limit.
    """
    web_on = config.ENABLE_WEB_SEARCH and bool(config.TAVILY_API_KEY)
    graph = _build_graph(retriever, web_on and allow_web is not False,
                         on_step or (lambda label: None), web_budget)
    final: dict[str, Any] = graph.invoke({"question": question, "trace": []})
    fields = set(RAGState.model_fields)
    return RAGState(**{k: v for k, v in final.items() if k in fields})
