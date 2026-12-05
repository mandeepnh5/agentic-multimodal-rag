"""Check when the app would search the web, using its real question flow.

For each question in routing.jsonl it runs src.flow.run_flow with web search on,
but the web search is replaced by a stand-in that only records that it was asked
for. Answer writing is skipped, so no LLM runs and nothing is sent anywhere.

A decision is correct when the app stays with the files for "answerable"
questions and goes to the web for "related" and "unrelated" ones.

Run:  python eval\\routing_eval.py --output eval\\routing.json
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from eval.run_eval import load_dataset  # noqa: E402

DOCS = PROJECT_ROOT / "eval" / "sample_docs"
KINDS = ("answerable", "related", "unrelated")


def evaluate(kb, rows: list[dict], use_reranker: bool) -> list[dict]:
    import src.flow as flow
    from src.retrieval import HybridRetriever

    config.apply_score_thresholds(use_reranker)
    retriever = HybridRetriever(kb, use_reranker=use_reranker)
    searched: list[str] = []
    flow.web_search = lambda query, **k: searched.append(query) or []   # never sent
    flow.synthesize_answer_body = lambda *args: config.REFUSAL_STRING
    config.ENABLE_WEB_SEARCH, config.TAVILY_API_KEY = True, "tvly-not-used"

    out = []
    for row in rows:
        before = len(searched)
        state = flow.run_flow(retriever, row["question"], allow_web=True)
        went_web = len(searched) > before
        out.append({
            "kind": row["kind"], "question": row["question"],
            "top": round(state.top_score, 4), "route": state.trace[1],
            "uses_files": not went_web,
            "correct": (not went_web) == (row["kind"] == "answerable"),
        })
    return out


def main() -> None:
    config.use_utf8_output()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", help="Save the results as JSON.")
    args = ap.parse_args()

    from src.chunking import chunk_documents
    from src.loaders import load_any
    from src.vectorstore import KnowledgeBase

    rows = load_dataset(Path(__file__).parent / "routing.jsonl")
    with tempfile.TemporaryDirectory(prefix="routing_", ignore_cleanup_errors=True) as tmp:
        kb = KnowledgeBase(persist_dir=tmp, collection="routing")
        try:
            for path in sorted(p for p in DOCS.iterdir() if p.is_file()):
                kb.add(chunk_documents(load_any(str(path))))
            results = {name: evaluate(kb, rows, flag)
                       for name, flag in (("reranker_on", True), ("reranker_off", False))}
        finally:
            kb.close()

    summary = {}
    for name, res in results.items():
        print(f"\n=== {name} ===")
        for r in res:
            print(f"  {'ok ' if r['correct'] else 'BAD'} {r['kind']:10} "
                  f"{'files' if r['uses_files'] else 'web  '} top={r['top']:<7} {r['question']}")
        summary[name] = {
            kind: round(sum(r["correct"] for r in res if r["kind"] == kind)
                        / sum(r["kind"] == kind for r in res), 3) for kind in KINDS}
        print("  correct decisions:", summary[name])
    if args.output:
        Path(args.output).write_text(
            json.dumps({"n_questions": len(rows), "summary": summary, "results": results},
                       indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
