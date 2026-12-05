"""Retrieval-only A/B harness — tune embeddings, BM25 weight, and reranker on data.

Isolates the retriever (NO generation LLM), so it's fast and the numbers reflect
retrieval alone. Scores ranking quality with citation-based metrics (Hit@k, MRR,
nDCG@k) that depend only on gold_sources vs retrieved citations — embedding-agnostic
in measurement, so comparing embedding models isn't circular.

Documents are loaded + chunked ONCE (Whisper/OCR don't re-run per config); only the
embedding step repeats when the embedding model changes. BM25 weight and reranker are
retrieve-time, so they sweep without re-indexing.

Usage:
    python eval/retrieval_ab.py
    python eval/retrieval_ab.py --models nomic-embed-text mxbai-embed-large --rerank both
    python eval/retrieval_ab.py --bm25-weights 0.3 0.5 0.7
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from eval import metrics as M  # noqa: E402
from eval.run_eval import load_dataset  # noqa: E402
from src.schema import format_citation  # noqa: E402

# Per-model task prefixes (document, query). nomic uses search_* ; mxbai uses a
# query instruction and no document prefix; others default to none.
_PREFIXES = {
    "nomic-embed-text": ("search_document: ", "search_query: "),
    "mxbai-embed-large": ("", "Represent this sentence for searching relevant passages: "),
}


def _build_kb(embed_model: str, persist_dir: str, chunks_by_doc: dict[str, list]):
    """Fresh KB for one embedding model; returns (kb, ingest_seconds)."""
    import src.embeddings as E

    doc_p, qry_p = _PREFIXES.get(embed_model, ("", ""))
    config.EMBED_MODEL = embed_model
    config.EMBED_DOCUMENT_PREFIX = doc_p
    config.EMBED_QUERY_PREFIX = qry_p
    E._RAW = None
    E._PREFIXED = None

    from src.vectorstore import KnowledgeBase

    kb = KnowledgeBase(persist_dir=persist_dir, collection="ab_retrieval",
                       embeddings=E.get_embeddings())
    kb.clear()
    t0 = time.perf_counter()
    for chunks in chunks_by_doc.values():
        kb.add(chunks)
    return kb, time.perf_counter() - t0


def _score_config(retriever, rows) -> dict:
    hits, mrrs, ndcgs, lats = [], [], [], []
    for r in rows:
        gold = r.get("gold_sources") or []
        if not gold:
            continue
        from src.prompts import infer_modality_hint

        t0 = time.perf_counter()
        chunks = retriever.retrieve(r["question"], modality=infer_modality_hint(r["question"]))
        lats.append(time.perf_counter() - t0)
        citations = [format_citation(c.metadata) for c in chunks]
        hits.append(M.hit_at_k(citations, gold))
        mrrs.append(M.mrr(citations, gold))
        ndcgs.append(M.ndcg_at_k(citations, gold))
    return {
        "hit@k": round(M.mean(hits), 3),
        "mrr": round(M.mean(mrrs), 3),
        "ndcg": round(M.mean(ndcgs), 3),
        "latency_ms": round(1000 * M.mean(lats), 1),
    }


def main():
    config.use_utf8_output()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default=str(Path(__file__).parent / "dataset.jsonl"))
    ap.add_argument("--models", nargs="+", default=["nomic-embed-text", "mxbai-embed-large"])
    ap.add_argument("--bm25-weights", nargs="+", type=float, default=[0.3, 0.5, 0.7])
    ap.add_argument("--rerank", choices=["on", "off", "both"], default="both")
    ap.add_argument("--output", help="Also save the results as JSON (used by make_charts.py).")
    args = ap.parse_args()

    rows = [r for r in load_dataset(Path(args.dataset)) if r.get("gold_sources")]
    print(f"Loaded {len(rows)} retrieval-scored rows.")

    # Load + chunk every referenced doc once (Whisper/OCR run a single time).
    from src.chunking import chunk_documents
    from src.loaders import load_any

    chunks_by_doc: dict[str, list] = {}
    for doc in sorted({r["doc"] for r in rows}):
        path = PROJECT_ROOT / doc
        if not path.exists():
            print(f"  ! skip missing {doc}")
            continue
        print(f"  loading {doc} ...", flush=True)
        chunks_by_doc[doc] = chunk_documents(load_any(str(path)))

    rerank_opts = {"on": [True], "off": [False], "both": [True, False]}[args.rerank]
    from src.retrieval import HybridRetriever

    results = []
    failed: list[tuple[str, str]] = []
    for model in args.models:
        tmp = tempfile.mkdtemp(prefix=f"ab_{model.replace('/', '_')}_")
        kb = None
        try:
            print(f"\n=== embedding: {model} (indexing) ===", flush=True)
            try:
                kb, ingest_s = _build_kb(model, tmp, chunks_by_doc)
            except Exception as exc:
                # e.g. an embedding model whose context window is smaller than our
                # chunks ("input length exceeds the context length") — record and move on.
                msg = str(exc).splitlines()[-1][:120]
                failed.append((model, msg))
                print(f"    ! skipped {model}: {msg}", flush=True)
                continue
            print(f"    indexed in {ingest_s:.1f}s", flush=True)
            for w in args.bm25_weights:
                for rr in rerank_opts:
                    retriever = HybridRetriever(kb, use_reranker=rr, bm25_weight=w)
                    sc = _score_config(retriever, rows)
                    row = {"model": model, "bm25_w": w, "rerank": rr, **sc}
                    results.append(row)
                    print(f"    bm25_w={w} rerank={rr!s:5} -> "
                          f"hit@k={sc['hit@k']} mrr={sc['mrr']} ndcg={sc['ndcg']} "
                          f"({sc['latency_ms']} ms/q)", flush=True)
        finally:
            if kb is not None:
                kb.close()  # otherwise Windows can't delete the folder
            shutil.rmtree(tmp, ignore_errors=True)

    if not results:
        print("\nNo configs scored successfully.")
        for m, msg in failed:
            print(f"  {m}: {msg}")
        return

    results.sort(key=lambda r: (r["ndcg"], r["mrr"]), reverse=True)
    print("\n=== ranked by nDCG ===")
    print(f"{'model':22} {'bm25_w':7} {'rerank':7} {'hit@k':6} {'mrr':6} {'ndcg':6} {'ms/q':7}")
    for r in results:
        print(f"{r['model']:22} {r['bm25_w']:<7} {str(r['rerank']):7} "
              f"{r['hit@k']:<6} {r['mrr']:<6} {r['ndcg']:<6} {r['latency_ms']:<7}")
    best = results[0]
    print(f"\nBest: {best['model']} | bm25_weight={best['bm25_w']} | "
          f"rerank={best['rerank']}  (nDCG {best['ndcg']}, Hit@k {best['hit@k']})")
    for m, msg in failed:
        print(f"Skipped {m}: {msg}")
    if args.output:
        Path(args.output).write_text(
            json.dumps({"results": results, "skipped": failed}, indent=2), encoding="utf-8")
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
