"""Scale / needle-in-haystack load test for the retrieval layer.

Plants a handful of distinctive, answerable facts ("needles"), then floods the
index with synthetic distractors up to --sizes (default ... 100k chunks) and, at
each size, measures:
  - ingest throughput (chunks/sec for the batch just added),
  - retrieval latency (median and slowest) over the needle queries,
  - peak process RSS,
  - needle recall: Hit@k and MRR for the planted facts.

This answers the real unknown: does retrieval stay fast, bounded, and *accurate*
as the corpus grows — or does the needle get lost among the distractors?

Fidelity note (default --random-filler): filler dense vectors are RANDOM (so we
can reach 100k without CPU-embedding every distractor). That makes:
  - latency / memory / throughput  -> FAITHFUL (they depend on index size),
  - lexical (FTS5) needle recall    -> FAITHFUL (real distractor text is indexed),
  - dense needle recall             -> OPTIMISTIC (random vectors are easy to beat).
The needles also share no words with the template filler, so keyword search alone
finds them: Hit@k here shows the index works at size, not that ranking is hard.
For a fully faithful (but slow, small-N) recall number, pass --real-filler.

Usage:
    python eval/scale_test.py
    python eval/scale_test.py --sizes 1000 10000 50000 100000
    python eval/scale_test.py --sizes 2000 --real-filler        # faithful dense recall
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")  # quiet langchain relevance-score range warning

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.schema import make_document  # noqa: E402

# Distinctive, answerable facts buried in the haystack.
NEEDLES = [
    ("needle-mercury", "The boiling point of mercury is 356.7 degrees Celsius.",
     "What is the boiling point of mercury?"),
    ("needle-vault", "The east vault access code for the Helios facility is 7Q-44821.",
     "What is the east vault access code for the Helios facility?"),
    ("needle-ceo", "Marisol Tenant was appointed chief executive of Brightwave Logistics in 2021.",
     "Who was appointed chief executive of Brightwave Logistics?"),
    ("needle-spec", "The Falcon X9 drone has a maximum flight ceiling of 6,200 meters.",
     "What is the maximum flight ceiling of the Falcon X9 drone?"),
    ("needle-date", "The Velmont Bridge was structurally recertified on 14 August 2023.",
     "When was the Velmont Bridge structurally recertified?"),
    ("needle-price", "A single Cobalt-Tier support seat costs 1,840 euros per year.",
     "How much does a single Cobalt-Tier support seat cost per year?"),
]

_TOPICS = ["logistics", "metallurgy", "horticulture", "telemetry", "actuarial",
           "cartography", "linguistics", "hydrology", "ceramics", "apiculture"]
_VERBS = ["reported", "documented", "reviewed", "scheduled", "audited", "deferred"]


def gen_filler(n: int, start: int) -> list:
    """n templated, varied distractor chunks (realistic English, no needle answers)."""
    docs = []
    for i in range(start, start + n):
        topic = _TOPICS[i % len(_TOPICS)]
        verb = _VERBS[i % len(_VERBS)]
        text = (f"Section {i}: the {topic} working group {verb} routine activity in "
                f"district {i % 97}. Quarterly notes describe ongoing coordination, "
                f"general maintenance, and standard procedural updates for unit {i % 53}.")
        docs.append(make_document(text, source_file=f"filler_{i}.txt", modality="text",
                                  ordinal=i, category="NarrativeText"))
    return docs


def _peak_rss_mb() -> float:
    try:
        import psutil

        return round(psutil.Process().memory_info().rss / (1024 * 1024), 1)
    except Exception:
        return float("nan")


def _add_filler_fast(kb, docs, dim: int) -> None:
    """Bulk-insert filler: random vectors into Chroma, real text into FTS5."""
    ids = [d.metadata["chunk_id"] for d in docs]
    vecs = np.random.randn(len(docs), dim).astype("float32")
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
    metas = [{"source_file": d.metadata["source_file"], "modality": "text",
              "chunk_id": d.metadata["chunk_id"]} for d in docs]
    texts = [d.page_content for d in docs]
    # Chroma caps a single add at ~5461 rows; sub-batch.
    B = 5000
    for i in range(0, len(docs), B):
        kb.store._collection.add(
            ids=ids[i:i + B], embeddings=vecs[i:i + B].tolist(),
            documents=texts[i:i + B], metadatas=metas[i:i + B],
        )
    rows = [(d.metadata["chunk_id"], d.metadata["source_file"], "text",
             json.dumps(d.metadata), d.page_content) for d in docs]
    kb.lexical.conn.executemany(
        "INSERT INTO chunks(chunk_id, source_file, modality, meta, content) VALUES(?,?,?,?,?)",
        rows)
    kb.lexical.conn.commit()


def main():
    config.use_utf8_output()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sizes", nargs="+", type=int, default=[1000, 10000, 50000, 100000])
    ap.add_argument("--real-filler", action="store_true",
                    help="Embed filler for real (faithful dense recall; slow, small N).")
    ap.add_argument("--k", type=int, default=config.RETRIEVAL_K)
    ap.add_argument("--output", help="Also save the results as JSON (used by make_charts.py).")
    args = ap.parse_args()

    from src.retrieval import HybridRetriever
    from src.vectorstore import KnowledgeBase

    tmp = tempfile.mkdtemp(prefix="scale_")
    print(f"Scale test (k={args.k}, mode={'real' if args.real_filler else 'random'} filler)\n")
    kb = KnowledgeBase(persist_dir=tmp, collection="scale_test")
    kb.clear()

    # Plant needles (real embeddings, both stores).
    needle_docs = [make_document(text, source_file=f"{nid}.txt", modality="text",
                                 ordinal=0, category="NarrativeText")
                   for nid, text, _ in NEEDLES]
    kb.add(needle_docs)
    dim = len(kb.store._collection.get(limit=1, include=["embeddings"])["embeddings"][0])
    # Reranker OFF: isolates the part of latency/recall that scales with corpus size
    # (the cross-encoder adds seconds per query on a CPU, independent of N).
    retriever = HybridRetriever(kb, use_reranker=False)

    print(f"{'corpus':>9} {'ingest/s':>9} {'lat_p50':>8} {'lat_max':>8} "
          f"{'hit@k':>6} {'mrr':>6} {'RSS_MB':>8}")
    added = len(needle_docs)
    results = []
    for target in args.sizes:
        need = target - added
        if need > 0:
            batch = gen_filler(need, added)
            t0 = time.perf_counter()
            if args.real_filler:
                for i in range(0, len(batch), 500):
                    kb.add(batch[i:i + 500])
            else:
                _add_filler_fast(kb, batch, dim)
            ingest_s = time.perf_counter() - t0
            added = target
            throughput = round(need / ingest_s, 0) if ingest_s else float("nan")
        else:
            throughput = float("nan")

        lats, hits, rr = [], [], []
        for nid, _text, q in NEEDLES:
            t0 = time.perf_counter()
            chunks = retriever.retrieve(q, k=args.k)
            lats.append((time.perf_counter() - t0) * 1000)
            ranks = [i for i, c in enumerate(chunks, 1)
                     if c.metadata.get("source_file") == f"{nid}.txt"]
            hits.append(1.0 if ranks else 0.0)
            rr.append(1.0 / ranks[0] if ranks else 0.0)

        p50 = round(statistics.median(lats), 1)
        slowest = round(max(lats), 1)  # only a few queries, so no percentile
        row = {"corpus": added, "chunks_per_sec": throughput,
               "lat_p50_ms": p50, "lat_max_ms": slowest,
               "hit_at_k": round(sum(hits) / len(hits), 3),
               "mrr": round(sum(rr) / len(rr), 3), "rss_mb": _peak_rss_mb()}
        results.append(row)
        print(f"{added:>9} {throughput:>9} {p50:>8} {slowest:>8} "
              f"{row['hit_at_k']:>6} {row['mrr']:>6} {row['rss_mb']:>8}", flush=True)

    import shutil

    kb.close()  # otherwise Windows can't delete the folder
    shutil.rmtree(tmp, ignore_errors=True)
    print("\nLatency/memory/throughput are faithful at all sizes; with random filler "
          "dense needle-recall is optimistic (lexical recall is faithful).")
    if args.output:
        Path(args.output).write_text(
            json.dumps({"results": results}, indent=2), encoding="utf-8")
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
