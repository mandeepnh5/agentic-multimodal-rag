"""End-to-end evaluation harness for the Agentic Multimodal RAG pipeline.

Reads eval/dataset.jsonl, ingests each referenced source once, runs every
question through the live pipeline, and scores predictions with deterministic,
exact key-word and number checks across five families: retrieval, generation, agentic
routing, multimodal, and efficiency.

Usage:
    python eval/run_eval.py                      # full run -> eval/last_run.json
    python eval/run_eval.py --output eval/baseline.json
    python eval/run_eval.py --smoke              # first 3 rows, fast sanity check
    python eval/run_eval.py --no-web             # disable Tavily during eval
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from eval import metrics as M  # noqa: E402


def load_dataset(path: Path) -> list[dict]:
    rows = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        rows.append(json.loads(line))
    return rows


def _peak_rss_mb() -> float:
    try:
        import psutil

        return psutil.Process().memory_info().rss / (1024 * 1024)
    except Exception:
        return float("nan")


def run_pipeline(rows: list[dict]) -> tuple[list[dict], dict]:
    """Ingest sources, run each question, return (records, efficiency dict)."""
    from src.pipeline import Pipeline
    from src.vectorstore import KnowledgeBase

    # A separate, temporary knowledge base: never touch the user's own files.
    tmp = tempfile.mkdtemp(prefix="eval_kb_")
    kb = KnowledgeBase(persist_dir=tmp, collection="eval_run")
    try:
        return _run(Pipeline(kb=kb), rows)
    finally:
        kb.close()
        shutil.rmtree(tmp, ignore_errors=True)


def _run(pipe, rows: list[dict]) -> tuple[list[dict], dict]:

    ingest_stats: dict[str, dict] = {}
    peak_mem = _peak_rss_mb()

    # Ingest each distinct source once.
    for doc in sorted({r["doc"] for r in rows if r.get("doc")}):
        doc_path = PROJECT_ROOT / doc
        if not doc_path.exists():
            print(f"  ! skipping missing source: {doc}", flush=True)
            continue
        print(f"Ingesting {doc} …", flush=True)
        summary = pipe.ingest(str(doc_path))
        ingest_stats[doc] = summary
        peak_mem = max(peak_mem, _peak_rss_mb())

    records: list[dict] = []
    for i, row in enumerate(rows, 1):
        q = row["question"]
        print(f"[{i}/{len(rows)}] Q: {q[:80]}", flush=True)
        t0 = time.perf_counter()
        result = pipe.ask(q)
        latency = time.perf_counter() - t0
        peak_mem = max(peak_mem, _peak_rss_mb())
        print(f"    A: {result['answer'][:100]}  ({result['source_type']}, "
              f"{result['confidence']}, {latency:.1f}s)", flush=True)
        records.append({**row, "result": result, "latency_sec": round(latency, 3)})

    efficiency = {
        "peak_rss_mb": round(peak_mem, 1),
        "mean_query_latency_sec": round(
            float(np.mean([r["latency_sec"] for r in records])) if records else float("nan"), 3),
        "ingestion": ingest_stats,
        "ingest_throughput_chunks_per_sec": {
            d: round(s["n_chunks"] / s["ingest_sec"], 2)
            for d, s in ingest_stats.items() if s.get("ingest_sec")
        },
    }
    return records, efficiency


def score(records: list[dict]) -> dict:
    """Compute all metric families. Returns {aggregates, per_modality, per_row}."""
    per_row: list[dict] = []
    agg: dict[str, list[float]] = {k: [] for k in (
        "answer_correctness", "faithfulness", "source_recall", "source_precision",
        "context_precision", "context_recall", "hit_at_k", "mrr", "ndcg_at_k",
        "refusal_accuracy", "format_compliance", "routing_accuracy",
        "source_type_accuracy", "web_trigger_correct",
    )}
    by_modality: dict[str, list[float]] = {}
    confidences: list[str] = []
    correctness_for_calib: list[float] = []
    web_tp = web_fp = web_fn = 0

    for r in records:
        res = r["result"]
        gold = r.get("ground_truth", "")
        is_oos = r.get("type") == "out_of_scope"
        gold_sources = r.get("gold_sources", [])
        contexts = res.get("contexts", [])
        citations = res.get("context_citations", [])
        answer = res.get("answer", "")

        row_scores: dict[str, float] = {}

        # ── generation: correctness / faithfulness ──
        if is_oos:
            row_correct = 1.0 if res.get("refused") else 0.0
            agg["refusal_accuracy"].append(row_correct)
        else:
            row_correct = 0.0 if res.get("refused") else M.answer_correctness(answer, gold)
        row_scores["answer_correctness"] = row_correct
        agg["answer_correctness"].append(row_correct)

        if not is_oos and gold:
            for name, fn in (("context_precision", M.context_precision),
                             ("context_recall", M.context_recall)):
                val = fn(contexts, gold)
                row_scores[name] = val
                agg[name].append(val)

        ans_sents = M.split_sentences(answer)
        if ans_sents and contexts and not res.get("refused"):
            faith = M.faithfulness(ans_sents, contexts)
            row_scores["faithfulness"] = faith
            agg["faithfulness"].append(faith)

        # ── retrieval ranking metrics (need gold_sources) ──
        if gold_sources:
            for name, fn in (("hit_at_k", M.hit_at_k), ("mrr", M.mrr), ("ndcg_at_k", M.ndcg_at_k)):
                val = fn(citations, gold_sources)
                row_scores[name] = val
                agg[name].append(val)
            for name, fn in (("source_recall", M.source_recall),
                             ("source_precision", M.source_precision)):
                if res.get("refused"):
                    continue  # a refusal lists no sources; it's scored elsewhere
                val = fn(res.get("sources", []), gold_sources)
                row_scores[name] = val
                agg[name].append(val)

        # ── format compliance ──
        fmt = r.get("format_type")
        if fmt:
            ok = M.check_format(answer, fmt)
            if ok is not None:
                row_scores["format_compliance"] = 1.0 if ok else 0.0
                agg["format_compliance"].append(1.0 if ok else 0.0)

        # ── agentic routing ──
        expects_web = bool(r.get("expects_web", False))
        used_web = bool(res.get("used_web"))
        routing_ok = 1.0 if used_web == expects_web else 0.0
        row_scores["routing_correct"] = routing_ok
        agg["routing_accuracy"].append(routing_ok)
        if expects_web and used_web:
            web_tp += 1
        elif used_web and not expects_web:
            web_fp += 1
        elif expects_web and not used_web:
            web_fn += 1

        expected_st = r.get("expected_source_type")
        if expected_st:
            st_ok = 1.0 if res.get("source_type") == expected_st else 0.0
            row_scores["source_type_correct"] = st_ok
            agg["source_type_accuracy"].append(st_ok)

        # ── calibration ──
        # Only over rows where the system actually ANSWERED. A correct refusal is
        # appropriately Low-confidence, so including it would falsely look
        # miscalibrated (correct=1.0 paired with Low). Calibration is about how
        # well confidence tracks the correctness of attempted answers.
        if not is_oos and not res.get("refused"):
            confidences.append(res.get("confidence", "Low"))
            correctness_for_calib.append(float(row_correct >= M.CORRECT_THRESHOLD))

        # ── per-modality ──
        modality = r.get("modality", "unknown")
        by_modality.setdefault(modality, []).append(row_correct)

        per_row.append({"id": r.get("id"), "modality": modality, "type": r.get("type"),
                        "scores": {k: round(v, 4) for k, v in row_scores.items() if v == v}})

    # Web-trigger precision/recall
    web_precision = web_tp / (web_tp + web_fp) if (web_tp + web_fp) else float("nan")
    web_recall = web_tp / (web_tp + web_fn) if (web_tp + web_fn) else float("nan")

    aggregates = {k: round(M.mean(v), 4) for k, v in agg.items()}
    aggregates["web_trigger_precision"] = round(web_precision, 4)
    aggregates["web_trigger_recall"] = round(web_recall, 4)
    aggregates["confidence_ece"] = round(M.calibration_error(confidences, correctness_for_calib), 4)
    aggregates.pop("web_trigger_correct", None)

    per_modality = {m: round(M.mean(v), 4) for m, v in by_modality.items()}
    return {"aggregates": aggregates, "per_modality": per_modality, "per_row": per_row}


def print_report(scoring: dict, efficiency: dict) -> None:
    print("\n=== Aggregate metrics (0–1, higher is better; ECE lower is better) ===")
    for k, v in scoring["aggregates"].items():
        bar = "#" * int(v * 20) if (v == v and 0 <= v <= 1) else ""
        print(f"  {k:26s} {v}  {bar}")
    print("\n=== Per-modality answer correctness ===")
    for m, v in scoring["per_modality"].items():
        print(f"  {m:10s} {v}")
    print("\n=== Efficiency ===")
    print(f"  peak RSS:            {efficiency['peak_rss_mb']} MB")
    print(f"  mean query latency:  {efficiency['mean_query_latency_sec']} s")
    for d, tp in efficiency["ingest_throughput_chunks_per_sec"].items():
        print(f"  ingest {Path(d).name:24s} {tp} chunks/s")


def main():
    config.use_utf8_output()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(Path(__file__).parent / "dataset.jsonl"))
    parser.add_argument("--output", default=str(Path(__file__).parent / "last_run.json"))
    parser.add_argument("--smoke", action="store_true", help="Run only the first 3 rows.")
    parser.add_argument("--skip-scoring", action="store_true")
    parser.add_argument("--no-web", action="store_true", help="Disable Tavily during eval.")
    args = parser.parse_args()

    if args.no_web:
        config.ENABLE_WEB_SEARCH = False
        os.environ["ENABLE_WEB_SEARCH"] = "0"

    rows = load_dataset(Path(args.dataset))
    if args.smoke:
        rows = rows[:3]
    print(f"Loaded {len(rows)} eval rows.")

    records, efficiency = run_pipeline(rows)
    payload: dict = {"n_rows": len(records), "scorer": "keywords_v2",
                     "efficiency": efficiency,
                     "records": [{k: v for k, v in r.items() if k != "result"} |
                                 {"result": {kk: vv for kk, vv in r["result"].items()
                                             if kk != "contexts"}} for r in records]}

    if not args.skip_scoring:
        print("\nScoring (exact key-word and number checks)…")
        scoring = score(records)
        payload["aggregates"] = scoring["aggregates"]
        payload["per_modality"] = scoring["per_modality"]
        payload["per_row_scores"] = scoring["per_row"]
        print_report(scoring, efficiency)

    Path(args.output).write_text(json.dumps(payload, indent=2, default=str),
                                 encoding="utf-8")
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
