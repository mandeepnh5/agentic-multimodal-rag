"""Draw the README charts from saved results (no numbers are typed in by hand).

Reads  eval/baseline.json, eval/retrieval_ab.json, eval/scale.json, eval/routing.json
Writes docs/quality.png, docs/modality.png, docs/retrieval_ab.png, docs/scale.png,
       docs/routing.png

Run:  python eval\\make_charts.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EVAL = Path(__file__).resolve().parent
DOCS = EVAL.parent / "docs"

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE = "#2a78d6", "#eb6834"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.titlecolor": INK,
})


def _load(name: str):
    return json.loads((EVAL / name).read_text(encoding="utf-8"))


def _clean(ax, title: str, grid_axis: str) -> None:
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=14)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)


def _save(fig, name: str) -> None:
    DOCS.mkdir(exist_ok=True)
    fig.savefig(DOCS / name, dpi=160, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print(f"wrote docs/{name}")


def _hbar(rows: list[tuple[str, float]], title: str, name: str) -> None:
    labels, values = zip(*rows)
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(rows) + 0.9))
    ax.barh(labels, values, color=BLUE, height=0.55)
    for i, v in enumerate(values):
        ax.text(v + 0.012, i, f"{v:.2f}", va="center", color=INK, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    _clean(ax, title, "x")
    _save(fig, name)


def quality(base: dict) -> None:
    names = {
        "answer_correctness": "Answer correctness",
        "faithfulness": "Faithfulness", "source_recall": "Source recall",
        "source_precision": "Source precision",
        "refusal_accuracy": "Refusal accuracy", "format_compliance": "Format compliance",
        "context_precision": "Context precision", "context_recall": "Context recall",
        "hit_at_k": "Hit@k", "mrr": "MRR", "ndcg_at_k": "nDCG",
    }
    # Routing/source-type accuracy are left out: no question in the dataset needs
    # the web, so those scores can't show whether web routing works.
    rows = [(label, base["aggregates"][key]) for key, label in names.items()]
    _hbar(rows, f"Evaluation scores ({base['n_rows']} questions, higher is better)", "quality.png")


def modality(base: dict) -> None:
    rows = sorted(base["per_modality"].items(), key=lambda kv: -kv[1])
    _hbar([(k.upper() if k == "pdf" else k.capitalize(), v) for k, v in rows],
          "Answer correctness by file type", "modality.png")


def retrieval_ab(results: list[dict]) -> None:
    """nDCG for the default embedding model, reranker on vs off."""
    model = "nomic-embed-text"
    weights = sorted({r["bm25_w"] for r in results if r["model"] == model})
    fig, ax = plt.subplots(figsize=(8, 3.6))
    width = 0.3
    for offset, rerank, color, label in ((-0.5, True, BLUE, "Reranker on"),
                                         (0.5, False, ORANGE, "Reranker off")):
        score = {r["bm25_w"]: r["ndcg"] for r in results
                 if r["model"] == model and r["rerank"] is rerank}
        points = [(i, score[w]) for i, w in enumerate(weights) if w in score]
        if not points:
            continue
        xs = [i + offset * (width + 0.02) for i, _ in points]
        ys = [y for _, y in points]
        ax.bar(xs, ys, width=width, color=color, label=label)
        for x, y in zip(xs, ys):
            ax.text(x, y + 0.015, f"{y:.3f}", ha="center", color=INK, fontsize=10)
    ax.set_xticks(range(len(weights)), [str(w) for w in weights])
    ax.set_xlabel("BM25 weight")
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    _clean(ax, f"Retrieval quality, nDCG ({model})", "y")
    ax.legend(frameon=False, ncols=2, loc="upper left", bbox_to_anchor=(0, -0.2),
              borderaxespad=0)
    _save(fig, "retrieval_ab.png")


def routing(data: dict) -> None:
    """Share of correct "can the files answer this?" decisions, by kind of question."""
    kinds = [("answerable", "Answer is\nin the files"),
             ("related", "Related, but\nnot in the files"),
             ("unrelated", "Unrelated")]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    width = 0.3
    for offset, key, color, label in ((-0.5, "reranker_on", BLUE, "Reranker on"),
                                       (0.5, "reranker_off", ORANGE, "Reranker off")):
        xs = [i + offset * (width + 0.02) for i in range(len(kinds))]
        ys = [data["summary"][key][kind] for kind, _ in kinds]
        ax.bar(xs, ys, width=width, color=color, label=label)
        for x, y in zip(xs, ys):
            ax.text(x, y + 0.015, f"{y:.0%}", ha="center", color=INK, fontsize=10)
    ax.set_xticks(range(len(kinds)), [label for _, label in kinds])
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    _clean(ax, f"Correct web-search decisions ({data['n_questions']} questions)", "y")
    ax.legend(frameon=False, ncols=2, loc="upper left", bbox_to_anchor=(0, -0.3),
              borderaxespad=0)
    _save(fig, "routing.png")


def scale(results: list[dict]) -> None:
    """Two panels rather than two y-axes: latency and memory have different units."""
    xs = [r["corpus"] / 1000 for r in results]
    ticks = [0, 25, 50, 75, 100]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    fig.subplots_adjust(wspace=0.28)
    for ax, key, title in ((axes[0], "lat_p50_ms", "Median search time (ms)"),
                           (axes[1], "rss_mb", "Python memory (MB)")):
        ys = [r[key] for r in results]
        ax.plot(xs, ys, color=BLUE, linewidth=2, marker="o", markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=2)
        ax.annotate(f"{ys[-1]:,.0f}", (xs[-1], ys[-1]), xytext=(0, 10),
                    textcoords="offset points", ha="center", color=INK, fontsize=10)
        ax.set_xticks(ticks, ["0"] + [f"{t}K" for t in ticks[1:]])
        ax.set_xlim(-3, 106)
        ax.set_xlabel("Chunks indexed")
        ax.set_ylim(0, max(ys) * 1.25)
        _clean(ax, title, "y")
    _save(fig, "scale.png")


def main() -> None:
    base = _load("baseline.json")
    quality(base)
    modality(base)
    retrieval_ab(_load("retrieval_ab.json")["results"])
    scale(_load("scale.json")["results"])
    routing(_load("routing.json"))


if __name__ == "__main__":
    main()
