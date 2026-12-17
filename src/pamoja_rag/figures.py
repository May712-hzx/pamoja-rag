"""Publication-ready figures generated from saved experiment results."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import BENCHMARKS, RESULTS_DIR, FIGURES_DIR

BENCH_SHORT = {"tydi_sw": "TyDiQA-SW (extractive, same-language)", "afriqa_sw": "AfriQA-SW (open-retrieval, cross-lingual)"}
SYSTEM_SHORT = {
    "bm25": "BM25", "dense": "Dense E5", "hybrid": "Hybrid RRF",
    "pamoja_zeroshot": "Pamoja zero-shot", "pamoja_full": "PamojaRAG (full)",
    "pamoja_no_path": "w/o path search", "pamoja_astar": "A* only", "pamoja_mcts": "MCTS only",
    "pamoja_no_fusion": "w/o fusion cal.", "pamoja_no_metric": "w/o metric cal.",
    "pamoja_whitening": "damped whitening", "pamoja_heuristic_reader": "heuristic reader",
}
METRIC_LABELS = {"recall@5": "Recall@5", "recall@10": "Recall@10", "mrr@10": "MRR@10",
                 "ndcg@10": "NDCG@10", "f1": "Answer F1", "em": "EM"}
PALETTE = ["#4477AA", "#66CCEE", "#228833", "#CCBB44", "#EE6677", "#AA3377", "#BBBBBB"]


def _read(path: Path, default=None):
    if not path.exists():
        return {} if default is None else default
    return json.loads(path.read_text(encoding="utf-8"))


def _save(fig, out: Path, name: str, paths: list[Path]) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)
    return path


def plot_architecture(out_dir: Path, paths: list[Path]) -> None:
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(13.2, 6.6))
    ax.set_xlim(0, 13.0)
    ax.set_ylim(0, 6.6)
    ax.axis("off")

    def box(x, y, w, h, title, sub="", fc="#EAF2FB", ec="#4477AA", fs=10.5, sub_fs=8.3):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=fc, ec=ec, lw=1.5))
        if sub:
            ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=fs, fontweight="bold", color="#1c2b3a")
            ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=sub_fs, color="#2c3e50", linespacing=1.35)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, fontweight="bold", color="#1c2b3a")

    def arrow(p1, p2, color="#3b4a5a", rad=0.0):
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=13, lw=1.6,
                                     color=color, connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1))

    # Row 1: query -> retrieval -> calibration -> ranking
    y1, h1 = 4.45, 1.35
    w1, gap1 = 2.6, 0.5
    xs1 = [0.35 + i * (w1 + gap1) for i in range(4)]
    box(xs1[0], y1, w1, h1, "Input question (Swahili)", "test q  |  calibration q", fc="#F2F2F2", ec="#777777")
    box(xs1[1], y1, w1, h1, "Dual-channel retrieval", "BM25 sparse  +  Dense E5\n(ONNX Runtime, CPU)", fc="#EAF2FB", ec="#4477AA")
    box(xs1[2], y1, w1, h1, "Few-shot rank calibration", "4 channels: z(BM25), z(dense),\nRRF(BM25), RRF(dense)\nlearned fusion + diagonal metric", fc="#E8F5E9", ec="#228833", sub_fs=8.0)
    box(xs1[3], y1, w1, h1, "Calibrated ranking", "fused relevance r_i\nanchor passages (top-k)", fc="#E8F5E9", ec="#228833")
    arrow((xs1[0] + w1, y1 + h1 / 2), (xs1[1], y1 + h1 / 2))
    arrow((xs1[1] + w1, y1 + h1 / 2), (xs1[2], y1 + h1 / 2))
    arrow((xs1[2] + w1, y1 + h1 / 2), (xs1[3], y1 + h1 / 2))

    # Row 2: graph -> path search -> path prior -> reader -> answer
    y2, h2 = 1.55, 1.30
    w2, gap2 = 2.1, 0.35
    xs2 = [0.35 + i * (w2 + gap2) for i in range(5)]
    box(xs2[0], y2, w2, h2, "Passage graph", "edges = 0.45 TF-IDF + 0.25\nentity Jaccard + 0.30 dense\n(top-8 neighbours)", fc="#FFF3E0", ec="#CC7A00", sub_fs=7.9)
    box(xs2[1], y2, w2, h2, "Evidence path search", "weighted A*  +  PUCT-MCTS\npath score: anchor, terminal,\ncoherence, coverage, length", fc="#FFF3E0", ec="#CC7A00", sub_fs=7.9)
    box(xs2[2], y2, w2, h2, "Path-aware reranking", "node prior (decay 0.55^pos)\nrerank r_i + 0.5 * prior_i", fc="#FFF3E0", ec="#CC7A00", sub_fs=7.9)
    box(xs2[3], y2, w2, h2, "Calibrated span reader", "candidate spans -> 34 features\nlistwise ranker trained\non K=32 calibration queries", fc="#F3E5F5", ec="#7B1FA2", sub_fs=7.9)
    box(xs2[4], y2, w2, h2, "Answer + confidence", "top span prediction\nPlatt-scaled confidence", fc="#FDECEA", ec="#C62828", sub_fs=7.9)
    for i in range(4):
        arrow((xs2[i] + w2, y2 + h2 / 2), (xs2[i + 1], y2 + h2 / 2))

    # elbow connector from ranking (row 1) to graph (row 2)
    start = (xs1[3] + w1 / 2, y1)
    mid_y = 3.55
    end_x = xs2[0] + w2 / 2
    ax.plot([start[0], start[0]], [start[1], mid_y], color="#3b4a5a", lw=1.6)
    ax.plot([start[0], end_x], [mid_y, mid_y], color="#3b4a5a", lw=1.6)
    arrow((end_x, mid_y), (end_x, y2 + h2))
    ax.text((start[0] + end_x) / 2 + 0.2, mid_y + 0.10, "calibrated relevance r_i and top passages",
            ha="center", va="bottom", fontsize=8.3, color="#3b4a5a", style="italic")

    # calibration footer
    ax.add_patch(FancyBboxPatch((0.35, 0.35), 12.3, 0.62, boxstyle="round,pad=0.02,rounding_size=0.10",
                                fc="#FAFAFA", ec="#888888", lw=1.2, ls="--"))
    ax.text(6.5, 0.66, "Supervision is calibration-only: K = 32 qtype-stratified queries from a title/passage-disjoint "
                        "calibration split; no test labels are used for fitting (seed = 2026).",
            ha="center", va="center", fontsize=8.8, color="#333333")

    ax.text(6.5, 6.28, "PamojaRAG: CPU-only retrieval-augmented reasoning pipeline for Swahili",
            ha="center", va="center", fontsize=13, fontweight="bold", color="#1c2b3a")
    fig.tight_layout()
    _save(fig, out_dir, "fig0_architecture.png", paths)


def plot_main_comparison(results_dir: Path, out_dir: Path, paths: list[Path]) -> None:
    data = _read(results_dir / "main_results.json").get("benchmarks", {})
    core = [c for c in ["bm25", "dense", "hybrid", "pamoja_zeroshot", "pamoja_full"]
            if all(c in data.get(b, {}) for b in BENCHMARKS)]
    if not core:
        return
    metrics = ["recall@5", "recall@10", "mrr@10", "ndcg@10", "f1"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
    width = 0.16
    for ax, bench in zip(axes, BENCHMARKS):
        x = np.arange(len(core))
        for j, m in enumerate(metrics):
            vals = [data[bench][c]["metrics"].get(m, np.nan) for c in core]
            bars = ax.bar(x + (j - 2) * width, vals, width, label=METRIC_LABELS[m], color=PALETTE[j])
            for b, v in zip(bars, vals):
                if np.isfinite(v):
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5)
        ax.set_xticks(x)
        ax.set_xticklabels([SYSTEM_SHORT.get(c, c) for c in core], rotation=18, ha="right", fontsize=9)
        ax.set_title(BENCH_SHORT.get(bench, bench), fontsize=11)
        ax.grid(axis="y", alpha=0.25)
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("score")
    axes[1].legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(-0.1, 1.13), frameon=False)
    fig.tight_layout()
    _save(fig, out_dir, "fig1_main_comparison.png", paths)


def plot_ablation(results_dir: Path, out_dir: Path, paths: list[Path]) -> None:
    data = _read(results_dir / "main_results.json").get("benchmarks", {})
    ablations = ["pamoja_zeroshot", "pamoja_no_path", "pamoja_astar", "pamoja_mcts", "pamoja_no_fusion",
                 "pamoja_no_metric", "pamoja_whitening", "pamoja_heuristic_reader"]
    if not all("pamoja_full" in data.get(b, {}) for b in BENCHMARKS):
        return
    ablations = [a for a in ablations if all(a in data.get(b, {}) for b in BENCHMARKS)]
    if not ablations:
        return
    metrics = [("ndcg@10", "NDCG@10"), ("mrr@10", "MRR@10"), ("f1", "Answer F1")]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), sharex=True)
    width = 0.26
    y = np.arange(len(ablations))
    for ax, bench in zip(axes, BENCHMARKS):
        for j, (m, lab) in enumerate(metrics):
            full_v = data[bench]["pamoja_full"]["metrics"].get(m, np.nan)
            deltas = [full_v - data[bench][a]["metrics"].get(m, np.nan) for a in ablations]
            ax.barh(y + (j - 1) * width, deltas, width, label=f"full − ablation ({lab})", color=PALETTE[j])
        ax.axvline(0.0, color="#333333", lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels([SYSTEM_SHORT.get(a, a) for a in ablations], fontsize=9)
        ax.set_title(BENCH_SHORT.get(bench, bench), fontsize=11)
        ax.set_xlabel("metric difference (full model − ablation)")
        ax.grid(axis="x", alpha=0.25)
    axes[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    _save(fig, out_dir, "fig2_ablation_deltas.png", paths)


def plot_k_sensitivity(results_dir: Path, out_dir: Path, paths: list[Path]) -> None:
    data = _read(results_dir / "k_sensitivity.json")
    if not any(b in data for b in BENCHMARKS):
        return
    metrics = [("ndcg@10", "NDCG@10", "#228833"), ("mrr@10", "MRR@10", "#4477AA"),
               ("recall@5", "Recall@5", "#66CCEE"), ("f1", "Answer F1", "#EE6677")]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6), sharey=True)
    for ax, bench in zip(axes, BENCHMARKS):
        rows = data.get(bench, {})
        ks = sorted(int(k) for k in rows)
        x = np.arange(len(ks))
        for m, lab, color in metrics:
            vals = [rows[str(k)]["metrics"].get(m, np.nan) for k in ks]
            ax.plot(x, vals, marker="o", ms=4.5, lw=1.6, label=lab, color=color)
            for xi, v in zip(x, vals):
                ax.annotate(f"{v:.2f}", (xi, v), textcoords="offset points", xytext=(0, 5), fontsize=7, ha="center", color=color)
        ax.set_xticks(x)
        ax.set_xticklabels([str(k) for k in ks])
        ax.set_xlabel("k (labeled calibration queries)")
        ax.set_title(BENCH_SHORT.get(bench, bench), fontsize=11)
        ax.grid(alpha=0.25)
        ax.set_ylim(0, 1.0)
    axes[0].set_ylabel("score")
    axes[1].legend(fontsize=8, loc="center", framealpha=0.9)
    fig.tight_layout()
    _save(fig, out_dir, "fig3_k_sensitivity.png", paths)


def plot_reliability(results_dir: Path, out_dir: Path, paths: list[Path]) -> None:
    data = _read(results_dir / "reliability.json")
    if not any(b in data for b in BENCHMARKS):
        return
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for ax, bench in zip(axes, BENCHMARKS):
        r = data.get(bench)
        if not r:
            ax.set_visible(False)
            continue
        ax.plot([0, 1], [0, 1], "--", color="#999999", lw=1, label="perfect calibration")
        for bins_key, label, color, marker in [("bins_platt", "Platt (margin)", "#4477AA", "o"),
                                               ("bins_naive", "sigmoid(margin) uncalibrated", "#EE6677", "s")]:
            bins = [b for b in r.get(bins_key, []) if b.get("n", 0) > 0]
            if not bins:
                continue
            xs = [b["conf"] for b in bins]
            ys = [b["acc"] for b in bins]
            sizes = [20 + 2.5 * b["n"] for b in bins]
            ax.plot(xs, ys, marker=marker, lw=1.4, color=color, label=label)
            ax.scatter(xs, ys, s=sizes, color=color, alpha=0.35, edgecolors="none")
        platt = r.get("platt", {})
        naive = r.get("naive_sigmoid_margin", {})
        txt = (f"Platt ECE={platt.get('ece', float('nan')):.3f}, Brier={platt.get('brier', float('nan')):.3f}\n"
               f"Uncal. ECE={naive.get('ece', float('nan')):.3f}, Brier={naive.get('brier', float('nan')):.3f}\n"
               f"n={r.get('test_valid_n', 0)}, acc(F1>=0.5)={r.get('test_accuracy_f1_0.5', float('nan')):.3f}")
        ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top", fontsize=7.8,
                bbox=dict(boxstyle="round", fc="white", ec="#cccccc", alpha=0.9))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("predicted answer-correct probability")
        ax.set_ylabel("empirical accuracy (F1 >= 0.5)")
        ax.set_title(BENCH_SHORT.get(bench, bench), fontsize=11)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    _save(fig, out_dir, "fig4_confidence_reliability.png", paths)


def plot_qtype_f1(results_dir: Path, out_dir: Path, paths: list[Path]) -> None:
    data = _read(results_dir / "main_results.json").get("benchmarks", {})
    systems = [s for s in ["dense", "hybrid", "pamoja_full"] if all(s in data.get(b, {}) for b in BENCHMARKS)]
    if not systems:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.2), sharey=True)
    width = 0.24
    for ax, bench in zip(axes, BENCHMARKS):
        qtypes = sorted({qt for s in systems for qt, v in data[bench][s].get("qtypes", {}).items() if v.get("n", 0) >= 10})
        if not qtypes:
            ax.set_visible(False)
            continue
        x = np.arange(len(qtypes))
        for j, s in enumerate(systems):
            vals = [data[bench][s].get("qtypes", {}).get(qt, {}).get("f1", np.nan) for qt in qtypes]
            ax.bar(x + (j - (len(systems) - 1) / 2) * width, vals, width, label=SYSTEM_SHORT.get(s, s), color=PALETTE[j])
        ax.set_xticks(x)
        ax.set_xticklabels(qtypes)
        ax.set_xlabel("question type (n >= 10 per benchmark)")
        ax.set_title(BENCH_SHORT.get(bench, bench), fontsize=11)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Answer F1")
    fig.tight_layout()
    _save(fig, out_dir, "fig5_qtype_f1.png", paths)


def plot_human_eval(results_dir: Path, out_dir: Path, paths: list[Path]) -> None:
    summary_path = results_dir / "human_eval" / "summary.json"
    if not summary_path.exists():
        return
    summary = _read(summary_path)
    if summary.get("status") != "annotated":
        return
    rows = summary.get("by_benchmark", {})
    if not rows:
        return
    benches = [b for b in BENCHMARKS if b in rows]
    keys = [("pamoja_win", "PamojaRAG wins", "#228833"), ("tie", "Tie", "#BBBBBB"),
            ("baseline_win", "Baseline wins", "#EE6677"), ("both_wrong", "Both wrong", "#AA3377")]
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    x = np.arange(len(benches))
    bottom = np.zeros(len(benches))
    for k, lab, color in keys:
        vals = np.array([rows[b].get(k, 0) for b in benches], dtype=float)
        ax.bar(x, vals, bottom=bottom, label=lab, color=color)
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels([BENCH_SHORT.get(b, b) for b in benches], fontsize=9)
    ax.set_ylabel("annotated pairs")
    ax.legend(fontsize=8)
    ax.set_title(f"Blind human evaluation (n={summary.get('n_annotations')})")
    fig.tight_layout()
    _save(fig, out_dir, "fig6_human_eval.png", paths)


def make_all_figures(results_dir: Path | str = RESULTS_DIR, figures_dir: Path | str = FIGURES_DIR) -> list[Path]:
    results_dir, figures_dir = Path(results_dir), Path(figures_dir)
    paths: list[Path] = []
    plot_architecture(figures_dir, paths)
    plot_main_comparison(results_dir, figures_dir, paths)
    plot_ablation(results_dir, figures_dir, paths)
    plot_k_sensitivity(results_dir, figures_dir, paths)
    plot_reliability(results_dir, figures_dir, paths)
    plot_qtype_f1(results_dir, figures_dir, paths)
    plot_human_eval(results_dir, figures_dir, paths)
    return paths
