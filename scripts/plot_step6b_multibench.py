#!/usr/bin/env python3
"""
Pure-CPU publication plotting for Step 6B:
  1. fig_multibench_correlation_3x4.{png,pdf}:
     3 rows (Raw Cosine, Linear CKA, De-Meaned Top-32 Overlap O_32) x 4 benchmarks
     (Belebele 19L, XNLI 14L, Global-MMLU 8L, SIB-200 7L) with anti-overlap labels & legend.
  2. fig_multibench_combined_summary.{png,pdf}:
     Top row (3 panels): All 4 benchmarks unified into ONE plot per metric
       (all 48 (language, benchmark) evaluations, y = Relative Performance % of EN,
       distinguished by marker shape per benchmark & color per resource tier).
     Bottom row (2 panels):
       - Left: Per-Language Composite Capability (% of EN averaged across available benchmarks, N=19)
               vs O_32 (with Raw Cosine & CKA correlations annotated).
       - Right: 4-Benchmark Macro-Average Bar Chart (Pearson r & Partial r ctrl Fertility)
                across Raw Cosine, Centered Cosine, Linear CKA, O_32 Parallel, O_32 Non-Parallel.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy import stats

OUT_DIR = Path("/data0/users/lixiaoyang/multilingual-cl-icml27/reports/step6b_multibench_correlation")
RES_PATH = Path("/data0/users/lixiaoyang/multilingual-cl-icml27/results/step6b_multibench_correlation_unclipped.json")

TIER_COLORS = {
    "high_latin": "#1d4ed8",
    "high_nonlatin": "#0284c7",
    "mid_latin": "#0f766e",
    "mid_nonlatin": "#059669",
    "low_nonlatin": "#d97706",
    "low_latin": "#dc2626",
    "ultralow_latin": "#7c2d12",
}
TIER_LABELS = {
    "high_latin": "High (Latin)",
    "high_nonlatin": "High (Non-Latin)",
    "mid_latin": "Mid (Latin)",
    "mid_nonlatin": "Mid (Non-Latin)",
    "low_nonlatin": "Low (Non-Latin)",
    "low_latin": "Low (Latin)",
    "ultralow_latin": "Ultra-Low (Latin)",
}


def partial_pearson(x: np.ndarray, y: np.ndarray, z: np.ndarray):
    rx = x - np.polyval(np.polyfit(z, x, 1), z)
    ry = y - np.polyval(np.polyfit(z, y, 1), z)
    r, p = stats.pearsonr(rx, ry)
    return float(r), float(p)


def smart_annotate(ax, xs, ys, labels):
    """Simple repulsion offsets in data-normalized coords to reduce label collisions."""
    xmin, xmax = float(np.min(xs)), float(np.max(xs))
    ymin, ymax = float(np.min(ys)), float(np.max(ys))
    xr = max(xmax - xmin, 1e-6)
    yr = max(ymax - ymin, 1e-6)

    # Normalized positions
    pts = [((x - xmin) / xr, (y - ymin) / yr, x, y, l) for x, y, l in zip(xs, ys, labels)]
    # Sort top-to-bottom so upper crowded clusters spread vertically
    order = sorted(range(len(pts)), key=lambda i: (-pts[i][1], -pts[i][0]))
    placed = []
    offsets = {}
    candidates = [
        (5, 3), (-16, 3), (5, -9), (-16, -9),
        (7, 8), (-18, 8), (7, -14), (-18, -14),
        (11, 0), (-22, 0), (0, 10), (0, -13),
    ]
    for idx in order:
        nx, ny, x, y, l = pts[idx]
        best_cand = candidates[0]
        best_score = -1e9
        for dx, dy in candidates:
            px = nx + dx * 0.008
            py = ny + dy * 0.012
            if not placed:
                best_cand = (dx, dy)
                break
            min_d = min((px - qx) ** 2 + (py - qy) ** 2 for qx, qy in placed)
            # Small penalty for going outside [0, 1]
            pen = 0.0
            if px > 1.05 or px < -0.05 or py > 1.05 or py < -0.05:
                pen = 0.02
            sc = min_d - pen
            if sc > best_score:
                best_score = sc
                best_cand = (dx, dy)
        placed.append((nx + best_cand[0] * 0.008, ny + best_cand[1] * 0.012))
        offsets[idx] = best_cand

    for i, (x, y, l) in enumerate(zip(xs, ys, labels)):
        dx, dy = offsets[i]
        ax.annotate(
            l.upper(),
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.3,
            fontweight="medium",
            color="#1e293b",
        )


def plot_3x4(data: dict):
    geo = data["geometry"]
    scores = data["scores"]
    corrs = data["correlations"]

    bench_specs = [
        ("belebele", "Belebele Reading (19 langs)"),
        ("xnli", "XNLI Inference (14 langs)"),
        ("gmmlu", "Global-MMLU Knowledge (8 langs)"),
        ("sib200", "SIB-200 Topic (7 langs)"),
    ]
    row_specs = [
        ("raw_cosine_peak", "Raw Cosine Peak (LinguaMap)", "#fff7ed", "#64748b"),
        ("linear_cka_peak", "Unbiased Linear CKA (Parallel)", "#eff6ff", "#2563eb"),
        ("ov32_parallel_peak", "De-Meaned Top-32 Overlap $O_{32}$ (Ours)", "#ecfdf5", "#0f766e"),
    ]

    fig, axes = plt.subplots(3, 4, figsize=(17.2, 11.2), dpi=240)
    for col, (bkey, btitle) in enumerate(bench_specs):
        langs = [l for l in scores[bkey].keys() if l != "en"]
        ys = np.array([scores[bkey][l] for l in langs])
        for row, (mkey, mlabel, box_fc, line_c) in enumerate(row_specs):
            ax = axes[row, col]
            xs = np.array([geo[l][mkey] for l in langs])
            for x, y, l in zip(xs, ys, langs):
                c = TIER_COLORS.get(geo[l]["tier"], "#334155")
                ax.scatter(x, y, s=54, color=c, edgecolors="white", linewidth=0.65, zorder=3)
            smart_annotate(ax, xs, ys, langs)

            slope, intercept = np.polyfit(xs, ys, 1)
            xline = np.linspace(xs.min(), xs.max(), 60)
            ax.plot(xline, slope * xline + intercept, "--", color=line_c, lw=1.6, alpha=0.88, zorder=2)

            st = corrs[bkey]["all"][mkey]
            ax.text(
                0.035, 0.95,
                f"r = {st['pearson_r']:.3f},  ρ = {st['spearman_rho']:.3f}\npartial r = {st['partial_r_ctrl_fert']:.3f}",
                transform=ax.transAxes, va="top", ha="left", fontsize=8.4,
                fontweight="bold" if row == 2 else "normal",
                bbox=dict(boxstyle="round,pad=0.28", fc=box_fc, ec="#cbd5e1", lw=0.85),
            )
            if row == 0:
                ax.set_title(btitle, fontsize=11.0, fontweight="bold", pad=8)
            ax.set_xlabel(mlabel, fontsize=8.8)
            if col == 0:
                ax.set_ylabel("Zero-Shot Accuracy (%)", fontsize=9.2)
            ax.grid(True, linestyle=":", alpha=0.42)
            ax.margins(x=0.10, y=0.10)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label=TIER_LABELS[k], markerfacecolor=TIER_COLORS[k], markersize=7.5)
        for k in TIER_COLORS
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", ncol=7, frameon=True,
        facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.8, bbox_to_anchor=(0.5, 1.005)
    )
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(OUT_DIR / "fig_multibench_correlation_3x4.png", dpi=260, bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_multibench_correlation_3x4.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_multibench_correlation_3x4.png/.pdf")


def plot_combined_summary(data: dict):
    geo = data["geometry"]
    scores = data["scores"]
    corrs = data["correlations"]

    # Build pooled 48 (language, benchmark) pairs with Relative Accuracy (% of EN Base)
    bench_markers = {
        "belebele": ("o", "Belebele (19L)"),
        "xnli": ("^", "XNLI (14L)"),
        "gmmlu": ("s", "Global-MMLU (8L)"),
        "sib200": ("D", "SIB-200 (7L)"),
    }
    pooled = []
    for bkey in ("belebele", "xnli", "gmmlu", "sib200"):
        en_score = scores[bkey]["en"]
        for l, val in scores[bkey].items():
            if l == "en":
                continue
            pooled.append({
                "lang": l,
                "bench": bkey,
                "tier": geo[l]["tier"],
                "rel_acc": 100.0 * val / en_score,
                "fert": geo[l]["fertility"],
                "raw_cosine_peak": geo[l]["raw_cosine_peak"],
                "linear_cka_peak": geo[l]["linear_cka_peak"],
                "ov32_parallel_peak": geo[l]["ov32_parallel_peak"],
                "ov32_nonparallel_peak": geo[l]["ov32_nonparallel_peak"],
            })

    # Per-language composite capability (% of EN averaged across each language's available benchmarks)
    all_langs = list(geo.keys())
    comp_y = {}
    comp_n = {}
    for l in all_langs:
        vals = [100.0 * scores[b][l] / scores[b]["en"] for b in ("belebele", "xnli", "gmmlu", "sib200") if l in scores[b]]
        comp_y[l] = float(np.mean(vals))
        comp_n[l] = len(vals)

    # Print exact unified summary statistics!
    print("\n=== UNIFIED 4-BENCHMARK POOLED (N=48 lang-bench pairs, Relative % of EN) ===")
    y_pool = np.array([p["rel_acc"] for p in pooled])
    f_pool = np.array([p["fert"] for p in pooled])
    pooled_stats = {}
    for mk in ("raw_cosine_peak", "linear_cka_peak", "ov32_parallel_peak", "ov32_nonparallel_peak"):
        x_pool = np.array([p[mk] for p in pooled])
        pr, pp = stats.pearsonr(x_pool, y_pool)
        sr, sp = stats.spearmanr(x_pool, y_pool)
        par_r, par_p = partial_pearson(x_pool, y_pool, f_pool)
        pooled_stats[mk] = (pr, pp, sr, sp, par_r, par_p)
        print(f"  {mk:22s} | r={pr:.4f} (p={pp:.2e}) | rho={sr:.4f} | partial_r(ctrl fert)={par_r:.4f} (p={par_p:.2e})")

    print("\n=== PER-LANGUAGE COMPOSITE CAPABILITY (N=19 langs, Mean % of EN across available benchmarks) ===")
    y_comp = np.array([comp_y[l] for l in all_langs])
    f_comp = np.array([geo[l]["fertility"] for l in all_langs])
    comp_stats = {}
    for mk in ("raw_cosine_peak", "centered_cosine_peak", "linear_cka_peak", "ov32_parallel_peak", "ov32_nonparallel_peak"):
        x_comp = np.array([geo[l][mk] for l in all_langs])
        pr, pp = stats.pearsonr(x_comp, y_comp)
        sr, sp = stats.spearmanr(x_comp, y_comp)
        par_r, par_p = partial_pearson(x_comp, y_comp, f_comp)
        comp_stats[mk] = (pr, pp, sr, sp, par_r, par_p)
        print(f"  {mk:22s} | r={pr:.4f} (p={pp:.2e}) | rho={sr:.4f} | partial_r(ctrl fert)={par_r:.4f} (p={par_p:.2e})")

    # Build Twin-Layout Figure (identical 2x4 Grid & 18.4x9.4 canvas to fig_post_sft_o32_evolution!):
    # Top row (4 panels): (A1) Raw Cosine, (A2) Centered Cosine, (A3) Linear CKA, (A4) O_32 (Ours, Parallel)
    #   — all 4 on identical 19-language 4-benchmark averaged composite Y-axis!
    # Bottom row (2 panels):
    #   (B) Non-Parallel O_32 (Ours, 0 Parallel Sentence Pairs: EN[0:128] vs TGT[128:256])
    #   (C) 4-Benchmark Macro-Average Bar Chart across all 5 metrics.
    fig = plt.figure(figsize=(18.4, 9.4), dpi=240)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.02, 1.0], hspace=0.36, wspace=0.28)

    top_specs = [
        ("raw_cosine_peak", "(A1) Raw Cosine (Parallel)", "Raw Cosine Peak (LinguaMap)", "#fff7ed", "#64748b"),
        ("centered_cosine_peak", "(A2) Centered Cosine (Parallel)", "Centered Cosine Peak (Mean-Centered)", "#fefce8", "#ca8a04"),
        ("linear_cka_peak", "(A3) Linear CKA (Parallel)", "Linear CKA Peak (Parallel)", "#eff6ff", "#2563eb"),
        ("ov32_parallel_peak", "(A4) $O_{32}$ (Ours, Parallel)", "Top-32 Subspace Overlap $O_{32}$ (Parallel)", "#ecfdf5", "#0f766e"),
    ]
    for idx, (mk, title, xlabel, box_fc, line_c) in enumerate(top_specs):
        ax = fig.add_subplot(gs[0, idx])
        xs = np.array([geo[l][mk] for l in all_langs])
        for x, y, l in zip(xs, y_comp, all_langs):
            ax.scatter(x, y, s=58, color=TIER_COLORS[geo[l]["tier"]], edgecolors="white", linewidth=0.65, alpha=0.95, zorder=3)
        smart_annotate(ax, xs, y_comp, all_langs)
        slope, intercept = np.polyfit(xs, y_comp, 1)
        xl = np.linspace(xs.min(), xs.max(), 60)
        ax.plot(xl, slope * xl + intercept, "--", color=line_c, lw=1.7, alpha=0.88, zorder=2)

        pr, _, sr, _, par_r, _ = comp_stats[mk]
        ax.text(
            0.03, 0.96,
            f"19 Langs (4-Bench Avg):\n"
            f"r = {pr:.3f}  (ρ = {sr:.3f})\n"
            f"partial r (ctrl Fert) = {par_r:.3f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=8.0,
            fontweight="bold" if idx == 3 else "normal",
            bbox=dict(boxstyle="round,pad=0.28", fc=box_fc, ec="#cbd5e1", lw=0.85),
        )
        ax.set_title(title, fontsize=10.4, fontweight="bold", pad=7)
        ax.set_xlabel(xlabel, fontsize=8.8)
        if idx == 0:
            ax.set_ylabel("4-Bench Mean Capability (% of EN Base)", fontsize=9.2)
        ax.set_ylim(24, 112)
        ax.margins(x=0.11)
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Bottom-Left (cols 0..1): O_32 Non-Parallel (Strictly Disjoint Sentence Split, 0 Translation Pairs)
    ax_b1 = fig.add_subplot(gs[1, 0:2])
    xs_c = np.array([geo[l]["ov32_nonparallel_peak"] for l in all_langs])
    for x, y, l in zip(xs_c, y_comp, all_langs):
        ax_b1.scatter(x, y, s=66, color=TIER_COLORS[geo[l]["tier"]], edgecolors="white", linewidth=0.7, zorder=3)
    smart_annotate(ax_b1, xs_c, y_comp, all_langs)
    slope, intercept = np.polyfit(xs_c, y_comp, 1)
    xl = np.linspace(xs_c.min(), xs_c.max(), 60)
    ax_b1.plot(xl, slope * xl + intercept, "--", color="#14b8a6", lw=2.0, zorder=2)

    pr_np, _, sr_np, _, par_np, _ = comp_stats["ov32_nonparallel_peak"]
    pr_o, _, sr_o, _, par_o, _ = comp_stats["ov32_parallel_peak"]
    ax_b1.text(
        0.025, 0.96,
        f"Non-Parallel Split-Half (0 Shared Sentences):\n"
        f"• $O_{{32}}$ Non-Parallel:  r = {pr_np:.3f},  ρ = {sr_np:.3f},  partial r = {par_np:.3f}\n"
        f"• vs. $O_{{32}}$ Parallel:  r = {pr_o:.3f},  ρ = {sr_o:.3f},  partial r = {par_o:.3f}",
        transform=ax_b1.transAxes, va="top", ha="left", fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.32", fc="#ecfdf5", ec="#94a3b8", lw=0.9),
    )
    ax_b1.set_title("(B) $O_{32}$ Without Parallel Data (EN[0:128] vs. TGT[128:256])", fontsize=10.6, fontweight="bold", pad=8)
    ax_b1.set_xlabel("Non-Parallel Top-32 Subspace Overlap $O_{32}$ (0 Translation Pairs)", fontsize=9.2)
    ax_b1.set_ylabel("4-Bench Mean Capability (% of EN Base)", fontsize=9.2)
    ax_b1.set_ylim(24, 112)
    ax_b1.margins(x=0.08)
    ax_b1.grid(True, linestyle=":", alpha=0.45)
    ax_b1.spines["top"].set_visible(False)
    ax_b1.spines["right"].set_visible(False)

    # Bottom-Right (cols 2..3): Macro-Average Bar Chart across ALL 3 correlation metrics (r, rho, partial r)
    ax_b2 = fig.add_subplot(gs[1, 2:4])
    metrics_bar = [
        ("raw_cosine_peak", "Raw Cosine\n(LinguaMap)", "#94a3b8"),
        ("centered_cosine_peak", "Centered\nCosine", "#60a5fa"),
        ("linear_cka_peak", "Linear CKA\n(Parallel)", "#2563eb"),
        ("ov32_nonparallel_peak", "$O_{32}$ Non-Par\n(Ours, 0 pairs)", "#14b8a6"),
        ("ov32_parallel_peak", "$O_{32}$ Parallel\n(Ours)", "#0f766e"),
    ]
    bkeys = ("belebele", "xnli", "gmmlu", "sib200")
    macro_r, macro_rho, macro_par = [], [], []
    for mk, _, _ in metrics_bar:
        macro_r.append(float(np.mean([corrs[b]["all"][mk]["pearson_r"] for b in bkeys])))
        macro_rho.append(float(np.mean([corrs[b]["all"][mk]["spearman_rho"] for b in bkeys])))
        macro_par.append(float(np.mean([corrs[b]["all"][mk]["partial_r_ctrl_fert"] for b in bkeys])))

    x_pos = np.arange(len(metrics_bar))
    w = 0.26
    bars1 = ax_b2.bar(x_pos - w, macro_r, width=w, color=[m[2] for m in metrics_bar], alpha=0.62, edgecolor="#1e293b", lw=0.7, label="4-Bench Mean Pearson r")
    bars2 = ax_b2.bar(x_pos, macro_rho, width=w, color=[m[2] for m in metrics_bar], alpha=0.82, hatch="..", edgecolor="#1e293b", lw=0.7, label="4-Bench Mean Spearman ρ")
    bars3 = ax_b2.bar(x_pos + w, macro_par, width=w, color=[m[2] for m in metrics_bar], alpha=1.0, hatch="//", edgecolor="#0f172a", lw=0.8, label="4-Bench Mean Partial r (ctrl Fertility)")

    for b in bars1:
        h = b.get_height()
        ax_b2.text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.6, color="#334155")
    for b in bars2:
        h = b.get_height()
        ax_b2.text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.6, color="#334155")
    for b in bars3:
        h = b.get_height()
        ax_b2.text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0f172a")

    ax_b2.set_xticks(x_pos)
    ax_b2.set_xticklabels([m[1] for m in metrics_bar], fontsize=8.6)
    ax_b2.set_ylim(0, 1.12)
    ax_b2.set_ylabel("Macro-Average Correlation Across 4 Benchmarks", fontsize=9.3)
    ax_b2.set_title("(C) 4-Benchmark Macro-Average (All 3 Correlation Metrics)", fontsize=10.8, fontweight="bold", pad=8)
    ax_b2.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white")
    ax_b2.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_visible(False)

    # Clean top legend for resource tiers (all scatter panels show 19 labeled languages)
    color_handles = [
        Line2D([0], [0], marker="o", color="w", label=TIER_LABELS[k], markerfacecolor=TIER_COLORS[k], markersize=7.5)
        for k in TIER_COLORS
    ]
    fig.legend(
        handles=color_handles, loc="upper center", ncol=7, frameon=True,
        facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.6, bbox_to_anchor=(0.5, 1.01)
    )
    fig.savefig(OUT_DIR / "fig_multibench_combined_summary.png", dpi=260, bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_multibench_combined_summary.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_multibench_combined_summary.png/.pdf")


if __name__ == "__main__":
    data = json.loads(RES_PATH.read_text(encoding="utf-8"))
    plot_3x4(data)
    plot_combined_summary(data)
