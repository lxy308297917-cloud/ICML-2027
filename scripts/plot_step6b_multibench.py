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
RES_PATH = OUT_DIR / "results.json"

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

    # Build Figure: 2x3 Grid (Top: 3 pooled scatter panels; Bottom: 3 summary panels ->
    #   Bottom-Left: Per-lang Composite vs RawCos/CKA/O32? Better: 2x3 where Top = Pooled 48 pairs for Raw/CKA/O32,
    #   Bottom-Left = Per-Language Composite (19 langs) vs O_32, Bottom-Mid+Right = 4-Bench Macro Bar Chart!)
    fig = plt.figure(figsize=(16.8, 9.6), dpi=240)
    gs = fig.add_gridspec(2, 6, height_ratios=[1.05, 1.0], hspace=0.34, wspace=0.55)

    top_specs = [
        ("raw_cosine_peak", "(A1) All 4 Benchmarks Pooled (N=48): Raw Cosine", "Raw Cosine Peak (LinguaMap)", "#fff7ed", "#64748b"),
        ("linear_cka_peak", "(A2) All 4 Benchmarks Pooled (N=48): Linear CKA", "Unbiased Linear CKA (Parallel)", "#eff6ff", "#2563eb"),
        ("ov32_parallel_peak", "(A3) All 4 Benchmarks Pooled (N=48): $O_{32}$ (Ours)", "De-Meaned Top-32 Overlap $O_{32}$ (Ours)", "#ecfdf5", "#0f766e"),
    ]
    for idx, (mk, title, xlabel, box_fc, line_c) in enumerate(top_specs):
        ax = fig.add_subplot(gs[0, idx * 2 : idx * 2 + 2])
        for bkey, (marker, _) in bench_markers.items():
            sub = [p for p in pooled if p["bench"] == bkey]
            xs = [p[mk] for p in sub]
            ys = [p["rel_acc"] for p in sub]
            cs = [TIER_COLORS[p["tier"]] for p in sub]
            ax.scatter(xs, ys, s=48, c=cs, marker=marker, edgecolors="white", linewidth=0.55, alpha=0.92, zorder=3)
        x_all = np.array([p[mk] for p in pooled])
        slope, intercept = np.polyfit(x_all, y_pool, 1)
        xl = np.linspace(x_all.min(), x_all.max(), 60)
        ax.plot(xl, slope * xl + intercept, "--", color=line_c, lw=1.8, zorder=2)

        pr, _, sr, _, par_r, _ = pooled_stats[mk]
        ax.text(
            0.035, 0.95,
            f"Pooled (N=48):\nr = {pr:.3f},  ρ = {sr:.3f}\npartial r (ctrl Fert) = {par_r:.3f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=8.8,
            fontweight="bold" if idx == 2 else "normal",
            bbox=dict(boxstyle="round,pad=0.3", fc=box_fc, ec="#cbd5e1", lw=0.9),
        )
        ax.set_title(title, fontsize=10.4, fontweight="bold", pad=7)
        ax.set_xlabel(xlabel, fontsize=9.2)
        if idx == 0:
            ax.set_ylabel("Relative Accuracy (% of EN Base)", fontsize=9.4)
        ax.set_ylim(20, 108)
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Bottom-Left (cols 0..2): Per-Language Composite Capability (19 langs) vs O_32
    ax_b1 = fig.add_subplot(gs[1, 0:3])
    xs_c = np.array([geo[l]["ov32_parallel_peak"] for l in all_langs])
    for x, y, l in zip(xs_c, y_comp, all_langs):
        ax_b1.scatter(x, y, s=68, color=TIER_COLORS[geo[l]["tier"]], edgecolors="white", linewidth=0.7, zorder=3)
    smart_annotate(ax_b1, xs_c, y_comp, all_langs)
    slope, intercept = np.polyfit(xs_c, y_comp, 1)
    xl = np.linspace(xs_c.min(), xs_c.max(), 60)
    ax_b1.plot(xl, slope * xl + intercept, "--", color="#0f766e", lw=2.0, zorder=2)

    pr_o, _, sr_o, _, par_o, _ = comp_stats["ov32_parallel_peak"]
    pr_r, _, sr_r, _, par_r, _ = comp_stats["raw_cosine_peak"]
    pr_k, _, sr_k, _, par_k, _ = comp_stats["linear_cka_peak"]
    ax_b1.text(
        0.025, 0.96,
        f"Per-Language Composite (19 langs, mean % of EN):\n"
        f"• $O_{{32}}$ (Ours):    r = {pr_o:.3f},  ρ = {sr_o:.3f},  partial r = {par_o:.3f}\n"
        f"• Linear CKA:   r = {pr_k:.3f},  ρ = {sr_k:.3f},  partial r = {par_k:.3f}\n"
        f"• Raw Cosine:  r = {pr_r:.3f},  ρ = {sr_r:.3f},  partial r = {par_r:.3f}",
        transform=ax_b1.transAxes, va="top", ha="left", fontsize=8.4,
        bbox=dict(boxstyle="round,pad=0.35", fc="#ecfdf5", ec="#94a3b8", lw=0.9),
    )
    ax_b1.set_title("(B) Unified Per-Language Composite Score (19 Languages, 11 Scripts)", fontsize=10.8, fontweight="bold", pad=8)
    ax_b1.set_xlabel("De-Meaned Top-32 Principal Subspace Overlap $O_{32}$ (Ours)", fontsize=9.4)
    ax_b1.set_ylabel("Mean Relative Capability (% of EN)", fontsize=9.4)
    ax_b1.set_ylim(25, 110)
    ax_b1.grid(True, linestyle=":", alpha=0.45)
    ax_b1.spines["top"].set_visible(False)
    ax_b1.spines["right"].set_visible(False)

    # Bottom-Right (cols 3..5): Macro-Average Bar Chart across ALL 3 correlation metrics (r, rho, partial r)
    ax_b2 = fig.add_subplot(gs[1, 3:6])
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

    # Combined top legend for marker shapes (benchmarks) + colors (resource tiers)
    marker_handles = [
        Line2D([0], [0], marker=mk, color="w", label=lbl, markerfacecolor="#475569", markersize=7.2)
        for mk, lbl in bench_markers.values()
    ]
    color_handles = [
        Line2D([0], [0], marker="o", color="w", label=TIER_LABELS[k], markerfacecolor=TIER_COLORS[k], markersize=7.0)
        for k in TIER_COLORS
    ]
    fig.legend(
        handles=marker_handles + color_handles, loc="upper center", ncol=6, frameon=True,
        facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.4, bbox_to_anchor=(0.5, 1.02)
    )
    fig.savefig(OUT_DIR / "fig_multibench_combined_summary.png", dpi=260, bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_multibench_combined_summary.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_multibench_combined_summary.png/.pdf")


if __name__ == "__main__":
    data = json.loads(RES_PATH.read_text(encoding="utf-8"))
    plot_3x4(data)
    plot_combined_summary(data)
