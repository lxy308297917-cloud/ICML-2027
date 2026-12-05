#!/usr/bin/env python3
"""
Publication-grade Protocol v2 plotting script (zero-clipped, full datasets, EVAL_RULES.md).
Produces three figures matching the exact visual style of the paper's Step 6B figures,
strictly sourced from Protocol v2 zero-clipped diagnostic results:

  1. fig_v2_multibench_3x4.{png,pdf}:
     3 rows (Raw Cosine, Linear CKA, O_32 Parallel) x 4 benchmarks
     (Belebele 19L, XNLI 14L 5010x3 cyc, Global-MMLU 8L, SIB-200 7L A-G).
  2. fig_v2_multibench_4x4.{png,pdf}:
     4 rows (Raw Cosine, Centered Cosine, Linear CKA, O_32 Parallel) x 4 benchmarks.
  3. fig_v2_multibench_combined_summary.{png,pdf}:
     Top row (4 panels): Benchmark-averaged 19-language composite capability (% of EN Base)
       for EACH metric — (A1) Raw Cosine, (A2) Centered Cosine, (A3) Linear CKA, (A4) O_32 Parallel.
     Bottom row (2 panels):
       (B) O_32 Non-Parallel (0 parallel pairs) on the same 19-language composite Y-axis;
       (C) 4-Benchmark Macro-Average Bar Chart (Pearson r, Spearman rho, Partial r ctrl Fertility)
           across Raw Cosine, Centered Cosine, Linear CKA, O_32 Non-Par, O_32 Parallel.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy import stats

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
DIAG_SUMMARY = PROJECT_ROOT / "results" / "rev1203_unified_eval" / "diag_19lang" / "runs" / "qwen3_4b_base_diag" / "summary.json"
LEGACY_GEO_JSON = PROJECT_ROOT / "results" / "legacy" / "legacy_step6b_multibench_correlation_unclipped.json"
OUT_DIR = PROJECT_ROOT / "results" / "rev1203_unified_eval" / "diag_19lang"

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
    """Repulsion offsets in normalized data coords to avoid label collisions."""
    xmin, xmax = float(np.min(xs)), float(np.max(xs))
    ymin, ymax = float(np.min(ys)), float(np.max(ys))
    xr = max(xmax - xmin, 1e-6)
    yr = max(ymax - ymin, 1e-6)

    pts = [((x - xmin) / xr, (y - ymin) / yr, x, y, l) for x, y, l in zip(xs, ys, labels)]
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
            pen = 0.02 if (px > 1.05 or px < -0.05 or py > 1.05 or py < -0.05) else 0.0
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


def load_v2_data():
    diag = json.loads(DIAG_SUMMARY.read_text(encoding="utf-8"))
    assert diag.get("protocol_version") == "v2", f"EVAL_RULES violation: {diag.get('protocol_version')}"
    assert int(diag.get("total_n_clipped", -1)) == 0, f"EVAL_RULES violation: clipped={diag.get('total_n_clipped')}"
    geo = json.loads(LEGACY_GEO_JSON.read_text(encoding="utf-8"))["geometry"]

    scores: Dict[str, Dict[str, float]] = {"belebele": {}, "xnli": {}, "gmmlu": {}, "sib200": {}}
    gmmlu_counts: Dict[str, int] = {}
    for key, val in diag["results"].items():
        if ":" not in key:
            continue
        t, lang = key.split(":", 1)
        assert int(val["n_clipped"]) == 0, f"Clipped > 0 in {key}"
        if t == "belebele":
            assert int(val["n_samples"]) == 900
            scores["belebele"][lang] = float(val["acc"])
        elif t == "gmmlu":
            # Full Global-MMLU from parquet (14,042 for all standard full langs)
            scores["gmmlu"][lang] = float(val["acc"])
            gmmlu_counts[lang] = int(val["n_samples"])
        elif t == "gmmlu_1k":
            if lang not in scores["gmmlu"]:
                scores["gmmlu"][lang] = float(val["acc"])
                gmmlu_counts[lang] = int(val["n_samples"])
        elif t == "sib":
            assert int(val["n_samples"]) == 204
            scores["sib200"][lang] = float(val["acc"])

    for ckey, cval in diag.get("cyclic", {}).items():
        if ckey.startswith("xnli:"):
            lang = ckey.split(":", 1)[1]
            assert int(cval["n_samples"]) == 5010 and int(cval["n_clipped"]) == 0
            scores["xnli"][lang] = float(cval["mean_acc"])

    # Keep the canonical 8 target langs for Global-MMLU (es, fr, id, ar, bn, te, sw, ha) + en
    # (de & zh are also available in full 14k; report 8L matching Table 1A and also check 10L if needed)
    target_gmmlu_8 = ["en", "es", "fr", "id", "ar", "bn", "te", "sw", "ha"]
    scores["gmmlu_8"] = {l: scores["gmmlu"][l] for l in target_gmmlu_8 if l in scores["gmmlu"]}
    return geo, scores, gmmlu_counts


def compute_corr(langs: List[str], geo: dict, score_map: dict, mkey: str) -> dict:
    xs = np.array([geo[l][mkey] for l in langs], dtype=np.float64)
    ys = np.array([score_map[l] for l in langs], dtype=np.float64)
    fs = np.array([geo[l]["fertility"] for l in langs], dtype=np.float64)
    pr, pp = stats.pearsonr(xs, ys)
    sr, sp = stats.spearmanr(xs, ys)
    par_r, par_p = partial_pearson(xs, ys, fs)
    return {
        "pearson_r": float(pr),
        "pearson_p": float(pp),
        "spearman_rho": float(sr),
        "partial_r_ctrl_fert": float(par_r),
    }


def plot_grid(geo: dict, scores: dict, gmmlu_counts: dict, include_centered: bool = False):
    gmmlu_full_n = min(gmmlu_counts.get(l, 0) for l in ["es", "fr", "id", "ar", "bn", "te", "sw", "ha"])
    gmmlu_tag = "full 14,042" if gmmlu_full_n >= 14042 else f"min {gmmlu_full_n}"
    bench_specs = [
        ("belebele", "Belebele Reading (19 langs, N=900)"),
        ("xnli", "XNLI Inference (14 langs, 5010x3 cyc)"),
        ("gmmlu_8", f"Global-MMLU (8 langs, {gmmlu_tag})"),
        ("sib200", "SIB-200 Topic A-G (7 langs, N=204)"),
    ]
    row_specs = [
        ("raw_cosine_peak", "Raw Cosine Peak (LinguaMap)", "#fff7ed", "#64748b"),
        ("linear_cka_peak", "Unbiased Linear CKA (Parallel)", "#eff6ff", "#2563eb"),
        ("ov32_parallel_peak", "De-Meaned Top-32 Overlap $O_{32}$ (Ours)", "#ecfdf5", "#0f766e"),
    ]
    if include_centered:
        row_specs.insert(1, ("centered_cosine_peak", "Centered Cosine Peak (Mean-Centered)", "#fefce8", "#ca8a04"))

    nrows = len(row_specs)
    fig, axes = plt.subplots(nrows, 4, figsize=(17.2, 3.75 * nrows), dpi=240)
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

            st_d = compute_corr(langs, geo, scores[bkey], mkey)
            ax.text(
                0.035, 0.95,
                f"r = {st_d['pearson_r']:.3f},  ρ = {st_d['spearman_rho']:.3f}\npartial r = {st_d['partial_r_ctrl_fert']:.3f}",
                transform=ax.transAxes, va="top", ha="left", fontsize=8.4,
                fontweight="bold" if row == nrows - 1 else "normal",
                bbox=dict(boxstyle="round,pad=0.28", fc=box_fc, ec="#cbd5e1", lw=0.85),
            )
            if row == 0:
                ax.set_title(btitle, fontsize=10.6, fontweight="bold", pad=8)
            ax.set_xlabel(mlabel, fontsize=8.8)
            if col == 0:
                ax.set_ylabel("Zero-Shot Accuracy (%, V2)", fontsize=9.2)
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
    stem = "fig_v2_multibench_4x4" if include_centered else "fig_v2_multibench_3x4"
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=260, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT_DIR / (stem + '.png')}")


def plot_combined_summary(geo: dict, scores: dict):
    all_langs = list(geo.keys())
    bkeys = ("belebele", "xnli", "gmmlu_8", "sib200")

    # Per-language composite capability (% of EN Base averaged across each language's available V2 benchmarks)
    comp_y = {}
    for l in all_langs:
        vals = [100.0 * scores[b][l] / scores[b]["en"] for b in bkeys if l in scores[b]]
        comp_y[l] = float(np.mean(vals))

    y_comp = np.array([comp_y[l] for l in all_langs], dtype=np.float64)
    f_comp = np.array([geo[l]["fertility"] for l in all_langs], dtype=np.float64)
    comp_stats = {}
    for mk in ("raw_cosine_peak", "centered_cosine_peak", "linear_cka_peak", "ov32_parallel_peak", "ov32_nonparallel_peak"):
        x_comp = np.array([geo[l][mk] for l in all_langs], dtype=np.float64)
        pr, pp = stats.pearsonr(x_comp, y_comp)
        sr, sp = stats.spearmanr(x_comp, y_comp)
        par_r, par_p = partial_pearson(x_comp, y_comp, f_comp)
        comp_stats[mk] = (pr, pp, sr, sp, par_r, par_p)

    # 4-benchmark macro-average correlations
    macro_corrs = {}
    for mk in ("raw_cosine_peak", "centered_cosine_peak", "linear_cka_peak", "ov32_nonparallel_peak", "ov32_parallel_peak"):
        per_b = [compute_corr([l for l in scores[b].keys() if l != "en"], geo, scores[b], mk) for b in bkeys]
        macro_corrs[mk] = {
            "r": float(np.mean([d["pearson_r"] for d in per_b])),
            "rho": float(np.mean([d["spearman_rho"] for d in per_b])),
            "par": float(np.mean([d["partial_r_ctrl_fert"] for d in per_b])),
        }

    # 1) Standalone 1x4 Figure: ONLY the 4 benchmark-averaged scatter panels (A1-A4)
    top_specs = [
        ("raw_cosine_peak", "(A1) Raw Cosine", "Raw Cosine Peak (LinguaMap)", "#fff7ed", "#64748b"),
        ("centered_cosine_peak", "(A2) Centered Cosine", "Centered Cosine Peak (Mean-Centered)", "#fefce8", "#ca8a04"),
        ("linear_cka_peak", "(A3) Linear CKA", "Linear CKA Peak", "#eff6ff", "#2563eb"),
        ("ov32_parallel_peak", "(A4) $O_{32}$ (Ours)", "Top-32 Subspace Overlap $O_{32}$", "#ecfdf5", "#0f766e"),
    ]

    def _draw_top4(axes_row):
        for idx, (mk, title, xlabel, box_fc, line_c) in enumerate(top_specs):
            ax = axes_row[idx]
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
                f"19 Langs (4-Bench Avg, V2):\n"
                f"r = {pr:.3f}  (ρ = {sr:.3f})\n"
                f"partial r (ctrl Fert) = {par_r:.3f}",
                transform=ax.transAxes, va="top", ha="left", fontsize=8.0,
                fontweight="bold" if idx == 3 else "normal",
                bbox=dict(boxstyle="round,pad=0.28", fc=box_fc, ec="#cbd5e1", lw=0.85),
            )
            ax.set_title(title, fontsize=10.6, fontweight="bold", pad=7)
            ax.set_xlabel(xlabel, fontsize=8.8)
            if idx == 0:
                ax.set_ylabel("4-Bench Mean Capability (% of EN Base, V2)", fontsize=9.0)
            ax.set_ylim(24, 112)
            ax.margins(x=0.11)
            ax.grid(True, linestyle=":", alpha=0.45)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    def _draw_bar(ax_b2, title_str: str):
        metrics_bar = [
            ("raw_cosine_peak", "Raw Cosine\n(LinguaMap)", "#94a3b8"),
            ("centered_cosine_peak", "Centered\nCosine", "#60a5fa"),
            ("linear_cka_peak", "Linear CKA", "#2563eb"),
            ("ov32_parallel_peak", "$O_{32}$ (Ours)", "#0f766e"),
        ]
        macro_r = [macro_corrs[mk]["r"] for mk, _, _ in metrics_bar]
        macro_rho = [macro_corrs[mk]["rho"] for mk, _, _ in metrics_bar]
        macro_par = [macro_corrs[mk]["par"] for mk, _, _ in metrics_bar]

        x_pos = np.arange(len(metrics_bar))
        w = 0.25
        bars1 = ax_b2.bar(x_pos - w, macro_r, width=w, color=[m[2] for m in metrics_bar], alpha=0.62, edgecolor="#1e293b", lw=0.7, label="4-Bench Mean Pearson r")
        bars2 = ax_b2.bar(x_pos, macro_rho, width=w, color=[m[2] for m in metrics_bar], alpha=0.82, hatch="..", edgecolor="#1e293b", lw=0.7, label="4-Bench Mean Spearman ρ")
        bars3 = ax_b2.bar(x_pos + w, macro_par, width=w, color=[m[2] for m in metrics_bar], alpha=1.0, hatch="//", edgecolor="#0f172a", lw=0.8, label="4-Bench Mean Partial r (ctrl Fertility)")

        for b in bars1:
            h = b.get_height()
            ax_b2.text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8.0, color="#334155")
        for b in bars2:
            h = b.get_height()
            ax_b2.text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8.0, color="#334155")
        for b in bars3:
            h = b.get_height()
            ax_b2.text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#0f172a")

        ax_b2.set_xticks(x_pos)
        ax_b2.set_xticklabels([m[1] for m in metrics_bar], fontsize=9.2)
        ax_b2.set_ylim(0, 1.15)
        ax_b2.set_ylabel("Macro-Average Correlation (4 Benchmarks, V2)", fontsize=9.2)
        ax_b2.set_title(title_str, fontsize=10.8, fontweight="bold", pad=8)
        ax_b2.legend(loc="upper left", fontsize=8.4, frameon=True, facecolor="white")
        ax_b2.grid(True, axis="y", linestyle=":", alpha=0.45)
        ax_b2.spines["top"].set_visible(False)
        ax_b2.spines["right"].set_visible(False)

    color_handles = [
        Line2D([0], [0], marker="o", color="w", label=TIER_LABELS[k], markerfacecolor=TIER_COLORS[k], markersize=7.5)
        for k in TIER_COLORS
    ]

    # (a) Standalone 1x4 scatter only
    fig1, axes1 = plt.subplots(1, 4, figsize=(18.4, 4.9), dpi=240)
    _draw_top4(axes1)
    fig1.legend(
        handles=color_handles, loc="upper center", ncol=7, frameon=True,
        facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.6, bbox_to_anchor=(0.5, 1.03)
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig1.savefig(OUT_DIR / "fig_v2_multibench_4panel_avg.png", dpi=260, bbox_inches="tight")
    fig1.savefig(OUT_DIR / "fig_v2_multibench_4panel_avg.pdf", bbox_inches="tight")
    plt.close(fig1)
    print(f"Saved {OUT_DIR / 'fig_v2_multibench_4panel_avg.png'}")

    # (b) Standalone bar chart only
    fig2, ax2 = plt.subplots(1, 1, figsize=(8.2, 4.6), dpi=240)
    _draw_bar(ax2, "4-Benchmark Macro-Average Correlation (Protocol v2)")
    plt.tight_layout()
    fig2.savefig(OUT_DIR / "fig_v2_multibench_bar.png", dpi=260, bbox_inches="tight")
    fig2.savefig(OUT_DIR / "fig_v2_multibench_bar.pdf", bbox_inches="tight")
    plt.close(fig2)
    print(f"Saved {OUT_DIR / 'fig_v2_multibench_bar.png'}")

    # (c) Combined 2-row figure (Row 1: 4 scatter panels; Row 2: centered bar chart; NO non-parallel Panel B)
    fig = plt.figure(figsize=(18.4, 9.2), dpi=240)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.05, 0.95], hspace=0.36, wspace=0.28)
    _draw_top4([fig.add_subplot(gs[0, i]) for i in range(4)])
    _draw_bar(fig.add_subplot(gs[1, 1:3]), "(B) 4-Benchmark Macro-Average (All 3 Correlation Metrics, V2)")
    fig.legend(
        handles=color_handles, loc="upper center", ncol=7, frameon=True,
        facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.6, bbox_to_anchor=(0.5, 1.01)
    )
    fig.savefig(OUT_DIR / "fig_v2_multibench_combined_summary.png", dpi=260, bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_v2_multibench_combined_summary.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT_DIR / 'fig_v2_multibench_combined_summary.png'}")


if __name__ == "__main__":
    geo, scores, gmmlu_counts = load_v2_data()
    plot_grid(geo, scores, gmmlu_counts, include_centered=False)
    plot_grid(geo, scores, gmmlu_counts, include_centered=True)
    plot_combined_summary(geo, scores)
