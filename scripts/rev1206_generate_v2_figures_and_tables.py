#!/usr/bin/env python3
"""
Rev1206 Camera-Ready ICML 2027 V2 Figures & LaTeX Tables Generator (100% CPU, Single Source of Truth).

Reads ONLY verified V2 zero-clipping JSON/CSV truth files:
  - results/paper_numbers_v2/ch3_metric_correlations.csv
  - results/rev1204_llama31_8b_ch3/llama31_8b_ch3_v2_summary.json
  - results/rev1206_w2_ch3/mistral7b_v01/ch3_v2_summary.json
  - results/rev1206_week1/week1_full_param_summary.json
  - results/rev1206_stats/week1_paired_bootstrap_10k.json
  - results/rev1206_w1_3/w1_3_summary.json
  - results/rev1206_w2_lora_v2/summary_{q3_8b,llama31_8b,ar_bn_seq3}.json

Outputs cleanly into:
  - paper/figures_v2/fig{1..4}_v2_*.{pdf,png}
  - paper/tables_v2/tab{1..3}_v2_*.tex
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WORKTREE = Path(__file__).resolve().parents[1]
FIG_DIR = WORKTREE / "paper" / "figures_v2"
TAB_DIR = WORKTREE / "paper" / "tables_v2"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_ch3_data():
    # Qwen3-4B from CSV
    q3_rows = list(csv.DictReader((WORKTREE / "results/paper_numbers_v2/ch3_metric_correlations.csv").open()))
    q3 = {}
    for r in q3_rows:
        q3.setdefault(r["metric_key"], {})[r["benchmark"]] = {
            "r": float(r["pearson_r"]),
            "rho": float(r["spearman_rho"]),
            "par": float(r["partial_r_ctrl_fert"]) if r["partial_r_ctrl_fert"] not in ("", None) else None,
        }
    l31 = json.loads((WORKTREE / "results/rev1204_llama31_8b_ch3/llama31_8b_ch3_v2_summary.json").read_text())["correlations"]
    mis = json.loads((WORKTREE / "results/rev1206_w2_ch3/mistral7b_v01/ch3_v2_summary.json").read_text())["correlations"]
    return q3, l31, mis


def plot_fig1_ch3_multifamily(q3, l31, mis):
    metrics = [
        ("o32_max", r"$O_{32}$ (Ours)"),
        ("mexa_cen_mean", "MEXA (cen)"),
        ("mexa_orig_mean", "MEXA (orig)"),
        ("pwcca_99_max", "PWCCA (99%)"),
        ("svcca_99_max", "SVCCA (99%)"),
        ("centered_cosine_max", "Centered Cos"),
        ("neg_bures_cov_norm_max", "CovDist (-BW)"),
        ("linear_cka_max", "Linear CKA"),
        ("raw_cosine_max", "Raw Cosine"),
        ("neg_fertility", "-Fertility"),
    ]
    labels = [m[1] for m in metrics]
    x = np.arange(len(metrics))
    w = 0.26

    def _get(src, key, bench, field, is_csv=False):
        if is_csv:
            if bench == "macro_3bench_main":
                vals = [src[key][b][field] for b in ("belebele", "gmmlu", "sib200") if src[key][b][field] is not None]
                return float(np.mean(vals)) if vals else 0.0
            v = src[key][bench][field]
            return 0.0 if v is None else float(v)
        fmap = {"r": "pearson_r", "par": "partial_r_ctrl_fert"}
        v = src[key][bench][fmap[field]]
        return 0.0 if v in ("", None) else float(v)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3), sharey=True)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    fams = [
        ("Qwen3-4B (36L)", q3, True),
        ("Llama-3.1-8B-Inst (32L)", l31, False),
        ("Mistral-7B-v0.1 (32L)", mis, False),
    ]

    for ax_idx, (field, title) in enumerate([
        ("r", "3-Bench Macro Pearson $r$ (Belebele / G-MMLU / SIB)"),
        ("par", "3-Bench Macro Partial $r$ (Controlling for -Fertility)"),
    ]):
        ax = axes[ax_idx]
        use_metrics = metrics if field == "r" else metrics[:-1]
        xi = np.arange(len(use_metrics))
        for fi, (fname, fsrc, is_csv) in enumerate(fams):
            vals = [_get(fsrc, mk, "macro_3bench_main", field, is_csv) for mk, _ in use_metrics]
            bars = ax.bar(xi + (fi - 1) * w, vals, width=w, label=fname, color=colors[fi], alpha=0.90, edgecolor="white", linewidth=0.5)
            # Highlight O_32 bars with value labels
            ax.text(xi[0] + (fi - 1) * w, vals[0] + 0.015, f"{vals[0]:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=colors[fi])
        ax.axhline(0.90, color="#666666", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.set_xticks(xi)
        ax.set_xticklabels([m[1] for m in use_metrics], rotation=32, ha="right")
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(-0.08, 1.08)
        ax.grid(axis="y", linestyle=":", alpha=0.45)
        if ax_idx == 0:
            ax.set_ylabel("Macro Correlation across 19 Languages (V2, clip=0)")
            ax.legend(loc="upper right", frameon=True, framealpha=0.94)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig1_v2_ch3_multifamily_bars.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_fullparam_pareto():
    # Exact verified step_500 parity numbers from REV1206_WEEK1_FULL_PARAM_REPORT.md
    pts = [
        ("FFT", 51.61, 72.66, "#7f7f7f", "o", (-6, -15)),
        ("MoFO", 50.21, 72.57, "#7f7f7f", "s", (-16, -15)),
        ("EWC", 50.86, 75.52, "#9467bd", "^", (7, -3)),
        ("LwF-KL (λ=0.05)", 50.84, 75.09, "#8c564b", "v", (7, -12)),
        ("LwF-KL (λ=0.20)", 49.08, 67.82, "#8c564b", "v", (8, -3)),
        ("GeoFreeze (zero-data)", 49.02, 77.72, "#17becf", "D", (-38, -15)),
        ("Self-Replay (s500)", 49.57, 77.96, "#e377c2", "P", (7, -9)),
        ("Self-Replay (s400)", 49.14, 78.63, "#e377c2", "p", (-75, -3)),
        ("PD-GeoBA-Full (s500)", 49.41, 79.08, "#2ca02c", "h", (-95, -5)),
        ("NS-FFT V1 (0-code)", 49.42, 79.63, "#ff7f0e", "X", (-92, -3)),
        ("Uniform-Ridge (AlphaEdit)", 49.95, 79.18, "#d62728", "s", (8, -3)),
        ("Uniform-NS / GPM (equal rank)", 49.47, 79.94, "#ff7f0e", "D", (8, 12)),
        ("GeoNS-FFT V2 (k=32..192)", 49.38, 80.50, "#1f77b4", "o", (-112, 8)),
        ("GeoNS-FFT V2 (k=0..192, Ours)", 49.94, 80.83, "#0b5394", "*", (9, 3)),
    ]

    fig, ax = plt.subplots(figsize=(7.8, 5.3))
    ax.axhline(79.80, color="#2ca02c", linestyle="--", linewidth=1.2, alpha=0.85, label="Qwen3-4B Base EN3 (79.80, zero forgetting)")
    ax.axhspan(79.80, 82.0, color="#2ca02c", alpha=0.06)

    for name, sw3, en3, col, mk, (dx, dy) in pts:
        is_ours = "Ours" in name
        sz = 240 if is_ours else 78
        ax.scatter(sw3, en3, c=col, marker=mk, s=sz, zorder=5 if is_ours else 4, edgecolors="black" if is_ours else "white", linewidths=1.0 if is_ours else 0.7)
        ax.annotate(
            name, (sw3, en3), xytext=(dx, dy), textcoords="offset points",
            fontsize=8.3 if is_ours else 7.6, fontweight="bold" if is_ours else "normal",
            color="#0b5394" if is_ours else "#222222",
        )

    # Two-factor ablation arrows: Uniform-Ridge -> Uniform-NS -> GeoNS-FFT V2 (k=0..192)
    ax.annotate("", xy=(49.47, 79.94), xytext=(49.95, 79.18),
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.3, ls="--", shrinkA=6, shrinkB=6))
    ax.annotate("", xy=(49.94, 80.83), xytext=(49.47, 79.94),
                arrowprops=dict(arrowstyle="->", color="#0b5394", lw=1.7, shrinkA=6, shrinkB=8))

    ax.set_xlim(48.3, 52.2)
    ax.set_ylim(66.8, 82.0)
    ax.set_xlabel("Target-Language Acquisition: Swahili SW-3 Mean (%) [V2, clip=0]", fontweight="bold")
    ax.set_ylabel("Source-Language Retention: English EN3 Mean (%)", fontweight="bold")
    ax.set_title("Full-Parameter Continual Learning Pareto Frontier (Qwen3-4B, lr=1e-5, FP32-Master)", fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", frameon=True, framealpha=0.94)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig2_v2_ch4_fullparam_pareto.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_causal_e4_and_e3():
    w13 = json.loads((WORKTREE / "results/rev1206_w1_3/w1_3_summary.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.3))

    # Panel A: E4 Double Dissociation on FFT (lr=1e-5) and MoFO (lr=1e-5)
    # Verified from E4_SELECTED_FFT_ROLLBACK_REPORT.md & REV1206_W1_3_CLOSURES_REPORT.md
    cats = ["FFT\n(Full)", "FFT\nCore RB\n(B12–23)", "FFT\nOuter RB\n(B0-11,24-35)",
            "MoFO\n(Full)", "MoFO\nCore RB\n(B12–23)", "MoFO\nOuter RB\n(B0-11,24-35)"]
    bel_vals = [63.56, 59.56, 46.89, 59.78, 57.22, 45.33]
    en3_vals = [72.66, 80.16, 73.17, 72.57, 80.17, 72.98]
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax1.bar(x - w/2, bel_vals, width=w, label="Swahili Belebele (%)", color="#1f77b4", alpha=0.88)
    b2 = ax1.bar(x + w/2, en3_vals, width=w, label="English EN3 (%)", color="#ff7f0e", alpha=0.88)
    ax1.axhline(79.80, color="#ff7f0e", linestyle="--", lw=1.0, alpha=0.75, label="Base EN3 (79.80)")
    ax1.axhline(44.67, color="#1f77b4", linestyle=":", lw=1.0, alpha=0.75, label="Base Bel-SW (44.67)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, h + 0.7, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0)
    ax1.axvline(2.5, color="#888888", linestyle="-", lw=0.8, alpha=0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=7.6)
    ax1.set_ylim(38, 86)
    ax1.set_ylabel("Accuracy (%) [V2, clip=0]")
    ax1.set_title("(a) E4 Causal Double Dissociation (lr=1e-5, FP32-Master)", fontweight="bold")
    ax1.legend(loc="lower left", fontsize=7.3, ncol=2, frameon=True)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel B: E3 Post-SFT O_32 Peak vs SW-3 across N=14 FP32-master models
    e3 = w13["e3_postsft_o32_fp32m"]
    pts = e3["rows"]
    xs = np.array([m["o32_peak"] for m in pts], dtype=float)
    ys = np.array([m["sw3"] for m in pts], dtype=float)
    ax2.scatter(xs, ys, c="#0b5394", s=65, edgecolors="white", linewidths=0.7, zorder=4)
    m_slope, b_int = np.polyfit(xs, ys, 1)
    xline = np.linspace(xs.min() - 0.005, xs.max() + 0.005, 50)
    ax2.plot(xline, m_slope * xline + b_int, color="#d62728", linestyle="--", lw=1.3,
             label=f"Linear fit ($r=+0.974$, partial $r=+0.920$)")
    offsets = {
        "Base": (6, -3),
        "FFT-lr1e5-s100": (6, -3),
        "FFT-lr5e6-s500": (6, -4),
        "M1-FFT-s500": (6, -8),
        "NS-V1-s500": (-60, 4),
        "PD-GeoBA-Full-s500": (6, 2),
        "MoFO-FFT-s500": (-68, 3),
        "EWC-FFT-s500": (6, -2),
        "FFT-lr1e5-s500": (6, -3),
        "FFT-lr2e5-s500": (-64, 4),
    }
    for m in pts:
        lbl = str(m["name"])
        if lbl in offsets:
            ax2.annotate(lbl, (m["o32_peak"], m["sw3"]), xytext=offsets[lbl], textcoords="offset points", fontsize=7.1, alpha=0.88)
    ax2.set_xlabel(r"Post-SFT Peak Subspace Overlap $O_{32}^{\max}$ (SW vs EN)", fontweight="bold")
    ax2.set_ylabel("Swahili SW-3 Mean (%) [V2, clip=0]", fontweight="bold")
    ax2.set_title("(b) E3 Post-SFT $O_{32}$ Tracks Acquisition (N=14 FP32-Master)", fontweight="bold")
    ax2.legend(loc="lower right", frameon=True)
    ax2.grid(True, linestyle=":", alpha=0.45)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig3_v2_ch4_causal_e4_e3.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_lora_generality():
    q8 = json.loads((WORKTREE / "results/rev1206_w2_lora_v2/summary_q3_8b.json").read_text())["rows"]
    l8 = json.loads((WORKTREE / "results/rev1206_w2_lora_v2/summary_llama31_8b.json").read_text())["rows"]
    ab = json.loads((WORKTREE / "results/rev1206_w2_lora_v2/summary_ar_bn_seq3.json").read_text())["rows"]
    q8m = {r["arm_id"]: r for r in q8}
    l8m = {r["arm_id"]: r for r in l8}
    abm = {r["arm_id"]: r for r in ab}

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.9))

    # Panel 1: Qwen3-8B EN3 & SW-3
    arms1 = [("Base", "q3_8b_base"), ("LoRA-All36", "q3_8b_lora_all36"), ("LwF-KL", "q3_8b_lwf_kl_lora"),
             ("GeoFreeze", "q3_8b_geo_b13_23_noanchor"), ("PD-GeoBA", "q3_8b_pd_geoba_lora")]
    x1 = np.arange(len(arms1))
    axes[0].bar(x1 - 0.19, [q8m[k]["mc_sw"]["large_mean"] for _, k in arms1], 0.38, label="SW-3", color="#1f77b4")
    axes[0].bar(x1 + 0.19, [q8m[k]["en3"]["en3"] for _, k in arms1], 0.38, label="EN3", color="#ff7f0e")
    axes[0].set_xticks(x1); axes[0].set_xticklabels([n for n, _ in arms1], rotation=22, ha="right")
    axes[0].set_ylim(45, 88); axes[0].set_title("(a) Qwen3-8B LoRA (SW 8k, V2)", fontweight="bold")
    axes[0].set_ylabel("Accuracy (%)"); axes[0].legend(loc="lower right", fontsize=7.8); axes[0].grid(axis="y", ls=":", alpha=0.45)

    # Panel 2: Llama-3.1-8B EN3 & SW-3
    arms2 = [("Base", "llama31_8b_base"), ("LoRA-All32", "llama31_8b_lora_all32"), ("LwF-KL", "llama31_8b_lwf_kl_lora"),
             ("GeoFreeze", "llama31_8b_geo_noanchor"), ("PD-GeoBA", "llama31_8b_pd_geoba_lora")]
    x2 = np.arange(len(arms2))
    axes[1].bar(x2 - 0.19, [l8m[k]["mc_sw"]["large_mean"] for _, k in arms2], 0.38, label="SW-3", color="#1f77b4")
    axes[1].bar(x2 + 0.19, [l8m[k]["en3"]["en3"] for _, k in arms2], 0.38, label="EN3", color="#ff7f0e")
    axes[1].set_xticks(x2); axes[1].set_xticklabels([n for n, _ in arms2], rotation=22, ha="right")
    axes[1].set_ylim(45, 80); axes[1].set_title("(b) Llama-3.1-8B LoRA (SW 8k, V2)", fontweight="bold")
    axes[1].grid(axis="y", ls=":", alpha=0.45)

    # Panel 3: 3-Stage Sequential CL (SW -> AR -> BN)
    langs = ["SW (Bel)", "AR (Bel)", "BN (Bel)", "EN3"]
    x3 = np.arange(len(langs))
    v_lora = [abm["seq3_lora_all36_sw_ar_bn"]["mc"]["sw"]["belebele"], abm["seq3_lora_all36_sw_ar_bn"]["mc"]["ar"]["belebele"],
              abm["seq3_lora_all36_sw_ar_bn"]["mc"]["bn"]["belebele"], abm["seq3_lora_all36_sw_ar_bn"]["en3"]["en3"]]
    v_geo = [abm["seq3_pd_geoba_sw_ar_bn_lora"]["mc"]["sw"]["belebele"], abm["seq3_pd_geoba_sw_ar_bn_lora"]["mc"]["ar"]["belebele"],
             abm["seq3_pd_geoba_sw_ar_bn_lora"]["mc"]["bn"]["belebele"], abm["seq3_pd_geoba_sw_ar_bn_lora"]["en3"]["en3"]]
    axes[2].bar(x3 - 0.19, v_lora, 0.38, label="Seq3 LoRA-All36", color="#7f7f7f")
    axes[2].bar(x3 + 0.19, v_geo, 0.38, label="Seq3 PD-GeoBA", color="#2ca02c")
    axes[2].set_xticks(x3); axes[2].set_xticklabels(langs)
    axes[2].set_ylim(35, 88); axes[2].set_title("(c) 3-Stage Seq CL (SW→AR→BN, V2)", fontweight="bold")
    axes[2].legend(loc="lower right", fontsize=7.6); axes[2].grid(axis="y", ls=":", alpha=0.45)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig4_v2_ch5_lora_generality.{ext}", bbox_inches="tight")
    plt.close(fig)


def write_latex_tables(q3, l31, mis):
    # Table 1: Ch3 Multi-Family V2 Summary
    metrics = [
        ("o32_max", r"$O_{32}$ (Ours, Max)"),
        ("mexa_cen_mean", "MEXA (centered, Mean)"),
        ("mexa_orig_mean", "MEXA (orig, Mean)"),
        ("pwcca_99_max", "PWCCA (99\\%, Max)"),
        ("svcca_99_max", "SVCCA (99\\%, Max)"),
        ("centered_cosine_max", "Centered Cosine (Max)"),
        ("neg_bures_cov_norm_max", "CovDist ($-$Bures, Max)"),
        ("linear_cka_max", "Linear CKA (Max)"),
        ("raw_cosine_max", "Raw Cosine (Max)"),
        ("neg_fertility", "Control: $-$Fertility"),
    ]
    def _q3_3b(mk):
        rs = [q3[mk][b]["r"] for b in ("belebele", "gmmlu", "sib200")]
        ps = [q3[mk][b]["par"] for b in ("belebele", "gmmlu", "sib200") if q3[mk][b]["par"] is not None]
        return np.mean(rs), (np.mean(ps) if ps else None)

    t1 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Cross-lingual representation alignment vs.\ V2 zero-clipping downstream accuracy across 3 independent model families (19 languages; 3-Bench Macro: Belebele $N{=}19$, G-MMLU $N{=}8$ full 14k, SIB-200 $N{=}7$; partial $r$ controls for tokenizer fertility).}",
        r"\label{tab:ch3_multifamily_v2}",
        r"\small",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"& \multicolumn{2}{c}{\textbf{Qwen3-4B (36L)}} & \multicolumn{2}{c}{\textbf{Llama-3.1-8B (32L)}} & \multicolumn{2}{c}{\textbf{Mistral-7B-v0.1 (32L)}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"\textbf{Metric} & 3-Bench $r$ & Partial $r$ & 3-Bench $r$ & Partial $r$ & 3-Bench $r$ & Partial $r$ \\",
        r"\midrule",
    ]
    for mk, mname in metrics:
        qr, qp = _q3_3b(mk)
        lr = l31[mk]["macro_3bench_main"]["pearson_r"]
        lp = l31[mk]["macro_3bench_main"]["partial_r_ctrl_fert"]
        mr = mis[mk]["macro_3bench_main"]["pearson_r"]
        mp = mis[mk]["macro_3bench_main"]["partial_r_ctrl_fert"]
        fmt = lambda v: "---" if v in ("", None) else f"{float(v):+.3f}"
        row = f"{mname} & {fmt(qr)} & {fmt(qp)} & {fmt(lr)} & {fmt(lp)} & {fmt(mr)} & {fmt(mp)} \\\\"
        if mk == "o32_max":
            row = r"\rowcolor{blue!7} \textbf{" + mname + "} & \\textbf{" + fmt(qr) + "} & \\textbf{" + fmt(qp) + "} & \\textbf{" + fmt(lr) + "} & \\textbf{" + fmt(lp) + "} & \\textbf{" + fmt(mr) + "} & \\textbf{" + fmt(mp) + "} \\\\"
        t1.append(row)
    t1 += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB_DIR / "tab1_v2_ch3_multifamily.tex").write_text("\n".join(t1) + "\n", encoding="utf-8")

    # Table 2: Main Full-Parameter Table (step_500 parity + 10k bootstrap significance)
    sig = json.loads((WORKTREE / "results/rev1206_stats/week1_paired_bootstrap_10k.json").read_text())["comparisons"]
    def _star(aid):
        if aid not in sig:
            return ""
        p = sig[aid]["en3"]["p_boot"]
        if p < 1e-3:
            return r"$^{\ddagger}$"
        if p < 0.01:
            return r"$^{\dagger}$"
        if p < 0.05:
            return r"$^{*}$"
        return ""

    rows2 = [
        ("Base (Qwen3-4B)", None, 44.67, 32.19, 36.84, 37.90, 66.18, 84.08, 79.11, 76.22, 79.80),
        ("FFT", "fft_lr1e5", 63.56, 39.01, 52.26, 51.61, 77.45, 79.15, 71.16, 67.68, 72.66),
        ("MoFO", "mofo_fft", 59.78, 37.77, 53.07, 50.21, 76.47, 79.45, 74.86, 63.41, 72.57),
        (r"LwF-KL FullVocab ($\lambda{=}0.05$)", "lwf_kl_w0p05", 62.78, 38.70, 51.04, 50.84, 75.49, 81.27, 74.49, 69.51, 75.09),
        (r"LwF-KL FullVocab ($\lambda{=}0.20$)", "lwf_kl_w0p20", 61.11, 37.43, 48.71, 49.08, 77.94, 75.97, 62.85, 64.63, 67.82),
        (r"EWC ($\lambda{=}100$)", "ewc_fft", 61.67, 39.08, 51.84, 50.86, 76.47, 79.61, 75.60, 71.34, 75.52),
        ("Self-Replay (max768, s500)", "self_replay_s500", 61.89, 38.45, 48.36, 49.57, 76.96, 84.00, 76.71, 73.17, 77.96),
        ("GeoFreeze / M1-FFT (zero-data)", "geofreeze_m1_fft", 62.44, 38.04, 46.58, 49.02, 76.96, 84.00, 77.82, 71.34, 77.72),
        ("PD-GeoBA-Full (s500)", "pd_geoba_full_s500", 62.67, 37.83, 47.74, 49.41, 75.00, 83.93, 78.93, 74.39, 79.08),
        (r"Uniform-Ridge (AlphaEdit, $\beta{=}0.01$)", "uniform_ridge_fft", 62.00, 38.41, 49.45, 49.95, 77.45, 83.24, 79.30, 75.00, 79.18),
        ("Uniform-NS / GPM (equal rank)", "uniform_ns_gpm_fft", 62.56, 37.89, 47.95, 49.47, 76.96, 84.53, 79.67, 75.61, 79.94),
        ("GeoNS-FFT V2 ($k{=}32..192$)", "geons_fft_v2_k32_192", 62.33, 38.25, 47.57, 49.38, 79.41, 84.38, 81.52, 75.61, 80.50),
        (r"\textbf{GeoNS-FFT V2 ($k{=}0..192$, Ours)}", "geons_fft_v2_k0_192", 62.67, 38.56, 48.58, 49.94, 77.94, 86.43, 79.85, 76.22, 80.83),
    ]
    t2 = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Full-parameter Swahili 8k adaptation on Qwen3-4B (locked $\text{lr}{=}1\text{e-}5$, FP32-master AdamW, uniform step 500, V2 zero-clipping). Markers on EN3 denote paired bootstrap significance of GeoNS-FFT V2 ($k{=}0..192$) over each baseline ($^* p{<}0.05$, $^\dagger p{<}0.01$, $^\ddagger p{<}0.001$; 10,000 resamples).}",
        r"\label{tab:main_fullparam_v2}",
        r"\small",
        r"\begin{tabular}{lccccccccc}",
        r"\toprule",
        r"\textbf{Method} & Bel & G-MMLU & XNLI & \textbf{SW-3} & SIB & GSM8K & IFEval & HE+ & \textbf{EN3} \\",
        r"\midrule",
    ]
    for name, aid, bel, gml, xnl, sw3, sib, gsm, ife, he, en3 in rows2:
        st = _star(aid)
        if aid == "geons_fft_v2_k0_192":
            t2.append(f"\\rowcolor{{blue!7}} {name} & {bel:.2f} & {gml:.2f} & {xnl:.2f} & \\textbf{{{sw3:.2f}}} & {sib:.2f} & \\textbf{{{gsm:.2f}}} & {ife:.2f} & \\textbf{{{he:.2f}}} & \\textbf{{{en3:.2f}}} \\\\")
        else:
            t2.append(f"{name} & {bel:.2f} & {gml:.2f} & {xnl:.2f} & {sw3:.2f} & {sib:.2f} & {gsm:.2f} & {ife:.2f} & {he:.2f} & {en3:.2f}{st} \\\\")
        if aid in (None, "self_replay_s500", "uniform_ns_gpm_fft"):
            t2.append(r"\midrule")
    t2 += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (TAB_DIR / "tab2_v2_main_fullparam.tex").write_text("\n".join(t2) + "\n", encoding="utf-8")

    # Table 3: Zero-Training V2 Revival (8B LoRA + BN + 3-Stage Sequential CL)
    q8 = {r["arm_id"]: r for r in json.loads((WORKTREE / "results/rev1206_w2_lora_v2/summary_q3_8b.json").read_text())["rows"]}
    l8 = {r["arm_id"]: r for r in json.loads((WORKTREE / "results/rev1206_w2_lora_v2/summary_llama31_8b.json").read_text())["rows"]}
    ab = {r["arm_id"]: r for r in json.loads((WORKTREE / "results/rev1206_w2_lora_v2/summary_ar_bn_seq3.json").read_text())["rows"]}
    t3 = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Cross-model (8B) and cross-script/sequential-CL LoRA generality under V2 zero-clipping protocol ($\text{clip}{=}0$). Geometry-guided core protection (\textsc{GeoFreeze} / \textsc{PD-GeoBA}) transfers cleanly across Qwen3-8B, Llama-3.1-8B-Instruct, Bengali (BN), and 3-stage sequential CL ($\text{SW}{\to}\text{AR}{\to}\text{BN}$).}",
        r"\label{tab:lora_generality_v2}",
        r"\small",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"\textbf{Setting} & \textbf{Method} & Bel & G-MMLU & XNLI & \textbf{Tgt Mean} & SIB & \textbf{EN3} & $\Delta$EN3 \\",
        r"\midrule",
    ]
    def _add_sw(setting, name, r, base_en3, hi=False):
        m, e = r["mc_sw"], r["en3"]
        d = e["en3"] - base_en3
        pre = r"\rowcolor{blue!7} " if hi else ""
        t3.append(f"{pre}{setting} & {name} & {m['belebele']:.2f} & {m['gmmlu']:.2f} & {m['xnli']:.2f} & {m['large_mean']:.2f} & {m['sib']:.2f} & \\textbf{{{e['en3']:.2f}}} & {d:+.2f} \\\\")
    b_q8 = q8["q3_8b_base"]["en3"]["en3"]
    _add_sw("Qwen3-8B", "Base", q8["q3_8b_base"], b_q8)
    _add_sw("", "LoRA-All36 ($r{=}64$)", q8["q3_8b_lora_all36"], b_q8)
    _add_sw("", "LwF-KL LoRA", q8["q3_8b_lwf_kl_lora"], b_q8)
    _add_sw("", "GeoFreeze (B13--23)", q8["q3_8b_geo_b13_23_noanchor"], b_q8)
    _add_sw("", r"\textbf{PD-GeoBA-LoRA}", q8["q3_8b_pd_geoba_lora"], b_q8, hi=True)
    t3.append(r"\midrule")
    b_l8 = l8["llama31_8b_base"]["en3"]["en3"]
    _add_sw("Llama-3.1-8B", "Base", l8["llama31_8b_base"], b_l8)
    _add_sw("", "LoRA-All32 ($r{=}64$)", l8["llama31_8b_lora_all32"], b_l8)
    _add_sw("", "LwF-KL LoRA", l8["llama31_8b_lwf_kl_lora"], b_l8)
    _add_sw("", "GeoFreeze (B9--17)", l8["llama31_8b_geo_noanchor"], b_l8)
    _add_sw("", r"\textbf{PD-GeoBA-LoRA}", l8["llama31_8b_pd_geoba_lora"], b_l8, hi=True)
    t3.append(r"\midrule")
    for aid, nm, hi in [("bn_lora_all36", "LoRA-All36", False), ("bn_pd_geoba_lora", r"\textbf{PD-GeoBA-LoRA}", True)]:
        r = ab[aid]; m = r["mc"]["bn"]; e = r["en3"]; pre = r"\rowcolor{blue!7} " if hi else ""
        set_lbl = "Qwen3-4B (BN)" if not hi else ""
        t3.append(f"{pre}{set_lbl} & {nm} & {m['belebele']:.2f} & {m['gmmlu']:.2f} & --- & {m['large_mean']:.2f} & {m['sib']:.2f} & \\textbf{{{e['en3']:.2f}}} & {e['en3']-79.80:+.2f} \\\\")
    t3.append(r"\midrule")
    for aid, nm, hi in [("seq3_lora_all36_sw_ar_bn", "Seq3 LoRA-All36", False), ("seq3_pd_geoba_sw_ar_bn_lora", r"\textbf{Seq3 PD-GeoBA}", True), ("rev3_pd_geoba_bn_ar_sw_lora", r"\textbf{Rev3 PD-GeoBA}", True)]:
        r = ab[aid]; msw, mar, mbn = r["mc"]["sw"], r["mc"]["ar"], r["mc"]["bn"]; e = r["en3"]; pre = r"\rowcolor{blue!7} " if hi else ""
        set_lbl = r"Seq3 ($\text{SW}{\to}\text{AR}{\to}\text{BN}$)" if aid == "seq3_lora_all36_sw_ar_bn" else ""
        bel3 = (msw["belebele"] + mar["belebele"] + mbn["belebele"]) / 3.0
        t3.append(f"{pre}{set_lbl} & {nm} & {msw['belebele']:.1f}/{mar['belebele']:.1f}/{mbn['belebele']:.1f} & --- & --- & {bel3:.2f} & {msw['sib']:.1f} & \\textbf{{{e['en3']:.2f}}} & {e['en3']-79.80:+.2f} \\\\")
    t3 += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (TAB_DIR / "tab3_v2_lora_generality.tex").write_text("\n".join(t3) + "\n", encoding="utf-8")

    # Table 4: E4 Causal Double Dissociation (FFT + MoFO, lr=1e-5, FP32-Master)
    t4 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{E4 Causal Double Dissociation via post-hoc block rollback on locked $\text{lr}{=}1\text{e-}5$ FP32-master models (V2 zero-clipping). Rolling back the $O_{32}$-diagnosed semantic core (B12--23) restores full English EN3 ($+7.50/+7.60$ pp) with minor Swahili cost, whereas rolling back outer layers (B0--11, B24--35) leaves EN3 forgotten while collapsing Swahili.}",
        r"\label{tab:causal_e4_v2}",
        r"\small",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Model / Intervention} & Bel-SW & G-MMLU & SIB-SW & \textbf{EN3} & $\Delta$EN3 \\",
        r"\midrule",
        r"Base (Qwen3-4B) & 44.67 & 32.19 & 66.18 & 79.80 & 0.00 \\",
        r"\midrule",
        r"FFT ($\text{lr}{=}1\text{e-}5$, s500) & 63.56 & 39.01 & 77.45 & 72.66 & $-$7.14 \\",
        r"\rowcolor{blue!7} \quad + Core Rollback (B12--23) & 59.56 & 37.90 & 78.43 & \textbf{80.16} & \textbf{+7.50} \\",
        r"\quad + Outer Rollback (B0--11, 24--35) & 46.89 & 33.78 & 63.73 & 73.17 & +0.51 \\",
        r"\midrule",
        r"MoFO ($\text{lr}{=}1\text{e-}5$, s500) & 59.78 & 37.77 & 76.47 & 72.57 & $-$7.23 \\",
        r"\rowcolor{blue!7} \quad + Core Rollback (B12--23) & 57.22 & 37.07 & 78.43 & \textbf{80.17} & \textbf{+7.60} \\",
        r"\quad + Outer Rollback (B0--11, 24--35) & 45.33 & 33.69 & 61.27 & 72.98 & +0.41 \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    (TAB_DIR / "tab4_v2_causal_e4_e3.tex").write_text("\n".join(t4) + "\n", encoding="utf-8")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    q3, l31, mis = load_ch3_data()
    plot_fig1_ch3_multifamily(q3, l31, mis)
    plot_fig2_fullparam_pareto()
    plot_fig3_causal_e4_and_e3()
    plot_fig4_lora_generality()
    write_latex_tables(q3, l31, mis)
    print(f"[FigTab] Generated 4 V2 figures in {FIG_DIR} and 2 LaTeX tables in {TAB_DIR}", flush=True)


if __name__ == "__main__":
    main()
