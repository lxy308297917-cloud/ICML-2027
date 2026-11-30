#!/usr/bin/env python3
"""
ICML 2027 Camera-Ready English Publication Figure Suite — Part 2 (Step 5 Deepening):
  - fig5_classic_cl_and_mistral.{pdf,png}:
      (A) Classic Continual Learning Head-to-Head Pareto Frontier (Qwen3-4B SW 8k)
      (B) Non-Qwen 3rd Model Family (Mistral-7B-v0.1, 32L): SW Belebele vs EN GSM8K
  - fig6_sequential_cl_trajectory.{pdf,png}:
      (A) 3-Stage Sequential Multilingual CL (24k non-EN instructions): EN3 Trajectory
      (B) Stage-3 4-Language Final Profile (SW / AR / BN / EN & 11-Task Average)
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
FIG_DIR = PROJECT_ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_VERM = "#D55E00"
C_ORANGE = "#E69F00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GRAY = "#6E6E6E"
C_DARK = "#222222"


def save_both(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.pdf", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"[ICML-Fig] Saved {FIG_DIR / stem}.pdf & .png")


def make_fig5_classic_cl_and_mistral():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.5), gridspec_kw={"width_ratios": [1.26, 1.0]})

    # Panel A: Complete Locked SW 8k Pareto Frontier (Classic CL + 16.67% Budget-Matched Sparse + Param-Matched LoRA!)
    methods = [
        # (name, EN3, SW4, color, marker, size, (dx, dy))
        ("LinguaMap-Late4", 78.99, 95.49, C_GRAY, "v", 65, (-6.2, 1.5)),
        ("Edge-6L (16.7%)", 79.46, 133.65, C_GRAY, "s", 58, (-5.6, -15.0)),
        ("SSU (16.7%)", 78.77, 135.64, C_GRAY, "d", 62, (-7.8, -23.5)),
        ("Spread-6L (16.7%)", 76.42, 141.91, C_GRAY, "p", 64, (-0.3, -13.5)),
        ("HFT (16.7%)", 74.44, 144.32, C_GRAY, "h", 66, (-6.8, -12.0)),
        ("Replay-128 FFT", 62.90, 145.78, C_VERM, "X", 72, (0.5, -6.5)),
        ("FFT (36L)", 71.33, 141.86, C_VERM, "o", 68, (-4.2, -4.5)),
        ("MoFO (16.7% dyn, 7h)", 70.54, 153.44, C_VERM, "P", 76, (-8.0, 6.2)),
        ("LoRA-All36 (r=64)", 71.14, 149.22, C_ORANGE, "o", 66, (-7.2, -0.5)),
        ("LoRA-All36 (r=46, 95M)", 73.02, 149.07, C_ORANGE, "s", 66, (-9.8, 15.0)),
        ("Replay-800 LoRA", 72.58, 137.87, C_ORANGE, "^", 68, (-6.5, -8.5)),
        ("L2-SP LoRA", 73.58, 150.26, C_PURPLE, "D", 66, (-3.6, 8.8)),
        ("LwF-KL LoRA", 75.11, 142.39, C_SKY, "s", 68, (-3.6, -16.8)),
        ("PD-GeoBA-LoRA\n(Ours, 95M, 3s)", 80.00, 149.69, C_TEAL, "*", 185, (-5.1, 6.5)),
        ("PD-GeoBA-Full\n(Ours, 2.62B, 2s)", 78.44, 162.41, C_BLUE, "*", 195, (-7.8, -0.5)),
    ]
    ax1.axvline(79.80, color=C_DARK, linestyle="--", lw=1.2, alpha=0.75)
    ax1.text(80.18, 96, "Untouched Base (79.80)", rotation=90, va="bottom", ha="left", fontsize=7.3, color=C_DARK)
    ax1.axvspan(78.0, 81.2, color=C_TEAL, alpha=0.07)
    ax1.plot([78.44, 80.00], [162.41, 149.69], color=C_BLUE, lw=1.5, ls=":", alpha=0.7, zorder=3)

    for lbl, ex, sy, col, mk, sz, (dx, dy) in methods:
        ec = "black" if mk == "*" else "white"
        ax1.scatter([ex], [sy], color=col, marker=mk, s=sz, zorder=5, edgecolors=ec, linewidths=0.7)
        ax1.annotate(lbl, xy=(ex, sy), xytext=(ex + dx, sy + dy),
                     fontsize=6.9, fontweight="bold" if "Ours" in lbl else "normal", color=col if "Ours" in lbl else C_DARK,
                     arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.7))

    ax1.errorbar([80.00], [149.69], xerr=[0.29], yerr=[0.37], fmt="none", ecolor=C_TEAL, elinewidth=1.5, capsize=3, zorder=4)
    ax1.errorbar([78.44], [162.41], xerr=[0.07], yerr=[0.89], fmt="none", ecolor=C_BLUE, elinewidth=1.5, capsize=3, zorder=4)
    ax1.set_xlabel("English 3-Task Mean: GSM8K / IFEval / HumanEval+ (%)")
    ax1.set_ylabel("Swahili 4-Task Composite Index (Canonical Suite-A)")
    ax1.set_title("(A) Complete SW 8k Pareto: CL + 16.7% Sparse + Matched LoRA")
    ax1.set_xlim(61.5, 82.0)
    ax1.set_ylim(90, 170)

    # Panel B: Honest Full-Suite Mistral-7B-v0.1 (ALL 4 key benchmarks: SW Bel, SW XNLI, SW SIB, EN GSM8K!)
    arms = ["Base\n(Untouched)", "Late4\n(B28-31)", "LoRA-All32\n(32L)", "PD-GeoBA\n(eps=0.015)", "PD-GeoBA\n(eps=0.05)"]
    sw_bel = [29.44, 31.56, 37.56, 36.67, 39.22]
    sw_xnli = [33.65, 33.37, 33.35, 34.73, 33.65]
    sw_sib = [25.98, 28.43, 50.98, 28.43, 36.27]
    en_gsm = [40.18, 39.27, 36.01, 38.82, 38.59]

    x = np.arange(len(arms))
    w = 0.19
    b1 = ax2.bar(x - 1.5 * w, sw_bel, width=w, color=C_BLUE, alpha=0.90, label="SW Belebele")
    b2 = ax2.bar(x - 0.5 * w, sw_xnli, width=w, color=C_SKY, alpha=0.88, label="SW XNLI")
    b3 = ax2.bar(x + 0.5 * w, sw_sib, width=w, color=C_ORANGE, alpha=0.85, label="SW SIB (honest trade-off)")
    b4 = ax2.bar(x + 1.5 * w, en_gsm, width=w, color=C_TEAL, alpha=0.90, label="EN GSM8K (Stability)")
    ax2.axhline(40.18, color=C_TEAL, linestyle="--", lw=1.0, alpha=0.6)

    for bars, col in [(b1, C_BLUE), (b3, "#B37400"), (b4, C_TEAL)]:
        for bar in bars:
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.45, f"{bar.get_height():.1f}",
                     ha="center", va="bottom", fontsize=6.5, color=col, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(arms, fontsize=7.8)
    ax2.set_ylabel("Accuracy / Exact Match (%)")
    ax2.set_ylim(20, 58)
    ax2.set_title("(B) Honest Full-Suite Mistral-7B-v0.1 (Unaligned Base)")
    ax2.legend(loc="upper left", ncol=2, fontsize=6.9, frameon=True, framealpha=0.95)

    fig.tight_layout()
    save_both(fig, "fig5_classic_cl_and_mistral")


def make_fig6_sequential_cl_trajectory():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.3), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel A: Stage-by-Stage EN3 Retention Across 24,000 Sequential Non-English Instructions
    stages = [0, 1, 2, 3]
    en_rev = [79.80, 81.25, 80.48, 79.84]     # Base -> BN -> AR -> SW
    en_fwd = [79.80, 80.40, 79.46, 78.82]     # Base -> SW -> AR -> BN
    en_eno = [79.80, 80.40, 79.90, 78.92]     # Base -> SW -> AR -> BN (EN-only anchor)
    en_lora = [79.80, 71.14, 70.64, 68.98]    # Base -> SW -> AR -> BN
    en_fft = [79.80, 71.33, 66.06, 64.96]     # Base -> SW -> AR -> BN

    ax1.axhline(79.80, color=C_DARK, linestyle="--", lw=1.1, alpha=0.7)
    ax1.plot(stages, en_rev, marker="*", ms=9.5, lw=2.3, color=C_BLUE, label="Seq-PD-GeoBA (Rev: BN->AR->SW)")
    ax1.plot(stages, en_fwd, marker="o", ms=6.5, lw=2.2, color=C_TEAL, label="Seq-PD-GeoBA (Fwd: SW->AR->BN)")
    ax1.plot(stages, en_eno, marker="s", ms=5.5, lw=1.6, ls="--", color=C_SKY, label="Seq-PD-GeoBA (EN-only Anchor)")
    ax1.plot(stages, en_lora, marker="^", ms=6.5, lw=2.0, ls="-.", color=C_ORANGE, label="Seq-LoRA-All36 (SW->AR->BN)")
    ax1.plot(stages, en_fft, marker="X", ms=7.0, lw=2.1, ls=":", color=C_VERM, label="Seq-FFT (SW->AR->BN)")

    ax1.text(3.05, 79.84, "79.84\n(+0.04)", va="center", ha="left", fontsize=7.5, fontweight="bold", color=C_BLUE)
    ax1.text(3.05, 77.7, "78.82\n(-0.98)", va="center", ha="left", fontsize=7.5, fontweight="bold", color=C_TEAL)
    ax1.text(3.05, 68.98, "68.98\n(-10.8)", va="center", ha="left", fontsize=7.5, fontweight="bold", color="#B37400")
    ax1.text(3.05, 64.96, "64.96\n(-14.8)", va="center", ha="left", fontsize=7.5, fontweight="bold", color=C_VERM)

    ax1.set_xticks(stages)
    ax1.set_xticklabels(["Stage 0\n(Base)", "Stage 1\n(8k)", "Stage 2\n(16k)", "Stage 3\n(24k)"])
    ax1.set_xlim(-0.15, 3.55)
    ax1.set_ylim(61.5, 83.8)
    ax1.set_ylabel("English 3-Task Retention Mean (%)")
    ax1.set_title("(A) EN3 Retention Across 24k Sequential Non-EN Instructions")
    ax1.legend(loc="lower left", fontsize=7.4, frameon=True, framealpha=0.95)

    # Panel B: Stage-3 4-Language Final Profile (SW mean, AR mean, BN mean, EN3, 11-Task Avg)
    groups = ["SW Mean\n(3 tasks)", "AR Mean\n(3 tasks)", "BN Mean\n(2 tasks)", "EN3 Mean\n(3 tasks)", "All-11\n4-Lang Avg"]
    # Exact means from locked Stage-3 seq_summary.json:
    v_rev = [(49.67+59.31+54.51)/3, (81.33+74.51+69.08)/3, (63.11+73.53)/2, 79.84, 69.51]
    v_fwd = [(47.89+61.27+48.68)/3, (80.89+71.57+67.35)/3, (61.78+73.04)/2, 78.82, 68.08]
    v_lora = [(44.78+47.55+46.73)/3, (80.00+55.88+63.51)/3, (59.67+64.22)/2, 68.98, 60.84]
    v_fft = [(47.22+28.92+48.64)/3, (74.67+32.35+60.62)/3, (56.44+39.22)/2, 64.96, 53.00]

    x = np.arange(len(groups))
    w = 0.19
    ax2.bar(x - 1.5*w, v_fft, w, color=C_VERM, alpha=0.86, label="Seq-FFT (53.0)")
    ax2.bar(x - 0.5*w, v_lora, w, color=C_ORANGE, alpha=0.88, label="Seq-LoRA-All36 (60.8)")
    ax2.bar(x + 0.5*w, v_fwd, w, color=C_TEAL, alpha=0.92, label="Seq-PD-GeoBA Fwd (68.1)")
    ax2.bar(x + 1.5*w, v_rev, w, color=C_BLUE, alpha=0.92, label="Seq-PD-GeoBA Rev (69.5)")

    for offset, vals, col in [(-1.5*w, v_fft, C_VERM), (-0.5*w, v_lora, "#B37400"),
                              (0.5*w, v_fwd, C_TEAL), (1.5*w, v_rev, C_BLUE)]:
        for xi, v in zip(x, vals):
            ax2.text(xi + offset, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=col)

    ax2.axvline(3.5, color=C_DARK, linestyle="--", lw=1.0, alpha=0.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(groups, fontsize=8.1)
    ax2.set_ylabel("Average Benchmark Score (%)")
    ax2.set_ylim(35, 88)
    ax2.set_title("(B) Stage-3 Final 4-Language Profile (11/11 Clean Sweep!)")
    ax2.legend(loc="upper left", ncol=2, fontsize=7.3, frameon=True, framealpha=0.95)

    fig.tight_layout()
    save_both(fig, "fig6_sequential_cl_trajectory")


if __name__ == "__main__":
    make_fig5_classic_cl_and_mistral()
    make_fig6_sequential_cl_trajectory()
    print("[ICML-Fig] Part 2 (Figs 5-6) complete!")
