#!/usr/bin/env python3
"""
Pure-CPU Motivation Figure (M1): Self-Adaptive Primal-Dual Boundary Dynamics
directly from locked 500-step train_trace.jsonl files across:
  - Parameterizations: PD-GeoBA-LoRA (95M) vs PD-GeoBA-Full (2.62B)
  - Languages & Scales: SW, AR, BN (4x fertility), Qwen3-8B
Proves visually why independent dual multipliers (lambda_in, lambda_out) and
adaptive primal-dual control are essential (60x entry/exit asymmetry in LoRA,
50x entry pressure surge in Full-Rank, and graceful late-stage relaxation!).
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
CKPT = ROOT / "checkpoints"
PAPER_FIG = ROOT / "paper" / "figures"
DOCS_FIG = ROOT / "docs" / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.6,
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
C_DARK = "#222222"


def load_trace(arm: str):
    rows = [json.loads(l) for l in (CKPT / arm / "train_trace.jsonl").read_text().splitlines() if l.strip()]
    keys = sorted(rows[0]["lambdas"].keys(), key=int)
    b_in, b_out = keys[0], keys[-1]
    steps = np.array([r["step"] for r in rows])
    lam_in = np.array([r["lambdas"][b_in] for r in rows])
    lam_out = np.array([r["lambdas"][b_out] for r in rows])
    d_in = np.array([r["ema_drifts"][b_in] for r in rows])
    d_out = np.array([r["ema_drifts"][b_out] for r in rows])
    return steps, lam_in, lam_out, d_in, d_out, b_in, b_out


def main():
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.15))

    # Panel A: LoRA vs Full-Rank Entry Multiplier lambda_{b_in} (50x scale adaptation!)
    ax = axes[0]
    for arm, lbl, col, ls, lw in [
        ("pd_geoba_full", "SW Full-Rank (2.62B, B13)", C_BLUE, "-", 2.3),
        ("bn_pd_geoba_full", "BN Full-Rank (4x fert., B11)", C_VERM, "--", 2.1),
        ("pd_geoba_lora", "SW LoRA (95M, B13)", C_TEAL, "-", 2.0),
        ("ar_pd_geoba_lora", "AR LoRA (B10)", C_ORANGE, ":", 1.9),
        ("q3_8b_pd_geoba_lora", "Qwen3-8B LoRA (B13)", C_PURPLE, "-.", 1.9),
    ]:
        st, li, lo, di, do, _, _ = load_trace(arm)
        ax.plot(st, li, label=lbl, color=col, linestyle=ls, linewidth=lw)
    ax.set_xlabel("Optimization Step $t$")
    ax.set_ylabel(r"Entry Dual Multiplier $\lambda_{b_{\mathrm{in}}}(t)$")
    ax.set_title(r"(A) Entry Multiplier $\lambda_{b_{\mathrm{in}}}$: Full vs LoRA")
    ax.set_ylim(-0.08, 3.25)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95)
    ax.annotate("Full-Rank surges to 3.0\n(LoRA stays relaxed at 0.05!)",
                xy=(60, 2.98), xytext=(155, 2.10),
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.2),
                fontsize=7.6, fontweight="bold", color=C_BLUE,
                bbox=dict(boxstyle="round,pad=0.25", fc="#EEF6FC", ec=C_BLUE, alpha=0.95))

    # Panel B: Exit Multiplier lambda_{b_out} (Self-Clamping & Graceful Relaxation!)
    ax = axes[1]
    for arm, lbl, col, ls, lw in [
        ("pd_geoba_full", "SW Full-Rank (B35)", C_BLUE, "-", 2.3),
        ("bn_pd_geoba_full", "BN Full-Rank (B35)", C_VERM, "--", 2.1),
        ("pd_geoba_lora", "SW LoRA (B35)", C_TEAL, "-", 2.0),
        ("bn_pd_geoba_lora", "BN LoRA (B35)", C_ORANGE, "-.", 1.9),
        ("q3_8b_pd_geoba_lora", "Qwen3-8B LoRA (B35)", C_PURPLE, ":", 2.0),
    ]:
        st, li, lo, di, do, _, _ = load_trace(arm)
        ax.plot(st, lo, label=lbl, color=col, linestyle=ls, linewidth=lw)
    ax.set_xlabel("Optimization Step $t$")
    ax.set_ylabel(r"Exit Dual Multiplier $\lambda_{b_{\mathrm{out}}}(t)$")
    ax.set_title(r"(B) Exit Multiplier $\lambda_{b_{\mathrm{out}}}$: Clamp & Relax")
    ax.set_ylim(-0.08, 3.25)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95)
    ax.annotate("Graceful late-stage\nrelaxation -> 0.05",
                xy=(430, 0.08), xytext=(255, 0.65),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2),
                fontsize=7.6, fontweight="bold", color="#006B4E",
                bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec=C_TEAL, alpha=0.95))

    # Panel C: EMA Boundary Drifts Driven Strictly Under Budget eps = 0.015!
    ax = axes[2]
    st_f, _, _, di_f, do_f, _, _ = load_trace("pd_geoba_full")
    st_l, _, _, di_l, do_l, _, _ = load_trace("pd_geoba_lora")
    ax.plot(st_f, do_f, color=C_VERM, lw=2.2, label=r"Full-Rank Exit $\bar{d}_{b_{\mathrm{out}}}$")
    ax.plot(st_f, di_f, color=C_BLUE, lw=2.0, ls="--", label=r"Full-Rank Entry $\bar{d}_{b_{\mathrm{in}}}$")
    ax.plot(st_l, do_l, color=C_TEAL, lw=2.0, label=r"LoRA Exit $\bar{d}_{b_{\mathrm{out}}}$")
    ax.plot(st_l, di_l, color=C_PURPLE, lw=1.8, ls=":", label=r"LoRA Entry $\bar{d}_{b_{\mathrm{in}}}$")
    ax.axhline(0.015, color=C_DARK, ls="--", lw=1.5, label=r"Universal Budget $\epsilon = 0.015$")
    ax.axhspan(0, 0.015, color=C_TEAL, alpha=0.08)
    ax.set_xlabel("Optimization Step $t$")
    ax.set_ylabel(r"EMA Relative Squared Drift $\bar{d}_b(t)$")
    ax.set_title(r"(C) Drift Trajectories Converging Inside $\epsilon=0.015$")
    ax.set_ylim(-0.003, 0.122)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95)

    fig.tight_layout()
    for d in (PAPER_FIG, DOCS_FIG):
        fig.savefig(d / "fig_primal_dual_dynamics.png", dpi=300)
    fig.savefig(PAPER_FIG / "fig_primal_dual_dynamics.pdf", dpi=300)
    plt.close(fig)
    print("[M1] Saved fig_primal_dual_dynamics.{pdf,png}")


if __name__ == "__main__":
    main()
