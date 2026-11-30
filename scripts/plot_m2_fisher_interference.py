#!/usr/bin/env python3
"""
Generate Motivation Figure M2:
Zero-Training O_32(l) Directly Predicts Second-Order SW-EN Empirical Fisher Interference
across 3 models & 2 families (Qwen3-4B, Qwen3-8B, Llama-3.1-8B-Instruct).
"""
import json
import statistics
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
OUT_DIR = ROOT / "paper/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SPECS = [
    ("grad_interference_qwen3_4b.json", "(A) Qwen3-4B (36L)", (14, 23)),
    ("grad_interference_qwen3_8b.json", "(B) Qwen3-8B (36L)", (13, 23)),
    ("grad_interference_llama31_8b.json", "(C) Llama-3.1-8B-Instruct (32L)", (9, 17)),
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
})

fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.15), dpi=220)

C_O32 = "#0072B2"
C_FISH = "#D55E00"
C_CORE = "#E6F2F8"

for idx, (fname, title, (c0, c1)) in enumerate(SPECS):
    d = json.load(open(ROOT / "results/step8" / fname))
    layers = d["layers"]
    xs = np.array([r["layer"] for r in layers])
    ov32 = np.array([r["ov32"] for r in layers])
    fb = np.array([r["fisher_bhatt"] for r in layers])
    r_bhatt = d["corr_ov32_vs_fisher_bhatt_interior"]

    in_c = [r for r in layers if c0 <= r["layer"] <= c1]
    out_late = [r for r in layers if c1 < r["layer"] < len(layers) - 1]
    core_fb = statistics.mean(r["fisher_bhatt"] for r in in_c)
    late_fb = statistics.mean(r["fisher_bhatt"] for r in out_late)
    tr_ratio = statistics.mean(r["en_fisher_trace"] for r in in_c) / max(
        statistics.mean(r["en_fisher_trace"] for r in out_late), 1e-9
    )

    ax = axes[idx]
    ax.axvspan(c0 - 0.5, c1 + 0.5, color=C_CORE, alpha=0.95, zorder=0)
    ax.axvline(c0 - 0.5, color="#5C8AA8", ls="--", lw=1.0, alpha=0.75, zorder=1)
    ax.axvline(c1 + 0.5, color="#5C8AA8", ls="--", lw=1.0, alpha=0.75, zorder=1)

    l1, = ax.plot(xs, ov32, color=C_O32, lw=2.2, marker="o", ms=3.3, label=r"Zero-train $O_{32}(\ell)$ (left)", zorder=3)
    ax.set_xlabel("Transformer Block Index $\\ell$")
    if idx == 0:
        ax.set_ylabel(r"Subspace Overlap $O_{32}(\ell)$", color=C_O32, fontweight="bold")
    ax.tick_params(axis="y", labelcolor=C_O32)
    ax.set_ylim(0.05, max(ov32) * 1.36)
    ax.set_xlim(-0.8, len(layers) - 0.2)
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.set_title(title, fontweight="bold", pad=8)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l2, = ax2.plot(xs, fb, color=C_FISH, lw=2.0, ls="-", marker="s", ms=3.0, alpha=0.92,
                   label="EN–SW Fisher Overlap (right)", zorder=4)
    if idx == 2:
        ax2.set_ylabel("Empirical Fisher Bhattacharyya Overlap", color=C_FISH, fontweight="bold")
    ax2.tick_params(axis="y", labelcolor=C_FISH)
    ax2.set_ylim(0.32, 1.05)

    # Core label at top of shaded region
    ax.text((c0 + c1) / 2.0, max(ov32) * 1.30, f"Frozen Core\nB{c0}–B{c1}",
            ha="center", va="top", fontsize=8.3, fontweight="bold", color="#1A4F72",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#8CB4CE", alpha=0.95))

    # Stats callout box cleanly centered inside the empty lower core region (100% clear of all curves & badges)
    stats_txt = (
        f"Interior $r = +{r_bhatt:.3f}$\n"
        f"Core Fisher: {core_fb:.2f} vs Late {late_fb:.2f}\n"
        f"EN Fisher Trace: {tr_ratio:.1f}$\\times$ Late"
    )
    ax.text((c0 + c1) / 2.0, 0.065, stats_txt, ha="center", va="bottom",
            fontsize=7.9, color="#222222",
            bbox=dict(boxstyle="round,pad=0.28", fc="#FFFDF7", ec="#CCCCCC", alpha=0.96))

fig.legend(
    [l1, l2],
    [r"Zero-training forward-pass $O_{32}(\ell)$ (left axis)",
     "Second-order SW–EN Empirical Fisher Bhattacharyya Overlap (right axis)"],
    loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=2, fontsize=9.2, frameon=True
)

fig.suptitle(
    "First-Principles Motivation (M2): Zero-Training $O_{32}(\\ell)$ Directly Locates Second-Order SW–EN Fisher Interference",
    fontsize=11.5, fontweight="bold", y=0.995
)
fig.tight_layout(rect=[0, 0, 1, 0.89])

for ext in ("pdf", "png"):
    out = OUT_DIR / f"fig_m2_fisher_interference.{ext}"
    fig.savefig(out, bbox_inches="tight")
    print(f"Saved {out}")
