#!/usr/bin/env python3
"""
Generate Cross-Family 5-Model x 4-Benchmark (240 Locked Evaluations) Master Summary Figure:
Compares Raw Cosine, Linear CKA, Centered Cosine, O_32 (Parallel), and O_32 (Non-Parallel)
across Qwen2.5-1.5B, Qwen3-4B (unclipped Belebele), Qwen3-8B, Mistral-7B-v0.1, and Llama-3.1-8B-Instruct.
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
OUT_DIR = ROOT / "paper/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Load all 5 locked JSONs (Qwen3-4B uses unclipped max_len=1536 Belebele from step7c!)
q4b = json.load(open(ROOT / "results/step6b_multibench_correlation_unclipped.json"))

MODELS = [
    ("Qwen2.5-1.5B\n(28L)", json.load(open(ROOT / "reports/step6b_qwen25_1p5b/results.json"))),
    ("Qwen3-4B\n(36L)", q4b),
    ("Qwen3-8B\n(36L)", json.load(open(ROOT / "reports/step8_qwen3_8b_multibench/results.json"))),
    ("Mistral-7B-v0.1\n(32L Base)", json.load(open(ROOT / "reports/step6b_mistral7b/results.json"))),
    ("Llama-3.1-8B\n(32L Instruct)", json.load(open(ROOT / "reports/step8_llama31_8b_multibench/results.json"))),
]

BENCHES = [
    ("belebele", "Belebele (19 langs, unclipped)"),
    ("gmmlu", "Global-MMLU (8 langs)"),
    ("sib200", "SIB-200 (7 langs)"),
    ("xnli", "XNLI (14 langs)"),
]

METRICS = [
    ("raw_cosine_peak", "Raw Cosine (LinguaMap)", "#BDBDBD"),
    ("linear_cka_peak", "Linear CKA (parallel)", "#E69F00"),
    ("centered_cosine_peak", "Centered Cosine", "#56B4E9"),
    ("ov32_parallel_peak", r"$O_{32}$ Parallel (Ours)", "#0072B2"),
    ("ov32_nonparallel_peak", r"$O_{32}$ Non-Parallel (Ours)", "#009E73"),
]

def get_r(data, bench, metric):
    b = data["correlations"][bench]
    if "all" in b:
        b = b["all"]
    return b[metric]["pearson_r"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.titlesize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, axes = plt.subplots(2, 2, figsize=(13.6, 7.6), dpi=220)
axes = axes.flatten()

x = np.arange(len(MODELS))
w = 0.155

for b_idx, (b_key, b_title) in enumerate(BENCHES):
    ax = axes[b_idx]
    for m_idx, (m_key, m_lbl, color) in enumerate(METRICS):
        vals = [get_r(d, b_key, m_key) for (_, d) in MODELS]
        offset = (m_idx - 2.0) * w
        bars = ax.bar(x + offset, vals, width=w * 0.92, color=color, edgecolor="#333333", lw=0.45,
                      label=m_lbl if b_idx == 0 else None, zorder=3)
        # Annotate Ours (O_32 parallel & non-parallel) on non-chance bars
        if m_key in ("ov32_parallel_peak", "ov32_nonparallel_peak"):
            for xi, v in zip(x + offset, vals):
                if v > 0.5:
                    ax.text(xi, v + 0.018, f"{v:.2f}", ha="center", va="bottom",
                            fontsize=6.9, fontweight="bold", color="#111111", rotation=90)
    if b_key == "xnli":
        # Highlight Mistral-7B-v0.1 Base XNLI random-chance regime honestly
        ax.axvspan(3 - 0.45, 3 + 0.45, color="#F5F5F5", alpha=0.9, zorder=1)
        ax.text(3, 0.56, "Unaligned Base\n~33% random chance\n(no signal)",
                ha="center", va="center", fontsize=7.6, style="italic", color="#555555",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#BBBBBB", alpha=0.95))
    ax.axhline(0, color="#444444", lw=0.8, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in MODELS], fontsize=8.8)
    ax.set_ylim(-0.28 if b_key == "xnli" else 0.0, 1.15)
    ax.set_ylabel("Pearson Correlation $r$ with Task Accuracy")
    ax.set_title(b_title, fontweight="bold", pad=6)
    ax.grid(axis="y", ls=":", alpha=0.45, zorder=0)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.955),
           ncol=5, fontsize=9.0, frameon=True)

fig.suptitle(
    "Cross-Family Generalization (5 Models, 4 Families, 19 Languages, 240 Evaluations): $O_{32}$ Sweeps 19/19 Above-Chance Benchmarks",
    fontsize=11.5, fontweight="bold", y=0.992
)
fig.tight_layout(rect=[0, 0, 1, 0.91])

for ext in ("pdf", "png"):
    out = OUT_DIR / f"fig_5model_multibench_summary.{ext}"
    fig.savefig(out, bbox_inches="tight")
    print(f"Saved {out}")
