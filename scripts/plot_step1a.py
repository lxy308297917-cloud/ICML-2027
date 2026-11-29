#!/usr/bin/env python3
"""Export full 37-layer CSV and plot Step 1A publication-quality line charts."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
REPORT_DIR = PROJECT_ROOT / "reports" / "step1a_three_phase_qwen3_4b"
FIG_DIR = REPORT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Prefer CJK font if available
plt.rcParams["font.sans-serif"] = [
    "Noto Sans CJK SC",
    "Noto Sans CJK JP",
    "WenQuanYi Zen Hei",
    "SimHei",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

LANG_ORDER = [
    ("fra_Latn", "FR (高资源拉丁)", "#1f77b4", "-"),
    ("spa_Latn", "ES (高资源拉丁)", "#17becf", "-"),
    ("rus_Cyrl", "RU (高资源非拉丁)", "#2ca02c", "-."),
    ("arb_Arab", "AR (中资源跨脚本)", "#ff7f0e", "-."),
    ("hin_Deva", "HI (中资源跨脚本)", "#9467bd", "--"),
    ("ben_Beng", "BN (低资源跨脚本)", "#8c564b", "--"),
    ("swh_Latn", "SW (低资源拉丁)", "#d62728", "-"),
]


def export_csv(data: dict) -> Path:
    out_csv = REPORT_DIR / "all_layers_metrics.csv"
    flores = data["part_a_flores"]
    b_lp = data["part_b_belebele_logprob"]
    b_gen = data["part_c_generation"]

    fieldnames = [
        "lang_code",
        "layer",
        "flores_raw_cosine",
        "flores_centered_cosine",
        "flores_linear_cka",
        "flores_subspace_overlap_k32",
        "flores_retrieval_top1",
        "flores_mean_vec_cosine",
        "belebele_prompt_raw_cosine",
        "belebele_prompt_centered_cosine",
        "belebele_prompt_linear_cka",
        "belebele_prompt_subspace_overlap_k32",
        "logit_lens_mono_p_target",
        "logit_lens_mono_p_en",
        "logit_lens_cs_p_target",
        "logit_lens_cs_p_en",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for code, *_ in LANG_ORDER:
            fl_layers = flores[code]["layers"]
            bp_layers = b_lp[code]["prompt_layers"]
            ll_m_t = b_gen[code]["monolingual"]["logit_lens_p_target"]
            ll_m_e = b_gen[code]["monolingual"]["logit_lens_p_en"]
            ll_c_t = b_gen[code]["code_switched"]["logit_lens_p_target"]
            ll_c_e = b_gen[code]["code_switched"]["logit_lens_p_en"]
            for layer in range(len(fl_layers)):
                row = {
                    "lang_code": code,
                    "layer": layer,
                    "flores_raw_cosine": f"{fl_layers[layer]['raw_cosine']:.6f}",
                    "flores_centered_cosine": f"{fl_layers[layer]['centered_cosine']:.6f}",
                    "flores_linear_cka": f"{fl_layers[layer]['linear_cka']:.6f}",
                    "flores_subspace_overlap_k32": f"{fl_layers[layer]['subspace_overlap_k32']:.6f}",
                    "flores_retrieval_top1": f"{fl_layers[layer]['retrieval_top1']:.6f}",
                    "flores_mean_vec_cosine": f"{fl_layers[layer]['mean_vec_cosine']:.6f}",
                    "belebele_prompt_raw_cosine": f"{bp_layers[layer]['raw_cosine']:.6f}",
                    "belebele_prompt_centered_cosine": f"{bp_layers[layer]['centered_cosine']:.6f}",
                    "belebele_prompt_linear_cka": f"{bp_layers[layer]['linear_cka']:.6f}",
                    "belebele_prompt_subspace_overlap_k32": f"{bp_layers[layer]['subspace_overlap_k32']:.6f}",
                    "logit_lens_mono_p_target": f"{ll_m_t[layer-1]:.6f}" if layer >= 1 else "",
                    "logit_lens_mono_p_en": f"{ll_m_e[layer-1]:.6f}" if layer >= 1 else "",
                    "logit_lens_cs_p_target": f"{ll_c_t[layer-1]:.6f}" if layer >= 1 else "",
                    "logit_lens_cs_p_en": f"{ll_c_e[layer-1]:.6f}" if layer >= 1 else "",
                }
                w.writerow(row)
    return out_csv


def plot_fig1_geometry(data: dict) -> Path:
    flores = data["part_a_flores"]
    layers_x = np.arange(1, 37)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=180)
    panels = [
        ("raw_cosine", "(a) 原始均值余弦相似度（LinguaMap 口径）", "余弦相似度", (0.0, 1.04)),
        ("centered_cosine", "(b) 去均值余弦相似度（扣除各向异性）", "去均值余弦", (0.0, 0.72)),
        ("subspace_overlap_k32", "(c) Top-32 主子空间重叠度（早低—中高—晚低）", "子空间重叠度", (0.0, 0.78)),
        ("retrieval_top1", "(d) 256 选 1 平行句跨语检索 Top-1 准确率", "检索准确率 (%)", (0.0, 100.0)),
    ]

    for ax, (key, title, ylabel, ylim) in zip(axes.flat, panels):
        # Shade early / mid / late regions lightly
        ax.axvspan(1, 12, color="#f2f4f8", alpha=0.7, zorder=0)
        ax.axvspan(25, 36, color="#fdf4f0", alpha=0.6, zorder=0)
        for code, label, color, ls in LANG_ORDER:
            vals = [flores[code]["layers"][l][key] for l in layers_x]
            if key == "retrieval_top1":
                vals = [v * 100.0 for v in vals]
            lw = 2.6 if code in ("swh_Latn", "fra_Latn", "arb_Arab") else 1.8
            ax.plot(layers_x, vals, label=label, color=color, linestyle=ls, linewidth=lw)
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=8)
        ax.set_xlabel("Transformer 层号 (L1–L36)", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_xlim(1, 36)
        ax.set_ylim(*ylim)
        ax.set_xticks([1, 6, 12, 18, 24, 30, 36])
        ax.grid(True, linestyle=":", alpha=0.45)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=4,
        frameon=True,
        fontsize=9.5,
    )
    fig.suptitle(
        "Qwen3-4B（36层）FLORES-200 跨资源梯度逐层表征几何对比（N=256 平行句，相对英语）",
        fontsize=13.5,
        fontweight="bold",
        y=1.035,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_DIR / "fig1_three_phase_geometry.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig2_logit_lens_and_corr(data: dict) -> Path:
    flores = data["part_a_flores"]
    b_lp = data["part_b_belebele_logprob"]
    b_gen = data["part_c_generation"]
    layers_x = np.arange(1, 37)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=180)

    # Panel (a): Monolingual Logit-Lens P(target)
    ax = axes[0]
    for code, label, color, ls in LANG_ORDER:
        vals = b_gen[code]["monolingual"]["logit_lens_p_target"]
        lw = 2.5 if code in ("swh_Latn", "arb_Arab", "rus_Cyrl") else 1.8
        ax.plot(layers_x, vals, label=label, color=color, linestyle=ls, linewidth=lw)
    ax.set_title("(a) 逐层 Logit-Lens 目标语概率（单语提示）", fontsize=11, fontweight="bold")
    ax.set_xlabel("Transformer 层号 (L1–L36)")
    ax.set_ylabel("GlotLID 目标语平均概率")
    ax.set_xlim(20, 36)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xticks([20, 24, 28, 30, 32, 34, 35, 36])
    ax.grid(True, linestyle=":", alpha=0.45)

    # Panel (b): Code-Switched Logit-Lens P(target)
    ax = axes[1]
    for code, label, color, ls in LANG_ORDER:
        vals = b_gen[code]["code_switched"]["logit_lens_p_target"]
        lw = 2.5 if code in ("swh_Latn", "arb_Arab", "rus_Cyrl") else 1.8
        ax.plot(layers_x, vals, label=label, color=color, linestyle=ls, linewidth=lw)
    ax.set_title("(b) 逐层 Logit-Lens 目标语概率（混语 CS 提示）", fontsize=11, fontweight="bold")
    ax.set_xlabel("Transformer 层号 (L1–L36)")
    ax.set_ylabel("GlotLID 目标语平均概率")
    ax.set_xlim(20, 36)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xticks([20, 24, 28, 30, 32, 34, 35, 36])
    ax.grid(True, linestyle=":", alpha=0.45)

    # Panel (c): Subspace Overlap (L18) vs Raw Cosine (L18) predicting Belebele ACC
    ax = axes[2]
    accs = [b_lp[c]["logprob_acc"] * 100.0 for c, *_ in LANG_ORDER]
    so18 = [flores[c]["layers"][18]["subspace_overlap_k32"] for c, *_ in LANG_ORDER]
    rc18 = [flores[c]["layers"][18]["raw_cosine"] for c, *_ in LANG_ORDER]

    offsets = {
        "fra_Latn": (6, -3),
        "spa_Latn": (6, 4),
        "rus_Cyrl": (6, -10),
        "arb_Arab": (-24, 6),
        "hin_Deva": (7, -3),
        "ben_Beng": (7, -3),
        "swh_Latn": (7, -3),
    }
    for (code, label, color, _), x_so, x_rc, y in zip(LANG_ORDER, so18, rc18, accs):
        short = label.split()[0]
        ax.scatter(x_so, y, color=color, s=85, zorder=5, edgecolors="black", linewidth=0.7)
        ax.annotate(short, (x_so, y), textcoords="offset points", xytext=offsets[code], fontsize=9.5, fontweight="bold", color=color)

    # Linear trend line for Top-32 overlap
    coef = np.polyfit(so18, accs, 1)
    xs = np.linspace(min(so18) - 0.03, max(so18) + 0.03, 50)
    r_so = float(np.corrcoef(so18, accs)[0, 1])
    r_rc = float(np.corrcoef(rc18, accs)[0, 1])
    ax.plot(xs, np.polyval(coef, xs), color="#444444", linestyle="--", linewidth=1.3, alpha=0.75,
            label=f"Top-32重叠线性拟合 (r={r_so:.3f})\n对比：原始余弦 r={r_rc:.3f}")
    ax.set_title("(c) 中层(L18)子空间重叠度 vs 下游 Belebele", fontsize=11, fontweight="bold")
    ax.set_xlabel("L18 Top-32 主子空间重叠度（相对英语）")
    ax.set_ylabel("Belebele Logprob ACC (%)")
    ax.set_xlim(0.25, 0.78)
    ax.set_ylim(40, 92)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", fontsize=8.8, frameon=True)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=4,
        frameon=True,
        fontsize=9.2,
    )
    fig.suptitle(
        "Qwen3-4B 晚层语言控制涌现分化 与 中层子空间重叠度对下游理解能力的预测力",
        fontsize=13,
        fontweight="bold",
        y=1.10,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_DIR / "fig2_logit_lens_and_downstream.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    data = json.loads((REPORT_DIR / "results.json").read_text(encoding="utf-8"))
    csv_path = export_csv(data)
    fig1 = plot_fig1_geometry(data)
    fig2 = plot_fig2_logit_lens_and_corr(data)
    print("EXPORTED:", csv_path)
    print("PLOTTED:", fig1)
    print("PLOTTED:", fig2)


if __name__ == "__main__":
    main()
