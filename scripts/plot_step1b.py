#!/usr/bin/env python3
"""
Plot publication-quality Chinese figures for Step 1B-Diag (Bactrian-X 8k SW, Qwen3-4B).
Reads:
  - /data0/users/lixiaoyang/multilingual-cl-icml27/reports/step1b_post_sft_sw8k/results.json
  - Audited formal downstream scores from /data0/users/lixiaoyang/outputs/
Outputs PNGs to:
  - /data0/users/lixiaoyang/multilingual-cl-icml27/reports/step1b_post_sft_sw8k/figures/
"""

import json
import math
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
REPORT_DIR = PROJECT_ROOT / "reports" / "step1b_post_sft_sw8k"
FIG_DIR = REPORT_DIR / "figures"

# Audited formal downstream scores from:
#   /data0/users/lixiaoyang/outputs/单语言微调_研究复盘_v1/单语言归档成绩.csv
#   /data0/users/lixiaoyang/outputs/mofo_paper_audit_20261118/撤回五组正式成绩.csv
FORMAL_SCORES: Dict[str, Dict[str, float]] = {
    "Base":               {"belebele": 27.33, "gsm8k": 84.08, "ifeval": 79.11, "humaneval": 76.22},
    "G00":                {"belebele": 47.78, "gsm8k": 78.32, "ifeval": 73.94, "humaneval": 67.07},
    "L24-Full":           {"belebele": 46.44, "gsm8k": 84.84, "ifeval": 80.41, "humaneval": 73.78},
    "PCA32":              {"belebele": 47.11, "gsm8k": 84.76, "ifeval": 79.30, "humaneval": 71.95},
    "Edge":               {"belebele": 48.56, "gsm8k": 86.73, "ifeval": 77.26, "humaneval": 74.39},
    "Spread":             {"belebele": 49.22, "gsm8k": 82.18, "ifeval": 76.34, "humaneval": 70.73},
    "MoFO":               {"belebele": 57.56, "gsm8k": 78.39, "ifeval": 70.43, "humaneval": 62.80},
    "FFT":                {"belebele": 57.00, "gsm8k": 77.41, "ifeval": 71.35, "humaneval": 65.24},
    "MoFO-MidRollback":   {"belebele": 54.56, "gsm8k": 85.06, "ifeval": 81.89, "humaneval": 71.34},
    "MoFO-OuterRollback": {"belebele": 46.11, "gsm8k": 77.79, "ifeval": 70.61, "humaneval": 62.80},
}

STYLE_MAP = {
    "Base":               {"color": "#222222", "ls": "--", "lw": 2.0, "marker": "o", "label": "Base (未微调)"},
    "G00":                {"color": "#5B6770", "ls": "-",  "lw": 2.0, "marker": "s", "label": "G00 (普通LoRA)"},
    "L24-Full":           {"color": "#1B9E77", "ls": "-",  "lw": 2.3, "marker": "*", "label": "L24-Full (L24保持)"},
    "PCA32":              {"color": "#66A61E", "ls": "-.", "lw": 1.8, "marker": "D", "label": "PCA32 (32维保持)"},
    "Edge":               {"color": "#2B8CBE", "ls": "-",  "lw": 2.2, "marker": "^", "label": "Edge (首尾6层)"},
    "Spread":             {"color": "#7570B3", "ls": ":",  "lw": 2.0, "marker": "v", "label": "Spread (分散6层)"},
    "MoFO":               {"color": "#D95F02", "ls": "-",  "lw": 2.5, "marker": "P", "label": "MoFO (动量稀疏)"},
    "FFT":                {"color": "#E7298A", "ls": "-",  "lw": 2.2, "marker": "X", "label": "FFT (全参微调)"},
    "MoFO-MidRollback":   {"color": "#0072B2", "ls": "--", "lw": 2.6, "marker": "h", "label": "MoFO-撤回中层(B12-23)"},
    "MoFO-OuterRollback": {"color": "#A65628", "ls": "-.", "lw": 2.2, "marker": "p", "label": "MoFO-撤回两端(B0-5,30-35)"},
}


def setup_fonts():
    plt.rcParams["font.sans-serif"] = [
        "Noto Sans CJK SC",
        "WenQuanYi Zen Hei",
        "SimHei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 180
    plt.rcParams["savefig.dpi"] = 220


def shade_three_phases(ax):
    ax.axvspan(-0.5, 11.5, color="#E8F4F8", alpha=0.45, zorder=0)
    ax.axvspan(11.5, 23.5, color="#FFF7E6", alpha=0.55, zorder=0)
    ax.axvspan(23.5, 35.5, color="#FDECE8", alpha=0.45, zorder=0)
    ax.axvline(11.5, color="#999999", ls=":", lw=0.9, zorder=1)
    ax.axvline(23.5, color="#999999", ls=":", lw=0.9, zorder=1)


def add_phase_labels(ax, y_frac=0.95):
    ax.text(5.5, y_frac, "前段 B0-11\n(输入对齐)", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=8.5, color="#2C5E7A", fontweight="bold")
    ax.text(17.5, y_frac, "中段 B12-23\n(英语语义核心)", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=8.5, color="#8C5A00", fontweight="bold")
    ax.text(29.5, y_frac, "后段 B24-35\n(目标语输出)", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=8.5, color="#8C2D19", fontweight="bold")


def plot_fig1(data: dict):
    models = [m for m in data["model_order"] if m != "Base"]
    blocks = np.arange(36)

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), sharex=True)
    fig.suptitle(
        "Step 1B-Diag 图1：Bactrian-X 8k SW 各微调方法的 36 层英语表征漂移与权重更新分布（Qwen3-4B）",
        fontsize=14, fontweight="bold", y=0.985,
    )

    # Panel A: FLORES-200 EN drift (log scale)
    ax = axes[0, 0]
    shade_three_phases(ax)
    for m in models:
        st = STYLE_MAP[m]
        vals = [max(data["models"][m]["layers"][b + 1]["en_flores_rel_drift"], 1e-7) for b in blocks]
        ax.plot(blocks, vals, color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"])
    ax.set_yscale("log")
    ax.set_ylim(8e-6, 1.2e-1)
    ax.set_ylabel("相对 L2 能量漂移（对数坐标）")
    ax.set_title("(A) FLORES-200 英语表征漂移 d_l(EN)（越低越稳定）", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.3, which="both")
    add_phase_labels(ax, 0.96)

    # Panel B: Belebele EN task-state drift (log scale)
    ax = axes[0, 1]
    shade_three_phases(ax)
    for m in models:
        st = STYLE_MAP[m]
        vals = [max(data["models"][m]["layers"][b + 1]["en_belebele_rel_drift"], 1e-7) for b in blocks]
        ax.plot(blocks, vals, color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"])
    ax.set_yscale("log")
    ax.set_ylim(1.5e-5, 1.0)
    ax.set_ylabel("相对 L2 能量漂移（对数坐标）")
    ax.set_title("(B) Belebele 英语阅读任务末词元表征漂移", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.3, which="both")
    add_phase_labels(ax, 0.96)

    # Panel C: Per-block MLP relative weight delta
    ax = axes[1, 0]
    shade_three_phases(ax)
    for m in models:
        st = STYLE_MAP[m]
        vals = data["models"][m]["weight_deltas"]["block_mlp_rel_delta"]
        ax.plot(blocks, vals, color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"])
    ax.set_xlabel("Transformer Block 编号（0–35）")
    ax.set_ylabel("||ΔW_MLP||_F / ||W_MLP||_F")
    ax.set_title("(C) 各层前馈网络（MLP）相对权重改变量", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.3)

    # Panel D: Per-block Attention relative weight delta
    ax = axes[1, 1]
    shade_three_phases(ax)
    for m in models:
        st = STYLE_MAP[m]
        vals = data["models"][m]["weight_deltas"]["block_attn_rel_delta"]
        ax.plot(blocks, vals, color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"])
    ax.set_xlabel("Transformer Block 编号（0–35）")
    ax.set_ylabel("||ΔW_Attn||_F / ||W_Attn||_F")
    ax.set_title("(D) 各层注意力模块（Self-Attn）相对权重改变量", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.3)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=9.2, frameon=True, bbox_to_anchor=(0.5, 0.01))
    plt.tight_layout(rect=[0.0, 0.075, 1.0, 0.955])
    out = FIG_DIR / "fig1_en_drift_and_weight_delta.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[plot_step1b] Saved {out}")


def plot_fig2(data: dict):
    models = data["model_order"]
    blocks = np.arange(36)
    base_layers = data["models"]["Base"]["layers"]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), sharex=True)
    fig.suptitle(
        "Step 1B-Diag 图2：SW 微调后是否把斯瓦希里语拉回「冻结 Base 英语语义核心」？（全 36 层轨迹）",
        fontsize=14, fontweight="bold", y=0.985,
    )

    # Panel A: SW -> Base-EN Top-32 Subspace Overlap
    ax = axes[0, 0]
    shade_three_phases(ax)
    for m in models:
        st = STYLE_MAP[m]
        vals = [data["models"][m]["layers"][b + 1]["sw_en_base_subspace_ov32"] for b in blocks]
        ax.plot(blocks, vals, color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"])
    ax.set_ylim(0.09, 0.54)
    ax.set_ylabel("Top-32 主子空间重叠度")
    ax.set_title("(A) SW 表征 vs 冻结 Base-EN 表征：Top-32 主子空间重叠度", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.3)
    add_phase_labels(ax, 0.96)

    # Panel B: Delta vs Base of SW -> Base-EN Subspace Overlap
    ax = axes[0, 1]
    shade_three_phases(ax)
    ax.axhline(0.0, color="#333333", lw=1.0, ls="--")
    for m in models:
        if m == "Base":
            continue
        st = STYLE_MAP[m]
        vals = [
            data["models"][m]["layers"][b + 1]["sw_en_base_subspace_ov32"]
            - base_layers[b + 1]["sw_en_base_subspace_ov32"]
            for b in blocks
        ]
        ax.plot(blocks, vals, color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"])
    ax.set_ylim(-0.015, 0.175)
    ax.set_ylabel("Δ 子空间重叠度（相对 Base）")
    ax.set_title("(B) SW→Base-EN 子空间重叠增益 Δ（>0 表示更靠近原始英语核心）", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.3)
    add_phase_labels(ax, 0.96)

    # Panel C: 256-way SW -> Base-EN Retrieval Top-1
    ax = axes[1, 0]
    shade_three_phases(ax)
    for m in models:
        st = STYLE_MAP[m]
        vals = [data["models"][m]["layers"][b + 1]["sw_en_base_retr1"] * 100.0 for b in blocks]
        ax.plot(blocks, vals, color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"])
    ax.set_xlabel("Transformer Block 编号（0–35）")
    ax.set_ylabel("256 选 1 平行检索 Top-1 (%)")
    ax.set_title("(C) FLORES-200 SW→冻结 Base-EN 逐句检索准确率", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.3)

    # Panel D: Belebele 200-way SW -> Base-EN Retrieval Top-1
    ax = axes[1, 1]
    shade_three_phases(ax)
    for m in models:
        st = STYLE_MAP[m]
        vals = [data["models"][m]["layers"][b + 1]["bel_sw_en_base_retr1"] * 100.0 for b in blocks]
        ax.plot(blocks, vals, color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"])
    ax.set_xlabel("Transformer Block 编号（0–35）")
    ax.set_ylabel("200 选 1 阅读题平行检索 Top-1 (%)")
    ax.set_title("(D) Belebele SW 题面末词元→冻结 Base-EN 检索准确率", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.3)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=9.0, frameon=True, bbox_to_anchor=(0.5, 0.01))
    plt.tight_layout(rect=[0.0, 0.075, 1.0, 0.955])
    out = FIG_DIR / "fig2_sw_alignment_and_core_gain.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[plot_step1b] Saved {out}")


def plot_fig3(data: dict):
    models = [m for m in data["model_order"] if m in FORMAL_SCORES]

    # Collect summary quantities
    en_mean = {}
    sw_bel = {}
    mid_en_task_drift = {}
    late_en_task_drift = {}
    mid_sw_ov = {}
    mid_sw_retr = {}
    mid_bel_retr = {}

    for m in models:
        fs = FORMAL_SCORES[m]
        en_mean[m] = (fs["gsm8k"] + fs["ifeval"] + fs["humaneval"]) / 3.0
        sw_bel[m] = fs["belebele"]
        layers = data["models"][m]["layers"]
        mid_en_task_drift[m] = float(np.mean([layers[i]["en_belebele_rel_drift"] for i in range(13, 25)]))
        late_en_task_drift[m] = float(np.mean([layers[i]["en_belebele_rel_drift"] for i in range(25, 37)]))
        mid_sw_ov[m] = float(np.mean([layers[i]["sw_en_base_subspace_ov32"] for i in range(13, 25)]))
        mid_sw_retr[m] = float(np.mean([layers[i]["sw_en_base_retr1"] for i in range(13, 25)])) * 100.0
        mid_bel_retr[m] = float(np.mean([layers[i]["bel_sw_en_base_retr1"] for i in range(13, 25)])) * 100.0

    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.9))
    fig.suptitle(
        "Step 1B-Diag 图3：内部几何机制指标 vs 正式冻结评测成绩（Bactrian-X 8k SW 全部 10 模型）",
        fontsize=13.5, fontweight="bold", y=0.98,
    )

    # Panel A: Middle+Late Belebele-EN Task-State Drift (log10) vs EN retention (exclude Base since log(0))
    ax = axes[0]
    ft_models = [m for m in models if m != "Base"]
    xs = [math.log10(max(0.5 * (mid_en_task_drift[m] + late_en_task_drift[m]), 1e-7)) for m in ft_models]
    ys = [en_mean[m] for m in ft_models]
    r_p, _ = pearsonr(xs, ys)
    r_s, _ = spearmanr(xs, ys)
    offsets_a = {
        "L24-Full": (6, 6),
        "Edge": (7, -3),
        "PCA32": (7, -11),
        "Spread": (7, -3),
        "MoFO-MidRollback": (7, -13),
        "G00": (7, 3),
        "FFT": (-34, 6),
        "MoFO": (6, -11),
        "MoFO-OuterRollback": (-118, -11),
    }
    for m, x, y in zip(ft_models, xs, ys):
        st = STYLE_MAP[m]
        ax.scatter(x, y, c=st["color"], marker=st["marker"], s=115, edgecolors="black", linewidths=0.7, zorder=4)
        dx, dy = offsets_a.get(m, (5, 4))
        ax.annotate(m, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.2, fontweight="bold", color=st["color"])
    coef = np.polyfit(xs, ys, 1)
    x_line = np.linspace(min(xs) - 0.12, max(xs) + 0.12, 50)
    ax.plot(x_line, np.polyval(coef, x_line), "--", color="#555555", lw=1.2, alpha=0.8)
    ax.axhline(en_mean["Base"], color="#222222", ls=":", lw=1.2, label=f"Base 均值 ({en_mean['Base']:.1f})")
    ax.set_xlim(-2.22, -0.68)
    ax.set_ylim(69.2, 82.0)
    ax.set_xlabel("log10(中后层 B12-35 英语任务末词元漂移)")
    ax.set_ylabel("正式英语三项均值 (GSM8K / IFEval / HumanEval+)")
    ax.set_title(f"(A) 英语任务态漂移 vs 英语能力保持\nPearson r = {r_p:.3f}, Spearman ρ = {r_s:.3f}", fontsize=10.5, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=8.5)

    # Panel B: Middle-layer FLORES SW->Base-EN Top-32 Subspace Overlap vs Formal Belebele SW ACC
    ax = axes[1]
    xs2 = [mid_sw_ov[m] for m in models]
    ys2 = [sw_bel[m] for m in models]
    r_p2, _ = pearsonr(xs2, ys2)
    r_s2, _ = spearmanr(xs2, ys2)
    offsets_b = {
        "Base": (7, 3),
        "Edge": (-36, 4),
        "Spread": (7, 5),
        "MoFO-OuterRollback": (-96, -15),
        "L24-Full": (-54, -2),
        "PCA32": (7, -11),
        "G00": (7, 4),
        "MoFO": (-38, 6),
        "FFT": (-28, -14),
        "MoFO-MidRollback": (-98, -15),
    }
    for m, x, y in zip(models, xs2, ys2):
        st = STYLE_MAP[m]
        ax.scatter(x, y, c=st["color"], marker=st["marker"], s=115, edgecolors="black", linewidths=0.7, zorder=4)
        dx, dy = offsets_b.get(m, (5, 4))
        ax.annotate(m, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.2, fontweight="bold", color=st["color"])
    coef2 = np.polyfit(xs2, ys2, 1)
    x_line2 = np.linspace(min(xs2) - 0.008, max(xs2) + 0.012, 50)
    ax.plot(x_line2, np.polyval(coef2, x_line2), "--", color="#555555", lw=1.2, alpha=0.8)
    ax.set_xlim(0.285, 0.455)
    ax.set_ylim(25.0, 62.0)
    ax.set_xlabel("中层 B12-23 SW→冻结 Base-EN 主子空间重叠度")
    ax.set_ylabel("正式 Belebele SW 阅读 ACC (N=900, %)")
    ax.set_title(f"(B) 中层 SW→Base-EN 对齐 vs SW 阅读成绩\nPearson r = {r_p2:.3f}, Spearman ρ = {r_s2:.3f}", fontsize=10.5, fontweight="bold")
    ax.grid(True, alpha=0.3)

    # Panel C: Plasticity-Stability Frontier with causal rollback arrows
    ax = axes[2]
    offsets_c = {
        "Base": (7, 4),
        "L24-Full": (-52, 4),
        "Edge": (-36, -12),
        "PCA32": (-42, -3),
        "Spread": (7, -3),
        "G00": (7, -4),
        "FFT": (-28, 3),
        "MoFO": (-34, -13),
        "MoFO-OuterRollback": (-62, 7),
        "MoFO-MidRollback": (-78, 9),
    }
    for m in models:
        st = STYLE_MAP[m]
        ax.scatter(sw_bel[m], en_mean[m], c=st["color"], marker=st["marker"], s=125, edgecolors="black", linewidths=0.8, zorder=4)
        dx, dy = offsets_c.get(m, (5, 4))
        ax.annotate(m, (sw_bel[m], en_mean[m]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=8.2, fontweight="bold", color=st["color"])

    if "MoFO" in models and "MoFO-MidRollback" in models:
        ax.annotate(
            "",
            xy=(sw_bel["MoFO-MidRollback"], en_mean["MoFO-MidRollback"]),
            xytext=(sw_bel["MoFO"], en_mean["MoFO"]),
            arrowprops=dict(arrowstyle="->", color="#0072B2", lw=2.2, ls="-"),
            zorder=3,
        )
        ax.text(58.5, 75.3, "撤回中层\n英语大回血\nSW微降", fontsize=8.0, color="#0072B2", fontweight="bold", ha="center")
    if "MoFO" in models and "MoFO-OuterRollback" in models:
        ax.annotate(
            "",
            xy=(sw_bel["MoFO-OuterRollback"], en_mean["MoFO-OuterRollback"]),
            xytext=(sw_bel["MoFO"], en_mean["MoFO"]),
            arrowprops=dict(arrowstyle="->", color="#A65628", lw=2.2, ls="--"),
            zorder=3,
        )
        ax.text(51.3, 71.1, "撤回两端：SW暴跌 / 英语0恢复", fontsize=7.8, color="#A65628", fontweight="bold", ha="center")

    ax.axhline(en_mean["Base"], color="#222222", ls=":", lw=1.0, alpha=0.7)
    ax.set_xlim(24.5, 62.5)
    ax.set_ylim(69.2, 81.3)
    ax.set_xlabel("可塑性：正式 Belebele SW 阅读 ACC (N=900, %)")
    ax.set_ylabel("稳定性：正式英语三项均值 (%)")
    ax.set_title("(C) 可塑性-稳定性帕累托前沿与因果撤回路径", fontsize=10.5, fontweight="bold")
    ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    out = FIG_DIR / "fig3_mechanism_to_downstream.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[plot_step1b] Saved {out}")


def main():
    setup_fonts()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORT_DIR / "results.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    plot_fig1(data)
    plot_fig2(data)
    plot_fig3(data)


if __name__ == "__main__":
    main()
