#!/usr/bin/env python3
"""
Plot Module 1 Cross-Model Auto-Core Geometry Results (5 models, 3 families, 28/32/36L).
Reads /data0/users/lixiaoyang/multilingual-cl-icml27/reports/step2v1_autocore_multimodel/autocore_multimodel.json
and saves high-resolution Chinese publication figures:
  1. fig1_autocore_5models_curves.png  (Bell curves + auto-detected SW core across all 5 models)
  2. fig2_autocore_elastic_spans.png   (Relative core depth spans & monotonic contraction across languages & families)
"""

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
IN_JSON = PROJECT_ROOT / "reports" / "step2v1_autocore_multimodel" / "autocore_multimodel.json"
FIG_DIR = PROJECT_ROOT / "reports" / "step2v1_autocore_multimodel" / "figures"
ARTIFACT_DIR = Path("/data0/users/lixiaoyang/.gemini/antigravity/brain/e13a90f8-cb85-4a5e-9a64-501ca282373d")

LANG_SPECS = [
    ("fra_Latn", "FR (高资源拉丁)", "#1B9E77", "-", 2.0),
    ("spa_Latn", "ES (高资源拉丁)", "#66A61E", "--", 1.7),
    ("rus_Cyrl", "RU (高资源西里尔)", "#386CB0", "-", 1.8),
    ("arb_Arab", "AR (中资源跨脚本)", "#7570B3", "-", 2.0),
    ("hin_Deva", "HI (中资源跨脚本)", "#E6AB02", "-", 1.8),
    ("ben_Beng", "BN (低资源跨脚本)", "#D95F02", "-", 2.0),
    ("swh_Latn", "SW (低资源拉丁)", "#E41A1C", "-", 2.4),
]

MODEL_ORDER = [
    ("Qwen3-1.7B", "Qwen3-1.7B (28层, 后训练)"),
    ("Qwen3-4B", "Qwen3-4B (36层, 后训练主模型)"),
    ("Qwen3-8B", "Qwen3-8B (36层, 后训练)"),
    ("Qwen2.5-1.5B-Instruct", "Qwen2.5-1.5B-Instruct (28层, Qwen2.5)"),
    ("Mistral-7B-v0.1", "Mistral-7B-v0.1 (32层, Mistral基座)"),
]


def setup_fonts():
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Zen Hei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 180
    plt.rcParams["savefig.dpi"] = 220


def plot_fig1_curves(data: dict) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.8))
    fig.suptitle(
        "模块 1 跨 5 模型 / 3 家族零训练自动切核：Top-32 主子空间重叠钟形曲线（$\\tau = 0.85$）",
        fontsize=14.5, fontweight="bold", y=0.985,
    )

    models = data["models"]
    flat_axes = axes.flatten()

    for idx, (mkey, mtitle) in enumerate(MODEL_ORDER):
        ax = flat_axes[idx]
        m = models[mkey]
        L = m["num_layers"]
        x_rel = (np.arange(L) + 0.5) / L * 100.0

        # Shade auto-detected SW core (FLORES)
        sw_p = m["flores"]["swh_Latn"]["partitions"]["tau_0.85"]
        c0 = sw_p["core_start"] / L * 100.0
        c1 = (sw_p["core_end"] + 1) / L * 100.0
        ax.axvspan(c0, c1, color="#FFE4E1", alpha=0.72, zorder=0, label="SW 自动语义核" if idx == 0 else None)
        ax.axvline(50.0, color="#666666", linestyle=":", linewidth=1.2, alpha=0.85, zorder=1)

        # Plot 7 FLORES curves
        for lg, lbl, color, ls, lw in LANG_SPECS:
            y = m["flores"][lg]["ov32"]
            ax.plot(x_rel, y, color=color, linestyle=ls, linewidth=lw, alpha=0.92, label=lbl if idx == 0 else None)

        # Plot Bactrian-X SW domain check
        yb = m["bactrian_sw_check"]["ov32"]
        ax.plot(x_rel, yb, color="#111111", linestyle=":", linewidth=1.8, alpha=0.85,
                label="Bactrian-X SW (域无关验证)" if idx == 0 else None)

        # Mark SW peak
        pk = sw_p["peak_block"]
        pk_x = (pk + 0.5) / L * 100.0
        pk_y = m["flores"]["swh_Latn"]["ov32"][pk]
        ax.scatter([pk_x], [pk_y], color="#E41A1C", s=55, zorder=6, edgecolors="white", linewidth=0.9)

        # Annotate auto-core range cleanly
        bac_p = m["bactrian_sw_check"]["partitions"]["tau_0.85"]
        note = (
            f"SW 峰值: B{pk} ({pk/L*100:.0f}% 深度)\n"
            f"FLORES SW 核: B{sw_p['core_start']}–B{sw_p['core_end']} ({sw_p['core_len']}/{L}L)\n"
            f"Bactrian SW 核: B{bac_p['core_start']}–B{bac_p['core_end']} ({bac_p['core_len']}/{L}L)"
        )
        ax.text(
            0.03, 0.96, note, transform=ax.transAxes, va="top", ha="left",
            fontsize=8.3, bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CCCCCC", alpha=0.92),
        )

        ax.set_title(f"({chr(65+idx)}) {mtitle}", fontsize=11.0, fontweight="bold", pad=6)
        ax.set_xlim(0, 100)
        ax.set_ylim(0.0, 0.76)
        ax.set_xlabel("网络相对深度 (%)", fontsize=9.5)
        ax.set_ylabel("Top-32 主子空间重叠度 $O_{32}(\\ell)$", fontsize=9.5)
        ax.grid(True, linestyle="--", alpha=0.28)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Panel (F): Core Width Contraction (% of total layers) across all 5 models
    ax = flat_axes[5]
    lang_keys = ["fra_Latn", "spa_Latn", "rus_Cyrl", "arb_Arab", "hin_Deva", "ben_Beng", "swh_Latn"]
    lang_short = ["FR", "ES", "RU", "AR", "HI", "BN", "SW"]
    model_styles = [
        ("Qwen3-1.7B", "#66C2A5", "o", "-"),
        ("Qwen3-4B", "#D55E00", "*", "-"),
        ("Qwen3-8B", "#0072B2", "s", "-"),
        ("Qwen2.5-1.5B-Instruct", "#7570B3", "^", "--"),
        ("Mistral-7B-v0.1", "#222222", "D", "-."),
    ]
    xs = np.arange(len(lang_keys))
    for mkey, col, mk, ls in model_styles:
        m = models[mkey]
        L = m["num_layers"]
        widths = [m["flores"][lg]["partitions"]["tau_0.85"]["core_len"] / L * 100.0 for lg in lang_keys]
        ms = 10 if mkey == "Qwen3-4B" else 6.5
        lw = 2.6 if mkey == "Qwen3-4B" else 1.8
        ax.plot(xs, widths, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=ms, label=mkey)

    ax.set_xticks(xs)
    ax.set_xticklabels(lang_short, fontsize=10, fontweight="bold")
    ax.set_ylim(10, 72)
    ax.set_xlabel("目标语言（按资源量 / 跨脚本难度从高到低）", fontsize=9.5)
    ax.set_ylabel("自动切出语义核占总层数比例 (%)", fontsize=9.5)
    ax.set_title("(F) 弹性核宽规律：核宽度随语言资源单调收缩", fontsize=11.0, fontweight="bold", pad=6)
    ax.grid(True, linestyle="--", alpha=0.28)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=8.3, frameon=True, facecolor="white", framealpha=0.92)

    # Shared legend for Panels A-E at bottom
    handles, labels = flat_axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=5, fontsize=9.2,
        frameon=True, facecolor="white", edgecolor="#CCCCCC", bbox_to_anchor=(0.5, 0.008),
    )

    plt.tight_layout(rect=[0.0, 0.065, 1.0, 0.955])
    out = FIG_DIR / "fig1_autocore_5models_curves.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[plot_autocore] Saved {out}")
    return out


def plot_fig2_spans(data: dict) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.8), sharey=True)
    fig.suptitle(
        "自动语义核区间（$\\tau=0.85$）在不同模型家族中的相对深度分布：峰值稳居 ~50%，低资源核收缩、接口扩张",
        fontsize=13.5, fontweight="bold", y=0.98,
    )

    show_models = [
        ("Qwen3-4B", "(A) Qwen3-4B (36层, 主实验模型)"),
        ("Qwen2.5-1.5B-Instruct", "(B) Qwen2.5-1.5B-Instruct (28层)"),
        ("Mistral-7B-v0.1", "(C) Mistral-7B-v0.1 (32层, 异构家族)"),
    ]
    rows_spec = [
        ("fra_Latn", "FR (高资源拉丁)", "#1B9E77"),
        ("spa_Latn", "ES (高资源拉丁)", "#66A61E"),
        ("rus_Cyrl", "RU (高资源西里尔)", "#386CB0"),
        ("arb_Arab", "AR (中资源跨脚本)", "#7570B3"),
        ("hin_Deva", "HI (中资源跨脚本)", "#E6AB02"),
        ("ben_Beng", "BN (低资源跨脚本)", "#D95F02"),
        ("swh_Latn", "SW (FLORES 低资源)", "#E41A1C"),
        ("BACTRIAN", "SW (Bactrian 提示词)", "#222222"),
    ]
    y_pos = np.arange(len(rows_spec))[::-1]

    for ax_i, (mkey, title) in enumerate(show_models):
        ax = axes[ax_i]
        m = data["models"][mkey]
        L = m["num_layers"]
        ax.axvline(50.0, color="#666666", linestyle=":", linewidth=1.3, zorder=1)

        for yi, (rkey, rlabel, col) in zip(y_pos, rows_spec):
            # Background full network bar (0..100%)
            ax.barh(yi, 100.0, left=0.0, height=0.52, color="#F2F4F7", edgecolor="#D8DEE4", linewidth=0.7, zorder=0)
            p = m["bactrian_sw_check"]["partitions"]["tau_0.85"] if rkey == "BACTRIAN" else m["flores"][rkey]["partitions"]["tau_0.85"]
            c0 = p["core_start"] / L * 100.0
            cw = p["core_len"] / L * 100.0
            pk = (p["peak_block"] + 0.5) / L * 100.0

            ax.barh(yi, cw, left=c0, height=0.52, color=col, alpha=0.82, edgecolor="#222222", linewidth=0.8, zorder=2)
            ax.scatter([pk], [yi], color="white", edgecolor="#111111", s=46, linewidth=1.3, zorder=4)

            txt = f"B{p['core_start']}–{p['core_end']} ({p['core_len']}L)"
            ax.text(102.0, yi, txt, va="center", ha="left", color="#222222", fontsize=8.4, fontweight="bold", zorder=5)

        ax.set_xlim(0, 128)
        ax.set_xticks([0, 20, 40, 50, 60, 80, 100])
        ax.set_xticklabels(["0%", "20%", "40%", "50%", "60%", "80%", "100%"], fontsize=8.5)
        ax.set_xlabel("网络相对深度（浅灰=可训接口，彩色=冻结语义核，白点=峰值层）", fontsize=8.6)
        ax.set_title(title, fontsize=11.0, fontweight="bold", pad=8)
        ax.grid(axis="x", linestyle="--", alpha=0.28)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([r[1] for r in rows_spec], fontsize=9.8, fontweight="bold")

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    out = FIG_DIR / "fig2_autocore_elastic_spans.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[plot_autocore] Saved {out}")
    return out


def main():
    setup_fonts()
    data = json.loads(IN_JSON.read_text())
    f1 = plot_fig1_curves(data)
    f2 = plot_fig2_spans(data)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(f1, ARTIFACT_DIR / f1.name)
    shutil.copy2(f2, ARTIFACT_DIR / f2.name)
    print(f"[plot_autocore] Copied both figures to {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
