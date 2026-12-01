#!/usr/bin/env python3
"""
Render clean, Chinese-annotated individual panels + combined 4-panel figure
from reports/step9_spectral_audit/results.json.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
OUT_DIR = PROJECT_ROOT / "reports" / "step9_spectral_audit"
ARTIFACT_DIR = Path("/data0/users/lixiaoyang/.gemini/antigravity/brain/e6c923a6-d875-44ff-8376-cd5d5f3cb0a5")
RESULTS_JSON = OUT_DIR / "results.json"

K_GRID = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192]
PROBE_LANGS = ["es", "ar", "bn", "sw"]

MODEL_COLORS = {
    "Qwen2.5-1.5B": "#2563eb",
    "Qwen3-4B": "#0f766e",
    "Mistral-7B": "#d97706",
    "Qwen3-8B": "#7c3aed",
    "Llama-3.1-8B": "#dc2626",
}


def setup_chinese_font():
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    ]
    for fp in candidates:
        if Path(fp).exists():
            font_manager.fontManager.addfont(fp)
            prop = font_manager.FontProperties(fname=fp)
            plt.rcParams["font.family"] = prop.get_name()
            plt.rcParams["font.sans-serif"] = [prop.get_name(), "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False


def draw_panel_a(ax, all_res: dict):
    ks = K_GRID
    mean_curve = np.zeros(len(ks))
    for tag, res in all_res.items():
        ys = [res["macro_above_chance"][f"O_{k}"]["pearson_r"] for k in ks]
        mean_curve += np.array(ys) / len(all_res)
        ax.plot(ks, ys, marker="o", lw=1.8, ms=4.5, color=MODEL_COLORS[tag], alpha=0.82, label=tag)

    ax.plot(ks, mean_curve, color="#111827", lw=2.8, ls="--", marker="s", ms=5.0, label="5 模型均值")
    ax.axvline(32, color="#0f766e", ls=":", lw=1.5, alpha=0.85)
    ax.axvspan(16, 64, color="#10b981", alpha=0.10, label="最优稳健平台 [16, 64]")

    cka_mean = float(np.mean([r["macro_above_chance"]["spec_cka_s4"]["pearson_r"] for r in all_res.values()]))
    sqrt_mean = float(np.mean([r["macro_above_chance"]["spec_sqrt_cka"]["pearson_r"] for r in all_res.values()]))
    erank_sv_mean = float(np.mean([r["macro_above_chance"]["O_erank_sv"]["pearson_r"] for r in all_res.values()]))

    ax.axhline(cka_mean, color="#64748b", ls="-.", lw=1.4, label=f"标准 Linear CKA（按 $\\sigma^4$ 加权）：{cka_mean:.3f}")
    ax.axhline(sqrt_mean, color="#f59e0b", ls="-.", lw=1.5, label=f"平方根 CKA（按 $\\sigma^2$ 加权，无 $k$）：{sqrt_mean:.3f}")
    ax.axhline(erank_sv_mean, color="#ec4899", ls="--", lw=1.5, label=f"自适应 $k=\\mathrm{{eRank}}_{{\\sigma}}$（零调参）：{erank_sv_mean:.3f}")

    # Helpful callouts
    ax.annotate(
        "k=1 崩溃 (r=0.531)\n≈ Linear CKA (0.530)",
        xy=(1.05, 0.535),
        xytext=(1.6, 0.60),
        fontsize=8.3,
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.28", fc="#f8fafc", ec="#94a3b8", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#64748b", lw=1.0),
    )
    ax.annotate(
        "k=16 峰值 (0.923)\nk=32 (0.920) 处在同一平台",
        xy=(16, 0.923),
        xytext=(24, 0.77),
        fontsize=8.3,
        color="#065f46",
        bbox=dict(boxstyle="round,pad=0.28", fc="#ecfdf5", ec="#10b981", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.1),
    )

    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128, 192])
    ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64", "128", "192"])
    ax.set_xlabel("主子空间截取维度 $k$（对数坐标）", fontsize=10)
    ax.set_ylabel("多基准宏观平均相关系数 $r$", fontsize=10)
    ax.set_title("（A）子空间维度 $k$ 敏感度：5 模型相关性 vs 无超参谱指标", fontsize=11, fontweight="bold", pad=8)
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(fontsize=7.6, ncol=2, loc="lower right", framealpha=0.94)


def draw_panel_b(ax, all_res: dict):
    q4 = all_res["Qwen3-4B"]
    L4 = q4["n_layers"]
    pick_layers = [
        (2, "浅层 B2", "#2563eb"),
        (L4 // 2, f"中层 B{L4 // 2}", "#0f766e"),
        (L4 - 2, f"深层 B{L4 - 2}", "#dc2626"),
    ]
    ax2 = ax.twinx()
    for b, lbl, col in pick_layers:
        sv = np.array(q4["en_spectrum"][b]["top64_sv_norm"])
        dims = np.arange(1, len(sv) + 1)
        er_s = q4["en_spectrum"][b]["erank_sv"]
        er_v = q4["en_spectrum"][b]["erank_var"]
        ax.plot(dims, sv, lw=2.2, color=col, label=f"{lbl} $\\sigma_i/\\sigma_1$（奇异值有效秩={er_s:.0f}，方差有效秩={er_v:.0f}）")
        cvar = np.cumsum(sv ** 2)
        cvar = cvar / cvar[-1] * q4["en_spectrum"][b]["cumvar_k64"] * 100.0
        ax2.plot(dims, cvar, lw=1.6, ls="--", color=col, alpha=0.68)

    ax.axvline(32, color="#111827", ls=":", lw=1.3)
    ax.annotate(
        "中层 B18 第 1 维巨型尖峰！\n$\\sigma_2/\\sigma_1$ 骤降至 0.026\n单维吃掉 ~99% 总方差（绿虚线贴顶）",
        xy=(2.2, 0.03),
        xytext=(23, 0.22),
        fontsize=8.4,
        color="#065f46",
        zorder=12,
        bbox=dict(boxstyle="round,pad=0.32", fc="#ecfdf5", ec="#0f766e", lw=0.95),
        arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.2),
    )

    ax.set_xlabel("主方向序号 $i$（前 64 维，按奇异值从大到小）", fontsize=10)
    ax.set_ylabel("归一化奇异值 $\\sigma_i / \\sigma_1$（实线）", fontsize=10)
    ax2.set_ylabel("累计解释方差占比 %（虚线）", fontsize=10)
    ax.set_title("（B）Qwen3-4B 去均值英文奇异值谱：中层存在巨型一维尖峰", fontsize=11, fontweight="bold", pad=8)
    ax.grid(True, ls=":", alpha=0.45)
    leg = ax.legend(fontsize=8.0, loc="upper right", bbox_to_anchor=(0.99, 0.94), facecolor="white", framealpha=0.98)
    leg.set_zorder(15)


def draw_panel_c(ax, all_res: dict):
    q4 = all_res["Qwen3-4B"]
    sw_layers = q4["probe_details"]["sw"]["layers"]
    es_layers = q4["probe_details"]["es"]["layers"]

    specs = [
        (sw_layers[2], "SW 浅层 B2", "#2563eb", "o", "-"),
        (sw_layers[18], "SW 中层峰值 B18", "#0f766e", "o", "-"),
        (sw_layers[34], "SW 深层 B34", "#dc2626", "o", "-"),
        (es_layers[18], "ES 高资源中层 B18", "#7c3aed", "^", "--"),
    ]
    for info, lbl, col, mk, ls in specs:
        c2 = info["cos2_pa_32"]
        ax.plot(
            np.arange(1, 33),
            c2,
            marker=mk,
            ms=3.8,
            lw=2.0,
            ls=ls,
            color=col,
            label=f"{lbl}（$O_{{32}}$={info['o32']:.3f}，≥0.5 有 {info['pa_gt_05']}/32 维）",
        )

    ax.axhline(0.5, color="#64748b", ls=":", lw=1.3)
    ax.text(31.8, 0.515, "高重合参考线 (0.5)", ha="right", va="bottom", fontsize=8.0, color="#475569")

    ax.annotate(
        "第 1 维均为共享巨型尖峰（浅/中/深层全 ≈ 1.0）",
        xy=(1.15, 0.99),
        xytext=(4.2, 1.045),
        fontsize=8.2,
        color="#334155",
        zorder=12,
        bbox=dict(boxstyle="round,pad=0.26", fc="#f8fafc", ec="#94a3b8", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#64748b", lw=1.0),
    )
    ax.set_ylim(-0.04, 1.13)
    ax.annotate(
        "SW 中层后半段近乎正交\n（释放中层正交维度的依据）",
        xy=(22, 0.12),
        xytext=(16.5, 0.34),
        fontsize=8.2,
        color="#065f46",
        bbox=dict(boxstyle="round,pad=0.26", fc="#ecfdf5", ec="#0f766e", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.1),
    )

    ax.set_xlabel("前 32 维子空间内的主夹角排序 $i$（从最重合到最正交）", fontsize=10)
    ax.set_ylabel("主夹角重合度 $\\cos^2 \\theta_i$（1=重合，0=正交）", fontsize=10)
    ax.set_title("（C）Qwen3-4B Top-32 内部逐维主夹角：非均匀分布与跨层相变", fontsize=11, fontweight="bold", pad=8)
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(fontsize=8.0, loc="upper right", framealpha=0.94)


def draw_panel_d(ax, all_res: dict):
    q4 = all_res["Qwen3-4B"]
    L4 = q4["n_layers"]
    depths = np.arange(L4) / (L4 - 1)
    en_c32 = [q4["en_spectrum"][b]["cumvar_k32"] * 100.0 for b in range(L4)]
    ax.plot(depths, en_c32, color="#111827", lw=2.3, ls="--", label="英文自身前 32 维累计方差占比 (%)")

    l_meta = [
        ("es", "ES（高资源）落入英文 Top-32 方差占比", "#7c3aed"),
        ("ar", "AR（中资源）落入英文 Top-32 方差占比", "#2563eb"),
        ("bn", "BN（低资源/高切词）落入英文 Top-32 方差占比", "#d97706"),
        ("sw", "SW（低资源）落入英文 Top-32 方差占比", "#dc2626"),
    ]
    for lg, lbl, col in l_meta:
        cap = [x["cap_k32"] * 100.0 for x in q4["probe_details"][lg]["layers"]]
        ax.plot(depths, cap, lw=2.1, color=col, label=lbl)

    ax.annotate(
        "B6（深度 0.17）起出现巨型一维尖峰 $u_1$\n单维吃掉 ~99% 总方差，导致各语种\n“原始方差占比”齐刷刷跳至 ~99%！\n（直接证实为何不能按原始方差加权）",
        xy=(6 / 35, 97.5),
        xytext=(0.24, 58.0),
        fontsize=8.2,
        color="#9a3412",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fff7ed", ec="#ea580c", lw=0.95),
        arrowprops=dict(arrowstyle="->", color="#ea580c", lw=1.2),
    )
    ax.annotate(
        "深层尖峰减弱，\n各语种向各自词表分叉",
        xy=(0.94, 55.0),
        xytext=(0.66, 36.0),
        fontsize=8.2,
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.25", fc="#f8fafc", ec="#94a3b8", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#64748b", lw=1.0),
    )

    ax.set_xlabel("归一化层深 $\\ell / (L - 1)$（0=最浅层，1=最深层）", fontsize=10)
    ax.set_ylabel("去均值总方差落入英文 Top-32 子空间比例（%）", fontsize=10)
    ax.set_title("（D）各语种总方差落入英文 Top-32 比例：一维尖峰主导与深层分叉", fontsize=11, fontweight="bold", pad=8)
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(fontsize=7.7, loc="lower center", framealpha=0.94)


def main():
    setup_chinese_font()
    all_res = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))

    # 1. Combined 4-panel Chinese figure
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.4), dpi=220)
    draw_panel_a(axes[0, 0], all_res)
    draw_panel_b(axes[0, 1], all_res)
    draw_panel_c(axes[1, 0], all_res)
    draw_panel_d(axes[1, 1], all_res)
    fig.subplots_adjust(wspace=0.28, hspace=0.30, left=0.06, right=0.94, top=0.95, bottom=0.06)

    comb_out = OUT_DIR / "fig_k_sensitivity_and_spectral_audit_zh.png"
    fig.savefig(comb_out, dpi=220, bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_k_sensitivity_and_spectral_audit_zh.pdf", bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(comb_out, ARTIFACT_DIR / comb_out.name)

    # 2. Four standalone crisp Chinese panels (for inline embedding alongside each explanation)
    panel_drawers = [
        ("fig_step9_panelA_zh.png", draw_panel_a),
        ("fig_step9_panelB_zh.png", draw_panel_b),
        ("fig_step9_panelC_zh.png", draw_panel_c),
        ("fig_step9_panelD_zh.png", draw_panel_d),
    ]
    for fname, fn in panel_drawers:
        fig, ax = plt.subplots(1, 1, figsize=(8.8, 5.6), dpi=220)
        fn(ax, all_res)
        fig.tight_layout()
        p = OUT_DIR / fname
        fig.savefig(p, dpi=220, bbox_inches="tight")
        plt.close(fig)
        shutil.copy2(p, ARTIFACT_DIR / fname)

    print("Rendered all Chinese figures cleanly to:", OUT_DIR, "and", ARTIFACT_DIR)


if __name__ == "__main__":
    main()
