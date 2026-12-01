#!/usr/bin/env python3
"""
Draw a crystal-clear, plain-Chinese Method Overview sketch for our current
Step 9C (Arm 2) Method Draft: O_32-Guided Whitened Null-Space Adaptation.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

OUT_DIR = Path("/data0/users/lixiaoyang/multilingual-cl-icml27/reports/step9_spectral_audit")
ARTIFACT_DIR = Path("/data0/users/lixiaoyang/.gemini/antigravity/brain/e6c923a6-d875-44ff-8376-cd5d5f3cb0a5")


def setup_chinese_font():
    for fp in [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    ]:
        if Path(fp).exists():
            font_manager.fontManager.addfont(fp)
            prop = font_manager.FontProperties(fname=fp)
            plt.rcParams["font.family"] = prop.get_name()
            plt.rcParams["font.sans-serif"] = [prop.get_name(), "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False


def box(ax, x, y, w, h, fc, ec, lw=1.6, radius=0.015, zorder=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.008,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.8, style="-|>", rad=0.0, zorder=5):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=15,
        color=color, linewidth=lw,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder,
    )
    ax.add_patch(a)


def main():
    setup_chinese_font()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(16.5, 9.6), dpi=220, facecolor="white")
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.98])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Title banner
    ax.text(
        0.50, 0.962,
        "新 Method 草案总览：$O_{32}$ 引导的全层白化零空间适配（0 层硬冻结 · 训练期 0 英文前向 · LoRA / FFT 通用）",
        ha="center", va="center", fontsize=15.5, fontweight="bold", color="#0f172a",
    )
    ax.text(
        0.50, 0.928,
        "核心思想：不再一刀切冻死中间层，而是在每一层按跨语言冲突度 $O_{32}(\\ell)$ 动态锁死前 $k_\\ell$ 个英文主输入方向，释放剩余 92%–99% 正交空间给目标语言学习",
        ha="center", va="center", fontsize=10.5, color="#475569",
    )

    # =========================================================================
    # LEFT COLUMN: Stage 1 & Stage 2 (Pre-Training, < 1 min, Forward Only)
    # =========================================================================
    box(ax, 0.02, 0.24, 0.44, 0.65, fc="#f8fafc", ec="#cbd5e1", lw=1.5, radius=0.018, zorder=1)
    ax.text(0.24, 0.868, "【训练前一次性准备】总耗时 < 1 分钟，仅需前向推理（免梯度）", ha="center", va="center", fontsize=11.5, fontweight="bold", color="#1e293b")

    # Step 1 box: O32 bell curve -> k_l
    box(ax, 0.04, 0.56, 0.40, 0.28, fc="#ecfdf5", ec="#059669", lw=1.6, radius=0.015, zorder=2)
    ax.text(0.055, 0.818, "第 1 步：用 $O_{32}(\\ell)$ 画出每层的「跨语言冲突地图」→ 决定保护维数 $k_\\ell$", ha="left", va="center", fontsize=10.5, fontweight="bold", color="#065f46")
    ax.text(0.055, 0.785, "• 输入：128 条非平行英文 + 目标语短句（如 FLORES-200）", ha="left", va="center", fontsize=9.2, color="#1e293b")

    # Embedded mini bell curve inside Step 1
    ax_bell = fig.add_axes([0.088, 0.605, 0.19, 0.145])
    xs = np.linspace(0, 35, 36)
    # Representative bell curve matching Qwen3-4B EN-SW O32
    bell = 0.12 + 0.21 * np.exp(-0.5 * ((xs - 18.0) / 5.5) ** 2)
    s_norm = (bell - bell.min()) / (bell.max() - bell.min())
    k_curve = 32 + (192 - 32) * s_norm
    ax_bell.fill_between(xs, 32, k_curve, color="#10b981", alpha=0.22)
    ax_bell.plot(xs, k_curve, color="#047857", lw=2.2)
    ax_bell.axhline(32, color="#64748b", ls=":", lw=1.0)
    ax_bell.axhline(192, color="#dc2626", ls=":", lw=1.0)
    ax_bell.set_xlim(0, 35)
    ax_bell.set_ylim(10, 225)
    ax_bell.set_xticks([0, 18, 35])
    ax_bell.set_xticklabels(["浅层 B0", "中层核心 B18", "深层 B35"], fontsize=7.8)
    ax_bell.set_yticks([32, 192])
    ax_bell.set_yticklabels(["$k_{\\min}$=32", "$k_{\\max}$=192"], fontsize=7.8)
    ax_bell.set_title("各层保护维数 $k_\\ell$ 随 $O_{32}(\\ell)$ 连续变化", fontsize=8.3, color="#065f46", pad=3)
    ax_bell.spines["top"].set_visible(False)
    ax_bell.spines["right"].set_visible(False)
    ax_bell.tick_params(length=2)

    # Explanation text to the right of mini bell curve
    ax.text(
        0.292, 0.725,
        "公式（平滑映射，无硬截断）：\n"
        "$k_\\ell = k_{\\min} + (k_{\\max} - k_{\\min})\\cdot \\hat{s}_\\ell$",
        ha="left", va="center", fontsize=9.2, fontweight="bold", color="#065f46",
    )
    ax.text(
        0.292, 0.635,
        "• $k_{\\min}=32$（仅占 1.25%）：\n"
        "  浅/深层冲突低，几乎全放开\n"
        "• $k_{\\max}=192$（仅占 7.5%）：\n"
        "  中层冲突高，精准加宽保护，\n"
        "  仍释放 92.5% 正交维度给 SW！",
        ha="left", va="center", fontsize=8.6, color="#1e293b", linespacing=1.35,
    )

    # Down arrow Step 1 -> Step 2
    arrow(ax, 0.24, 0.555, 0.24, 0.515, color="#059669", lw=2.0)

    # Step 2 box: Calibration set -> V_{1:k_l}
    box(ax, 0.04, 0.265, 0.40, 0.245, fc="#eff6ff", ec="#2563eb", lw=1.6, radius=0.015, zorder=2)
    ax.text(0.055, 0.488, "第 2 步：用「英文校准集」提取每层线性输入的白化正交基 $V_{1:k_\\ell}$", ha="left", va="center", fontsize=10.5, fontweight="bold", color="#1e40af")
    ax.text(
        0.055, 0.375,
        "• 什么是校准集？只是一小撮（128 条）英文前向样本，用来观察“英文进来时，\n"
        "  每层线性矩阵 $W$（q/k/v、o、gate/up、down）的输入激活主要落在哪些方向”。\n"
        "• 对每层输入协方差做特征分解，截取前 $k_\\ell$ 个单位正交基向量 $V_{1:k_\\ell} \\in \\mathbb{R}^{D\\times k_\\ell}$。\n"
        "• 等权白化（关键！）：丢弃原始奇异值大小 $\\sigma_i$，给前 $k_\\ell$ 个方向全部赋权 1.0，\n"
        "  构造正交投影矩阵：$P_\\ell = I - V_{1:k_\\ell} V_{1:k_\\ell}^\\top$（彻底锁死前 $k_\\ell$ 维，放行其余全部维度）！",
        ha="left", va="center", fontsize=8.85, color="#1e293b", linespacing=1.42,
    )

    # =========================================================================
    # RIGHT COLUMN: Stage 3 (Training Loop: Geometric Projection Visualization)
    # =========================================================================
    box(ax, 0.49, 0.24, 0.49, 0.65, fc="#fffbeb", ec="#d97706", lw=1.6, radius=0.018, zorder=1)
    ax.text(0.735, 0.868, "【第 3 步：训练期零空间投影更新】0 层冻结 · 0 英文前向 · LoRA / FFT 统一公式", ha="center", va="center", fontsize=11.5, fontweight="bold", color="#92400e")

    # Connecting arrow from Step 2 -> Step 3
    arrow(ax, 0.445, 0.39, 0.495, 0.56, color="#2563eb", lw=2.4, rad=-0.12)
    ax.text(0.468, 0.515, "传给训练器\n每层 $P_\\ell$", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#1d4ed8",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#93c5fd", lw=1.0), zorder=10)

    # Geometric Vector Projection Diagram inside Step 3 (top-left of right panel)
    ax_geo = fig.add_axes([0.525, 0.525, 0.22, 0.29])
    ax_geo.set_xlim(-0.12, 1.15)
    ax_geo.set_ylim(-0.12, 1.15)
    ax_geo.set_aspect("equal")
    ax_geo.axis("off")

    # Shaded forbidden zone along x-axis (EN subspace) and safe zone along y-axis (orthogonal)
    ax_geo.fill_between([0, 1.05], -0.06, 0.06, color="#fecaca", alpha=0.75, zorder=1)
    ax_geo.fill_betweenx([0, 1.05], -0.06, 0.06, color="#bbf7d0", alpha=0.75, zorder=1)

    # Axes arrows
    ax_geo.annotate("", xy=(1.08, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="#dc2626", lw=2.2))
    ax_geo.annotate("", xy=(0, 1.08), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="#059669", lw=2.2))
    ax_geo.text(0.56, -0.11, "英文核心子空间 $V_{1:k_\\ell}$\n（前 1%–7.5% 维度 · 禁区）", ha="center", va="top", fontsize=8.2, fontweight="bold", color="#b91c1c")
    ax_geo.text(0.08, 1.09, "正交安全空间（剩余 92%–99% 维度 · SW 自由学）", ha="left", va="bottom", fontsize=8.2, fontweight="bold", color="#047857")

    # Raw AdamW update vector (diagonal)
    vx, vy = 0.78, 0.78
    ax_geo.annotate("", xy=(vx, vy), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="#64748b", lw=2.2, ls="--"))
    ax_geo.text(0.80, 0.80, "普通 AdamW 步长\n$\\Delta W_{\\mathrm{step}}$\n(踩进了英文禁区!)", ha="left", va="center", fontsize=8.2, color="#475569")

    # Orthogonal projection drop line
    ax_geo.plot([vx, 0], [vy, vy], color="#d97706", ls=":", lw=1.8)
    ax_geo.plot([vx, vx], [vy, 0], color="#dc2626", ls=":", lw=1.4, alpha=0.7)
    ax_geo.text(0.40, 0.83, "右乘 $P_\\ell$ 切掉英文分量", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#b45309")

    # Projected safe update vector (pure vertical!)
    ax_geo.annotate("", xy=(0, vy), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="#047857", lw=3.2))
    ax_geo.text(0.05, 0.44, "投影后安全步长\n$\\Delta W_{\\mathrm{step}}\\cdot P_\\ell$\n($\\Delta W\\cdot x_{\\mathrm{EN}}=0$!)", ha="left", va="center", fontsize=8.3, fontweight="bold", color="#065f46",
                bbox=dict(boxstyle="round,pad=0.2", fc="#ecfdf5", ec="#10b981", lw=0.9))

    # Right side of Step 3: Step-by-step training execution box
    box(ax, 0.765, 0.515, 0.195, 0.315, fc="white", ec="#f59e0b", lw=1.4, radius=0.012, zorder=2)
    ax.text(0.862, 0.805, "每步训练循环（极简）", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#92400e")
    ax.text(
        0.776, 0.655,
        "① 只喂目标语言 SW 批次\n"
        "   算普通 SFT 交叉熵 Loss\n"
        "   （0 英文前向 / 0 教师模型）\n\n"
        "② AdamW 正常算一步增量\n"
        "   $\\Delta W_{\\mathrm{step}} = W_{\\mathrm{new}} - W_t$\n\n"
        "③ 步后投影写回权重：\n"
        "   $W_{t+1} = W_t + \\Delta W_{\\mathrm{step}} P_\\ell$\n"
        "   （彻底免疫 AdamW 缩放漂移）",
        ha="left", va="center", fontsize=8.55, color="#1e293b", linespacing=1.32,
    )

    # Bottom sub-box inside Step 3: LoRA vs FFT unification
    box(ax, 0.51, 0.265, 0.45, 0.215, fc="white", ec="#d97706", lw=1.3, radius=0.012, zorder=2)
    ax.text(0.525, 0.458, "为什么对 LoRA 和全参 FFT 都能严丝合缝生效？", ha="left", va="center", fontsize=9.8, fontweight="bold", color="#92400e")
    ax.text(
        0.525, 0.355,
        "• 对 LoRA（$\\Delta W = B A$）：只要把初始随机 $A_0$ 先投影一次（$A_0 \\leftarrow A_0 P_\\ell$），并且每步把 $A$ 的增量右乘 $P_\\ell$，\n"
        "  那么整个训练全程都严格满足 $A_t V_{1:k_\\ell} = 0 \\Rightarrow \\Delta W_t x_{\\mathrm{EN}} = B_t(A_t x_{\\mathrm{EN}}) \\approx 0$！\n"
        "• 对全参 FFT（$W = W_0 + \\Delta W$）：每步直接把全参增量 $\\Delta W_{\\mathrm{step}}$ 右乘 $P_\\ell$，累计改动同样严格满足 $(W_T - W_0)V_{1:k_\\ell} = 0$！\n"
        "• 额外计算开销：每步仅需小矩阵乘，全 36 层总计 < 15 毫秒，不占额外显存！",
        ha="left", va="center", fontsize=8.55, color="#1e293b", linespacing=1.38,
    )

    # =========================================================================
    # BOTTOM STRIP: 3-Way Paradigm Comparison (LayRA vs AlphaEdit vs Ours)
    # =========================================================================
    cards = [
        (
            0.02, "#fef2f2", "#ef4444", "#991b1b",
            "旧范式：硬冻结中间层（LayRA / 旧版 PD-GeoBA）",
            "• 在「层粒度」上 0/1 一刀切，中层 2560 维 100% 焊死\n"
            "• 英文保得住，但掐死了中层 SW 推理（SW3 仅 148.5）\n"
            "• 还需额外训练期英文边界锚定 + 动态超参",
        ),
        (
            0.35, "#f1f5f9", "#64748b", "#334155",
            "经典零空间基线：AlphaEdit（Arm 1）",
            "• 0 层冻结，但 36 层同一套规则（无 $O_{32}$ 跨层引导）\n"
            "• 按原始方差软衰减 $\\sigma_i^2/(\\sigma_i^2+\\lambda)$，漏掉中等语义维\n"
            "• 实测：SW4 = 151.77，但 EN3 跌至 75.37（GSM 严格仅 55.7）",
        ),
        (
            0.68, "#ecfdf5", "#059669", "#065f46",
            "我们的新方法草案（Arm 2 · 零调参首版）",
            "• 0 冻层 + 0 训练期英文前向 + $O_{32}$ 动态白化锁前 1%–7.5% 维\n"
            "• 实测 SW4 = 152.41 / SW3 = 154.03（全项目 LoRA 历史第一！）\n"
            "• EN3 = 78.34（GSM8K 84.38、IFEval 79.30 均超 Base，下一步冲 HE+！）",
        ),
    ]
    for cx, fc, ec, tc, title, body in cards:
        box(ax, cx, 0.025, 0.30, 0.185, fc=fc, ec=ec, lw=1.5, radius=0.014, zorder=2)
        ax.text(cx + 0.012, 0.185, title, ha="left", va="center", fontsize=9.6, fontweight="bold", color=tc)
        ax.text(cx + 0.012, 0.095, body, ha="left", va="center", fontsize=8.45, color="#1e293b", linespacing=1.42)

    out_png = OUT_DIR / "fig_method_geons_draft_zh.png"
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_method_geons_draft_zh.pdf", bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(out_png, ARTIFACT_DIR / out_png.name)
    print("Saved method diagram:", out_png, "and", ARTIFACT_DIR / out_png.name)


if __name__ == "__main__":
    main()
