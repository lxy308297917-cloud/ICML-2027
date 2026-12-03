#!/usr/bin/env python3
"""
Generate a 4-panel Chinese diagnostic panorama figure auditing the current health,
Pareto frontier, metric breakdown, and missing/broken baselines of the main experiments.
"""
from pathlib import Path
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.font_manager import FontProperties
import numpy as np

FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
fp = FontProperties(fname=FONT_PATH)
fp_bold = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")

plt.rcParams["axes.unicode_minus"] = False

OUT_REPO = Path("/data0/users/lixiaoyang/multilingual-cl-icml27/reports/step9_spectral_audit/fig_main_exp_health_audit_zh.png")
OUT_ART = Path("/data0/users/lixiaoyang/.gemini/antigravity/brain/e6c923a6-d875-44ff-8376-cd5d5f3cb0a5/fig_main_exp_health_audit_zh.png")
OUT_REPO.parent.mkdir(parents=True, exist_ok=True)


def set_zh(ax, title=None, xlabel=None, ylabel=None, title_size=12.5):
    if title:
        ax.set_title(title, fontproperties=fp_bold, fontsize=title_size, pad=10, color="#1a2634")
    if xlabel:
        ax.set_xlabel(xlabel, fontproperties=fp, fontsize=10.5, color="#2c3e50")
    if ylabel:
        ax.set_ylabel(ylabel, fontproperties=fp, fontsize=10.5, color="#2c3e50")
    ax.tick_params(labelsize=9.5)


def main():
    fig = plt.figure(figsize=(20.5, 14.8), dpi=220, facecolor="#ffffff")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.0, 1.0],
                          hspace=0.34, wspace=0.20, left=0.055, right=0.978, top=0.912, bottom=0.068)

    fig.suptitle(
        "当前主实验全景“体检图”：真实 Pareto 战局、失效基线定位与待补漏洞清单（Qwen3-4B SW 8k 为主）",
        fontproperties=fp_bold, fontsize=16.5, y=0.968, color="#102030"
    )
    fig.text(
        0.5, 0.936,
        "注：横轴采用三大样本 SW 综合分 SW3（不含仅 204 题的高噪声 SIB-200，仅计 Belebele 900 + G-MMLU 14042 + XNLI 5010），纵轴为锁定英语三项均值 EN3",
        ha="center", fontproperties=fp, fontsize=10.4, color="#556677"
    )

    # =========================================================================
    # Panel A: LoRA Group Pareto (SW3 vs EN3)
    # =========================================================================
    axA = fig.add_subplot(gs[0, 0])
    axA.set_facecolor("#fafbfd")
    axA.grid(True, linestyle="--", alpha=0.35, color="#99aabb")

    # Danger zone below standard LoRA EN3 = 71.15
    axA.axhspan(68.0, 71.15, color="#fdecea", alpha=0.55, zorder=0)
    axA.axhline(71.15, color="#c0392b", linestyle=":", linewidth=1.2, alpha=0.8)
    axA.text(136.4, 68.55, "警戒区：EN3 低于普通 LoRA (71.15)", fontproperties=fp, fontsize=8.8, color="#a93226")

    # Base EN3 line
    axA.axhline(79.80, color="#4a5568", linestyle="--", linewidth=1.3, alpha=0.8)
    axA.text(136.4, 80.06, "Qwen3-4B Base 英语基线 (79.80)", fontproperties=fp, fontsize=8.8, color="#4a5568")

    # V2 target zone
    rect_v2_a = patches.FancyBboxPatch((153.2, 79.45), 4.7, 2.35, boxstyle="round,pad=0.2",
                                       linewidth=1.6, edgecolor="#1e8449", facecolor="#d4efdf", alpha=0.45, linestyle="--", zorder=1)
    axA.add_patch(rect_v2_a)
    axA.text(155.55, 81.10, "Method V2 目标区\n(补齐代码校准拉回 HE+)", ha="center", va="center",
             fontproperties=fp_bold, fontsize=8.5, color="#145a32")

    lora_pts = [
        # (x, y, label, color, marker, size, xytext_x, xytext_y, ha)
        (151.41, 71.15, "普通 LoRA\n(151.4, 71.2)", "#5d6d7e", "o", 75, 151.2, 69.5, "center"),
        (151.60, 73.02, "LoRA r=46\n(151.6, 73.0)", "#7f8c8d", "o", 65, 152.3, 72.35, "left"),
        (150.35, 73.58, "L2-SP\n(150.4, 73.6)", "#2980b9", "o", 75, 149.4, 73.85, "right"),
        (153.98, 75.37, "AlphaEdit 统一岭\n(154.0, 75.4)", "#1f618d", "D", 80, 154.7, 75.15, "left"),
        (148.46, 71.11, "旧 Replay-128\n(过拟合)", "#c0392b", "X", 95, 147.6, 70.15, "right"),
        (155.75, 71.85, "新 Replay-800\n(2023 Alpaca 毒化!)", "#d35400", "^", 105, 155.8, 73.0, "center"),
        (139.45, 75.11, "旧 LwF-KL\n(非对称 Bug)", "#c0392b", "X", 95, 139.45, 73.65, "center"),
        (149.56, 80.66, "新 LwF-KL (EN 蒸馏)\n(149.6, 80.7) 强基线但需 EN 前向", "#8e44ad", "P", 130, 149.1, 81.85, "right"),
        (148.29, 80.00, "旧 PD-GeoBA-LoRA\n(冻中层, 148.3, 80.0)", "#7d6608", "s", 95, 147.7, 77.65, "center"),
        (154.01, 78.34, "我们 V1 Arm 2\n(O32 零空间, 0 英文前向)\n(154.0, 78.3)", "#1e8449", "*", 250, 153.2, 77.05, "right"),
    ]
    for x, y, lbl, col, mk, sz, tx, ty, ha in lora_pts:
        axA.scatter(x, y, c=col, marker=mk, s=sz, edgecolors="#111111", linewidths=0.7, zorder=4)
        axA.annotate(lbl, xy=(x, y), xytext=(tx, ty), ha=ha, va="center",
                     fontproperties=fp_bold if col in ("#1e8449", "#8e44ad") else fp,
                     fontsize=8.2, color=col,
                     arrowprops=dict(arrowstyle="-", color=col, lw=0.75, alpha=0.65),
                     zorder=5)

    # Arrow showing LwF bugfix jump
    axA.annotate("", xy=(149.15, 80.45), xytext=(139.85, 75.35),
                 arrowprops=dict(arrowstyle="->", color="#8e44ad", lw=2.0, ls="--", connectionstyle="arc3,rad=-0.16"), zorder=3)
    axA.text(142.4, 78.65, "修好对称 KL Bug\n+10.1 SW3 / +5.6 EN3", fontproperties=fp_bold, fontsize=8.2, color="#6c3483", ha="center",
             bbox=dict(boxstyle="round,pad=0.2", fc="#f5eef8", ec="#af7ac5", lw=0.7))

    # Arrow from Arm 2 V1 to V2 target
    axA.annotate("", xy=(154.7, 80.25), xytext=(154.1, 78.68),
                 arrowprops=dict(arrowstyle="->", color="#1e8449", lw=2.2, ls=":"), zorder=3)

    axA.set_xlim(136.0, 159.2)
    axA.set_ylim(68.0, 82.9)
    set_zh(axA, "A. LoRA 组真实战局：修好 LwF-KL 后与旧法平手，V1 胜在 SW 与 0 英文前向",
           "斯瓦希里语大样本综合分 SW3（不含 SIB，越高越强）", "英语三项保留均值 EN3（越高越不遗忘）")

    # =========================================================================
    # Panel B: FFT & Sparse Group Pareto (SW3 vs EN3)
    # =========================================================================
    axB = fig.add_subplot(gs[0, 1])
    axB.set_facecolor("#fafbfd")
    axB.grid(True, linestyle="--", alpha=0.35, color="#99aabb")

    # Danger zone below FFT EN3 = 71.33
    axB.axhspan(54.0, 71.33, color="#fdecea", alpha=0.6, zorder=0)
    axB.axhline(71.33, color="#c0392b", linestyle=":", linewidth=1.3, alpha=0.85)
    axB.text(101.2, 55.25, "警戒区：EN3 反不如普通 FFT (71.33) —— 你的红框痛点！4 个全参经典基线全陷在这里",
             fontproperties=fp_bold, fontsize=8.7, color="#a93226")

    axB.axhline(79.80, color="#4a5568", linestyle="--", linewidth=1.3, alpha=0.8)
    axB.text(101.2, 80.28, "Qwen3-4B Base 英语基线 (79.80)", fontproperties=fp, fontsize=8.8, color="#4a5568")

    # V2 FFT target zone
    rect_v2_b = patches.FancyBboxPatch((158.2, 78.7), 13.8, 3.3, boxstyle="round,pad=0.25",
                                       linewidth=1.6, edgecolor="#1e8449", facecolor="#d4efdf", alpha=0.48, linestyle="--", zorder=1)
    axB.add_patch(rect_v2_b)
    axB.text(165.1, 80.85, "FFT V2 目标区\n(自适应能量比修好 down_proj)", ha="center", va="center",
             fontproperties=fp_bold, fontsize=8.2, color="#145a32")

    fft_pts = [
        # (x, y, label, color, marker, size, tx, ty, ha)
        (104.97, 79.00, "LinguaMap-Late4\n(SW 欠适配)", "#5d6d7e", "o", 70, 108.5, 76.6, "left"),
        (139.00, 78.77, "SSU (16.7%)", "#5499c7", "o", 65, 134.8, 77.2, "right"),
        (142.40, 79.46, "Edge-6L (16.7%)", "#2e86c1", "o", 65, 144.0, 81.25, "center"),
        (145.70, 76.42, "Spread-6L", "#5499c7", "o", 60, 141.5, 75.0, "right"),
        (148.50, 74.44, "HFT (16.7%)", "#5499c7", "o", 60, 145.0, 72.7, "right"),
        (160.30, 71.33, "普通 FFT\n(160.3, 71.3)", "#2c3e50", "o", 90, 155.8, 72.5, "right"),
        (160.70, 70.54, "MoFO (16.7%)\n(160.7, 70.5)", "#7f8c8d", "D", 75, 164.8, 71.4, "left"),
        (159.41, 62.90, "旧 Replay-128 FFT\n(15.6 ep 过拟合)", "#c0392b", "X", 95, 155.5, 62.9, "right"),
        (165.21, 69.05, "新 Replay-800 FFT\n(Alpaca 弱答案毒化!)", "#d35400", "^", 105, 163.5, 66.2, "center"),
        (160.68, 56.93, "旧 LwF-KL FFT\n(非对称 Bug)", "#c0392b", "X", 95, 156.5, 58.1, "right"),
        (138.36, 66.26, "新 LwF-KL FFT\n(w=0.25 梯度震荡!)", "#d35400", "^", 105, 136.5, 63.7, "center"),
        (162.50, 78.44, "旧 PD-GeoBA-Full\n(冻中层, 撞车 LayRA)", "#7d6608", "s", 95, 155.2, 77.6, "right"),
        (160.15, 74.30, "我们 V1 Arm 4 FFT\n(0 冻结, down_proj 欠保)", "#1e8449", "*", 250, 163.2, 74.8, "left"),
    ]
    for x, y, lbl, col, mk, sz, tx, ty, ha in fft_pts:
        axB.scatter(x, y, c=col, marker=mk, s=sz, edgecolors="#111111", linewidths=0.7, zorder=4)
        axB.annotate(lbl, xy=(x, y), xytext=(tx, ty), ha=ha, va="center",
                     fontproperties=fp_bold if col in ("#1e8449", "#c0392b", "#d35400") else fp,
                     fontsize=8.1, color=col,
                     arrowprops=dict(arrowstyle="-", color=col, lw=0.75, alpha=0.65),
                     zorder=5)

    axB.annotate("", xy=(161.2, 79.1), xytext=(160.2, 74.9),
                 arrowprops=dict(arrowstyle="->", color="#1e8449", lw=2.2, ls=":"), zorder=3)

    axB.set_xlim(100.0, 177.5)
    axB.set_ylim(54.0, 83.2)
    set_zh(axB, "B. FFT 全参 & 稀疏组战局：4 个全参经典基线全在警戒区，V1 需靠 V2 拉升 EN3",
           "斯瓦希里语大样本综合分 SW3（不含 SIB，越高越强）", "英语三项保留均值 EN3（越高越不遗忘）")

    # =========================================================================
    # Panel C: Head-to-Head Metric Breakdown (LoRA Core Showdown)
    # =========================================================================
    axC = fig.add_subplot(gs[1, 0])
    axC.set_facecolor("#fafbfd")
    axC.grid(True, axis="y", linestyle="--", alpha=0.35, color="#99aabb")

    metrics = ["Bel\n(SW)", "G-MMLU\n(SW)", "XNLI\n(SW)", "SIB\n(204题)", "TyDi\n(SW)",
               "GSM\n(flex)", "GSM\n(strict)", "IFEval\n(EN)", "HE+\n(代码)"]
    lwf_v =      [50.22, 39.25, 48.90, 58.33, 32.00, 83.78, 56.63, 78.93, 79.27]
    geoba_v =    [50.11, 39.37, 47.66, 61.76, 38.81, 85.06, 70.13, 79.30, 76.83]
    arm2_v =     [52.00, 39.80, 50.64, 59.31, 35.09, 84.38, 75.97, 79.30, 71.34]
    base_exact = [27.33, 33.38, 33.19, 40.20, 20.87, 84.08, np.nan, 79.11, 76.22]

    x_idx = np.arange(len(metrics))
    w = 0.25
    b1 = axC.bar(x_idx - w, lwf_v, width=w, color="#8e44ad", alpha=0.88, label="新 LwF-KL (EN 蒸馏, 需 800 条 EN 前向)", edgecolor="#333", lw=0.5)
    b2 = axC.bar(x_idx, geoba_v, width=w, color="#d4ac0d", alpha=0.88, label="旧 PD-GeoBA-LoRA (冻中层 + EN 锚定)", edgecolor="#333", lw=0.5)
    b3 = axC.bar(x_idx + w, arm2_v, width=w, color="#1e8449", alpha=0.92, label="我们 V1 Arm 2 (0 冻结, 0 训练期 EN 前向)", edgecolor="#333", lw=0.5)

    for i, bv in enumerate(base_exact):
        if not np.isnan(bv):
            axC.plot([i - 1.45*w, i + 1.45*w], [bv, bv], color="#1a2634", lw=2.3, zorder=5)
    axC.plot([], [], color="#1a2634", lw=2.3, label="Qwen3-4B Base 基准线")

    axC.axvline(4.5, color="#556677", linestyle="--", lw=1.2, alpha=0.7)
    axC.text(2.0, 102.5, "← 目标语 Swahili（越高越强）", ha="center", fontproperties=fp_bold, fontsize=9.2, color="#2c3e50")
    axC.text(6.8, 102.5, "英语能力保留（越近/超黑线越好）→", ha="center", fontproperties=fp_bold, fontsize=9.2, color="#2c3e50")

    axC.annotate("Arm 2 碾压 +19.3!\n(格式 + 推理双保)", xy=(6 + w, 77.2), xytext=(6.05, 92.5),
                 ha="center", fontproperties=fp_bold, fontsize=8.3, color="#145a32",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#d4efdf", ec="#1e8449", lw=0.9),
                 arrowprops=dict(arrowstyle="->", color="#1e8449", lw=1.3))
    axC.annotate("V1 唯一病灶 -7.9!\n(校准集 0 代码样本)", xy=(8 + w, 72.5), xytext=(7.95, 92.5),
                 ha="center", fontproperties=fp_bold, fontsize=8.3, color="#922b21",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#fadbd8", ec="#c0392b", lw=0.9),
                 arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.3))

    for bars in (b1, b3):
        for bar in bars:
            h = bar.get_height()
            axC.text(bar.get_x() + bar.get_width()/2, h + 0.9, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0, color="#222")

    axC.set_xticks(x_idx)
    axC.set_xticklabels(metrics, fontproperties=fp, fontsize=9.0)
    axC.set_ylim(0, 109)
    axC.legend(loc="upper left", bbox_to_anchor=(0.005, 0.92), prop=fp, fontsize=8.2, frameon=True, facecolor="#ffffff", framealpha=0.94)
    set_zh(axC, "C. 核心对决分项透视：新 LwF-KL 与 Arm 2 并非全面平手，而是优势互补、病灶清晰",
           None, "得分（% / 100）")

    # =========================================================================
    # Panel D: Experiment Suite Health Audit Matrix (100% Noto-native glyphs!)
    # =========================================================================
    axD = fig.add_subplot(gs[1, 1])
    rows = ["Qwen3-4B\n(LoRA)", "Qwen3-4B\n(FFT 全参)", "Qwen3-8B\n(LoRA)", "Llama-3.1-8B\n(LoRA)"]
    cols = ["Vanilla\n基线", "L2-SP", "EWC\n(Fisher)", "Self-\nReplay", "LwF 原版\n(SW无旧数)",
            "LwF 蒸馏\n(EN-Distill)", "LayRA\n冻中层", "O-LoRA\n正交", "零空间\n消融", "Ours\nV2"]

    status = np.array([
        [2, 2, 0, 1, 0, 2, 0, 0, 1, 1],
        [2, 0, 0, 1, 0, 1, 0, 0, 0, 1],
        [1, 0, 0, 0, 0, 1, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ])
    cell_txt = [
        ["● 正常\n71.2", "● 正常\n73.6", "× 缺失\n未测", "▲ 毒化\nAlpaca", "× 缺失\n未测", "● 已修\n80.7", "× 缺失\n未测", "× 缺失\n未测", "▲ 缺均分\n/反转", "▲ V1缺代码\n待跑V2"],
        ["● 正常\n71.3", "× 缺失\n未测", "× 缺失\n未测", "▲ 毒化\n69.1", "× 缺失\n未测", "▲ 震荡\n66.3", "× 缺失\n未测", "× 缺失\n未测", "× 缺失\n未测", "▲ V1欠保\n待跑V2"],
        ["▲ 缺GML\n77.4", "× 缺失\n未测", "× 缺失\n未测", "× 缺失\n未测", "× 缺失\n未测", "▲ 旧代码\n需重跑", "× 缺失\n未测", "× 缺失\n未测", "× 缺失\n未测", "× 未跑\nV2"],
        ["▲ 缺GML\n69.7", "× 缺失\n未测", "× 缺失\n未测", "× 缺失\n未测", "× 缺失\n未测", "× 旧Bug\n64.6!", "× 缺失\n未测", "× 缺失\n未测", "× 缺失\n未测", "× 未跑\nV2"],
    ]

    cmap_colors = {0: "#fadbd8", 1: "#fcf3cf", 2: "#d4efdf"}
    edge_colors = {0: "#e6b0aa", 1: "#f7dc6f", 2: "#a9dfbf"}
    txt_colors  = {0: "#922b21", 1: "#7d6608", 2: "#145a32"}

    n_r, n_c = status.shape
    for r in range(n_r):
        for c in range(n_c):
            st = status[r, c]
            rect = patches.Rectangle((c, n_r - 1 - r), 1, 1, facecolor=cmap_colors[st],
                                     edgecolor=edge_colors[st], linewidth=1.3)
            axD.add_patch(rect)
            axD.text(c + 0.5, n_r - 1 - r + 0.5, cell_txt[r][c], ha="center", va="center",
                     fontproperties=fp_bold if st != 0 else fp, fontsize=7.6, color=txt_colors[st])

    p1_box = patches.Rectangle((0.02, 2.02), n_c - 0.04, 1.96, fill=False, edgecolor="#1b4f72", lw=2.3, ls="--", zorder=5)
    axD.add_patch(p1_box)
    axD.text(n_c - 0.08, 4.08, "第一波最优先清零区（先在 Qwen3-4B 把方法 V2 + 强基线 + 消融全部变绿！）",
             ha="right", va="bottom", fontproperties=fp_bold, fontsize=8.4, color="#1b4f72")

    axD.set_xlim(0, n_c)
    axD.set_ylim(0, n_r + 0.38)
    axD.set_xticks(np.arange(n_c) + 0.5)
    axD.set_xticklabels(cols, fontproperties=fp_bold, fontsize=8.1)
    axD.set_yticks(np.arange(n_r) + 0.5)
    axD.set_yticklabels(rows[::-1], fontproperties=fp_bold, fontsize=9.0)
    axD.tick_params(length=0)
    for sp in axD.spines.values():
        sp.set_visible(False)

    axD.text(0.0, -0.58, "图例：  [绿 ●] 干净可上主表    [黄 ▲] 有瑕疵 / 数据毒化 / 需补全    [红 ×] 缺失或旧 Bug 不可用",
             fontproperties=fp_bold, fontsize=8.8, color="#2c3e50")
    set_zh(axD, "D. 全仓库主实验健康度体检矩阵（一眼看清所有红/黄待补项）", None, None)

    fig.savefig(OUT_REPO, dpi=220)
    shutil.copy2(OUT_REPO, OUT_ART)
    print(f"Saved: {OUT_REPO}\nCopied: {OUT_ART}")


if __name__ == "__main__":
    main()
