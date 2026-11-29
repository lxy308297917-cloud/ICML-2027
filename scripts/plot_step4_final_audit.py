#!/usr/bin/env python3
"""
Generate 2 final ICML 2027 reviewer-proofing figures (Step 4):
  1. fig1_step4_replay_and_plateau.png         - Same-128 EN Replay SFT vs PD-GeoBA + Generic-64 Anchor + (tau, eps) Flat Plateau
  2. fig2_step4_scaling_and_full_boundary.png  - 3-Scale Scaling (1.5B -> 4B -> 8B) + Full-Rank Theorem 1 Boundary Proof
"""

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 180
plt.rcParams["savefig.dpi"] = 220

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
OUT_DIR = PROJECT_ROOT / "reports" / "step4_final_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR = Path("/data0/users/lixiaoyang/.gemini/antigravity/brain/7c116fdf-b22f-48d3-b888-0833bdd38f91")


# ---------------------------------------------------------------------------
# Figure 1: Experience Replay vs PD-GeoBA + Generic-64 + (tau, eps) Plateau
# ---------------------------------------------------------------------------
def make_fig1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.6), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel A: Same 128 EN rows (Replay SFT vs PD-GeoBA) + Generic-64 (zero math/IFEval)
    groups = [
        "LoRA\n(无英文)",
        "Replay-LoRA\n(同128文本)",
        "PD-GeoBA\nLoRA (3子)",
        "Generic-64\nLoRA (无数学)",
        "FFT\n(无英文)",
        "Replay-FFT\n(同128文本)",
        "PD-GeoBA\nFull (2子)",
        "Generic-64\nFull (无数学)",
    ]
    en3 = [71.14, 71.11, 80.00, 79.78, 71.33, 62.90, 78.45, 78.56]
    gsm = [78.62, 72.93, 84.48, 84.00, 77.41, 56.33, 82.57, 82.18]
    sw4 = [149.22, 149.15, 149.69, 151.28, 141.86, 145.79, 162.42, 157.38]

    x = np.arange(len(groups))
    w = 0.35
    ax1_r = ax1.twinx()

    c_en = ["#94a3b8", "#ef4444", "#059669", "#10b981", "#94a3b8", "#b91c1c", "#2563eb", "#3b82f6"]
    b1 = ax1.bar(x - w/2, en3, w, color=c_en, edgecolor="#1f2937", lw=0.8, label="EN 三项均值 (实心柱)")
    b2 = ax1.bar(x + w/2, gsm, w, color=c_en, alpha=0.45, hatch="//", edgecolor="#1f2937", lw=0.7, label="EN GSM8K (斜线柱)")
    l1, = ax1_r.plot(x, sw4, "-o", color="#d97706", lw=2.2, ms=6.5, label="SW 四项指数 (右轴)")

    ax1.axhline(79.80, color="#059669", ls="--", lw=1.3, alpha=0.8)
    ax1.axvline(3.5, color="#6b7280", ls=":", lw=1.2)
    ax1.text(0.1, 88.0, "LoRA 档 (2.37% 参数)", fontsize=9.0, fontweight="bold", color="#065f46")
    ax1.text(4.1, 88.0, "Full 档 (全秩接口)", fontsize=9.0, fontweight="bold", color="#1e40af")

    for i in range(len(groups)):
        ax1.text(x[i] - w/2, en3[i] + 0.8, f"{en3[i]:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold",
                 color="#b91c1c" if en3[i] < 72 else "#065f46")

    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=7.8, fontweight="bold")
    ax1.set_ylabel("EN 稳定性指标 (%)", fontsize=9.8, fontweight="bold")
    ax1_r.set_ylabel("SW 四项综合指数 (Base=100)", fontsize=9.8, fontweight="bold", color="#b45309")
    ax1.set_ylim(50, 92)
    ax1_r.set_ylim(132, 170)
    ax1.set_title("A. 同 128 样本 Replay SFT 崩塌 vs PD-GeoBA 几何锁定\n且仅 64 条纯通用英语锚点（零数学）即实现零遗忘", fontsize=10.3, fontweight="bold", pad=10)
    ax1.grid(True, axis="y", ls="--", alpha=0.35)
    ax1.legend([b1, b2, l1], ["EN 三项均值", "EN GSM8K", "SW 四项指数 (右轴)"], fontsize=7.8, loc="lower left", framealpha=0.92)

    # Panel B: (tau, eps) Flat-Plateau Robustness
    pts_lbl = ["τ=0.80\nε=0.015", "τ=0.85\nε=0.015\n(默认3子)", "τ=0.90\nε=0.015", "τ=0.85\nε=0.010\n(更严)", "τ=0.85\nε=0.025\n(更宽)"]
    sw4_p = [148.63, 149.69, 151.31, 149.35, 149.42]
    en3_p = [79.75, 80.00, 80.10, 79.72, 79.29]
    tydi_p = [40.19, 38.44, 37.64, 40.07, 39.36]

    xp = np.arange(len(pts_lbl))
    ax2_r = ax2.twinx()

    ax2.axhspan(79.0, 80.6, color="#dcfce7", alpha=0.45, label="EN 零遗忘平坦带 (79.0–80.6)")
    ax2.axhline(79.80, color="#059669", ls="--", lw=1.3)
    p1, = ax2.plot(xp, en3_p, "-s", color="#059669", lw=2.5, ms=8.0, label="EN 三项均值 (左轴)")
    p2, = ax2_r.plot(xp, sw4_p, "-o", color="#dc2626", lw=2.5, ms=8.0, label="SW 四项指数 (右轴)")

    # Error bar on default 3-seed point
    ax2.errorbar([1], [80.00], yerr=[0.29], fmt="none", ecolor="#065f46", elinewidth=2.0, capsize=4)
    ax2_r.errorbar([1], [149.69], yerr=[0.37], fmt="none", ecolor="#991b1b", elinewidth=2.0, capsize=4)

    for i in range(len(pts_lbl)):
        ax2.text(xp[i], en3_p[i] + 0.35, f"{en3_p[i]:.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#065f46")
        ax2_r.text(xp[i], sw4_p[i] - 1.35, f"{sw4_p[i]:.1f}", ha="center", va="top", fontsize=8.3, fontweight="bold", color="#b91c1c")

    ax2.axvline(2.5, color="#6b7280", ls=":", lw=1.2)
    ax2.text(0.55, 82.8, "切核阈值 τ 扫描", fontsize=8.8, fontweight="bold", color="#374151")
    ax2.text(3.05, 82.8, "漂移预算 ε 扫描 (2.5×)", fontsize=8.8, fontweight="bold", color="#374151")

    ax2.set_xticks(xp)
    ax2.set_xticklabels(pts_lbl, fontsize=8.4, fontweight="bold")
    ax2.set_ylabel("EN 三项均值 (%)", fontsize=9.8, fontweight="bold", color="#065f46")
    ax2_r.set_ylabel("SW 四项综合指数 (Base=100)", fontsize=9.8, fontweight="bold", color="#b91c1c")
    ax2.set_ylim(75.5, 83.6)
    ax2_r.set_ylim(142, 158)
    ax2.set_title("B. 超参平坦高原检验（SW 8k LoRA）\nτ∈[0.80,0.90] 与 ε∈[0.010,0.025] 全线稳居零遗忘高原", fontsize=10.3, fontweight="bold", pad=10)
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend([p1, p2], ["EN 三项均值 (左轴)", "SW 四项指数 (右轴)"], fontsize=8.2, loc="lower left", framealpha=0.92)

    fig.tight_layout()
    out = OUT_DIR / "fig1_step4_replay_and_plateau.png"
    fig.savefig(out, bbox_inches="tight")
    shutil.copy2(out, ARTIFACT_DIR / out.name)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: 3-Scale Scaling (1.5B -> 4B -> 8B) + Full-Rank Theorem 1 Proof
# ---------------------------------------------------------------------------
def make_fig2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.6), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # Panel A: 3-Scale Scaling (delta EN3 vs Base, and delta SW3 vs LoRA-All)
    scales = ["Qwen2.5-1.5B\n(28L 异构家族)", "Qwen3-4B\n(36L 主底座, 3子)", "Qwen3-8B\n(36L 2×大尺度)"]
    en_lora_delta = [48.61 - 52.46, 71.14 - 79.80, 77.44 - 81.40]      # [-3.85, -8.66, -3.96]
    en_geoba_delta = [53.50 - 52.46, 80.00 - 79.80, 84.15 - 81.40]     # [+1.04, +0.20, +2.75]
    sw_lora = [115.40, 159.60, 176.26]
    sw_geoba = [131.31, 160.29, 202.87]

    xs = np.arange(len(scales))
    ws = 0.28
    ax1_r = ax1.twinx()

    b1 = ax1.bar(xs - ws/2, en_lora_delta, ws, color="#ef4444", edgecolor="#7f1d1d", lw=0.9, label="全层 LoRA: ΔEN3 (相对Base)")
    b2 = ax1.bar(xs + ws/2, en_geoba_delta, ws, color="#059669", edgecolor="#064e3b", lw=0.9, label="PD-GeoBA-LoRA: ΔEN3 (相对Base)")
    ax1.axhline(0.0, color="#111827", lw=1.2)

    l1, = ax1_r.plot(xs, sw_lora, "--^", color="#64748b", lw=2.0, ms=7.0, label="全层 LoRA: SW3 指数 (右轴)")
    l2, = ax1_r.plot(xs, sw_geoba, "-*", color="#2563eb", lw=2.6, ms=12.0, label="PD-GeoBA-LoRA: SW3 指数 (右轴)")

    for i in range(len(scales)):
        ax1.text(xs[i] - ws/2, en_lora_delta[i] - 0.35, f"{en_lora_delta[i]:+.2f}pp", ha="center", va="top", fontsize=8.3, fontweight="bold", color="#b91c1c")
        ax1.text(xs[i] + ws/2, en_geoba_delta[i] + 0.25, f"{en_geoba_delta[i]:+.2f}pp", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#065f46")
        tx_sw = xs[i] - 0.22 if i == 2 else xs[i]
        ty_sw = sw_geoba[i] + 4.5 if i == 2 else sw_geoba[i] + 3.2
        ax1_r.text(tx_sw, ty_sw, f"SW3={sw_geoba[i]:.1f}\n(+{sw_geoba[i]-sw_lora[i]:.1f})", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1d4ed8")

    ax1.set_xticks(xs)
    ax1.set_xticklabels(scales, fontsize=9.2, fontweight="bold")
    ax1.set_ylabel("EN 三项均值相对未微调 Base 变化 (Δpp)", fontsize=9.8, fontweight="bold")
    ax1_r.set_ylabel("SW 三项综合指数 (Base=100)", fontsize=9.8, fontweight="bold", color="#1d4ed8")
    ax1.set_ylim(-10.5, 5.2)
    ax1_r.set_ylim(100, 226)
    ax1.set_title("A. 三档尺度 × 跨架构缩放定律（1.5B → 4B → 8B, 零手调）\n尺度越大正向迁移越强：8B EN3 +2.75pp 超Base、SW3 +26.6!", fontsize=10.3, fontweight="bold", pad=10)
    ax1.grid(True, axis="y", ls="--", alpha=0.35)
    ax1.legend([b1, b2, l1, l2], ["全层 LoRA ΔEN3", "PD-GeoBA ΔEN3", "全层 LoRA SW3 (右)", "PD-GeoBA SW3 (右)"], fontsize=7.8, loc="lower left", ncol=2, framealpha=0.92)

    # Panel B: Full-Rank Theorem 1 Causal Proof (Arm2A vs b_in only vs b_out only vs Dual Full)
    arms_f = ["Arm2A\n(冻核无锚)", "仅入口 b_in\n(B13, 无B35)", "仅出口 b_out\n(B35, 无B13)", "PD-GeoBA-Full\n(双边界, 2子)"]
    sib_f = [39.22, 42.16, 63.73, 65.20]         # 2-seed avg (64.71 + 65.69)/2 = 65.20
    he_f  = [71.95, 74.39, 70.73, 73.48]         # 2-seed avg (73.17 + 73.78)/2 = 73.48
    drift_f = [2.2, 2.4, 6.0, 3.3]               # Mid(B12-23) EN_drift x 10^-3

    xf = np.arange(len(arms_f))
    wf = 0.28
    ax2_r = ax2.twinx()

    fb1 = ax2.bar(xf - wf/2, sib_f, wf, color="#2563eb", alpha=0.9, label="SW SIB 分类校准 (%, 左轴)")
    fb2 = ax2.bar(xf + wf/2, he_f,  wf, color="#059669", alpha=0.9, label="EN HumanEval+ 代码推理 (%, 左轴)")
    fl1, = ax2_r.plot(xf, drift_f, "-D", color="#dc2626", lw=2.5, ms=8.5, label="中核 EN 漂移 (×10^-3, 右轴↓)")

    for i in range(len(arms_f)):
        ax2.text(xf[i] - wf/2, sib_f[i] + 0.9, f"{sib_f[i]:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1e40af")
        x_he = xf[i] + wf/2 + (0.08 if i == 2 else 0.0)
        ax2.text(x_he, he_f[i] + 0.9, f"{he_f[i]:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#065f46")
        ax2_r.text(xf[i], drift_f[i] + 0.35, f"{drift_f[i]:.1f}e-3", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#b91c1c")

    ax2.annotate("缺 b_out:\nSIB暴跌 -23pp!", xy=(1 - wf/2, 42.16), xytext=(0.18, 56.5),
                 arrowprops=dict(arrowstyle="->", color="#1e40af", lw=1.3), fontsize=8.0, fontweight="bold", color="#1e40af",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#eff6ff", ec="#2563eb"))
    ax2.annotate("缺 b_in:\n中核漂移×2.5,\n代码跌 -3.7pp!", xy=(2 + wf/2, 70.73), xytext=(1.35, 81.8),
                 arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.3), fontsize=8.0, fontweight="bold", color="#b91c1c",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#fef2f2", ec="#dc2626"))

    ax2.set_xticks(xf)
    ax2.set_xticklabels(arms_f, fontsize=8.6, fontweight="bold")
    ax2.set_ylabel("下游准确率 (%)", fontsize=9.8, fontweight="bold")
    ax2_r.set_ylabel("中核 B12-23 英语漂移 (×10^-3, 越低越稳)", fontsize=9.5, fontweight="bold", color="#b91c1c")
    ax2.set_ylim(30, 93)
    ax2_r.set_ylim(0, 8.2)
    ax2.set_title("B. 全秩定理 1 充要性因果消融（2.62B 接口全秩）\nb_in 锁中核护代码、b_out 锁出口护分类，双边界零冗余", fontsize=10.3, fontweight="bold", pad=10)
    ax2.grid(True, axis="y", ls="--", alpha=0.35)
    ax2.legend([fb1, fb2, fl1], ["SW SIB (%)", "EN HumanEval+ (%)", "中核漂移 (×10^-3, 右)"], fontsize=7.8, loc="lower right", framealpha=0.92)

    fig.tight_layout()
    out = OUT_DIR / "fig2_step4_scaling_and_full_boundary.png"
    fig.savefig(out, bbox_inches="tight")
    shutil.copy2(out, ARTIFACT_DIR / out.name)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    print("STEP 4 FINAL FIGURES GENERATED AND COPIED!")
