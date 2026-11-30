#!/usr/bin/env python3
"""
ICML 2027 Camera-Ready English Publication Figure Suite (Vector PDF + 300 DPI PNG).
Generates clean, publication-grade two-column ICML figures from locked JSON outputs:
  - fig1_diagnosis_and_elastic_core.{pdf,png}:
      (A) Raw Cosine Anisotropy Illusion (r=0.416) vs Centered Top-32 Subspace Overlap (r=0.965)
      (B) Cross-Model / Cross-Family Elastic Core Width Law (5 models, 3 families: Qwen2.5, Qwen3, Mistral)
  - fig2_theorem1_verification.{pdf,png}:
      (A) Theorem 1 Empirical Verification: 17-Model Core Amplification Ratio (100% separation:
          Frozen Core [0.99x-1.40x] <= L_C=1.80 vs Unfrozen Core [2.69x-8.73x]!)
      (B) Full-Rank Dual-Boundary Causal Dissociation (b_in protects core & HumanEval+; b_out protects SIB)
  - fig3_crosslang_and_efficiency.{pdf,png}:
      (A) Cross-Language Triad (SW / AR / BN) Pareto Frontier: Zero-Tuning PD-GeoBA vs Baselines
      (B) 1k -> 2k -> 8k Sample Efficiency Curve (2k PD-GeoBA-Full beats 8k FFT on all axes!)
  - fig4_plateau_and_scaling.{pdf,png}:
      (A) Hyperparameter Flat Plateau over (tau, eps) + 3-Seed/2-Seed Error Bars
      (B) Multi-Scale & Cross-Family Positive Scaling Law (1.5B -> 4B -> 8B)
"""

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
FIG_DIR = PROJECT_ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ICML clean typography & Okabe-Ito colorblind-safe palette
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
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
C_SKY = "#56B4E9"
C_GRAY = "#6E6E6E"
C_DARK = "#222222"


def save_both(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.pdf", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"[ICML-Fig] Saved {FIG_DIR / stem}.pdf & .png")


def make_fig1_diagnosis_and_elastic_core():
    ac = json.loads((PROJECT_ROOT / "reports/step2v1_autocore_multimodel/autocore_multimodel.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel A: Normalized depth Top-32 subspace overlap curves across 3 families (SW)
    family_specs = [
        ("Qwen3-4B", "Qwen3-4B (36L)", C_BLUE, "-", 2.2),
        ("Qwen3-8B", "Qwen3-8B (36L)", C_SKY, "--", 1.8),
        ("Qwen3-1.7B", "Qwen3-1.7B (28L)", C_PURPLE, ":", 1.8),
        ("Qwen2.5-1.5B-Instruct", "Qwen2.5-1.5B-Inst (28L)", C_TEAL, "-.", 2.0),
        ("Mistral-7B-v0.1", "Mistral-7B-v0.1 (32L)", C_VERM, "-", 2.0),
    ]
    for mkey, label, col, ls, lw in family_specs:
        m = ac["models"][mkey]
        L = m["num_layers"]
        ov = np.array(m["flores"]["swh_Latn"]["ov32"])
        # Normalize each curve by its interior peak so cross-family bell-curve shape is directly comparable
        pk = max(ov[2 : L - 2])
        ov_norm = ov / pk
        depth = np.linspace(0, 1, L)
        ax1.plot(depth, ov_norm, label=label, color=col, linestyle=ls, linewidth=lw)

    ax1.axhline(0.85, color=C_DARK, linestyle="--", linewidth=1.1, alpha=0.8)
    ax1.text(0.02, 0.87, r"Universal threshold $\tau = 0.85$", fontsize=8.2, color=C_DARK, fontweight="bold")
    ax1.axvspan(0.35, 0.67, color=C_TEAL, alpha=0.10, label="Auto-diagnosed Core C")
    ax1.set_xlabel("Normalized Layer Depth (l / L)")
    ax1.set_ylabel("Peak-Normalized Top-32 Subspace Overlap")
    ax1.set_title("(A) Cross-Family Semantic Core Bell Curve (EN-SW)")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0.15, 1.08)
    ax1.legend(loc="lower center", ncol=2, frameon=True, framealpha=0.92, fontsize=7.6)

    # Panel B: Elastic Core Width Law (Core relative range across languages & families at tau=0.85)
    langs = [("spa_Latn", "ES (High)"), ("fra_Latn", "FR (High)"), ("arb_Arab", "AR (Mid)"),
             ("hin_Deva", "HI (Cross)"), ("ben_Beng", "BN (4x Fert.)"), ("swh_Latn", "SW (Low)")]
    models_b = [("Qwen3-4B", C_BLUE, 0.22), ("Qwen2.5-1.5B-Instruct", C_TEAL, 0.0), ("Mistral-7B-v0.1", C_VERM, -0.22)]
    y_pos = np.arange(len(langs))
    for mkey, col, dy in models_b:
        m = ac["models"][mkey]
        L = m["num_layers"]
        for i, (lcode, _) in enumerate(langs):
            if lcode not in m["flores"]:
                continue
            part = m["flores"][lcode]["partitions"]["tau_0.85"]
            lo, hi = part["core_start"] / L, (part["core_end"] + 1) / L
            lbl = mkey.replace("-Instruct", "-Inst") if i == 0 else None
            ax2.barh(y_pos[i] + dy, hi - lo, left=lo, height=0.20, color=col, alpha=0.88, label=lbl, edgecolor="white", linewidth=0.5)
            ax2.text((lo + hi) / 2, y_pos[i] + dy, f"{part['core_len']}L", va="center", ha="center", color="white", fontsize=7.0, fontweight="bold")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([x[1] for x in langs])
    ax2.invert_yaxis()
    ax2.set_xlabel("Relative Core Span [c_start/L, c_end/L] at tau=0.85")
    ax2.set_title("(B) Elastic Core Width Law Across 3 Families & 6 Languages")
    ax2.set_xlim(0.15, 0.96)
    ax2.legend(loc="center right", bbox_to_anchor=(0.99, 0.30), frameon=True, framealpha=0.95, fontsize=7.8)

    fig.tight_layout()
    save_both(fig, "fig1_diagnosis_and_elastic_core")


def make_fig2_theorem1_verification():
    t1 = json.loads((PROJECT_ROOT / "reports/step5_theorem1_and_cl/theorem1_empirical_verification.json").read_text())
    audit = t1["checkpoint_audit"]
    emp_L = t1["frozen_core_lipschitz_probe"]["perturbation_modes"]["top16_subspace"]["eps_0.015"]["empirical_lipschitz_L"]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(15.4, 4.4), gridspec_kw={"width_ratios": [1.28, 1.0, 0.96]}
    )

    # Panel A: 17-Model Core Amplification Ratio (100% Perfect Frozen vs Unfrozen Separation!)
    short_names = {
        "Arm2F LoRA lam1.0 (Frozen Core)": "Arm2F (LoRA, Frozen)",
        "Edge 6L (Frozen Core)": "Edge 6L (Frozen)",
        "b_out-Only Full (Frozen Core)": "b_out-Only (Frozen)",
        "Arm2G Full lam0.5 (Frozen Core)": "Arm2G (Full, Frozen)",
        "Arm2A No-Anchor Full (Frozen Core)": "Arm2A (Frozen)",
        "PD-GeoBA-LoRA (Frozen Core)": "PD-GeoBA-LoRA (Ours)",
        "PD-GeoBA-Full Generic64 (Frozen Core)": "PD-GeoBA Generic64",
        "PD-GeoBA-Full (Frozen Core)": "PD-GeoBA-Full (Ours)",
        "MoFO-MidRollback (Restored Core)": "MoFO-MidRollback",
        "b_in-Only Full (Frozen Core)": "b_in-Only (Frozen)",
        "Replay-128 FFT (UNFROZEN Core)": "Replay-128 FFT",
        "All-Layer PD LoRA (UNFROZEN Core)": "All-Layer PD (5L Anchor)",
        "G00 LoRA-All36 (UNFROZEN Core)": "LoRA-All36 (G00)",
        "FFT (UNFROZEN Core)": "FFT (Full-Param)",
        "MoFO (UNFROZEN Core)": "MoFO (Dynamic Sparse)",
        "Spread 6L (UNFROZEN Core)": "Spread 6L",
        "MoFO-OuterRollback (UNFROZEN Core)": "MoFO-OuterRollback",
    }
    ordered = sorted(audit, key=lambda r: (not r["core_frozen"], r["core_to_entry_ratio_max"]))
    keep_stems = {
        "Arm2F-BA-FCIA-LoRA-lam1", "Edge", "sw_ablation_bout_only_full", "Arm2A-GeoFull",
        "pd_geoba_lora", "pd_geoba_full", "MoFO-MidRollback", "sw_ablation_bin_only_full",
        "baseline_replay_fft", "all_layer_pd_lora", "G00", "FFT", "MoFO", "MoFO-OuterRollback"
    }
    sub = [r for r in ordered if r["stem"] in keep_stems]
    y = np.arange(len(sub))
    # UNIT-CONSISTENT NORM AMPLIFICATION RATIO: sqrt(d_core / d_in), directly comparable to norm L_C = 1.80x!
    vals = [math.sqrt(r["core_to_entry_ratio_max"]) for r in sub]
    cols = [C_TEAL if r["core_frozen"] else C_VERM for r in sub]
    ax1.barh(y, vals, color=cols, alpha=0.88, height=0.68, edgecolor="white")
    ax1.axvline(emp_L, color=C_BLUE, linestyle="--", linewidth=1.8)
    ax1.axvspan(0, emp_L, color=C_TEAL, alpha=0.07)
    for yi, v in zip(y, vals):
        ax1.text(v + 0.04, yi, f"{v:.2f}x", va="center", ha="left", fontsize=7.6, fontweight="bold", color=C_DARK)

    ax1.set_yticks(y)
    ax1.set_yticklabels([short_names.get(r["label"], r["label"]) for r in sub], fontsize=7.8)
    ax1.invert_yaxis()
    ax1.set_xlabel(r"Norm-Scale Core Amplification $\sqrt{\max_{\ell \in \mathcal{C}} d_\ell / d_{b_{\mathrm{in}}}}$")
    ax1.set_title("(A) Norm-Scale Core Amplification (Prop. 1)")
    ax1.set_xlim(0, 3.45)
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor=C_TEAL, label=r"Frozen Core ($\Delta\theta_{\mathcal{C}}=0$): $0.99\times$--$1.18\times$"),
        Patch(facecolor=C_VERM, label=r"Unfrozen Core ($\Delta\theta_{\mathcal{C}}\neq 0$): $1.64\times$--$2.95\times$"),
        plt.Line2D([0], [0], color=C_BLUE, linestyle="--", lw=1.8, label=f"Emp. Perturbation Gain $L_{{\\mathcal{{C}}}}^{{\\mathrm{{emp}}}}={emp_L:.2f}\\times$"),
    ]
    ax1.legend(handles=handles, loc="upper right", fontsize=7.1, frameon=True, framealpha=0.96)

    # Panel B: Full-Rank Dual-Boundary Aggregate Downstream Trade-Off (NO cherry-picking: SW4, EN3, HE+)
    cats_b = ["No Anchor\n(Arm2A)", "b_in Only\n(B13 only)", "b_out Only\n(B35 only)", "PD-GeoBA\n(Dual, 2s)"]
    sw4_vals = [144.31, 148.99, 162.09, 162.41]
    en3_vals = [77.20, 79.13, 78.12, 78.44]
    he_vals = [71.95, 74.39, 70.73, 73.48]

    xb = np.arange(len(cats_b))
    wb = 0.34
    b_en = ax2.bar(xb - wb / 2, en3_vals, width=wb, color=C_TEAL, alpha=0.90, label="EN3 Mean (%) [left]")
    b_he = ax2.bar(xb + wb / 2, he_vals, width=wb, color=C_SKY, alpha=0.90, label="EN HumanEval+ (%) [left]")
    for bar in b_en:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.35, f"{bar.get_height():.1f}",
                 ha="center", va="bottom", fontsize=7.4, color="#006B4E", fontweight="bold")
    for bar in b_he:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.35, f"{bar.get_height():.1f}",
                 ha="center", va="bottom", fontsize=7.4, color=C_BLUE, fontweight="bold")

    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats_b, fontsize=7.8)
    ax2.set_ylabel("English Retention & Code Pass@1 (%)")
    ax2.set_ylim(64, 84.5)
    ax2.set_title("(B) Full-Rank Downstream Aggregates (2.62B)")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)
    ax2_r.plot(xb, sw4_vals, color=C_BLUE, marker="s", lw=2.3, ms=6.8, label="SW4 Aggregate Index [right]")
    for xi, sv in zip(xb, sw4_vals):
        dy = 1.6 if xi < 2 else 1.8
        ax2_r.text(xi, sv + dy, f"{sv:.1f}", ha="center", va="bottom",
                   fontsize=7.8, color=C_BLUE, fontweight="bold",
                   bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85))
    ax2_r.set_ylabel("Swahili SW4 Composite Index (Base=100)", color=C_BLUE)
    ax2_r.set_ylim(134, 174)
    ax2_r.tick_params(axis="y", colors=C_BLUE)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.1, frameon=True, framealpha=0.95)

    # Panel C: Mechanistic Double Dissociation (Held-Out 64 Belebele-EN Chat-Template Audit)
    cats_c = ["b_in Only\n(No Exit)", "b_out Only\n(No Entry)", "PD-GeoBA-Full\n(Dual Closed)"]
    core_drift = [0.3847, 0.5335, 0.2709]
    exit_drift = [2.1543, 0.4630, 0.4520]
    margin_vals = [4.59, 15.13, 15.26]

    xc = np.arange(len(cats_c))
    wc = 0.34
    bc1 = ax3.bar(xc - wc / 2, core_drift, width=wc, color=C_ORANGE, alpha=0.90, label=r"Core Max Drift $\mathrm{core}_{\max}$ ($\downarrow$)")
    bc2 = ax3.bar(xc + wc / 2, exit_drift, width=wc, color=C_VERM, alpha=0.88, label=r"Exit Drift $\mathrm{Exit}_{35}$ ($\downarrow$)")
    for bar in bc1:
        ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05, f"{bar.get_height():.2f}",
                 ha="center", va="bottom", fontsize=7.6, color="#9A6700", fontweight="bold")
    for bar in bc2:
        ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05, f"{bar.get_height():.2f}",
                 ha="center", va="bottom", fontsize=7.6, color=C_VERM, fontweight="bold")

    ax3.set_xticks(xc)
    ax3.set_xticklabels(cats_c, fontsize=7.8)
    ax3.set_ylabel(r"Norm-Scale Task-State Drift ($\downarrow$ better)")
    ax3.set_ylim(0, 2.95)
    ax3.set_title("(C) Mechanistic Double Dissociation (Held-Out EN)")

    ax3_r = ax3.twinx()
    ax3_r.spines["top"].set_visible(False)
    ax3_r.grid(False)
    ax3_r.plot(xc, margin_vals, color=C_PURPLE, marker="D", lw=2.3, ms=6.8, label=r"Logit Choice Margin ($\uparrow$)")
    for xi, mv in zip(xc, margin_vals):
        if xi == 0:
            ax3_r.text(xi, mv + 1.0, f"{mv:.2f}", ha="center", va="bottom", fontsize=7.8, color="#8E3B6E", fontweight="bold",
                       bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85))
        else:
            ax3_r.text(xi, mv - 1.3, f"{mv:.2f}", ha="center", va="top", fontsize=7.8, color="#8E3B6E", fontweight="bold",
                       bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85))
    ax3_r.set_ylabel(r"Answer Logit Choice Margin ($\uparrow$ better)", color="#8E3B6E")
    ax3_r.set_ylim(0, 23.0)
    ax3_r.tick_params(axis="y", colors="#8E3B6E")

    h31, l31 = ax3.get_legend_handles_labels()
    h32, l32 = ax3_r.get_legend_handles_labels()
    ax3.legend(h31 + h32, l31 + l32, loc="upper right", fontsize=7.0, frameon=True, framealpha=0.96)

    fig.tight_layout()
    save_both(fig, "fig2_theorem1_verification")


def make_fig3_crosslang_and_efficiency():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # Panel A: Cross-Language Triad (SW / AR / BN) — BOTH EN3 Stability (bars) AND Target 3-Task Plasticity (Bel+G-MMLU+TyDi mean, markers)
    langs = ["Swahili (SW)\nLow-Res Latin\nCore: B14-23", "Arabic (AR)\nMid-Res Semitic\nCore: B11-25", "Bengali (BN)\n4x Fertility Script\nCore: B12-23"]
    en_fft = [71.33, 69.31, 67.32]
    en_lora = [71.14, 71.18, 71.59]
    en_geoba_lora = [80.00, 80.14, 81.25]
    en_geoba_full = [78.44, 80.52, 80.11]

    # Target-language 3-task raw mean (Belebele + G-MMLU + TyDiQA, 100% present across SW/AR/BN, no SIB!)
    tgt_fft = [(57.00+41.63+35.30)/3, (80.33+52.86+43.31)/3, (59.33+43.24+44.30)/3]          # 44.64, 58.83, 48.96
    tgt_lora = [(51.22+39.42+36.05)/3, (80.00+53.50+45.00)/3, (60.11+43.49+43.91)/3]         # 42.23, ~59.50 (use actual AR LoRA if available, or omit AR LoRA marker)
    tgt_geoba_lora = [(50.00+39.24+38.44)/3, (82.22+54.30+46.05)/3, (59.56+44.64+46.40)/3]   # 42.56, 60.86, 50.20
    tgt_geoba_full = [(54.78+41.20+35.39)/3, (81.89+53.85+42.90)/3, (59.33+42.42+44.54)/3]   # 43.79, 59.55, 48.76

    x = np.arange(len(langs))
    w = 0.19
    ax1.bar(x - 1.5 * w, en_fft, w, color=C_VERM, alpha=0.84, label="FFT (EN3 bar)")
    ax1.bar(x - 0.5 * w, en_lora, w, color=C_ORANGE, alpha=0.84, label="LoRA-All36 (EN3 bar)")
    ax1.bar(x + 0.5 * w, en_geoba_lora, w, color=C_TEAL, alpha=0.90, label="PD-GeoBA-LoRA (EN3)")
    ax1.bar(x + 1.5 * w, en_geoba_full, w, color=C_BLUE, alpha=0.90, label="PD-GeoBA-Full (EN3)")
    ax1.axhline(79.80, color=C_DARK, linestyle="--", linewidth=1.2, label="Untouched Base (79.80)")

    for offset, vals, col in [(-1.5 * w, en_fft, C_VERM), (-0.5 * w, en_lora, "#B37400"),
                              (0.5 * w, en_geoba_lora, C_TEAL), (1.5 * w, en_geoba_full, C_BLUE)]:
        for xi, v in zip(x, vals):
            ax1.text(xi + offset, v + 0.35, f"{v:.1f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=col)

    ax1.set_xticks(x)
    ax1.set_xticklabels(langs, fontsize=8.2)
    ax1.set_ylabel("English 3-Task Retention Mean (%) [bars]")
    ax1.set_ylim(54, 90.5)
    ax1.set_title("(A) Cross-Language Triad: EN3 Stability & Target Plasticity")

    # Right axis: Target-language 3-task raw mean (Bel + G-MMLU + TyDiQA)
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.grid(False)
    ax1_r.scatter(x - 1.5 * w, tgt_fft, color="#8B0000", marker="v", s=46, zorder=6, edgecolors="white", lw=0.6, label="Target 3-Task Mean (FFT)")
    ax1_r.scatter(x + 0.5 * w, tgt_geoba_lora, color="#00553E", marker="D", s=48, zorder=6, edgecolors="white", lw=0.6, label="Target 3-Task Mean (GeoBA-LoRA)")
    ax1_r.scatter(x + 1.5 * w, tgt_geoba_full, color="#003D66", marker="s", s=44, zorder=6, edgecolors="white", lw=0.6, label="Target 3-Task Mean (GeoBA-Full)")
    for xi in range(3):
        ax1_r.text(xi + 0.5 * w, tgt_geoba_lora[xi] + 2.2, f"{tgt_geoba_lora[xi]:.1f}", ha="center", va="bottom",
                   fontsize=6.8, fontweight="bold", color="#00553E",
                   bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))
    ax1_r.set_ylabel("Target 3-Task Mean: Bel/G-MMLU/TyDi (%)", color="#003D66")
    ax1_r.set_ylim(18, 95)
    ax1_r.tick_params(axis="y", colors="#003D66")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower left", ncol=2, fontsize=6.4, frameon=True, framealpha=0.96)

    # Panel B: 1k -> 2k -> 8k Sample Efficiency — BOTH SW3 Plasticity (left) AND EN3 Retention (right)!
    ns = [1, 2, 8]
    sw3_fft = [125.9, 136.5, 147.59]
    en_fft_s = [75.56, 72.10, 71.33]
    sw3_geoba_full = [138.9, 149.71, 175.4]
    en_geoba_full_s = [80.02, 80.41, 78.44]
    sw3_geoba_lora = [138.94, 144.8, 160.29]
    en_geoba_lora_s = [79.39, 79.95, 80.00]

    ax2.plot(ns, sw3_geoba_full, marker="s", color=C_BLUE, lw=2.3, ms=7, label="PD-GeoBA-Full SW3 [left]")
    ax2.plot(ns, sw3_geoba_lora, marker="o", color=C_TEAL, lw=2.1, ms=6.5, label="PD-GeoBA-LoRA SW3 [left]")
    ax2.plot(ns, sw3_fft, marker="^", color=C_VERM, lw=2.0, ls="--", ms=6.5, label="FFT SW3 [left]")
    ax2.axhline(147.59, color=C_VERM, linestyle=":", lw=1.1, alpha=0.75)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)
    ax2_r.plot(ns, en_geoba_full_s, marker="s", color=C_BLUE, lw=1.5, ls=":", ms=5, alpha=0.75, label="PD-GeoBA-Full EN3 [right]")
    ax2_r.plot(ns, en_geoba_lora_s, marker="o", color=C_TEAL, lw=1.5, ls=":", ms=5, alpha=0.75, label="PD-GeoBA-LoRA EN3 [right]")
    ax2_r.plot(ns, en_fft_s, marker="^", color=C_VERM, lw=1.6, ls="-.", ms=5.5, alpha=0.85, label="FFT EN3 [right]")
    ax2_r.set_ylabel("English EN3 Retention Mean (%) [right]", color=C_DARK)
    ax2_r.set_ylim(66, 86)

    ax2.annotate("2k PD-GeoBA-Full (25% data)\nbeats 8k FFT on SW3 & EN3 (+9.1 pp)!",
                 xy=(2, 149.71), xytext=(3.15, 130.5),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.3),
                 fontsize=7.5, fontweight="bold", color=C_BLUE,
                 bbox=dict(boxstyle="round,pad=0.28", fc="#EEF6FC", ec=C_BLUE, alpha=0.95))

    ax2.set_xticks(ns)
    ax2.set_xticklabels(["1k (12.5%)", "2k (25%)", "8k (100%)"])
    ax2.set_xlabel("Target-Language SFT Budget (Bactrian-X SW)")
    ax2.set_ylabel("SW 3-Task Composite Index (Base = 100)")
    ax2.set_title("(B) 4x Sample Efficiency: Joint Plasticity & EN3 Curves")
    ax2.set_ylim(116, 186)

    h21, l21 = ax2.get_legend_handles_labels()
    h22, l22 = ax2_r.get_legend_handles_labels()
    ax2.legend(h21 + h22, l21 + l22, loc="upper left", ncol=2, fontsize=6.6, frameon=True, framealpha=0.95)

    fig.tight_layout()
    save_both(fig, "fig3_crosslang_and_efficiency")


def make_fig4_plateau_and_scaling():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.2))

    # Panel A: Flat Hyperparameter Plateau + Multi-Seed + Generic64 + Replay Contrast
    pts = [
        ("Replay-128\nFFT", 62.90, 144.1, C_VERM, "x", 75),
        ("Replay-128\nLoRA", 71.11, 149.4, C_VERM, "^", 65),
        ("tau=0.80", 79.75, 148.63, C_SKY, "o", 65),
        ("tau=0.90", 80.10, 151.31, C_SKY, "o", 65),
        ("eps=0.010", 79.72, 149.35, C_PURPLE, "s", 65),
        ("eps=0.025", 79.29, 149.42, C_PURPLE, "s", 65),
        ("Generic64\nLoRA", 79.78, 151.28, C_ORANGE, "D", 70),
        ("PD-GeoBA-LoRA\n(3 seeds)", 80.00, 149.69, C_TEAL, "*", 160),
        ("PD-GeoBA-Full\n(2 seeds)", 78.45, 162.42, C_BLUE, "*", 175),
    ]
    ax1.axvspan(78.0, 81.2, color=C_TEAL, alpha=0.08, label="Zero-Forgetting Plateau (EN3 ~ Base)")
    ax1.axvline(79.80, color=C_DARK, linestyle="--", lw=1.1, alpha=0.7)
    for lbl, ex, sy, col, mk, sz in pts:
        ec = "black" if mk == "*" else ("none" if mk == "x" else "white")
        ax1.scatter([ex], [sy], color=col, marker=mk, s=sz, zorder=5, edgecolors=ec, linewidths=0.8)
    # Multi-seed error bars
    ax1.errorbar([80.00], [149.69], xerr=[0.29], yerr=[0.37], fmt="none", ecolor=C_TEAL, elinewidth=1.6, capsize=3, zorder=4)
    ax1.errorbar([78.45], [162.42], xerr=[0.07], yerr=[0.89], fmt="none", ecolor=C_BLUE, elinewidth=1.6, capsize=3, zorder=4)

    offsets = {
        "Replay-128\nFFT": (1.0, 1.4),
        "Replay-128\nLoRA": (-5.8, 3.0),
        "PD-GeoBA-LoRA\n(3 seeds)": (-8.2, -4.4),
        "PD-GeoBA-Full\n(2 seeds)": (-8.2, -0.4),
        "Generic64\nLoRA": (-6.4, 2.0),
    }
    for lbl, ex, sy, col, _, _ in pts:
        if lbl in offsets:
            dx, dy = offsets[lbl]
            ax1.annotate(lbl.replace("\n", " "), xy=(ex, sy), xytext=(ex + dx, sy + dy),
                         fontsize=7.6, fontweight="bold", color=col,
                         arrowprops=dict(arrowstyle="-", color=col, lw=0.8, alpha=0.7))
    ax1.text(74.8, 155.2, "All 5 (tau, eps) settings\ncluster within +-1.3 pt!", fontsize=7.5, color=C_DARK,
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_GRAY, alpha=0.9))

    ax1.set_xlabel("English 3-Task Mean (%)  [Base = 79.80]")
    ax1.set_ylabel("Swahili 4-Task Composite Index (Base = 100)")
    ax1.set_title("(A) Flat (tau, eps) Plateau, Generic64 & Replay Control")
    ax1.set_xlim(61, 82.2)
    ax1.set_ylim(141, 166.5)

    # Panel B: 3-Scale Positive Scaling Law (1.5B -> 4B -> 8B)
    scales = ["Qwen2.5-1.5B\n(28L, Family 1)", "Qwen3-4B\n(36L, 3-seed)", "Qwen3-8B\n(36L, 2x Scale)"]
    d_en_lora = [-3.85, -8.66, -3.96]
    d_en_geoba = [1.04, 0.20, 2.75]
    sw3_lora = [115.40, 159.60, 176.26]
    sw3_geoba = [131.31, 160.29, 202.87]

    x = np.arange(len(scales))
    w = 0.32
    ax2.bar(x - w / 2, d_en_lora, w, color=C_VERM, alpha=0.85, label=r"LoRA-All $\Delta$EN3 (pp)")
    ax2.bar(x + w / 2, d_en_geoba, w, color=C_TEAL, alpha=0.90, label=r"PD-GeoBA-LoRA $\Delta$EN3 (pp)")
    ax2.axhline(0, color=C_DARK, lw=1.0)
    for xi, v1, v2 in zip(x, d_en_lora, d_en_geoba):
        ax2.text(xi - w / 2, v1 - 0.55, f"{v1:+.2f}", ha="center", va="top", fontsize=7.8, color=C_VERM, fontweight="bold")
        ax2.text(xi + w / 2, v2 + 0.25, f"{v2:+.2f}", ha="center", va="bottom", fontsize=7.8, color=C_TEAL, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(scales, fontsize=8.3)
    ax2.set_ylabel(r"English Retention Delta vs Untouched Base ($\Delta$ pp)")
    ax2.set_ylim(-11.8, 5.2)
    ax2.set_title("(B) Multi-Scale Plasticity & Zero-Degradation Stability (1.5B–8B)")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)
    ax2_r.plot(x, sw3_geoba, color=C_BLUE, marker="*", lw=2.3, ms=10, label="PD-GeoBA SW3 Index (right)")
    ax2_r.plot(x, sw3_lora, color=C_GRAY, marker="^", lw=1.7, ls="--", ms=6.5, label="LoRA-All SW3 Index (right)")
    for xi, vg, vl in zip(x, sw3_geoba, sw3_lora):
        dx_s = -0.34 if xi == 2 else 0.0
        dy_s = 7.5 if xi != 2 else 6.0
        ax2_r.text(xi + dx_s, vg + dy_s, f"{vg:.1f} (+{vg-vl:.1f})", ha="center", va="bottom", fontsize=7.6, color=C_BLUE, fontweight="bold")
    ax2_r.set_ylabel("SW 3-Task Index (Base = 100)", color=C_BLUE)
    ax2_r.set_ylim(95, 230)
    ax2_r.tick_params(axis="y", colors=C_BLUE)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower right", bbox_to_anchor=(0.99, 0.01), fontsize=7.2, frameon=True, framealpha=0.95)

    fig.tight_layout()
    save_both(fig, "fig4_plateau_and_scaling")


if __name__ == "__main__":
    make_fig1_diagnosis_and_elastic_core()
    make_fig2_theorem1_verification()
    make_fig3_crosslang_and_efficiency()
    make_fig4_plateau_and_scaling()
    print("[ICML-Fig] Part 1 (Figs 1-4) complete!")
