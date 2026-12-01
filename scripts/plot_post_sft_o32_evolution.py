#!/usr/bin/env python3
"""
Pure-CPU figure: Post-SFT Evolution & Predictive Power of O_32 Across 17 Qwen3-4B SW Checkpoints.
Top row (4 panels): Raw Cosine (+0.080) vs Centered Cosine (+0.258) vs Linear CKA (+0.890) vs O_32 (+0.980).
Bottom row (2 panels): (B) Layer-wise O_32 trajectory before vs after SFT; (C) Plasticity-Stability Pareto Frontier.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy import stats

ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
CACHE_DIR = ROOT / "reports" / "step1b_post_sft_sw8k" / "cache"
EVAL_DIR = ROOT / "eval_runs"
OUT_DIR = ROOT / "reports" / "step6b_multibench_correlation"

BASE_SW = {"bel": 27.333333, "gml": 33.378436, "xnli": 33.193613, "sib": 40.196078}
HIST = {
    "Base": dict(bel=27.33, gml=33.38, xnli=33.19, sib=40.20, en3=79.80),
    "FFT": dict(bel=57.00, gml=41.63, xnli=49.00, sib=34.80, en3=71.33),
    "MoFO": dict(bel=57.56, gml=41.18, xnli=49.16, sib=52.94, en3=70.54),
    "Edge": dict(bel=48.56, gml=36.85, xnli=46.21, sib=43.14, en3=79.46),
}

MODELS = [
    ("Base", "Base", None, "base"),
    ("Late4", "LinguaMap-Late4", "baseline_linguamap_late4", "partial"),
    ("Edge-6L", "Edge", None, "partial"),
    ("LoRA-All36", "LoRA-r64-All36", "baseline_lora_r64_all36", "lora_cl"),
    ("Replay800", "baseline_replay800_lora", "baseline_replay800_lora", "lora_cl"),
    ("L2-SP", "baseline_l2sp_lora", "baseline_l2sp_lora", "lora_cl"),
    ("LwF-KL", "baseline_lwf_kl_lora", "baseline_lwf_kl_lora", "lora_cl"),
    ("All-PD", "all_layer_pd_lora", "all_layer_pd_lora", "lora_cl"),
    ("PD-GeoBA-LoRA", "pd_geoba_lora", "pd_geoba_lora", "ours"),
    ("Arm2A-Full", "Arm2A-GeoFull", "arm2a_geo_interface_full", "full_abl"),
    ("Arm2B-FrzBot", "Arm2B-AlignRamp", "arm2b_geo_align_ramp", "full_abl"),
    ("b_in-Full", "sw_ablation_bin_only_full", "sw_ablation_bin_only_full", "full_abl"),
    ("b_out-Full", "sw_ablation_bout_only_full", "sw_ablation_bout_only_full", "full_abl"),
    ("PD-GeoBA-Full", "pd_geoba_full", "pd_geoba_full", "ours"),
    ("Replay-FFT", "baseline_replay_fft", "baseline_replay_fft", "full_uncon"),
    ("FFT", "FFT", None, "full_uncon"),
    ("MoFO", "MoFO", None, "full_uncon"),
]

GROUP_STYLE = {
    "base": ("#475569", "s", "Base (Untouched)"),
    "partial": ("#94a3b8", "v", "Heuristic Partial (Late4 / Edge-6L)"),
    "lora_cl": ("#2563eb", "o", "Unfrozen LoRA & CL Baselines"),
    "full_abl": ("#d97706", "D", "Frozen-Core Full Ablations"),
    "full_uncon": ("#dc2626", "X", "Unconstrained Full (FFT / MoFO / Replay)"),
    "ours": ("#059669", "*", "PD-GeoBA (Ours, LoRA & Full)"),
}


def load_all():
    rows = []
    curves = {}
    for name, cstem, earm, grp in MODELS:
        cd = json.loads((CACHE_DIR / f"{cstem}.json").read_text())
        ls = cd["layers"][1:]  # B0..B35
        curves[name] = {
            "ov32_base": [x["sw_en_base_subspace_ov32"] for x in ls],
            "raw_self": [x["sw_en_self_raw_cos"] for x in ls],
        }
        if earm is None:
            ev = HIST[cstem]
        else:
            ed = json.loads((EVAL_DIR / earm / "parsed_scores.json").read_text())
            ev = dict(
                bel=ed["reading:belebele_swh_Latn_study"]["acc,none"] * 100.0,
                gml=ed["gmmlu:s3fs_gmmlu_sw"]["acc,none"] * 100.0,
                xnli=ed["xnli:s3fs_xnli_sw"]["acc,none"] * 100.0,
                sib=ed["sib:s3fs_sib_sw"]["acc_norm,none"] * 100.0,
                en3=(
                    ed["core:sft_v1_gsm8k"]["exact_match,flexible-extract"] * 100.0
                    + ed["core:sft_v1_ifeval"]["prompt_level_strict_acc,none"] * 100.0
                    + ed["humaneval"]["plus_pass_at_1"]
                ) / 3.0,
            )
        sw3 = (100.0 / 3.0) * (ev["bel"] / BASE_SW["bel"] + ev["gml"] / BASE_SW["gml"] + ev["xnli"] / BASE_SW["xnli"])
        sw4 = 25.0 * (ev["bel"] / BASE_SW["bel"] + ev["gml"] / BASE_SW["gml"] + ev["xnli"] / BASE_SW["xnli"] + ev["sib"] / BASE_SW["sib"])
        rows.append({
            "name": name,
            "group": grp,
            "ov32_base_peak": max(curves[name]["ov32_base"]),
            "raw_self_peak": max(curves[name]["raw_self"]),
            "cencos_base_peak": max(x["sw_en_base_centered_cos"] for x in ls),
            "cka_base_peak": max(x["sw_en_base_cka"] for x in ls),
            "bel": ev["bel"],
            "gml": ev["gml"],
            "xnli": ev["xnli"],
            "sw3": sw3,
            "sw4": sw4,
            "en3": ev["en3"],
        })
    return rows, curves


def main():
    rows, curves = load_all()
    fig = plt.figure(figsize=(18.4, 9.4), dpi=240)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.02, 1.0], hspace=0.36, wspace=0.28)

    top_specs = [
        ("raw_self_peak", "(A1) Raw Cosine (Parallel)", "Raw Cosine Peak (LinguaMap)", "#fff7ed", "#64748b"),
        ("cencos_base_peak", "(A2) Centered Cosine (Parallel)", "Centered Cosine Peak (Mean-Centered)", "#fefce8", "#ca8a04"),
        ("cka_base_peak", "(A3) Linear CKA (Parallel)", "Linear CKA Peak (Parallel)", "#eff6ff", "#2563eb"),
        ("ov32_base_peak", "(A4) $O_{32}$ (Ours, Parallel)", "Top-32 Subspace Overlap $O_{32}$ (Parallel)", "#ecfdf5", "#0f766e"),
    ]
    ys = np.array([r["sw4"] for r in rows])
    key_labels = {"Base", "Late4", "Edge-6L", "PD-GeoBA-LoRA", "FFT", "PD-GeoBA-Full"}

    for idx, (mk, title, xlabel, box_fc, line_c) in enumerate(top_specs):
        ax = fig.add_subplot(gs[0, idx])
        xs = np.array([r[mk] for r in rows])
        for r in rows:
            col, mk_shape, _ = GROUP_STYLE[r["group"]]
            sz = 150 if r["group"] == "ours" else 62
            ax.scatter(r[mk], r["sw4"], s=sz, c=col, marker=mk_shape, edgecolors="white", linewidth=0.7, zorder=4 if r["group"] == "ours" else 3)

        for r in rows:
            if r["name"] not in key_labels:
                continue
            if idx == 0:
                offs = {"Base": (-28, 5), "Late4": (-30, -11), "Edge-6L": (-14, -12), "PD-GeoBA-LoRA": (-72, -13), "FFT": (-24, -12), "PD-GeoBA-Full": (-10, 8)}
            elif idx == 1:
                offs = {"Base": (6, 4), "Late4": (6, -10), "Edge-6L": (-28, -12), "PD-GeoBA-LoRA": (-65, -13), "FFT": (5, -10), "PD-GeoBA-Full": (6, -10)}
            elif idx == 2:
                offs = {"Base": (6, 4), "Late4": (6, -10), "Edge-6L": (6, -10), "PD-GeoBA-LoRA": (-62, -13), "FFT": (-18, -12), "PD-GeoBA-Full": (-22, 8)}
            else:
                offs = {"Base": (6, 4), "Late4": (6, -10), "Edge-6L": (6, -11), "PD-GeoBA-LoRA": (7, -14), "FFT": (-24, -12), "PD-GeoBA-Full": (-34, 8)}
            dx, dy = offs[r["name"]]
            ax.annotate(
                r["name"], (r[mk], r["sw4"]), xytext=(dx, dy), textcoords="offset points",
                fontsize=7.3, fontweight="bold" if r["group"] == "ours" else "normal",
                color="#065f46" if r["group"] == "ours" else "#1e293b",
            )

        slope, intercept = np.polyfit(xs, ys, 1)
        xl = np.linspace(xs.min(), xs.max(), 60)
        ax.plot(xl, slope * xl + intercept, "--", color=line_c, lw=1.7, alpha=0.88, zorder=2)

        pr, _ = stats.pearsonr(xs, ys)
        sr, _ = stats.spearmanr(xs, ys)
        pr_sw3, _ = stats.pearsonr(xs, [r["sw3"] for r in rows])
        pr_bel, _ = stats.pearsonr(xs, [r["bel"] for r in rows])
        pr_gml, _ = stats.pearsonr(xs, [r["gml"] for r in rows])
        ax.text(
            0.03, 0.96,
            f"17 Post-SFT Models:\n"
            f"SW4 (All 4): r={pr:+.3f} (ρ={sr:+.3f})\n"
            f"Bel: {pr_bel:+.3f} | GML: {pr_gml:+.3f}\n"
            f"SW3 (-SIB): r={pr_sw3:+.3f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=7.8,
            fontweight="bold" if idx == 3 else "normal",
            bbox=dict(boxstyle="round,pad=0.28", fc=box_fc, ec="#cbd5e1", lw=0.85),
        )
        ax.set_title(title, fontsize=10.4, fontweight="bold", pad=7)
        ax.set_xlabel(xlabel, fontsize=8.8)
        if idx == 0:
            ax.set_ylabel("Formal SW4 Index (All 4 Benchmarks, Base=100)", fontsize=9.1)
        ax.margins(x=0.12, y=0.14)
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Bottom-Left (cols 0..1): Layer-wise O_32(l) Trajectory BEFORE vs AFTER Fine-Tuning
    ax_b1 = fig.add_subplot(gs[1, 0:2])
    layers = np.arange(36)
    ax_b1.axvspan(14, 23, color="#d1fae5", alpha=0.45, label="Auto-Diagnosed Frozen Core $B_{14\\text{--}23}$")
    traj_specs = [
        ("Base", "#475569", "--", 2.0, "Base (Untouched, peak 0.334)"),
        ("Late4", "#94a3b8", ":", 2.1, "LinguaMap-Late4 (peak 0.334, +0.000)"),
        ("LoRA-All36", "#2563eb", "-.", 1.9, "LoRA-All36 (peak 0.447, EN3 71.2)"),
        ("PD-GeoBA-LoRA", "#14b8a6", "-", 2.4, "PD-GeoBA-LoRA (peak 0.439, EN3 80.4)"),
        ("FFT", "#dc2626", "-.", 2.0, "FFT 36L (peak 0.465, EN3 71.3)"),
        ("PD-GeoBA-Full", "#065f46", "-", 2.8, "PD-GeoBA-Full (peak 0.471, EN3 78.4)"),
    ]
    for mname, col, ls_style, lw, lbl in traj_specs:
        ax_b1.plot(layers, curves[mname]["ov32_base"], linestyle=ls_style, color=col, lw=lw, label=lbl)
    ax_b1.set_title("(B) Layer-Wise $O_{32}(\\ell)$ (SW → Base-EN): Direct Gain After Fine-Tuning", fontsize=10.6, fontweight="bold", pad=8)
    ax_b1.set_xlabel("Transformer Block $\\ell$ (Qwen3-4B, 36 Layers)", fontsize=9.3)
    ax_b1.set_ylabel("Top-32 Principal Subspace Overlap $O_{32}(\\ell)$", fontsize=9.3)
    ax_b1.set_xlim(0, 35)
    ax_b1.set_ylim(0.08, 0.52)
    ax_b1.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white")
    ax_b1.grid(True, linestyle=":", alpha=0.45)
    ax_b1.spines["top"].set_visible(False)
    ax_b1.spines["right"].set_visible(False)

    # Bottom-Right (cols 2..3): Joint Plasticity (O_32 Gain) vs Stability (EN3 Retention)
    ax_b2 = fig.add_subplot(gs[1, 2:4])
    ax_b2.axhline(79.80, color="#475569", linestyle=":", lw=1.2, alpha=0.8)
    ax_b2.text(0.338, 80.1, "Untouched Base EN3 = 79.80", fontsize=7.9, color="#475569")
    for r in rows:
        col, mk_shape, _ = GROUP_STYLE[r["group"]]
        sz = 175 if r["group"] == "ours" else 70
        ax_b2.scatter(r["ov32_base_peak"], r["en3"], s=sz, c=col, marker=mk_shape, edgecolors="white", linewidth=0.75, zorder=4 if r["group"] == "ours" else 3)
    ann2 = {
        "Base": (6, -12),
        "Late4": (6, -10),
        "Edge-6L": (6, -10),
        "Arm2B-FrzBot": (-62, -11),
        "LoRA-All36": (6, -4),
        "PD-GeoBA-LoRA": (-45, 7),
        "PD-GeoBA-Full": (-65, 6),
        "FFT": (-26, -12),
        "MoFO": (-34, -12),
        "Replay-FFT": (-60, 4),
    }
    for r in rows:
        if r["name"] in ann2:
            dx, dy = ann2[r["name"]]
            ax_b2.annotate(
                r["name"], (r["ov32_base_peak"], r["en3"]), xytext=(dx, dy), textcoords="offset points",
                fontsize=7.9, fontweight="bold" if r["group"] == "ours" else "normal",
                color="#065f46" if r["group"] == "ours" else "#1e293b",
            )
    ax_b2.set_title("(C) Plasticity–Stability Frontier: Core $O_{32}$ Alignment vs. EN3 Retention", fontsize=10.6, fontweight="bold", pad=8)
    ax_b2.set_xlabel("Post-SFT Peak $O_{32}$ (SW → Frozen Base-EN Core)", fontsize=9.3)
    ax_b2.set_ylabel("Locked English Core Retention EN3 (%)", fontsize=9.3)
    ax_b2.set_xlim(0.32, 0.49)
    ax_b2.set_ylim(61, 82.2)
    ax_b2.grid(True, linestyle=":", alpha=0.45)
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_visible(False)

    handles = [
        Line2D([0], [0], marker=mk, color="w", label=lbl, markerfacecolor=col, markersize=9.5 if k == "ours" else 7.2)
        for k, (col, mk, lbl) in GROUP_STYLE.items()
    ]
    fig.legend(
        handles=handles, loc="upper center", ncol=3, frameon=True,
        facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.8, bbox_to_anchor=(0.5, 1.02)
    )
    fig.savefig(OUT_DIR / "fig_post_sft_o32_evolution.png", dpi=260, bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_post_sft_o32_evolution.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved 4-panel upgraded fig_post_sft_o32_evolution.png/.pdf")


if __name__ == "__main__":
    main()
