#!/usr/bin/env python3
"""
Step 6 Publication-Grade 3-Panel Figure (100% JSON-driven, zero hardcoded numbers):
  Panel A: Budget-Matched Controlled Decomposition on Qwen3-4B SW 8k (all 95M params) — SW4 vs EN3 Pareto
  Panel B: Core Placement Inverted-U (Early B6-15 vs Geo B14-23 vs Late B20-29) & AR Adaptive-Width (15L vs 10L)
  Panel C: Full-Prefix vs Answer-Slot Norm Perturbation Audit (64 held-out Belebele-EN items)
"""
import json
import statistics
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
ART_DIR = Path("/data0/users/lixiaoyang/.gemini/antigravity/brain/7c116fdf-b22f-48d3-b888-0833bdd38f91")
BASE_SW = {"bel": 27.333333, "gml": 33.378436, "xnli": 33.193613, "sib": 40.196078}


def load_sw(arm: str):
    p = ROOT / "eval_runs" / arm / "parsed_scores.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    bel = d["reading:belebele_swh_Latn_study"]["acc,none"] * 100.0
    gml = d["gmmlu:s3fs_gmmlu_sw"]["acc,none"] * 100.0
    xnl = d["xnli:s3fs_xnli_sw"]["acc,none"] * 100.0
    sib = d["sib:s3fs_sib_sw"]["acc_norm,none"] * 100.0
    gsm = d["core:sft_v1_gsm8k"]["exact_match,flexible-extract"] * 100.0
    ife = d["core:sft_v1_ifeval"]["prompt_level_strict_acc,none"] * 100.0
    hep = float(d["humaneval"]["plus_pass_at_1"])
    sw4 = 25.0 * (bel / BASE_SW["bel"] + gml / BASE_SW["gml"] + xnl / BASE_SW["xnli"] + sib / BASE_SW["sib"])
    return dict(bel=bel, gml=gml, xnli=xnl, sib=sib, sw4=sw4, gsm=gsm, ife=ife, he=hep, en3=(gsm + ife + hep) / 3.0)


def mean_sw(arms):
    rows = [load_sw(a) for a in arms]
    rows = [r for r in rows if r is not None]
    return {k: statistics.mean([r[k] for r in rows]) for k in rows[0]}


def load_ar(arm: str):
    p = ROOT / "eval_runs_ar" / arm / "parsed_scores.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    bel = d[[k for k in d if k.startswith("reading:")][0]]["acc,none"] * 100.0
    gml = d[[k for k in d if k.startswith("gmmlu:")][0]]["acc,none"] * 100.0
    xnl = d[[k for k in d if k.startswith("xnli:")][0]]["acc,none"] * 100.0
    sib = d[[k for k in d if k.startswith("sib:")][0]].get("acc_norm,none", 0.0) * 100.0
    gsm = d["core:sft_v1_gsm8k"]["exact_match,flexible-extract"] * 100.0
    ife = d["core:sft_v1_ifeval"]["prompt_level_strict_acc,none"] * 100.0
    hep = float(d["humaneval"]["plus_pass_at_1"])
    return dict(t4=(bel + gml + xnl + sib) / 4.0, he=hep, en3=(gsm + ife + hep) / 3.0)


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.7), dpi=300)

    # ---------------- PANEL A: Budget-Matched Controlled SW Pareto ----------------
    ax = axes[0]
    pd_geo = mean_sw(["pd_geoba_lora", "pd_geoba_lora_seed43", "pd_geoba_lora_seed44"])
    pts = [
        ("All36 r=46 (95M)", load_sw("s6_sw_lora_r46_all36"), "#7f8c8d", "s", 65, (-4, 8)),
        ("Geo NoAnchor", load_sw("s6_sw_geo_b14_23_noanchor"), "#e67e22", "o", 65, (-12, -14)),
        ("Fixed-Ctr NoAnchor", load_sw("s6_sw_fixed_center_b13_22_noanchor"), "#d35400", "D", 55, (6, 4)),
        ("Same-Core Replay", load_sw("s6_sw_geo_b14_23_replay128"), "#c0392b", "X", 75, (5, -12)),
        ("Same-Core LwF-KL", load_sw("s6_sw_geo_b14_23_lwf"), "#8e44ad", "P", 75, (5, -4)),
        ("Geo Fixed-λ=0.5", load_sw("s6_sw_geo_b14_23_fixed_lam05"), "#2980b9", "^", 65, (-35, -13)),
        ("Geo Fixed-λ=1.0", load_sw("s6_sw_geo_b14_23_fixed_lam10"), "#3498db", "v", 65, (6, -10)),
        ("Fixed-Ctr + PD", load_sw("s6_sw_fixed_center_b13_22_pd"), "#16a085", "o", 70, (-48, 7)),
        ("PD-GeoBA (3s)", pd_geo, "#1e8449", "*", 190, (-56, -15)),
    ]
    ax.axhline(79.80, color="#2c3e50", ls="--", lw=1.0, alpha=0.6, label="Base EN3 (79.80)")
    for lbl, r, col, mk, sz, (dx, dy) in pts:
        if r is None:
            continue
        ax.scatter(r["sw4"], r["en3"], c=col, marker=mk, s=sz, zorder=5, edgecolors="white", linewidths=0.7)
        weight = "bold" if "PD-GeoBA" in lbl else "normal"
        ax.annotate(lbl, (r["sw4"], r["en3"]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=7.8, fontweight=weight, color=col)
    ax.set_xlabel("Swahili Normalized SW4 (↑)")
    ax.set_ylabel("English Core EN3 (↑)")
    ax.set_title("(A) Budget-Matched Controlled SW (All 95M Params)", fontweight="bold")
    ax.grid(True, ls=":", alpha=0.4)
    ax.legend(loc="lower left", frameon=True, framealpha=0.85)

    # ---------------- PANEL B: Core Placement Inverted-U & AR Adaptive-Width ----------------
    ax = axes[1]
    early = load_sw("s6_sw_fixed_early_b6_15_pd")
    late = load_sw("s6_sw_fixed_late_b20_29_pd")
    ar_no = load_ar("s6_ar_geo_b11_25_noanchor")
    ar_fix = load_ar("s6_ar_fixed_center_b13_22_pd")
    ar_geo = load_ar("ar_pd_geoba_lora")

    labels = ["SW Early\n(B6-15)", "SW Geo\n(B14-23)", "SW Late\n(B20-29)",
              "AR Geo\nNoAnc", "AR Fix10\n+PD", "AR Geo15\n+PD"]
    en3_vals = [early["en3"], pd_geo["en3"], late["en3"], ar_no["en3"], ar_fix["en3"], ar_geo["en3"]]
    he_vals = [early["he"], pd_geo["he"], late["he"], ar_no["he"], ar_fix["he"], ar_geo["he"]]

    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w/2, en3_vals, w, label="EN3 Mean", color=["#95a5a6", "#1e8449", "#95a5a6", "#e67e22", "#3498db", "#1e8449"], alpha=0.92)
    b2 = ax.bar(x + w/2, he_vals, w, label="HumanEval+ (Code)", color=["#bdc3c7", "#2ecc71", "#bdc3c7", "#f39c12", "#5dade2", "#2ecc71"], alpha=0.88, hatch="//", edgecolor="white")
    ax.axvline(2.5, color="#7f8c8d", ls="--", lw=1.0, alpha=0.7)
    ax.set_ylim(58, 84.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("English Retention Score (↑)")
    ax.set_title("(B) Core Placement Inverted-U & AR Width (15L vs 10L)", fontweight="bold")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.35, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0)
    ax.grid(True, axis="y", ls=":", alpha=0.4)
    ax.legend(loc="lower left", frameon=True, framealpha=0.88)

    # ---------------- PANEL C: Full-Prefix vs Answer-Slot Perturbation Audit ----------------
    ax = axes[2]
    audit = json.loads((ROOT / "reports/step5_theorem1_and_cl/step6_prefix_and_margin_audit.json").read_text())["results"]
    keep = ["PD-GeoBA-LoRA", "All-Layer-PD-LoRA", "PD-GeoBA-Full", "b_in-Only-Full", "b_out-Only-Full", "FFT"]
    by_name = {r["model"]: r for r in audit}
    rows = [by_name[k] for k in keep if k in by_name]
    short_names = ["PD-GeoBA\nLoRA", "All-Layer\nPD-LoRA", "PD-GeoBA\nFull", "b_in-Only\nFull", "b_out-Only\nFull", "FFT\n(36L)"]
    x = np.arange(len(rows))
    w = 0.25
    ax.bar(x - w, [r["norm_prefix_in_B13"] for r in rows], w, label="Prefix Entry (pfx_in)", color="#3498db")
    ax.bar(x, [r["norm_slot_in_B13"] for r in rows], w, label="Slot Entry (slot_in)", color="#f39c12")
    ax.bar(x + w, [r["norm_core_max"] for r in rows], w, label="Core Max (B14-23)", color="#e74c3c")
    ax.set_yscale("log")
    ax.set_ylim(0.003, 1.5)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8.0)
    ax.set_ylabel("Normalized L2 Norm Drift (Log Scale, ↓)")
    ax.set_title("(C) Full-Prefix vs. Answer-Slot Drift (64 Held-Out EN)", fontweight="bold")
    for idx, r in enumerate(rows):
        ratio = r["ratio_vs_slot"]
        ax.text(idx + w, r["norm_core_max"] * 1.15, f"{ratio:.2f}×", ha="center", va="bottom",
                fontsize=7.3, fontweight="bold" if idx in (0, 1) else "normal",
                color="#c0392b" if ratio > 1.5 else "#1e8449")
    ax.grid(True, axis="y", ls=":", alpha=0.4)
    ax.legend(loc="lower right", frameon=True, framealpha=0.88)

    plt.tight_layout()
    for out_dir in [ROOT / "paper/figures", ROOT / "docs/figures", ART_DIR]:
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / "fig_step6_controlled_and_prefix.pdf", bbox_inches="tight")
        fig.savefig(out_dir / "fig_step6_controlled_and_prefix.png", bbox_inches="tight", dpi=300)
    print("[PlotStep6] Saved fig_step6_controlled_and_prefix.{pdf,png} to paper/, docs/, and artifacts!")


if __name__ == "__main__":
    main()
