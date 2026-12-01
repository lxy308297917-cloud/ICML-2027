#!/usr/bin/env python3
"""
Generate Camera-Ready 8B Cross-Family Master Figure (Qwen3-8B + Llama-3.1-8B-Instruct):
  (A) Qwen3-8B (36L, 120M matched) SW4-Raw vs EN3 Pareto + Stepwise Decomposition
  (B) Llama-3.1-8B-Instruct (32L, 121M matched, 4th Family) SW4-Raw vs EN3 Pareto + Stepwise Decomposition
  (C) Held-Out EN Chat-Template Mechanistic Drift Breakdown (Entry / Core / Post-RMSNorm Exit) across both 8B families
Reads 100% directly from locked parsed_scores.json and mechanistic_audit_*.json files.
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
OUT_DIR = ROOT / "paper/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_eval_suite(folder: str, arm_order):
    rows = []
    for key, label, style in arm_order:
        p = ROOT / folder / key / "parsed_scores.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        bel = d["reading:belebele_swh_Latn_study"]["acc,none"] * 100
        xnli = d["xnli:s3fs_xnli_sw"]["acc,none"] * 100
        sib = d["sib:s3fs_sib_sw"].get("acc_norm,none", d["sib:s3fs_sib_sw"]["acc,none"]) * 100
        tydi = d["tydiqa:transfer_goldp_sw"]["f1,none"] * 100
        gsm = d["core:sft_v1_gsm8k"]["exact_match,flexible-extract"] * 100
        ife = d["core:sft_v1_ifeval"]["prompt_level_strict_acc,none"] * 100
        he = d["humaneval"]["plus_pass_at_1"]
        rows.append({
            "key": key, "label": label, "style": style,
            "bel": bel, "xnli": xnli, "sib": sib, "tydi": tydi,
            "sw4": (bel + xnli + sib + tydi) / 4.0,
            "gsm": gsm, "ife": ife, "he": he,
            "en3": (gsm + ife + he) / 3.0,
        })
    return rows


Q8B_ARMS = [
    ("q3_8b_base", "Base (Untouched)", ("#666666", "o", 70)),
    ("q3_8b_linguamap_late4", "LinguaMap-Late4", ("#7F7F7F", "v", 70)),
    ("q3_8b_lora_all36", "LoRA-All36 (r=64)", ("#E69F00", "s", 80)),
    ("q3_8b_lora_r44_all36", "LoRA-All36 (r=44, 120M)", ("#D55E00", "s", 85)),
    ("q3_8b_lwf_kl_lora", "LwF-KL LoRA", ("#56B4E9", "^", 85)),
    ("q3_8b_geo_b13_23_noanchor", "Geo-NoAnchor (B13–23)", ("#CC79A7", "D", 85)),
    ("q3_8b_pd_geoba_lora", "PD-GeoBA-LoRA (Ours, 120M)", ("#009E73", "*", 230)),
]

LLAMA_ARMS = [
    ("llama31_8b_base", "Base (Untouched)", ("#666666", "o", 70)),
    ("llama31_8b_linguamap_late4", "LinguaMap-Late4", ("#7F7F7F", "v", 70)),
    ("llama31_8b_lora_all32", "LoRA-All32 (r=64)", ("#E69F00", "s", 80)),
    ("llama31_8b_lora_matched_all32", "LoRA-All32 (r=46, 121M)", ("#D55E00", "s", 85)),
    ("llama31_8b_lwf_kl_lora", "LwF-KL LoRA", ("#56B4E9", "^", 85)),
    ("llama31_8b_geo_noanchor", "Geo-NoAnchor (B9–17)", ("#CC79A7", "D", 85)),
    ("llama31_8b_pd_geoba_lora", "PD-GeoBA-LoRA (Ours, 121M)", ("#009E73", "*", 230)),
]

q8b_rows = load_eval_suite("eval_runs_q3_8b", Q8B_ARMS)
llama_rows = load_eval_suite("eval_runs_llama31_8b", LLAMA_ARMS)

audit_q8b = json.loads((ROOT / "results/step8/mechanistic_audit_qwen3_8b.json").read_text())
audit_llama = json.loads((ROOT / "results/step8/mechanistic_audit_llama31_8b.json").read_text())

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.titlesize": 10.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.7), dpi=220)

def plot_pareto(ax, rows, title, label_offsets):
    base_en3 = next(r["en3"] for r in rows if "base" in r["key"])
    ax.axvline(base_en3, color="#555555", ls="--", lw=1.1, alpha=0.7, zorder=1)
    ax.axvspan(base_en3 - 0.8, max(r["en3"] for r in rows) + 1.5, color="#E8F6F0", alpha=0.55, zorder=0)
    # Draw stepwise arrow: Matched LoRA -> Geo-NoAnchor -> PD-GeoBA-LoRA
    step_keys = [k for k in rows if any(t in k["key"] for t in ["r44", "matched", "noanchor", "pd_geoba"])]
    order_map = {}
    for r in step_keys:
        if "r44" in r["key"] or "matched" in r["key"]:
            order_map[0] = r
        elif "noanchor" in r["key"]:
            order_map[1] = r
        elif "pd_geoba" in r["key"]:
            order_map[2] = r
    if len(order_map) == 3:
        for i in (0, 1):
            a, b = order_map[i], order_map[i + 1]
            ax.annotate("", xy=(b["en3"], b["sw4"]), xytext=(a["en3"], a["sw4"]),
                        arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.5, ls="--", shrinkA=6, shrinkB=7),
                        zorder=2)
    for r in rows:
        col, mk, sz = r["style"]
        ec = "#111111" if "pd_geoba" in r["key"] else "#333333"
        lw = 1.1 if "pd_geoba" in r["key"] else 0.6
        ax.scatter(r["en3"], r["sw4"], c=col, marker=mk, s=sz, edgecolors=ec, linewidths=lw, zorder=4)
        dx, dy, ha = label_offsets.get(r["key"], (0.0, 1.2, "center"))
        fw = "bold" if "pd_geoba" in r["key"] else "normal"
        tc = "#006B4F" if "pd_geoba" in r["key"] else "#222222"
        ax.annotate(
            r["label"], xy=(r["en3"], r["sw4"]), xytext=(r["en3"] + dx, r["sw4"] + dy),
            ha=ha, va="center", fontsize=7.6, fontweight=fw, color=tc,
            arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6) if (abs(dx) > 0.6 or abs(dy) > 1.8) else None,
            zorder=5,
        )
    ax.set_xlabel("English 3-Task Retention: GSM8K / IFEval / HE+ (%)")
    ax.set_ylabel("Swahili 4-Task Mean: Bel / XNLI / SIB / TyDi (%)")
    ax.set_title(title, fontweight="bold", pad=7)
    ax.grid(ls=":", alpha=0.45, zorder=0)

q8b_offsets = {
    "q3_8b_base": (-0.6, 2.8, "right"),
    "q3_8b_linguamap_late4": (-0.5, -2.5, "right"),
    "q3_8b_lora_all36": (0.2, -3.5, "left"),
    "q3_8b_lora_r44_all36": (0.1, 3.6, "center"),
    "q3_8b_lwf_kl_lora": (-0.5, 2.3, "right"),
    "q3_8b_geo_b13_23_noanchor": (0.3, -3.5, "left"),
    "q3_8b_pd_geoba_lora": (0.5, 2.7, "right"),
}
plot_pareto(axes[0], q8b_rows, "(A) Qwen3-8B (36L, 120M Matched)", q8b_offsets)
axes[0].set_xlim(75.5, 85.4)
axes[0].set_ylim(24.0, 59.5)

llama_offsets = {
    "llama31_8b_base": (-0.4, -1.6, "right"),
    "llama31_8b_linguamap_late4": (0.0, -2.0, "center"),
    "llama31_8b_lora_all32": (-0.8, 1.3, "right"),
    "llama31_8b_lora_matched_all32": (-1.2, -1.1, "right"),
    "llama31_8b_lwf_kl_lora": (0.4, -1.6, "left"),
    "llama31_8b_geo_noanchor": (-0.2, 2.2, "center"),
    "llama31_8b_pd_geoba_lora": (0.6, 2.2, "right"),
}
plot_pareto(axes[1], llama_rows, "(B) Llama-3.1-8B-Instruct (32L, 4th Family)", llama_offsets)
axes[1].set_xlim(63.4, 76.6)
axes[1].set_ylim(40.0, 57.5)

# Panel (C): Held-Out EN Chat-Template Mechanistic Drift Comparison (Post-RMSNorm Exit & Core Max)
ax = axes[2]
sel_models = [
    ("LoRA-All\nMatched", "LoRA-All36-r44", "LoRA-All32-Matched"),
    ("LwF-KL\nLoRA", "LwF-KL-LoRA", "LwF-KL-LoRA"),
    ("Geo-\nNoAnchor", "Geo-NoAnchor", "Geo-NoAnchor"),
    ("PD-GeoBA\n(Ours)", "PD-GeoBA-LoRA", "PD-GeoBA-LoRA"),
]
q_map = {r["model"]: r for r in audit_q8b["prefix_audit_chat"]}
l_map = {r["model"]: r for r in audit_llama["prefix_audit_chat"]}

xs = np.arange(len(sel_models))
w = 0.19
q_core = [q_map[qm]["norm_core_max"] for _, qm, _ in sel_models]
q_exit = [q_map[qm]["norm_exit_post_rmsnorm"] for _, qm, _ in sel_models]
l_core = [l_map[lm]["norm_core_max"] for _, _, lm in sel_models]
l_exit = [l_map[lm]["norm_exit_post_rmsnorm"] for _, _, lm in sel_models]

b1 = ax.bar(xs - 1.5*w, q_core, w, color="#0072B2", alpha=0.88, edgecolor="#222", lw=0.5, label="Qwen3-8B Core Max")
b2 = ax.bar(xs - 0.5*w, q_exit, w, color="#56B4E9", alpha=0.88, edgecolor="#222", lw=0.5, label="Qwen3-8B Exit (post-Norm)")
b3 = ax.bar(xs + 0.5*w, l_core, w, color="#D55E00", alpha=0.88, edgecolor="#222", lw=0.5, label="Llama-3.1-8B Core Max")
b4 = ax.bar(xs + 1.5*w, l_exit, w, color="#E69F00", alpha=0.88, edgecolor="#222", lw=0.5, label="Llama-3.1-8B Exit (post-Norm)")

for bars in (b1, b2, b3, b4):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=6.6, rotation=90)

ax.set_xticks(xs)
ax.set_xticklabels([s[0] for s in sel_models], fontsize=8.4)
ax.set_ylabel("Held-Out EN Relative Norm Drift (lower = better)")
ax.set_ylim(0, 1.25)
ax.set_title("(C) 8B Mechanistic Drift Audit (64 Held-Out EN)", fontweight="bold", pad=7)
ax.legend(loc="upper center", ncol=2, fontsize=6.9, frameon=True)
ax.grid(axis="y", ls=":", alpha=0.45, zorder=0)

fig.suptitle(
    "8B-Scale Cross-Family Controlled Validation & Mechanistic Closure (Qwen3-8B & Meta Llama-3.1-8B-Instruct, Zero Tuning)",
    fontsize=11.3, fontweight="bold", y=0.99
)
fig.tight_layout(rect=[0, 0, 1, 0.94])

for ext in ("pdf", "png"):
    out = OUT_DIR / f"fig_8b_llama_qwen_comparison.{ext}"
    fig.savefig(out, bbox_inches="tight")
    print(f"Saved {out}")
