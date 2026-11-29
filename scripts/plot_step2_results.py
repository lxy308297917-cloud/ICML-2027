#!/usr/bin/env python3
"""
Step 2 Final Publication-Quality Visual Comparison & Summary Table Generator.
Combines all 9 audited historical Suite A baselines + all 8 newly trained Step 2 arms (17 models total).

Outputs:
  - /data0/users/lixiaoyang/multilingual-cl-icml27/reports/step2_geo_interface_sw8k/summary_table.csv
  - /data0/users/lixiaoyang/multilingual-cl-icml27/reports/step2_geo_interface_sw8k/SUMMARY_ZH.md
  - /data0/users/lixiaoyang/multilingual-cl-icml27/reports/step2_geo_interface_sw8k/figures/fig1_step2_pareto_frontier.png
  - /data0/users/lixiaoyang/multilingual-cl-icml27/reports/step2_geo_interface_sw8k/figures/fig2_step2_causal_ablations.png
"""

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
EVAL_ROOT = PROJECT_ROOT / "eval_runs"
CACHE_DIR = PROJECT_ROOT / "reports" / "step1b_post_sft_sw8k" / "cache"
OUT_DIR = PROJECT_ROOT / "reports" / "step2_geo_interface_sw8k"
FIG_DIR = OUT_DIR / "figures"

BASE_SW = {"belebele": 27.333333, "gmmlu": 33.378436, "xnli": 33.193613, "sib": 40.196078}

HIST_BASELINES = [
    {"id": "Base", "short": "Base", "family": "base", "probe": "Base",
     "belebele": 27.33, "gmmlu": 33.38, "xnli": 33.19, "sib": 40.20, "tydiqa_f1": 20.87, "tydiqa_em": 0.00,
     "gsm8k": 84.08, "ifeval": 79.11, "humaneval": 76.22},
    {"id": "G00", "short": "G00 (LoRA r16)", "family": "baseline_lora", "probe": "G00",
     "belebele": 47.78, "gmmlu": 37.79, "xnli": 48.66, "sib": 53.43, "tydiqa_f1": 36.39, "tydiqa_em": 6.81,
     "gsm8k": 78.32, "ifeval": 73.94, "humaneval": 67.07},
    {"id": "L24-Full", "short": "L24-Full", "family": "baseline_keep", "probe": "L24-Full",
     "belebele": 46.44, "gmmlu": 37.54, "xnli": 47.50, "sib": 58.82, "tydiqa_f1": 43.78, "tydiqa_em": 15.23,
     "gsm8k": 84.84, "ifeval": 80.41, "humaneval": 73.78},
    {"id": "PCA32", "short": "PCA32", "family": "baseline_keep", "probe": "PCA32",
     "belebele": 47.11, "gmmlu": 37.81, "xnli": 48.88, "sib": 56.86, "tydiqa_f1": None, "tydiqa_em": None,
     "gsm8k": 84.76, "ifeval": 79.30, "humaneval": 71.95},
    {"id": "Edge", "short": "Edge (B0-2,33-35)", "family": "baseline_sparse", "probe": "Edge",
     "belebele": 48.56, "gmmlu": 36.85, "xnli": 46.21, "sib": 43.14, "tydiqa_f1": 32.73, "tydiqa_em": 6.81,
     "gsm8k": 86.73, "ifeval": 77.26, "humaneval": 74.39},
    {"id": "Spread", "short": "Spread (6L)", "family": "baseline_sparse", "probe": "Spread",
     "belebele": 49.22, "gmmlu": 37.83, "xnli": 47.70, "sib": 52.45, "tydiqa_f1": 36.06, "tydiqa_em": 9.42,
     "gsm8k": 82.18, "ifeval": 76.34, "humaneval": 70.73},
    {"id": "MoFO", "short": "MoFO (7h)", "family": "baseline_full", "probe": "MoFO",
     "belebele": 57.56, "gmmlu": 41.18, "xnli": 49.16, "sib": 52.94, "tydiqa_f1": 33.19, "tydiqa_em": 6.81,
     "gsm8k": 78.39, "ifeval": 70.43, "humaneval": 62.80},
    {"id": "FFT", "short": "FFT (36L)", "family": "baseline_full", "probe": "FFT",
     "belebele": 57.00, "gmmlu": 41.63, "xnli": 49.00, "sib": 34.80, "tydiqa_f1": 35.30, "tydiqa_em": 7.01,
     "gsm8k": 77.41, "ifeval": 71.35, "humaneval": 65.24},
    {"id": "MoFO-MidRollback", "short": "MoFO-MidRollback", "family": "baseline_rollback", "probe": "MoFO-MidRollback",
     "belebele": 54.56, "gmmlu": None, "xnli": None, "sib": None, "tydiqa_f1": 26.55, "tydiqa_em": 0.80,
     "gsm8k": 85.06, "ifeval": 81.89, "humaneval": 71.34},
]

STEP2_ARMS = [
    {"id": "LinguaMap-Late4", "short": "LinguaMap-Late4", "dir": "baseline_linguamap_late4",
     "probe": "LinguaMap-Late4", "family": "baseline_sparse"},
    {"id": "LoRA-r64-All36", "short": "LoRA-r64-All36", "dir": "baseline_lora_r64_all36",
     "probe": "LoRA-r64-All36", "family": "baseline_lora"},
    {"id": "Arm2C-LoRA-r64", "short": "Arm2C (LoRA冻核)", "dir": "arm2c_geo_lora_r64",
     "probe": "Arm2C-LoRA-r64", "family": "ours_lora"},
    {"id": "Arm2F-BA-FCIA-LoRA-λ1", "short": "Arm2F (LoRA+锚λ1)", "dir": "arm2f_ba_fcia_lora_r64_lam1",
     "probe": "Arm2F-BA-FCIA-LoRA-lam1", "family": "ours_lora_anchor"},
    {"id": "Arm2D-BA-FCIA-LoRA-λ3.6", "short": "Arm2D (LoRA+锚λ3.6)", "dir": "arm2d_ba_fcia_lora_r64",
     "probe": "Arm2D-BA-FCIA-LoRA", "family": "ours_lora_anchor"},
    {"id": "Arm2B-AlignRamp", "short": "Arm2B (冻B0-5)", "dir": "arm2b_geo_align_ramp",
     "probe": "Arm2B-AlignRamp", "family": "ours_direct"},
    {"id": "Arm2A-GeoFull", "short": "Arm2A (全秩冻核)", "dir": "arm2a_geo_interface_full",
     "probe": "Arm2A-GeoFull", "family": "ours_direct"},
    {"id": "Arm2G-BA-FCIA-Full-λ0.5", "short": "Arm2G (BA-FCIA-Full λ0.5)", "dir": "arm2g_ba_fcia_full_lam05",
     "probe": "Arm2G-BA-FCIA-Full-lam05", "family": "ours_direct_anchor"},
    {"id": "Arm2E-BA-FCIA-Full-λ3.6", "short": "Arm2E (BA-FCIA-Full λ3.6)", "dir": "arm2e_ba_fcia_full",
     "probe": "Arm2E-BA-FCIA-Full", "family": "ours_direct_anchor"},
]


def setup_fonts():
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Zen Hei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 180
    plt.rcParams["savefig.dpi"] = 220


def load_eval_scores(arm_dir: str) -> Optional[Dict[str, Optional[float]]]:
    p = EVAL_ROOT / arm_dir / "parsed_scores.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    def get(k1, k2, scale=100.0):
        if k1 in d and k2 in d[k1] and isinstance(d[k1][k2], (int, float)):
            return round(float(d[k1][k2]) * scale, 2)
        return None
    he = d.get("humaneval", {}).get("plus_pass_at_1")
    return {
        "belebele": get("reading:belebele_swh_Latn_study", "acc,none"),
        "gmmlu": get("gmmlu:s3fs_gmmlu_sw", "acc,none"),
        "xnli": get("xnli:s3fs_xnli_sw", "acc,none"),
        "sib": get("sib:s3fs_sib_sw", "acc_norm,none"),
        "tydiqa_f1": get("tydiqa:transfer_goldp_sw", "f1,none"),
        "tydiqa_em": get("tydiqa:transfer_goldp_sw", "exact_match,none"),
        "gsm8k": get("core:sft_v1_gsm8k", "exact_match,flexible-extract"),
        "ifeval": get("core:sft_v1_ifeval", "prompt_level_strict_acc,none"),
        "humaneval": round(float(he), 2) if he is not None else None,
    }


def load_probe_summary(probe_name: str) -> Dict[str, Optional[float]]:
    p = CACHE_DIR / f"{probe_name}.json"
    if not p.exists():
        return {"mid_ov32": None, "mid_en_task_drift": None, "late_en_task_drift": None}
    d = json.loads(p.read_text())
    layers = d["layers"]
    return {
        "mid_ov32": round(float(np.mean([layers[i]["sw_en_base_subspace_ov32"] for i in range(13, 25)])), 4),
        "mid_en_task_drift": round(float(np.mean([layers[i]["en_belebele_rel_drift"] for i in range(13, 25)])), 4),
        "late_en_task_drift": round(float(np.mean([layers[i]["en_belebele_rel_drift"] for i in range(25, 37)])), 4),
    }


def compute_indices(r: dict) -> None:
    if all(r.get(k) is not None for k in ("gsm8k", "ifeval", "humaneval")):
        r["en_mean3"] = round((r["gsm8k"] + r["ifeval"] + r["humaneval"]) / 3.0, 2)
    else:
        r["en_mean3"] = None
    if all(r.get(k) is not None for k in ("belebele", "gmmlu", "xnli", "sib")):
        r["sw_index4"] = round(
            25.0 * (
                r["belebele"] / BASE_SW["belebele"]
                + r["gmmlu"] / BASE_SW["gmmlu"]
                + r["xnli"] / BASE_SW["xnli"]
                + r["sib"] / BASE_SW["sib"]
            ),
            2,
        )
    else:
        r["sw_index4"] = None
    if all(r.get(k) is not None for k in ("belebele", "gmmlu", "xnli")):
        r["sw_mean3"] = round((r["belebele"] + r["gmmlu"] + r["xnli"]) / 3.0, 2)
    else:
        r["sw_mean3"] = None


def collect_all_rows() -> List[dict]:
    rows = []
    for b in HIST_BASELINES:
        r = dict(b)
        r.update(load_probe_summary(b["probe"]))
        compute_indices(r)
        rows.append(r)

    for a in STEP2_ARMS:
        sc = load_eval_scores(a["dir"])
        if sc is None:
            continue
        r = {"id": a["id"], "short": a["short"], "family": a["family"], "probe": a["probe"]}
        r.update(sc)
        r.update(load_probe_summary(a["probe"]))
        compute_indices(r)
        rows.append(r)
    return rows


def export_tables(rows: List[dict]):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fields = [
        "id", "family", "belebele", "gmmlu", "xnli", "sib", "sw_index4", "sw_mean3",
        "tydiqa_f1", "tydiqa_em", "gsm8k", "ifeval", "humaneval", "en_mean3",
        "mid_ov32", "mid_en_task_drift", "late_en_task_drift",
    ]
    with (OUT_DIR / "summary_table.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})

    def fmt(v, d=2):
        return "—" if v is None else f"{v:.{d}f}"

    lines = [
        "# Step 2 终极总对比表：几何相边界冻核（GeoInterface）与双相边界锚定（BA-FCIA）",
        "",
        "- **统一口径**：套件 A `Bactrian-X 8k SW`（`Qwen3-4B`，同序 8,000 条、500 步、seed42、同冻结评测协议，共 18 模型）",
        "- **SW 四项指数**：官方定义 `Belebele / G-MMLU / XNLI / SIB(acc_norm)` 相对 Base 比值的等权平均 × 100",
        "",
        "| 模型 | SW Belebele | SW G-MMLU | SW XNLI | SW SIB | **SW 四项指数** | SW TyDiQA F1 | EN GSM8K | EN IFEval | EN HumanEval+ | **EN 三项均值** | B12-23 SW→EN重叠 | B24-35 EN漂移 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        is_ours = r["family"].startswith("ours")
        name = f"**{r['id']}**" if is_ours else r["id"]
        lines.append(
            f"| {name} | {fmt(r['belebele'])} | {fmt(r['gmmlu'])} | {fmt(r['xnli'])} | {fmt(r['sib'])} | "
            f"**{fmt(r['sw_index4'])}** | {fmt(r['tydiqa_f1'])} | {fmt(r['gsm8k'])} | {fmt(r['ifeval'])} | "
            f"{fmt(r['humaneval'])} | **{fmt(r['en_mean3'])}** | {fmt(r['mid_ov32'], 4)} | {fmt(r['late_en_task_drift'], 4)} |"
        )
    (OUT_DIR / "SUMMARY_ZH.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[plot_step2] Exported summary_table.csv and SUMMARY_ZH.md ({len(rows)} models)")


def plot_fig1_pareto(rows: List[dict]):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(16.8, 6.8))
    fig.suptitle(
        "Step 2 核心主图：BA-FCIA 全面突破多语言「可塑性–稳定性」帕累托前沿（Qwen3-4B, Bactrian-X 8k SW）",
        fontsize=13.5, fontweight="bold", y=0.98,
    )

    color_map = {
        "base": ("#222222", "o", 110),
        "baseline_lora": ("#6E7781", "s", 105),
        "baseline_keep": ("#2CA02C", "D", 105),
        "baseline_sparse": ("#7570B3", "^", 105),
        "baseline_full": ("#B24A00", "P", 115),
        "baseline_rollback": ("#8C564B", "h", 115),
        "ours_lora": ("#009E73", "s", 145),
        "ours_lora_anchor": ("#0072B2", "*", 250),
        "ours_direct": ("#E69F00", "P", 155),
        "ours_direct_anchor": ("#D55E00", "*", 280),
    }

    # Panel A: Official SW 4-Task Index vs EN 3-Task Mean
    ax = axes[0]
    offsets_a = {
        "Base": (7, 4),
        "LinguaMap-Late4": (7, -4),
        "Edge": (-65, -13),
        "G00": (7, -4),
        "LoRA-r64-All36": (7, -2),
        "Spread": (-55, -3),
        "L24-Full": (-52, 6),
        "PCA32": (-42, -5),
        "FFT": (7, -4),
        "MoFO": (-52, -4),
        "Arm2C-LoRA-r64": (8, -11),
        "Arm2F-BA-FCIA-LoRA-λ1": (-85, 7),
        "Arm2D-BA-FCIA-LoRA-λ3.6": (8, 3),
        "Arm2B-AlignRamp": (-76, -3),
        "Arm2A-GeoFull": (8, -6),
        "Arm2E-BA-FCIA-Full-λ3.6": (8, -4),
        "Arm2G-BA-FCIA-Full-λ0.5": (-120, 7),
    }
    for r in rows:
        if r["sw_index4"] is None or r["en_mean3"] is None:
            continue
        c, mk, sz = color_map[r["family"]]
        is_ours = r["family"].startswith("ours")
        ax.scatter(
            r["sw_index4"], r["en_mean3"], c=c, marker=mk, s=sz,
            edgecolors="black" if is_ours else "#444444",
            linewidths=1.3 if is_ours else 0.7,
            zorder=5 if is_ours else 3,
        )
        dx, dy = offsets_a.get(r["id"], (6, 4))
        ax.annotate(
            r["short"], (r["sw_index4"], r["en_mean3"]),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=8.0, fontweight="bold" if is_ours else "normal", color=c,
        )
    ax.axhline(79.80, color="#222222", ls=":", lw=1.1, alpha=0.75, label="Base 英语均值 (79.80)")
    ax.axvline(153.44, color="#B24A00", ls="--", lw=0.9, alpha=0.55, label="MoFO SW四项指数 (153.44)")
    ax.set_xlim(92, 169)
    ax.set_ylim(69.5, 82.0)
    ax.set_xlabel("官方 SW 四项综合学习指数 (Belebele / G-MMLU / XNLI / SIB, Base=100)")
    ax.set_ylabel("正式英语三项保持均值 (GSM8K / IFEval / HumanEval+)")
    ax.set_title("(A) 官方 SW 四项综合指数 vs 英语稳定性（右上角严格支配）", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=8.6)

    # Panel B: Belebele SW (N=900) vs EN 3-Task Mean (includes MoFO-MidRollback!)
    ax = axes[1]
    offsets_b = {
        "Base": (7, 4),
        "LinguaMap-Late4": (7, -4),
        "L24-Full": (-50, 5),
        "Edge": (-68, -12),
        "PCA32": (-42, -5),
        "Spread": (-52, -4),
        "G00": (7, -4),
        "LoRA-r64-All36": (7, -3),
        "FFT": (-42, 5),
        "MoFO": (-48, -12),
        "MoFO-MidRollback": (-42, 8),
        "Arm2C-LoRA-r64": (8, -4),
        "Arm2F-BA-FCIA-LoRA-λ1": (-75, 7),
        "Arm2D-BA-FCIA-LoRA-λ3.6": (6, -13),
        "Arm2B-AlignRamp": (-76, -3),
        "Arm2A-GeoFull": (-15, -16),
        "Arm2E-BA-FCIA-Full-λ3.6": (-118, -14),
        "Arm2G-BA-FCIA-Full-λ0.5": (9, -3),
    }
    for r in rows:
        if r["belebele"] is None or r["en_mean3"] is None:
            continue
        c, mk, sz = color_map[r["family"]]
        is_ours = r["family"].startswith("ours")
        ax.scatter(
            r["belebele"], r["en_mean3"], c=c, marker=mk, s=sz,
            edgecolors="black" if is_ours else "#444444",
            linewidths=1.3 if is_ours else 0.7,
            zorder=5 if is_ours else 3,
        )
        dx, dy = offsets_b.get(r["id"], (6, 4))
        ax.annotate(
            r["short"], (r["belebele"], r["en_mean3"]),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=8.0, fontweight="bold" if is_ours else "normal", color=c,
        )
    ax.axhline(79.80, color="#222222", ls=":", lw=1.1, alpha=0.75, label="Base 英语均值 (79.80)")
    ax.set_xlim(25, 63.5)
    ax.set_ylim(69.5, 82.0)
    ax.set_xlabel("正式 Belebele SW 阅读 ACC (N=900, %)")
    ax.set_ylabel("正式英语三项保持均值 (GSM8K / IFEval / HumanEval+)")
    ax.set_title("(B) SW Belebele 阅读 vs 英语稳定性（含 MoFO 事后撤回对照）", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=8.6)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    out = FIG_DIR / "fig1_step2_pareto_frontier.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[plot_step2] Saved {out}")


def plot_fig2_ablations(rows: List[dict]):
    by_id = {r["id"]: r for r in rows}
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.8))
    fig.suptitle(
        "Step 2 因果拆解三联图：(A) 三分层相边界消融 ｜ (B) 同秩 LoRA r=64 冻核+锚定拆解 ｜ (C) 全秩接口 λ 权衡与 MoFO 对比",
        fontsize=12.8, fontweight="bold", y=0.98,
    )

    def grouped_bar(ax, ids, labels, title):
        valid = [(i, l) for i, l in zip(ids, labels) if i in by_id]
        x = np.arange(len(valid))
        w = 0.26
        bel = [by_id[i]["belebele"] or 0 for i, _ in valid]
        en3 = [by_id[i]["en_mean3"] or 0 for i, _ in valid]
        sw4 = [(by_id[i]["sw_index4"] or 0) / 2.0 for i, _ in valid]  # scaled /2 to fit 0-90 nicely, label true value!
        b1 = ax.bar(x - w, bel, width=w, color="#2B8CBE", edgecolor="black", lw=0.6, label="SW Belebele (%)")
        b2 = ax.bar(x, en3, width=w, color="#1B9E77", edgecolor="black", lw=0.6, label="EN 三项均值 (%)")
        b3 = ax.bar(x + w, sw4, width=w, color="#D95F02", edgecolor="black", lw=0.6, label="SW四项指数 ÷ 2")
        for bar, v in zip(b1, bel):
            ax.text(bar.get_x() + bar.get_width()/2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1D5F82")
        for bar, v in zip(b2, en3):
            ax.text(bar.get_x() + bar.get_width()/2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#11664D")
        for bar, (i, _) in zip(b3, valid):
            raw = by_id[i]["sw_index4"]
            if raw is not None:
                ax.text(bar.get_x() + bar.get_width()/2, raw/2.0 + 0.8, f"{raw:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#994200")
        ax.axhline(79.80, color="#222222", ls=":", lw=1.0, alpha=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels([l for _, l in valid], fontsize=8.3)
        ax.set_ylim(25, 92)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)

    # Panel A: Phase Boundary Ablation
    grouped_bar(
        axes[0],
        ["LinguaMap-Late4", "Edge", "Arm2B-AlignRamp", "Arm2A-GeoFull"],
        ["LinguaMap\n(仅末4层)", "Edge\n(B0-2,33-35)", "Arm2B\n(冻B0-5)", "Arm2A\n(完整B0-11)"],
        "(A) 接口相边界消融（零英语数据）",
    )
    axes[0].set_ylabel("指标分数（SW四项指数柱顶标原始值）")
    axes[0].legend(loc="upper left", fontsize=8.0)

    # Panel B: Matched-Rank LoRA r=64 Ablation
    grouped_bar(
        axes[1],
        ["LoRA-r64-All36", "Arm2C-LoRA-r64", "Arm2F-BA-FCIA-LoRA-λ1", "Arm2D-BA-FCIA-LoRA-λ3.6"],
        ["LoRA-r64\n全36层", "Arm2C\n冻核 λ=0", "Arm2F\nBA-FCIA λ=1", "Arm2D\nBA-FCIA λ=3.6"],
        "(B) 同秩 LoRA r=64：冻核 + 边界锚定拆解",
    )

    # Panel C: Full-Rank BA-FCIA vs MoFO / FFT
    grouped_bar(
        axes[2],
        ["FFT", "MoFO", "Arm2A-GeoFull", "Arm2G-BA-FCIA-Full-λ0.5", "Arm2E-BA-FCIA-Full-λ3.6"],
        ["FFT\n全参", "MoFO\n(7h)", "Arm2A\nλ=0", "Arm2G\nλ=0.5", "Arm2E\nλ=3.6"],
        "(C) 全秩接口 BA-FCIA vs MoFO / FFT",
    )

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])
    out = FIG_DIR / "fig2_step2_causal_ablations.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[plot_step2] Saved {out}")


def main():
    setup_fonts()
    rows = collect_all_rows()
    export_tables(rows)
    plot_fig1_pareto(rows)
    plot_fig2_ablations(rows)


if __name__ == "__main__":
    main()
