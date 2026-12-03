#!/usr/bin/env python3
"""
Rev1203 Step 3: Recompute Table 1A correlations (Pearson r, Spearman rho, partial r
controlling for token fertility, Fisher-z 95% CI, Steiger Z/p, language bootstrap 95% CI)
using the Unified Protocol v2 full-dataset unclipped diagnostic results, and produce
an exact Old (Step 6B/7C) vs New (Unified v2) comparison report.

Strictly read-only on historical results/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stats_rev1203 as st

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
LEGACY_DIR = PROJECT_ROOT / "results" / "legacy"
OLD_CLIPPED = LEGACY_DIR / "legacy_step6b_multibench_correlation.json"
OLD_UNCLIPPED = LEGACY_DIR / "legacy_step6b_multibench_correlation_unclipped.json"
DIAG_SUMMARY = PROJECT_ROOT / "results" / "rev1203_unified_eval" / "diag_19lang" / "runs" / "qwen3_4b_base_diag" / "summary.json"
OUT_JSON = PROJECT_ROOT / "results" / "rev1203_unified_eval" / "diag_19lang" / "table1a_old_vs_new_comparison.json"
OUT_MD = PROJECT_ROOT / "docs" / "DIAG_19LANG_UNIFIED_V2_20261203.md"
OUT_FIG_DIR = PROJECT_ROOT / "results" / "rev1203_unified_eval" / "diag_19lang"

METRICS = [
    ("raw_cosine_peak", "Raw Cosine (peak)"),
    ("centered_cosine_peak", "Centered Cosine (peak)"),
    ("linear_cka_peak", "Linear CKA (peak)"),
    ("ov32_parallel_peak", "O_32 parallel (peak)"),
    ("ov32_nonparallel_peak", "O_32 non-parallel (peak)"),
]


def partial_pearson(x: np.ndarray, y: np.ndarray, z: np.ndarray):
    rx = x - np.polyval(np.polyfit(z, x, 1), z)
    ry = y - np.polyval(np.polyfit(z, y, 1), z)
    r, p = stats.pearsonr(rx, ry)
    return float(r), float(p)


def eval_bench_corrs(langs: List[str], geo: Dict[str, dict], score_map: Dict[str, float]) -> dict:
    y = np.array([score_map[l] for l in langs], dtype=np.float64)
    fert = np.array([geo[l]["fertility"] for l in langs], dtype=np.float64)
    out = {}
    for mk, _ in METRICS:
        x = np.array([geo[l][mk] for l in langs], dtype=np.float64)
        pr, pp = stats.pearsonr(x, y)
        sr, sp = stats.spearmanr(x, y)
        par_r, par_p = partial_pearson(x, y, fert)
        out[mk] = {
            "n": len(langs),
            "pearson_r": round(float(pr), 4),
            "pearson_p": round(float(pp), 6),
            "pearson_ci95": list(st.fisher_z_ci(float(pr), len(langs))),
            "spearman_rho": round(float(sr), 4),
            "spearman_p": round(float(sp), 6),
            "partial_r_ctrl_fert": round(float(par_r), 4),
            "partial_p_ctrl_fert": round(float(par_p), 6),
        }
    # Steiger + language bootstrap: O_32 parallel vs Centered Cosine / Raw Cosine / Linear CKA
    x_o32 = np.array([geo[l]["ov32_parallel_peak"] for l in langs], dtype=np.float64)
    rx_o32 = x_o32 - np.polyval(np.polyfit(fert, x_o32, 1), fert)
    ry = y - np.polyval(np.polyfit(fert, y, 1), fert)
    comparisons = {}
    for cmp_key in ("centered_cosine_peak", "raw_cosine_peak", "linear_cka_peak"):
        x_c = np.array([geo[l][cmp_key] for l in langs], dtype=np.float64)
        rx_c = x_c - np.polyval(np.polyfit(fert, x_c, 1), fert)
        comparisons[f"o32_vs_{cmp_key}"] = {
            "raw_steiger": st.steiger_dependent_corr_test(x_o32, x_c, y),
            "partial_steiger": st.steiger_dependent_corr_test(rx_o32, rx_c, ry),
            "lang_bootstrap": st.language_bootstrap_corr_diff(x_o32, x_c, y, cov=fert, n_boot=10000, seed=42),
        }
    return {"langs": langs, "metrics": out, "comparisons": comparisons}


def plot_fig1a_v2(geo: Dict[str, dict], bench_report: dict, macro: dict, out_dir: Path) -> None:
    """Re-plot Figure 1A strictly from Protocol v2 zero-clipped full-dataset diagnostic results."""
    benches = [b for b in ("belebele", "xnli", "gmmlu", "sib200") if b in bench_report]
    if not benches:
        return
    titles = {
        "belebele": "Belebele Reading (19 langs, N=900)",
        "xnli": "XNLI Inference (14 langs, N=5010x3 cyc)",
        "gmmlu": "Global-MMLU (8 langs, full local)",
        "sib200": "SIB-200 Topic A-G (7 langs, N=204)",
    }
    ncols = len(benches)
    fig, axes = plt.subplots(2, ncols, figsize=(4.3 * ncols, 7.6), dpi=220)
    if ncols == 1:
        axes = axes[:, None]
    for col, bkey in enumerate(benches):
        br = bench_report[bkey]
        langs = br["langs"]
        ys = np.array([br["per_lang_scores"][l]["new_v2"] for l in langs], dtype=np.float64)
        for row, (mk, mlabel, clr) in enumerate([
            ("raw_cosine_peak", "Raw Cosine (peak)", "#dc2626"),
            ("ov32_parallel_peak", "De-Meaned Top-32 $O_{32}$ (Ours)", "#059669"),
        ]):
            ax = axes[row, col]
            xs = np.array([geo[l][mk] for l in langs], dtype=np.float64)
            ax.scatter(xs, ys, s=50, color=clr, edgecolors="white", linewidth=0.6, alpha=0.88, zorder=3)
            for x, y, l in zip(xs, ys, langs):
                ax.annotate(l.upper(), (x, y), xytext=(4, 2), textcoords="offset points", fontsize=7.5, color="#1e293b")
            slope, intercept = np.polyfit(xs, ys, 1)
            xline = np.linspace(xs.min(), xs.max(), 50)
            ax.plot(xline, slope * xline + intercept, "--", color=clr, lw=1.5, alpha=0.85)
            st_m = br["new_unified_v2"]["metrics"][mk]
            ax.text(
                0.04, 0.94,
                f"r={st_m['pearson_r']:.3f}  $\\rho$={st_m['spearman_rho']:.3f}\npartial r={st_m['partial_r_ctrl_fert']:.3f}",
                transform=ax.transAxes, va="top", ha="left", fontsize=8.0,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cbd5e1", alpha=0.9),
            )
            if row == 0:
                ax.set_title(titles.get(bkey, bkey), fontsize=10, fontweight="bold")
            if col == 0:
                ax.set_ylabel(f"{mlabel}\nAccuracy (%)", fontsize=9)
            ax.set_xlabel(mlabel, fontsize=8.5)
            ax.grid(alpha=0.25)

    fig.suptitle("Figure 1A (Protocol v2, Zero-Clipped Full Datasets): $O_{32}$ vs Raw Cosine Across Benchmarks", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "fig1a_multibench_v2.png", bbox_inches="tight", dpi=220)
    fig.savefig(out_dir / "fig1a_multibench_v2.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[rev1203_compare_19lang_corr] Saved Figure 1A (v2) -> {out_dir / 'fig1a_multibench_v2.png'}")


def main():
    old_512 = json.loads(OLD_CLIPPED.read_text(encoding="utf-8"))
    old_1536 = json.loads(OLD_UNCLIPPED.read_text(encoding="utf-8"))
    diag = json.loads(DIAG_SUMMARY.read_text(encoding="utf-8"))
    assert diag.get("protocol_version") == "v2", f"EVAL_RULES violation: diag protocol_version={diag.get('protocol_version')}"
    geo = old_1536["geometry"]
    res_map = diag["results"]
    cyc_map = diag.get("cyclic", {})

    # Extract validated zero-clipped Protocol v2 scores per benchmark
    new_scores: Dict[str, Dict[str, float]] = {"belebele": {}, "gmmlu": {}, "gmmlu_full14k": {}, "sib200": {}, "xnli": {}}
    for key, val in res_map.items():
        if ":" not in key:
            continue
        t, lang = key.split(":", 1)
        if int(val.get("n_clipped", -1)) != 0:
            raise ValueError(f"EVAL_RULES violation in diag_19lang: {key} has n_clipped={val.get('n_clipped')}")
        if t == "belebele":
            assert int(val["n_samples"]) == 900
            new_scores["belebele"][lang] = val["acc"]
        elif t == "gmmlu":
            assert int(val["n_samples"]) == 14042
            new_scores["gmmlu_full14k"][lang] = val["acc"]
            new_scores["gmmlu"][lang] = val["acc"]
        elif t == "gmmlu_1k":
            assert int(val["n_samples"]) == 1000
            # Use full 14042 when available, otherwise full local 1000
            new_scores["gmmlu"].setdefault(lang, val["acc"])
        elif t == "sib":
            assert int(val["n_samples"]) == 204
            new_scores["sib200"][lang] = val["acc"]
        elif t == "xnli":
            # Require full 5010 x 3-shift cyclic mean per EVAL_RULES.md
            ckey = f"xnli:{lang}"
            if ckey in cyc_map and int(cyc_map[ckey]["n_samples"]) == 5010 and int(cyc_map[ckey]["n_clipped"]) == 0:
                new_scores["xnli"][lang] = cyc_map[ckey]["mean_acc"]

    bench_report = {}
    for bkey in ("belebele", "xnli", "gmmlu", "sib200"):
        new_b = new_scores[bkey]
        target_langs = [l for l in old_1536["scores"][bkey].keys() if l != "en" and l in new_b]
        if not target_langs:
            continue
        old512_corrs = eval_bench_corrs(target_langs, geo, old_512["scores"][bkey])
        old1536_corrs = eval_bench_corrs(target_langs, geo, old_1536["scores"][bkey])
        new_corrs = eval_bench_corrs(target_langs, geo, new_b)
        per_lang_diff = {
            l: {
                "old_512": old_512["scores"][bkey][l],
                "old_1536": old_1536["scores"][bkey][l],
                "new_v2": new_b[l],
                "delta_vs_old1536": round(new_b[l] - old_1536["scores"][bkey][l], 2),
            }
            for l in target_langs
        }
        bench_report[bkey] = {
            "n_langs": len(target_langs),
            "langs": target_langs,
            "per_lang_scores": per_lang_diff,
            "old_step6b_512": old512_corrs,
            "old_step7c_1536": old1536_corrs,
            "new_unified_v2": new_corrs,
        }

    # Macro averages across available benchmarks
    avail_benches = list(bench_report.keys())
    macro = {}
    for version in ("old_step6b_512", "old_step7c_1536", "new_unified_v2"):
        macro[version] = {}
        for mk, _ in METRICS:
            rs = [bench_report[b][version]["metrics"][mk]["pearson_r"] for b in avail_benches]
            rhos = [bench_report[b][version]["metrics"][mk]["spearman_rho"] for b in avail_benches]
            pars = [bench_report[b][version]["metrics"][mk]["partial_r_ctrl_fert"] for b in avail_benches]
            macro[version][mk] = {
                "mean_pearson_r": round(float(np.mean(rs)), 4),
                "mean_spearman_rho": round(float(np.mean(rhos)), 4),
                "mean_partial_r_ctrl_fert": round(float(np.mean(pars)), 4),
            }

    payload = {
        "protocol_version": "v2",
        "config_sha256": diag.get("config_sha256", ""),
        "benchmarks_included": avail_benches,
        "source_diag_json": str(DIAG_SUMMARY),
        "gmmlu_full14k_scores": new_scores["gmmlu_full14k"],
        "macro_average": macro,
        "benchmarks": bench_report,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_fig1a_v2(geo, bench_report, macro, OUT_FIG_DIR)

    # Render clean Markdown summary
    md = [
        "# 统一评测协议 v2 下多语言诊断与表 1A 相关性新旧对比",
        "",
        f"> 数据真源：`{OUT_JSON.relative_to(PROJECT_ROOT)}`",
        f"> 协议版本：`v2`（全量零截断、`max_length=8192`、`batch_size=1`、`bf16`；XNLI 5,010×3 换位均值；SIB-200 字母选项 A–G 原始 `acc`；Global-MMLU 优先全量 14,042）",
        f"> 纳入基准：`{', '.join(avail_benches)}`",
        "",
        "## 1. 跨基准宏观平均对比（Old Step 6B 512 vs Old Step 7C 1536 vs New Unified v2）",
        "",
        "| 指标 | Old 6B (`r / ρ / partial`) | Old 7C (`r / ρ / partial`) | **New Unified v2 (`r / ρ / partial`)** |",
        "|---|---|---|---|",
    ]
    for mk, label in METRICS:
        o6 = macro["old_step6b_512"][mk]
        o7 = macro["old_step7c_1536"][mk]
        nv = macro["new_unified_v2"][mk]
        md.append(
            f"| {label} | `{o6['mean_pearson_r']:.4f} / {o6['mean_spearman_rho']:.4f} / {o6['mean_partial_r_ctrl_fert']:.4f}` | "
            f"`{o7['mean_pearson_r']:.4f} / {o7['mean_spearman_rho']:.4f} / {o7['mean_partial_r_ctrl_fert']:.4f}` | "
            f"**`{nv['mean_pearson_r']:.4f} / {nv['mean_spearman_rho']:.4f} / {nv['mean_partial_r_ctrl_fert']:.4f}`** |"
        )

    for bkey in avail_benches:
        br = bench_report[bkey]
        md.extend([
            "",
            f"## 2. 分基准详表：`{bkey.upper()}`（$N={br['n_langs']}$ 目标语）",
            "",
            "| 指标 | Old 7C `r` | **New v2 `r` [95% CI]** | **New v2 `ρ`** | **New v2 `partial r`** | `O_32` vs 该指标 Steiger $p$ (`raw / partial`) |",
            "|---|---:|---|---:|---:|---|",
        ])
        for mk, label in METRICS:
            o7m = br["old_step7c_1536"]["metrics"][mk]
            nvm = br["new_unified_v2"]["metrics"][mk]
            if mk in ("centered_cosine_peak", "raw_cosine_peak", "linear_cka_peak"):
                cmp_d = br["new_unified_v2"]["comparisons"][f"o32_vs_{mk}"]
                st_str = f"`{cmp_d['raw_steiger']['steiger_p']:.4g}` / `{cmp_d['partial_steiger']['steiger_p']:.4g}`"
            else:
                st_str = "—"
            md.append(
                f"| {label} | {o7m['pearson_r']:.4f} | **{nvm['pearson_r']:.4f}** `[{nvm['pearson_ci95'][0]:.3f}, {nvm['pearson_ci95'][1]:.3f}]` | "
                f"**{nvm['spearman_rho']:.4f}** | **{nvm['partial_r_ctrl_fert']:.4f}** | {st_str} |"
            )

    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[rev1203_compare_19lang_corr] Saved -> {OUT_JSON} and {OUT_MD}")


if __name__ == "__main__":
    main()
