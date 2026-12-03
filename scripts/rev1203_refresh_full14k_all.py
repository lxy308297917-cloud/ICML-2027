#!/usr/bin/env python3
"""
Fast CPU refresher for E2, E1 (ch3_metric_correlations.{csv,md}), Table 1A, and all V2 figures
after completing full 14,042-question Global-MMLU for es, id, te, ha (0 clipped).

Ensures 100% exact numerical consistency across:
  - results/rev1203_e2/e2_length_and_weighting.json + docs/E2_LENGTH_AND_WEIGHTING_REPORT.md + fig_e2
  - results/rev1203_e1/e1_mexa_neuronxa_results.json + docs/E1_MEXA_NEURONXA_REPORT.md
  - results/paper_numbers_v2/ch3_metric_correlations.{csv,md}
  - results/rev1203_unified_eval/diag_19lang/table1a_old_vs_new_comparison.json + docs/DIAG_19LANG_UNIFIED_V2_20261203.md
  - results/rev1203_unified_eval/diag_19lang/fig_v2_multibench_{3x4,4x4,4panel_avg,bar,combined_summary}.{png,pdf}

Canonical Global-MMLU benchmark set: 8 target languages (es, fr, id, ar, bn, te, sw, ha) —
ALL 8 now evaluated on full 14,042 questions with n_clipped=0 (upgraded from earlier local 1k
for es/id/te/ha). Also computes gmmlu_10lang (adding de, zh full 14,042) in ch3_metric_correlations.csv.
"""
from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stats_rev1203 as st

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
DIAG_V2_JSON = PROJECT_ROOT / "results" / "rev1203_unified_eval" / "diag_19lang" / "runs" / "qwen3_4b_base_diag" / "summary.json"
STEP9_JSON = PROJECT_ROOT / "results" / "step9" / "step9_spectral_audit_results.json"
E2_JSON = PROJECT_ROOT / "results" / "rev1203_e2" / "e2_length_and_weighting.json"
E2_MD = PROJECT_ROOT / "docs" / "E2_LENGTH_AND_WEIGHTING_REPORT.md"
E2_DIR = PROJECT_ROOT / "results" / "rev1203_e2"
E1_JSON = PROJECT_ROOT / "results" / "rev1203_e1" / "e1_mexa_neuronxa_results.json"
E1_MD = PROJECT_ROOT / "docs" / "E1_MEXA_NEURONXA_REPORT.md"
CH3_CSV = PROJECT_ROOT / "results" / "paper_numbers_v2" / "ch3_metric_correlations.csv"
CH3_MD = PROJECT_ROOT / "results" / "paper_numbers_v2" / "ch3_metric_correlations.md"

TARGET_LANGS = ["es", "fr", "de", "id", "vi", "tr", "ru", "zh", "el", "bg", "ar", "th", "hi", "ur", "bn", "te", "sw", "ha", "yo"]
CANON_GMMLU_8 = ["es", "fr", "id", "ar", "bn", "te", "sw", "ha"]
ALL_GMMLU_10 = ["es", "fr", "de", "id", "zh", "ar", "bn", "te", "sw", "ha"]


def partial_r(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> Tuple[float, float]:
    rx = x - np.polyval(np.polyfit(z, x, 1), z)
    ry = y - np.polyval(np.polyfit(z, y, 1), z)
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return 0.0, 1.0
    r, p = stats.pearsonr(rx, ry)
    return float(r), float(p)


def load_strict_full_v2_scores() -> Tuple[dict, Dict[str, Dict[str, float]], Dict[str, int]]:
    diag = json.loads(DIAG_V2_JSON.read_text(encoding="utf-8"))
    assert diag.get("protocol_version") == "v2", f"Bad protocol_version: {diag.get('protocol_version')}"
    assert int(diag.get("total_n_clipped", -1)) == 0, f"Clipped > 0: {diag.get('total_n_clipped')}"

    scores: Dict[str, Dict[str, float]] = {"belebele": {}, "gmmlu": {}, "gmmlu_10": {}, "sib200": {}, "xnli": {}}
    gmmlu_n: Dict[str, int] = {}
    for key, val in diag["results"].items():
        if ":" not in key:
            continue
        t, lang = key.split(":", 1)
        assert int(val["n_clipped"]) == 0, f"Clipped > 0 in {key}"
        if t == "belebele":
            assert int(val["n_samples"]) == 900
            scores["belebele"][lang] = float(val["acc"])
        elif t == "gmmlu":
            assert int(val["n_samples"]) == 14042, f"Expected 14042 for {key}, got {val['n_samples']}"
            gmmlu_n[lang] = int(val["n_samples"])
            scores["gmmlu_10"][lang] = float(val["acc"])
            if lang in CANON_GMMLU_8 or lang == "en":
                scores["gmmlu"][lang] = float(val["acc"])
        elif t == "sib":
            assert int(val["n_samples"]) == 204
            scores["sib200"][lang] = float(val["acc"])

    for ckey, cval in diag.get("cyclic", {}).items():
        if ckey.startswith("xnli:"):
            lang = ckey.split(":", 1)[1]
            assert int(cval["n_samples"]) == 5010 and int(cval["n_clipped"]) == 0
            scores["xnli"][lang] = float(cval["mean_acc"])

    # Verify ALL 8 canonical Global-MMLU target langs are full 14,042!
    for l in CANON_GMMLU_8:
        assert l in scores["gmmlu"] and gmmlu_n[l] == 14042, f"Missing full 14042 for gmmlu:{l}"
    return diag, scores, gmmlu_n


def refresh_e2(v2_scores: Dict[str, Dict[str, float]]) -> None:
    e2 = json.loads(E2_JSON.read_text(encoding="utf-8"))
    step9 = json.loads(STEP9_JSON.read_text(encoding="utf-8"))["Qwen3-4B"]
    cross_rows = e2["cross_language_length_test"]["per_language"]
    cross_sum = e2["cross_language_length_test"]["summary"]
    within_rows = e2["within_language_length_test"]["per_language"]
    within_sum = e2["within_language_length_test"]["summary"]

    WEIGHT_SCHEMES = [
        ("O_1", "Top-1 only (O_1, sigma^0 k=1)"),
        ("spec_cka_s4", "Linear CKA (sigma^4)"),
        ("spec_sqrt_cka", "Sqrt-CKA (sigma^2)"),
        ("spec_log_ov", "Log-weighted (log(1+sigma^2))"),
        ("O_8", "Equal top-8 (O_8, sigma^0)"),
        ("O_16", "Equal top-16 (O_16, sigma^0)"),
        ("O_32", "Equal top-32 (O_32, sigma^0)"),
        ("O_48", "Equal top-48 (O_48, sigma^0)"),
        ("O_64", "Equal top-64 (O_64, sigma^0)"),
        ("O_erank_var", "Param-free O_erank (var)"),
        ("O_erank_sv", "Param-free O_erank (sv)"),
        ("O_32_nonpar", "O_32 non-parallel (split-half)"),
    ]
    v2_benches = {
        "belebele": [l for l in TARGET_LANGS if l in v2_scores["belebele"]],
        "gmmlu": [l for l in CANON_GMMLU_8],
        "sib200": [l for l in TARGET_LANGS if l in v2_scores["sib200"]],
        "xnli": [l for l in TARGET_LANGS if l in v2_scores["xnli"]],
    }
    weighting_v2 = {}
    for wkey, wlabel in WEIGHT_SCHEMES:
        per_bench = {}
        for bkey, blangs in v2_benches.items():
            x = np.array([step9["metric_peaks"][l][wkey] for l in blangs], dtype=np.float64)
            y = np.array([v2_scores[bkey][l] for l in blangs], dtype=np.float64)
            f = np.array([cross_rows[l]["fertility"] for l in blangs], dtype=np.float64)
            pr, pp = stats.pearsonr(x, y)
            sr, sp = stats.spearmanr(x, y)
            par_r, par_p = partial_r(x, y, f)
            per_bench[bkey] = {
                "n": len(blangs),
                "pearson_r": round(float(pr), 4),
                "pearson_ci95": list(st.fisher_z_ci(float(pr), len(blangs))),
                "pearson_p": round(float(pp), 6),
                "spearman_rho": round(float(sr), 4),
                "partial_r_ctrl_fert": round(float(par_r), 4),
                "partial_p_ctrl_fert": round(float(par_p), 6),
            }
        m3_r = float(np.mean([per_bench[b]["pearson_r"] for b in ("belebele", "gmmlu", "sib200")]))
        m3_rho = float(np.mean([per_bench[b]["spearman_rho"] for b in ("belebele", "gmmlu", "sib200")]))
        m3_par = float(np.mean([per_bench[b]["partial_r_ctrl_fert"] for b in ("belebele", "gmmlu", "sib200")]))
        m4_r = float(np.mean([per_bench[b]["pearson_r"] for b in ("belebele", "gmmlu", "sib200", "xnli")]))
        m4_rho = float(np.mean([per_bench[b]["spearman_rho"] for b in ("belebele", "gmmlu", "sib200", "xnli")]))
        m4_par = float(np.mean([per_bench[b]["partial_r_ctrl_fert"] for b in ("belebele", "gmmlu", "sib200", "xnli")]))
        weighting_v2[wkey] = {
            "label": wlabel,
            "per_benchmark": per_bench,
            "macro_3bench_bel_gmmlu_sib": {"pearson_r": round(m3_r, 4), "spearman_rho": round(m3_rho, 4), "partial_r": round(m3_par, 4)},
            "macro_4bench_all": {"pearson_r": round(m4_r, 4), "spearman_rho": round(m4_rho, 4), "partial_r": round(m4_par, 4)},
            "old_step9_qwen3_4b_macro_4b": step9["macro_4b"].get(wkey),
        }

    e2["date"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S CST")
    e2["gmmlu_full_14042_all8"] = True
    e2["v2_benchmark_n_langs"] = {k: len(v) for k, v in v2_benches.items()}
    e2["weighting_table_v2_qwen3_4b"] = weighting_v2
    E2_JSON.write_text(json.dumps(e2, indent=2, ensure_ascii=False), encoding="utf-8")

    # Re-plot Panel C with refreshed full-14042 V2 weighting
    fert_vec = np.array([cross_rows[l]["fertility"] for l in TARGET_LANGS])
    raw_pk_vec = np.array([cross_rows[l]["raw_cos_peak"] for l in TARGET_LANGS])
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=220)
    ax = axes[0]
    ax.scatter(fert_vec, raw_pk_vec, s=55, color="#dc2626", edgecolors="white", lw=0.7, zorder=3)
    for x, y, l in zip(fert_vec, raw_pk_vec, TARGET_LANGS):
        ax.annotate(l.upper(), (x, y), xytext=(4, 2), textcoords="offset points", fontsize=7.5)
    sl, ic = np.polyfit(fert_vec, raw_pk_vec, 1)
    xl = np.linspace(fert_vec.min(), fert_vec.max(), 50)
    ax.plot(xl, sl * xl + ic, "--", color="#dc2626", lw=1.5)
    cs = cross_sum["raw_cos_peak_vs_fertility"]
    ax.text(0.04, 0.06, f"r = {cs['pearson_r']:+.3f} (p={cs['pearson_p']:.1e})\n$\\rho$ = {cs['spearman_rho']:+.3f}",
            transform=ax.transAxes, fontsize=8.5, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cbd5e1"))
    ax.set_title("(A) Cross-Language: Raw Cosine Peak vs Fertility", fontsize=10, fontweight="bold")
    ax.set_xlabel("Token Fertility (Target / EN tokens)")
    ax.set_ylabel("Raw Cosine Peak (B6)")
    ax.grid(alpha=0.25)

    ax = axes[1]
    idx = np.arange(len(TARGET_LANGS))
    r_b6_raw = [within_rows[l]["B6"]["r_raw_vs_T"] for l in TARGET_LANGS]
    r_b6_nosink = [within_rows[l]["B6"]["r_nosink_vs_T"] for l in TARGET_LANGS]
    w = 0.38
    ax.bar(idx - w / 2, r_b6_raw, w, label="Raw Cosine @ B6", color="#dc2626", alpha=0.85)
    ax.bar(idx + w / 2, r_b6_nosink, w, label="Minus 1D Sink @ B6", color="#059669", alpha=0.85)
    ax.axhline(0, color="#334155", lw=0.8)
    ax.set_xticks(idx)
    ax.set_xticklabels([l.upper() for l in TARGET_LANGS], fontsize=7.5, rotation=45)
    ax.set_title("(B) Within-Language: r(Cosine, Length T) @ B6", fontsize=10, fontweight="bold")
    ax.set_ylabel("Pearson r across 256 sentences")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[2]
    show_keys = ["O_1", "spec_cka_s4", "spec_sqrt_cka", "spec_log_ov", "O_16", "O_32", "O_64"]
    show_lbls = ["O1", "CKA\n(s^4)", "SqrtCKA\n(s^2)", "Log", "O16", "O32", "O64"]
    y4 = [weighting_v2[k]["macro_4bench_all"]["pearson_r"] for k in show_keys]
    y4p = [weighting_v2[k]["macro_4bench_all"]["partial_r"] for k in show_keys]
    x2 = np.arange(len(show_keys))
    ax.bar(x2 - 0.19, y4, 0.36, label="4-Bench Mean r (V2 full)", color="#2563eb", alpha=0.88)
    ax.bar(x2 + 0.19, y4p, 0.36, label="4-Bench Partial r (V2 full)", color="#059669", alpha=0.88)
    for xi, v in zip(x2 - 0.19, y4):
        ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x2)
    ax.set_xticklabels(show_lbls, fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_title("(C) Spectral Weighting on V2 Full Scores (Qwen3-4B)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Macro Mean Correlation")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(E2_DIR / "fig_e2_length_and_weighting.png", bbox_inches="tight", dpi=220)
    fig.savefig(E2_DIR / "fig_e2_length_and_weighting.pdf", bbox_inches="tight")
    plt.close(fig)

    # Rewrite E2 MD report with 100% full 14,042 Global-MMLU
    md = [
        "# E2 报告：句长/分词膨胀率检验与加权方式对比表（Protocol v2 全量零截断终版）",
        "",
        f"- **日期**：{e2['date']}",
        f"- **模型与语料**：`Qwen3-4B`，FLORES-200 dev 20 语 × 256 平行句（`max_length=192`，`bf16`）",
        f"- **V2 能力真源**：`results/rev1203_unified_eval/diag_19lang/runs/qwen3_4b_base_diag/summary.json`（`protocol_version=v2`，`total_n_clipped=0`）",
        f"- **脚本**：`scripts/rev1203_e2_length_and_weighting.py`（全量 14,042 刷新：`scripts/rev1203_refresh_full14k_all.py`）",
        f"- **数据 JSON**：`results/rev1203_e2/e2_length_and_weighting.json`；**图表**：`results/rev1203_e2/fig_e2_length_and_weighting.png`",
        "- **与 EVAL_RULES.md 的偏差与更正**：无。全部 4 基准均使用 V2 全量零截断结果（Belebele 19 语 900 题、Global-MMLU 8 语**全部 14,042 题**——`es/id/te/ha` 已从 HuggingFace `CohereForAI/Global-MMLU` 下载全量替换此前本地 1,000 题、SIB 7 语 204 题 A–G、XNLI 14 语 5,010×3 换位均值）。注：加权对比表仅对已有 V2 分数的 `Qwen3-4B` 重算。",
        "",
        "## 1. 跨语言层面（N=19 目标语）：原始余弦峰值 vs 分词膨胀率 / 句长",
        "",
        "| 关系 | N | Pearson r [95% CI] | p | Spearman ρ | p (ρ) |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for k, label in [
        ("raw_cos_peak_vs_fertility", "Raw Cosine 峰值 vs 分词膨胀率 (fertility)"),
        ("raw_cos_peak_vs_mean_tok_len", "Raw Cosine 峰值 vs 平均 token 句长 T"),
        ("raw_cos_peak_vs_mean_inv_tok_len", "Raw Cosine 峰值 vs 平均 1/T"),
        ("raw_cos_b6_vs_fertility", "Raw Cosine @ B6 vs 分词膨胀率"),
        ("raw_cos_b6_vs_mean_inv_tok_len", "Raw Cosine @ B6 vs 平均 1/T"),
        ("o32_peak_vs_fertility", "对照：O_32 峰值 vs 分词膨胀率"),
    ]:
        c = cross_sum[k]
        md.append(
            f"| {label} | {c['n']} | **{c['pearson_r']:+.4f}** `[{c['pearson_ci95'][0]:+.3f}, {c['pearson_ci95'][1]:+.3f}]` | "
            f"{c['pearson_p']:.2e} | {c['spearman_rho']:+.4f} | {c['spearman_p']:.2e} |"
        )
    md.extend([
        "",
        "## 2. 句内层面（每门语言内 256 句）：逐句原始余弦 vs 句长 T",
        "",
        "| 层 | 条件 | 19 语平均 r(cos, T) | 中位 r | 范围 [min, max] | 19 语平均 ρ(cos, T) | 19 语平均 r(cos, 1/T) | 负相关显著语种数 (p<0.05) |",
        "|---|---|---:|---:|---|---:|---:|---:|",
    ])
    for b_name in ("B6", "B19"):
        ws = within_sum[b_name]
        md.append(
            f"| {b_name} | 原始余弦 (Raw Cosine) | **{ws['mean_r_raw_vs_T']:+.4f}** | {ws['median_r_raw_vs_T']:+.4f} | "
            f"`[{ws['min_r_raw_vs_T']:+.3f}, {ws['max_r_raw_vs_T']:+.3f}]` | {ws['mean_rho_raw_vs_T']:+.4f} | "
            f"{ws['mean_r_raw_vs_invT']:+.4f} | {ws['n_langs_neg_p005_raw']}/19 |"
        )
        md.append(f"| {b_name} | 对照：减 1D sink 方向后 | **{ws['mean_r_nosink_vs_T']:+.4f}** | {ws['median_r_nosink_vs_T']:+.4f} | — | — | — | {ws['n_langs_neg_p005_nosink']}/19 |")
        md.append(f"| {b_name} | 对照：去 token 0 后 | **{ws['mean_r_no0_vs_T']:+.4f}** | — | — | — | — | — |")

    md.extend([
        "",
        "## 3. 奇异值加权方式对比表（Qwen3-4B，V2 全量零截断终版）",
        "",
        "| 加权方式 | Belebele (19) `r / par` | G-MMLU (8, 14k) `r / par` | SIB (7) `r / par` | XNLI (14) `r / par` | **3 主基准均值 `r / ρ / par`** | **4 基准均值 `r / ρ / par`** |",
        "|---|---|---|---|---|---|---|",
    ])
    for wkey, wlabel in WEIGHT_SCHEMES:
        w = weighting_v2[wkey]
        pb = w["per_benchmark"]
        m3 = w["macro_3bench_bel_gmmlu_sib"]
        m4 = w["macro_4bench_all"]
        md.append(
            f"| {wlabel} | `{pb['belebele']['pearson_r']:.4f} / {pb['belebele']['partial_r_ctrl_fert']:.4f}` | "
            f"`{pb['gmmlu']['pearson_r']:.4f} / {pb['gmmlu']['partial_r_ctrl_fert']:.4f}` | "
            f"`{pb['sib200']['pearson_r']:.4f} / {pb['sib200']['partial_r_ctrl_fert']:.4f}` | "
            f"`{pb['xnli']['pearson_r']:.4f} / {pb['xnli']['partial_r_ctrl_fert']:.4f}` | "
            f"`{m3['pearson_r']:.4f} / {m3['spearman_rho']:.4f} / {m3['partial_r']:.4f}` | "
            f"**`{m4['pearson_r']:.4f} / {m4['spearman_rho']:.4f} / {m4['partial_r']:.4f}`** |"
        )
    E2_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("[refresh] E2 refreshed with full 14,042 Global-MMLU.")


def refresh_e1(v2_scores: Dict[str, Dict[str, float]]) -> None:
    e1 = json.loads(E1_JSON.read_text(encoding="utf-8"))
    per_lang_scalars = e1["per_language_scalars"]
    per_lang_curves = e1["per_language_curves"]
    four_model = e1["four_model_belebele_sw_shift0"]
    L = 36

    CH3_METRICS = [
        ("raw_cosine_peak", "Raw Cosine (peak)"),
        ("centered_cosine_peak", "Centered Cosine (peak)"),
        ("linear_cka_peak", "Linear CKA (peak)"),
        ("ov32_parallel_peak", "O_32 parallel (peak)"),
        ("ov32_nonparallel_peak", "O_32 non-parallel (peak)"),
        ("mexa_raw_peak", "MEXA raw (peak, weighted mean)"),
        ("mexa_raw_mean", "MEXA raw (layer mean)"),
        ("mexa_centered_peak", "MEXA centered (peak, weighted mean)"),
        ("mexa_centered_mean", "MEXA centered (layer mean)"),
        ("nasca_raw_mean", "NeuronXA-NASCA raw (layer mean)"),
        ("nasca_raw_peak", "NeuronXA-NASCA raw (peak)"),
        ("nasca_centered_mean", "NeuronXA-NASCA centered (layer mean)"),
        ("nasca_centered_peak", "NeuronXA-NASCA centered (peak)"),
        ("navca_raw_mean", "NeuronXA-NAVCA raw (layer mean)"),
        ("navca_raw_peak", "NeuronXA-NAVCA raw (peak)"),
        ("navca_centered_mean", "NeuronXA-NAVCA centered (layer mean)"),
        ("navca_centered_peak", "NeuronXA-NAVCA centered (peak)"),
        ("fertility", "Simple baseline: Fertility (raw)"),
        ("neg_fertility", "Simple baseline: -Fertility"),
        ("base_logprob_per_tok", "Simple baseline: Base logprob/token"),
        ("base_logprob_per_char", "Simple baseline: Base logprob/char"),
    ]

    benches = {
        "belebele": [l for l in TARGET_LANGS if l in v2_scores["belebele"]],
        "gmmlu": list(CANON_GMMLU_8),
        "gmmlu_10": list(ALL_GMMLU_10),
        "sib200": [l for l in TARGET_LANGS if l in v2_scores["sib200"]],
        "xnli": [l for l in TARGET_LANGS if l in v2_scores["xnli"]],
    }

    csv_rows = []
    bench_results: Dict[str, Dict[str, dict]] = {b: {} for b in benches}

    for bkey, blangs in benches.items():
        y = np.array([v2_scores[bkey][l] for l in blangs], dtype=np.float64)
        fert_v = np.array([per_lang_scalars[l]["fertility"] for l in blangs], dtype=np.float64)
        x_o32 = np.array([per_lang_scalars[l]["ov32_parallel_peak"] for l in blangs], dtype=np.float64)
        rx_o32 = x_o32 - np.polyval(np.polyfit(fert_v, x_o32, 1), fert_v)
        ry = y - np.polyval(np.polyfit(fert_v, y, 1), fert_v)

        for mk, mlabel in CH3_METRICS:
            x = np.array([per_lang_scalars[l][mk] for l in blangs], dtype=np.float64)
            pr, pp = stats.pearsonr(x, y)
            sr, sp = stats.spearmanr(x, y)
            ci_lo, ci_hi = st.fisher_z_ci(float(pr), len(blangs))

            if mk in ("fertility", "neg_fertility"):
                par_r, par_p = float("nan"), float("nan")
                st_raw_p = st.steiger_dependent_corr_test(x_o32, x, y)["steiger_p"]
                st_par_p = float("nan")
            else:
                par_r, par_p = partial_r(x, y, fert_v)
                if mk == "ov32_parallel_peak":
                    st_raw_p, st_par_p = float("nan"), float("nan")
                else:
                    rx = x - np.polyval(np.polyfit(fert_v, x, 1), fert_v)
                    st_raw_p = st.steiger_dependent_corr_test(x_o32, x, y)["steiger_p"]
                    st_par_p = st.steiger_dependent_corr_test(rx_o32, rx, ry)["steiger_p"]

            rec = {
                "metric_key": mk,
                "metric_label": mlabel,
                "benchmark": bkey,
                "n_langs": len(blangs),
                "pearson_r": round(float(pr), 4),
                "ci95_lo": round(float(ci_lo), 4),
                "ci95_hi": round(float(ci_hi), 4),
                "pearson_p": round(float(pp), 6),
                "spearman_rho": round(float(sr), 4),
                "spearman_p": round(float(sp), 6),
                "partial_r_ctrl_fert": "" if math.isnan(par_r) else round(float(par_r), 4),
                "partial_p_ctrl_fert": "" if math.isnan(par_p) else round(float(par_p), 6),
                "steiger_p_vs_o32_raw": "" if math.isnan(st_raw_p) else float(st_raw_p),
                "steiger_p_vs_o32_partial": "" if math.isnan(st_par_p) else float(st_par_p),
            }
            bench_results[bkey][mk] = rec
            csv_rows.append(rec)

    macro_summary = {}
    for mk, mlabel in CH3_METRICS:
        for mname, blist in [("macro_3bench_main", ["belebele", "gmmlu", "sib200"]), ("macro_4bench_all", ["belebele", "gmmlu", "sib200", "xnli"])]:
            rs = [bench_results[b][mk]["pearson_r"] for b in blist]
            rhos = [bench_results[b][mk]["spearman_rho"] for b in blist]
            pars = [bench_results[b][mk]["partial_r_ctrl_fert"] for b in blist if bench_results[b][mk]["partial_r_ctrl_fert"] != ""]
            mrec = {
                "metric_key": mk,
                "metric_label": mlabel,
                "benchmark": mname,
                "n_langs": len(blist),
                "pearson_r": round(float(np.mean(rs)), 4),
                "ci95_lo": "",
                "ci95_hi": "",
                "pearson_p": "",
                "spearman_rho": round(float(np.mean(rhos)), 4),
                "spearman_p": "",
                "partial_r_ctrl_fert": round(float(np.mean(pars)), 4) if pars else "",
                "partial_p_ctrl_fert": "",
                "steiger_p_vs_o32_raw": "",
                "steiger_p_vs_o32_partial": "",
            }
            macro_summary.setdefault(mname, {})[mk] = mrec
            csv_rows.append(mrec)

    fieldnames = [
        "metric_key", "metric_label", "benchmark", "n_langs",
        "pearson_r", "ci95_lo", "ci95_hi", "pearson_p",
        "spearman_rho", "spearman_p",
        "partial_r_ctrl_fert", "partial_p_ctrl_fert",
        "steiger_p_vs_o32_raw", "steiger_p_vs_o32_partial",
    ]
    with CH3_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(csv_rows)

    e1["date"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S CST")
    e1["gmmlu_full_14042_all8"] = True
    e1["gmmlu_full14k_scores"] = {l: v2_scores["gmmlu_10"][l] for l in ALL_GMMLU_10}
    e1["benchmark_correlations"] = bench_results
    e1["macro_summary"] = macro_summary
    E1_JSON.write_text(json.dumps(e1, indent=2, ensure_ascii=False), encoding="utf-8")

    # Authoritative Ch.3 MD
    ch3_md = [
        "# 第 3 章唯一数字真源表：跨语言能力相关性（Protocol v2 全量零截断终版）",
        "",
        "> CSV 真源：`results/paper_numbers_v2/ch3_metric_correlations.csv`",
        "> V2 能力分数真源：`results/rev1203_unified_eval/diag_19lang/runs/qwen3_4b_base_diag/summary.json`（`protocol_version=v2`，`total_n_clipped=0`）",
        "> 全量题数校验：Belebele 19 语全量 900 题；Global-MMLU 规范 8 语（`es/fr/id/ar/bn/te/sw/ha`）**全部 14,042 题**（`es/id/te/ha` 已从 HuggingFace `CohereForAI/Global-MMLU` 补齐全量，CSV 另附含 `de/zh` 的 `gmmlu_10`）；SIB-200 7 语全量 204 题（A–G）；XNLI 14 语全量 5,010×3 换位均值。",
        "",
        "| 指标 | Belebele (19) `r [CI] / par` | G-MMLU (8, 全量 14k) `r [CI] / par` | SIB (7) `r [CI] / par` | XNLI (14) `r [CI] / par` | **3 主基准均值 `r / ρ / par`** | **4 基准均值 `r / ρ / par`** |",
        "|---|---|---|---|---|---|---|",
    ]
    for mk, mlabel in CH3_METRICS:
        cols = []
        for b in ("belebele", "gmmlu", "sib200", "xnli"):
            d = bench_results[b][mk]
            par_s = "—" if d["partial_r_ctrl_fert"] == "" else f"{d['partial_r_ctrl_fert']:.4f}"
            cols.append(f"`{d['pearson_r']:.4f} [{d['ci95_lo']:.2f},{d['ci95_hi']:.2f}] / {par_s}`")
        m3 = macro_summary["macro_3bench_main"][mk]
        m4 = macro_summary["macro_4bench_all"][mk]
        m3p = "—" if m3["partial_r_ctrl_fert"] == "" else f"{m3['partial_r_ctrl_fert']:.4f}"
        m4p = "—" if m4["partial_r_ctrl_fert"] == "" else f"{m4['partial_r_ctrl_fert']:.4f}"
        ch3_md.append(
            f"| {mlabel} | {cols[0]} | {cols[1]} | {cols[2]} | {cols[3]} | "
            f"`{m3['pearson_r']:.4f} / {m3['spearman_rho']:.4f} / {m3p}` | "
            f"**`{m4['pearson_r']:.4f} / {m4['spearman_rho']:.4f} / {m4p}`** |"
        )
    ch3_md.extend([
        "",
        "## 与 O_32 parallel 的 Steiger 显著性检验 p 值（`raw / partial`）",
        "",
        "| 指标 | Belebele (19) | G-MMLU (8, 14k) | SIB (7) | XNLI (14) |",
        "|---|---|---|---|---|",
    ])
    for mk, mlabel in CH3_METRICS:
        if mk == "ov32_parallel_peak":
            continue
        pcols = []
        for b in ("belebele", "gmmlu", "sib200", "xnli"):
            d = bench_results[b][mk]
            pr_s = "—" if d["steiger_p_vs_o32_raw"] == "" else f"{d['steiger_p_vs_o32_raw']:.4g}"
            pp_s = "—" if d["steiger_p_vs_o32_partial"] == "" else f"{d['steiger_p_vs_o32_partial']:.4g}"
            pcols.append(f"`{pr_s} / {pp_s}`")
        ch3_md.append(f"| {mlabel} | {pcols[0]} | {pcols[1]} | {pcols[2]} | {pcols[3]} |")
    CH3_MD.write_text("\n".join(ch3_md) + "\n", encoding="utf-8")

    # Update E1 report MD
    rep = [
        "# E1 报告：MEXA / NeuronXA 复现、简单对照指标与第 3 章统一数字表（全量 14,042 终版）",
        "",
        f"- **日期**：{e1['date']}",
        f"- **模型与语料**：`Qwen3-4B`（`bf16`），FLORES-200 dev 19 目标语（对照 EN）× 256 平行句（`max_length=192`）",
        f"- **V2 能力真源**：`results/rev1203_unified_eval/diag_19lang/runs/qwen3_4b_base_diag/summary.json`（`protocol_version=v2`，`total_n_clipped=0`）",
        "- **脚本**：`scripts/rev1203_e1_mexa_neuronxa_and_ch3_table.py`、`scripts/rev1203_refresh_full14k_all.py`",
        "- **输出文件**：`results/rev1203_e1/e1_mexa_neuronxa_results.json`、`results/rev1203_e1/fig_e1_layerwise_curves.png`、`results/paper_numbers_v2/ch3_metric_correlations.csv`、`results/paper_numbers_v2/ch3_metric_correlations.md`",
        f"- **与 EVAL_RULES.md 的偏差与修正记录**：此前本地仅存 Global-MMLU `es/id/te/ha` 1,000 题子集；现已从 HuggingFace `CohereForAI/Global-MMLU` 下载这 4 门语言全量 `14,042` 题测试集并按 V2（`max_length=8192, bs=1, clip=0`）重新评测完成（`es 60.39%`、`id 58.02%`、`te 40.36%`、`ha 29.82%`，全部 `n_clipped=0`）。至此全部 4 基准均 100% 满足 `EVAL_RULES.md` 全量零截断要求，无任何残留偏差。",
        "",
        "## 1. MEXA 与 NeuronXA 实现公式与出处",
        "",
        "### 1.1 MEXA（Kargaran et al., ACL 2025）",
        "- 出处：Amir Hossein Kargaran, Ali Modarressi, Nafiseh Nikeghbal, Jana Diesner, François Yvon, Hinrich Schütze, *MEXA: Multilingual Evaluation of English-Centric LLMs via Cross-Lingual Alignment*, ACL 2025。",
        "- 句向量：残差流第 $\\ell$ 层输出 $\\mathbf{h}_t^{(\\ell)}$ 按 token 位置加权平均 $\\mathbf{h}^{(\\ell)}(s)=\\frac{\\sum_{t=1}^T t\\cdot \\mathbf{h}_t^{(\\ell)}}{\\sum_{t=1}^T t}$。",
        "- 对齐分（对称弱对齐 / P@1）：$c_{ij}^{(\\ell)}=\\cos(\\mathbf{h}^{(\\ell)}(s_i^{L}),\\mathbf{h}^{(\\ell)}(s_j^{\\text{EN}}))$，",
        "$$\\mu(C^{(\\ell)})=\\frac{1}{n}\\sum_{i=1}^n \\mathbb{I}\\!\\left(c_{ii}^{(\\ell)} > \\max_{j\\neq i}\\{c_{ij}^{(\\ell)}, c_{ji}^{(\\ell)}\\}\\right).$$",
        "",
        "### 1.2 NeuronXA（Huang et al., ACL 2025）",
        "- 出处：Chongxuan Huang, Yongshi Ye, Biao Fu, Qifeng Su, Xiaodong Shi, *From Neurons to Semantics: Evaluating Cross-Linguistic Alignment Capabilities of Large Language Models via Neurons Alignment*, ACL 2025 (arXiv:2507.14900)。",
        "- SwiGLU FFN 门控激活 $a_t^{(\\ell)}=\\text{SiLU}(W_{\\text{gate}}\\tilde{\\mathbf{h}}_t^{(\\ell)})\\in\\mathbb{R}^{d_{\\text{ff}}}$：",
        "  - **NASCA**：$n_t^{(\\ell)}=\\mathbb{I}(a_t^{(\\ell)}>0)$，对有效 token 取平均得到句向量；",
        "  - **NAVCA**：$v_t^{(\\ell)}=|a_t^{(\\ell)}|$，对有效 token 取平均得到句向量；",
        "  - 对齐分使用同一对称弱对齐公式 $\\mu(C^{(\\ell)})$，同时报告原版与按语言去均值版、36 层均值与内部层峰值。",
        "",
        "## 2. 完整相关性结果（与 `results/paper_numbers_v2/ch3_metric_correlations.csv` 完全一致）",
        "",
        *ch3_md[6:],
        "",
        "## 3. 逐层曲线特征（19 语，见 `fig_e1_layerwise_curves.png`）",
        "",
        "| 方法 | 19 语 B6 均值 | 19 语 B19 均值 | 19 语峰值均值 [min, max] | 高资源(FR) vs 低资源(SW) 峰值 |",
        "|---|---:|---:|---|---|",
    ]
    for ckey, clbl in [
        ("mexa_raw", "MEXA 原版"),
        ("mexa_centered", "MEXA 去均值"),
        ("nasca_raw", "NeuronXA-NASCA 原版"),
        ("nasca_centered", "NeuronXA-NASCA 去均值"),
        ("navca_raw", "NeuronXA-NAVCA 原版"),
        ("navca_centered", "NeuronXA-NAVCA 去均值"),
    ]:
        b6_m = float(np.mean([per_lang_curves[l][ckey][6] for l in TARGET_LANGS]))
        b19_m = float(np.mean([per_lang_curves[l][ckey][19] for l in TARGET_LANGS]))
        pks = [max(per_lang_curves[l][ckey][2 : L - 2]) for l in TARGET_LANGS]
        fr_pk = max(per_lang_curves["fr"][ckey][2 : L - 2])
        sw_pk = max(per_lang_curves["sw"][ckey][2 : L - 2])
        rep.append(f"| {clbl} | {b6_m:.4f} | {b19_m:.4f} | {np.mean(pks):.4f} `[{min(pks):.3f}, {max(pks):.3f}]` | `{fr_pk:.3f}` vs `{sw_pk:.3f}` |")

    rep.extend([
        "",
        "## 4. 历史数字差异溯源（补充 3）",
        "",
        "1. **原始余弦（Raw Cosine）相关系数的 4 处历史数字**：",
        "   - `0.427`（精确 `0.4271`）：旧版 Step 7C（`max_length=1536, bs=8`）Belebele 19 语结果（`results/legacy/legacy_step6b_multibench_correlation_unclipped.json`），曾被 T0.1 引用。",
        "   - `0.412`（Belebele）、`0.444`（G-MMLU-1k）与 `0.386`（三基准平均）：12 月 3 日傍晚 V2 预览运行（当时 `max_length=2048` 存在少量截断且 G-MMLU 为 1,000 题子集）。",
        f"   - **V2 全量 14,042 零截断终版**（`max_length=8192, bs=1, clip=0`，写入 `ch3_metric_correlations.csv`）：Belebele **`{bench_results['belebele']['raw_cosine_peak']['pearson_r']:.4f}`**、G-MMLU (8语全量14k) **`{bench_results['gmmlu']['raw_cosine_peak']['pearson_r']:.4f}`**、SIB **`{bench_results['sib200']['raw_cosine_peak']['pearson_r']:.4f}`**、XNLI **`{bench_results['xnli']['raw_cosine_peak']['pearson_r']:.4f}`**；3 主基准均值 **`{macro_summary['macro_3bench_main']['raw_cosine_peak']['pearson_r']:.4f}`**，4 基准均值 **`{macro_summary['macro_4bench_all']['raw_cosine_peak']['pearson_r']:.4f}`**。",
        "2. **O_32 vs 去均值余弦在 Belebele 上的 Steiger p 值（`5e-6` vs `9e-6`）**：",
        "   - `5e-6`（`r1=0.9771 vs r2=0.7828`）：T0.3 验证脚本（`results/rev1203_stats/t03_stats_verification.json`）在旧版 Step 7C（`1536, bs=8`）Belebele 分数上的输出。",
        f"   - **`9e-6`**（精确 `{bench_results['belebele']['centered_cosine_peak']['steiger_p_vs_o32_raw']:.4g}`，`r1=0.9755 vs r2=0.7828`；偏相关 `{bench_results['belebele']['centered_cosine_peak']['steiger_p_vs_o32_partial']:.4g}`）：V2 全量零截断终版值。",
        "",
        "## 5. 4 个代表模型 Belebele-SW `shift=0` 准确率更正（补充 4）",
        "",
        "| 模型 | **V2 `shift=0` 准确率（主指标）** | 样本数 / 截断 | 选 A 比例 | 此前所引 4 换位均值 |",
        "|---|---:|---|---:|---:|",
    ])
    for arm, info in four_model.items():
        rep.append(
            f"| `{arm}` | **{info['shift0_acc']:.2f}%** | {info['n_samples']} / {info['n_clipped']} | {info['slot_a_pct']:.1f}% | {info['cyclic_4shift_mean_acc_prev']:.2f}% |"
        )
    E1_MD.write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("[refresh] E1 + ch3_metric_correlations.{csv,md} refreshed with full 14,042 Global-MMLU.")


def main():
    _, v2_scores, gmmlu_n = load_strict_full_v2_scores()
    print("[refresh] Verified full 14,042 Global-MMLU counts:", gmmlu_n)
    refresh_e2(v2_scores)
    refresh_e1(v2_scores)
    # Also run rev1203_compare_19lang_corr.py and plot_v2_multibench_figures.py
    py = sys.executable
    subprocess.run([py, str(PROJECT_ROOT / "scripts" / "rev1203_compare_19lang_corr.py")], check=True)
    subprocess.run([py, str(PROJECT_ROOT / "scripts" / "plot_v2_multibench_figures.py")], check=True)
    print("[refresh] ALL DONE.")


if __name__ == "__main__":
    main()
