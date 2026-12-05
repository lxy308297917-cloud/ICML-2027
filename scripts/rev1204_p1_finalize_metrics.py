#!/usr/bin/env python3
"""
Rev1204 P1 Finalize: Add PWCCA (Morcos et al., 2018) and Covariance Subspace Distance
(Chang et al., 2022 / Shah et al., 2024) on the exact same 19 languages x 256 FLORES-200
parallel sentences (Qwen3-4B, all 36 layers), and append to Chapter 3 correlation tables.

Metrics added (all evaluated across all 36 layers -> Layer Max & Layer Mean):
  1. PWCCA (99% var & fixed k=32, Morcos et al. 2018):
       Symmetric projection-weighted CCA where canonical correlations rho_i are weighted
       by alpha_i ~ ||h_i^T X_c||_1 (L1 projection weight of original channels onto
       canonical directions h_i), averaged across EN->L and L->EN.
  2. Covariance Subspace Distance (Chang et al., 2022 / Shah et al., 2024):
       - Negated Normalized Bures-Wasserstein Covariance Distance (-d_BW_norm):
           d_BW(Sigma_E, Sigma_L)^2 = tr(Sigma_E) + tr(Sigma_L) - 2 tr((Sigma_E^{1/2} Sigma_L Sigma_E^{1/2})^{1/2}),
           normalized by sqrt(tr(Sigma_E) + tr(Sigma_L)).
       - Negated Normalized Full Gaussian W2 / Frechet Distance (-d_W2_norm):
           d_W2^2 = ||mu_E - mu_L||^2 + d_BW(Sigma_E, Sigma_L)^2,
           normalized by sqrt(||mu_E||^2 + ||mu_L||^2 + tr(Sigma_E) + tr(Sigma_L)).
       - Normalized Frobenius Covariance Cosine Similarity (cov_frob_cos):
           <Sigma_E, Sigma_L>_F / (||Sigma_E||_F ||Sigma_L||_F).
       - Negated Top-32 Grassmannian Geodesic Distance (-d_geo32):
           -sqrt(sum_{i=1}^{32} arccos(sigma_i(V_E^T V_L))^2).

Note: All existing rows in results/paper_numbers_v2/ch3_metric_correlations.csv
(including MEXA all-36 max, O_32 B12-23 mean, SVCCA, NeuronXA, etc.) are preserved
verbatim and augmented with the new metrics.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "16")
os.environ.setdefault("MKL_NUM_THREADS", "16")

import numpy as np
import torch
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rev1203_p1_ch3_tables_and_figs as p1base
import stats_rev1203 as st

ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
PAPER_DIR = ROOT / "results" / "paper_numbers_v2"
CACHE_JSON = PAPER_DIR / "p1_ch3_layerwise_cache.json"
CH3_CSV = PAPER_DIR / "ch3_metric_correlations.csv"
CH3_FINAL_MD = PAPER_DIR / "ch3_metric_correlations_with_pwcca_covdist.md"
REPORT_MD = ROOT / "docs" / "P1_CH3_FINALIZE_REPORT.md"


def pwcca_one_way(
    Xc: np.ndarray, Ux: np.ndarray, Sx: np.ndarray,
    Uy: np.ndarray, Sy: np.ndarray,
    var_thresh: float | None = 0.99, fixed_k: int | None = None,
) -> float:
    """
    Morcos et al. (2018) Projection-Weighted CCA (X -> Y):
      Xc = Ux diag(Sx) Vx^T (shape N x D, already mean-centered).
      1) Truncate to top kx, ky variance components.
      2) M = Ux_k^T Uy_k = A diag(rho) B^T, canonical directions in sample space H = Ux_k @ A (N x m).
      3) alpha_tilde_i = sum_j |<h_i, x_{c,j}>| = ||H[:, i]^T Xc||_1 = ||(A[:, i]^T diag(Sx_k)) Vx_k^T||_1.
      4) PWCCA = sum_i (alpha_tilde_i / sum alpha_tilde) * rho_i.
    """
    if fixed_k is not None:
        kx = min(fixed_k, Ux.shape[1])
        ky = min(fixed_k, Uy.shape[1])
    else:
        assert var_thresh is not None
        vx = np.cumsum(Sx * Sx) / max(float(np.sum(Sx * Sx)), 1e-18)
        vy = np.cumsum(Sy * Sy) / max(float(np.sum(Sy * Sy)), 1e-18)
        kx = max(1, min(int(np.searchsorted(vx, var_thresh) + 1), Ux.shape[1]))
        ky = max(1, min(int(np.searchsorted(vy, var_thresh) + 1), Uy.shape[1]))

    M = Ux[:, :kx].T @ Uy[:, :ky]
    A, rho, _ = np.linalg.svd(M, full_matrices=False)
    rho = np.clip(rho, 0.0, 1.0)
    H = Ux[:, :kx] @ A  # (N, m), orthonormal columns
    proj = H.T @ Xc     # (m, D)
    alpha = np.sum(np.abs(proj), axis=1)
    denom = float(np.sum(alpha))
    if denom < 1e-18:
        return float(np.mean(rho))
    return float(np.dot(alpha / denom, rho))


def pwcca_symmetric(
    X: np.ndarray, Ux: np.ndarray, Sx: np.ndarray,
    Y: np.ndarray, Uy: np.ndarray, Sy: np.ndarray,
    var_thresh: float | None = 0.99, fixed_k: int | None = None,
) -> float:
    Xc = X.astype(np.float64) - X.astype(np.float64).mean(axis=0, keepdims=True)
    Yc = Y.astype(np.float64) - Y.astype(np.float64).mean(axis=0, keepdims=True)
    p1 = pwcca_one_way(Xc, Ux, Sx, Uy, Sy, var_thresh=var_thresh, fixed_k=fixed_k)
    p2 = pwcca_one_way(Yc, Uy, Sy, Ux, Sx, var_thresh=var_thresh, fixed_k=fixed_k)
    return 0.5 * (p1 + p2)


def covariance_subspace_metrics(
    X: np.ndarray, Sx: np.ndarray, Vtx: np.ndarray,
    Y: np.ndarray, Sy: np.ndarray, Vty: np.ndarray,
    k_geo: int = 32,
) -> Dict[str, float]:
    """
    Exact O(N^3) computation of covariance & subspace geometry metrics (Chang et al. 2022 / Shah et al. 2024):
      Sigma_X = (1/N) V_x diag(S_x^2) V_x^T,  Sigma_Y = (1/N) V_y diag(S_y^2) V_y^T.
    """
    N = float(X.shape[0])
    mu_x = X.astype(np.float64).mean(axis=0)
    mu_y = Y.astype(np.float64).mean(axis=0)
    mean_sq = float(np.sum((mu_x - mu_y) ** 2))
    mu_norm_sq = float(np.sum(mu_x ** 2) + np.sum(mu_y ** 2))

    tr_x = float(np.sum(Sx * Sx)) / N
    tr_y = float(np.sum(Sy * Sy)) / N

    # Exact Bures-Wasserstein inner term: tr((Sigma_X^{1/2} Sigma_Y Sigma_X^{1/2})^{1/2})
    # equals (1/N) * sum of singular values of diag(Sx) (Vtx @ Vty.T) diag(Sy)
    cross = Vtx @ Vty.T  # (N, N)
    A = (Sx[:, None] * cross) * Sy[None, :]
    bures_cross = float(np.sum(np.linalg.svd(A, compute_uv=False))) / N
    bw_sq = max(0.0, tr_x + tr_y - 2.0 * bures_cross)
    bw_dist = math.sqrt(bw_sq)
    bw_norm = bw_dist / math.sqrt(max(tr_x + tr_y, 1e-18))

    w2_dist = math.sqrt(max(0.0, mean_sq + bw_sq))
    w2_norm = w2_dist / math.sqrt(max(mu_norm_sq + tr_x + tr_y, 1e-18))

    # Normalized Frobenius Covariance Cosine: <Sigma_X, Sigma_Y>_F / (||Sigma_X||_F ||Sigma_Y||_F)
    # <Sigma_X, Sigma_Y>_F = (1/N^2) * ||A||_F^2 ; ||Sigma_X||_F = (1/N) * sqrt(sum Sx^4)
    inner_f = float(np.sum(A * A))
    norm_x_f = math.sqrt(max(float(np.sum(Sx ** 4)), 1e-18))
    norm_y_f = math.sqrt(max(float(np.sum(Sy ** 4)), 1e-18))
    cov_frob_cos = inner_f / max(norm_x_f * norm_y_f, 1e-18)

    # Top-k Grassmannian Geodesic Distance (Chang et al. 2022 principal angles)
    M_k = Vtx[:k_geo] @ Vty[:k_geo].T
    sv_k = np.clip(np.linalg.svd(M_k, compute_uv=False), 0.0, 1.0)
    angles = np.arccos(sv_k)
    geo32 = math.sqrt(float(np.sum(angles * angles)))

    return {
        "neg_bures_cov_norm": -bw_norm,
        "neg_w2_gauss_norm": -w2_norm,
        "cov_frob_cos": cov_frob_cos,
        "neg_subspace_geo32": -geo32,
    }


def compute_additional_curves(device: str, force: bool = False) -> dict:
    assert CACHE_JSON.exists(), f"Base cache missing: {CACHE_JSON}"
    cache = json.loads(CACHE_JSON.read_text(encoding="utf-8"))
    new_keys = ("pwcca_99", "pwcca_k32", "neg_bures_cov_norm", "neg_w2_gauss_norm", "cov_frob_cos", "neg_subspace_geo32")

    already = all(all(k in cache["curves"][l] for k in new_keys) for l in p1base.TARGET_LANGS)
    if already and not force:
        print("[P1-fin] Additional PWCCA & Covariance Distance curves already in cache.", flush=True)
        return cache

    t0 = time.time()
    flores = p1base.load_flores(256)
    print(f"[P1-fin] Computing PWCCA & Covariance Subspace Distance on {device} (20 langs x 256 FLORES) ...", flush=True)
    tok = AutoTokenizer.from_pretrained(p1base.MODEL_PATH, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if device == "cpu":
        torch.set_num_threads(24)
        model = AutoModelForCausalLM.from_pretrained(p1base.MODEL_PATH, dtype=torch.bfloat16, local_files_only=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            p1base.MODEL_PATH, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
        )
    model.eval()
    L = model.config.num_hidden_layers

    en_states = p1base.extract_residual_means(model, tok, flores["en"], batch_size=16 if device != "cpu" else 8)
    en_svds = [p1base.svd_decomp(en_states[b]) for b in range(L)]
    print(f"  [en] extracted + SVD in {time.time()-t0:.1f}s", flush=True)

    for lang in p1base.TARGET_LANGS:
        tl0 = time.time()
        st_l = p1base.extract_residual_means(model, tok, flores[lang], batch_size=16 if device != "cpu" else 8)
        extra = {k: [] for k in new_keys}
        for b in range(L):
            X = st_l[b]
            Y = en_states[b]
            Ux, Sx, Vtx = p1base.svd_decomp(X)
            Uy, Sy, Vty = en_svds[b]
            extra["pwcca_99"].append(round(pwcca_symmetric(X, Ux, Sx, Y, Uy, Sy, var_thresh=0.99), 6))
            extra["pwcca_k32"].append(round(pwcca_symmetric(X, Ux, Sx, Y, Uy, Sy, var_thresh=None, fixed_k=32), 6))
            cm = covariance_subspace_metrics(X, Sx, Vtx, Y, Sy, Vty, k_geo=32)
            for ck, cv in cm.items():
                extra[ck].append(round(cv, 6))
        cache["curves"][lang].update(extra)
        print(
            f"  [{lang}] {time.time()-tl0:.1f}s | PWCCA99(max/mean)={max(extra['pwcca_99']):.3f}/{np.mean(extra['pwcca_99']):.3f} | "
            f"-BW(max/mean)={max(extra['neg_bures_cov_norm']):.3f}/{np.mean(extra['neg_bures_cov_norm']):.3f} | "
            f"CovCos(max/mean)={max(extra['cov_frob_cos']):.3f}/{np.mean(extra['cov_frob_cos']):.3f}",
            flush=True,
        )
        del st_l

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cache["updated_pwcca_covdist_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S CST")
    CACHE_JSON.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[P1-fin] Updated {CACHE_JSON} in {time.time()-t0:.1f}s", flush=True)
    return cache


def update_tables_and_report(cache: dict) -> None:
    _, v2_scores = p1base.load_strict_full_v2_scores()
    e1 = json.loads(p1base.E1_JSON.read_text(encoding="utf-8"))
    e1_scalars = e1["per_language_scalars"]
    lw_curves = cache["curves"]

    scalars: Dict[str, Dict[str, float]] = {}
    for lang in p1base.TARGET_LANGS:
        lc = lw_curves[lang]
        scalars[lang] = {
            "o32_max": float(max(lc["o32"])),
            "fertility": float(e1_scalars[lang]["fertility"]),
            "pwcca_99_max": float(max(lc["pwcca_99"])),
            "pwcca_99_mean": float(np.mean(lc["pwcca_99"])),
            "pwcca_k32_max": float(max(lc["pwcca_k32"])),
            "pwcca_k32_mean": float(np.mean(lc["pwcca_k32"])),
            "neg_bures_cov_norm_max": float(max(lc["neg_bures_cov_norm"])),
            "neg_bures_cov_norm_mean": float(np.mean(lc["neg_bures_cov_norm"])),
            "neg_w2_gauss_norm_max": float(max(lc["neg_w2_gauss_norm"])),
            "neg_w2_gauss_norm_mean": float(np.mean(lc["neg_w2_gauss_norm"])),
            "cov_frob_cos_max": float(max(lc["cov_frob_cos"])),
            "cov_frob_cos_mean": float(np.mean(lc["cov_frob_cos"])),
            "neg_subspace_geo32_max": float(max(lc["neg_subspace_geo32"])),
            "neg_subspace_geo32_mean": float(np.mean(lc["neg_subspace_geo32"])),
        }

    NEW_SPECS = [
        ("pwcca_99_max", "PWCCA (99% var)", "Layer Max (all 36)", "main"),
        ("pwcca_99_mean", "PWCCA (99% var)", "Layer Mean (all 36)", "main"),
        ("pwcca_k32_max", "PWCCA (k=32)", "Layer Max (all 36)", "appendix"),
        ("pwcca_k32_mean", "PWCCA (k=32)", "Layer Mean (all 36)", "appendix"),
        ("neg_bures_cov_norm_max", "Cov Dist: -Bures-Wasserstein (norm)", "Layer Max (all 36)", "main"),
        ("neg_bures_cov_norm_mean", "Cov Dist: -Bures-Wasserstein (norm)", "Layer Mean (all 36)", "main"),
        ("neg_w2_gauss_norm_max", "Cov+Mean Dist: -Gaussian W2 (norm)", "Layer Max (all 36)", "main"),
        ("neg_w2_gauss_norm_mean", "Cov+Mean Dist: -Gaussian W2 (norm)", "Layer Mean (all 36)", "main"),
        ("cov_frob_cos_max", "Cov Sim: Frobenius Cosine", "Layer Max (all 36)", "appendix"),
        ("cov_frob_cos_mean", "Cov Sim: Frobenius Cosine", "Layer Mean (all 36)", "appendix"),
        ("neg_subspace_geo32_max", "Subspace Dist: -Grassmann Geodesic (k=32)", "Layer Max (all 36)", "appendix"),
        ("neg_subspace_geo32_mean", "Subspace Dist: -Grassmann Geodesic (k=32)", "Layer Mean (all 36)", "appendix"),
    ]

    v2_benches = {
        "belebele": [l for l in p1base.TARGET_LANGS if l in v2_scores["belebele"]],
        "gmmlu": [l for l in p1base.CANON_GMMLU_8],
        "sib200": [l for l in p1base.TARGET_LANGS if l in v2_scores["sib200"]],
        "xnli": [l for l in p1base.TARGET_LANGS if l in v2_scores["xnli"]],
        "gmmlu_10": [l for l in p1base.ALL_GMMLU_10],
    }

    new_rows = []
    corr_new: Dict[str, Dict[str, dict]] = {}
    for mkey, mname, lagg, role in NEW_SPECS:
        corr_new[mkey] = {}
        for bkey, blangs in v2_benches.items():
            x = np.array([scalars[l][mkey] for l in blangs], dtype=np.float64)
            y = np.array([v2_scores[bkey][l] for l in blangs], dtype=np.float64)
            f = np.array([scalars[l]["fertility"] for l in blangs], dtype=np.float64)
            o = np.array([scalars[l]["o32_max"] for l in blangs], dtype=np.float64)
            pr, pp = stats.pearsonr(x, y)
            sr, sp = stats.spearmanr(x, y)
            ci_lo, ci_hi = st.fisher_z_ci(float(pr), len(blangs))
            par_r, _ = p1base.partial_r(x, y, f)
            st_res = st.steiger_dependent_corr_test(o, x, y)
            st_z = float(st_res["steiger_z"])
            st_p = float(2.0 * stats.norm.sf(abs(st_z)))
            rec = {
                "metric_key": mkey,
                "metric_name": mname,
                "layer_agg": lagg,
                "table_role": role,
                "benchmark": bkey,
                "n": len(blangs),
                "pearson_r": round(float(pr), 4),
                "ci95_lo": round(float(ci_lo), 4),
                "ci95_hi": round(float(ci_hi), 4),
                "pearson_p": round(float(pp), 8),
                "spearman_rho": round(float(sr), 4),
                "spearman_p": round(float(sp), 8),
                "partial_r_ctrl_fert": round(float(par_r), 4),
                "steiger_z_vs_o32": round(float(st_z), 4),
                "steiger_p_vs_o32": f"{st_p:.3e}",
            }
            corr_new[mkey][bkey] = rec
            new_rows.append(rec)

        for mac_name, mac_keys in [
            ("macro_3bench_main", ("belebele", "gmmlu", "sib200")),
            ("macro_4bench_all", ("belebele", "gmmlu", "sib200", "xnli")),
        ]:
            mr = float(np.mean([corr_new[mkey][b]["pearson_r"] for b in mac_keys]))
            mrho = float(np.mean([corr_new[mkey][b]["spearman_rho"] for b in mac_keys]))
            mpar = float(np.mean([corr_new[mkey][b]["partial_r_ctrl_fert"] for b in mac_keys]))
            rec_m = {
                "metric_key": mkey,
                "metric_name": mname,
                "layer_agg": lagg,
                "table_role": role,
                "benchmark": mac_name,
                "n": len(mac_keys),
                "pearson_r": round(mr, 4),
                "ci95_lo": "",
                "ci95_hi": "",
                "pearson_p": "",
                "spearman_rho": round(mrho, 4),
                "spearman_p": "",
                "partial_r_ctrl_fert": round(mpar, 4),
                "steiger_z_vs_o32": "",
                "steiger_p_vs_o32": "",
            }
            corr_new[mkey][mac_name] = rec_m
            new_rows.append(rec_m)

    # Read existing CSV, strip any prior copies of NEW_SPECS keys, append new_rows cleanly
    new_key_set = {x[0] for x in NEW_SPECS}
    with CH3_CSV.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames)
        existing_rows = [r for r in reader if r["metric_key"] not in new_key_set]

    all_rows = existing_rows + new_rows
    with CH3_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    # Index all rows for Markdown summary
    by_mk: Dict[str, Dict[str, dict]] = {}
    for r in all_rows:
        by_mk.setdefault(r["metric_key"], {})[r["benchmark"]] = r

    def _f(v):
        if v == "" or v is None:
            return "—"
        return f"{float(v):+.3f}"

    def _p(v):
        if v == "" or v is None:
            return "—"
        val = float(v)
        return "<1e-4" if val < 1e-4 else f"{val:.3f}"

    lines = [
        "# P1 第 3 章指标补全报告（PWCCA + 协方差子空间距离 + MEXA 全层 Max + O32 B12–23 Mean）",
        "",
        f"- 更新时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S CST')}",
        "- 数据与评测：Qwen3-4B，19 种目标语言 × 256 条 FLORES-200 平行句，全 36 层；下游分数严格来自 V2 协议（Belebele N=19 / G-MMLU N=8 全量 14,042 / SIB-200 N=7 / XNLI N=14 3循环全量 5,010，clip=0）。",
        "- 单一数据源：`results/paper_numbers_v2/ch3_metric_correlations.csv`。",
        "",
        "## 1. 新增基线（PWCCA & 协方差子空间距离）vs O_32 对照（3 基准宏平均 & 4 基准分项）",
        "",
        "| 度量 | 层汇总 | Belebele (N=19) r / ρ / par / p_St | G-MMLU (N=8) r / ρ / par / p_St | SIB-200 (N=7) r / ρ / par / p_St | XNLI (N=14) r / ρ / par / p_St | 3-Bench 宏均 r / ρ / par |",
        "|---|---|---|---|---|---|---|",
    ]
    show_order = [
        "o32_max",
        "o32_mean_b12_23",
        "o32_mean_all36",
        "mexa_orig_mean",
        "mexa_orig_max",
        "nasca_orig_mean",
        "navca_orig_mean",
        "svcca_99_max",
        "svcca_99_mean",
        "pwcca_99_max",
        "pwcca_99_mean",
        "pwcca_k32_max",
        "pwcca_k32_mean",
        "neg_bures_cov_norm_max",
        "neg_bures_cov_norm_mean",
        "neg_w2_gauss_norm_max",
        "neg_w2_gauss_norm_mean",
        "cov_frob_cos_max",
        "cov_frob_cos_mean",
        "neg_subspace_geo32_max",
        "neg_subspace_geo32_mean",
    ]
    for mk in show_order:
        if mk not in by_mk:
            continue
        m_info = by_mk[mk]["belebele"]
        cells = []
        for bk in ("belebele", "gmmlu", "sib200", "xnli"):
            r = by_mk[mk][bk]
            cells.append(f"{_f(r['pearson_r'])} / {_f(r['spearman_rho'])} / {_f(r['partial_r_ctrl_fert'])} / {_p(r['steiger_p_vs_o32'])}")
        m3 = by_mk[mk]["macro_3bench_main"]
        lines.append(
            f"| {m_info['metric_name']} | {m_info['layer_agg']} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | "
            f"{_f(m3['pearson_r'])} / {_f(m3['spearman_rho'])} / {_f(m3['partial_r_ctrl_fert'])} |"
        )

    lines += [
        "",
        "## 2. P1 三项核对清单",
        "",
        "1. **MEXA 全层最大（不排除首尾层）**：`mexa_orig_max` 在全 36 层取 max（已在 `ch3_metric_correlations.csv` 中，3-Bench 宏均 r = "
        f"{_f(by_mk['mexa_orig_max']['macro_3bench_main']['pearson_r'])}，对比默认 36 层平均 `mexa_orig_mean` r = {_f(by_mk['mexa_orig_mean']['macro_3bench_main']['pearson_r'])}）。",
        "2. **O_32 核心 B12–23 平均**：`o32_mean_b12_23` 已在 `ch3_metric_correlations.csv` 中（Belebele r = "
        f"{_f(by_mk['o32_mean_b12_23']['belebele']['pearson_r'])}, G-MMLU r = {_f(by_mk['o32_mean_b12_23']['gmmlu']['pearson_r'])}, "
        f"SIB-200 r = {_f(by_mk['o32_mean_b12_23']['sib200']['pearson_r'])}, XNLI r = {_f(by_mk['o32_mean_b12_23']['xnli']['pearson_r'])}）。",
        "3. **SVCCA、PWCCA 与协方差子空间距离**：均在同一 19 语 × 256 FLORES 平行句 × 全 36 层计算并写入 `ch3_metric_correlations.csv`。",
        "",
        "## 3. 协议偏差声明",
        "",
        "- 无偏差：完全遵循 `EVAL_RULES.md` V2 协议（`clip=0`，全量数据集，非平行 O32 保持移除状态）。",
    ]
    md_text = "\n".join(lines) + "\n"
    CH3_FINAL_MD.write_text(md_text, encoding="utf-8")
    REPORT_MD.write_text(md_text, encoding="utf-8")
    print(f"[P1-fin] Wrote {CH3_CSV}, {CH3_FINAL_MD}, {REPORT_MD}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cache = compute_additional_curves(device=args.device, force=args.force)
    update_tables_and_report(cache)


if __name__ == "__main__":
    main()
