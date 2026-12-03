#!/usr/bin/env python3
"""
Rev1203 P1: Finalize Chapter 3 Correlation Tables & Figures (EVAL_RULES.md Protocol v2).

Computes full 36-layer residual geometry on the exact 19 target languages x 256 FLORES-200
parallel sentences (Qwen3-4B):
  - Raw Cosine (all 36 layers -> Layer Max [all 36])
  - Centered Cosine (all 36 layers -> Layer Max [all 36])
  - Unbiased Linear CKA (all 36 layers -> Layer Max [all 36])
  - SVCCA (Raghu et al., 2017; NeuronXA appendix baseline):
      * Standard 99%-variance SVD + CCA (Layer Max [all 36] & Layer Mean [all 36])
      * Parity k=32 SVD + CCA (Layer Max & Layer Mean; logged to inspect N=256 rank-saturation)
  - O_32 (Ours, parallel):
      * Layer Max [all 36] (primary)
      * All 36 Layers Mean (parity with layer-mean baselines)
      * Core B12-23 Mean (parity with core-region summary)

Combines with cached 36-layer curves from E1 (results/rev1203_e1/e1_mexa_neuronxa_results.json):
  - MEXA (position-weighted, orig): Layer Mean [all 36, default] & Layer Max [all 36, NO edge exclusion!]
  - NeuronXA-NASCA (orig): Layer Mean [all 36, default] & Layer Max [all 36]
  - NeuronXA-NAVCA (orig): Layer Mean [all 36, default] & Layer Max [all 36]
  - Appendix de-meaned MEXA / NASCA / NAVCA (both Layer Mean & Layer Max [all 36])
  - Simple controls: -Fertility, Base logprob/tok, Base logprob/char

Strictly REMOVES non-parallel O_32 from ALL tables and ALL figures.

Outputs:
  - results/paper_numbers_v2/p1_ch3_layerwise_cache.json
  - results/paper_numbers_v2/ch3_metric_correlations.csv
  - results/paper_numbers_v2/ch3_metric_correlations.md
  - results/paper_numbers_v2/ch3_metric_correlations_appendix.md
  - results/rev1203_e2/fig_e2_length_and_weighting.{png,pdf}
  - results/rev1203_e2/fig_e2_within_lang_b19_appendix.{png,pdf}
  - results/rev1203_unified_eval/diag_19lang/fig_v2_main_1x4_avg.{png,pdf}
  - results/rev1203_unified_eval/diag_19lang/fig_v2_appendix_4x4.{png,pdf}
  - docs/P1_CH3_TABLES_AND_FIGS_REPORT.md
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

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stats_rev1203 as st

ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
MODEL_PATH = "/data0/users/lixiaoyang/models/Qwen3-4B"
FLORES_DIR = Path("/data1/lixiaoyang/datasets/flores200-meta-20261031/flores200_dataset/dev")
DIAG_V2_JSON = ROOT / "results" / "rev1203_unified_eval" / "diag_19lang" / "runs" / "qwen3_4b_base_diag" / "summary.json"
E1_JSON = ROOT / "results" / "rev1203_e1" / "e1_mexa_neuronxa_results.json"
E2_JSON = ROOT / "results" / "rev1203_e2" / "e2_length_and_weighting.json"
LEGACY_GEO_JSON = ROOT / "results" / "legacy" / "legacy_step6b_multibench_correlation_unclipped.json"

PAPER_DIR = ROOT / "results" / "paper_numbers_v2"
CACHE_JSON = PAPER_DIR / "p1_ch3_layerwise_cache.json"
CH3_CSV = PAPER_DIR / "ch3_metric_correlations.csv"
CH3_MAIN_MD = PAPER_DIR / "ch3_metric_correlations.md"
CH3_APP_MD = PAPER_DIR / "ch3_metric_correlations_appendix.md"
E2_DIR = ROOT / "results" / "rev1203_e2"
DIAG_DIR = ROOT / "results" / "rev1203_unified_eval" / "diag_19lang"
REPORT_MD = ROOT / "docs" / "P1_CH3_TABLES_AND_FIGS_REPORT.md"

LANG_META = [
    ("en", "eng_Latn", "English"),
    ("es", "spa_Latn", "Spanish"),
    ("fr", "fra_Latn", "French"),
    ("de", "deu_Latn", "German"),
    ("id", "ind_Latn", "Indonesian"),
    ("vi", "vie_Latn", "Vietnamese"),
    ("tr", "tur_Latn", "Turkish"),
    ("ru", "rus_Cyrl", "Russian"),
    ("zh", "zho_Hans", "Chinese"),
    ("el", "ell_Grek", "Greek"),
    ("bg", "bul_Cyrl", "Bulgarian"),
    ("ar", "arb_Arab", "Arabic"),
    ("th", "tha_Thai", "Thai"),
    ("hi", "hin_Deva", "Hindi"),
    ("ur", "urd_Arab", "Urdu"),
    ("bn", "ben_Beng", "Bengali"),
    ("te", "tel_Telu", "Telugu"),
    ("sw", "swh_Latn", "Swahili"),
    ("ha", "hau_Latn", "Hausa"),
    ("yo", "yor_Latn", "Yoruba"),
]
TARGET_LANGS = [x[0] for x in LANG_META if x[0] != "en"]
CANON_GMMLU_8 = ["es", "fr", "id", "ar", "bn", "te", "sw", "ha"]
ALL_GMMLU_10 = ["es", "fr", "de", "id", "zh", "ar", "bn", "te", "sw", "ha"]

TIER_COLORS = {
    "high_latin": "#1d4ed8",
    "high_nonlatin": "#0284c7",
    "mid_latin": "#0f766e",
    "mid_nonlatin": "#059669",
    "low_nonlatin": "#d97706",
    "low_latin": "#dc2626",
    "ultralow_latin": "#7c2d12",
}
TIER_LABELS = {
    "high_latin": "High (Latin)",
    "high_nonlatin": "High (Non-Latin)",
    "mid_latin": "Mid (Latin)",
    "mid_nonlatin": "Mid (Non-Latin)",
    "low_nonlatin": "Low (Non-Latin)",
    "low_latin": "Low (Latin)",
    "ultralow_latin": "Ultra-Low (Latin)",
}


def load_flores(n: int = 256) -> Dict[str, List[str]]:
    out = {}
    for short, code, _ in LANG_META:
        p = FLORES_DIR / f"{code}.dev"
        lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        out[short] = lines[:n]
    return out


def load_strict_full_v2_scores() -> Tuple[dict, Dict[str, Dict[str, float]]]:
    diag = json.loads(DIAG_V2_JSON.read_text(encoding="utf-8"))
    assert diag.get("protocol_version") == "v2", f"Bad protocol_version: {diag.get('protocol_version')}"
    assert int(diag.get("total_n_clipped", -1)) == 0, f"Clipped > 0: {diag.get('total_n_clipped')}"

    scores: Dict[str, Dict[str, float]] = {"belebele": {}, "gmmlu": {}, "gmmlu_10": {}, "sib200": {}, "xnli": {}}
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

    for l in CANON_GMMLU_8:
        assert l in scores["gmmlu"], f"Missing full 14042 gmmlu:{l}"
    return diag, scores


def partial_r(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> Tuple[float, float]:
    rx = x - np.polyval(np.polyfit(z, x, 1), z)
    ry = y - np.polyval(np.polyfit(z, y, 1), z)
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return 0.0, 1.0
    r, p = stats.pearsonr(rx, ry)
    return float(r), float(p)


def row_cosine_mean(X: np.ndarray, Y: np.ndarray, center: bool = False) -> float:
    A = X.astype(np.float64)
    B = Y.astype(np.float64)
    if center:
        A = A - A.mean(axis=0, keepdims=True)
        B = B - B.mean(axis=0, keepdims=True)
    na = np.linalg.norm(A, axis=1).clip(min=1e-12)
    nb = np.linalg.norm(B, axis=1).clip(min=1e-12)
    return float(np.mean(np.sum(A * B, axis=1) / (na * nb)))


def unbiased_linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Song et al. (2012) / Kornblith et al. (2019) unbiased HSIC linear CKA."""
    A = X.astype(np.float64)
    B = Y.astype(np.float64)
    K = A @ A.T
    L = B @ B.T
    n = K.shape[0]
    np.fill_diagonal(K, 0.0)
    np.fill_diagonal(L, 0.0)
    ones = np.ones(n, dtype=np.float64)

    def u_hsic(M1: np.ndarray, M2: np.ndarray) -> float:
        s1 = float(np.sum(M1 * M2))
        s2 = float((M1.sum()) * (M2.sum())) / ((n - 1) * (n - 2))
        s3 = 2.0 * float(np.dot(M1 @ ones, M2 @ ones)) / (n - 2)
        return (s1 + s2 - s3) / (n * (n - 3))

    hxy = u_hsic(K, L)
    hxx = u_hsic(K, K)
    hyy = u_hsic(L, L)
    denom = math.sqrt(max(hxx * hyy, 1e-18))
    return float(hxy / denom)


def svd_decomp(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centered thin SVD: Xc = U diag(S) Vt, returning (U, S, Vt) in float64."""
    Xc = X.astype(np.float64)
    Xc = Xc - Xc.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    return U, S, Vt


def o32_from_svd(Vt_x: np.ndarray, Vt_y: np.ndarray, k: int = 32) -> float:
    Vx = Vt_x[:k].T  # (D, k)
    Vy = Vt_y[:k].T  # (D, k)
    M = Vx.T @ Vy
    return float(np.sum(M * M) / k)


def svcca_from_svd(
    Ux: np.ndarray, Sx: np.ndarray, Uy: np.ndarray, Sy: np.ndarray,
    var_thresh: float | None = 0.99, fixed_k: int | None = None
) -> Tuple[float, int, int]:
    """
    Raghu et al. (2017) SVCCA on (N, D) centered matrices using thin SVD U, S:
      - Retain top k_x, k_y singular components capturing var_thresh of variance (or fixed_k).
      - Because columns of U[:, :k] are already orthonormal and mean-zero, the exact
        CCA canonical correlations are the singular values of U_x[:, :k_x]^T U_y[:, :k_y].
      - SVCCA score = mean of canonical correlations.
    """
    if fixed_k is not None:
        kx = min(fixed_k, Ux.shape[1])
        ky = min(fixed_k, Uy.shape[1])
    else:
        assert var_thresh is not None
        vx = np.cumsum(Sx * Sx) / max(float(np.sum(Sx * Sx)), 1e-18)
        vy = np.cumsum(Sy * Sy) / max(float(np.sum(Sy * Sy)), 1e-18)
        kx = int(np.searchsorted(vx, var_thresh) + 1)
        ky = int(np.searchsorted(vy, var_thresh) + 1)
        kx = max(1, min(kx, Ux.shape[1]))
        ky = max(1, min(ky, Uy.shape[1]))
    svals = np.linalg.svd(Ux[:, :kx].T @ Uy[:, :ky], compute_uv=False)
    svals = np.clip(svals, 0.0, 1.0)
    return float(np.mean(svals)), kx, ky


@torch.no_grad()
def extract_residual_means(model, tokenizer, texts: List[str], batch_size: int = 16, max_length: int = 192) -> np.ndarray:
    device = next(model.parameters()).device
    L = model.config.num_hidden_layers
    D = model.config.hidden_size
    N = len(texts)
    out = np.zeros((L, N, D), dtype=np.float32)
    for s in range(0, N, batch_size):
        batch = texts[s : s + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(device)
        attn = enc["attention_mask"]
        mask_f = attn.unsqueeze(-1).float()
        denom = mask_f.sum(dim=1).clamp(min=1.0)
        res = model(**enc, output_hidden_states=True, use_cache=False)
        for b in range(L):
            hs = res.hidden_states[b + 1].float()
            out[b, s : s + len(batch)] = ((hs * mask_f).sum(dim=1) / denom).cpu().numpy()
        del enc, res
    return out


def compute_or_load_layerwise_cache(device: str, force: bool = False) -> dict:
    if CACHE_JSON.exists() and not force:
        print(f"[P1] Loading cached 36-layer geometry from {CACHE_JSON}", flush=True)
        return json.loads(CACHE_JSON.read_text(encoding="utf-8"))

    t0 = time.time()
    flores = load_flores(256)
    print(f"[P1] Extracting 36-layer residual states on {device} for 20 langs x 256 FLORES ...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if device == "cpu":
        torch.set_num_threads(32)
        model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16, local_files_only=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
        )
    model.eval()
    L = model.config.num_hidden_layers

    en_states = extract_residual_means(model, tok, flores["en"], batch_size=16 if device != "cpu" else 8)
    en_svds = [svd_decomp(en_states[b]) for b in range(L)]
    print(f"  [en] extracted + SVD in {time.time()-t0:.1f}s", flush=True)

    curves: Dict[str, Dict[str, List[float]]] = {}
    svcca_ranks: Dict[str, Dict[str, List[int]]] = {}
    for lang in TARGET_LANGS:
        tl0 = time.time()
        st_l = extract_residual_means(model, tok, flores[lang], batch_size=16 if device != "cpu" else 8)
        c = {
            "raw_cosine": [],
            "centered_cosine": [],
            "linear_cka": [],
            "o32": [],
            "svcca_99": [],
            "svcca_95": [],
            "svcca_90": [],
            "svcca_k32": [],
        }
        rk99, rk95, rk90 = [], [], []
        for b in range(L):
            X = st_l[b]
            Y = en_states[b]
            Ux, Sx, Vtx = svd_decomp(X)
            Uy, Sy, Vty = en_svds[b]
            c["raw_cosine"].append(round(row_cosine_mean(X, Y, center=False), 6))
            c["centered_cosine"].append(round(row_cosine_mean(X, Y, center=True), 6))
            c["linear_cka"].append(round(unbiased_linear_cka(X, Y), 6))
            c["o32"].append(round(o32_from_svd(Vtx, Vty, k=32), 6))
            v99, kx99, _ = svcca_from_svd(Ux, Sx, Uy, Sy, var_thresh=0.99)
            v95, kx95, _ = svcca_from_svd(Ux, Sx, Uy, Sy, var_thresh=0.95)
            v90, kx90, _ = svcca_from_svd(Ux, Sx, Uy, Sy, var_thresh=0.90)
            vk32, _, _ = svcca_from_svd(Ux, Sx, Uy, Sy, var_thresh=None, fixed_k=32)
            c["svcca_99"].append(round(v99, 6))
            c["svcca_95"].append(round(v95, 6))
            c["svcca_90"].append(round(v90, 6))
            c["svcca_k32"].append(round(vk32, 6))
            rk99.append(kx99)
            rk95.append(kx95)
            rk90.append(kx90)
        curves[lang] = c
        svcca_ranks[lang] = {"k99": rk99, "k95": rk95, "k90": rk90}
        print(
            f"  [{lang}] {time.time()-tl0:.1f}s | O32(max/mean/mid)={max(c['o32']):.3f}/{np.mean(c['o32']):.3f}/{np.mean(c['o32'][12:24]):.3f} | "
            f"SVCCA99(max/mean)={max(c['svcca_99']):.3f}/{np.mean(c['svcca_99']):.3f} (med k99={int(np.median(rk99))}) | "
            f"SVCCAk32(max/mean)={max(c['svcca_k32']):.3f}/{np.mean(c['svcca_k32']):.3f}",
            flush=True,
        )
        del st_l

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cache = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
        "model": MODEL_PATH,
        "n_sentences": 256,
        "n_layers": L,
        "curves": curves,
        "svcca_ranks": svcca_ranks,
    }
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_JSON.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[P1] Saved 36-layer cache -> {CACHE_JSON} ({time.time()-t0:.1f}s)", flush=True)
    return cache


def smart_annotate_custom(ax, xs, ys, labels, extra_manual=None):
    xmin, xmax = float(np.min(xs)), float(np.max(xs))
    ymin, ymax = float(np.min(ys)), float(np.max(ys))
    xr = max(xmax - xmin, 1e-6)
    yr = max(ymax - ymin, 1e-6)

    pts = [((x - xmin) / xr, (y - ymin) / yr, x, y, l) for x, y, l in zip(xs, ys, labels)]
    order = sorted(range(len(pts)), key=lambda i: (-pts[i][1], -pts[i][0]))
    placed = []
    offsets = {}
    candidates = [
        (5, 3), (-17, 3), (5, -9), (-17, -9),
        (8, 9), (-20, 9), (8, -14), (-20, -14),
        (13, 0), (-24, 0), (0, 12), (0, -14),
        (16, 12), (-26, 12), (16, -16), (-26, -16),
    ]
    for idx in order:
        nx, ny, x, y, l = pts[idx]
        if extra_manual and l in extra_manual:
            best_cand = extra_manual[l]
        else:
            best_cand = candidates[0]
            best_score = -1e9
            for dx, dy in candidates:
                px = nx + dx * 0.0085
                py = ny + dy * 0.013
                if not placed:
                    best_cand = (dx, dy)
                    break
                min_d = min((px - qx) ** 2 + (py - qy) ** 2 for qx, qy in placed)
                pen = 0.03 if (px > 1.05 or px < -0.05 or py > 1.05 or py < -0.05) else 0.0
                sc = min_d - pen
                if sc > best_score:
                    best_score = sc
                    best_cand = (dx, dy)
        placed.append((nx + best_cand[0] * 0.0085, ny + best_cand[1] * 0.013))
        offsets[idx] = best_cand

    for i, (x, y, l) in enumerate(zip(xs, ys, labels)):
        dx, dy = offsets[i]
        use_arrow = (abs(dx) > 14 or abs(dy) > 12)
        ax.annotate(
            l.upper(),
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.4,
            fontweight="medium",
            color="#1e293b",
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.6, shrinkA=0, shrinkB=2) if use_arrow else None,
        )


def build_tables_and_figures(cache: dict) -> dict:
    diag, v2_scores = load_strict_full_v2_scores()
    e1 = json.loads(E1_JSON.read_text(encoding="utf-8"))
    e2 = json.loads(E2_JSON.read_text(encoding="utf-8"))
    geo_legacy = json.loads(LEGACY_GEO_JSON.read_text(encoding="utf-8"))["geometry"]

    e1_curves = e1["per_language_curves"]
    e1_scalars = e1["per_language_scalars"]
    lw_curves = cache["curves"]

    # Build per-language scalar dictionary for ALL metrics (ZERO non-parallel O_32!)
    scalars: Dict[str, Dict[str, float]] = {}
    for lang in TARGET_LANGS:
        lc = lw_curves[lang]
        ec = e1_curves[lang]
        es = e1_scalars[lang]
        scalars[lang] = {
            # Residual geometry — ALL 36 layers max (no edge exclusion!) & parity summaries
            "raw_cosine_max": float(max(lc["raw_cosine"])),
            "centered_cosine_max": float(max(lc["centered_cosine"])),
            "linear_cka_max": float(max(lc["linear_cka"])),
            "o32_max": float(max(lc["o32"])),
            "o32_mean_all36": float(np.mean(lc["o32"])),
            "o32_mean_b12_23": float(np.mean(lc["o32"][12:24])),
            # SVCCA (Raghu et al., 2017)
            "svcca_99_max": float(max(lc["svcca_99"])),
            "svcca_99_mean": float(np.mean(lc["svcca_99"])),
            "svcca_k32_max": float(max(lc["svcca_k32"])),
            "svcca_k32_mean": float(np.mean(lc["svcca_k32"])),
            # MEXA (position-weighted, ALL 36 layers — NO edge exclusion!)
            "mexa_orig_mean": float(np.mean(ec["mexa_raw"])),
            "mexa_orig_max": float(max(ec["mexa_raw"])),
            "mexa_cen_mean": float(np.mean(ec["mexa_centered"])),
            "mexa_cen_max": float(max(ec["mexa_centered"])),
            # NeuronXA (NASCA & NAVCA, ALL 36 layers)
            "nasca_orig_mean": float(np.mean(ec["nasca_raw"])),
            "nasca_orig_max": float(max(ec["nasca_raw"])),
            "nasca_cen_mean": float(np.mean(ec["nasca_centered"])),
            "nasca_cen_max": float(max(ec["nasca_centered"])),
            "navca_orig_mean": float(np.mean(ec["navca_raw"])),
            "navca_orig_max": float(max(ec["navca_raw"])),
            "navca_cen_mean": float(np.mean(ec["navca_centered"])),
            "navca_cen_max": float(max(ec["navca_centered"])),
            # Simple controls
            "fertility": float(es["fertility"]),
            "neg_fertility": float(-es["fertility"]),
            "base_logprob_per_tok": float(es["base_logprob_per_tok"]),
            "base_logprob_per_char": float(es["base_logprob_per_char"]),
        }

    # Verify SVCCA 99% vs k=32 rank diagnostics
    med_k99 = int(np.median([np.median(cache["svcca_ranks"][l]["k99"]) for l in TARGET_LANGS]))
    max_k99 = int(np.max([np.max(cache["svcca_ranks"][l]["k99"]) for l in TARGET_LANGS]))
    med_k95 = int(np.median([np.median(cache["svcca_ranks"][l]["k95"]) for l in TARGET_LANGS]))

    # Metric specifications: (key, display_name, layer_agg, table_role)
    # Main table rows strictly per user P1 instructions
    METRIC_SPECS = [
        ("raw_cosine_max", "Raw Cosine", "Layer Max (all 36)", "main"),
        ("centered_cosine_max", "Centered Cosine", "Layer Max (all 36)", "main"),
        ("linear_cka_max", "Linear CKA", "Layer Max (all 36)", "main"),
        ("svcca_99_max", "SVCCA (99% var)", "Layer Max (all 36)", "main"),
        ("svcca_99_mean", "SVCCA (99% var)", "Layer Mean (all 36)", "main"),
        ("svcca_k32_max", "SVCCA (k=32)", "Layer Max (all 36)", "appendix"),
        ("svcca_k32_mean", "SVCCA (k=32)", "Layer Mean (all 36)", "appendix"),
        ("mexa_orig_mean", "MEXA (pos-weighted, orig)", "Layer Mean (all 36, default)", "main"),
        ("mexa_orig_max", "MEXA (pos-weighted, orig)", "Layer Max (all 36, incl. edges)", "main"),
        ("nasca_orig_mean", "NeuronXA-NASCA (orig)", "Layer Mean (all 36, default)", "main"),
        ("navca_orig_mean", "NeuronXA-NAVCA (orig)", "Layer Mean (all 36, default)", "main"),
        ("o32_max", "O_32 (Ours)", "Layer Max (all 36, primary)", "main"),
        ("o32_mean_all36", "O_32 (Ours, all-layer mean)", "Layer Mean (all 36, parity)", "main"),
        ("o32_mean_b12_23", "O_32 (Ours, core B12-23 mean)", "Core B12-23 Mean (parity)", "main"),
        # Appendix de-meaned & all-layer-max baselines
        ("mexa_cen_mean", "MEXA (pos-weighted, centered)", "Layer Mean (all 36)", "appendix"),
        ("mexa_cen_max", "MEXA (pos-weighted, centered)", "Layer Max (all 36)", "appendix"),
        ("nasca_orig_max", "NeuronXA-NASCA (orig)", "Layer Max (all 36)", "appendix"),
        ("nasca_cen_mean", "NeuronXA-NASCA (centered)", "Layer Mean (all 36)", "appendix"),
        ("nasca_cen_max", "NeuronXA-NASCA (centered)", "Layer Max (all 36)", "appendix"),
        ("navca_orig_max", "NeuronXA-NAVCA (orig)", "Layer Max (all 36)", "appendix"),
        ("navca_cen_mean", "NeuronXA-NAVCA (centered)", "Layer Mean (all 36)", "appendix"),
        ("navca_cen_max", "NeuronXA-NAVCA (centered)", "Layer Max (all 36)", "appendix"),
        # Simple controls
        ("neg_fertility", "Simple Control: -Fertility", "Tokenizer scalar", "control"),
        ("base_logprob_per_tok", "Simple Control: Base logP/tok", "LM output scalar", "control"),
        ("base_logprob_per_char", "Simple Control: Base logP/char", "LM output scalar", "control"),
    ]

    v2_benches = {
        "belebele": [l for l in TARGET_LANGS if l in v2_scores["belebele"]],
        "gmmlu": [l for l in CANON_GMMLU_8],
        "sib200": [l for l in TARGET_LANGS if l in v2_scores["sib200"]],
        "xnli": [l for l in TARGET_LANGS if l in v2_scores["xnli"]],
        "gmmlu_10": [l for l in ALL_GMMLU_10],
    }

    corr_table: Dict[str, Dict[str, dict]] = {}
    csv_rows = []
    for mkey, mname, lagg, role in METRIC_SPECS:
        corr_table[mkey] = {}
        for bkey, blangs in v2_benches.items():
            x = np.array([scalars[l][mkey] for l in blangs], dtype=np.float64)
            y = np.array([v2_scores[bkey][l] for l in blangs], dtype=np.float64)
            f = np.array([scalars[l]["fertility"] for l in blangs], dtype=np.float64)
            o = np.array([scalars[l]["o32_max"] for l in blangs], dtype=np.float64)
            pr, pp = stats.pearsonr(x, y)
            sr, sp = stats.spearmanr(x, y)
            ci_lo, ci_hi = st.fisher_z_ci(float(pr), len(blangs))
            if mkey == "neg_fertility":
                par_r, par_p = float("nan"), float("nan")
            else:
                par_r, par_p = partial_r(x, y, f)

            if mkey == "o32_max":
                st_p = float("nan")
                st_z = float("nan")
            else:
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
                "partial_r_ctrl_fert": "" if math.isnan(par_r) else round(float(par_r), 4),
                "steiger_z_vs_o32": "" if math.isnan(st_z) else round(float(st_z), 4),
                "steiger_p_vs_o32": "" if math.isnan(st_p) else f"{st_p:.3e}",
            }
            corr_table[mkey][bkey] = rec
            csv_rows.append(rec)

        # Macro summaries (3-bench main: Bel/GMMLU8/SIB; 4-bench +XNLI appendix)
        for mac_name, mac_keys in [
            ("macro_3bench_main", ("belebele", "gmmlu", "sib200")),
            ("macro_4bench_all", ("belebele", "gmmlu", "sib200", "xnli")),
        ]:
            mr = float(np.mean([corr_table[mkey][b]["pearson_r"] for b in mac_keys]))
            mrho = float(np.mean([corr_table[mkey][b]["spearman_rho"] for b in mac_keys]))
            pars = [corr_table[mkey][b]["partial_r_ctrl_fert"] for b in mac_keys if corr_table[mkey][b]["partial_r_ctrl_fert"] != ""]
            mpar = float(np.mean(pars)) if pars else ""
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
                "partial_r_ctrl_fert": "" if mpar == "" else round(mpar, 4),
                "steiger_z_vs_o32": "",
                "steiger_p_vs_o32": "",
            }
            corr_table[mkey][mac_name] = rec_m
            csv_rows.append(rec_m)

    # Leave-one-out robustness for O_32 (max) on each benchmark
    loo_o32 = {}
    for bkey in ("belebele", "gmmlu", "sib200", "xnli"):
        blangs = v2_benches[bkey]
        min_r = 2.0
        min_l = ""
        for drop_l in blangs:
            sub = [l for l in blangs if l != drop_l]
            x = np.array([scalars[l]["o32_max"] for l in sub])
            y = np.array([v2_scores[bkey][l] for l in sub])
            r, _ = stats.pearsonr(x, y)
            if r < min_r:
                min_r = float(r)
                min_l = drop_l
        loo_o32[bkey] = {"n": len(blangs), "full_r": corr_table["o32_max"][bkey]["pearson_r"], "loo_min_r": round(min_r, 4), "dropped_lang": min_l}

    # Write CSV (authoritative single source of truth for Chapter 3!)
    fieldnames = [
        "metric_key", "metric_name", "layer_agg", "table_role", "benchmark", "n",
        "pearson_r", "ci95_lo", "ci95_hi", "pearson_p", "spearman_rho", "spearman_p",
        "partial_r_ctrl_fert", "steiger_z_vs_o32", "steiger_p_vs_o32",
    ]
    with CH3_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(csv_rows)

    def fmt_cell(rec: dict, is_o32: bool = False) -> str:
        r = f"{rec['pearson_r']:+.3f}"
        ci = f"[{rec['ci95_lo']:.2f},{rec['ci95_hi']:.2f}]"
        rho = f"{rec['spearman_rho']:+.3f}"
        par = "—" if rec["partial_r_ctrl_fert"] == "" else f"{rec['partial_r_ctrl_fert']:+.3f}"
        sp = "ref" if is_o32 else rec["steiger_p_vs_o32"]
        return f"{r} {ci} / {rho} / {par} / {sp}"

    # Write Main Markdown Table (results/paper_numbers_v2/ch3_metric_correlations.md)
    main_keys = [k for k, _, _, r in METRIC_SPECS if r == "main"]
    ctrl_keys = [k for k, _, _, r in METRIC_SPECS if r == "control"]
    app_keys = [k for k, _, _, r in METRIC_SPECS if r == "appendix"]
    all_max_keys = [
        "raw_cosine_max", "centered_cosine_max", "linear_cka_max",
        "svcca_99_max", "svcca_k32_max",
        "mexa_orig_max", "mexa_cen_max",
        "nasca_orig_max", "nasca_cen_max",
        "navca_orig_max", "navca_cen_max",
        "o32_max",
    ]
    spec_map = {k: (n, a, r) for k, n, a, r in METRIC_SPECS}

    def render_table(keys: List[str]) -> List[str]:
        out = [
            "| Metric | Layer Aggregation | Belebele (N=19)<br>r [95% CI] / ρ / par / Steiger p | G-MMLU 14k (N=8)<br>r [95% CI] / ρ / par / Steiger p | SIB-200 (N=7)<br>r [95% CI] / ρ / par / Steiger p | 3-Bench Macro<br>r / ρ / par | XNLI 5k×3 App. (N=14)<br>r [95% CI] / ρ / par / Steiger p |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for k in keys:
            mname, lagg, _ = spec_map[k]
            is_o = (k == "o32_max")
            m3 = corr_table[k]["macro_3bench_main"]
            m3_par = "—" if m3["partial_r_ctrl_fert"] == "" else f"{m3['partial_r_ctrl_fert']:+.3f}"
            out.append(
                f"| {mname} | {lagg} | {fmt_cell(corr_table[k]['belebele'], is_o)} | "
                f"{fmt_cell(corr_table[k]['gmmlu'], is_o)} | {fmt_cell(corr_table[k]['sib200'], is_o)} | "
                f"{m3['pearson_r']:+.3f} / {m3['spearman_rho']:+.3f} / {m3_par} | "
                f"{fmt_cell(corr_table[k]['xnli'], is_o)} |"
            )
        return out

    main_md_lines = [
        "# 第 3 章相关表（定稿，唯一取数真源：`ch3_metric_correlations.csv`）",
        "",
        f"> 生成日期：{datetime.now().strftime('%Y-%m-%d %H:%M:%S CST')} | 协议：`EVAL_RULES.md` V2（零截断、全量题量：Belebele 900、Global-MMLU 全部 8 语 14,042 题、SIB-200 204 题 A–G、XNLI 5,010×3 轮换均值）",
        "> 非平行 `O_32` 已按定稿决定从所有主表、附表及图中移除。",
        f"> SVCCA (99% var) 维度说明：在 N=256 平行句下，99% 方差截断中位秩 k_99={med_k99}（最大 {max_k99}）；因 N=256 有限样本下 k_x+k_y 可超过 N-1=255 导致部分典则相关系数数学饱和为 1，附录同时报告 k=32 对等秩版本 `SVCCA (k=32)`。",
        "",
        "## 正文主表（各基线原始定义 + O_32 对等汇总行）",
        "",
        *render_table(main_keys),
        "",
        "## 简单对照指标（Tokenizer / 底座语言模型概率）",
        "",
        *render_table(ctrl_keys),
        "",
        "## 留一法稳健性（O_32 Layer Max，逐一剔除单语言后的最小 Pearson r）",
        "",
        "| Benchmark | N | Full Pearson r | LOO Min Pearson r | Dropped Language |",
        "|---|---:|---:|---:|---|",
    ]
    for bkey in ("belebele", "gmmlu", "sib200", "xnli"):
        d = loo_o32[bkey]
        main_md_lines.append(f"| `{bkey}` | {d['n']} | {d['full_r']:+.4f} | {d['loo_min_r']:+.4f} | `{d['dropped_lang'].upper()}` |")

    CH3_MAIN_MD.write_text("\n".join(main_md_lines) + "\n", encoding="utf-8")

    # Write Appendix Markdown Table
    app_md_lines = [
        "# 第 3 章附录相关表：去均值版基线 & 全度量「各层最大值（全部 36 层）」对等比较",
        "",
        f"> 数据真源：`results/paper_numbers_v2/ch3_metric_correlations.csv`（非平行 `O_32` 已移除）",
        "",
        "## 表 A1：去均值版 MEXA / NeuronXA 及 SVCCA (k=32)",
        "",
        *render_table(app_keys),
        "",
        "## 表 A2：所有度量的「各层最大值（全部 36 层，不排除首尾层）」统一口径对照",
        "",
        *render_table(all_max_keys),
        "",
    ]
    CH3_APP_MD.write_text("\n".join(app_md_lines) + "\n", encoding="utf-8")

    # =========================================================================
    # FIGURE 1: Updated E2 Figure (Panel A p<1e-6 + staggered labels + O32 note;
    #           Panel B B6 caption note; Panel C NO O_32 nonpar bar!)
    # =========================================================================
    cross_rows = e2["cross_language_length_test"]["per_language"]
    cross_sum = e2["cross_language_length_test"]["summary"]
    within_rows = e2["within_language_length_test"]["per_language"]
    within_sum = e2["within_language_length_test"]["summary"]
    w_v2 = e2["weighting_table_v2_qwen3_4b"]

    fert_vec = np.array([cross_rows[l]["fertility"] for l in TARGET_LANGS])
    raw_pk_vec = np.array([cross_rows[l]["raw_cos_peak"] for l in TARGET_LANGS])

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=240)
    # Panel A
    ax = axes[0]
    ax.scatter(fert_vec, raw_pk_vec, s=52, color="#dc2626", edgecolors="white", lw=0.7, zorder=4)
    # Custom non-overlapping offsets especially for the dense top-left cluster (fert 0.9-1.7, rawcos > 0.994)
    manual_e2_a = {
        "es": (-20, 7),
        "fr": (6, 9),
        "de": (-22, -4),
        "id": (8, 2),
        "vi": (-18, -14),
        "tr": (10, -8),
        "ru": (-24, 14),
        "zh": (14, 14),
        "bg": (14, -15),
        "ar": (10, -20),
        "ha": (6, 4),
        "sw": (6, -9),
        "yo": (6, -8),
        "el": (6, -9),
        "th": (-18, -10),
        "ur": (6, 4),
        "hi": (6, -9),
        "bn": (6, 4),
        "te": (-18, 6),
    }
    smart_annotate_custom(ax, fert_vec, raw_pk_vec, TARGET_LANGS, extra_manual=manual_e2_a)
    sl, ic = np.polyfit(fert_vec, raw_pk_vec, 1)
    xl = np.linspace(fert_vec.min(), fert_vec.max(), 60)
    ax.plot(xl, sl * xl + ic, "--", color="#dc2626", lw=1.6, zorder=2)
    cs = cross_sum["raw_cos_peak_vs_fertility"]
    o32f = cross_sum["o32_peak_vs_fertility"]
    ax.text(
        0.03, 0.04,
        f"Raw Cosine vs Fertility:\n"
        f"  r = {cs['pearson_r']:+.3f} (p < 1e-6), $\\rho$ = {cs['spearman_rho']:+.3f}\n"
        f"Contrast — $O_{{32}}$ peak vs Fertility:\n"
        f"  r = {o32f['pearson_r']:+.3f} (p = {o32f['pearson_p']:.3f})",
        transform=ax.transAxes, fontsize=7.9, va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.30", fc="#fff7ed", ec="#cbd5e1", lw=0.85),
    )
    ax.set_title("(A) Cross-Language: Raw Cosine Peak vs Fertility", fontsize=10.2, fontweight="bold", pad=7)
    ax.set_xlabel("Token Fertility (Target / EN tokens)", fontsize=9.0)
    ax.set_ylabel("Raw Cosine Peak (B6)", fontsize=9.0)
    ax.margins(x=0.12, y=0.14)
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B (B6)
    ax = axes[1]
    idx = np.arange(len(TARGET_LANGS))
    r_b6_raw = [within_rows[l]["B6"]["r_raw_vs_T"] for l in TARGET_LANGS]
    r_b6_nosink = [within_rows[l]["B6"]["r_nosink_vs_T"] for l in TARGET_LANGS]
    n_pos_b6 = sum(1 for v in r_b6_nosink if v > 0)
    w = 0.38
    ax.bar(idx - w / 2, r_b6_raw, w, label="Raw Cosine @ B6", color="#dc2626", alpha=0.85)
    ax.bar(idx + w / 2, r_b6_nosink, w, label="Minus 1D Sink @ B6", color="#059669", alpha=0.85)
    ax.axhline(0, color="#334155", lw=0.85)
    ax.set_xticks(idx)
    ax.set_xticklabels([l.upper() for l in TARGET_LANGS], fontsize=7.4, rotation=45)
    ax.set_title("(B) Within-Language: r(Cosine, Length T) @ B6", fontsize=10.2, fontweight="bold", pad=7)
    ax.set_ylabel("Pearson r across 256 sentences", fontsize=9.0)
    ax.text(
        0.02, 0.96,
        f"Raw: {within_sum['B6']['n_langs_neg_p005_raw']}/19 sig. neg (mean {within_sum['B6']['mean_r_raw_vs_T']:+.3f})\n"
        f"−1D Sink: {n_pos_b6}/19 flip positive (mean {within_sum['B6']['mean_r_nosink_vs_T']:+.3f})",
        transform=ax.transAxes, va="top", ha="left", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.25", fc="#f8fafc", ec="#cbd5e1", lw=0.8),
    )
    ax.legend(fontsize=7.8, loc="lower right", frameon=True, facecolor="white")
    ax.set_ylim(-1.05, 0.98)
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel C — Spectral Weighting (NO O_32 nonpar!)
    ax = axes[2]
    show_w = [
        ("O_1", "$O_1$\n(top-1)"),
        ("spec_cka_s4", "CKA\n($\\sigma^4$)"),
        ("spec_sqrt_cka", "$\\sqrt{\\mathrm{CKA}}$\n($\\sigma^2$)"),
        ("spec_log_ov", "Log\nweight"),
        ("O_32", "$O_{32}$\n(Ours)"),
    ]
    wi = np.arange(len(show_w))
    r3 = [w_v2[k]["macro_3bench_bel_gmmlu_sib"]["pearson_r"] for k, _ in show_w]
    par3 = [w_v2[k]["macro_3bench_bel_gmmlu_sib"]["partial_r"] for k, _ in show_w]
    ww = 0.36
    b1 = ax.bar(wi - ww / 2, r3, ww, label="3-Bench Macro r (Bel/GML/SIB)", color="#2563eb", alpha=0.86)
    b2 = ax.bar(wi + ww / 2, par3, ww, label="3-Bench Partial r (ctrl Fert)", color="#0f766e", alpha=0.86)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(wi)
    ax.set_xticklabels([lbl for _, lbl in show_w], fontsize=8.4)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Macro Correlation (V2 Full)", fontsize=9.0)
    ax.set_title("(C) Spectral Weighting vs Capability (V2)", fontsize=10.2, fontweight="bold", pad=7)
    ax.legend(fontsize=7.6, loc="upper left", frameon=True, facecolor="white")
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(E2_DIR / "fig_e2_length_and_weighting.png", dpi=260, bbox_inches="tight")
    fig.savefig(E2_DIR / "fig_e2_length_and_weighting.pdf", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE 2: Appendix B19 Within-Language Length Correlation Bar Chart
    # =========================================================================
    fig, ax = plt.subplots(figsize=(9.2, 4.2), dpi=240)
    r_b19_raw = [within_rows[l]["B19"]["r_raw_vs_T"] for l in TARGET_LANGS]
    r_b19_nosink = [within_rows[l]["B19"]["r_nosink_vs_T"] for l in TARGET_LANGS]
    n_pos_b19 = sum(1 for v in r_b19_nosink if v > 0)
    ax.bar(idx - w / 2, r_b19_raw, w, label="Raw Cosine @ B19 (Core)", color="#dc2626", alpha=0.85)
    ax.bar(idx + w / 2, r_b19_nosink, w, label="Minus 1D Sink @ B19 (Core)", color="#059669", alpha=0.85)
    ax.axhline(0, color="#334155", lw=0.85)
    ax.set_xticks(idx)
    ax.set_xticklabels([l.upper() for l in TARGET_LANGS], fontsize=8.4)
    ax.set_ylim(-1.02, 0.85)
    ax.set_ylabel("Pearson r(Cosine, Target Length T) across 256 sentences", fontsize=9.2)
    ax.set_title("Appendix: Within-Language Length Confound at Core Block B19 (Raw vs Minus 1D Sink)", fontsize=10.5, fontweight="bold", pad=8)
    ax.text(
        0.015, 0.96,
        f"Raw @ B19: {within_sum['B19']['n_langs_neg_p005_raw']}/19 sig. negative (mean {within_sum['B19']['mean_r_raw_vs_T']:+.3f})\n"
        f"−1D Sink @ B19: {n_pos_b19}/19 positive, {within_sum['B19']['n_langs_neg_p005_nosink']}/19 sig. negative (mean {within_sum['B19']['mean_r_nosink_vs_T']:+.3f})",
        transform=ax.transAxes, va="top", ha="left", fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.28", fc="#f8fafc", ec="#cbd5e1", lw=0.85),
    )
    ax.legend(fontsize=8.5, loc="lower right", frameon=True, facecolor="white")
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(E2_DIR / "fig_e2_within_lang_b19_appendix.png", dpi=260, bbox_inches="tight")
    fig.savefig(E2_DIR / "fig_e2_within_lang_b19_appendix.pdf", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE 3: Main-Text 1x4 Benchmark-Averaged Scatter Plot (NO bar chart, NO nonpar)
    # =========================================================================
    bkeys_4 = ("belebele", "gmmlu", "sib200", "xnli")
    comp_y = {}
    lang_bench_counts = {}
    for l in TARGET_LANGS:
        avail = [b for b in bkeys_4 if l in v2_scores[b]]
        vals = [100.0 * v2_scores[b][l] / v2_scores[b]["en"] for b in avail]
        comp_y[l] = float(np.mean(vals))
        lang_bench_counts[l] = len(avail)

    y_comp = np.array([comp_y[l] for l in TARGET_LANGS], dtype=np.float64)
    f_comp = np.array([scalars[l]["fertility"] for l in TARGET_LANGS], dtype=np.float64)

    specs_1x4 = [
        ("raw_cosine_max", "(A) Raw Cosine", "Raw Cosine Peak (All 36 Layers)", "#fff7ed", "#64748b"),
        ("centered_cosine_max", "(B) Centered Cosine", "Centered Cosine Peak (All 36 Layers)", "#fefce8", "#ca8a04"),
        ("linear_cka_max", "(C) Linear CKA", "Unbiased Linear CKA Peak (All 36 Layers)", "#eff6ff", "#2563eb"),
        ("o32_max", "(D) $O_{32}$ (Ours)", "Top-32 Principal Subspace Overlap $O_{32}$", "#ecfdf5", "#0f766e"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(18.4, 4.65), dpi=240)
    for idx_m, (mk, title, xlabel, box_fc, line_c) in enumerate(specs_1x4):
        ax = axes[idx_m]
        xs = np.array([scalars[l][mk] for l in TARGET_LANGS], dtype=np.float64)
        for x, y, l in zip(xs, y_comp, TARGET_LANGS):
            c = TIER_COLORS.get(geo_legacy[l]["tier"], "#334155")
            ax.scatter(x, y, s=58, color=c, edgecolors="white", lw=0.7, zorder=3)
        smart_annotate_custom(ax, xs, y_comp, TARGET_LANGS)
        sl, ic = np.polyfit(xs, y_comp, 1)
        xl = np.linspace(xs.min(), xs.max(), 60)
        ax.plot(xl, sl * xl + ic, "--", color=line_c, lw=1.7, alpha=0.88, zorder=2)

        pr, _ = stats.pearsonr(xs, y_comp)
        sr, _ = stats.spearmanr(xs, y_comp)
        par_r, _ = partial_r(xs, y_comp, f_comp)
        ax.text(
            0.035, 0.955,
            f"r = {pr:.3f},  $\\rho$ = {sr:.3f}\npartial r (ctrl Fert) = {par_r:.3f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=8.4,
            fontweight="bold" if idx_m == 3 else "normal",
            bbox=dict(boxstyle="round,pad=0.28", fc=box_fc, ec="#cbd5e1", lw=0.85),
        )
        ax.set_title(title, fontsize=10.8, fontweight="bold", pad=8)
        ax.set_xlabel(xlabel, fontsize=8.9)
        if idx_m == 0:
            ax.set_ylabel("Mean Relative Accuracy (% of EN Base, V2)", fontsize=9.2)
        ax.set_ylim(28, 102)
        ax.margins(x=0.11)
        ax.grid(True, linestyle=":", alpha=0.42)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label=TIER_LABELS[k], markerfacecolor=TIER_COLORS[k], markersize=7.5)
        for k in TIER_COLORS
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", ncol=7, frameon=True,
        facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.8, bbox_to_anchor=(0.5, 1.04)
    )
    # Explicit footnote on varying benchmark counts per language
    fig.text(
        0.5, -0.025,
        "Note: Each language averages its available V2 benchmarks (% of EN Base): 1 bench (YO: Belebele); "
        "2 benches (HA, TE, ID: Belebele+G-MMLU; DE, VI, TR, ZH, EL, BG, HI, UR: Belebele+XNLI); "
        "3 benches (RU, TH: Belebele+XNLI+SIB); 4 benches (ES, FR, AR, BN, SW).",
        ha="center", va="top", fontsize=7.9, color="#475569", style="italic",
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.96])
    fig.savefig(DIAG_DIR / "fig_v2_main_1x4_avg.png", dpi=260, bbox_inches="tight")
    fig.savefig(DIAG_DIR / "fig_v2_main_1x4_avg.pdf", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE 4: Appendix 4x4 Per-Benchmark Scatter Grid (NO stray EN, NO nonpar)
    # =========================================================================
    bench_specs = [
        ("belebele", "Belebele Reading (N=19, 900)"),
        ("gmmlu", "Global-MMLU (N=8, full 14,042)"),
        ("sib200", "SIB-200 Topic A–G (N=7, 204)"),
        ("xnli", "XNLI Appendix (N=14, 5010×3 cyc)"),
    ]
    fig, axes = plt.subplots(4, 4, figsize=(17.6, 15.0), dpi=240)
    for col, (bkey, btitle) in enumerate(bench_specs):
        blangs = v2_benches[bkey]
        ys = np.array([v2_scores[bkey][l] for l in blangs], dtype=np.float64)
        for row, (mk, _, mlabel, box_fc, line_c) in enumerate(specs_1x4):
            ax = axes[row, col]
            xs = np.array([scalars[l][mk] for l in blangs], dtype=np.float64)
            for x, y, l in zip(xs, ys, blangs):
                c = TIER_COLORS.get(geo_legacy[l]["tier"], "#334155")
                ax.scatter(x, y, s=54, color=c, edgecolors="white", lw=0.65, zorder=3)
            smart_annotate_custom(ax, xs, ys, blangs)
            sl, ic = np.polyfit(xs, ys, 1)
            xl = np.linspace(xs.min(), xs.max(), 60)
            ax.plot(xl, sl * xl + ic, "--", color=line_c, lw=1.6, alpha=0.88, zorder=2)

            rec = corr_table[mk][bkey]
            ax.text(
                0.035, 0.95,
                f"r = {rec['pearson_r']:.3f},  $\\rho$ = {rec['spearman_rho']:.3f}\npartial r = {rec['partial_r_ctrl_fert']:.3f}",
                transform=ax.transAxes, va="top", ha="left", fontsize=8.3,
                fontweight="bold" if row == 3 else "normal",
                bbox=dict(boxstyle="round,pad=0.28", fc=box_fc, ec="#cbd5e1", lw=0.85),
            )
            if row == 0:
                ax.set_title(btitle, fontsize=10.6, fontweight="bold", pad=8)
            ax.set_xlabel(mlabel, fontsize=8.7)
            if col == 0:
                ax.set_ylabel("Zero-Shot Accuracy (%, V2)", fontsize=9.2)
            ax.grid(True, linestyle=":", alpha=0.42)
            ax.margins(x=0.11, y=0.11)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    fig.legend(
        handles=legend_handles, loc="upper center", ncol=7, frameon=True,
        facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.8, bbox_to_anchor=(0.5, 1.005)
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(DIAG_DIR / "fig_v2_appendix_4x4.png", dpi=260, bbox_inches="tight")
    fig.savefig(DIAG_DIR / "fig_v2_appendix_4x4.pdf", bbox_inches="tight")
    plt.close(fig)

    # Write P1 concise factual report
    rep_lines = [
        "# P1 完成报告：第 3 章定稿相关表（含 SVCCA 与对等汇总行）及图件更新",
        "",
        f"> 日期：{datetime.now().strftime('%Y-%m-%d %H:%M:%S CST')} | 协议：`EVAL_RULES.md` V2（全量零截断）",
        "> 唯一取数真源：`results/paper_numbers_v2/ch3_metric_correlations.csv`",
        "",
        "## 1. 已完成改动清单",
        "",
        "1. **正文主表（`results/paper_numbers_v2/ch3_metric_correlations.md`）**：",
        "   - 包含：原始余弦（各层最大值）、去均值余弦（各层最大值）、线性 CKA（各层最大值）、**新增 SVCCA (Raghu et al., 2017；各层最大值 + 各层平均)**、MEXA（原论文位置加权，各层平均[默认] + 全部 36 层最大值[不排除首尾层]）、NeuronXA-NASCA/NAVCA（原论文各层平均）、`O_32`（各层最大值 + 全部 36 层平均 + 核心 B12–23 平均）。",
        "   - **非平行 `O_32` 已从所有表格和图中彻底移除**。",
        f"   - SVCCA 数值注记：在 N=256 平行句上，99% 方差截断中位秩 k_99={med_k99}（最大 {max_k99}），有限样本下存在部分典则相关饱和现象；附录同时提供 k=32 对等秩版本 `SVCCA (k=32)`。",
        "2. **附录表（`results/paper_numbers_v2/ch3_metric_correlations_appendix.md`）**：",
        "   - 表 A1：去均值版 MEXA / NeuronXA（平均与最大值）及 `SVCCA (k=32)`。",
        "   - 表 A2：全部 12 个度量的「全部 36 层最大值」统一口径对照。",
        "3. **第 3 章图件更新**：",
        "   - `results/rev1203_e2/fig_e2_length_and_weighting.{png,pdf}`：Panel A 标为 `p < 1e-6`、左上角标签错开并附带 leader 线、框内加入对照 `O_32 peak vs Fertility: r = -0.338 (p = 0.157)`；Panel B 注明 `19/19 sig. negative -> 19/19 flip positive`；Panel C 移除 `O_32 nonpar` 柱。",
        "   - `results/rev1203_e2/fig_e2_within_lang_b19_appendix.{png,pdf}`：新增附录 B19 句内长度相关柱状图（`19/19 sig. negative -> 18/19 positive`）。",
        "   - `results/rev1203_unified_eval/diag_19lang/fig_v2_main_1x4_avg.{png,pdf}`：正文 1×4 基准平均散点图（原始余弦 / 去均值余弦 / 线性 CKA / `O_32`），图注逐类列出各语言参与平均的基准数（1/2/3/4 个基准）。",
        "   - `results/rev1203_unified_eval/diag_19lang/fig_v2_appendix_4x4.{png,pdf}`：附录 4×4 分基准散点图（Belebele 19L / G-MMLU 8L 全量 14k / SIB 7L / XNLI 14L 5010×3）。不使用柱状图。",
        "",
        "## 2. 正文主表核心摘要（3-Bench Macro = Belebele / G-MMLU 14k / SIB-200）",
        "",
        *render_table(main_keys),
        "",
        "## 3. 留一法稳健性（O_32 Layer Max）",
        "",
        "| Benchmark | N | Full r | LOO Min r | Dropped Lang |",
        "|---|---:|---:|---:|---|",
        *[f"| `{b}` | {loo_o32[b]['n']} | {loo_o32[b]['full_r']:+.4f} | {loo_o32[b]['loo_min_r']:+.4f} | `{loo_o32[b]['dropped_lang'].upper()}` |" for b in ("belebele", "gmmlu", "sib200", "xnli")],
        "",
        "## 4. 与 `EVAL_RULES.md` 偏差",
        "- 无。全部能力分数均来自协议 V2 零截断全量评测（含 Global-MMLU 全 8 语 14,042 题与 XNLI 5,010×3 轮换均值）。",
        "",
    ]
    REPORT_MD.write_text("\n".join(rep_lines), encoding="utf-8")
    print(f"[P1] Wrote CSV, Main MD, Appendix MD, Report MD, and 4 publication figures!", flush=True)
    return {"loo_o32": loo_o32, "med_k99": med_k99, "max_k99": max_k99, "med_k95": med_k95}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cache = compute_or_load_layerwise_cache(device=args.device, force=args.force)
    info = build_tables_and_figures(cache)
    print(f"[P1] Summary: {json.dumps(info)}", flush=True)


if __name__ == "__main__":
    main()
