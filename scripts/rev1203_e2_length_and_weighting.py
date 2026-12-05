#!/usr/bin/env python3
"""
Rev1203 Task E2:
  1) Sentence-length / fertility test for Raw Cosine under the attention-sink model:
     - Cross-language (19 target languages): Raw Cosine peak (and B6) vs fertility,
       mean token length T, and mean(1/T).
     - Within-language (256 parallel FLORES sentences per language x 19 languages):
       per-sentence Raw Cosine at B6 & B19 vs target token length T_i(L), 1/T_i(L),
       and sink-projected-out control.
  2) Recompute the spectral weighting comparison table (O_1, CKA [sigma^4],
     Sqrt-CKA [sigma^2], Log-weighted, O_k [sigma^0], O_erank) strictly using
     Protocol v2 zero-clipped full-dataset capability scores (EVAL_RULES.md).

Outputs:
  - results/rev1203_e2/e2_length_and_weighting.json
  - results/rev1203_e2/fig_e2_length_and_weighting.{png,pdf}
  - docs/E2_LENGTH_AND_WEIGHTING_REPORT.md
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stats_rev1203 as st

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
MODEL_PATH = "/data0/users/lixiaoyang/models/Qwen3-4B"
FLORES_DIR = Path("/data1/lixiaoyang/datasets/flores200-meta-20261031/flores200_dataset/dev")
STEP9_JSON = PROJECT_ROOT / "results" / "step9" / "step9_spectral_audit_results.json"
DIAG_V2_JSON = PROJECT_ROOT / "results" / "rev1203_unified_eval" / "diag_19lang" / "runs" / "qwen3_4b_base_diag" / "summary.json"
CFG_PATH = PROJECT_ROOT / "configs" / "eval_protocol_v2.yaml"
OUT_DIR = PROJECT_ROOT / "results" / "rev1203_e2"
OUT_JSON = OUT_DIR / "e2_length_and_weighting.json"
OUT_MD = PROJECT_ROOT / "docs" / "E2_LENGTH_AND_WEIGHTING_REPORT.md"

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


def load_flores(n: int = 256) -> Dict[str, List[str]]:
    out = {}
    for short, code, _ in LANG_META:
        p = FLORES_DIR / f"{code}.dev"
        lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        out[short] = lines[:n]
    return out


def partial_r(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> Tuple[float, float]:
    rx = x - np.polyval(np.polyfit(z, x, 1), z)
    ry = y - np.polyval(np.polyfit(z, y, 1), z)
    r, p = stats.pearsonr(rx, ry)
    return float(r), float(p)


def cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    na = np.linalg.norm(a, axis=1).clip(min=1e-12)
    nb = np.linalg.norm(b, axis=1).clip(min=1e-12)
    return np.sum(a * b, axis=1) / (na * nb)


@torch.no_grad()
def extract_states_and_lengths(
    model, tokenizer, texts: List[str], batch_size: int = 16, max_length: int = 192
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
      mean_all: (L, N, D) mean-pooled over all tokens (identical to Step 6B/7C/9)
      mean_no0: (L, N, D) mean-pooled dropping token 0
      tok0_mean: (L, D) mean token-0 vector across sentences (to define 1D sink direction)
      tok_lens: (N,) token count per sentence
    """
    device = next(model.parameters()).device
    L = model.config.num_hidden_layers
    D = model.config.hidden_size
    N = len(texts)
    mean_all = np.zeros((L, N, D), dtype=np.float32)
    mean_no0 = np.zeros((L, N, D), dtype=np.float32)
    tok0_sum = np.zeros((L, D), dtype=np.float64)
    tok_lens = np.zeros(N, dtype=np.int32)

    for s in range(0, N, batch_size):
        batch = texts[s : s + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(device)
        attn = enc["attention_mask"]  # (B, T)
        lens = attn.sum(dim=1).cpu().numpy()
        tok_lens[s : s + len(batch)] = lens
        mask_all = attn.unsqueeze(-1).float()
        denom_all = mask_all.sum(dim=1).clamp(min=1.0)

        mask_no0 = attn.clone()
        mask_no0[:, 0] = 0
        mask_no0_f = mask_no0.unsqueeze(-1).float()
        denom_no0 = mask_no0_f.sum(dim=1).clamp(min=1.0)

        res = model(**enc, output_hidden_states=True, use_cache=False)
        for b in range(L):
            hs = res.hidden_states[b + 1].float()
            mean_all[b, s : s + len(batch)] = ((hs * mask_all).sum(dim=1) / denom_all).cpu().numpy()
            mean_no0[b, s : s + len(batch)] = ((hs * mask_no0_f).sum(dim=1) / denom_no0).cpu().numpy()
            tok0_sum[b] += hs[:, 0, :].sum(dim=0).double().cpu().numpy()
        del enc, res
    tok0_mean = (tok0_sum / N).astype(np.float32)
    return mean_all, mean_no0, tok0_mean, tok_lens


def load_v2_scores() -> Tuple[dict, Dict[str, Dict[str, float]]]:
    diag = json.loads(DIAG_V2_JSON.read_text(encoding="utf-8"))
    assert diag.get("protocol_version") == "v2", f"Bad protocol_version: {diag.get('protocol_version')}"
    assert int(diag.get("total_n_clipped", -1)) == 0, f"Non-zero clipped in diag: {diag.get('total_n_clipped')}"

    scores: Dict[str, Dict[str, float]] = {"belebele": {}, "gmmlu": {}, "sib200": {}, "xnli": {}}
    for key, val in diag["results"].items():
        if ":" not in key:
            continue
        t, lang = key.split(":", 1)
        assert int(val["n_clipped"]) == 0, f"Clipped > 0 in {key}"
        if t == "belebele":
            assert int(val["n_samples"]) == 900
            scores["belebele"][lang] = float(val["acc"])
        elif t == "gmmlu":
            assert int(val["n_samples"]) == 14042
            scores["gmmlu"][lang] = float(val["acc"])
        elif t == "gmmlu_1k":
            assert int(val["n_samples"]) == 1000
            scores["gmmlu"].setdefault(lang, float(val["acc"]))
        elif t == "sib":
            assert int(val["n_samples"]) == 204
            scores["sib200"][lang] = float(val["acc"])

    for ckey, cval in diag.get("cyclic", {}).items():
        if ckey.startswith("xnli:"):
            lang = ckey.split(":", 1)[1]
            assert int(cval["n_samples"]) == 5010 and int(cval["n_clipped"]) == 0
            scores["xnli"][lang] = float(cval["mean_acc"])

    return diag, scores


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    diag, v2_scores = load_v2_scores()
    step9 = json.loads(STEP9_JSON.read_text(encoding="utf-8"))["Qwen3-4B"]

    # ------------------------------------------------------------------
    # Part 1: Forward pass on Qwen3-4B for 20 langs x 256 FLORES sentences
    # ------------------------------------------------------------------
    flores = load_flores(256)
    print(f"[E2] Loading {MODEL_PATH} in bf16 ...")
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
    )
    model.eval()
    L = model.config.num_hidden_layers

    states_all: Dict[str, np.ndarray] = {}
    states_no0: Dict[str, np.ndarray] = {}
    tok0_means: Dict[str, np.ndarray] = {}
    tok_lens: Dict[str, np.ndarray] = {}
    char_lens: Dict[str, np.ndarray] = {}

    for short, _, _ in LANG_META:
        ma, mno0, t0m, tlens = extract_states_and_lengths(model, tok, flores[short], batch_size=16, max_length=192)
        states_all[short] = ma
        states_no0[short] = mno0
        tok0_means[short] = t0m
        tok_lens[short] = tlens
        char_lens[short] = np.array([len(s) for s in flores[short]], dtype=np.int32)
        print(f"  [{short}] mean_T={tlens.mean():.2f}, min_T={tlens.min()}, max_T={tlens.max()}")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Define 1D sink direction per block as mean token-0 vector across all 20 languages (unit-normalized)
    sink_dir = np.mean([tok0_means[s] for s, _, _ in LANG_META], axis=0)  # (L, D)
    sink_dir = sink_dir / np.linalg.norm(sink_dir, axis=1, keepdims=True).clip(min=1e-12)

    def remove_sink(arr: np.ndarray, b: int) -> np.ndarray:
        v = sink_dir[b]  # (D,)
        proj = (arr @ v)[:, None] * v[None, :]
        return arr - proj

    en_T = tok_lens["en"].astype(np.float64)
    en_mean_T = float(en_T.mean())

    # Cross-language and within-language statistics
    cross_lang_rows = {}
    within_lang_rows = {}
    for lang in TARGET_LANGS:
        # Layerwise mean raw cosine (B0..B35), interior peak B2..B33
        curve_raw = [float(cosine_rows(states_all["en"][b], states_all[lang][b]).mean()) for b in range(L)]
        interior = curve_raw[2 : L - 2]
        peak_b = 2 + int(np.argmax(interior))
        peak_val = float(max(interior))

        t_arr = tok_lens[lang].astype(np.float64)
        inv_t = 1.0 / t_arr
        c_arr = char_lens[lang].astype(np.float64)
        fert = float(t_arr.mean() / en_mean_T)

        cross_lang_rows[lang] = {
            "fertility": round(fert, 4),
            "mean_tok_len": round(float(t_arr.mean()), 3),
            "mean_inv_tok_len": round(float(inv_t.mean()), 6),
            "mean_char_len": round(float(c_arr.mean()), 2),
            "raw_cos_peak": round(peak_val, 6),
            "raw_cos_peak_block": peak_b,
            "raw_cos_b6": round(curve_raw[6], 6),
            "raw_cos_b19": round(curve_raw[19], 6),
            "o32_peak": round(float(step9["metric_peaks"][lang]["O_32"]), 5),
        }

        # Within-language per-sentence correlations (N=256) at B6 (sink onset/peak) and B19 (O32 peak)
        wl = {}
        for b_idx, b_name in [(6, "B6"), (19, "B19")]:
            cos_raw = cosine_rows(states_all["en"][b_idx], states_all[lang][b_idx])
            cos_no0 = cosine_rows(states_no0["en"][b_idx], states_no0[lang][b_idx])
            cos_nosink = cosine_rows(
                remove_sink(states_all["en"][b_idx], b_idx),
                remove_sink(states_all[lang][b_idx], b_idx),
            )
            # Predictors: target token length T, 1/T, harmonic/product 1/(T_L * T_en), mean(T_L, T_en)
            r_T, p_T = stats.pearsonr(t_arr, cos_raw)
            rho_T, prho_T = stats.spearmanr(t_arr, cos_raw)
            r_invT, p_invT = stats.pearsonr(inv_t, cos_raw)
            r_enT, p_enT = stats.pearsonr(en_T, cos_raw)
            # Control: after subtracting 1D sink direction / dropping token 0
            r_T_nosink, p_T_nosink = stats.pearsonr(t_arr, cos_nosink)
            r_T_no0, p_T_no0 = stats.pearsonr(t_arr, cos_no0)
            # Also partial correlation controlling for EN length
            pr_T_ctrl_en, pp_T_ctrl_en = partial_r(t_arr, cos_raw, en_T)
            wl[b_name] = {
                "mean_raw_cos": round(float(cos_raw.mean()), 6),
                "std_raw_cos": round(float(cos_raw.std()), 6),
                "r_raw_vs_T": round(float(r_T), 4),
                "p_raw_vs_T": round(float(p_T), 6),
                "rho_raw_vs_T": round(float(rho_T), 4),
                "p_rho_raw_vs_T": round(float(prho_T), 6),
                "r_raw_vs_invT": round(float(r_invT), 4),
                "p_raw_vs_invT": round(float(p_invT), 6),
                "r_raw_vs_T_ctrl_enT": round(float(pr_T_ctrl_en), 4),
                "p_raw_vs_T_ctrl_enT": round(float(pp_T_ctrl_en), 6),
                "r_raw_vs_enT": round(float(r_enT), 4),
                "r_nosink_vs_T": round(float(r_T_nosink), 4),
                "p_nosink_vs_T": round(float(p_T_nosink), 6),
                "r_no0_vs_T": round(float(r_T_no0), 4),
                "p_no0_vs_T": round(float(p_T_no0), 6),
            }
        within_lang_rows[lang] = wl

    # Summarize cross-language correlations (N=19)
    fert_vec = np.array([cross_lang_rows[l]["fertility"] for l in TARGET_LANGS])
    meanT_vec = np.array([cross_lang_rows[l]["mean_tok_len"] for l in TARGET_LANGS])
    invT_vec = np.array([cross_lang_rows[l]["mean_inv_tok_len"] for l in TARGET_LANGS])
    raw_pk_vec = np.array([cross_lang_rows[l]["raw_cos_peak"] for l in TARGET_LANGS])
    raw_b6_vec = np.array([cross_lang_rows[l]["raw_cos_b6"] for l in TARGET_LANGS])
    o32_pk_vec = np.array([cross_lang_rows[l]["o32_peak"] for l in TARGET_LANGS])

    def corr_pack(x: np.ndarray, y: np.ndarray) -> dict:
        pr, pp = stats.pearsonr(x, y)
        sr, sp = stats.spearmanr(x, y)
        return {
            "n": len(x),
            "pearson_r": round(float(pr), 4),
            "pearson_p": round(float(pp), 6),
            "pearson_ci95": list(st.fisher_z_ci(float(pr), len(x))),
            "spearman_rho": round(float(sr), 4),
            "spearman_p": round(float(sp), 6),
        }

    cross_lang_summary = {
        "raw_cos_peak_vs_fertility": corr_pack(fert_vec, raw_pk_vec),
        "raw_cos_peak_vs_mean_tok_len": corr_pack(meanT_vec, raw_pk_vec),
        "raw_cos_peak_vs_mean_inv_tok_len": corr_pack(invT_vec, raw_pk_vec),
        "raw_cos_b6_vs_fertility": corr_pack(fert_vec, raw_b6_vec),
        "raw_cos_b6_vs_mean_inv_tok_len": corr_pack(invT_vec, raw_b6_vec),
        "o32_peak_vs_fertility": corr_pack(fert_vec, o32_pk_vec),
    }

    within_lang_summary = {}
    for b_name in ("B6", "B19"):
        rs_T = [within_lang_rows[l][b_name]["r_raw_vs_T"] for l in TARGET_LANGS]
        rhos_T = [within_lang_rows[l][b_name]["rho_raw_vs_T"] for l in TARGET_LANGS]
        rs_invT = [within_lang_rows[l][b_name]["r_raw_vs_invT"] for l in TARGET_LANGS]
        rs_nosink = [within_lang_rows[l][b_name]["r_nosink_vs_T"] for l in TARGET_LANGS]
        rs_no0 = [within_lang_rows[l][b_name]["r_no0_vs_T"] for l in TARGET_LANGS]
        n_neg_sig = sum(
            1 for l in TARGET_LANGS
            if within_lang_rows[l][b_name]["r_raw_vs_T"] < 0 and within_lang_rows[l][b_name]["p_raw_vs_T"] < 0.05
        )
        n_neg_sig_nosink = sum(
            1 for l in TARGET_LANGS
            if within_lang_rows[l][b_name]["r_nosink_vs_T"] < 0 and within_lang_rows[l][b_name]["p_nosink_vs_T"] < 0.05
        )
        within_lang_summary[b_name] = {
            "mean_r_raw_vs_T": round(float(np.mean(rs_T)), 4),
            "median_r_raw_vs_T": round(float(np.median(rs_T)), 4),
            "min_r_raw_vs_T": round(float(np.min(rs_T)), 4),
            "max_r_raw_vs_T": round(float(np.max(rs_T)), 4),
            "mean_rho_raw_vs_T": round(float(np.mean(rhos_T)), 4),
            "mean_r_raw_vs_invT": round(float(np.mean(rs_invT)), 4),
            "n_langs_neg_p005_raw": n_neg_sig,
            "mean_r_nosink_vs_T": round(float(np.mean(rs_nosink)), 4),
            "median_r_nosink_vs_T": round(float(np.median(rs_nosink)), 4),
            "n_langs_neg_p005_nosink": n_neg_sig_nosink,
            "mean_r_no0_vs_T": round(float(np.mean(rs_no0)), 4),
        }

    # ------------------------------------------------------------------
    # Part 2: Recompute Weighting Scheme Table strictly with V2 scores
    # ------------------------------------------------------------------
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
        "gmmlu": [l for l in TARGET_LANGS if l in v2_scores["gmmlu"]],
        "sib200": [l for l in TARGET_LANGS if l in v2_scores["sib200"]],
        "xnli": [l for l in TARGET_LANGS if l in v2_scores["xnli"]],
    }

    weighting_v2 = {}
    for wkey, wlabel in WEIGHT_SCHEMES:
        per_bench = {}
        for bkey, blangs in v2_benches.items():
            x = np.array([step9["metric_peaks"][l][wkey] for l in blangs], dtype=np.float64)
            y = np.array([v2_scores[bkey][l] for l in blangs], dtype=np.float64)
            f = np.array([cross_lang_rows[l]["fertility"] for l in blangs], dtype=np.float64)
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
            "macro_3bench_bel_gmmlu_sib": {
                "pearson_r": round(m3_r, 4),
                "spearman_rho": round(m3_rho, 4),
                "partial_r": round(m3_par, 4),
            },
            "macro_4bench_all": {
                "pearson_r": round(m4_r, 4),
                "spearman_rho": round(m4_rho, 4),
                "partial_r": round(m4_par, 4),
            },
            "old_step9_qwen3_4b_macro_4b": step9["macro_4b"].get(wkey),
        }

    # ------------------------------------------------------------------
    # Save JSON with full EVAL_RULES metadata
    # ------------------------------------------------------------------
    cfg_sha = hashlib.sha256(CFG_PATH.read_bytes()).hexdigest() if CFG_PATH.exists() else ""
    payload = {
        "task_id": "E2-length-weighting",
        "protocol_version": "v2",
        "config_sha256": cfg_sha,
        "diag_source_json": str(DIAG_V2_JSON),
        "step9_source_json": str(STEP9_JSON),
        "model": MODEL_PATH,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
        "elapsed_sec": round(time.time() - t0, 1),
        "n_languages": len(TARGET_LANGS),
        "n_flores_sentences": 256,
        "n_clipped_v2_scores": 0,
        "v2_benchmark_n_langs": {k: len(v) for k, v in v2_benches.items()},
        "cross_language_length_test": {
            "summary": cross_lang_summary,
            "per_language": cross_lang_rows,
        },
        "within_language_length_test": {
            "summary": within_lang_summary,
            "per_language": within_lang_rows,
        },
        "weighting_table_v2_qwen3_4b": weighting_v2,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # ------------------------------------------------------------------
    # Plot Figure E2 (3-panel)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=220)

    # Panel A: Cross-language Raw Cosine peak vs Fertility
    ax = axes[0]
    ax.scatter(fert_vec, raw_pk_vec, s=55, color="#dc2626", edgecolors="white", lw=0.7, zorder=3)
    for x, y, l in zip(fert_vec, raw_pk_vec, TARGET_LANGS):
        ax.annotate(l.upper(), (x, y), xytext=(4, 2), textcoords="offset points", fontsize=7.5)
    sl, ic = np.polyfit(fert_vec, raw_pk_vec, 1)
    xl = np.linspace(fert_vec.min(), fert_vec.max(), 50)
    ax.plot(xl, sl * xl + ic, "--", color="#dc2626", lw=1.5)
    cs = cross_lang_summary["raw_cos_peak_vs_fertility"]
    ax.text(
        0.04, 0.06,
        f"r = {cs['pearson_r']:+.3f} (p={cs['pearson_p']:.1e})\n$\\rho$ = {cs['spearman_rho']:+.3f}",
        transform=ax.transAxes, fontsize=8.5, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cbd5e1"),
    )
    ax.set_title("(A) Cross-Language: Raw Cosine Peak vs Fertility", fontsize=10, fontweight="bold")
    ax.set_xlabel("Token Fertility (Target / EN tokens)")
    ax.set_ylabel("Raw Cosine Peak (B6)")
    ax.grid(alpha=0.25)

    # Panel B: Within-language r(Raw Cosine, Token Length T) across 19 langs (Raw vs No-Sink)
    ax = axes[1]
    idx = np.arange(len(TARGET_LANGS))
    r_b6_raw = [within_lang_rows[l]["B6"]["r_raw_vs_T"] for l in TARGET_LANGS]
    r_b6_nosink = [within_lang_rows[l]["B6"]["r_nosink_vs_T"] for l in TARGET_LANGS]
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

    # Panel C: Weighting table V2 (4-bench & 3-bench macro Pearson r)
    ax = axes[2]
    show_keys = ["O_1", "spec_cka_s4", "spec_sqrt_cka", "spec_log_ov", "O_16", "O_32", "O_64", "O_32_nonpar"]
    show_lbls = ["O1", "CKA\n(s^4)", "SqrtCKA\n(s^2)", "Log", "O16", "O32", "O64", "O32\nnonpar"]
    y4 = [weighting_v2[k]["macro_4bench_all"]["pearson_r"] for k in show_keys]
    y4p = [weighting_v2[k]["macro_4bench_all"]["partial_r"] for k in show_keys]
    x2 = np.arange(len(show_keys))
    ax.bar(x2 - 0.19, y4, 0.36, label="4-Bench Mean r (V2)", color="#2563eb", alpha=0.88)
    ax.bar(x2 + 0.19, y4p, 0.36, label="4-Bench Partial r (V2)", color="#059669", alpha=0.88)
    for xi, v in zip(x2 - 0.19, y4):
        ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x2)
    ax.set_xticklabels(show_lbls, fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_title("(C) Spectral Weighting on V2 Full Scores (Qwen3-4B)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Macro Mean Correlation")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig_e2_length_and_weighting.png", bbox_inches="tight", dpi=220)
    fig.savefig(OUT_DIR / "fig_e2_length_and_weighting.pdf", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Write factual Markdown report (numbers & facts only)
    # ------------------------------------------------------------------
    md = [
        "# E2 报告：句长/分词膨胀率检验与加权方式对比表（Protocol v2 重算）",
        "",
        f"- **日期**：{payload['date']}",
        f"- **模型与语料**：`Qwen3-4B`，FLORES-200 dev 20 语 × 256 平行句（`max_length=192`，`bf16`）",
        f"- **V2 能力真源**：`results/rev1203_unified_eval/diag_19lang/runs/qwen3_4b_base_diag/summary.json`（`protocol_version=v2`，`total_n_clipped=0`）",
        f"- **脚本**：`scripts/rev1203_e2_length_and_weighting.py`",
        f"- **数据 JSON**：`results/rev1203_e2/e2_length_and_weighting.json`",
        f"- **图表**：`results/rev1203_e2/fig_e2_length_and_weighting.png`（及 `.pdf`）",
        f"- **与 EVAL_RULES.md 的偏差**：无（全部 V2 分数均为 `protocol_version=v2`、`n_clipped=0`；Global-MMLU 4 语全量 14,042 + 4 语本地全量 1,000，XNLI 14 语 5,010×3 换位均值，Belebele 19 语 900，SIB 7 语 204 A–G）。注：加权对比表本次仅对已有 V2 评测分数的 `Qwen3-4B` 重算，其余 4 个模型尚无 V2 评测分。",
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
        c = cross_lang_summary[k]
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
        ws = within_lang_summary[b_name]
        md.append(
            f"| {b_name} | 原始余弦 (Raw Cosine) | **{ws['mean_r_raw_vs_T']:+.4f}** | {ws['median_r_raw_vs_T']:+.4f} | "
            f"`[{ws['min_r_raw_vs_T']:+.3f}, {ws['max_r_raw_vs_T']:+.3f}]` | {ws['mean_rho_raw_vs_T']:+.4f} | "
            f"{ws['mean_r_raw_vs_invT']:+.4f} | {ws['n_langs_neg_p005_raw']}/19 |"
        )
        md.append(
            f"| {b_name} | 对照：减 1D sink 方向后 | **{ws['mean_r_nosink_vs_T']:+.4f}** | {ws['median_r_nosink_vs_T']:+.4f} | "
            f"— | — | — | {ws['n_langs_neg_p005_nosink']}/19 |"
        )
        md.append(
            f"| {b_name} | 对照：去 token 0 后 | **{ws['mean_r_no0_vs_T']:+.4f}** | — | — | — | — | — |"
        )

    md.extend([
        "",
        "### 各语言 B6 句内检验明细（N=256 句）",
        "",
        "| 语言 | fertility | 平均 T | RawCos@B6 | r(Raw, T) | p | r(Raw, 1/T) | r(Raw, T \\| EN_T) | r(NoSink, T) | r(NoTok0, T) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for l in TARGET_LANGS:
        cl = cross_lang_rows[l]
        wl = within_lang_rows[l]["B6"]
        md.append(
            f"| {l.upper()} | {cl['fertility']:.3f} | {cl['mean_tok_len']:.1f} | {cl['raw_cos_b6']:.5f} | "
            f"{wl['r_raw_vs_T']:+.4f} | {wl['p_raw_vs_T']:.2e} | {wl['r_raw_vs_invT']:+.4f} | "
            f"{wl['r_raw_vs_T_ctrl_enT']:+.4f} | {wl['r_nosink_vs_T']:+.4f} | {wl['r_no0_vs_T']:+.4f} |"
        )

    md.extend([
        "",
        "## 3. 奇异值加权方式对比表（Qwen3-4B，V2 全量零截断分数重算）",
        "",
        "| 加权方式 | Belebele (19) `r / par` | G-MMLU (8) `r / par` | SIB (7) `r / par` | XNLI (14) `r / par` | **3 基准均值 `r / ρ / par`** | **4 基准均值 `r / ρ / par`** |",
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

    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[E2] ALL DONE in {time.time() - t0:.1f}s -> {OUT_JSON} and {OUT_MD}")


if __name__ == "__main__":
    main()
