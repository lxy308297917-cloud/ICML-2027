#!/usr/bin/env python3
"""
Rev1203 Task E1:
  Reproduce MEXA (Kargaran et al., ACL 2025) and NeuronXA (NASCA & NAVCA;
  Huang et al., ACL 2025, arXiv:2507.14900) on the exact same 19 target languages
  and 256 FLORES-200 parallel sentences used for O_32 on Qwen3-4B:
    (a) Both original (raw) and per-language centered variants;
    (b) Both language-level correlation with Protocol v2 full zero-clipped scores
        (Belebele 19x900, Global-MMLU 8 full, SIB-200 7x204 A-G, XNLI 14x5010x3)
        and full 36-layer curves;
    (c) Simple baselines: token fertility, base model mean log-prob per token,
        and base model mean log-prob per character on the same 256 FLORES sentences;
    (d) Full stats: N, Pearson r + 95% Fisher-z CI, Spearman rho, partial r
        controlling for fertility, and Steiger p vs O_32 (raw & partial);
    (e) Authoritative Chapter 3 correlation table:
        results/paper_numbers_v2/ch3_metric_correlations.{csv,md}
    (f) Forensic audit of historical number discrepancies & 4-model Belebele-SW shift=0.

Outputs:
  - results/rev1203_e1/e1_mexa_neuronxa_results.json
  - results/rev1203_e1/fig_e1_layerwise_curves.{png,pdf}
  - results/paper_numbers_v2/ch3_metric_correlations.csv
  - results/paper_numbers_v2/ch3_metric_correlations.md
  - docs/E1_MEXA_NEURONXA_REPORT.md
"""
from __future__ import annotations

import csv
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
import torch.nn.functional as F
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stats_rev1203 as st

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
MODEL_PATH = "/data0/users/lixiaoyang/models/Qwen3-4B"
FLORES_DIR = Path("/data1/lixiaoyang/datasets/flores200-meta-20261031/flores200_dataset/dev")
DIAG_V2_JSON = PROJECT_ROOT / "results" / "rev1203_unified_eval" / "diag_19lang" / "runs" / "qwen3_4b_base_diag" / "summary.json"
OLD_1536_JSON = PROJECT_ROOT / "results" / "legacy" / "legacy_step6b_multibench_correlation_unclipped.json"
TIER1_RUNS_DIR = PROJECT_ROOT / "results" / "rev1203_unified_eval" / "runs"
CFG_PATH = PROJECT_ROOT / "configs" / "eval_protocol_v2.yaml"

OUT_DIR = PROJECT_ROOT / "results" / "rev1203_e1"
PAPER_NUM_DIR = PROJECT_ROOT / "results" / "paper_numbers_v2"
OUT_JSON = OUT_DIR / "e1_mexa_neuronxa_results.json"
OUT_CSV = PAPER_NUM_DIR / "ch3_metric_correlations.csv"
OUT_CH3_MD = PAPER_NUM_DIR / "ch3_metric_correlations.md"
OUT_REPORT_MD = PROJECT_ROOT / "docs" / "E1_MEXA_NEURONXA_REPORT.md"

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
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return 0.0, 1.0
    r, p = stats.pearsonr(rx, ry)
    return float(r), float(p)


def weak_alignment_mu(a: np.ndarray, b: np.ndarray, center: bool = False) -> float:
    """
    Exact symmetric weak-alignment score used by both MEXA (Kargaran et al., ACL 2025)
    and NeuronXA (Huang et al., ACL 2025):
      mu(C) = (1/n) * sum_i I(c_ii > max_{j != i} {c_ij, c_ji})
    where c_ij = cos(a_i, b_j).
    If center=True, subtract per-language mean across the n sentences before cosine.
    """
    x = a.astype(np.float64)
    y = b.astype(np.float64)
    if center:
        x = x - x.mean(axis=0, keepdims=True)
        y = y - y.mean(axis=0, keepdims=True)
    x = x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-12)
    y = y / np.linalg.norm(y, axis=1, keepdims=True).clip(min=1e-12)
    C = x @ y.T  # (n, n)
    n = C.shape[0]
    diag = np.diag(C)
    C_off = C.copy()
    np.fill_diagonal(C_off, -np.inf)
    row_max = C_off.max(axis=1)
    col_max = C_off.max(axis=0)
    ok = (diag > row_max) & (diag > col_max)
    return float(np.mean(ok))


def load_v2_scores() -> Tuple[dict, Dict[str, Dict[str, float]]]:
    diag = json.loads(DIAG_V2_JSON.read_text(encoding="utf-8"))
    assert diag.get("protocol_version") == "v2", f"Bad protocol_version: {diag.get('protocol_version')}"
    assert int(diag.get("total_n_clipped", -1)) == 0, f"Non-zero clipped: {diag.get('total_n_clipped')}"

    scores: Dict[str, Dict[str, float]] = {"belebele": {}, "gmmlu": {}, "sib200": {}, "xnli": {}}
    for key, val in diag["results"].items():
        if ":" not in key:
            continue
        t, lang = key.split(":", 1)
        assert int(val["n_clipped"]) == 0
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


@torch.no_grad()
def extract_lang_features(
    model,
    tokenizer,
    texts: List[str],
    batch_size: int = 8,
    max_length: int = 192,
) -> dict:
    """
    Single forward pass per language extracting:
      - resid_mean: (L, N, D) float32 mean-pooled residual block output
      - resid_wmean: (L, N, D) float32 position-weighted mean residual block output (MEXA)
      - nas_mean: (L, N, d_ff) float16 mean-pooled binary state I(SiLU(gate_proj(x)) > 0) (NeuronXA NASCA)
      - nav_mean: (L, N, d_ff) float16 mean-pooled absolute magnitude |SiLU(gate_proj(x))| (NeuronXA NAVCA)
      - mean_tok_len: float
      - mean_logprob_per_tok: float (exact causal LM average log-prob per predicted token)
      - mean_logprob_per_char: float (exact total log-prob / total chars across all sentences)
    """
    device = next(model.parameters()).device
    L = model.config.num_hidden_layers
    D = model.config.hidden_size
    d_ff = model.config.intermediate_size
    N = len(texts)

    resid_mean = np.zeros((L, N, D), dtype=np.float32)
    resid_wmean = np.zeros((L, N, D), dtype=np.float32)
    nas_mean = np.zeros((L, N, d_ff), dtype=np.float16)
    nav_mean = np.zeros((L, N, d_ff), dtype=np.float16)

    # Register lightweight hooks on each layer's mlp.act_fn (output = SiLU(gate_proj(x)))
    hook_buf: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    cur_mask_holder = [None]

    def make_hook(layer_idx: int):
        def _hook(_mod, _inp, out):
            # out: (B, T, d_ff)
            m = cur_mask_holder[0]  # (B, T, 1) float32
            denom = m.sum(dim=1).clamp(min=1.0)
            a = out.float()
            nas = ((a > 0).float() * m).sum(dim=1) / denom  # (B, d_ff)
            nav = (a.abs() * m).sum(dim=1) / denom  # (B, d_ff)
            hook_buf[layer_idx] = (
                nas.half().cpu().numpy(),
                nav.half().cpu().numpy(),
            )
        return _hook

    handles = []
    for b in range(L):
        handles.append(model.model.layers[b].mlp.act_fn.register_forward_hook(make_hook(b)))

    tok_lens = []
    total_logprob = 0.0
    total_pred_tokens = 0
    total_chars = sum(len(t) for t in texts)

    try:
        for s in range(0, N, batch_size):
            batch = texts[s : s + batch_size]
            enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(device)
            attn = enc["attention_mask"]  # (B, T)
            B, T = attn.shape
            lens = attn.sum(dim=1).cpu().tolist()
            tok_lens.extend(lens)

            mask_f = attn.unsqueeze(-1).float()  # (B, T, 1)
            denom = mask_f.sum(dim=1).clamp(min=1.0)

            # Position weights 1..T_i per sample (for left or right padding, cumsum of attention_mask gives 1..T_i)
            pos_w = (torch.cumsum(attn, dim=1) * attn).unsqueeze(-1).float()
            w_denom = pos_w.sum(dim=1).clamp(min=1.0)

            cur_mask_holder[0] = mask_f
            hook_buf.clear()

            res = model(**enc, output_hidden_states=True, use_cache=False)

            # Causal LM log-prob per token (shifted logits vs labels)
            logits = res.logits[:, :-1, :].float()  # (B, T-1, V)
            targets = enc["input_ids"][:, 1:]  # (B, T-1)
            valid = attn[:, 1:].bool()  # (B, T-1)
            log_probs = F.log_softmax(logits, dim=-1)
            tok_lp = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
            total_logprob += float(tok_lp[valid].sum().item())
            total_pred_tokens += int(valid.sum().item())

            for b in range(L):
                hs = res.hidden_states[b + 1].float()
                resid_mean[b, s : s + B] = ((hs * mask_f).sum(dim=1) / denom).cpu().numpy()
                resid_wmean[b, s : s + B] = ((hs * pos_w).sum(dim=1) / w_denom).cpu().numpy()
                nas_b, nav_b = hook_buf[b]
                nas_mean[b, s : s + B] = nas_b
                nav_mean[b, s : s + B] = nav_b

            del enc, res, logits, log_probs
    finally:
        for h in handles:
            h.remove()

    return {
        "resid_mean": resid_mean,
        "resid_wmean": resid_wmean,
        "nas_mean": nas_mean,
        "nav_mean": nav_mean,
        "mean_tok_len": float(np.mean(tok_lens)),
        "mean_logprob_per_tok": float(total_logprob / max(total_pred_tokens, 1)),
        "mean_logprob_per_char": float(total_logprob / max(total_chars, 1)),
        "total_pred_tokens": int(total_pred_tokens),
        "total_chars": int(total_chars),
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_NUM_DIR.mkdir(parents=True, exist_ok=True)

    diag, v2_scores = load_v2_scores()
    old1536 = json.loads(OLD_1536_JSON.read_text(encoding="utf-8"))
    geo_existing = old1536["geometry"]
    flores = load_flores(256)

    print(f"[E1] Loading {MODEL_PATH} in bf16 ...")
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
    )
    model.eval()
    L = model.config.num_hidden_layers

    print("[E1] Extracting EN pivot features (residual + FFN NAS/NAV + logprob) ...")
    en_feat = extract_lang_features(model, tok, flores["en"], batch_size=8, max_length=192)
    en_mean_T = en_feat["mean_tok_len"]
    print(f"  [en] mean_T={en_mean_T:.2f}, lp/tok={en_feat['mean_logprob_per_tok']:.4f}, lp/char={en_feat['mean_logprob_per_char']:.4f}")

    per_lang_curves: Dict[str, dict] = {}
    per_lang_scalars: Dict[str, dict] = {}

    for lang in TARGET_LANGS:
        tl0 = time.time()
        feat = extract_lang_features(model, tok, flores[lang], batch_size=8, max_length=192)
        fert = feat["mean_tok_len"] / en_mean_T

        curves = {
            "mexa_raw": [],
            "mexa_centered": [],
            "mexa_meanpool_raw": [],
            "mexa_meanpool_centered": [],
            "nasca_raw": [],
            "nasca_centered": [],
            "navca_raw": [],
            "navca_centered": [],
        }
        for b in range(L):
            curves["mexa_raw"].append(round(weak_alignment_mu(feat["resid_wmean"][b], en_feat["resid_wmean"][b], center=False), 5))
            curves["mexa_centered"].append(round(weak_alignment_mu(feat["resid_wmean"][b], en_feat["resid_wmean"][b], center=True), 5))
            curves["mexa_meanpool_raw"].append(round(weak_alignment_mu(feat["resid_mean"][b], en_feat["resid_mean"][b], center=False), 5))
            curves["mexa_meanpool_centered"].append(round(weak_alignment_mu(feat["resid_mean"][b], en_feat["resid_mean"][b], center=True), 5))
            curves["nasca_raw"].append(round(weak_alignment_mu(feat["nas_mean"][b], en_feat["nas_mean"][b], center=False), 5))
            curves["nasca_centered"].append(round(weak_alignment_mu(feat["nas_mean"][b], en_feat["nas_mean"][b], center=True), 5))
            curves["navca_raw"].append(round(weak_alignment_mu(feat["nav_mean"][b], en_feat["nav_mean"][b], center=False), 5))
            curves["navca_centered"].append(round(weak_alignment_mu(feat["nav_mean"][b], en_feat["nav_mean"][b], center=True), 5))

        per_lang_curves[lang] = curves

        def interior_peak(c: List[float]) -> float:
            return float(max(c[2 : L - 2]))

        def layer_mean(c: List[float]) -> float:
            return float(np.mean(c))

        # Copy exact existing residual geometry metrics from Step 6B/7C (same 256 FLORES sentences)
        g = geo_existing[lang]
        per_lang_scalars[lang] = {
            "raw_cosine_peak": float(g["raw_cosine_peak"]),
            "centered_cosine_peak": float(g["centered_cosine_peak"]),
            "linear_cka_peak": float(g["linear_cka_peak"]),
            "ov32_parallel_peak": float(g["ov32_parallel_peak"]),
            "ov32_nonparallel_peak": float(g["ov32_nonparallel_peak"]),
            "mexa_raw_peak": round(interior_peak(curves["mexa_raw"]), 5),
            "mexa_raw_mean": round(layer_mean(curves["mexa_raw"]), 5),
            "mexa_centered_peak": round(interior_peak(curves["mexa_centered"]), 5),
            "mexa_centered_mean": round(layer_mean(curves["mexa_centered"]), 5),
            "mexa_meanpool_raw_peak": round(interior_peak(curves["mexa_meanpool_raw"]), 5),
            "mexa_meanpool_centered_peak": round(interior_peak(curves["mexa_meanpool_centered"]), 5),
            "nasca_raw_mean": round(layer_mean(curves["nasca_raw"]), 5),
            "nasca_raw_peak": round(interior_peak(curves["nasca_raw"]), 5),
            "nasca_centered_mean": round(layer_mean(curves["nasca_centered"]), 5),
            "nasca_centered_peak": round(interior_peak(curves["nasca_centered"]), 5),
            "navca_raw_mean": round(layer_mean(curves["navca_raw"]), 5),
            "navca_raw_peak": round(interior_peak(curves["navca_raw"]), 5),
            "navca_centered_mean": round(layer_mean(curves["navca_centered"]), 5),
            "navca_centered_peak": round(interior_peak(curves["navca_centered"]), 5),
            "fertility": round(float(fert), 5),
            "neg_fertility": round(float(-fert), 5),
            "base_logprob_per_tok": round(float(feat["mean_logprob_per_tok"]), 5),
            "base_logprob_per_char": round(float(feat["mean_logprob_per_char"]), 5),
        }
        print(
            f"  [{lang}] {time.time()-tl0:.1f}s | MEXA(raw/cen)={per_lang_scalars[lang]['mexa_raw_peak']:.3f}/{per_lang_scalars[lang]['mexa_centered_peak']:.3f} | "
            f"NASCA(raw/cen)={per_lang_scalars[lang]['nasca_raw_peak']:.3f}/{per_lang_scalars[lang]['nasca_centered_peak']:.3f} | "
            f"NAVCA(raw/cen)={per_lang_scalars[lang]['navca_raw_peak']:.3f}/{per_lang_scalars[lang]['navca_centered_peak']:.3f} | "
            f"lp/tok={feat['mean_logprob_per_tok']:.3f} lp/ch={feat['mean_logprob_per_char']:.3f}"
        )
        del feat

    del model, en_feat
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Compute complete Chapter 3 correlation table (all metrics x 4 V2 benchmarks)
    # ------------------------------------------------------------------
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
        "gmmlu": [l for l in TARGET_LANGS if l in v2_scores["gmmlu"]],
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

    # Add 3-bench macro (Belebele / G-MMLU / SIB) and 4-bench macro (all 4 incl. XNLI)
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

    # Write authoritative CSV
    fieldnames = [
        "metric_key", "metric_label", "benchmark", "n_langs",
        "pearson_r", "ci95_lo", "ci95_hi", "pearson_p",
        "spearman_rho", "spearman_p",
        "partial_r_ctrl_fert", "partial_p_ctrl_fert",
        "steiger_p_vs_o32_raw", "steiger_p_vs_o32_partial",
    ]
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(csv_rows)

    # Extract 4-model Belebele-SW shift=0 (E1 Supplement 4)
    four_model_belebele_shift0 = {}
    for arm in ("qwen3_4b_base", "sw_fft", "baseline_lora_r64_all36", "pd_geoba_lora"):
        sp = TIER1_RUNS_DIR / arm / "summary.json"
        if sp.exists():
            sd = json.loads(sp.read_text(encoding="utf-8"))
            b0 = sd["results"]["belebele:sw"]
            bc = sd.get("cyclic", {}).get("belebele:sw", {})
            four_model_belebele_shift0[arm] = {
                "protocol_version": sd.get("protocol_version"),
                "shift0_acc": b0["acc"],
                "n_samples": b0["n_samples"],
                "n_clipped": b0["n_clipped"],
                "slot_a_pct": b0["slot_a_pct"],
                "cyclic_4shift_mean_acc_prev": bc.get("mean_acc"),
                "source_json": str(sp),
            }

    # Save full JSON with EVAL_RULES metadata
    cfg_sha = hashlib.sha256(CFG_PATH.read_bytes()).hexdigest() if CFG_PATH.exists() else ""
    payload = {
        "task_id": "E1-mexa-neuronxa",
        "protocol_version": "v2",
        "config_sha256": cfg_sha,
        "diag_source_json": str(DIAG_V2_JSON),
        "model": MODEL_PATH,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
        "elapsed_sec": round(time.time() - t0, 1),
        "n_languages": len(TARGET_LANGS),
        "n_flores_sentences": 256,
        "n_clipped_v2_scores": 0,
        "per_language_scalars": per_lang_scalars,
        "per_language_curves": per_lang_curves,
        "benchmark_correlations": bench_results,
        "macro_summary": macro_summary,
        "four_model_belebele_sw_shift0": four_model_belebele_shift0,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # ------------------------------------------------------------------
    # Plot layerwise curves (6 panels: MEXA raw/cen, NASCA raw/cen, NAVCA raw/cen)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2), dpi=220, sharex=True)
    layers = np.arange(L)
    highlight = {"fr": ("#2563eb", "FR (high)"), "ar": ("#d97706", "AR (mid)"), "bn": ("#7c3aed", "BN (low)"), "sw": ("#dc2626", "SW (low)"), "yo": ("#0f766e", "YO (ultralow)")}
    panel_specs = [
        (0, 0, "mexa_raw", "MEXA Raw (Weighted Mean, 19 langs)"),
        (0, 1, "nasca_raw", "NeuronXA-NASCA Raw (19 langs)"),
        (0, 2, "navca_raw", "NeuronXA-NAVCA Raw (19 langs)"),
        (1, 0, "mexa_centered", "MEXA Centered (19 langs)"),
        (1, 1, "nasca_centered", "NeuronXA-NASCA Centered (19 langs)"),
        (1, 2, "navca_centered", "NeuronXA-NAVCA Centered (19 langs)"),
    ]
    for r_i, c_i, ckey, title in panel_specs:
        ax = axes[r_i, c_i]
        for l in TARGET_LANGS:
            y_c = per_lang_curves[l][ckey]
            if l in highlight:
                clr, lbl = highlight[l]
                ax.plot(layers, y_c, color=clr, lw=1.9, label=lbl, zorder=4)
            else:
                ax.plot(layers, y_c, color="#94a3b8", lw=0.8, alpha=0.45, zorder=2)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_ylim(-0.02, 1.04)
        ax.grid(alpha=0.25)
        if r_i == 1:
            ax.set_xlabel("Transformer Block (0..35)")
        if c_i == 0:
            ax.set_ylabel("Weak Alignment Score $\\mu(C^{(\\ell)})$")
    axes[0, 0].legend(fontsize=7.5, loc="upper right")
    fig.suptitle("E1: Layerwise Curves of MEXA and NeuronXA (Raw vs Centered, Qwen3-4B, 19 Languages)", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_DIR / "fig_e1_layerwise_curves.png", bbox_inches="tight", dpi=220)
    fig.savefig(OUT_DIR / "fig_e1_layerwise_curves.pdf", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Write authoritative Markdown version of Chapter 3 table
    # ------------------------------------------------------------------
    ch3_md = [
        "# 第 3 章唯一数字真源表：跨语言能力相关性（Protocol v2 全量零截断）",
        "",
        f"> CSV 真源：`results/paper_numbers_v2/ch3_metric_correlations.csv`",
        f"> V2 能力分数真源：`results/rev1203_unified_eval/diag_19lang/runs/qwen3_4b_base_diag/summary.json`（`protocol_version=v2`，`total_n_clipped=0`）",
        f"> 模型与语料：`Qwen3-4B`，FLORES-200 dev 19 目标语 × 256 平行句；Belebele N=19 (900题)、G-MMLU N=8 (4语14,042+4语1,000)、SIB N=7 (204题A–G)、XNLI N=14 (5,010×3换位均值)",
        "",
        "## 宏观均值（3 主基准 Bel/G-MMLU/SIB 与 4 基准含 XNLI）及分基准 Pearson r",
        "",
        "| 指标 | Belebele (19) `r [CI] / par` | G-MMLU (8) `r [CI] / par` | SIB (7) `r [CI] / par` | XNLI (14) `r [CI] / par` | **3 主基准均值 `r / ρ / par`** | **4 基准均值 `r / ρ / par`** |",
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
        "| 指标 | Belebele (19) | G-MMLU (8) | SIB (7) | XNLI (14) |",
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

    OUT_CH3_MD.write_text("\n".join(ch3_md) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # Write E1 full factual report
    # ------------------------------------------------------------------
    rep = [
        "# E1 报告：MEXA / NeuronXA 复现、简单对照指标与第 3 章统一数字表",
        "",
        f"- **日期**：{payload['date']}",
        f"- **模型与语料**：`Qwen3-4B`（`bf16`），FLORES-200 dev 19 目标语（对照 EN）× 256 平行句（`max_length=192`）",
        f"- **V2 能力真源**：`results/rev1203_unified_eval/diag_19lang/runs/qwen3_4b_base_diag/summary.json`（`protocol_version=v2`，`total_n_clipped=0`）",
        f"- **脚本**：`scripts/rev1203_e1_mexa_neuronxa_and_ch3_table.py`",
        f"- **输出文件**：`results/rev1203_e1/e1_mexa_neuronxa_results.json`、`results/rev1203_e1/fig_e1_layerwise_curves.png`、`results/paper_numbers_v2/ch3_metric_correlations.csv`、`results/paper_numbers_v2/ch3_metric_correlations.md`",
        f"- **与 EVAL_RULES.md 的偏差**：无（全部评测分数均满足 `protocol_version=v2`、`n_clipped=0`；Global-MMLU 中 `fr/ar/bn/sw` 为全量 14,042 题，`es/id/te/ha` 本地数据集为全量 1,000 题）。",
        "",
        "## 1. MEXA 与 NeuronXA 实现公式与出处",
        "",
        "### 1.1 MEXA（Kargaran et al., ACL 2025）",
        "- 出处：Amir Hossein Kargaran, Ali Modarressi, Nafiseh Nikeghbal, Jana Diesner, François Yvon, Hinrich Schütze, *MEXA: Multilingual Evaluation of English-Centric LLMs via Cross-Lingual Alignment*, ACL 2025。",
        "- 句向量：残差流第 $\\ell$ 层输出 $\\mathbf{h}_t^{(\\ell)}$ 按 token 位置加权平均 $\\mathbf{h}^{(\\ell)}(s)=\\frac{\\sum_{t=1}^T t\\cdot \\mathbf{h}_t^{(\\ell)}}{\\sum_{t=1}^T t}$。",
        "- 对齐分（对称弱对齐 / P@1）：构造 $n\\times n$ 余弦相似度矩阵 $c_{ij}^{(\\ell)}=\\cos(\\mathbf{h}^{(\\ell)}(s_i^{L}),\\mathbf{h}^{(\\ell)}(s_j^{\\text{EN}}))$，计算",
        "$$\\mu(C^{(\\ell)})=\\frac{1}{n}\\sum_{i=1}^n \\mathbb{I}\\!\\left(c_{ii}^{(\\ell)} > \\max_{j\\neq i}\\{c_{ij}^{(\\ell)}, c_{ji}^{(\\ell)}\\}\\right).$$",
        "- 原版直接对 $\\mathbf{h}^{(\\ell)}(s)$ 计算余弦；去均值版先按语言在 $n=256$ 句上减去均值后再算余弦。层汇总同时报告内部层峰值 $\\max_{\\ell\\in[2,33]}\\mu(C^{(\\ell)})$ 与 36 层均值。",
        "",
        "### 1.2 NeuronXA（Huang et al., ACL 2025）",
        "- 出处：Chongxuan Huang, Yongshi Ye, Biao Fu, Qifeng Su, Xiaodong Shi, *From Neurons to Semantics: Evaluating Cross-Linguistic Alignment Capabilities of Large Language Models via Neurons Alignment*, ACL 2025 (arXiv:2507.14900)。",
        "- FFN 神经元状态（SwiGLU 层 $\\ell$ 门控激活 $a_t^{(\\ell)}=\\text{SiLU}(W_{\\text{gate}}\\tilde{\\mathbf{h}}_t^{(\\ell)})\\in\\mathbb{R}^{d_{\\text{ff}}}$）：",
        "  - **NASCA**（二值激活状态）：$n_t^{(\\ell)}=\\mathbb{I}(a_t^{(\\ell)}>0)$，句内对有效 token 取平均得到句向量 $N^{(\\ell)}(s)$；",
        "  - **NAVCA**（激活绝对值）：$v_t^{(\\ell)}=|a_t^{(\\ell)}|$，句内对有效 token 取平均得到句向量 $V^{(\\ell)}(s)$。",
        "- 对齐分采用与 MEXA 相同的对称弱对齐公式 $\\mu(C^{(\\ell)})$；同时报告原版与按语言去均值版、36 层均值（原论文聚合）与内部层峰值。",
        "",
        "## 2. 完整相关性结果（见 `results/paper_numbers_v2/ch3_metric_correlations.csv`）",
        "",
        *ch3_md[7:],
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
        rep.append(
            f"| {clbl} | {b6_m:.4f} | {b19_m:.4f} | {np.mean(pks):.4f} `[{min(pks):.3f}, {max(pks):.3f}]` | `{fr_pk:.3f}` vs `{sw_pk:.3f}` |"
        )

    rep.extend([
        "",
        "## 4. 历史数字差异溯源（补充 3）",
        "",
        "1. **原始余弦（Raw Cosine）相关系数的 4 处历史数字**：",
        "   - `0.427`（精确 `0.4271`）：来自旧版 Step 7C（`max_length=1536, bs=8`）的 Belebele 19 语结果（`results/legacy/legacy_step6b_multibench_correlation_unclipped.json`），曾被 T0.1 引用。",
        "   - `0.412`（Belebele）、`0.444`（G-MMLU-1k）与 `0.386`（Bel/G-MMLU-1k/SIB 三基准平均）：来自 12 月 3 日傍晚的 **V2 中间预览运行**（彼时 `max_length=2048`，TE 在 Belebele 有 2 题截断、BN/TE 在 G-MMLU-1k 有截断，且 G-MMLU 尚未跑全量 14,042 题）。",
        f"   - **V2 全量零截断最终值**（`max_length=8192, bs=1, clip=0`，写入 `ch3_metric_correlations.csv`）：Belebele **`{bench_results['belebele']['raw_cosine_peak']['pearson_r']:.4f}`**、G-MMLU **`{bench_results['gmmlu']['raw_cosine_peak']['pearson_r']:.4f}`**、SIB **`{bench_results['sib200']['raw_cosine_peak']['pearson_r']:.4f}`**、XNLI **`{bench_results['xnli']['raw_cosine_peak']['pearson_r']:.4f}`**；3 主基准均值 **`{macro_summary['macro_3bench_main']['raw_cosine_peak']['pearson_r']:.4f}`**，4 基准均值 **`{macro_summary['macro_4bench_all']['raw_cosine_peak']['pearson_r']:.4f}`**。",
        "2. **O_32 vs 去均值余弦在 Belebele 上的 Steiger p 值（`5e-6` vs `9e-6`）**：",
        "   - `5e-6`（精确 `5.0e-6`，`r1=0.9771 vs r2=0.7828`）：来自 T0.3 验证脚本（`results/rev1203_stats/t03_stats_verification.json`），输入为旧版 Step 7C（`1536, bs=8`）Belebele 分数。",
        f"   - **`9e-6`**（精确 `{bench_results['belebele']['centered_cosine_peak']['steiger_p_vs_o32_raw']:.4g}`，`r1=0.9755 vs r2=0.7828`；偏相关 `{bench_results['belebele']['centered_cosine_peak']['steiger_p_vs_o32_partial']:.4g}`）：为 **V2 全量零截断最终值**。",
        "",
        "## 5. 4 个代表模型 Belebele-SW `shift=0` 准确率更正（补充 4）",
        "",
        "按 `EVAL_RULES.md`，Belebele 主指标为原始选项顺序（`shift=0`）准确率（此前决策记录误引了 4 次轮换均值）：",
        "",
        "| 模型 | **V2 `shift=0` 准确率（主指标）** | 样本数 / 截断 | 选 A 比例 | 此前所引 4 换位均值 |",
        "|---|---:|---|---:|---:|",
    ])
    for arm, info in four_model_belebele_shift0.items():
        rep.append(
            f"| `{arm}` | **{info['shift0_acc']:.2f}%** | {info['n_samples']} / {info['n_clipped']} | {info['slot_a_pct']:.1f}% | {info['cyclic_4shift_mean_acc_prev']:.2f}% |"
        )

    OUT_REPORT_MD.write_text("\n".join(rep) + "\n", encoding="utf-8")
    print(f"[E1] ALL DONE in {time.time() - t0:.1f}s -> {OUT_CSV}, {OUT_JSON}, {OUT_REPORT_MD}")


if __name__ == "__main__":
    main()
