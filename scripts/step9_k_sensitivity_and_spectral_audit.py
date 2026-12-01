#!/usr/bin/env python3
"""
Step 9: Zero-Training K-Sensitivity, Parameter-Free Spectral Overlap, Singular Spectrum,
and Cross-Layer Principal-Angle / Subspace-Capture Diagnostic across all 5 Models (4 Families).

Reuses the locked 4-benchmark scores from Step 6B / Step 8 JSONs and runs ONLY the fast
FLORES-200 (N=256, 20 languages) forward pass per model (~35-55s/model on 1x RTX 3090).

Outputs:
  - reports/step9_spectral_audit/results.json
  - reports/step9_spectral_audit/fig_k_sensitivity_and_spectral_audit.{png,pdf}
"""
from __future__ import annotations

import gc
import json
import math
import os
import time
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

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
OUT_DIR = PROJECT_ROOT / "reports" / "step9_spectral_audit"
FLORES_DIR = Path("/data1/lixiaoyang/datasets/flores200-meta-20261031/flores200_dataset/dev")

LANG_META = [
    ("en", "eng_Latn", "English", "pivot"),
    ("es", "spa_Latn", "Spanish", "high_latin"),
    ("fr", "fra_Latn", "French", "high_latin"),
    ("de", "deu_Latn", "German", "high_latin"),
    ("id", "ind_Latn", "Indonesian", "mid_latin"),
    ("vi", "vie_Latn", "Vietnamese", "mid_latin"),
    ("tr", "tur_Latn", "Turkish", "mid_latin"),
    ("ru", "rus_Cyrl", "Russian", "high_nonlatin"),
    ("zh", "zho_Hans", "Chinese", "high_nonlatin"),
    ("el", "ell_Grek", "Greek", "mid_nonlatin"),
    ("bg", "bul_Cyrl", "Bulgarian", "mid_nonlatin"),
    ("ar", "arb_Arab", "Arabic", "mid_nonlatin"),
    ("th", "tha_Thai", "Thai", "mid_nonlatin"),
    ("hi", "hin_Deva", "Hindi", "mid_nonlatin"),
    ("ur", "urd_Arab", "Urdu", "low_nonlatin"),
    ("bn", "ben_Beng", "Bengali", "low_nonlatin"),
    ("te", "tel_Telu", "Telugu", "low_nonlatin"),
    ("sw", "swh_Latn", "Swahili", "low_latin"),
    ("ha", "hau_Latn", "Hausa", "ultralow_latin"),
    ("yo", "yor_Latn", "Yoruba", "ultralow_latin"),
]
TARGET_LANGS = [x for x in LANG_META if x[0] != "en"]
PROBE_LANGS = ["es", "ar", "bn", "sw"]

K_GRID = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192]
K_NONPAR_GRID = [1, 2, 4, 8, 16, 32, 48, 64, 96]

MODELS = [
    (
        "Qwen2.5-1.5B",
        "/data0/users/lixiaoyang/models/Qwen2.5-1.5B-Instruct",
        PROJECT_ROOT / "results" / "step6b_qwen25_1p5b_multibench.json",
    ),
    (
        "Qwen3-4B",
        "/data0/users/lixiaoyang/models/Qwen3-4B",
        PROJECT_ROOT / "results" / "step6b_multibench_correlation_unclipped.json",
    ),
    (
        "Mistral-7B",
        "/data0/users/lixiaoyang/models/Mistral-7B-v0.1",
        PROJECT_ROOT / "results" / "step6b_mistral7b_multibench.json",
    ),
    (
        "Qwen3-8B",
        "/data0/users/lixiaoyang/models/Qwen3-8B",
        PROJECT_ROOT / "reports" / "step8_qwen3_8b_multibench" / "results.json",
    ),
    (
        "Llama-3.1-8B",
        "/data1/lixiaoyang/models/Llama-3.1-8B-Instruct",
        PROJECT_ROOT / "reports" / "step8_llama31_8b_multibench" / "results.json",
    ),
]


def load_flores_dev(n: int = 256) -> Dict[str, List[str]]:
    out = {}
    for short, code, _, _ in LANG_META:
        p = FLORES_DIR / f"{code}.dev"
        lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        out[short] = lines[:n]
    return out


@torch.no_grad()
def extract_flores_states(
    model, tokenizer, texts: List[str], batch_size: int = 16, max_length: int = 192
) -> np.ndarray:
    """Returns (L, N, D) mean-pooled block outputs B0..B_{L-1}."""
    device = next(model.parameters()).device
    n_blocks = model.config.num_hidden_layers
    hidden_dim = model.config.hidden_size
    n = len(texts)
    out = np.zeros((n_blocks, n, hidden_dim), dtype=np.float32)

    for s in range(0, n, batch_size):
        batch = texts[s : s + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(device)
        mask = enc["attention_mask"].unsqueeze(-1).float()
        denom = mask.sum(dim=1).clamp(min=1.0)
        res = model(**enc, output_hidden_states=True, use_cache=False)
        for b in range(n_blocks):
            hs = res.hidden_states[b + 1].float()
            out[b, s : s + len(batch)] = ((hs * mask).sum(dim=1) / denom).cpu().numpy()
        del enc, res
    return out


def centered_svd_via_gram(x: np.ndarray, max_k: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact top-max_k singular values and right singular vectors of centered x (N x D)
    via Gram eigendecomposition (fast when N <= D).
    Returns:
      s: (r,) singular values descending
      vt: (r, D) orthonormal right singular vectors
    """
    xc = x.astype(np.float64) - x.mean(axis=0, keepdims=True)
    n, d = xc.shape
    r = min(max_k, n - 1, d)
    gram = xc @ xc.T
    evals, evecs = np.linalg.eigh(gram)
    order = np.argsort(evals)[::-1]
    evals_pos = np.maximum(evals[order], 0.0)
    # Effective non-zero rank up to r
    evals_r = np.maximum(evals_pos[:r], 1e-24)
    s = np.sqrt(evals_r)
    u_r = evecs[:, order[:r]]
    vt = (u_r.T @ xc) / s[:, None]
    # All singular values (for full spectrum / effective rank / explained variance)
    all_s = np.sqrt(evals_pos[: n - 1])
    return all_s, vt


def effective_rank(vals: np.ndarray) -> float:
    vals = np.maximum(vals, 0.0)
    tot = float(vals.sum())
    if tot <= 1e-24:
        return 1.0
    p = vals / tot
    p = p[p > 1e-24]
    return float(np.exp(-np.sum(p * np.log(p))))


def partial_corr(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    # residualize x and y on z
    z_mat = np.column_stack([np.ones_like(z), z])
    bx, *_ = np.linalg.lstsq(z_mat, x, rcond=None)
    by, *_ = np.linalg.lstsq(z_mat, y, rcond=None)
    rx = x - z_mat @ bx
    ry = y - z_mat @ by
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return 0.0
    return float(stats.pearsonr(rx, ry)[0])


def compute_composite_scores(scores_dict: dict, langs: List[str]) -> Dict[str, Dict[str, float]]:
    """
    Returns per-benchmark score dict and 4-benchmark macro-average composite across available benchmarks
    (matching the paper's 4-benchmark summary protocol: average z-standardized or mean benchmark accs;
    we compute BOTH mean-of-4-benchmarks per-benchmark Pearson r AND 19-lang macro composite).
    """
    out = {}
    for bkey in ("belebele", "xnli", "gmmlu", "sib200"):
        out[bkey] = {l: float(scores_dict[bkey][l]) for l in langs if l in scores_dict.get(bkey, {})}
    return out


def analyze_model(tag: str, model_path: str, json_path: Path, flores_texts: Dict[str, List[str]]) -> dict:
    t0 = time.monotonic()
    print(f"\n=== [{tag}] Loading {model_path} ===", flush=True)
    locked = json.loads(json_path.read_text(encoding="utf-8"))
    scores = locked["scores"]
    geo_locked = locked["geometry"]
    fert_map = {l: float(geo_locked[l]["fertility"]) for l, *_ in TARGET_LANGS}

    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).cuda()
    model.eval()
    n_blocks = model.config.num_hidden_layers
    hidden_dim = model.config.hidden_size

    # Extract EN states once
    en_states = extract_flores_states(model, tok, flores_texts["en"])
    half = en_states.shape[1] // 2

    # Precompute EN SVD (full 256 and split-half 0:128) for every layer
    en_svd = []
    en_svd_half = []
    en_spec_summary = []
    for b in range(n_blocks):
        all_s, vt = centered_svd_via_gram(en_states[b], max_k=192)
        en_svd.append((all_s, vt))
        all_sh, vth = centered_svd_via_gram(en_states[b, :half], max_k=96)
        en_svd_half.append((all_sh, vth))

        var = all_s ** 2
        cum_var = np.cumsum(var) / max(var.sum(), 1e-24)
        en_spec_summary.append({
            "layer": b,
            "erank_var": round(effective_rank(var), 2),
            "erank_sv": round(effective_rank(all_s), 2),
            "cumvar_k8": round(float(cum_var[min(7, len(cum_var) - 1)]), 4),
            "cumvar_k16": round(float(cum_var[min(15, len(cum_var) - 1)]), 4),
            "cumvar_k32": round(float(cum_var[min(31, len(cum_var) - 1)]), 4),
            "cumvar_k64": round(float(cum_var[min(63, len(cum_var) - 1)]), 4),
            "cumvar_k128": round(float(cum_var[min(127, len(cum_var) - 1)]), 4),
            "top64_sv_norm": [round(float(x / max(all_s[0], 1e-12)), 4) for x in all_s[:64]],
        })

    # Per-language metrics across all K_GRID + parameter-free spectral metrics
    metric_peaks: Dict[str, Dict[str, float]] = {}
    probe_details: Dict[str, dict] = {}

    for short, code, name, tier in TARGET_LANGS:
        tgt_states = extract_flores_states(model, tok, flores_texts[short])
        per_metric_curves: Dict[str, List[float]] = {f"O_{k}": [] for k in K_GRID}
        for k in K_NONPAR_GRID:
            per_metric_curves[f"O_{k}_nonpar"] = []
        for mk in ("spec_sqrt_cka", "spec_cka_s4", "spec_log_ov", "O_erank_var", "O_erank_sv"):
            per_metric_curves[mk] = []

        is_probe = short in PROBE_LANGS
        probe_layers_info = []

        for b in range(n_blocks):
            s_en, vt_en = en_svd[b]
            s_tg, vt_tg = centered_svd_via_gram(tgt_states[b], max_k=192)
            # Full overlap matrix M_ij = (u_i^T v_j)^2 for i,j < 192
            M = (vt_en @ vt_tg.T) ** 2  # (192, 192)
            # Cumulative sum over top-k x top-k
            for k in K_GRID:
                k_eff = min(k, M.shape[0], M.shape[1])
                per_metric_curves[f"O_{k}"].append(float(M[:k_eff, :k_eff].sum() / k_eff))

            # Adaptive effective-rank k (from EN spectrum at layer b)
            k_ev = max(1, min(192, int(round(effective_rank(s_en ** 2)))))
            k_es = max(1, min(192, int(round(effective_rank(s_en)))))
            per_metric_curves["O_erank_var"].append(float(M[:k_ev, :k_ev].sum() / k_ev))
            per_metric_curves["O_erank_sv"].append(float(M[:k_es, :k_es].sum() / k_es))

            # Parameter-free spectral overlaps on top-192 (captures >99.5% of variance of 256 samples)
            r_s = min(len(s_en), len(s_tg), M.shape[0])
            se = s_en[:r_s]
            st = s_tg[:r_s]
            # 1. Square-root covariance CKA (weights = sigma_i, so sigma_i * sigma_j -> quadratic instead of 4th power!)
            num_sqrt = float((se[:, None] * st[None, :] * M[:r_s, :r_s]).sum())
            den_sqrt = math.sqrt(float((se ** 2).sum()) * float((st ** 2).sum()))
            per_metric_curves["spec_sqrt_cka"].append(num_sqrt / max(den_sqrt, 1e-24))

            # 2. Standard Linear CKA via SVD (weights = sigma_i^2, i.e. 4th power in numerator)
            num_s4 = float(((se ** 2)[:, None] * (st ** 2)[None, :] * M[:r_s, :r_s]).sum())
            den_s4 = math.sqrt(float((se ** 4).sum()) * float((st ** 4).sum()))
            per_metric_curves["spec_cka_s4"].append(num_s4 / max(den_s4, 1e-24))

            # 3. Log-dampened singular weights: w_i = log(1 + s_i / median(s))
            we = np.log1p(se / max(float(np.median(se)), 1e-12))
            wt = np.log1p(st / max(float(np.median(st)), 1e-12))
            num_log = float((we[:, None] * wt[None, :] * M[:r_s, :r_s]).sum())
            den_log = math.sqrt(float((we ** 2).sum()) * float((wt ** 2).sum()))
            per_metric_curves["spec_log_ov"].append(num_log / max(den_log, 1e-24))

            # Non-parallel split half (EN[0:128] vs TGT[128:256])
            _, vt_enh = en_svd_half[b]
            _, vt_tgh = centered_svd_via_gram(tgt_states[b, half : 2 * half], max_k=96)
            Mh = (vt_enh @ vt_tgh.T) ** 2
            for k in K_NONPAR_GRID:
                k_eff = min(k, Mh.shape[0], Mh.shape[1])
                per_metric_curves[f"O_{k}_nonpar"].append(float(Mh[:k_eff, :k_eff].sum() / k_eff))

            # Probe principal angles & subspace capture ratio across ALL layers for ES/AR/BN/SW
            if is_probe:
                proj32 = vt_en[:32] @ vt_tg[:32].T
                pa_s = np.linalg.svd(proj32, compute_uv=False)
                cos2_pa = np.clip(pa_s ** 2, 0.0, 1.0)
                # Variance capture ratio: fraction of centered TGT variance lying in EN's Top-k subspace
                xc_tg = tgt_states[b].astype(np.float64) - tgt_states[b].mean(axis=0, keepdims=True)
                tot_var_tg = float(np.sum(xc_tg ** 2))
                cap_k8 = float(np.sum((xc_tg @ vt_en[:8].T) ** 2)) / max(tot_var_tg, 1e-24)
                cap_k32 = float(np.sum((xc_tg @ vt_en[:32].T) ** 2)) / max(tot_var_tg, 1e-24)
                cap_k64 = float(np.sum((xc_tg @ vt_en[:64].T) ** 2)) / max(tot_var_tg, 1e-24)
                en_var32 = en_spec_summary[b]["cumvar_k32"]
                probe_layers_info.append({
                    "layer": b,
                    "o32": round(per_metric_curves["O_32"][-1], 5),
                    "cos2_pa_32": [round(float(v), 4) for v in cos2_pa],
                    "pa_gt_05": int(np.sum(cos2_pa >= 0.5)),
                    "pa_gt_02": int(np.sum(cos2_pa >= 0.2)),
                    "cap_k8": round(cap_k8, 4),
                    "cap_k32": round(cap_k32, 4),
                    "cap_k64": round(cap_k64, 4),
                    "rel_cap_k32": round(cap_k32 / max(en_var32, 1e-6), 4),
                    "tgt_erank_var": round(effective_rank(s_tg ** 2), 2),
                    "tgt_erank_sv": round(effective_rank(s_tg), 2),
                })

        # Take peak over all layers (same as step6b max(c_ovp))
        metric_peaks[short] = {mk: round(float(max(vals)), 5) for mk, vals in per_metric_curves.items()}
        if is_probe:
            probe_details[short] = {
                "o32_curve": [round(v, 5) for v in per_metric_curves["O_32"]],
                "layers": probe_layers_info,
            }
        del tgt_states

    # Compute correlations against locked 4 benchmarks
    all_metric_names = list(next(iter(metric_peaks.values())).keys())
    bench_corrs: Dict[str, Dict[str, dict]] = {}
    for bkey in ("belebele", "xnli", "gmmlu", "sib200"):
        langs = [l for l in scores.get(bkey, {}).keys() if l != "en" and l in metric_peaks]
        ys = np.array([float(scores[bkey][l]) for l in langs])
        zs = np.array([fert_map[l] for l in langs])
        bench_corrs[bkey] = {}
        for mk in all_metric_names:
            xs = np.array([metric_peaks[l][mk] for l in langs])
            pr = float(stats.pearsonr(xs, ys)[0])
            sr = float(stats.spearmanr(xs, ys)[0])
            par_r = partial_corr(xs, ys, zs)
            bench_corrs[bkey][mk] = {
                "pearson_r": round(pr, 4),
                "spearman_rho": round(sr, 4),
                "partial_r": round(par_r, 4),
            }

    # Macro average across the 4 benchmarks (for Mistral exclude chance-level XNLI separately too)
    macro_4b = {}
    macro_above_chance = {}
    above_chance_benches = [b for b in ("belebele", "xnli", "gmmlu", "sib200") if not (tag == "Mistral-7B" and b == "xnli")]
    for mk in all_metric_names:
        macro_4b[mk] = {
            "pearson_r": round(float(np.mean([bench_corrs[b][mk]["pearson_r"] for b in ("belebele", "xnli", "gmmlu", "sib200")])), 4),
            "spearman_rho": round(float(np.mean([bench_corrs[b][mk]["spearman_rho"] for b in ("belebele", "xnli", "gmmlu", "sib200")])), 4),
            "partial_r": round(float(np.mean([bench_corrs[b][mk]["partial_r"] for b in ("belebele", "xnli", "gmmlu", "sib200")])), 4),
        }
        macro_above_chance[mk] = {
            "pearson_r": round(float(np.mean([bench_corrs[b][mk]["pearson_r"] for b in above_chance_benches])), 4),
            "spearman_rho": round(float(np.mean([bench_corrs[b][mk]["spearman_rho"] for b in above_chance_benches])), 4),
            "partial_r": round(float(np.mean([bench_corrs[b][mk]["partial_r"] for b in above_chance_benches])), 4),
        }

    # Parallel vs non-parallel agreement across K_NONPAR_GRID
    par_nonpar = {}
    for k in K_NONPAR_GRID:
        xp = np.array([metric_peaks[l][f"O_{k}"] for l, *_ in TARGET_LANGS])
        xnp = np.array([metric_peaks[l][f"O_{k}_nonpar"] for l, *_ in TARGET_LANGS])
        par_nonpar[str(k)] = round(float(stats.pearsonr(xp, xnp)[0]), 4)

    elapsed = round(time.monotonic() - t0, 1)
    print(f"  [{tag}] Done in {elapsed}s (L={n_blocks}, D={hidden_dim})", flush=True)
    for mk in ("O_1", "O_4", "O_8", "O_16", "O_32", "O_64", "O_128", "O_erank_var", "O_erank_sv", "spec_sqrt_cka", "spec_cka_s4", "spec_log_ov"):
        mc = macro_above_chance[mk]
        print(f"    {mk:15s} | above-chance macro r={mc['pearson_r']:.4f}  rho={mc['spearman_rho']:.4f}  partial_r={mc['partial_r']:.4f}", flush=True)

    del model, tok, en_states
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model": model_path,
        "n_layers": n_blocks,
        "hidden_dim": hidden_dim,
        "elapsed_sec": elapsed,
        "en_spectrum": en_spec_summary,
        "metric_peaks": metric_peaks,
        "bench_corrs": bench_corrs,
        "macro_4b": macro_4b,
        "macro_above_chance": macro_above_chance,
        "par_vs_nonpar_r": par_nonpar,
        "probe_details": probe_details,
    }


def make_figure(all_res: dict, out_dir: Path):
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2), dpi=220)
    plt.rcParams.update({"font.size": 10})

    colors = {
        "Qwen2.5-1.5B": "#2563eb",
        "Qwen3-4B": "#0f766e",
        "Mistral-7B": "#d97706",
        "Qwen3-8B": "#7c3aed",
        "Llama-3.1-8B": "#dc2626",
    }

    # Panel A: K-sensitivity curve (Pearson r vs k, log-x) across all 5 models + spectral parameter-free markers
    ax = axes[0, 0]
    ks = K_GRID
    mean_curve = np.zeros(len(ks))
    for tag, res in all_res.items():
        ys = [res["macro_above_chance"][f"O_{k}"]["pearson_r"] for k in ks]
        mean_curve += np.array(ys) / len(all_res)
        ax.plot(ks, ys, marker="o", lw=1.8, ms=4.5, color=colors[tag], alpha=0.82, label=tag)
    ax.plot(ks, mean_curve, color="#111827", lw=2.8, ls="--", marker="s", ms=5.0, label="5-Model Mean")
    ax.axvline(32, color="#0f766e", ls=":", lw=1.5, alpha=0.8)
    ax.axvspan(16, 64, color="#10b981", alpha=0.08, label="Optimal Plateau [16, 64]")

    # Horizontal reference lines for 5-model mean of CKA (sigma^4) vs Sqrt-CKA (sigma^2) vs ERank-SV
    cka_mean = float(np.mean([r["macro_above_chance"]["spec_cka_s4"]["pearson_r"] for r in all_res.values()]))
    sqrt_mean = float(np.mean([r["macro_above_chance"]["spec_sqrt_cka"]["pearson_r"] for r in all_res.values()]))
    erank_sv_mean = float(np.mean([r["macro_above_chance"]["O_erank_sv"]["pearson_r"] for r in all_res.values()]))
    ax.axhline(cka_mean, color="#94a3b8", ls="-.", lw=1.4, label=f"Linear CKA ($\\sigma^4$): {cka_mean:.3f}")
    ax.axhline(sqrt_mean, color="#f59e0b", ls="-.", lw=1.5, label=f"Sqrt-CKA ($\\sigma^2$, no-$k$): {sqrt_mean:.3f}")
    ax.axhline(erank_sv_mean, color="#ec4899", ls="--", lw=1.5, label=f"Auto $k=\\mathrm{{eRank}}_{{\\sigma}}$: {erank_sv_mean:.3f}")

    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128, 192])
    ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64", "128", "192"])
    ax.set_xlabel("Subspace Dimension $k$ (log scale)")
    ax.set_ylabel("Macro Pearson $r$ (Above-Chance Benchmarks)")
    ax.set_title("(A) $O_k$ Sensitivity Across 5 Models (4 Families) vs Parameter-Free Spectral Metrics", fontweight="bold")
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(fontsize=7.6, ncol=2, loc="lower left", framealpha=0.92)

    # Panel B: Singular Value Spectrum & Cumulative Explained Variance (Qwen3-4B Early / Mid / Late)
    ax = axes[0, 1]
    q4 = all_res["Qwen3-4B"]
    L4 = q4["n_layers"]
    pick_layers = [(2, "Early (B2)", "#2563eb"), (L4 // 2, f"Middle (B{L4//2})", "#0f766e"), (L4 - 2, f"Late (B{L4-2})", "#dc2626")]
    ax2 = ax.twinx()
    for b, lbl, col in pick_layers:
        sv = np.array(q4["en_spectrum"][b]["top64_sv_norm"])
        dims = np.arange(1, len(sv) + 1)
        ax.plot(dims, sv, lw=2.1, color=col, label=f"{lbl} $\\sigma_i/\\sigma_1$ (eRank$_\\sigma$={q4['en_spectrum'][b]['erank_sv']:.0f}, eRank$_{{\\sigma^2}}$={q4['en_spectrum'][b]['erank_var']:.0f})")
        # cumulative variance on top 64 scaled to known cumvar_k64
        cvar = np.cumsum(sv ** 2)
        cvar = cvar / cvar[-1] * q4["en_spectrum"][b]["cumvar_k64"] * 100.0
        ax2.plot(dims, cvar, lw=1.5, ls="--", color=col, alpha=0.65)
    ax.axvline(32, color="#111827", ls=":", lw=1.3)
    ax.set_xlabel("Principal Direction Index $i$ (1..64)")
    ax.set_ylabel("Normalized Singular Value $\\sigma_i / \\sigma_1$ (solid)")
    ax2.set_ylabel("Cumulative Explained Variance % (dashed)")
    ax.set_title("(B) Qwen3-4B Centered EN Spectrum: Sharp Decay & Effective Rank", fontweight="bold")
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(fontsize=8.0, loc="center right", framealpha=0.92)

    # Panel C: Cross-Layer Principal Angle Spectrum cos^2(theta_i) for Qwen3-4B EN-SW & EN-ES
    ax = axes[1, 0]
    sw_layers = q4["probe_details"]["sw"]["layers"]
    es_layers = q4["probe_details"]["es"]["layers"]
    for b, lbl, col in [(2, "SW Early (B2)", "#2563eb"), (18, "SW Middle (B18, Peak)", "#0f766e"), (34, "SW Late (B34)", "#dc2626")]:
        c2 = sw_layers[b]["cos2_pa_32"]
        ax.plot(np.arange(1, 33), c2, marker="o", ms=3.5, lw=2.0, color=col, label=f"{lbl} ($O_{{32}}$={sw_layers[b]['o32']:.3f})")
    c2_es = es_layers[18]["cos2_pa_32"]
    ax.plot(np.arange(1, 33), c2_es, marker="^", ms=3.5, lw=1.8, ls="--", color="#7c3aed", label=f"ES Middle (B18, High-Res, $O_{{32}}$={es_layers[18]['o32']:.3f})")
    ax.axhline(0.5, color="#64748b", ls=":", lw=1.2)
    ax.set_xlabel("Principal Angle Rank $i$ (within Top-32 Subspace)")
    ax.set_ylabel("Principal Angle Overlap $\\cos^2 \\theta_i$")
    ax.set_title("(C) Qwen3-4B Principal Angles $\\cos^2\\theta_i$: Not Uniform Inside Top-32!", fontweight="bold")
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(fontsize=8.2, loc="upper right", framealpha=0.92)

    # Panel D: Cross-Layer Phase Transition — Fraction of TGT Variance Captured by EN Top-32 Subspace
    ax = axes[1, 1]
    depths = np.arange(L4) / (L4 - 1)
    en_c32 = [q4["en_spectrum"][b]["cumvar_k32"] * 100.0 for b in range(L4)]
    ax.plot(depths, en_c32, color="#111827", lw=2.2, ls="--", label="EN Self-Variance in EN Top-32 (%)")
    l_cols = {"es": "#7c3aed", "ar": "#2563eb", "bn": "#d97706", "sw": "#dc2626"}
    for lg in PROBE_LANGS:
        cap = [x["cap_k32"] * 100.0 for x in q4["probe_details"][lg]["layers"]]
        ax.plot(depths, cap, lw=2.1, color=l_cols[lg], label=f"{lg.upper()} Variance Inside EN Top-32 (%)")
    ax.set_xlabel("Normalized Layer Depth $\\ell / (L - 1)$")
    ax.set_ylabel("Centered Variance Inside EN Top-32 Subspace (%)")
    ax.set_title("(D) Cross-Layer Subspace Phase Transition (Split $\\to$ Merge $\\to$ Split)", fontweight="bold")
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(fontsize=8.2, loc="lower center", framealpha=0.92)

    plt.tight_layout()
    fig.savefig(out_dir / "fig_k_sensitivity_and_spectral_audit.png", dpi=220, bbox_inches="tight")
    fig.savefig(out_dir / "fig_k_sensitivity_and_spectral_audit.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.monotonic()
    flores_texts = load_flores_dev(256)
    all_res = {}
    for tag, mpath, jpath in MODELS:
        all_res[tag] = analyze_model(tag, mpath, jpath, flores_texts)

    (OUT_DIR / "results.json").write_text(json.dumps(all_res, indent=2, ensure_ascii=False), encoding="utf-8")
    make_figure(all_res, OUT_DIR)
    print(f"\n=== ALL 5 MODELS COMPLETE in {time.monotonic() - t_all:.1f}s! ===", flush=True)
    print(f"Saved: {OUT_DIR / 'results.json'}", flush=True)
    print(f"Saved: {OUT_DIR / 'fig_k_sensitivity_and_spectral_audit.png'}", flush=True)


if __name__ == "__main__":
    main()
