#!/usr/bin/env python3
"""
Rev1204 Study: Sentence-Mean vs Token-Level vs Last-Token vs Position-Weighted Pooling for O_k.

Answers the core mechanistic question on Qwen3-4B (19 target languages x 256 FLORES-200
parallel sentences x all 36 layers, strictly V2 full zero-clipped benchmark scores):
  1) Sentence-level representations:
       - sent_mean_all:         mean over all tokens [0..T-1], cross-sentence centered (current default)
       - sent_mean_drop0:       mean over tokens [1..T-1] (drop token 0 sink), cross-sentence centered
       - sent_pos_weighted:     linear position-weighted mean over [1..T-1], cross-sentence centered
       - sent_last_tok:         final non-pad token h_{T-1}, cross-sentence centered
       - sent_tok1:             first non-sink token h_1 (local token control), cross-sentence centered
  2) Token-level representations (testing individual token subspace vs sentence-mean subspace):
       - token_level_drop0:     ALL tokens [1..T-1] stacked -> (N_tok, D), centered across tokens, SVD top-k
       - token_level_within_sent_centered: tokens [1..T-1] with each sentence's own mean subtracted
                                (pure within-sentence syntactic/lexical variation, ZERO sentence-topic signal!)
  3) Rank sensitivity sweep k in {4, 8, 16, 32, 64, 128} on sent_mean_all, sent_mean_drop0, and token_level_drop0.

Uses exact covariance eigendecomposition for token-level (D x D = 2560 x 2560 accumulated on GPU in fp64!)
so memory is tiny and speed is ~90s total on 1 GPU.
"""
from __future__ import annotations

import argparse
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
OUT_DIR = ROOT / "results" / "rev1204_o32_pooling_study"
OUT_JSON = OUT_DIR / "o32_pooling_and_token_study.json"
OUT_MD = ROOT / "docs" / "O32_POOLING_AND_TOKEN_LEVEL_STUDY.md"

KS_SWEEP = (4, 8, 16, 32, 64, 128)
MAX_K = max(KS_SWEEP)


def topk_basis_from_matrix(X: np.ndarray, max_k: int = MAX_K) -> Tuple[np.ndarray, float]:
    """Centered thin SVD -> (V_topk [D, k], var_explained_32)."""
    Xc = X.astype(np.float64) - X.astype(np.float64).mean(axis=0, keepdims=True)
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    s2 = S * S
    var32 = float(np.sum(s2[:32]) / max(float(np.sum(s2)), 1e-18))
    k_use = min(max_k, Vt.shape[0])
    return Vt[:k_use].T.copy(), var32


def topk_basis_from_cov(cov: np.ndarray, max_k: int = MAX_K) -> Tuple[np.ndarray, float]:
    """Symmetric eigendecomposition of (D, D) covariance -> (V_topk [D, k], var_explained_32)."""
    evals, evecs = np.linalg.eigh(cov)
    evals = np.maximum(evals[::-1], 0.0)
    evecs = evecs[:, ::-1]
    var32 = float(np.sum(evals[:32]) / max(float(np.sum(evals)), 1e-18))
    return evecs[:, :max_k].copy(), var32


def overlap_k(Va: np.ndarray, Vb: np.ndarray, k: int = 32) -> float:
    M = Va[:, :k].T @ Vb[:, :k]
    return float(np.sum(M * M) / float(k))


@torch.no_grad()
def extract_all_modes_for_lang(
    model, tokenizer, texts: List[str], batch_size: int = 16, max_length: int = 192
) -> Dict[str, Tuple[List[np.ndarray], List[float]]]:
    """
    Single forward pass over 256 texts extracting exact top-MAX_K subspaces across all 36 layers for:
      - sent_mean_all
      - sent_mean_drop0
      - sent_pos_weighted (drop0)
      - sent_last_tok
      - sent_tok1
      - token_level_drop0 (exact D x D centered token covariance on GPU!)
      - token_within_sent (exact D x D within-sentence-demeaned token covariance on GPU!)
    """
    device = next(model.parameters()).device
    L = model.config.num_hidden_layers
    D = model.config.hidden_size
    N = len(texts)

    sent_mean_all = np.zeros((L, N, D), dtype=np.float32)
    sent_mean_drop0 = np.zeros((L, N, D), dtype=np.float32)
    sent_pos_w = np.zeros((L, N, D), dtype=np.float32)
    sent_last = np.zeros((L, N, D), dtype=np.float32)
    sent_tok1 = np.zeros((L, N, D), dtype=np.float32)

    # Exact streaming second-moment accumulators on GPU in float64 -> zero RAM blowup
    tok_sum = [torch.zeros(D, device=device, dtype=torch.float64) for _ in range(L)]
    tok_xx = [torch.zeros((D, D), device=device, dtype=torch.float64) for _ in range(L)]
    within_xx = [torch.zeros((D, D), device=device, dtype=torch.float64) for _ in range(L)]
    tok_count = 0

    for s in range(0, N, batch_size):
        batch = texts[s : s + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(device)
        attn = enc["attention_mask"]  # (B, T)
        B, T = attn.shape
        lengths = attn.sum(dim=1)  # (B,)

        # Masks: all tokens, and drop token 0
        mask_all = attn.float()  # (B, T)
        mask_drop0 = attn.clone().float()
        mask_drop0[:, 0] = 0.0
        # Fallback if any 1-token sentence
        for bi in range(B):
            if mask_drop0[bi].sum().item() < 1.0:
                mask_drop0[bi, 0] = 1.0

        # Position weights over drop0 tokens: 1, 2, ..., T-1
        pos_idx = torch.arange(T, device=device, dtype=torch.float32).unsqueeze(0)  # (1, T)
        w_pos = pos_idx * mask_drop0  # (B, T)
        w_pos_den = w_pos.sum(dim=1, keepdim=True).clamp(min=1.0)
        m_all_den = mask_all.sum(dim=1, keepdim=True).clamp(min=1.0)
        m_d0_den = mask_drop0.sum(dim=1, keepdim=True).clamp(min=1.0)

        last_idx = (lengths - 1).clamp(min=0)
        tok1_idx = torch.minimum(torch.ones_like(last_idx), last_idx)
        ar = torch.arange(B, device=device)

        res = model(**enc, output_hidden_states=True, use_cache=False)
        valid_d0_bool = mask_drop0.bool()
        n_tok_batch = int(valid_d0_bool.sum().item())
        tok_count += n_tok_batch

        for b in range(L):
            hs = res.hidden_states[b + 1].float()  # (B, T, D)
            # 1) Sentence-level representations
            m_all_vec = (hs * mask_all.unsqueeze(-1)).sum(dim=1) / m_all_den
            m_d0_vec = (hs * mask_drop0.unsqueeze(-1)).sum(dim=1) / m_d0_den
            m_pos_vec = (hs * w_pos.unsqueeze(-1)).sum(dim=1) / w_pos_den
            last_vec = hs[ar, last_idx]
            t1_vec = hs[ar, tok1_idx]

            sent_mean_all[b, s : s + B] = m_all_vec.cpu().numpy()
            sent_mean_drop0[b, s : s + B] = m_d0_vec.cpu().numpy()
            sent_pos_w[b, s : s + B] = m_pos_vec.cpu().numpy()
            sent_last[b, s : s + B] = last_vec.cpu().numpy()
            sent_tok1[b, s : s + B] = t1_vec.cpu().numpy()

            # 2) Token-level (drop0) exact moments
            flat_toks = hs[valid_d0_bool].to(torch.float64)  # (M, D)
            tok_sum[b].add_(flat_toks.sum(dim=0))
            tok_xx[b].add_(flat_toks.T @ flat_toks)

            # 3) Pure within-sentence token residuals (subtract each sentence's own drop0 mean!)
            hs_within = hs - m_d0_vec.unsqueeze(1)
            flat_w = hs_within[valid_d0_bool].to(torch.float64)
            within_xx[b].add_(flat_w.T @ flat_w)

        del enc, res

    out: Dict[str, Tuple[List[np.ndarray], List[float]]] = {
        "sent_mean_all": ([], []),
        "sent_mean_drop0": ([], []),
        "sent_pos_weighted": ([], []),
        "sent_last_tok": ([], []),
        "sent_tok1": ([], []),
        "token_level_drop0": ([], []),
        "token_within_sent": ([], []),
    }
    sent_arrays = {
        "sent_mean_all": sent_mean_all,
        "sent_mean_drop0": sent_mean_drop0,
        "sent_pos_weighted": sent_pos_w,
        "sent_last_tok": sent_last,
        "sent_tok1": sent_tok1,
    }
    for b in range(L):
        for name, arr in sent_arrays.items():
            V, v32 = topk_basis_from_matrix(arr[b], max_k=MAX_K)
            out[name][0].append(V)
            out[name][1].append(v32)

        mu = tok_sum[b] / float(max(tok_count, 1))
        cov_tok_t = tok_xx[b] / float(max(tok_count, 1)) - torch.outer(mu, mu)
        cov_tok_t = 0.5 * (cov_tok_t + cov_tok_t.T)
        ev_t, ec_t = torch.linalg.eigh(cov_tok_t)
        ev_t = torch.clamp(ev_t.flip(0), min=0.0)
        vt32 = float((ev_t[:32].sum() / ev_t.sum().clamp(min=1e-18)).item())
        Vt = ec_t[:, -MAX_K:].flip(1).cpu().numpy().copy()
        out["token_level_drop0"][0].append(Vt)
        out["token_level_drop0"][1].append(vt32)

        cov_w_t = within_xx[b] / float(max(tok_count, 1))
        cov_w_t = 0.5 * (cov_w_t + cov_w_t.T)
        ev_w, ec_w = torch.linalg.eigh(cov_w_t)
        ev_w = torch.clamp(ev_w.flip(0), min=0.0)
        vw32 = float((ev_w[:32].sum() / ev_w.sum().clamp(min=1e-18)).item())
        Vw = ec_w[:, -MAX_K:].flip(1).cpu().numpy().copy()
        out["token_within_sent"][0].append(Vw)
        out["token_within_sent"][1].append(vw32)

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    flores = p1base.load_flores(256)
    _, v2_scores = p1base.load_strict_full_v2_scores()
    e1 = json.loads(p1base.E1_JSON.read_text(encoding="utf-8"))
    fert_map = {l: float(e1["per_language_scalars"][l]["fertility"]) for l in p1base.TARGET_LANGS}

    print(f"[PoolStudy] Loading Qwen3-4B on {args.device} ...", flush=True)
    if args.device == "cpu":
        torch.set_num_threads(16)
    tok = AutoTokenizer.from_pretrained(p1base.MODEL_PATH, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        p1base.MODEL_PATH,
        dtype=torch.bfloat16,
        device_map="cuda:0" if args.device == "cuda" else None,
        local_files_only=True,
    )
    model.eval()
    L = model.config.num_hidden_layers

    en_modes = extract_all_modes_for_lang(model, tok, flores["en"])
    print(f"  [en] done in {time.time()-t0:.1f}s | B19 var32: sent_mean_drop0={en_modes['sent_mean_drop0'][1][19]:.3f}, "
          f"sent_last={en_modes['sent_last_tok'][1][19]:.3f}, token_drop0={en_modes['token_level_drop0'][1][19]:.3f}, "
          f"token_within={en_modes['token_within_sent'][1][19]:.3f}", flush=True)

    MODES = [
        ("sent_mean_all", "Sentence Mean (all tokens, default O_32)"),
        ("sent_mean_drop0", "Sentence Mean (drop token 0 / sink)"),
        ("sent_pos_weighted", "Sentence Position-Weighted Mean (drop tok 0)"),
        ("sent_last_tok", "Sentence Last Token (causal endpoint)"),
        ("sent_tok1", "Sentence Token-1 Control (local 1st content tok)"),
        ("token_level_drop0", "Token-Level Subspace (all non-tok0 tokens)"),
        ("token_within_sent", "Token-Level Within-Sentence Only (topic removed)"),
    ]
    SWEEP_MODES = ("sent_mean_all", "sent_mean_drop0", "token_level_drop0")

    curves_k32: Dict[str, Dict[str, List[float]]] = {m: {} for m, _ in MODES}
    var32_b19: Dict[str, Dict[str, float]] = {m: {"en": round(en_modes[m][1][19], 4)} for m, _ in MODES}
    sweep_max: Dict[str, Dict[int, Dict[str, float]]] = {m: {k: {} for k in KS_SWEEP} for m in SWEEP_MODES}

    for lang in p1base.TARGET_LANGS:
        tl = time.time()
        lm = extract_all_modes_for_lang(model, tok, flores[lang])
        for m, _ in MODES:
            c = [round(overlap_k(lm[m][0][b], en_modes[m][0][b], k=32), 6) for b in range(L)]
            curves_k32[m][lang] = c
            var32_b19[m][lang] = round(lm[m][1][19], 4)
        for m in SWEEP_MODES:
            for k in KS_SWEEP:
                ck = [overlap_k(lm[m][0][b], en_modes[m][0][b], k=k) for b in range(L)]
                sweep_max[m][k][lang] = round(max(ck), 6)
        print(
            f"  [{lang}] {time.time()-tl:.1f}s | mean_all={max(curves_k32['sent_mean_all'][lang]):.3f} "
            f"mean_d0={max(curves_k32['sent_mean_drop0'][lang]):.3f} posW={max(curves_k32['sent_pos_weighted'][lang]):.3f} "
            f"last={max(curves_k32['sent_last_tok'][lang]):.3f} tok={max(curves_k32['token_level_drop0'][lang]):.3f} "
            f"within={max(curves_k32['token_within_sent'][lang]):.3f}",
            flush=True,
        )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    v2_benches = {
        "belebele": [l for l in p1base.TARGET_LANGS if l in v2_scores["belebele"]],
        "gmmlu": list(p1base.CANON_GMMLU_8),
        "sib200": [l for l in p1base.TARGET_LANGS if l in v2_scores["sib200"]],
        "xnli": [l for l in p1base.TARGET_LANGS if l in v2_scores["xnli"]],
    }

    def eval_scalar_map(val_map: Dict[str, float], ref_map: Dict[str, float]) -> dict:
        res = {}
        for bk, blangs in v2_benches.items():
            x = np.array([val_map[l] for l in blangs], dtype=np.float64)
            y = np.array([v2_scores[bk][l] for l in blangs], dtype=np.float64)
            f = np.array([fert_map[l] for l in blangs], dtype=np.float64)
            o = np.array([ref_map[l] for l in blangs], dtype=np.float64)
            pr, _ = stats.pearsonr(x, y)
            sr, _ = stats.spearmanr(x, y)
            par_r, _ = p1base.partial_r(x, y, f)
            if val_map is ref_map:
                st_p = None
            else:
                z = float(st.steiger_dependent_corr_test(o, x, y)["steiger_z"])
                st_p = float(2.0 * stats.norm.sf(abs(z)))
            res[bk] = {
                "r": round(float(pr), 4),
                "rho": round(float(sr), 4),
                "par": round(float(par_r), 4),
                "steiger_p_vs_default": None if st_p is None else round(st_p, 6),
            }
        # Fertility correlation (check confounding!)
        xf = np.array([val_map[l] for l in p1base.TARGET_LANGS], dtype=np.float64)
        ff = np.array([fert_map[l] for l in p1base.TARGET_LANGS], dtype=np.float64)
        rf, pf = stats.pearsonr(xf, ff)
        res["fert_r"] = round(float(rf), 4)
        res["fert_p"] = round(float(pf), 6)
        res["macro_3"] = {
            "r": round(float(np.mean([res[b]["r"] for b in ("belebele", "gmmlu", "sib200")])), 4),
            "rho": round(float(np.mean([res[b]["rho"] for b in ("belebele", "gmmlu", "sib200")])), 4),
            "par": round(float(np.mean([res[b]["par"] for b in ("belebele", "gmmlu", "sib200")])), 4),
        }
        res["macro_4"] = {
            "r": round(float(np.mean([res[b]["r"] for b in ("belebele", "gmmlu", "sib200", "xnli")])), 4),
            "rho": round(float(np.mean([res[b]["rho"] for b in ("belebele", "gmmlu", "sib200", "xnli")])), 4),
            "par": round(float(np.mean([res[b]["par"] for b in ("belebele", "gmmlu", "sib200", "xnli")])), 4),
        }
        return res

    ref_max = {l: float(max(curves_k32["sent_mean_all"][l])) for l in p1base.TARGET_LANGS}
    mode_results = {}
    for m, label in MODES:
        s_max = {l: float(max(curves_k32[m][l])) for l in p1base.TARGET_LANGS}
        s_b12_23 = {l: float(np.mean(curves_k32[m][l][12:24])) for l in p1base.TARGET_LANGS}
        peak_layers = [int(np.argmax(curves_k32[m][l])) for l in p1base.TARGET_LANGS]
        mode_results[m] = {
            "label": label,
            "var32_b19_en": var32_b19[m]["en"],
            "var32_b19_mean19": round(float(np.mean([var32_b19[m][l] for l in p1base.TARGET_LANGS])), 4),
            "peak_layer_median": float(np.median(peak_layers)),
            "peak_val_min_max": [round(min(s_max.values()), 4), round(max(s_max.values()), 4)],
            "layer_max": eval_scalar_map(ref_max if m == "sent_mean_all" else s_max, ref_max),
            "b12_23_mean": eval_scalar_map(s_b12_23, ref_max),
        }

    sweep_results = {}
    for m in SWEEP_MODES:
        sweep_results[m] = {}
        for k in KS_SWEEP:
            sweep_results[m][str(k)] = eval_scalar_map(sweep_max[m][k], ref_max)

    payload = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
        "elapsed_sec": round(time.time() - t0, 1),
        "model": p1base.MODEL_PATH,
        "n_languages": 19,
        "n_flores_sentences": 256,
        "protocol_version": "v2",
        "mode_results": mode_results,
        "k_sweep": sweep_results,
        "curves_k32": curves_k32,
        "var32_b19": var32_b19,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write concise Markdown report
    def fp(v):
        if v is None:
            return "—"
        return "<1e-4" if v < 1e-4 else f"{v:.3f}"

    md = [
        "# O_32 表征粒度消融研究：整句均值 vs 单词元 vs 句末 Token vs 位置加权 + k 敏感性",
        "",
        f"- 日期：{payload['date']} | 耗时：{payload['elapsed_sec']}s",
        "- 模型与语料：Qwen3-4B，19 目标语 × 256 条 FLORES-200 平行句 × 全 36 层；下游分数严格来自 V2 协议（`clip=0`，G-MMLU 全量 14,042，XNLI 5,010×3）。",
        "",
        "## 1. 表征粒度对比（k=32，全 36 层最大值 Layer Max）",
        "",
        "| 表征粒度 / 池化方式 | B19 Top-32 解释方差 (EN / 19语均) | 峰值层中位 | 峰值范围 `[min, max]` | vs 分词膨胀率 r | Belebele (19) r / p_St | G-MMLU (8) r / p_St | SIB (7) r / p_St | XNLI (14) r / p_St | 3-Bench 宏均 r / ρ / par |",
        "|---|---|---:|---|---:|---|---|---|---|---|",
    ]
    for m, _ in MODES:
        mr = mode_results[m]
        lm = mr["layer_max"]
        md.append(
            f"| {mr['label']} | {mr['var32_b19_en']*100:.1f}% / {mr['var32_b19_mean19']*100:.1f}% | "
            f"B{mr['peak_layer_median']:.0f} | `[{mr['peak_val_min_max'][0]:.3f}, {mr['peak_val_min_max'][1]:.3f}]` | "
            f"{lm['fert_r']:+.3f} | "
            f"{lm['belebele']['r']:+.3f} / {fp(lm['belebele']['steiger_p_vs_default'])} | "
            f"{lm['gmmlu']['r']:+.3f} / {fp(lm['gmmlu']['steiger_p_vs_default'])} | "
            f"{lm['sib200']['r']:+.3f} / {fp(lm['sib200']['steiger_p_vs_default'])} | "
            f"{lm['xnli']['r']:+.3f} / {fp(lm['xnli']['steiger_p_vs_default'])} | "
            f"**{lm['macro_3']['r']:+.3f}** / {lm['macro_3']['rho']:+.3f} / {lm['macro_3']['par']:+.3f} |"
        )

    md += [
        "",
        "## 2. 秩 k 敏感性扫描（k ∈ {4, 8, 16, 32, 64, 128}，3-Bench 宏均 r / ρ / par）",
        "",
        "| k | `sent_mean_all` (r / ρ / par) | `sent_mean_drop0` (r / ρ / par) | `token_level_drop0` (r / ρ / par) |",
        "|---:|---|---|---|",
    ]
    for k in KS_SWEEP:
        ks = str(k)
        c1 = sweep_results["sent_mean_all"][ks]["macro_3"]
        c2 = sweep_results["sent_mean_drop0"][ks]["macro_3"]
        c3 = sweep_results["token_level_drop0"][ks]["macro_3"]
        md.append(
            f"| {k} | {c1['r']:+.3f} / {c1['rho']:+.3f} / {c1['par']:+.3f} | "
            f"{c2['r']:+.3f} / {c2['rho']:+.3f} / {c2['par']:+.3f} | "
            f"{c3['r']:+.3f} / {c3['rho']:+.3f} / {c3['par']:+.3f} |"
        )

    md += [
        "",
        "## 3. 协议偏差",
        "- 无（全量 V2 零截断）。",
    ]
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[PoolStudy] DONE -> {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()
