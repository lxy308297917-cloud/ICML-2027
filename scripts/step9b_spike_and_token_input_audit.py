#!/usr/bin/env python3
"""
Step 9B: Two Critical Scientific Sanity Checks Before Designing New Method:
  Part 1: Non-BOS vs All-Token Spike Audit
    - On Qwen3-4B (all 19 languages x 4 benchmarks): compare ALL-token pooling vs
      NO-TOK0 pooling (dropping the very first token where attention-sink / massive
      activation occurs). Does the rank-1 spike come from token 0? And even AFTER
      dropping token 0, does O_32 STILL beat RawCos / CenteredCos / Linear CKA?
    - Also verify across Qwen2.5-1.5B, Mistral-7B-v0.1, Llama-3.1-8B-Instruct on 5 langs
      (en, es, ar, bn, sw).
  Part 2: Real Token-Level Linear-Layer Input Spectrum (Qwen3-4B SFT batches)
    - Hook actual token-level inputs X to q_proj (post-input-RMSNorm, d=2560),
      o_proj (d=4096), gate_proj (post-attn-RMSNorm, d=2560), down_proj (d=9728)
      at layers B2, B9, B18, B27, B34 on 128 EN vs 128 SW real SFT sequences.
    - Measure exact token-level singular spectrum, effective rank, and the exact
      EN-blocked (stability) vs SW-preserved (plasticity) energy under Top-k
      whitened null-space vs raw-covariance GPM / AlphaEdit!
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

import numpy as np
import torch
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
OUT_DIR = PROJECT_ROOT / "reports" / "step9_spectral_audit"
FLORES_DIR = Path("/data1/lixiaoyang/datasets/flores200-meta-20261031/flores200_dataset/dev")
SW_RAW_JSONL = Path("/data0/users/lixiaoyang/reproductions/s3_functional_space_20261116/inputs/sft8k-v1/sw_train.jsonl")
EN_RAW_JSONL = Path("/data0/users/lixiaoyang/reproductions/en_sw_paired_lora8k/inputs/en_train.jsonl")

LANG_META = [
    ("en", "eng_Latn"), ("es", "spa_Latn"), ("fr", "fra_Latn"), ("de", "deu_Latn"),
    ("id", "ind_Latn"), ("vi", "vie_Latn"), ("tr", "tur_Latn"), ("ru", "rus_Cyrl"),
    ("zh", "zho_Hans"), ("el", "ell_Grek"), ("bg", "bul_Cyrl"), ("ar", "arb_Arab"),
    ("th", "tha_Thai"), ("hi", "hin_Deva"), ("ur", "urd_Arab"), ("bn", "ben_Beng"),
    ("te", "tel_Telu"), ("sw", "swh_Latn"), ("ha", "hau_Latn"), ("yo", "yor_Latn"),
]
TARGET_19 = [x[0] for x in LANG_META if x[0] != "en"]
PROBE_5 = ["en", "es", "ar", "bn", "sw"]


def load_flores(langs: List[str], n: int = 256) -> Dict[str, List[str]]:
    code_map = dict(LANG_META)
    out = {}
    for lg in langs:
        p = FLORES_DIR / f"{code_map[lg]}.dev"
        out[lg] = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()][:n]
    return out


def erank(vals: np.ndarray) -> float:
    v = np.maximum(vals, 0.0)
    s = float(v.sum())
    if s <= 1e-24:
        return 1.0
    p = v / s
    p = p[p > 1e-24]
    return float(np.exp(-np.sum(p * np.log(p))))


def centered_svd(x: np.ndarray, k: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    xc = x.astype(np.float64) - x.mean(axis=0, keepdims=True)
    n, d = xc.shape
    r = min(k, n - 1, d)
    gram = xc @ xc.T
    evals, evecs = np.linalg.eigh(gram)
    order = np.argsort(evals)[::-1]
    ev_pos = np.maximum(evals[order], 0.0)
    ev_r = np.maximum(ev_pos[:r], 1e-24)
    s_r = np.sqrt(ev_r)
    vt = (evecs[:, order[:r]].T @ xc) / s_r[:, None]
    return np.sqrt(ev_pos[: n - 1]), vt


def layer_metrics(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    x64, y64 = x.astype(np.float64), y.astype(np.float64)
    xn = np.linalg.norm(x64, axis=1, keepdims=True).clip(min=1e-12)
    yn = np.linalg.norm(y64, axis=1, keepdims=True).clip(min=1e-12)
    raw = float(np.mean(np.sum((x64 / xn) * (y64 / yn), axis=1)))
    xc = x64 - x64.mean(axis=0, keepdims=True)
    yc = y64 - y64.mean(axis=0, keepdims=True)
    xcn = np.linalg.norm(xc, axis=1, keepdims=True).clip(min=1e-12)
    ycn = np.linalg.norm(yc, axis=1, keepdims=True).clip(min=1e-12)
    cen = float(np.mean(np.sum((xc / xcn) * (yc / ycn), axis=1)))

    # Unbiased Linear CKA
    gx, gy = xc @ xc.T, yc @ yc.T
    np.fill_diagonal(gx, 0.0)
    np.fill_diagonal(gy, 0.0)
    m = gx.shape[0]
    def _hsic(a, b):
        return float((np.sum(a * b) + (np.sum(a) * np.sum(b)) / ((m - 1) * (m - 2)) - (2.0 / (m - 2)) * np.sum(a.sum(axis=1) * b.sum(axis=1))) / (m * (m - 3)))
    cka = float(np.clip(_hsic(gx, gy) / math.sqrt(max(_hsic(gx, gx), 1e-24) * max(_hsic(gy, gy), 1e-24)), -1.0, 1.0))

    _, vx = centered_svd(x64, k=32)
    _, vy = centered_svd(y64, k=32)
    M = (vx @ vy.T) ** 2
    o1 = float(M[:1, :1].sum())
    o16 = float(M[:16, :16].sum() / 16.0)
    o32 = float(M[:32, :32].sum() / 32.0)
    return {"raw": raw, "cen": cen, "cka": cka, "o1": o1, "o16": o16, "o32": o32}


@torch.no_grad()
def extract_both_poolings(model, tok, texts: List[str], batch_size: int = 16, max_length: int = 192) -> Tuple[np.ndarray, np.ndarray]:
    """Returns (all_tok_states, no_tok0_states), each (L, N, D)."""
    dev = next(model.parameters()).device
    L = model.config.num_hidden_layers
    D = model.config.hidden_size
    n = len(texts)
    out_all = np.zeros((L, n, D), dtype=np.float32)
    out_no0 = np.zeros((L, n, D), dtype=np.float32)

    for s in range(0, n, batch_size):
        batch = texts[s : s + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(dev)
        attn = enc["attention_mask"]  # (B, T), left-padded
        # Find the first active token position per row
        first_pos = attn.argmax(dim=1)  # index of first 1 in each row
        attn_no0 = attn.clone()
        row_idx = torch.arange(attn.size(0), device=dev)
        attn_no0[row_idx, first_pos] = 0
        # Safety fallback if single-token sequence
        empty = attn_no0.sum(dim=1) == 0
        if empty.any():
            attn_no0[empty] = attn[empty]

        m_all = attn.unsqueeze(-1).float()
        m_no0 = attn_no0.unsqueeze(-1).float()
        d_all = m_all.sum(dim=1).clamp(min=1.0)
        d_no0 = m_no0.sum(dim=1).clamp(min=1.0)

        res = model(**enc, output_hidden_states=True, use_cache=False)
        for b in range(L):
            hs = res.hidden_states[b + 1].float()
            out_all[b, s : s + len(batch)] = ((hs * m_all).sum(dim=1) / d_all).cpu().numpy()
            out_no0[b, s : s + len(batch)] = ((hs * m_no0).sum(dim=1) / d_no0).cpu().numpy()
        del enc, res
    return out_all, out_no0


def run_part1_qwen3_4b(flores_all: Dict[str, List[str]]) -> dict:
    print("\n=== PART 1A: Qwen3-4B All-19-Langs (ALL tokens vs NO-TOK0) ===", flush=True)
    mpath = "/data0/users/lixiaoyang/models/Qwen3-4B"
    locked = json.loads((PROJECT_ROOT / "results" / "step6b_multibench_correlation_unclipped.json").read_text())
    scores = locked["scores"]

    tok = AutoTokenizer.from_pretrained(mpath, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(mpath, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).cuda()
    model.eval()
    L = model.config.num_hidden_layers

    # Check what token 0 actually is on EN and SW
    enc_en0 = tok(flores_all["en"][0], add_special_tokens=True)["input_ids"][:5]
    enc_sw0 = tok(flores_all["sw"][0], add_special_tokens=True)["input_ids"][:5]
    print(f"  First 5 tokens EN[0]: {enc_en0} -> {[tok.decode([i]) for i in enc_en0]}", flush=True)
    print(f"  First 5 tokens SW[0]: {enc_sw0} -> {[tok.decode([i]) for i in enc_sw0]}", flush=True)

    en_all, en_no0 = extract_both_poolings(model, tok, flores_all["en"])

    # Spectrum comparison at B2, B9, B18, B27, B34
    spec_cmp = {}
    for b in [2, 9, 18, 27, 34]:
        s_all, _ = centered_svd(en_all[b], k=64)
        s_no0, _ = centered_svd(en_no0[b], k=64)
        spec_cmp[f"B{b}"] = {
            "all_sv1to5": [round(float(v / s_all[0]), 4) for v in s_all[:5]],
            "all_erank_var": round(erank(s_all ** 2), 2),
            "all_erank_sv": round(erank(s_all), 2),
            "all_cumvar1": round(float((s_all[0] ** 2) / (s_all ** 2).sum()), 4),
            "no0_sv1to5": [round(float(v / s_no0[0]), 4) for v in s_no0[:5]],
            "no0_erank_var": round(erank(s_no0 ** 2), 2),
            "no0_erank_sv": round(erank(s_no0), 2),
            "no0_cumvar1": round(float((s_no0[0] ** 2) / (s_no0 ** 2).sum()), 4),
        }
        sc = spec_cmp[f"B{b}"]
        print(
            f"  B{b:02d} | ALL: sv={sc['all_sv1to5']} eRk_v={sc['all_erank_var']:5.1f} var1={sc['all_cumvar1']*100:4.1f}% "
            f"| NO_TOK0: sv={sc['no0_sv1to5']} eRk_v={sc['no0_erank_var']:5.1f} var1={sc['no0_cumvar1']*100:4.1f}%",
            flush=True,
        )

    peaks_all = {}
    peaks_no0 = {}
    for lg in TARGET_19:
        tg_all, tg_no0 = extract_both_poolings(model, tok, flores_all[lg])
        ma = [layer_metrics(en_all[b], tg_all[b]) for b in range(L)]
        mn = [layer_metrics(en_no0[b], tg_no0[b]) for b in range(L)]
        peaks_all[lg] = {k: max(x[k] for x in ma) for k in ma[0]}
        peaks_no0[lg] = {k: max(x[k] for x in mn) for k in mn[0]}
        del tg_all, tg_no0

    def _corr_table(peaks_dict: dict) -> dict:
        out = {}
        for mk in ("raw", "cen", "cka", "o1", "o16", "o32"):
            per_b = {}
            for bk in ("belebele", "xnli", "gmmlu", "sib200"):
                ls = [l for l in scores[bk] if l != "en" and l in peaks_dict]
                xs = np.array([peaks_dict[l][mk] for l in ls])
                ys = np.array([scores[bk][l] for l in ls])
                per_b[bk] = round(float(stats.pearsonr(xs, ys)[0]), 4)
            per_b["macro4"] = round(float(np.mean(list(per_b.values()))), 4)
            out[mk] = per_b
        return out

    c_all = _corr_table(peaks_all)
    c_no0 = _corr_table(peaks_no0)
    print("\n  [Qwen3-4B 19-lang 4-bench Pearson r] ALL-TOKEN vs NO-TOK0:", flush=True)
    for mk in ("raw", "cen", "cka", "o1", "o16", "o32"):
        print(f"    {mk:4s} | ALL={c_all[mk]} | NO_TOK0={c_no0[mk]}", flush=True)

    # ------------------------------------------------------------------
    # PART 2: Real Token-Level Linear-Layer Input Spectrum on Qwen3-4B
    # ------------------------------------------------------------------
    print("\n=== PART 2: Qwen3-4B Real Token-Level Linear-Layer Input Spectrum (EN vs SW SFT) ===", flush=True)
    def load_sft_texts(path: Path, n: int = 128) -> List[str]:
        rows = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if len(rows) >= n:
                    break
                obj = json.loads(line)
                u = obj.get("instruction") or obj.get("prompt") or obj.get("user") or ""
                if obj.get("input"):
                    u = f"{u}\n{obj['input']}"
                a = obj.get("output") or obj.get("response") or obj.get("assistant") or ""
                if not u and "messages" in obj:
                    msgs = obj["messages"]
                    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)
                else:
                    s = tok.apply_chat_template(
                        [{"role": "user", "content": u}, {"role": "assistant", "content": a}],
                        tokenize=False, add_generation_prompt=False, enable_thinking=False,
                    )
                rows.append(s)
        return rows

    en_sft = load_sft_texts(EN_RAW_JSONL, 96)
    sw_sft = load_sft_texts(SW_RAW_JSONL, 96)

    probe_layers = [2, 9, 18, 27, 34]
    proj_specs = [
        ("qkv_in", lambda blk: blk.self_attn.q_proj),
        ("o_in", lambda blk: blk.self_attn.o_proj),
        ("mlp_in", lambda blk: blk.mlp.gate_proj),
        ("down_in", lambda blk: blk.mlp.down_proj),
    ]

    def collect_covs(texts: List[str]) -> Dict[Tuple[int, str], dict]:
        # Accumulate exact X^T X, sum(X), and count N over all non-pad tokens (excluding token 0 AND including token 0)
        stats_acc = {}
        hooks = []
        cur_mask = {"all": None, "no0": None}

        for b in probe_layers:
            blk = model.model.layers[b]
            for pname, getter in proj_specs:
                mod = getter(blk)
                key = (b, pname)
                def _make_hook(k_key):
                    def _pre_hook(module, inp):
                        x = inp[0].detach().float()  # (B, T, D)
                        D = x.shape[-1]
                        if k_key not in stats_acc:
                            stats_acc[k_key] = {
                                "all_xx": torch.zeros((D, D), dtype=torch.float64, device=x.device),
                                "all_sum": torch.zeros((D,), dtype=torch.float64, device=x.device),
                                "all_n": 0,
                                "no0_xx": torch.zeros((D, D), dtype=torch.float64, device=x.device),
                                "no0_sum": torch.zeros((D,), dtype=torch.float64, device=x.device),
                                "no0_n": 0,
                            }
                        st = stats_acc[k_key]
                        for mode in ("all", "no0"):
                            m = cur_mask[mode]  # (B, T) bool
                            xf = x[m].double()  # (M, D)
                            if xf.numel() == 0:
                                continue
                            st[f"{mode}_xx"].add_(xf.T @ xf)
                            st[f"{mode}_sum"].add_(xf.sum(dim=0))
                            st[f"{mode}_n"] += int(xf.shape[0])
                    return _pre_hook
                hooks.append(mod.register_forward_pre_hook(_make_hook(key)))

        with torch.no_grad():
            for s in range(0, len(texts), 8):
                batch = texts[s : s + 8]
                enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256).to("cuda")
                attn = enc["attention_mask"]
                first_pos = attn.argmax(dim=1)
                attn_no0 = attn.clone()
                attn_no0[torch.arange(attn.size(0), device="cuda"), first_pos] = 0
                cur_mask["all"] = attn.bool()
                cur_mask["no0"] = attn_no0.bool()
                _ = model(**enc, use_cache=False)
                del enc

        for h in hooks:
            h.remove()
        # Move to CPU
        out = {}
        for k, v in stats_acc.items():
            out[k] = {kk: (vv.cpu().numpy() if torch.is_tensor(vv) else vv) for kk, vv in v.items()}
        return out

    print("  Collecting EN & SW token-level linear input covariances (96 seqs each, max_len=256)...", flush=True)
    cov_en = collect_covs(en_sft)
    cov_sw = collect_covs(sw_sft)

    part2_res = {}
    for b in probe_layers:
        part2_res[f"B{b}"] = {}
        for pname, _ in proj_specs:
            # Skip down_in (9728x9728 eigh is slower — use GPU torch.linalg.eigh in <0.1s!)
            en_d = cov_en[(b, pname)]
            sw_d = cov_sw[(b, pname)]
            # Analyze ALL tokens (what actual Wx training gradient sees!) and NO_TOK0
            entry = {}
            for mode in ("all", "no0"):
                C_en = en_d[f"{mode}_xx"] / max(en_d[f"{mode}_n"], 1)  # uncentered E[xx^T]
                C_sw = sw_d[f"{mode}_xx"] / max(sw_d[f"{mode}_n"], 1)
                mu_en = en_d[f"{mode}_sum"] / max(en_d[f"{mode}_n"], 1)
                Sig_en = C_en - np.outer(mu_en, mu_en)

                # Fast GPU eigh
                evals_t, evecs_t = torch.linalg.eigh(torch.from_numpy(C_en).cuda())
                evals = torch.clamp(evals_t.flip(0), min=0.0).cpu().numpy()
                U = evecs_t.flip(1).cpu().numpy()  # columns are eigenvectors descending
                svals = np.sqrt(evals)
                tot_en = float(evals.sum())
                tot_sw = float(np.trace(C_sw))

                # Centered variance erank
                ev_c = torch.clamp(torch.linalg.eigvalsh(torch.from_numpy(Sig_en).cuda()).flip(0), min=0.0).cpu().numpy()

                # Compute EN blocked (%) and SW preserved (%) for Top-k whitened null-space
                # Energy of SW captured by U[:, :k] is tr(U_k^T C_sw U_k)
                Csw_t = torch.from_numpy(C_sw).cuda()
                U_t = evecs_t.flip(1)  # (D, D) on GPU
                # Diagonal of U^T C_sw U gives per-EN-direction SW energy!
                sw_on_u = torch.sum(U_t * (Csw_t @ U_t), dim=0).cpu().numpy()
                sw_cum = np.cumsum(sw_on_u) / max(tot_sw, 1e-24)
                en_cum = np.cumsum(evals) / max(tot_en, 1e-24)

                # GPM k for 95% and 99% EN energy
                k_gpm95 = int(np.searchsorted(en_cum, 0.95) + 1)
                k_gpm99 = int(np.searchsorted(en_cum, 0.99) + 1)

                # AlphaEdit / Ridge damping factor d_i = lam / (evals[i] + lam) at lam = 1e-2 * evals[0]
                lam1 = 1e-2 * evals[0]
                pass_sq = (lam1 / (evals + lam1)) ** 2
                ae_en_blocked = 1.0 - float(np.sum(evals * pass_sq) / max(tot_en, 1e-24))
                ae_sw_preserved = float(np.sum(sw_on_u * pass_sq) / max(tot_sw, 1e-24))

                topk_stats = {}
                for k in (1, 16, 32, 64, 128, 256):
                    kk = min(k, len(evals))
                    topk_stats[f"k{k}"] = {
                        "en_blocked_pct": round(float(en_cum[kk - 1] * 100.0), 2),
                        "sw_free_pct": round(float((1.0 - sw_cum[kk - 1]) * 100.0), 2),
                    }

                entry[mode] = {
                    "dim": int(len(evals)),
                    "n_en_tok": int(en_d[f"{mode}_n"]),
                    "sv1to5": [round(float(v / max(svals[0], 1e-12)), 4) for v in svals[:5]],
                    "erank_var_uncen": round(erank(evals), 1),
                    "erank_var_cen": round(erank(ev_c), 1),
                    "erank_sv_uncen": round(erank(svals), 1),
                    "gpm95_k": k_gpm95,
                    "gpm99_k": k_gpm99,
                    "alphaedit_1e2_en_blk": round(ae_en_blocked * 100.0, 2),
                    "alphaedit_1e2_sw_free": round(ae_sw_preserved * 100.0, 2),
                    "topk": topk_stats,
                }
                del evals_t, evecs_t, Csw_t, U_t
            part2_res[f"B{b}"][pname] = entry
            e = entry["all"]
            print(
                f"  B{b:02d} {pname:7s} (D={e['dim']:4d}) | sv={e['sv1to5'][:4]} eRk_v={e['erank_var_uncen']:5.1f} (cen={e['erank_var_cen']:5.1f}) "
                f"| GPM95 k={e['gpm95_k']:4d} | k32: EN_blk={e['topk']['k32']['en_blocked_pct']:5.1f}% SW_free={e['topk']['k32']['sw_free_pct']:5.1f}% "
                f"| k128: EN_blk={e['topk']['k128']['en_blocked_pct']:5.1f}% SW_free={e['topk']['k128']['sw_free_pct']:5.1f}%",
                flush=True,
            )

    del model, tok, en_all, en_no0
    gc.collect()
    torch.cuda.empty_cache()
    return {"qwen3_4b_spec_all_vs_no0": spec_cmp, "qwen3_4b_corr_all": c_all, "qwen3_4b_corr_no0": c_no0, "qwen3_4b_token_inputs": part2_res}


def run_part1b_other_families(flores_5: Dict[str, List[str]]) -> dict:
    print("\n=== PART 1B: Cross-Family Verification (ALL tokens vs NO-TOK0 on 3 Other Families) ===", flush=True)
    specs = [
        ("Qwen2.5-1.5B", "/data0/users/lixiaoyang/models/Qwen2.5-1.5B-Instruct"),
        ("Mistral-7B", "/data0/users/lixiaoyang/models/Mistral-7B-v0.1"),
        ("Llama-3.1-8B", "/data1/lixiaoyang/models/Llama-3.1-8B-Instruct"),
    ]
    out = {}
    for tag, mpath in specs:
        tok = AutoTokenizer.from_pretrained(mpath, local_files_only=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(mpath, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).cuda()
        model.eval()
        L = model.config.num_hidden_layers
        mid = L // 2

        enc0 = tok(flores_5["en"][0], add_special_tokens=True)["input_ids"][:4]
        en_all, en_no0 = extract_both_poolings(model, tok, flores_5["en"])
        s_all, _ = centered_svd(en_all[mid], k=64)
        s_no0, _ = centered_svd(en_no0[mid], k=64)

        # Also check all 4 target languages (es, ar, bn, sw) at mid layer
        lang_spikes = {}
        for lg in ("es", "ar", "bn", "sw"):
            ta, tn = extract_both_poolings(model, tok, flores_5[lg])
            sa, _ = centered_svd(ta[mid], k=32)
            sn, _ = centered_svd(tn[mid], k=32)
            lang_spikes[lg] = {
                "all_var1": round(float((sa[0] ** 2) / (sa ** 2).sum()), 4),
                "no0_var1": round(float((sn[0] ** 2) / (sn ** 2).sum()), 4),
                "all_erank_v": round(erank(sa ** 2), 1),
                "no0_erank_v": round(erank(sn ** 2), 1),
            }
            del ta, tn

        out[tag] = {
            "mid_layer": mid,
            "first4_en_tokens": [tok.decode([i]) for i in enc0],
            "en_all_sv1to4": [round(float(v / s_all[0]), 4) for v in s_all[:4]],
            "en_all_var1": round(float((s_all[0] ** 2) / (s_all ** 2).sum()), 4),
            "en_all_erank_v": round(erank(s_all ** 2), 1),
            "en_no0_sv1to4": [round(float(v / s_no0[0]), 4) for v in s_no0[:4]],
            "en_no0_var1": round(float((s_no0[0] ** 2) / (s_no0 ** 2).sum()), 4),
            "en_no0_erank_v": round(erank(s_no0 ** 2), 1),
            "other_langs_mid": lang_spikes,
        }
        r = out[tag]
        print(
            f"  [{tag:12s} B{mid:02d}] tok0={r['first4_en_tokens'][0]!r} "
            f"| EN ALL: var1={r['en_all_var1']*100:4.1f}% eRk_v={r['en_all_erank_v']:4.1f} sv={r['en_all_sv1to4']} "
            f"| EN NO_TOK0: var1={r['en_no0_var1']*100:4.1f}% eRk_v={r['en_no0_erank_v']:4.1f} sv={r['en_no0_sv1to4']}",
            flush=True,
        )
        print(f"    other_langs_mid={lang_spikes}", flush=True)

        del model, tok, en_all, en_no0
        gc.collect()
        torch.cuda.empty_cache()
    return out


def main():
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    flores_all = load_flores([x[0] for x in LANG_META], n=256)
    flores_5 = {k: flores_all[k] for k in PROBE_5}

    res1 = run_part1_qwen3_4b(flores_all)
    res2 = run_part1b_other_families(flores_5)
    payload = {"elapsed_sec": round(time.monotonic() - t0, 1), **res1, "cross_family_spike_audit": res2}
    out_p = OUT_DIR / "step9b_spike_and_token_input_audit.json"
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== STEP 9B COMPLETE in {payload['elapsed_sec']}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
