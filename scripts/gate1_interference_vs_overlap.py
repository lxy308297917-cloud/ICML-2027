#!/usr/bin/env python3
"""
Gate 1 (Sections A-E): First-Order Interference Drift vs Representation Overlap Metrics.
Spec: docs/THEORY_AND_GATE1_SPEC_20261203.md (Part 2, Sections A-E).

Phase 1 (Qwen3-4B + SW 8k):
  1. Zero-training candidate metrics across all 36 layers (and 4 unique module input sites
     qkv_in / o_in / gateup_in / down_in -> 7 linear projections):
       - M1: O_32 residual stream (sentence mean, centered, k=32)
       - M2: O_k module inputs (per-token, centered, k in {16, 32, 64, k90})
       - M3: O_k module inputs (per-token, uncentered, k in {16, 32, 64, k90})
       - M4: rho energy-weighted module inputs (per-token, uncentered, full & k in {16, 32, 64, k90})
       - M5: E_k asymmetric target-energy-in-EN-top-k (per-token, uncentered, k in {16, 32, 64, k90})
       - B1: Raw Cosine residual stream (sentence mean, uncentered)
       - B2: Linear CKA residual stream (sentence mean, centered, unbiased HSIC)
       - B3: MEXA layerwise (position-weighted sentence mean, parallel retrieval P@1, no layer agg)
  2. Ground-truth measured EN drift (FLORES-EN 256 + 128 EN instructions space-v3/rows.jsonl):
       - Step-0 gradient-predicted drift: tr(G_m Sigma_E G_m^T) / tr(W_0 Sigma_E W_0^T)
       - Short-horizon LoRA-AdamW (r=64, 36L): steps 50 and 200
       - Short-horizon FFT-SGD (pure SGD, 36L): step 50
       - Short-horizon FFT-AdamW (36L, CPU-offload): steps 50 and 200
       At each checkpoint measures BOTH:
         (a) Exact per-module relative output drift E_e||Delta W x_e||^2 / E_e||W_0 x_e||^2 (36 x 7 = 252 modules)
         (b) Actual forward-pass residual-stream drift d_l at EN answer prediction slots (128 instructions)
             and FLORES-EN 256 sentence means.
  3. Full Spearman rho (and Pearson r) audit across 36 layers, per module type & 7-module mean,
     plus SGD vs AdamW, Step-0 pred vs actual, and MEXA saturation check.

Outputs:
  - results/gate1/gate1_qwen3_4b_sw.json
  - results/gate1/fig_gate1_qwen3_4b_sw.{png,pdf}
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import torch
import torch.nn.functional as F
from datasets import load_from_disk
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step2v1_train_geoba as s2t
import step6b_multibench_metric_correlation as s6b

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
OUT_DIR = PROJECT_ROOT / "results" / "gate1"
BASE_MODEL = Path("/data0/users/lixiaoyang/models/Qwen3-4B")
SW_TOK_DIR = Path("/data0/users/lixiaoyang/reproductions/s3_functional_space_20261116/inputs/sft8k-v1/sw_train_tokenized/train")
ORDER_JSON = Path("/data0/users/lixiaoyang/reproductions/qwen3_sw_sparse_8k_v1/order.json")
AUX_ANCHOR_JSONL = Path("/data0/users/lixiaoyang/reproductions/s3_task_sensitive_keep_v1/assets/space-v3/rows.jsonl")
FLORES_DIR = Path("/data1/lixiaoyang/datasets/flores200-meta-20261031/flores200_dataset/dev")

PROJ_LIST = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
PROJ_TO_SITE = {
    "q_proj": "qkv_in",
    "k_proj": "qkv_in",
    "v_proj": "qkv_in",
    "o_proj": "o_in",
    "gate_proj": "gateup_in",
    "up_proj": "gateup_in",
    "down_proj": "down_in",
}
SITES = ["qkv_in", "o_in", "gateup_in", "down_in"]
KS = [16, 32, 64]


# ---------------------------------------------------------------------------
# 1. Residual-Stream Probes (M1, B1, B2, B3-MEXA) & EN Reference States
# ---------------------------------------------------------------------------
@torch.no_grad()
def extract_residual_pools(model, tokenizer, texts: List[str], batch_size: int = 16, max_length: int = 192):
    """Returns (mean_pool, pos_weighted_pool) each of shape (n_blocks, N, d) float32."""
    device = next(model.parameters()).device
    n_blocks = model.config.num_hidden_layers
    d = model.config.hidden_size
    n = len(texts)
    h_mean = np.empty((n_blocks, n, d), dtype=np.float32)
    h_posw = np.empty((n_blocks, n, d), dtype=np.float32)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    for s in range(0, n, batch_size):
        batch = texts[s : s + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(device)
        mask = enc["attention_mask"]  # (B, T)
        b_sz, t_len = mask.shape
        mf = mask.unsqueeze(-1).float()
        denom = mf.sum(dim=1).clamp_min(1.0)
        # Position weights w_t = (t + 1) * mask_t (standard MEXA linear position weighting)
        pos_idx = torch.arange(1, t_len + 1, device=device, dtype=torch.float32).unsqueeze(0)  # (1, T)
        pw = (pos_idx * mask.float()).unsqueeze(-1)
        pw_denom = pw.sum(dim=1).clamp_min(1.0)

        out = model(**enc, output_hidden_states=True, use_cache=False)
        for b in range(n_blocks):
            hs = out.hidden_states[b + 1].float()
            h_mean[b, s : s + b_sz] = ((hs * mf).sum(dim=1) / denom).cpu().numpy()
            h_posw[b, s : s + b_sz] = ((hs * pw).sum(dim=1) / pw_denom).cpu().numpy()
        del enc, out
    return h_mean, h_posw


def compute_mexa_p1(x: np.ndarray, y: np.ndarray) -> float:
    """Symmetric parallel retrieval P@1 (EN->TGT and TGT->EN average) on cosine similarity."""
    x64 = x.astype(np.float64)
    y64 = y.astype(np.float64)
    xn = x64 / np.linalg.norm(x64, axis=1, keepdims=True).clip(min=1e-12)
    yn = y64 / np.linalg.norm(y64, axis=1, keepdims=True).clip(min=1e-12)
    sim = xn @ yn.T  # (N, N)
    n = sim.shape[0]
    targets = np.arange(n)
    p1_xy = float(np.mean(np.argmax(sim, axis=1) == targets))
    p1_yx = float(np.mean(np.argmax(sim, axis=0) == targets))
    return 0.5 * (p1_xy + p1_yx)


def compute_residual_baselines(h_en_mean, h_sw_mean, h_en_posw, h_sw_posw) -> Dict[str, List[float]]:
    n_blocks = h_en_mean.shape[0]
    m1_o32, b1_rawcos, b2_cka, b3_mexa, b3_mexa_centered = [], [], [], [], []
    for b in range(n_blocks):
        lm = s6b.compute_layer_metrics(h_en_mean[b], h_sw_mean[b], k=32)
        m1_o32.append(round(lm["ov32_parallel"], 5))
        b1_rawcos.append(round(lm["raw_cosine"], 5))
        b2_cka.append(round(lm["linear_cka"], 5))
        b3_mexa.append(round(compute_mexa_p1(h_en_posw[b], h_sw_posw[b]), 5))
        xc = h_en_posw[b] - h_en_posw[b].mean(axis=0, keepdims=True)
        yc = h_sw_posw[b] - h_sw_posw[b].mean(axis=0, keepdims=True)
        b3_mexa_centered.append(round(compute_mexa_p1(xc, yc), 5))
    return {
        "M1_O32_resid": m1_o32,
        "B1_RawCos_resid": b1_rawcos,
        "B2_LinearCKA_resid": b2_cka,
        "B3_MEXA_P1": b3_mexa,
        "B3_MEXA_P1_centered": b3_mexa_centered,
    }


@torch.no_grad()
def read_answer_slot_states(model, anchor_rows: List[dict]) -> List[torch.Tensor]:
    """Returns list[n_blocks] of concatenated float32 CPU tensors (N_slots_total, d) across 128 EN instructions."""
    inner, _ = s2t._get_inner_transformer(model)
    device = next(inner.parameters()).device
    n_blocks = model.config.num_hidden_layers
    per_layer: List[List[torch.Tensor]] = [[] for _ in range(n_blocks)]
    model.eval()
    for row in anchor_rows:
        ids = torch.tensor([row["input_ids"]], device=device, dtype=torch.long)
        pos = [row["positions"][s] for s in row["answer_prediction_slots"]]
        out = inner(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, output_hidden_states=True)
        for b in range(n_blocks):
            per_layer[b].append(out.hidden_states[b + 1][0, pos, :].float().cpu())
        del out
    return [torch.cat(chunks, dim=0) for chunks in per_layer]


# ---------------------------------------------------------------------------
# 2. Per-Token Module Input Covariances (Sigma = E[xx^T], mu = E[x])
# ---------------------------------------------------------------------------
@torch.no_grad()
def collect_module_input_moments(
    model,
    token_batches: List[Tuple[torch.Tensor, torch.Tensor]],
    label: str,
) -> Tuple[Dict[int, Dict[str, torch.Tensor]], Dict[int, Dict[str, torch.Tensor]], int]:
    """
    Collects exact per-token second moment Sigma = E[x x^T] and mean mu = E[x] (CPU float32)
    at the 4 unique linear-module input sites across all layers:
      - qkv_in (input to self_attn.q_proj)
      - o_in (input to self_attn.o_proj)
      - gateup_in (input to mlp.gate_proj)
      - down_in (input to mlp.down_proj)
    """
    t0 = time.monotonic()
    inner, _ = s2t._get_inner_transformer(model)
    device = next(inner.parameters()).device
    n_blocks = model.config.num_hidden_layers
    d_model = model.config.hidden_size
    d_o = inner.layers[0].self_attn.o_proj.in_features
    d_down = inner.layers[0].mlp.down_proj.in_features
    site_dims = {"qkv_in": d_model, "o_in": d_o, "gateup_in": d_model, "down_in": d_down}

    sum_xx: Dict[int, Dict[str, torch.Tensor]] = {
        b: {s: torch.zeros((site_dims[s], site_dims[s]), dtype=torch.float32) for s in SITES}
        for b in range(n_blocks)
    }
    sum_x: Dict[int, Dict[str, torch.Tensor]] = {
        b: {s: torch.zeros((site_dims[s],), dtype=torch.float32) for s in SITES}
        for b in range(n_blocks)
    }
    cur_mask_ref = [None]
    total_tokens = 0

    hooks = []

    def make_pre_hook(b_idx: int, site: str):
        def hook(_mod, inp):
            x = inp[0]  # (B, T, D)
            m = cur_mask_ref[0]  # (B, T) bool
            xf = x[m].float()  # (N_tok, D) on GPU
            if xf.numel() == 0:
                return
            xx = (xf.T @ xf).cpu()
            sx = xf.sum(dim=0).cpu()
            sum_xx[b_idx][site].add_(xx)
            sum_x[b_idx][site].add_(sx)
        return hook

    for b in range(n_blocks):
        lyr = inner.layers[b]
        hooks.append(lyr.self_attn.q_proj.register_forward_pre_hook(make_pre_hook(b, "qkv_in")))
        hooks.append(lyr.self_attn.o_proj.register_forward_pre_hook(make_pre_hook(b, "o_in")))
        hooks.append(lyr.mlp.gate_proj.register_forward_pre_hook(make_pre_hook(b, "gateup_in")))
        hooks.append(lyr.mlp.down_proj.register_forward_pre_hook(make_pre_hook(b, "down_in")))

    model.eval()
    try:
        for ids, mask in token_batches:
            ids_g = ids.to(device)
            mask_g = mask.to(device)
            cur_mask_ref[0] = mask_g.bool()
            total_tokens += int(mask_g.sum().item())
            inner(input_ids=ids_g, attention_mask=mask_g, use_cache=False)
            del ids_g, mask_g
    finally:
        for h in hooks:
            h.remove()

    sigmas: Dict[int, Dict[str, torch.Tensor]] = {}
    mus: Dict[int, Dict[str, torch.Tensor]] = {}
    inv_n = 1.0 / max(total_tokens, 1)
    for b in range(n_blocks):
        sigmas[b] = {}
        mus[b] = {}
        for s in SITES:
            sigmas[b][s] = sum_xx[b][s] * inv_n
            mus[b][s] = sum_x[b][s] * inv_n
    print(f"[Gate1] Collected {label} module-input moments ({total_tokens:,} tokens) in {time.monotonic()-t0:.1f}s", flush=True)
    return sigmas, mus, total_tokens


@torch.no_grad()
def compute_module_overlap_metrics(
    sig_e: Dict[int, Dict[str, torch.Tensor]],
    mu_e: Dict[int, Dict[str, torch.Tensor]],
    sig_t: Dict[int, Dict[str, torch.Tensor]],
    mu_t: Dict[int, Dict[str, torch.Tensor]],
    n_blocks: int,
) -> Dict[str, Dict[str, List[float]]]:
    """
    Computes M2 (centered O_k), M3 (uncentered O_k), M4 (energy-weighted rho),
    M5 (asymmetric E_k) across all 36 layers x 4 sites on GPU (layer-by-layer eigh).
    """
    t0 = time.monotonic()
    metric_names = []
    for k in KS + ["k90"]:
        metric_names.append(f"M2_Ok_centered_k{k}")
        metric_names.append(f"M3_Ok_uncentered_k{k}")
        metric_names.append(f"M4_rho_k{k}")
        metric_names.append(f"M5_Ek_asym_k{k}")
    metric_names.append("M4_rho_full")
    metric_names.append("k90_dim_uncentered")
    metric_names.append("k90_dim_centered")

    out: Dict[str, Dict[str, List[float]]] = {
        m: {s: [] for s in SITES} for m in metric_names
    }

    def _eigh_desc(mat_gpu: torch.Tensor):
        mat_sym = 0.5 * (mat_gpu + mat_gpu.T)
        evals, evecs = torch.linalg.eigh(mat_sym)
        evals = torch.flip(evals, dims=[0]).clamp_min(0.0)
        evecs = torch.flip(evecs, dims=[1])
        return evals, evecs

    def _k90(evals: torch.Tensor) -> int:
        tot = float(evals.sum().item())
        if tot <= 1e-12:
            return 1
        csum = torch.cumsum(evals, dim=0) / tot
        idx = int(torch.searchsorted(csum, torch.tensor(0.90, device=evals.device)).item()) + 1
        return max(1, min(idx, evals.numel()))

    for b in range(n_blocks):
        for s in SITES:
            se = sig_e[b][s].cuda()
            st = sig_t[b][s].cuda()
            me = mu_e[b][s].cuda()
            mt = mu_t[b][s].cuda()

            # Uncentered eigendecomposition (M3, M4, M5)
            le, ue = _eigh_desc(se)
            lt, ut = _eigh_desc(st)
            k90_u = _k90(le)
            out["k90_dim_uncentered"][s].append(int(k90_u))

            # Full energy-weighted rho = tr(Sigma_E Sigma_T) / (||Sigma_E||_F ||Sigma_T||_F)
            num_full = float((se * st).sum().item())
            den_full = float(torch.linalg.norm(se).item() * torch.linalg.norm(st).item())
            out["M4_rho_full"][s].append(round(num_full / max(den_full, 1e-12), 5))

            tr_st = max(float(lt.sum().item()), 1e-12)
            for k_spec in KS + ["k90"]:
                k_val = k90_u if k_spec == "k90" else min(int(k_spec), le.numel())
                ue_k = ue[:, :k_val]
                ut_k = ut[:, :k_val]
                proj = ue_k.T @ ut_k  # (k, k)
                # M3: uncentered O_k
                m3_val = float((proj * proj).sum().item() / k_val)
                out[f"M3_Ok_uncentered_k{k_spec}"][s].append(round(m3_val, 5))
                # M4_k: truncated energy-weighted rho
                le_k = le[:k_val]
                lt_k = lt[:k_val]
                num_k = float(((le_k[:, None] * (proj * proj)) * lt_k[None, :]).sum().item())
                den_k = float(torch.linalg.norm(le_k).item() * torch.linalg.norm(lt_k).item())
                out[f"M4_rho_k{k_spec}"][s].append(round(num_k / max(den_k, 1e-12), 5))
                # M5: asymmetric E_k = tr(P_E^k Sigma_T) / tr(Sigma_T) = sum_i ||U_E^k^T u_t,i||^2 lt_i / tr(Sigma_T)
                # Equivalent exact formula: tr(ue_k^T st ue_k) / tr_st
                tr_proj_st = float(((ue_k.T @ st) * ue_k.T).sum().item())
                out[f"M5_Ek_asym_k{k_spec}"][s].append(round(tr_proj_st / tr_st, 5))

            # Centered eigendecomposition (M2)
            ce = se - torch.outer(me, me)
            ct = st - torch.outer(mt, mt)
            lec, uec = _eigh_desc(ce)
            _, utc = _eigh_desc(ct)
            k90_c = _k90(lec)
            out["k90_dim_centered"][s].append(int(k90_c))
            for k_spec in KS + ["k90"]:
                k_val = k90_c if k_spec == "k90" else min(int(k_spec), lec.numel())
                proj_c = uec[:, :k_val].T @ utc[:, :k_val]
                m2_val = float((proj_c * proj_c).sum().item() / k_val)
                out[f"M2_Ok_centered_k{k_spec}"][s].append(round(m2_val, 5))

            del se, st, me, mt, ce, ct, le, ue, lt, ut, lec, uec, utc
        torch.cuda.empty_cache()

    print(f"[Gate1] Computed all module-input overlap metrics (M2-M5 x 36L x 4 sites) in {time.monotonic()-t0:.1f}s", flush=True)
    return out


# ---------------------------------------------------------------------------
# 3. Exact Per-Module Relative Output Drift & Residual-Stream Drift Evaluator
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_base_output_energies(
    base_weights: Dict[Tuple[int, str], torch.Tensor],
    sig_e: Dict[int, Dict[str, torch.Tensor]],
    n_blocks: int,
) -> Dict[Tuple[int, str], float]:
    """Computes E_e||W_0 x_e||^2 = tr(W_0 Sigma_E W_0^T) for all 36 x 7 modules."""
    energies = {}
    for b in range(n_blocks):
        s_gpu = {s: sig_e[b][s].cuda() for s in SITES}
        for proj in PROJ_LIST:
            w0 = base_weights[(b, proj)].cuda().float()
            sig = s_gpu[PROJ_TO_SITE[proj]]
            energies[(b, proj)] = max(float(((w0 @ sig) * w0).sum().item()), 1e-12)
            del w0
        del s_gpu
    torch.cuda.empty_cache()
    return energies


@torch.no_grad()
def measure_checkpoint_drifts(
    model,
    tokenizer,
    base_weights: Dict[Tuple[int, str], torch.Tensor],
    base_energies: Dict[Tuple[int, str], float],
    sig_e: Dict[int, Dict[str, torch.Tensor]],
    anchor_rows: List[dict],
    base_anchor_states: List[torch.Tensor],
    flores_en: List[str],
    base_flores_states: np.ndarray,
    is_lora: bool = False,
) -> dict:
    """Measures (a) 252-module exact relative output drift and (b) 36-layer residual answer-slot & FLORES drift."""
    inner, _ = s2t._get_inner_transformer(model)
    n_blocks = model.config.num_hidden_layers
    mod_drifts: Dict[str, List[float]] = {p: [] for p in PROJ_LIST}
    w_rel_fro: Dict[str, List[float]] = {p: [] for p in PROJ_LIST}

    for b in range(n_blocks):
        s_gpu = {s: sig_e[b][s].cuda() for s in SITES}
        lyr = inner.layers[b]
        for proj in PROJ_LIST:
            mod = getattr(lyr.self_attn, proj) if proj in ("q_proj", "k_proj", "v_proj", "o_proj") else getattr(lyr.mlp, proj)
            if is_lora:
                # Exact Delta W = scaling * (B @ A)
                A = mod.lora_A["default"].weight.detach().float()
                B = mod.lora_B["default"].weight.detach().float()
                sc = float(mod.scaling["default"])
                dw = sc * (B @ A)
            else:
                w_cur = mod.weight.detach().float()
                w0 = base_weights[(b, proj)].to(w_cur.device, dtype=torch.float32)
                dw = w_cur - w0
            sig = s_gpu[PROJ_TO_SITE[proj]]
            num = float(((dw @ sig) * dw).sum().item())
            mod_drifts[proj].append(num / base_energies[(b, proj)])
            w0_norm2 = float(base_weights[(b, proj)].float().square().sum().item())
            w_rel_fro[proj].append(float(dw.square().sum().item()) / max(w0_norm2, 1e-12))
            del dw
        del s_gpu
    torch.cuda.empty_cache()

    # (b1) Residual answer-slot drift d_l on 128 EN instructions
    cur_anchor = read_answer_slot_states(model, anchor_rows)
    resid_slot_drift = []
    for b in range(n_blocks):
        diff2 = float((cur_anchor[b] - base_anchor_states[b]).square().sum().item())
        ref2 = max(float(base_anchor_states[b].square().sum().item()), 1e-12)
        resid_slot_drift.append(diff2 / ref2)

    # (b2) Residual sentence-mean drift on FLORES-EN 256
    cur_fl_mean, _ = extract_residual_pools(model, tokenizer, flores_en, batch_size=16)
    resid_flores_drift = []
    for b in range(n_blocks):
        diff2 = float(np.sum((cur_fl_mean[b] - base_flores_states[b]) ** 2))
        ref2 = max(float(np.sum(base_flores_states[b] ** 2)), 1e-12)
        resid_flores_drift.append(diff2 / ref2)

    mean_mod_drift = [float(np.mean([mod_drifts[p][b] for p in PROJ_LIST])) for b in range(n_blocks)]
    return {
        "module_output_drift": mod_drifts,
        "module_output_drift_mean7": mean_mod_drift,
        "module_weight_rel_fro2": w_rel_fro,
        "resid_answer_slot_drift": resid_slot_drift,
        "resid_flores_en_drift": resid_flores_drift,
    }


def compute_step0_grad_pred_drift(
    model,
    ds_sw,
    order_full: List[int],
    base_energies: Dict[Tuple[int, str], float],
    sig_e: Dict[int, Dict[str, torch.Tensor]],
    n_samples: int = 64,
) -> dict:
    """Computes exact step-0 gradient G_m on SW batch and predicted drift tr(G_m Sigma_E G_m^T) / E_e||W_0 x_e||^2."""
    t0 = time.monotonic()
    for p in model.parameters():
        p.requires_grad_(False)
    inner, _ = s2t._get_inner_transformer(model)
    n_blocks = model.config.num_hidden_layers
    for b in range(n_blocks):
        lyr = inner.layers[b]
        for proj in PROJ_LIST:
            mod = getattr(lyr.self_attn, proj) if proj in ("q_proj", "k_proj", "v_proj", "o_proj") else getattr(lyr.mlp, proj)
            mod.weight.requires_grad_(True)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    batch = [ds_sw[i] for i in order_full[:n_samples]]
    denom = sum(sum(t != -100 for t in row["labels"][1:]) for row in batch)
    for ms in range(0, n_samples, 1):
        loss = s2t.compute_chunked_ce_loss(model, batch[ms : ms + 1], denom)
        loss.backward()

    pred_drifts: Dict[str, List[float]] = {p: [] for p in PROJ_LIST}
    with torch.no_grad():
        for b in range(n_blocks):
            s_gpu = {s: sig_e[b][s].cuda() for s in SITES}
            lyr = inner.layers[b]
            for proj in PROJ_LIST:
                mod = getattr(lyr.self_attn, proj) if proj in ("q_proj", "k_proj", "v_proj", "o_proj") else getattr(lyr.mlp, proj)
                g = mod.weight.grad.detach().float()
                sig = s_gpu[PROJ_TO_SITE[proj]]
                num = float(((g @ sig) * g).sum().item())
                pred_drifts[proj].append(num / base_energies[(b, proj)])
                mod.weight.grad = None
                del g
            del s_gpu
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    mean7 = [float(np.mean([pred_drifts[p][b] for p in PROJ_LIST])) for b in range(n_blocks)]
    print(f"[Gate1] Computed step-0 gradient predicted drift (N={n_samples} SW rows) in {time.monotonic()-t0:.1f}s", flush=True)
    return {"module_output_drift": pred_drifts, "module_output_drift_mean7": mean7}


# ---------------------------------------------------------------------------
# 4. Short-Horizon Training Runners (LoRA-AdamW, FFT-SGD, FFT-AdamW)
# ---------------------------------------------------------------------------
def run_short_horizon_arm(
    arm_type: str,
    ds_sw,
    order_full: List[int],
    tokenizer,
    base_weights: Dict[Tuple[int, str], torch.Tensor],
    base_energies: Dict[Tuple[int, str], float],
    sig_e: Dict[int, Dict[str, torch.Tensor]],
    anchor_rows: List[dict],
    base_anchor_states: List[torch.Tensor],
    flores_en: List[str],
    base_flores_states: np.ndarray,
    eval_steps: List[int],
) -> Dict[str, dict]:
    t0 = time.monotonic()
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    model = AutoModelForCausalLM.from_pretrained(
        str(BASE_MODEL), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).cuda()
    model.config.use_cache = False
    n_blocks = model.config.num_hidden_layers
    max_step = max(eval_steps)
    bs = 16
    is_lora = (arm_type == "lora_adamw")

    if is_lora:
        lora_cfg = LoraConfig(
            r=64, lora_alpha=128, lora_dropout=0.05,
            target_modules=PROJ_LIST, layers_to_transform=list(range(n_blocks)),
            bias="none", task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        model.enable_input_require_grads()
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        peak_lr, wd = 1e-4, 0.0
        opt = torch.optim.AdamW(trainable_params, lr=peak_lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=wd)
        cpu_states = {}
    else:
        for p in model.parameters():
            p.requires_grad_(False)
        trainable_params = []
        for name, param in model.named_parameters():
            if s2t.PROJ_RE.match(name):
                param.requires_grad_(True)
                trainable_params.append(param)
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if arm_type == "fft_adamw":
            peak_lr, wd = 5e-5, 0.01
            opt = None
            cpu_states: Dict[int, List[torch.Tensor]] = {}
        elif arm_type == "fft_sgd":
            peak_lr, wd = 5e-3, 0.0
            opt = None
            cpu_states = {}
        else:
            raise ValueError(arm_type)

    print(f"\n[Gate1] >>> Short-horizon {arm_type} | eval_steps={eval_steps} | lr={peak_lr}", flush=True)
    results = {}
    eval_set = set(eval_steps)
    total_sched_steps = 500

    for step_idx in range(max_step):
        batch = [ds_sw[i] for i in order_full[step_idx * bs : (step_idx + 1) * bs]]
        denom = sum(sum(t != -100 for t in row["labels"][1:]) for row in batch)
        loss_val = 0.0
        micro_bs = 2 if is_lora else 1
        for ms in range(0, bs, micro_bs):
            loss = s2t.compute_chunked_ce_loss(model, batch[ms : ms + micro_bs], denom)
            loss.backward()
            loss_val += float(loss.detach().item())

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0, error_if_nonfinite=True).item())
        if arm_type == "fft_sgd":
            lr = peak_lr
            with torch.no_grad():
                for p in trainable_params:
                    if p.grad is not None:
                        p.data.copy_((p.data.float() - lr * p.grad.float()).bfloat16())
                        p.grad = None
        elif arm_type == "fft_adamw":
            lr = s2t.cosine_warmup_lr(step_idx, peak_lr, 25, total_sched_steps)
            bc1 = 1.0 - 0.9 ** (step_idx + 1)
            bc2 = 1.0 - 0.999 ** (step_idx + 1)
            with torch.no_grad():
                for p in trainable_params:
                    if p.grad is None:
                        continue
                    st = cpu_states.get(id(p))
                    if st is None:
                        st = [
                            torch.zeros(p.shape, dtype=torch.float32, pin_memory=True),
                            torch.zeros(p.shape, dtype=torch.float32, pin_memory=True),
                        ]
                        cpu_states[id(p)] = st
                    first, second = st
                    w, g = p.data, p.grad
                    for r0 in range(0, w.shape[0], 2048):
                        r1 = min(r0 + 2048, w.shape[0])
                        sl = slice(r0, r1)
                        gc_c = g[sl].float()
                        m_t = first[sl].to(w.device, non_blocking=False)
                        v_t = second[sl].to(w.device, non_blocking=False)
                        m_t.mul_(0.9).add_(gc_c, alpha=0.1)
                        v_t.mul_(0.999).addcmul_(gc_c, gc_c, value=0.001)
                        after = (
                            w[sl].float() * (1.0 - lr * wd)
                            - (lr / bc1) * m_t / (v_t.sqrt() / math.sqrt(bc2) + 1e-8)
                        ).bfloat16()
                        w[sl].copy_(after)
                        first[sl].copy_(m_t, non_blocking=False)
                        second[sl].copy_(v_t, non_blocking=False)
                    p.grad = None
        else:
            lr = s2t.cosine_warmup_lr(step_idx, peak_lr, 25, total_sched_steps)
            for pg in opt.param_groups:
                pg["lr"] = lr
            opt.step()
            opt.zero_grad(set_to_none=True)

        step_num = step_idx + 1
        if step_num in (1, 25, 50, 100, 150, 200):
            print(f"  [{arm_type}] step={step_num:3d} | loss={loss_val:.4f} | gnorm={grad_norm:.3f} | elapsed={time.monotonic()-t0:.1f}s", flush=True)

        if step_num in eval_set:
            tag = f"{arm_type}_step{step_num}"
            model.eval()
            dr = measure_checkpoint_drifts(
                model, tokenizer, base_weights, base_energies, sig_e,
                anchor_rows, base_anchor_states, flores_en, base_flores_states,
                is_lora=is_lora,
            )
            dr["train_loss_at_step"] = round(loss_val, 5)
            results[tag] = dr
            print(
                f"  [Gate1] Measured {tag}: mean7_mod_drift={np.mean(dr['module_output_drift_mean7']):.3e}, "
                f"mean_resid_slot_drift={np.mean(dr['resid_answer_slot_drift']):.3e}",
                flush=True,
            )
            model.train()

    cpu_states.clear()
    del opt, model
    gc.collect()
    torch.cuda.empty_cache()
    return results


# ---------------------------------------------------------------------------
# 5. Spearman / Pearson Correlation Audit & Figure Generation
# ---------------------------------------------------------------------------
def evaluate_correlations(
    resid_metrics: Dict[str, List[float]],
    mod_metrics: Dict[str, Dict[str, List[float]]],
    drifts: Dict[str, dict],
) -> dict:
    """
    For every ground-truth drift arm and every candidate metric (M1-M5, B1-B3):
      - Per-module Spearman rho across 36 layers (7 projection types) + 7-module mean
      - Also Spearman rho against residual answer-slot drift d_l (using site-mean for M2-M5)
    """
    all_candidates = list(resid_metrics.keys()) + [
        m for m in mod_metrics.keys() if not m.startswith("k90_dim_")
    ]
    corr_table: Dict[str, Dict[str, dict]] = {}

    for arm_tag, dr in drifts.items():
        corr_table[arm_tag] = {}
        for mname in all_candidates:
            per_proj_rho = {}
            per_proj_r = {}
            for proj in PROJ_LIST:
                if mname in resid_metrics:
                    x = np.asarray(resid_metrics[mname], dtype=np.float64)
                else:
                    x = np.asarray(mod_metrics[mname][PROJ_TO_SITE[proj]], dtype=np.float64)
                y = np.asarray(dr["module_output_drift"][proj], dtype=np.float64)
                if np.std(x) < 1e-12 or np.std(y) < 1e-12:
                    rho, pr = float("nan"), float("nan")
                else:
                    rho = float(stats.spearmanr(x, y)[0])
                    pr = float(stats.pearsonr(x, y)[0])
                per_proj_rho[proj] = round(rho, 4) if math.isfinite(rho) else None
                per_proj_r[proj] = round(pr, 4) if math.isfinite(pr) else None

            valid_rhos = [v for v in per_proj_rho.values() if v is not None]
            valid_rs = [v for v in per_proj_r.values() if v is not None]
            entry = {
                "mean7_spearman": round(float(np.mean(valid_rhos)), 4) if valid_rhos else None,
                "mean7_pearson": round(float(np.mean(valid_rs)), 4) if valid_rs else None,
                "per_proj_spearman": per_proj_rho,
                "per_proj_pearson": per_proj_r,
            }
            if "resid_answer_slot_drift" in dr:
                if mname in resid_metrics:
                    x_res = np.asarray(resid_metrics[mname], dtype=np.float64)
                else:
                    x_res = np.mean([np.asarray(mod_metrics[mname][s], dtype=np.float64) for s in SITES], axis=0)
                y_slot = np.asarray(dr["resid_answer_slot_drift"], dtype=np.float64)
                y_fl = np.asarray(dr["resid_flores_en_drift"], dtype=np.float64)
                entry["resid_slot_spearman"] = round(float(stats.spearmanr(x_res, y_slot)[0]), 4)
                entry["resid_flores_spearman"] = round(float(stats.spearmanr(x_res, y_fl)[0]), 4)
            corr_table[arm_tag][mname] = entry

    # Extra check 1 & 2: Cross-arm ground-truth agreement (SGD vs AdamW, Step-0 pred vs Actual)
    cross_arm = {}
    arm_keys = list(drifts.keys())
    for i, a1 in enumerate(arm_keys):
        for a2 in arm_keys[i + 1 :]:
            per_p = {}
            for proj in PROJ_LIST:
                y1 = np.asarray(drifts[a1]["module_output_drift"][proj], dtype=np.float64)
                y2 = np.asarray(drifts[a2]["module_output_drift"][proj], dtype=np.float64)
                per_p[proj] = round(float(stats.spearmanr(y1, y2)[0]), 4)
            cross_arm[f"{a1}__vs__{a2}"] = {
                "mean7_spearman": round(float(np.mean(list(per_p.values()))), 4),
                "per_proj_spearman": per_p,
            }

    return {"candidate_vs_drift": corr_table, "cross_arm_drift_agreement": cross_arm}


def make_gate1_figure(resid_metrics, mod_metrics, drifts, eval_summary, out_dir: Path):
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.2), dpi=220)
    xs = np.arange(36)

    # Panel A: Normalized layerwise measured drifts (7-module mean) across FFT-AdamW, LoRA-AdamW, FFT-SGD, Step-0 Pred
    ax = axes[0, 0]
    for tag, lbl, col, ls in [
        ("fft_adamw_step200", "FFT-AdamW (200st)", "#dc2626", "-"),
        ("fft_adamw_step50", "FFT-AdamW (50st)", "#f97316", "--"),
        ("lora_adamw_step200", "LoRA-AdamW (200st)", "#2563eb", "-"),
        ("fft_sgd_step50", "FFT-SGD (50st)", "#059669", "-."),
        ("step0_grad_pred", "Step-0 Grad Pred", "#7c3aed", ":"),
    ]:
        y = np.asarray(drifts[tag]["module_output_drift_mean7"], dtype=np.float64)
        yn = y / max(np.max(y), 1e-12)
        ax.plot(xs, yn, label=lbl, color=col, linestyle=ls, linewidth=1.9)
    ax.axvspan(14, 23, color="#fef3c7", alpha=0.45, label="Auto-Core B14-23")
    ax.set_title("(A) Measured Module Output Drift (7-Proj Mean, Norm.)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Transformer Block")
    ax.set_ylabel("Relative Drift (Peak-Normalized)")
    ax.legend(fontsize=7.8, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel B: Residual answer-slot drift d_l vs layer
    ax = axes[0, 1]
    for tag, lbl, col, ls in [
        ("fft_adamw_step200", "FFT-AdamW (200st)", "#dc2626", "-"),
        ("fft_adamw_step50", "FFT-AdamW (50st)", "#f97316", "--"),
        ("lora_adamw_step200", "LoRA-AdamW (200st)", "#2563eb", "-"),
        ("fft_sgd_step50", "FFT-SGD (50st)", "#059669", "-."),
    ]:
        y = np.asarray(drifts[tag]["resid_answer_slot_drift"], dtype=np.float64)
        ax.plot(xs, y, label=lbl, color=col, linestyle=ls, linewidth=1.9)
    ax.axvspan(14, 23, color="#fef3c7", alpha=0.45)
    ax.set_title("(B) EN Answer-Slot Residual Drift $d_\\ell$ (128 Inst)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Transformer Block")
    ax.set_ylabel("Relative Squared $L_2$ Drift")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel C: Residual baselines (M1 O_32 vs B1 RawCos vs B2 CKA vs B3 MEXA P@1)
    ax = axes[0, 2]
    ax.plot(xs, resid_metrics["M1_O32_resid"], label="M1: O_32 (resid)", color="#059669", lw=2.2)
    ax.plot(xs, resid_metrics["B1_RawCos_resid"], label="B1: Raw Cosine", color="#dc2626", lw=1.8, ls="--")
    ax.plot(xs, resid_metrics["B2_LinearCKA_resid"], label="B2: Linear CKA", color="#d97706", lw=1.8, ls="-.")
    ax.plot(xs, resid_metrics["B3_MEXA_P1"], label="B3: MEXA (P@1)", color="#7c3aed", lw=1.8, ls=":")
    ax.axvspan(14, 23, color="#fef3c7", alpha=0.45)
    ax.set_title("(C) Residual-Stream Candidate Profiles & MEXA Check", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Transformer Block")
    ax.set_ylabel("Metric Value")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.25)

    # Panel D: Module-input candidate curves (averaged over 4 sites)
    ax = axes[1, 0]
    for mkey, lbl, col, ls in [
        ("M2_Ok_centered_k32", "M2: O_32 (mod-in, centered)", "#0284c7", "-"),
        ("M3_Ok_uncentered_k32", "M3: O_32 (mod-in, uncentered)", "#2563eb", "--"),
        ("M4_rho_full", "M4: rho (energy-weighted, full)", "#dc2626", "-"),
        ("M5_Ek_asym_k32", "M5: E_32 (asym, uncentered)", "#059669", "-."),
    ]:
        y = np.mean([np.asarray(mod_metrics[mkey][s]) for s in SITES], axis=0)
        ax.plot(xs, y, label=lbl, color=col, linestyle=ls, lw=2.0)
    ax.axvspan(14, 23, color="#fef3c7", alpha=0.45)
    ax.set_title("(D) Module-Input Overlap Profiles (4-Site Mean)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Transformer Block")
    ax.set_ylabel("Overlap Value")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel E: Heatmap / Bar chart of 7-Module Mean Spearman rho across main arms
    ax = axes[1, 1]
    show_metrics = [
        ("M1_O32_resid", "M1 O32(res)"),
        ("M2_Ok_centered_k32", "M2 O32(c)"),
        ("M3_Ok_uncentered_k32", "M3 O32(u)"),
        ("M4_rho_full", "M4 rho(full)"),
        ("M5_Ek_asym_k32", "M5 E32"),
        ("B1_RawCos_resid", "B1 RawCos"),
        ("B2_LinearCKA_resid", "B2 CKA"),
        ("B3_MEXA_P1", "B3 MEXA"),
    ]
    arms_show = ["fft_sgd_step50", "fft_adamw_step200", "lora_adamw_step200", "step0_grad_pred"]
    arm_lbls = ["FFT-SGD50", "FFT-Adam200", "LoRA-Adam200", "Step0-Pred"]
    mat = np.zeros((len(show_metrics), len(arms_show)))
    for i, (mk, _) in enumerate(show_metrics):
        for j, ak in enumerate(arms_show):
            v = eval_summary["candidate_vs_drift"][ak][mk]["mean7_spearman"]
            mat[i, j] = v if v is not None else np.nan
    im = ax.imshow(mat, cmap="RdYlGn", vmin=-0.8, vmax=0.8, aspect="auto")
    ax.set_xticks(range(len(arms_show)))
    ax.set_xticklabels(arm_lbls, fontsize=8.5, rotation=15)
    ax.set_yticks(range(len(show_metrics)))
    ax.set_yticklabels([l for _, l in show_metrics], fontsize=8.5)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if np.isfinite(mat[i, j]):
                ax.text(j, i, f"{mat[i,j]:+.2f}", ha="center", va="center", fontsize=8, fontweight="bold", color="#0f172a")
    ax.set_title("(E) 7-Module Mean Spearman $\\rho$ vs Drift", fontsize=10.5, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Panel F: Per-projection Spearman breakdown for FFT-AdamW-200 & FFT-SGD-50 (top metrics)
    ax = axes[1, 2]
    x_p = np.arange(len(PROJ_LIST))
    w = 0.19
    for idx_m, (mk, lbl, col) in enumerate([
        ("M1_O32_resid", "M1 O32(res)", "#059669"),
        ("M3_Ok_uncentered_k32", "M3 O32(u)", "#2563eb"),
        ("M4_rho_full", "M4 rho(full)", "#dc2626"),
        ("M5_Ek_asym_k32", "M5 E32", "#d97706"),
    ]):
        vals = [eval_summary["candidate_vs_drift"]["fft_adamw_step200"][mk]["per_proj_spearman"][p] or 0.0 for p in PROJ_LIST]
        ax.bar(x_p + (idx_m - 1.5) * w, vals, width=w, label=lbl, color=col, alpha=0.88)
    ax.axhline(0.0, color="#334155", lw=0.8)
    ax.axhline(0.6, color="#16a34a", ls="--", lw=1.0, label="Gate1 ≥0.6")
    ax.set_xticks(x_p)
    ax.set_xticklabels([p.replace("_proj", "") for p in PROJ_LIST], fontsize=8.5)
    ax.set_ylim(-1.0, 1.0)
    ax.set_ylabel("Spearman $\\rho$ (36 layers)")
    ax.set_title("(F) Per-Module Spearman on FFT-AdamW (200st)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.5, ncol=2)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Gate 1 (Qwen3-4B + SW 8k): First-Order Interference Drift vs Overlap Metrics (M1-M5, B1-B3)", fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "fig_gate1_qwen3_4b_sw.png", bbox_inches="tight", dpi=220)
    fig.savefig(out_dir / "fig_gate1_qwen3_4b_sw.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[Gate1] Saved figure -> {out_dir / 'fig_gate1_qwen3_4b_sw.png'}", flush=True)


def main():
    t_all = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)

    # Load datasets & probes
    flores_en = [l.strip() for l in (FLORES_DIR / "eng_Latn.dev").read_text(encoding="utf-8").splitlines() if l.strip()][:256]
    flores_sw = [l.strip() for l in (FLORES_DIR / "swh_Latn.dev").read_text(encoding="utf-8").splitlines() if l.strip()][:256]
    anchor_rows = [json.loads(l) for l in AUX_ANCHOR_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    ds_sw = load_from_disk(str(SW_TOK_DIR))
    order_full = json.loads(ORDER_JSON.read_text(encoding="utf-8"))

    tokenizer = AutoTokenizer.from_pretrained(str(BASE_MODEL), local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print("[Gate1] >>> Loading Base Qwen3-4B for zero-training metrics & EN reference probes...", flush=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        str(BASE_MODEL), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).cuda()
    base_model.eval()
    n_blocks = base_model.config.num_hidden_layers

    # Cache base projection weights on CPU (bf16, ~7.2 GB)
    inner_b, _ = s2t._get_inner_transformer(base_model)
    base_weights: Dict[Tuple[int, str], torch.Tensor] = {}
    for b in range(n_blocks):
        lyr = inner_b.layers[b]
        for proj in PROJ_LIST:
            mod = getattr(lyr.self_attn, proj) if proj in ("q_proj", "k_proj", "v_proj", "o_proj") else getattr(lyr.mlp, proj)
            base_weights[(b, proj)] = mod.weight.detach().cpu().clone()

    # Cache path on /data1 so covariances and completed arms are never recomputed
    cache_dir = Path("/data1/lixiaoyang/checkpoints/gate1_cache/qwen3_4b_sw")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cov_cache = cache_dir / "moments_and_metrics.pt"

    if cov_cache.exists():
        print(f"[Gate1] Loading cached moments & metrics from {cov_cache}...", flush=True)
        cobj = torch.load(cov_cache, map_location="cpu", weights_only=False)
        sig_e, resid_metrics, mod_metrics = cobj["sig_e"], cobj["resid_metrics"], cobj["mod_metrics"]
        base_energies, base_anchor_states, h_en_mean = cobj["base_energies"], cobj["base_anchor_states"], cobj["h_en_mean"]
        n_tok_en, n_tok_sw = cobj["n_tok_en"], cobj["n_tok_sw"]
        drifts: Dict[str, dict] = {"step0_grad_pred": cobj["step0_grad_pred"]}
    else:
        # 1. Residual-stream baselines (M1, B1, B2, B3) & Base EN reference states
        h_en_mean, h_en_posw = extract_residual_pools(base_model, tokenizer, flores_en, batch_size=16)
        h_sw_mean, h_sw_posw = extract_residual_pools(base_model, tokenizer, flores_sw, batch_size=16)
        resid_metrics = compute_residual_baselines(h_en_mean, h_sw_mean, h_en_posw, h_sw_posw)
        base_anchor_states = read_answer_slot_states(base_model, anchor_rows)

        # 2. Build EN probe token batches (FLORES-EN 256 + 128 EN instructions) & SW training probe batches (256 SW train rows)
        en_batches: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for s in range(0, len(flores_en), 16):
            enc = tokenizer(flores_en[s : s + 16], return_tensors="pt", padding=True, truncation=True, max_length=192)
            en_batches.append((enc["input_ids"], enc["attention_mask"]))
        for s in range(0, len(anchor_rows), 16):
            chunk = anchor_rows[s : s + 16]
            ml = max(len(r["input_ids"]) for r in chunk)
            ids = torch.full((len(chunk), ml), tokenizer.pad_token_id, dtype=torch.long)
            msk = torch.zeros((len(chunk), ml), dtype=torch.long)
            for i, r in enumerate(chunk):
                l = len(r["input_ids"])
                ids[i, :l] = torch.tensor(r["input_ids"], dtype=torch.long)
                msk[i, :l] = 1
            en_batches.append((ids, msk))

        sw_batches: List[Tuple[torch.Tensor, torch.Tensor]] = []
        sw_probe_rows = [ds_sw[i] for i in order_full[:256]]
        for s in range(0, len(sw_probe_rows), 16):
            chunk = sw_probe_rows[s : s + 16]
            ml = min(512, max(len(r["input_ids"]) for r in chunk))
            ids = torch.full((len(chunk), ml), tokenizer.pad_token_id, dtype=torch.long)
            msk = torch.zeros((len(chunk), ml), dtype=torch.long)
            for i, r in enumerate(chunk):
                toks = r["input_ids"][:ml]
                ids[i, : len(toks)] = torch.tensor(toks, dtype=torch.long)
                msk[i, : len(toks)] = 1
            sw_batches.append((ids, msk))

        sig_e, mu_e, n_tok_en = collect_module_input_moments(base_model, en_batches, "EN (FLORES256 + Inst128)")
        sig_t, mu_t, n_tok_sw = collect_module_input_moments(base_model, sw_batches, "SW (train256)")
        mod_metrics = compute_module_overlap_metrics(sig_e, mu_e, sig_t, mu_t, n_blocks)
        base_energies = compute_base_output_energies(base_weights, sig_e, n_blocks)

        # 3. Step-0 gradient-predicted drift
        drifts = {}
        drifts["step0_grad_pred"] = compute_step0_grad_pred_drift(base_model, ds_sw, order_full, base_energies, sig_e, n_samples=64)
        torch.save(
            {
                "sig_e": sig_e, "resid_metrics": resid_metrics, "mod_metrics": mod_metrics,
                "base_energies": base_energies, "base_anchor_states": base_anchor_states,
                "h_en_mean": h_en_mean, "n_tok_en": n_tok_en, "n_tok_sw": n_tok_sw,
                "step0_grad_pred": drifts["step0_grad_pred"],
            },
            cov_cache,
        )
        print(f"[Gate1] Saved moments & zero-training metrics cache -> {cov_cache}", flush=True)

    del base_model
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Short-horizon training arms (cached per arm so never lost!)
    for arm_type, eval_steps in [
        ("lora_adamw", [50, 200]),
        ("fft_sgd", [50]),
        ("fft_adamw", [50, 200]),
    ]:
        arm_cache = cache_dir / f"drifts_{arm_type}.json"
        if arm_cache.exists():
            print(f"[Gate1] Loading cached {arm_type} drifts from {arm_cache}", flush=True)
            drifts.update(json.loads(arm_cache.read_text(encoding="utf-8")))
        else:
            arm_res = run_short_horizon_arm(
                arm_type, ds_sw, order_full, tokenizer, base_weights, base_energies,
                sig_e, anchor_rows, base_anchor_states, flores_en, h_en_mean, eval_steps=eval_steps,
            )
            arm_cache.write_text(json.dumps(arm_res, indent=2), encoding="utf-8")
            drifts.update(arm_res)

    # 5. Evaluate correlations & save full JSON + figure
    eval_summary = evaluate_correlations(resid_metrics, mod_metrics, drifts)
    payload = {
        "task_id": "Gate1-Qwen3-4B-SW",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "elapsed_sec": round(time.monotonic() - t_all, 1),
        "model": str(BASE_MODEL),
        "n_blocks": n_blocks,
        "en_probe_tokens": n_tok_en,
        "sw_probe_tokens": n_tok_sw,
        "residual_metrics": resid_metrics,
        "module_metrics": mod_metrics,
        "measured_drifts": drifts,
        "correlation_audit": eval_summary,
    }
    out_json = OUT_DIR / "gate1_qwen3_4b_sw.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    make_gate1_figure(resid_metrics, mod_metrics, drifts, eval_summary, OUT_DIR)

    print("\n=== GATE 1 SUMMARY (Qwen3-4B + SW 8k): 7-Module Mean Spearman rho ===", flush=True)
    for arm_tag in ("fft_sgd_step50", "fft_adamw_step50", "fft_adamw_step200", "lora_adamw_step50", "lora_adamw_step200", "step0_grad_pred"):
        print(f"\n--- {arm_tag} ---", flush=True)
        ranked = sorted(
            eval_summary["candidate_vs_drift"][arm_tag].items(),
            key=lambda kv: kv[1]["mean7_spearman"] if kv[1]["mean7_spearman"] is not None else -9.0,
            reverse=True,
        )
        for mk, st_d in ranked[:12]:
            print(f"  {mk:26s} | mean7_rho={st_d['mean7_spearman']:+.4f} | slot_rho={st_d.get('resid_slot_spearman')}", flush=True)
    print(f"\n[Gate1] ALL DONE in {payload['elapsed_sec']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
