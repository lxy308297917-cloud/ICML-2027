#!/usr/bin/env python3
"""
Step 1B-Diag: Post-SFT 36-Layer Mechanistic Geometry, Drift & Weight-Delta Probe
for Bactrian-X 8k SW Checkpoints (Qwen3-4B).

Measures across Embed (H0) + all 36 Transformer Blocks (B0..B35):
  1. Stability (English Drift vs frozen Base):
     - FLORES-200 EN (N=256) relative L2 energy drift, paired centered cosine, Top-32 subspace retention
     - Belebele EN (N=200) last-token relative L2 energy drift, paired centered cosine
  2. Plasticity (SW Shift & Cross-Lingual Alignment):
     - FLORES-200 SW (N=256) relative L2 shift from Base SW
     - SW vs SELF-EN and SW vs BASE-EN:
         * Top-32 PCA subspace overlap
         * Paired centered cosine similarity
         * Unbiased HSIC1 Linear CKA
         * 256-way SW->EN parallel sentence retrieval Top-1 accuracy
     - Belebele SW (N=200) vs BASE-EN last-token centered cosine & 200-way retrieval Top-1
  3. Weight Delta Localization (per block B0..B35, Attention vs MLP):
     - Relative Frobenius norm ||W_ft - W_base||_F / ||W_base||_F
  4. Quick Belebele EN/SW Logprob ACC & Option-A Bias diagnostic (N=200)

Supports per-model caching so Base reference tensors are computed once and reused
for all checkpoints (including future trained checkpoints).
"""

import argparse
import csv
import gc
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
BASE_MODEL_PATH = "/data0/users/lixiaoyang/models/Qwen3-4B"

DEFAULT_MODELS = {
    "Base": {
        "path": BASE_MODEL_PATH,
        "kind": "full",
        "group": "base",
        "label_zh": "Base (未微调)",
    },
    "G00": {
        "path": "/data0/users/lixiaoyang/models/checkpoint/s3_functional_space_20261116/G00-screen8k-seed42-v1",
        "kind": "lora",
        "group": "lora",
        "label_zh": "G00 (普通LoRA)",
    },
    "L24-Full": {
        "path": "/data0/users/lixiaoyang/models/checkpoint/s3_task_sensitive_keep_v1/L24-Full-screen8k-seed42-v1",
        "kind": "lora",
        "group": "lora_keep",
        "label_zh": "L24-Full (L24英语保持)",
    },
    "PCA32": {
        "path": "/data0/users/lixiaoyang/models/checkpoint/s3_task_sensitive_keep_v1/PCA32-screen8k-seed42-v1",
        "kind": "lora",
        "group": "lora_keep",
        "label_zh": "PCA32 (32维主成分保持)",
    },
    "Edge": {
        "path": "/data0/users/lixiaoyang/models/checkpoint/qwen3_sw_sparse_8k_v1/Edge",
        "kind": "full",
        "group": "sparse",
        "label_zh": "Edge (首尾6层 B0-2,33-35)",
    },
    "Spread": {
        "path": "/data0/users/lixiaoyang/models/checkpoint/qwen3_sw_sparse_8k_v1/Spread",
        "kind": "full",
        "group": "sparse",
        "label_zh": "Spread (分散6层)",
    },
    "MoFO": {
        "path": "/data0/users/lixiaoyang/models/checkpoint/qwen3_sw_sparse_8k_v1/MoFO",
        "kind": "full",
        "group": "sparse",
        "label_zh": "MoFO (动量动态稀疏)",
    },
    "FFT": {
        "path": "/data0/users/lixiaoyang/models/checkpoint/sw_fft8k_seed42/FFT",
        "kind": "full",
        "group": "full",
        "label_zh": "FFT (全参微调)",
    },
    "MoFO-MidRollback": {
        "path": "/data1/lixiaoyang/checkpoints/mofo_sw_rollback8k/Middle",
        "kind": "full",
        "group": "rollback",
        "label_zh": "MoFO-撤回中层(B12-23)",
    },
    "MoFO-OuterRollback": {
        "path": "/data1/lixiaoyang/checkpoints/mofo_sw_rollback8k/Outer",
        "kind": "full",
        "group": "rollback",
        "label_zh": "MoFO-撤回两端(B0-5,30-35)",
    },
}


# ---------------------------------------------------------------------------
# Pure NumPy/PyTorch Geometry & Alignment Metrics (CPU-testable)
# ---------------------------------------------------------------------------

def unbiased_linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Unbiased Linear CKA (HSIC_1 estimator, Song et al. 2007 / Kornblith et al. 2019)."""
    n = X.shape[0]
    if n < 4:
        return float("nan")
    Xc = X.astype(np.float64) - X.mean(axis=0, keepdims=True)
    Yc = Y.astype(np.float64) - Y.mean(axis=0, keepdims=True)
    K = Xc @ Xc.T
    L = Yc @ Yc.T
    np.fill_diagonal(K, 0.0)
    np.fill_diagonal(L, 0.0)

    def hsic1(A: np.ndarray, B: np.ndarray) -> float:
        term1 = np.sum(A * B)
        sum_A = np.sum(A)
        sum_B = np.sum(B)
        term2 = (sum_A * sum_B) / ((n - 1) * (n - 2))
        term3 = (2.0 / (n - 2)) * np.sum(A.sum(axis=1) * B.sum(axis=1))
        return float((term1 + term2 - term3) / (n * (n - 3)))

    h_xy = hsic1(K, L)
    h_xx = hsic1(K, K)
    h_yy = hsic1(L, L)
    denom = math.sqrt(max(h_xx, 0.0) * max(h_yy, 0.0))
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(h_xy / denom, -1.0, 1.0))


def topk_subspace_overlap(X: np.ndarray, Y: np.ndarray, k: int = 32) -> float:
    """Top-k principal subspace overlap: (1/k) ||V_X V_Y^T||_F^2 on centered matrices."""
    Xc = X.astype(np.float64) - X.mean(axis=0, keepdims=True)
    Yc = Y.astype(np.float64) - Y.mean(axis=0, keepdims=True)
    k_eff = min(k, Xc.shape[0] - 1, Xc.shape[1])
    if k_eff <= 0:
        return 0.0
    _, _, Vt_x = np.linalg.svd(Xc, full_matrices=False)
    _, _, Vt_y = np.linalg.svd(Yc, full_matrices=False)
    Vx = Vt_x[:k_eff]  # (k, d)
    Vy = Vt_y[:k_eff]  # (k, d)
    proj = Vx @ Vy.T
    return float(np.sum(proj * proj) / k_eff)


def paired_cosine(X: np.ndarray, Y: np.ndarray, center: bool = False) -> float:
    A = X.astype(np.float64)
    B = Y.astype(np.float64)
    if center:
        A = A - A.mean(axis=0, keepdims=True)
        B = B - B.mean(axis=0, keepdims=True)
    na = np.linalg.norm(A, axis=1, keepdims=True) + 1e-12
    nb = np.linalg.norm(B, axis=1, keepdims=True) + 1e-12
    return float(np.mean(np.sum((A / na) * (B / nb), axis=1)))


def retrieval_top1(query: np.ndarray, key: np.ndarray, center: bool = True) -> float:
    """N-way parallel retrieval Top-1 accuracy (query[i] -> key[i])."""
    Q = query.astype(np.float64)
    K = key.astype(np.float64)
    if center:
        Q = Q - Q.mean(axis=0, keepdims=True)
        K = K - K.mean(axis=0, keepdims=True)
    Q = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-12)
    K = K / (np.linalg.norm(K, axis=1, keepdims=True) + 1e-12)
    sim = Q @ K.T
    preds = np.argmax(sim, axis=1)
    return float(np.mean(preds == np.arange(len(preds))))


def relative_energy_drift(H_cur: np.ndarray, H_ref: np.ndarray) -> float:
    """Normalized squared L2 drift: ||H_cur - H_ref||_F^2 / ||H_ref||_F^2."""
    diff = H_cur.astype(np.float64) - H_ref.astype(np.float64)
    num = float(np.sum(diff * diff))
    den = float(np.sum(H_ref.astype(np.float64) ** 2)) + 1e-12
    return num / den


def compute_layer_diagnostics(
    en_cur: np.ndarray,
    sw_cur: np.ndarray,
    en_base: np.ndarray,
    sw_base: np.ndarray,
    bel_en_cur: np.ndarray,
    bel_sw_cur: np.ndarray,
    bel_en_base: np.ndarray,
    bel_sw_base: np.ndarray,
    k_subspace: int = 32,
) -> Dict[str, float]:
    return {
        # Stability: EN drift vs frozen Base
        "en_flores_rel_drift": relative_energy_drift(en_cur, en_base),
        "en_flores_raw_cos_base": paired_cosine(en_cur, en_base, center=False),
        "en_flores_centered_cos_base": paired_cosine(en_cur, en_base, center=True),
        "en_flores_subspace_ret32": topk_subspace_overlap(en_cur, en_base, k=k_subspace),
        "en_belebele_rel_drift": relative_energy_drift(bel_en_cur, bel_en_base),
        "en_belebele_centered_cos_base": paired_cosine(bel_en_cur, bel_en_base, center=True),
        # Plasticity: SW shift from Base SW
        "sw_flores_rel_shift": relative_energy_drift(sw_cur, sw_base),
        "sw_belebele_rel_shift": relative_energy_drift(bel_sw_cur, bel_sw_base),
        # Cross-lingual alignment: SW(cur) vs EN(self)
        "sw_en_self_subspace_ov32": topk_subspace_overlap(sw_cur, en_cur, k=k_subspace),
        "sw_en_self_centered_cos": paired_cosine(sw_cur, en_cur, center=True),
        "sw_en_self_raw_cos": paired_cosine(sw_cur, en_cur, center=False),
        "sw_en_self_cka": unbiased_linear_cka(sw_cur, en_cur),
        "sw_en_self_retr1": retrieval_top1(sw_cur, en_cur, center=True),
        # Cross-lingual alignment: SW(cur) vs EN(BASE frozen core!)
        "sw_en_base_subspace_ov32": topk_subspace_overlap(sw_cur, en_base, k=k_subspace),
        "sw_en_base_centered_cos": paired_cosine(sw_cur, en_base, center=True),
        "sw_en_base_cka": unbiased_linear_cka(sw_cur, en_base),
        "sw_en_base_retr1": retrieval_top1(sw_cur, en_base, center=True),
        # Belebele task-state alignment: SW(cur) vs EN(BASE) and EN(self)
        "bel_sw_en_base_centered_cos": paired_cosine(bel_sw_cur, bel_en_base, center=True),
        "bel_sw_en_base_retr1": retrieval_top1(bel_sw_cur, bel_en_base, center=True),
        "bel_sw_en_self_centered_cos": paired_cosine(bel_sw_cur, bel_en_cur, center=True),
        "bel_sw_en_self_retr1": retrieval_top1(bel_sw_cur, bel_en_cur, center=True),
    }


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------

def load_flores_sentences(lang_code: str, n: int = 256) -> List[str]:
    path = PROJECT_ROOT / "data_cache" / "flores200_dev" / f"{lang_code}.dev"
    with open(path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    assert len(lines) >= n, f"FLORES {lang_code} has only {len(lines)} lines < {n}"
    return lines[:n]


def load_belebele_items(lang_code: str, n: int = 200) -> List[dict]:
    path = PROJECT_ROOT / "data_cache" / "belebele" / f"{lang_code}.jsonl"
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    assert len(items) >= n, f"Belebele {lang_code} has only {len(items)} items < {n}"
    return items[:n]


def format_belebele_prompt(item: dict) -> str:
    return (
        f"Passage: {item['flores_passage']}\n"
        f"Question: {item['question']}\n"
        f"A. {item['mc_answer1']}\n"
        f"B. {item['mc_answer2']}\n"
        f"C. {item['mc_answer3']}\n"
        f"D. {item['mc_answer4']}\n"
        f"Answer:"
    )


# ---------------------------------------------------------------------------
# Extraction & Weight Delta Computation
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_flores_hidden_states(
    model, tokenizer, texts: List[str], batch_size: int = 16, max_length: int = 192
) -> np.ndarray:
    """Return mean-pooled hidden states of shape (n_layers, N, hidden_dim) float32."""
    device = next(model.parameters()).device
    n_layers = model.config.num_hidden_layers + 1
    hidden_dim = model.config.hidden_size
    N = len(texts)
    out = np.zeros((n_layers, N, hidden_dim), dtype=np.float32)

    for start in range(0, N, batch_size):
        batch = texts[start : start + batch_size]
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(device)
        outputs = model(**enc, output_hidden_states=True, use_cache=False)
        mask = enc["attention_mask"].unsqueeze(-1).float()  # (B, T, 1)
        denom = mask.sum(dim=1).clamp(min=1.0)
        for l_idx, hs in enumerate(outputs.hidden_states):
            pooled = (hs.float() * mask).sum(dim=1) / denom  # (B, D)
            out[l_idx, start : start + len(batch)] = pooled.cpu().numpy()
        del enc, outputs
    return out


@torch.no_grad()
def extract_belebele_states_and_acc(
    model, tokenizer, items: List[dict], batch_size: int = 8, max_length: int = 512
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Extract last-token hidden states across all layers (n_layers, N, D) AND
    compute 4-way logprob accuracy (A/B/C/D) + option-A rate + mean correct margin.
    """
    device = next(model.parameters()).device
    n_layers = model.config.num_hidden_layers + 1
    hidden_dim = model.config.hidden_size
    N = len(items)
    out = np.zeros((n_layers, N, hidden_dim), dtype=np.float32)

    # Single-token IDs for " A", " B", " C", " D"
    opt_ids = []
    for opt in [" A", " B", " C", " D"]:
        ids = tokenizer.encode(opt, add_special_tokens=False)
        opt_ids.append(ids[-1])
    opt_ids_t = torch.tensor(opt_ids, device=device, dtype=torch.long)

    prompts = [format_belebele_prompt(it) for it in items]
    gold = [int(it["correct_answer_num"]) - 1 for it in items]

    correct = 0
    opt_counts = [0, 0, 0, 0]
    margins = []

    for start in range(0, N, batch_size):
        batch = prompts[start : start + batch_size]
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(device)
        outputs = model(**enc, output_hidden_states=True, use_cache=False)

        # Find exact last non-pad token index for each row (works for left or right padding)
        attn = enc["attention_mask"]
        if tokenizer.padding_side == "left":
            last_idx = torch.full((attn.size(0),), attn.size(1) - 1, device=device, dtype=torch.long)
        else:
            last_idx = attn.sum(dim=1) - 1

        row_idx = torch.arange(attn.size(0), device=device)
        logits_last = outputs.logits[row_idx, last_idx, :]  # (B, V)
        logprobs = F.log_softmax(logits_last.float(), dim=-1)
        opt_lp = logprobs[:, opt_ids_t].cpu().numpy()  # (B, 4)

        for b_i in range(len(batch)):
            g = gold[start + b_i]
            pred = int(np.argmax(opt_lp[b_i]))
            opt_counts[pred] += 1
            if pred == g:
                correct += 1
            other_best = max(opt_lp[b_i, j] for j in range(4) if j != g)
            margins.append(float(opt_lp[b_i, g] - other_best))

        for l_idx, hs in enumerate(outputs.hidden_states):
            last_h = hs[row_idx, last_idx, :].float()
            out[l_idx, start : start + len(batch)] = last_h.cpu().numpy()
        del enc, outputs

    stats = {
        "logprob_acc": float(correct / N),
        "option_a_rate": float(opt_counts[0] / N),
        "option_dist": [c / N for c in opt_counts],
        "mean_correct_margin": float(np.mean(margins)),
    }
    return out, stats


LAYER_RE = re.compile(r"model\.layers\.(\d+)\.(self_attn|mlp)\.")


def compute_weight_deltas_from_full(
    model_sd: Dict[str, torch.Tensor], base_sd: Dict[str, torch.Tensor], n_blocks: int
) -> Dict[str, List[float]]:
    """Compute per-block Attention, MLP, and Total relative Frobenius weight deltas."""
    attn_num = np.zeros(n_blocks, dtype=np.float64)
    attn_den = np.zeros(n_blocks, dtype=np.float64)
    mlp_num = np.zeros(n_blocks, dtype=np.float64)
    mlp_den = np.zeros(n_blocks, dtype=np.float64)
    embed_num, embed_den = 0.0, 0.0
    head_num, head_den = 0.0, 0.0

    for name, w_base in base_sd.items():
        if name not in model_sd:
            continue
        w_ft = model_sd[name]
        if w_ft.shape != w_base.shape:
            continue
        diff_sq = float((w_ft.float() - w_base.float()).pow(2).sum().item())
        base_sq = float(w_base.float().pow(2).sum().item())
        m = LAYER_RE.search(name)
        if m:
            b = int(m.group(1))
            mod = m.group(2)
            if mod == "self_attn":
                attn_num[b] += diff_sq
                attn_den[b] += base_sq
            else:
                mlp_num[b] += diff_sq
                mlp_den[b] += base_sq
        elif "embed_tokens" in name:
            embed_num += diff_sq
            embed_den += base_sq
        elif "lm_head" in name:
            head_num += diff_sq
            head_den += base_sq

    attn_rel = [float(math.sqrt(attn_num[b] / max(attn_den[b], 1e-12))) for b in range(n_blocks)]
    mlp_rel = [float(math.sqrt(mlp_num[b] / max(mlp_den[b], 1e-12))) for b in range(n_blocks)]
    tot_rel = [
        float(math.sqrt((attn_num[b] + mlp_num[b]) / max(attn_den[b] + mlp_den[b], 1e-12)))
        for b in range(n_blocks)
    ]
    return {
        "block_attn_rel_delta": attn_rel,
        "block_mlp_rel_delta": mlp_rel,
        "block_total_rel_delta": tot_rel,
        "embed_rel_delta": float(math.sqrt(embed_num / max(embed_den, 1e-12))),
        "lm_head_rel_delta": float(math.sqrt(head_num / max(head_den, 1e-12))),
    }


def compute_weight_deltas_from_lora(
    adapter_dir: str, base_block_norms: Dict[str, List[float]], n_blocks: int
) -> Dict[str, List[float]]:
    """Compute exact per-block relative Frobenius weight deltas directly from LoRA B @ A * scaling."""
    from safetensors.torch import load_file

    with open(Path(adapter_dir) / "adapter_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    r = cfg["r"]
    alpha = cfg["lora_alpha"]
    scaling = float(alpha) / float(r)
    if cfg.get("use_rslora", False):
        scaling = float(alpha) / math.sqrt(float(r))

    sd = load_file(str(Path(adapter_dir) / "adapter_model.safetensors"))
    pairs: Dict[str, Dict[str, torch.Tensor]] = {}
    for k, v in sd.items():
        if ".lora_A." in k:
            prefix = k.split(".lora_A.")[0]
            pairs.setdefault(prefix, {})["A"] = v
        elif ".lora_B." in k:
            prefix = k.split(".lora_B.")[0]
            pairs.setdefault(prefix, {})["B"] = v

    attn_num = np.zeros(n_blocks, dtype=np.float64)
    mlp_num = np.zeros(n_blocks, dtype=np.float64)
    for prefix, ab in pairs.items():
        if "A" not in ab or "B" not in ab:
            continue
        A = ab["A"].float()  # (r, in)
        B = ab["B"].float()  # (out, r)
        # ||s * B A||_F^2 = s^2 * tr((B^T B)(A A^T)) — exact and O(r^2 (in+out))!
        BtB = B.T @ B
        AAt = A @ A.T
        diff_sq = float((scaling ** 2) * torch.sum(BtB * AAt).item())
        m = LAYER_RE.search(prefix)
        if m:
            b = int(m.group(1))
            mod = m.group(2)
            if mod == "self_attn":
                attn_num[b] += diff_sq
            else:
                mlp_num[b] += diff_sq

    attn_den = base_block_norms["attn_sq"]
    mlp_den = base_block_norms["mlp_sq"]
    attn_rel = [float(math.sqrt(attn_num[b] / max(attn_den[b], 1e-12))) for b in range(n_blocks)]
    mlp_rel = [float(math.sqrt(mlp_num[b] / max(mlp_den[b], 1e-12))) for b in range(n_blocks)]
    tot_rel = [
        float(math.sqrt((attn_num[b] + mlp_num[b]) / max(attn_den[b] + mlp_den[b], 1e-12)))
        for b in range(n_blocks)
    ]
    return {
        "block_attn_rel_delta": attn_rel,
        "block_mlp_rel_delta": mlp_rel,
        "block_total_rel_delta": tot_rel,
        "embed_rel_delta": 0.0,
        "lm_head_rel_delta": 0.0,
    }


def compute_base_block_norms(base_sd: Dict[str, torch.Tensor], n_blocks: int) -> Dict[str, List[float]]:
    attn_sq = np.zeros(n_blocks, dtype=np.float64)
    mlp_sq = np.zeros(n_blocks, dtype=np.float64)
    for name, w in base_sd.items():
        m = LAYER_RE.search(name)
        if not m:
            continue
        b = int(m.group(1))
        mod = m.group(2)
        sq = float(w.float().pow(2).sum().item())
        if mod == "self_attn":
            attn_sq[b] += sq
        else:
            mlp_sq[b] += sq
    return {"attn_sq": attn_sq.tolist(), "mlp_sq": mlp_sq.tolist()}


# ---------------------------------------------------------------------------
# Aggregation & Reporting
# ---------------------------------------------------------------------------

def merge_and_export(out_dir: Path, model_order: List[str]) -> None:
    cache_dir = out_dir / "cache"
    results = {"models": {}, "model_order": [], "meta": {}}
    for m_name in model_order:
        p = cache_dir / f"{m_name}.json"
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            results["models"][m_name] = data
            results["model_order"].append(m_name)
    if not results["model_order"]:
        print("No cached model results found to merge.")
        return

    first_m = results["models"][results["model_order"][0]]
    results["meta"] = {
        "n_layers_total": len(first_m["layers"]),
        "n_blocks": len(first_m["layers"]) - 1,
        "n_flores": first_m.get("n_flores", 256),
        "n_belebele": first_m.get("n_belebele", 200),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
    }

    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # Export tidy CSV (all models x 37 layers)
    csv_path = out_dir / "all_models_layers.csv"
    metric_keys = [
        "en_flores_rel_drift",
        "en_flores_raw_cos_base",
        "en_flores_centered_cos_base",
        "en_flores_subspace_ret32",
        "en_belebele_rel_drift",
        "en_belebele_centered_cos_base",
        "sw_flores_rel_shift",
        "sw_belebele_rel_shift",
        "sw_en_self_subspace_ov32",
        "sw_en_self_centered_cos",
        "sw_en_self_raw_cos",
        "sw_en_self_cka",
        "sw_en_self_retr1",
        "sw_en_base_subspace_ov32",
        "sw_en_base_centered_cos",
        "sw_en_base_cka",
        "sw_en_base_retr1",
        "bel_sw_en_base_centered_cos",
        "bel_sw_en_base_retr1",
        "bel_sw_en_self_centered_cos",
        "bel_sw_en_self_retr1",
    ]
    fieldnames = [
        "model",
        "group",
        "layer_idx",
        "block_idx",
        "phase",
        "block_attn_rel_delta",
        "block_mlp_rel_delta",
        "block_total_rel_delta",
    ] + metric_keys

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for m_name in results["model_order"]:
            m = results["models"][m_name]
            wd = m["weight_deltas"]
            for l_idx, layer_dict in enumerate(m["layers"]):
                block_idx = l_idx - 1  # -1 for Embed, 0..35 for blocks
                if block_idx < 0:
                    phase = "Embed"
                    a_d, m_d, t_d = wd.get("embed_rel_delta", 0.0), 0.0, wd.get("embed_rel_delta", 0.0)
                else:
                    if block_idx <= 11:
                        phase = "Early(B0-11)"
                    elif block_idx <= 23:
                        phase = "Middle(B12-23)"
                    else:
                        phase = "Late(B24-35)"
                    a_d = wd["block_attn_rel_delta"][block_idx]
                    m_d = wd["block_mlp_rel_delta"][block_idx]
                    t_d = wd["block_total_rel_delta"][block_idx]
                row = {
                    "model": m_name,
                    "group": m["group"],
                    "layer_idx": l_idx,
                    "block_idx": block_idx,
                    "phase": phase,
                    "block_attn_rel_delta": a_d,
                    "block_mlp_rel_delta": m_d,
                    "block_total_rel_delta": t_d,
                }
                for k in metric_keys:
                    row[k] = layer_dict[k]
                writer.writerow(row)

    # Generate concise Chinese summary markdown
    md_lines = [
        "# Step 1B-Diag：Bactrian-X 8k SW 微调后全 36 层几何漂移与对齐诊断汇总",
        "",
        f"- 基准模型：`Qwen3-4B`（36 个 Transformer Block：`B0..B35`）",
        f"- 诊断样本：FLORES-200 EN/SW 严格平行句对（N={results['meta']['n_flores']}）；Belebele EN/SW 平行阅读题（N={results['meta']['n_belebele']}）",
        f"- 已完成模型数：{len(results['model_order'])}（{', '.join(results['model_order'])}）",
        "",
        "## 一、三阶段英语表征漂移（Stability）与 SW→Base-EN 对齐增益（Plasticity）汇总",
        "",
        "| 模型 | B0-11 英语漂移 | B12-23 英语漂移(中层) | B24-35 英语漂移 | B12-23 SW→Base-EN 子空间重叠 | B12-23 SW→Base-EN 256选1检索 | B12-23 权重相对改变量(MLP) | Belebele SW ACC(N=200) | SW 选A偏置 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m_name in results["model_order"]:
        m = results["models"][m_name]
        layers = m["layers"]
        # layers[1..12] = B0..B11, layers[13..24] = B12..B23, layers[25..36] = B24..B35
        early = layers[1:13]
        mid = layers[13:25]
        late = layers[25:37]
        d_e = np.mean([x["en_flores_rel_drift"] for x in early])
        d_m = np.mean([x["en_flores_rel_drift"] for x in mid])
        d_l = np.mean([x["en_flores_rel_drift"] for x in late])
        ov_m = np.mean([x["sw_en_base_subspace_ov32"] for x in mid])
        ret_m = np.mean([x["sw_en_base_retr1"] for x in mid])
        mlp_m = np.mean(m["weight_deltas"]["block_mlp_rel_delta"][12:24])
        bel_sw = m["belebele_sw"]["logprob_acc"] * 100.0
        opt_a = m["belebele_sw"]["option_a_rate"] * 100.0
        md_lines.append(
            f"| **{m_name}** | {d_e:.4f} | {d_m:.4f} | {d_l:.4f} | {ov_m:.4f} | {ret_m*100:.1f}% | {mlp_m:.4f} | {bel_sw:.1f}% | {opt_a:.1f}% |"
        )

    md_lines += [
        "",
        "## 二、关键层位对比：Belebele 任务状态漂移（EN）与跨语检索（SW→Base-EN）",
        "",
        "| 模型 | B12-23 Belebele-EN 任务漂移 | B24-35 Belebele-EN 任务漂移 | B12-23 Belebele SW→Base-EN 检索 | B0-11 权重Δ(Attn/MLP) | B12-23 权重Δ(Attn/MLP) | B24-35 权重Δ(Attn/MLP) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m_name in results["model_order"]:
        m = results["models"][m_name]
        layers = m["layers"]
        wd = m["weight_deltas"]
        bd_m = np.mean([x["en_belebele_rel_drift"] for x in layers[13:25]])
        bd_l = np.mean([x["en_belebele_rel_drift"] for x in layers[25:37]])
        br_m = np.mean([x["bel_sw_en_base_retr1"] for x in layers[13:25]])
        a0, m0 = np.mean(wd["block_attn_rel_delta"][0:12]), np.mean(wd["block_mlp_rel_delta"][0:12])
        a1, m1 = np.mean(wd["block_attn_rel_delta"][12:24]), np.mean(wd["block_mlp_rel_delta"][12:24])
        a2, m2 = np.mean(wd["block_attn_rel_delta"][24:36]), np.mean(wd["block_mlp_rel_delta"][24:36])
        md_lines.append(
            f"| **{m_name}** | {bd_m:.4f} | {bd_l:.4f} | {br_m*100:.1f}% | {a0:.4f} / {m0:.4f} | {a1:.4f} / {m1:.4f} | {a2:.4f} / {m2:.4f} |"
        )

    with open(out_dir / "SUMMARY_ZH.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"[merge_and_export] Saved results.json, all_models_layers.csv, SUMMARY_ZH.md in {out_dir}")


# ---------------------------------------------------------------------------
# CPU Unit Test
# ---------------------------------------------------------------------------

def run_cpu_test() -> None:
    print("[CPU-TEST] Running synthetic unit tests for Step 1B-Diag...")
    rng = np.random.default_rng(42)
    N, D = 128, 64
    X = rng.standard_normal((N, D))
    Y_noise = rng.standard_normal((N, D))
    # Identical matrices: drift=0, overlap=1, CKA=1, retr1=1
    m_same = compute_layer_diagnostics(X, X, X, X, X, X, X, X, k_subspace=16)
    assert abs(m_same["en_flores_rel_drift"]) < 1e-12
    assert abs(m_same["sw_en_base_subspace_ov32"] - 1.0) < 1e-9
    assert abs(m_same["sw_en_base_cka"] - 1.0) < 1e-6
    assert abs(m_same["sw_en_base_retr1"] - 1.0) < 1e-12
    # Independent noise: CKA ~ 0, retr1 ~ 1/N
    m_noise = compute_layer_diagnostics(X, Y_noise, X, Y_noise, X, Y_noise, X, Y_noise, k_subspace=16)
    assert abs(m_noise["sw_en_base_cka"]) < 0.08, f"Unbiased CKA noise too high: {m_noise['sw_en_base_cka']}"
    assert m_noise["sw_en_base_retr1"] < 0.1
    # Verify LoRA exact Frobenius formula: ||s * B A||_F^2 == s^2 * tr((B^T B)(A A^T))
    B = torch.randn(32, 8)
    A = torch.randn(8, 24)
    s = 2.0
    exact = float((s * (B @ A)).pow(2).sum().item())
    fast = float((s ** 2) * torch.sum((B.T @ B) * (A @ A.T)).item())
    assert abs(exact - fast) / exact < 1e-5, f"LoRA norm mismatch: {exact} vs {fast}"
    # Verify data files exist
    fl_en = load_flores_sentences("eng_Latn", 256)
    fl_sw = load_flores_sentences("swh_Latn", 256)
    bl_en = load_belebele_items("eng_Latn", 200)
    bl_sw = load_belebele_items("swh_Latn", 200)
    assert len(fl_en) == 256 and len(fl_sw) == 256
    assert len(bl_en) == 200 and len(bl_sw) == 200
    print(f"[CPU-TEST] PASS! (same_cka={m_same['sw_en_base_cka']:.4f}, noise_cka={m_noise['sw_en_base_cka']:.4f}, lora_err={abs(exact-fast)/exact:.2e})")


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-test", action="store_true")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(PROJECT_ROOT / "reports" / "step1b_post_sft_sw8k"),
    )
    parser.add_argument(
        "--models",
        type=str,
        default="Base,G00,L24-Full,PCA32,Edge,Spread,MoFO,FFT",
        help="Comma-separated model names to run",
    )
    parser.add_argument(
        "--custom-model",
        action="append",
        default=[],
        help="Optional custom model spec 'NAME:KIND:PATH' where KIND is full or lora",
    )
    parser.add_argument("--n-flores", type=int, default=256)
    parser.add_argument("--n-belebele", type=int, default=200)
    parser.add_argument("--flores-bs", type=int, default=16)
    parser.add_argument("--belebele-bs", type=int, default=8)
    parser.add_argument("--force", action="store_true", help="Re-run even if cache exists")
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args()

    if args.cpu_test:
        run_cpu_test()
        return

    out_dir = Path(args.out_dir)
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    for spec in args.custom_model:
        parts = spec.split(":", 2)
        assert len(parts) == 3 and parts[1] in ("full", "lora"), f"Bad --custom-model: {spec}"
        c_name, c_kind, c_path = parts
        DEFAULT_MODELS[c_name] = {
            "path": c_path,
            "kind": c_kind,
            "group": "step2",
            "label_zh": c_name,
        }
    all_order = list(DEFAULT_MODELS.keys())

    if args.merge_only:
        merge_and_export(out_dir, all_order)
        return

    selected = [m.strip() for m in args.models.split(",") if m.strip()]
    for m_name in selected:
        if m_name not in DEFAULT_MODELS:
            raise ValueError(f"Unknown model {m_name}. Valid: {all_order}")
        p = Path(DEFAULT_MODELS[m_name]["path"])
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint path missing for {m_name}: {p}")

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_global = time.time()
    print(f"[Step 1B-Diag] Models to process: {selected}", flush=True)
    print(f"[Step 1B-Diag] CUDA available={torch.cuda.is_available()}, device_count={torch.cuda.device_count()}", flush=True)
    if torch.cuda.is_available():
        print(f"[Step 1B-Diag] GPU: {torch.cuda.get_device_name(0)}", flush=True)

    fl_en = load_flores_sentences("eng_Latn", args.n_flores)
    fl_sw = load_flores_sentences("swh_Latn", args.n_flores)
    bl_en = load_belebele_items("eng_Latn", args.n_belebele)
    bl_sw = load_belebele_items("swh_Latn", args.n_belebele)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    base_ref_path = cache_dir / "base_refs.pt"
    base_norms_path = cache_dir / "base_block_norms.json"
    base_sd_cpu: Optional[Dict[str, torch.Tensor]] = None

    def ensure_base_sd_cpu() -> Dict[str, torch.Tensor]:
        nonlocal base_sd_cpu
        if base_sd_cpu is None:
            print("[Step 1B-Diag] Loading Base CPU state_dict for exact weight-delta comparison...", flush=True)
            m_cpu = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL_PATH, torch_dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True
            )
            base_sd_cpu = {k: v.detach().cpu() for k, v in m_cpu.state_dict().items()}
            del m_cpu
            gc.collect()
        return base_sd_cpu

    # Step 1: Ensure Base references exist
    if not base_ref_path.exists() or not base_norms_path.exists() or ("Base" in selected and args.force):
        t0 = time.time()
        print("[Step 1B-Diag] Running Base model to build frozen reference tensors...", flush=True)
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_PATH, torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
        )
        base_model.eval()
        n_blocks = base_model.config.num_hidden_layers

        H_base_fl_en = extract_flores_hidden_states(base_model, tokenizer, fl_en, args.flores_bs)
        H_base_fl_sw = extract_flores_hidden_states(base_model, tokenizer, fl_sw, args.flores_bs)
        H_base_bl_en, bel_en_stats = extract_belebele_states_and_acc(base_model, tokenizer, bl_en, args.belebele_bs)
        H_base_bl_sw, bel_sw_stats = extract_belebele_states_and_acc(base_model, tokenizer, bl_sw, args.belebele_bs)

        base_sd_cpu = {k: v.detach().cpu() for k, v in base_model.state_dict().items()}
        base_block_norms = compute_base_block_norms(base_sd_cpu, n_blocks)
        with open(base_norms_path, "w", encoding="utf-8") as f:
            json.dump(base_block_norms, f, indent=2)

        torch.save(
            {
                "H_fl_en": torch.from_numpy(H_base_fl_en),
                "H_fl_sw": torch.from_numpy(H_base_fl_sw),
                "H_bl_en": torch.from_numpy(H_base_bl_en),
                "H_bl_sw": torch.from_numpy(H_base_bl_sw),
                "n_blocks": n_blocks,
            },
            base_ref_path,
        )

        # Save Base json entry
        layers_metrics = []
        for l_idx in range(n_blocks + 1):
            layers_metrics.append(
                compute_layer_diagnostics(
                    H_base_fl_en[l_idx],
                    H_base_fl_sw[l_idx],
                    H_base_fl_en[l_idx],
                    H_base_fl_sw[l_idx],
                    H_base_bl_en[l_idx],
                    H_base_bl_sw[l_idx],
                    H_base_bl_en[l_idx],
                    H_base_bl_sw[l_idx],
                )
            )
        zero_wd = {
            "block_attn_rel_delta": [0.0] * n_blocks,
            "block_mlp_rel_delta": [0.0] * n_blocks,
            "block_total_rel_delta": [0.0] * n_blocks,
            "embed_rel_delta": 0.0,
            "lm_head_rel_delta": 0.0,
        }
        base_entry = {
            "model": "Base",
            "path": BASE_MODEL_PATH,
            "kind": "full",
            "group": "base",
            "label_zh": DEFAULT_MODELS["Base"]["label_zh"],
            "n_flores": args.n_flores,
            "n_belebele": args.n_belebele,
            "belebele_en": bel_en_stats,
            "belebele_sw": bel_sw_stats,
            "weight_deltas": zero_wd,
            "layers": layers_metrics,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        with open(cache_dir / "Base.json", "w", encoding="utf-8") as f:
            json.dump(base_entry, f, indent=2, ensure_ascii=False)
        print(
            f"[Step 1B-Diag] Base done in {base_entry['elapsed_sec']}s | "
            f"Bel EN={bel_en_stats['logprob_acc']*100:.1f}%, SW={bel_sw_stats['logprob_acc']*100:.1f}% "
            f"(optA={bel_sw_stats['option_a_rate']*100:.1f}%)",
            flush=True,
        )
        del base_model
        torch.cuda.empty_cache()
        gc.collect()
    else:
        print(f"[Step 1B-Diag] Loading cached Base references from {base_ref_path}", flush=True)

    refs = torch.load(base_ref_path, map_location="cpu", weights_only=True)
    H_base_fl_en = refs["H_fl_en"].numpy()
    H_base_fl_sw = refs["H_fl_sw"].numpy()
    H_base_bl_en = refs["H_bl_en"].numpy()
    H_base_bl_sw = refs["H_bl_sw"].numpy()
    n_blocks = int(refs["n_blocks"])
    with open(base_norms_path, "r", encoding="utf-8") as f:
        base_block_norms = json.load(f)

    # Step 2: Process remaining models
    for m_name in selected:
        if m_name == "Base":
            continue
        cache_path = cache_dir / f"{m_name}.json"
        if cache_path.exists() and not args.force:
            print(f"[Step 1B-Diag] Skipping {m_name} (cached at {cache_path})", flush=True)
            continue

        cfg = DEFAULT_MODELS[m_name]
        t0 = time.time()
        print(f"\n[Step 1B-Diag] === Processing {m_name} ({cfg['kind']}) ===", flush=True)

        if cfg["kind"] == "lora":
            weight_deltas = compute_weight_deltas_from_lora(cfg["path"], base_block_norms, n_blocks)
            base_m = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL_PATH, torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
            )
            model = PeftModel.from_pretrained(base_m, cfg["path"])
            model = model.merge_and_unload()
            model.eval()
        else:
            model = AutoModelForCausalLM.from_pretrained(
                cfg["path"], torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
            )
            model.eval()
            sd_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            weight_deltas = compute_weight_deltas_from_full(sd_cpu, ensure_base_sd_cpu(), n_blocks)
            del sd_cpu

        H_fl_en = extract_flores_hidden_states(model, tokenizer, fl_en, args.flores_bs)
        H_fl_sw = extract_flores_hidden_states(model, tokenizer, fl_sw, args.flores_bs)
        H_bl_en, bel_en_stats = extract_belebele_states_and_acc(model, tokenizer, bl_en, args.belebele_bs)
        H_bl_sw, bel_sw_stats = extract_belebele_states_and_acc(model, tokenizer, bl_sw, args.belebele_bs)

        layers_metrics = []
        for l_idx in range(n_blocks + 1):
            layers_metrics.append(
                compute_layer_diagnostics(
                    H_fl_en[l_idx],
                    H_fl_sw[l_idx],
                    H_base_fl_en[l_idx],
                    H_base_fl_sw[l_idx],
                    H_bl_en[l_idx],
                    H_bl_sw[l_idx],
                    H_base_bl_en[l_idx],
                    H_base_bl_sw[l_idx],
                )
            )

        entry = {
            "model": m_name,
            "path": cfg["path"],
            "kind": cfg["kind"],
            "group": cfg["group"],
            "label_zh": cfg["label_zh"],
            "n_flores": args.n_flores,
            "n_belebele": args.n_belebele,
            "belebele_en": bel_en_stats,
            "belebele_sw": bel_sw_stats,
            "weight_deltas": weight_deltas,
            "layers": layers_metrics,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(entry, f, indent=2, ensure_ascii=False)

        mid_drift = float(np.mean([layers_metrics[i]["en_flores_rel_drift"] for i in range(13, 25)]))
        mid_ov = float(np.mean([layers_metrics[i]["sw_en_base_subspace_ov32"] for i in range(13, 25)]))
        mid_ret = float(np.mean([layers_metrics[i]["sw_en_base_retr1"] for i in range(13, 25)]))
        print(
            f"[Step 1B-Diag] {m_name} done in {entry['elapsed_sec']}s | "
            f"Mid(B12-23) EN_drift={mid_drift:.4f}, SW->BaseEN ov32={mid_ov:.4f}, retr1={mid_ret*100:.1f}% | "
            f"Bel SW={bel_sw_stats['logprob_acc']*100:.1f}% (optA={bel_sw_stats['option_a_rate']*100:.1f}%)",
            flush=True,
        )

        del model
        torch.cuda.empty_cache()
        gc.collect()

    merge_and_export(out_dir, all_order)
    print(f"\n[Step 1B-Diag] ALL DONE in {time.time() - t_global:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
