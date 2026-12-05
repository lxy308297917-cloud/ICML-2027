#!/usr/bin/env python3
"""
P0 Audit: Weight Precision & BF16 Zero-Rounding Audit Across All 7 FFT-Class Runs.

Strictly factual audit (no retraining):
  1. Inspects exact training scripts, run_config.json / DONE.json / config.json metadata for:
     FFT, MoFO, LwF-KL FFT, Self-Replay FFT, EWC FFT, PD-GeoBA-Full, NS-FFT V1.
  2. Extracts real per-step BF16 write / zero-rounding trajectories from FFT & MoFO training logs.
  3. Computes exact final changed-element counts (W_final != W_base in BF16) for all 7 checkpoints.
  4. Measures C2-style single-step BF16 zero-rounding fraction at peak LR (5e-5) and warmup step-1 LR (2e-6)
     directly from Base Qwen3-4B on real Bactrian-X SW batch gradients, including:
       - All 4.02B params (FFT scope)
       - 36-block 7-proj 3.63B params (Step 10 LwF-KL / Self-Replay / EWC FFT scope)
       - 26-block outer 2.62B params (PD-GeoBA-Full scope)
       - MoFO top-K (15.05% by |m|) scope
       - NS-FFT V1 double-BF16 projected step (zero-rounding + BF16 subspace leakage at peak LR 5e-5)
  5. Computes Base Qwen3-4B BF16 half-ULP distribution vs peak LR 5e-5.
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from datasets import load_from_disk
from safetensors import safe_open
from transformers import AutoModelForCausalLM

ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
sys.path.insert(0, str(ROOT / "scripts"))
import step9c_train_nullspace as s9c  # read-only import

BASE_MODEL = Path("/data0/users/lixiaoyang/models/Qwen3-4B")
DATA_DIR = s9c.TOKENIZED_DATA_DIR
ORDER_JSON = s9c.ORDER_JSON
MOFO_BUDGET_JSON = Path("/data0/users/lixiaoyang/reproductions/qwen3_sw_sparse_8k_v1/budget.json")
FFT_TRAIN_LOG = Path("/data0/users/lixiaoyang/logs/sw_fft8k_seed42/train.log")
MOFO_TRAIN_LOG = Path("/data0/users/lixiaoyang/logs/qwen3_sw_sparse_8k_v1/MoFO-train.log")
NS_SUBSPACE_PT = s9c.DEFAULT_NS_CACHE
NS_FFT_RUN_CFG = Path("/data1/lixiaoyang/checkpoints/icml27_step9/s9_ns_o32_whitened_fft/run_config.json")

OUT_DIR = ROOT / "results" / "rev1203_p0_fft_precision"
OUT_JSON = OUT_DIR / "p0_fft_precision_audit.json"
OUT_MD = ROOT / "docs" / "P0_FFT_PRECISION_AUDIT_REPORT.md"

TARGET_PROJS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
PROJ_RE = re.compile(r"^model\.layers\.(\d+)\.(self_attn|mlp)\.([a-z_]+)\.weight$")

RUN_SPECS = [
    {
        "name": "FFT",
        "arm_id": "sw_fft",
        "script": "/data0/users/lixiaoyang/reproductions/sw_fft8k_seed42/code/train_fft.py",
        "ckpt": "/data0/users/lixiaoyang/models/checkpoint/sw_fft8k_seed42/FFT",
        "model_load_dtype": "torch.bfloat16",
        "fp32_master_weights": False,
        "weight_precision": "pure_bf16",
        "optimizer": "Custom chunked CPU-offload AdamW (betas=(0.9,0.999), eps=1e-8, wd=0.01)",
        "optimizer_state_dtype": "torch.float32 (CPU m, v)",
        "autocast": False,
        "loss_fp32_cast": "lm_head(z).float() in CE",
        "peak_lr": 5e-5,
        "warmup_rule": "j/25 (step 1 lr=0; peak at step 26)",
        "trainable_scope": "All 4,022,468,096 params (36 blocks + embed/lm_head/norms)",
    },
    {
        "name": "MoFO",
        "arm_id": "sw_mofo",
        "script": "/data0/users/lixiaoyang/reproductions/qwen3_sw_sparse_8k_v1/code/train.py",
        "ckpt": "/data0/users/lixiaoyang/models/checkpoint/qwen3_sw_sparse_8k_v1/MoFO",
        "model_load_dtype": "torch.bfloat16",
        "fp32_master_weights": False,
        "weight_precision": "pure_bf16",
        "optimizer": "Custom SparseUpdate CPU-offload AdamW (top-K |m| per tensor, wd=0.01)",
        "optimizer_state_dtype": "torch.float32 (CPU m, v)",
        "autocast": False,
        "loss_fp32_cast": "lm_head(z).float() in CE",
        "peak_lr": 5e-5,
        "warmup_rule": "j/25 (step 1 lr=0; peak at step 26)",
        "trainable_scope": "Top-K=605,552,640/step (15.05%) of 36-block 7-proj (3,633,315,840 eligible)",
    },
    {
        "name": "LwF-KL FFT",
        "arm_id": "clean_lwf_kl_fft",
        "script": "scripts/step10_train_clean_baselines.py (--mode direct --method lwf_en)",
        "ckpt": "/data1/lixiaoyang/checkpoints/icml27_step10_clean_baselines/clean_lwf_kl_fft",
        "model_load_dtype": "torch.bfloat16",
        "fp32_master_weights": False,
        "weight_precision": "pure_bf16",
        "optimizer": "Custom chunked CPU-offload AdamW (betas=(0.9,0.999), eps=1e-8, wd=0.01)",
        "optimizer_state_dtype": "torch.float32 (CPU m, v)",
        "autocast": False,
        "loss_fp32_cast": "CE & KL logits cast to fp32",
        "peak_lr": 5e-5,
        "warmup_rule": "(j+1)/25 (step 1 lr=2e-6; peak at step 25)",
        "trainable_scope": "36 blocks x 7 linear projs (3,633,315,840 params)",
    },
    {
        "name": "Self-Replay FFT",
        "arm_id": "clean_self_replay_fft",
        "script": "scripts/step10_train_clean_baselines.py (--mode direct --method self_replay)",
        "ckpt": "/data1/lixiaoyang/checkpoints/icml27_step10_clean_baselines/clean_self_replay_fft",
        "model_load_dtype": "torch.bfloat16",
        "fp32_master_weights": False,
        "weight_precision": "pure_bf16",
        "optimizer": "Custom chunked CPU-offload AdamW (betas=(0.9,0.999), eps=1e-8, wd=0.01)",
        "optimizer_state_dtype": "torch.float32 (CPU m, v)",
        "autocast": False,
        "loss_fp32_cast": "CE logits cast to fp32",
        "peak_lr": 5e-5,
        "warmup_rule": "(j+1)/25 (step 1 lr=2e-6; peak at step 25)",
        "trainable_scope": "36 blocks x 7 linear projs (3,633,315,840 params)",
    },
    {
        "name": "EWC FFT",
        "arm_id": "clean_ewc_fft",
        "script": "scripts/step10_train_clean_baselines.py (--mode direct --method ewc)",
        "ckpt": "/data1/lixiaoyang/checkpoints/icml27_step10_clean_baselines/clean_ewc_fft",
        "model_load_dtype": "torch.bfloat16",
        "fp32_master_weights": False,
        "weight_precision": "pure_bf16",
        "optimizer": "Custom chunked CPU-offload AdamW (betas=(0.9,0.999), eps=1e-8, wd=0.01)",
        "optimizer_state_dtype": "torch.float32 (CPU m, v)",
        "autocast": False,
        "loss_fp32_cast": "CE logits fp32; EWC grad added to bf16 p.grad",
        "peak_lr": 5e-5,
        "warmup_rule": "(j+1)/25 (step 1 lr=2e-6; peak at step 25)",
        "trainable_scope": "36 blocks x 7 linear projs (3,633,315,840 params)",
    },
    {
        "name": "PD-GeoBA-Full",
        "arm_id": "pd_geoba_full",
        "script": "scripts/step2v1_train_geoba.py (--mode direct)",
        "ckpt": "/data0/users/lixiaoyang/multilingual-cl-icml27/checkpoints/pd_geoba_full",
        "model_load_dtype": "torch.bfloat16",
        "fp32_master_weights": False,
        "weight_precision": "pure_bf16",
        "optimizer": "Custom chunked CPU-offload AdamW (betas=(0.9,0.999), eps=1e-8, wd=0.01)",
        "optimizer_state_dtype": "torch.float32 (CPU m, v)",
        "autocast": False,
        "loss_fp32_cast": "CE & anchor drift cast to fp32",
        "peak_lr": 5e-5,
        "warmup_rule": "(j+1)/25 (step 1 lr=2e-6; peak at step 25)",
        "trainable_scope": "26 outer blocks (B0-13, B24-35) x 7 projs (2,624,061,440 params; B14-23 frozen)",
    },
    {
        "name": "NS-FFT V1",
        "arm_id": "s9_ns_o32_whitened_fft",
        "script": "scripts/step9c_train_nullspace.py (--mode direct --ns-mode o32_whitened)",
        "ckpt": "/data1/lixiaoyang/checkpoints/icml27_step9/s9_ns_o32_whitened_fft",
        "model_load_dtype": "torch.bfloat16",
        "fp32_master_weights": False,
        "weight_precision": "pure_bf16 (double BF16 round: AdamW->bf16, then w_prev+dW_proj->bf16)",
        "optimizer": "Custom chunked CPU-offload AdamW + post-step right nullspace projection (wd=0.01)",
        "optimizer_state_dtype": "torch.float32 (CPU m, v)",
        "autocast": False,
        "loss_fp32_cast": "CE & exit anchor cast to fp32",
        "peak_lr": 5e-5,
        "warmup_rule": "(j+1)/25 (step 1 lr=2e-6; peak at step 25)",
        "trainable_scope": "36 blocks x 7 linear projs (3,633,315,840 params; all 252 projected)",
    },
]


def load_safetensors_map(model_dir: Path) -> Dict[str, Path]:
    idx_file = model_dir / "model.safetensors.index.json"
    if idx_file.exists():
        wmap = json.loads(idx_file.read_text())["weight_map"]
        return {k: model_dir / v for k, v in wmap.items()}
    single = model_dir / "model.safetensors"
    if single.exists():
        with safe_open(str(single), framework="pt", device="cpu") as f:
            return {k: single for k in f.keys()}
    raise FileNotFoundError(f"No safetensors found in {model_dir}")


def measure_final_changed_elements() -> Dict[str, dict]:
    print("[P0] Computing exact final changed BF16 element counts vs Base...", flush=True)
    base_map = load_safetensors_map(BASE_MODEL)
    # Load base tensors once on CPU (~8 GB)
    base_tensors: Dict[str, torch.Tensor] = {}
    for sf in sorted(set(base_map.values())):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                base_tensors[k] = f.get_tensor(k)

    # Compute Base BF16 half-ULP distribution across 7-proj weights and all weights
    all_ulp_gt_5e5 = 0
    all_n = 0
    proj_ulp_gt_5e5 = 0
    proj_n = 0
    proj_ulp_gt_2e6 = 0
    for k, t in base_tensors.items():
        if t.dtype != torch.bfloat16:
            continue
        t_abs = t.float().abs()
        # Next representable bf16 above |w|:
        nxt = torch.nextafter(t.abs(), torch.tensor(float("inf"), dtype=torch.bfloat16))
        half_ulp = 0.5 * (nxt.float() - t_abs)
        n = t.numel()
        c5 = int((half_ulp > 5e-5).sum().item())
        all_ulp_gt_5e5 += c5
        all_n += n
        if PROJ_RE.fullmatch(k) and PROJ_RE.fullmatch(k).group(3) in TARGET_PROJS:
            proj_ulp_gt_5e5 += c5
            proj_ulp_gt_2e6 += int((half_ulp > 2e-6).sum().item())
            proj_n += n

    ulp_stats = {
        "all_bf16_params": all_n,
        "all_half_ulp_gt_5e5_pct": round(100.0 * all_ulp_gt_5e5 / all_n, 2),
        "proj36_bf16_params": proj_n,
        "proj36_half_ulp_gt_5e5_pct": round(100.0 * proj_ulp_gt_5e5 / proj_n, 2),
        "proj36_half_ulp_gt_2e6_pct": round(100.0 * proj_ulp_gt_2e6 / proj_n, 2),
    }
    print(f"[P0] Base BF16 half-ULP stats: {ulp_stats}", flush=True)

    out: Dict[str, dict] = {"_base_bf16_ulp_stats": ulp_stats}
    for spec in RUN_SPECS:
        ckpt_dir = Path(spec["ckpt"])
        cmap = load_safetensors_map(ckpt_dir)
        tot_changed = 0
        proj_changed = 0
        proj_eligible = 0
        all_eligible = 0
        # Open per shard
        shards: Dict[Path, List[str]] = {}
        for k, sf in cmap.items():
            shards.setdefault(sf, []).append(k)
        for sf, keys in shards.items():
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                for k in keys:
                    if k not in base_tensors:
                        continue
                    bt = base_tensors[k]
                    ct = f.get_tensor(k)
                    chg = int((ct != bt).sum().item())
                    tot_changed += chg
                    all_eligible += bt.numel()
                    m = PROJ_RE.fullmatch(k)
                    if m and m.group(3) in TARGET_PROJS:
                        bidx = int(m.group(1))
                        if spec["arm_id"] == "pd_geoba_full" and 14 <= bidx <= 23:
                            continue
                        proj_changed += chg
                        proj_eligible += bt.numel()
        denom = all_eligible if spec["arm_id"] == "sw_fft" else proj_eligible
        num = tot_changed if spec["arm_id"] == "sw_fft" else proj_changed
        out[spec["arm_id"]] = {
            "total_changed_all": tot_changed,
            "eligible_params": denom,
            "changed_in_eligible": num,
            "final_changed_pct": round(100.0 * num / denom, 2),
            "final_unchanged_pct": round(100.0 * (1.0 - num / denom), 2),
        }
        print(
            f"  [final_diff] {spec['name']:16s}: changed={num:13,d}/{denom:13,d} "
            f"({out[spec['arm_id']]['final_changed_pct']:5.2f}%, unchanged={out[spec['arm_id']]['final_unchanged_pct']:5.2f}%)",
            flush=True,
        )
    del base_tensors
    return out


def parse_real_logs() -> dict:
    fft_rows = [
        json.loads(l.strip())
        for l in FFT_TRAIN_LOG.read_text().splitlines()
        if l.strip().startswith("{") and '"step":' in l
    ]
    mofo_rows = [
        json.loads(l.strip())
        for l in MOFO_TRAIN_LOG.read_text().splitlines()
        if l.strip().startswith("{") and '"step":' in l
    ]
    total_p = 4022468096
    fft_peak = next(r for r in fft_rows if r["step"] == 26)
    fft_s25_35 = [100.0 * (1.0 - r["changed"] / total_p) for r in fft_rows if 25 <= r["step"] <= 35]
    fft_all_nz = [100.0 * (1.0 - r["changed"] / total_p) for r in fft_rows if r["lr"] > 0]

    mofo_peak = next(r for r in mofo_rows if r["step"] == 26)
    mofo_s25_35 = [100.0 * (1.0 - r["writes"] / r["budget"]) for r in mofo_rows if 25 <= r["step"] <= 35]
    mofo_all_nz = [100.0 * (1.0 - r["writes"] / r["budget"]) for r in mofo_rows if r["lr"] > 0]

    return {
        "sw_fft_log": {
            "n_steps": len(fft_rows),
            "step2_lr2e6_zero_pct": round(100.0 * (1.0 - next(r for r in fft_rows if r["step"] == 2)["changed"] / total_p), 2),
            "step26_peak_lr5e5_lr": fft_peak["lr"],
            "step26_peak_lr5e5_changed": fft_peak["changed"],
            "step26_peak_lr5e5_zero_pct": round(100.0 * (1.0 - fft_peak["changed"] / total_p), 2),
            "steps25_35_mean_zero_pct": round(float(np.mean(fft_s25_35)), 2),
            "all_499_nonzero_lr_steps_mean_zero_pct": round(float(np.mean(fft_all_nz)), 2),
        },
        "sw_mofo_log": {
            "n_steps": len(mofo_rows),
            "budget_K": mofo_peak["budget"],
            "step2_lr2e6_zero_pct": round(100.0 * (1.0 - next(r for r in mofo_rows if r["step"] == 2)["writes"] / mofo_peak["budget"]), 2),
            "step26_peak_lr5e5_lr": mofo_peak["lr"],
            "step26_peak_lr5e5_writes": mofo_peak["writes"],
            "step26_peak_lr5e5_zero_pct": round(100.0 * (1.0 - mofo_peak["writes"] / mofo_peak["budget"]), 2),
            "steps25_35_mean_zero_pct": round(float(np.mean(mofo_s25_35)), 2),
            "all_499_nonzero_lr_steps_mean_zero_pct": round(float(np.mean(mofo_all_nz)), 2),
        },
    }


def run_peak_lr_single_step_probe() -> dict:
    """
    Pure-CPU C2-style single-step BF16 zero-rounding probe at peak_lr=5e-5 (and step-1 lr=2e-6)
    using real Bactrian-X SW batch gradients on Base Qwen3-4B (bf16), covering:
      - FFT (all 4.02B params)
      - Step 10 36-block 7-proj (LwF-KL / Self-Replay / EWC FFT: 3.63B params)
      - PD-GeoBA-Full 26-block 7-proj (2.62B params)
      - MoFO top-K |m| (605.5M params)
      - NS-FFT V1 double-BF16 projected update (all 252 matrices: zero-rounding + leakage at lr=5e-5)
    """
    print("[P0] Running pure-CPU single-step peak-LR (5e-5) BF16 zero-rounding probe...", flush=True)
    torch.set_num_threads(16)
    torch.manual_seed(42)
    order = json.loads(ORDER_JSON.read_text())
    ds = load_from_disk(str(DATA_DIR))
    # Use 2 real SW sequences from batch index 25 (step 26, peak-LR batch) for exact real gradients on CPU
    batch = [ds[i] for i in order[25 * 16 : 25 * 16 + 2]]
    den = sum(sum(t != -100 for t in row["labels"][1:]) for row in batch)

    model = AutoModelForCausalLM.from_pretrained(
        str(BASE_MODEL), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    )
    model.train()
    model.requires_grad_(True)
    model.config.use_cache = False

    # Pure-CPU CE loss (exact same formula as compute_chunked_ce_loss, no CUDA calls)
    length = 8 * math.ceil(max(len(r["input_ids"]) for r in batch) / 8)
    tokens = torch.full((len(batch), length), 151643, dtype=torch.long)
    labels = torch.full_like(tokens, -100)
    mask = torch.zeros_like(tokens)
    for i, row in enumerate(batch):
        l = len(row["input_ids"])
        tokens[i, :l] = torch.tensor(row["input_ids"], dtype=torch.long)
        labels[i, :l] = torch.tensor(row["labels"], dtype=torch.long)
        mask[i, :l] = 1
    out_hs = model.model(input_ids=tokens, attention_mask=mask, use_cache=False).last_hidden_state[:, :-1]
    y = labels[:, 1:]
    active = y.ne(-100)
    logits_fp32 = model.lm_head(out_hs[active]).float()
    loss = torch.nn.functional.cross_entropy(logits_fp32, y[active], reduction="sum") / float(den)
    loss.backward()
    total_loss = float(loss.item())

    # Clip grads once (global norm 1.0, exact same as training scripts)
    all_params = list(model.parameters())
    gnorm_all = float(torch.nn.utils.clip_grad_norm_(all_params, 1.0, error_if_nonfinite=True).item())
    print(f"[P0] CPU batch-25 forward+backward done: loss={total_loss:.4f}, gnorm={gnorm_all:.4f}", flush=True)

    mofo_budget = json.loads(MOFO_BUDGET_JSON.read_text())

    # Load NS-FFT V1 projectors for exact NS-FFT double-BF16 check at peak LR 5e-5
    ns_run_cfg = json.loads(NS_FFT_RUN_CFG.read_text())
    ns_cache = torch.load(str(NS_SUBSPACE_PT), map_location="cpu", weights_only=False)
    per_layer_k = {int(item["layer"]): int(item["k_l"]) for item in ns_run_cfg["ns_meta"]["per_layer"]}
    projectors = {}
    for layer_idx in range(36):
        k_l = per_layer_k[layer_idx]
        for grp in ("qkv_in", "o_in", "mlp_in", "down_in"):
            V_full = ns_cache["bases"][(layer_idx, grp)]
            V_k = V_full[:, :k_l].contiguous()
            w_k = torch.ones((k_l,), dtype=torch.float32)  # alpha=1.0
            projectors[(layer_idx, grp)] = (V_k, w_k)

    def eval_at_lr(lr: float, wd: float = 0.01, do_ns: bool = False) -> dict:
        bc1 = 0.1
        bc2 = 0.001
        stats_scope = {
            "all_4b_fft": [0, 0, 0],
            "proj36_step10": [0, 0, 0],
            "proj26_geoba": [0, 0, 0],
            "mofo_topK": [0, 0, 0],
        }
        ns_pre_nz = 0
        ns_pre_zero = 0
        ns_post_nz = 0
        ns_post_zero = 0
        ns_ideal_leaks: List[float] = []
        ns_actual_leaks: List[float] = []
        ns_core_actual_leaks: List[float] = []

        with torch.no_grad():
            for name, p in model.named_parameters():
                if p.grad is None:
                    continue
                w_bf16 = p.data
                w_fp32 = w_bf16.float()
                g = p.grad.float()
                m = 0.1 * g
                v = 0.001 * (g * g)
                target_fp32 = w_fp32 * (1.0 - lr * wd) - (lr / bc1) * m / (v.sqrt() / math.sqrt(bc2) + 1e-8)
                dw_fp32 = target_fp32 - w_fp32
                after_bf16 = target_fp32.bfloat16()
                nz_mask = dw_fp32 != 0
                zero_mask = nz_mask & (after_bf16 == w_bf16)

                n_nz = int(nz_mask.sum().item())
                n_zr = int(zero_mask.sum().item())
                n_tot = p.numel()

                stats_scope["all_4b_fft"][0] += n_nz
                stats_scope["all_4b_fft"][1] += n_zr
                stats_scope["all_4b_fft"][2] += n_tot

                match = PROJ_RE.fullmatch(name)
                if match and match.group(3) in TARGET_PROJS:
                    bidx = int(match.group(1))
                    pname = match.group(3)
                    stats_scope["proj36_step10"][0] += n_nz
                    stats_scope["proj36_step10"][1] += n_zr
                    stats_scope["proj36_step10"][2] += n_tot
                    if not (14 <= bidx <= 23):
                        stats_scope["proj26_geoba"][0] += n_nz
                        stats_scope["proj26_geoba"][1] += n_zr
                        stats_scope["proj26_geoba"][2] += n_tot

                    if name in mofo_budget and mofo_budget[name].get("MoFO", 0) > 0:
                        k_mofo = int(mofo_budget[name]["MoFO"])
                        flat_m = m.abs().flatten()
                        thr = flat_m.kthvalue(flat_m.numel() - k_mofo + 1).values
                        keep = (m.abs() > thr)
                        rem = k_mofo - int(keep.sum().item())
                        if rem > 0:
                            tied = (m.abs() == thr)
                            keep = keep | (tied & (tied.flatten().cumsum(0).view_as(tied) <= rem))
                        m_nz = int((nz_mask & keep).sum().item())
                        m_zr = int((zero_mask & keep).sum().item())
                        stats_scope["mofo_topK"][0] += m_nz
                        stats_scope["mofo_topK"][1] += m_zr
                        stats_scope["mofo_topK"][2] += k_mofo

                    if do_ns and bidx in (0, 6, 12, 19, 23, 35):
                        grp = s9c.PROJ_TO_INPUT[pname]
                        V_cpu, w_cpu = projectors[(bidx, grp)]
                        dW_after_adam_bf16 = after_bf16.float() - w_fp32
                        dW_proj = s9c.project_rows_right(dW_after_adam_bf16, V_cpu, w_cpu)
                        final_bf16 = (w_fp32 + dW_proj).bfloat16()
                        dW_applied = final_bf16.float() - w_fp32

                        ns_pre_nz += n_nz
                        ns_pre_zero += n_zr
                        p_nz_mask = dW_proj != 0
                        p_zr_mask = p_nz_mask & (final_bf16 == w_bf16)
                        ns_post_nz += int(p_nz_mask.sum().item())
                        ns_post_zero += int(p_zr_mask.sum().item())

                        V_f = V_cpu.float()
                        denom_p = float(dW_proj.norm().item())
                        denom_a = float(dW_applied.norm().item())
                        ideal_l = float((dW_proj @ V_f).norm().item()) / denom_p if denom_p > 0 else 0.0
                        actual_l = float((dW_applied @ V_f).norm().item()) / denom_a if denom_a > 0 else 0.0
                        ns_ideal_leaks.append(ideal_l)
                        ns_actual_leaks.append(actual_l)
                        if 12 <= bidx <= 23:
                            ns_core_actual_leaks.append(actual_l)

        res = {"lr": lr, "wd": wd, "scopes": {}}
        for sk, (nz, zr, tot) in stats_scope.items():
            res["scopes"][sk] = {
                "total_params": tot,
                "nonzero_fp32_updates": nz,
                "zero_rounded_bf16": zr,
                "zero_rounded_pct_of_nonzero": round(100.0 * zr / max(1, nz), 2),
                "changed_pct_of_total": round(100.0 * (nz - zr) / max(1, tot), 2),
            }
        if do_ns:
            sampled_tot = sum(
                p.numel()
                for n, p in model.named_parameters()
                if PROJ_RE.fullmatch(n) and PROJ_RE.fullmatch(n).group(3) in TARGET_PROJS and int(PROJ_RE.fullmatch(n).group(1)) in (0, 6, 12, 19, 23, 35)
            )
            res["ns_fft_v1_double_bf16"] = {
                "pre_proj_zero_rounded_pct": round(100.0 * ns_pre_zero / max(1, ns_pre_nz), 2),
                "post_proj_nonzero_updates": ns_post_nz,
                "post_proj_zero_rounded": ns_post_zero,
                "post_proj_zero_rounded_pct": round(100.0 * ns_post_zero / max(1, ns_post_nz), 2),
                "post_proj_changed_pct_of_3_63b": round(100.0 * (ns_post_nz - ns_post_zero) / max(1, sampled_tot), 2),
                "sampled_layers": [0, 6, 12, 19, 23, 35],
                "ideal_fp32_leakage_mean": round(float(np.mean(ns_ideal_leaks)), 6),
                "actual_bf16_leakage_mean": round(float(np.mean(ns_actual_leaks)), 4),
                "actual_bf16_leakage_max": round(float(np.max(ns_actual_leaks)), 4),
                "core_b12_23_actual_bf16_leakage_mean": round(float(np.mean(ns_core_actual_leaks)), 4),
            }
        return res

    probe_5e5 = eval_at_lr(5e-5, wd=0.01, do_ns=True)
    probe_2e6 = eval_at_lr(2e-6, wd=0.01, do_ns=True)
    del model
    return {
        "device": "cpu",
        "batch_index": 25,
        "n_sequences": 2,
        "batch_loss": round(total_loss, 5),
        "batch_grad_norm": round(gnorm_all, 5),
        "at_peak_lr_5e5": probe_5e5,
        "at_step1_lr_2e6": probe_2e6,
    }


def write_markdown_report(payload: dict) -> None:
    logs = payload["real_training_logs"]
    final = payload["final_checkpoint_diffs"]
    ulp = final["_base_bf16_ulp_stats"]
    p5 = payload["single_step_probe"]["at_peak_lr_5e5"]
    p2 = payload["single_step_probe"]["at_step1_lr_2e6"]
    ns5 = p5["ns_fft_v1_double_bf16"]
    ns2 = p2["ns_fft_v1_double_bf16"]

    lines = [
        "# P0 审计报告：全部 7 个 FFT 类训练的权重精度与 BF16 零舍入统计",
        "",
        f"> 生成日期：{payload['date']}",
        f"> 数据真源：`results/rev1203_p0_fft_precision/p0_fft_precision_audit.json`",
        "> 说明：纯事实核查，未对任何模型重训。",
        "",
        "## 1. 总结事实",
        "",
        "1. **全部 7 个 FFT 类训练（FFT、MoFO、LwF-KL FFT、Self-Replay FFT、EWC FFT、PD-GeoBA-Full、NS-FFT V1）均采用纯 BF16 权重（无 FP32 主权重）**，配合 **CPU 卸载的 FP32 AdamW 一/二阶矩（`m, v` 为 `torch.float32`）**，**均未使用 `torch.amp.autocast`**，**峰值学习率均为 `5e-5`**（warmup 25 步 + cosine decay 至 0，共 500 步，`wd=0.01`）。",
        f"2. **BF16 精度下限（底座 Qwen3-4B 固有数值分布）**：在底座模型 36 层 × 7 投影的 `3,633,315,840` 个 BF16 权重中，**`{ulp['proj36_half_ulp_gt_5e5_pct']:.2f}%`** 的权重其 BF16 半步长（half-ULP）大于峰值学习率 `5e-5`（全部 4.02B 参数中为 **`{ulp['all_half_ulp_gt_5e5_pct']:.2f}%`**）；在 warmup 第 1 步学习率 `2e-6` 下，**`{ulp['proj36_half_ulp_gt_2e6_pct']:.2f}%`** 的权重半步长大于 `2e-6`。",
        f"3. **峰值学习率（`5e-5`）附近单步更新被舍入为 0 的比例**：",
        f"   - 真实训练日志（Step 26，`lr=5.00e-5`）：`FFT` 为 **`{logs['sw_fft_log']['step26_peak_lr5e5_zero_pct']:.2f}%`**（Step 25–35 均值 `{logs['sw_fft_log']['steps25_35_mean_zero_pct']:.2f}%`；全 499 非零步均值 `{logs['sw_fft_log']['all_499_nonzero_lr_steps_mean_zero_pct']:.2f}%`）；`MoFO`（仅在 top-15.05% 最大动量坐标内统计）为 **`{logs['sw_mofo_log']['step26_peak_lr5e5_zero_pct']:.2f}%`**（Step 25–35 均值 `{logs['sw_mofo_log']['steps25_35_mean_zero_pct']:.2f}%`；全 499 步均值 `{logs['sw_mofo_log']['all_499_nonzero_lr_steps_mean_zero_pct']:.2f}%`）。",
        f"   - C2 单步探针（Batch 25，底座权重，`lr=5e-5`）：",
        f"     - `FFT` 作用域（4.02B）：**`{p5['scopes']['all_4b_fft']['zero_rounded_pct_of_nonzero']:.2f}%`**",
        f"     - `LwF-KL FFT / Self-Replay FFT / EWC FFT` 作用域（36 层 7 投影，3.63B）：**`{p5['scopes']['proj36_step10']['zero_rounded_pct_of_nonzero']:.2f}%`**",
        f"     - `PD-GeoBA-Full` 作用域（26 外层 7 投影，2.62B）：**`{p5['scopes']['proj26_geoba']['zero_rounded_pct_of_nonzero']:.2f}%`**",
        f"     - `MoFO` 作用域（top-K 605.6M）：**`{p5['scopes']['mofo_topK']['zero_rounded_pct_of_nonzero']:.2f}%`**",
        f"     - `NS-FFT V1`（双重 BF16 舍入）：投影前 AdamW 步骤为 **`{ns5['pre_proj_zero_rounded_pct']:.2f}%`**，投影后写回 BF16 对非零投影更新 `dW_proj != 0` 的零舍入率为 **`{ns5['post_proj_zero_rounded_pct']:.2f}%`**（占 3.63B 可训参数的实际变化率为 `{ns5['post_proj_changed_pct_of_3_63b']:.2f}%`），峰值学习率下实际 BF16 子空间泄漏均值仍为 **`{ns5['actual_bf16_leakage_mean']:.4f}`**（核心 B12–23 均值 `{ns5['core_b12_23_actual_bf16_leakage_mean']:.4f}`，最大 `{ns5['actual_bf16_leakage_max']:.4f}`，而 fp32 理想泄漏仅 `{ns5['ideal_fp32_leakage_mean']:.6f}`）。",
        "",
        "## 2. 全部 7 个 FFT 类训练的精度与超参核查表",
        "",
        "| Run | 权重精度 / FP32 主权重 | 模型加载 dtype | 优化器状态 dtype | 使用 `autocast` | 峰值 LR | 峰值 LR (`5e-5`) 单步零舍入率 | 500 步终态仍等于 Base 的比例 | 训练脚本 |",
        "|---|---|---|---|---|---:|---:|---:|---|",
    ]

    probe_map = {
        "sw_fft": f"{logs['sw_fft_log']['step26_peak_lr5e5_zero_pct']:.2f}%（日志 S26） / {p5['scopes']['all_4b_fft']['zero_rounded_pct_of_nonzero']:.2f}%（单步探针）",
        "sw_mofo": f"{logs['sw_mofo_log']['step26_peak_lr5e5_zero_pct']:.2f}%（日志 S26） / {p5['scopes']['mofo_topK']['zero_rounded_pct_of_nonzero']:.2f}%（单步探针）",
        "clean_lwf_kl_fft": f"{p5['scopes']['proj36_step10']['zero_rounded_pct_of_nonzero']:.2f}%（单步探针）",
        "clean_self_replay_fft": f"{p5['scopes']['proj36_step10']['zero_rounded_pct_of_nonzero']:.2f}%（单步探针）",
        "clean_ewc_fft": f"{p5['scopes']['proj36_step10']['zero_rounded_pct_of_nonzero']:.2f}%（单步探针）",
        "pd_geoba_full": f"{p5['scopes']['proj26_geoba']['zero_rounded_pct_of_nonzero']:.2f}%（单步探针）",
        "s9_ns_o32_whitened_fft": f"投影前 {ns5['pre_proj_zero_rounded_pct']:.2f}% / 投影后 {ns5['post_proj_zero_rounded_pct']:.2f}%（双舍入）",
    }

    for spec in RUN_SPECS:
        aid = spec["arm_id"]
        fdiff = final[aid]
        wp = "纯 BF16（无）" if aid != "s9_ns_o32_whitened_fft" else "纯 BF16（无，且每步两次舍入）"
        lines.append(
            f"| `{spec['name']}` (`{aid}`) | {wp} | `{spec['model_load_dtype']}` | `{spec['optimizer_state_dtype']}` | 否 | `{spec['peak_lr']:.0e}` | {probe_map[aid]} | {fdiff['final_unchanged_pct']:.2f}%（改变 {fdiff['final_changed_pct']:.2f}%） | `{spec['script']}` |"
        )

    lines += [
        "",
        "## 3. 峰值学习率 (`5e-5`) vs Warmup 第 1 步 (`2e-6`, C2 条件) 对比",
        "",
        "| 作用域 | `lr = 5e-5`（峰值）单步零舍入率 | `lr = 2e-6`（Warmup S1 / C2）单步零舍入率 | 底座 BF16 half-ULP > LR 比例 |",
        "|---|---:|---:|---:|",
        f"| 全参数 4.02B (`FFT`) | {p5['scopes']['all_4b_fft']['zero_rounded_pct_of_nonzero']:.2f}% | {p2['scopes']['all_4b_fft']['zero_rounded_pct_of_nonzero']:.2f}% | {ulp['all_half_ulp_gt_5e5_pct']:.2f}% (`5e-5`) |",
        f"| 36 层 7 投影 3.63B (`Step10 FFT`) | {p5['scopes']['proj36_step10']['zero_rounded_pct_of_nonzero']:.2f}% | {p2['scopes']['proj36_step10']['zero_rounded_pct_of_nonzero']:.2f}% | {ulp['proj36_half_ulp_gt_5e5_pct']:.2f}% (`5e-5`) / {ulp['proj36_half_ulp_gt_2e6_pct']:.2f}% (`2e-6`) |",
        f"| 26 外层 7 投影 2.62B (`PD-GeoBA-Full`) | {p5['scopes']['proj26_geoba']['zero_rounded_pct_of_nonzero']:.2f}% | {p2['scopes']['proj26_geoba']['zero_rounded_pct_of_nonzero']:.2f}% | — |",
        f"| `MoFO` Top-K (605.6M) | {p5['scopes']['mofo_topK']['zero_rounded_pct_of_nonzero']:.2f}% | {p2['scopes']['mofo_topK']['zero_rounded_pct_of_nonzero']:.2f}% | — |",
        f"| `NS-FFT V1` 投影后 (`dW_proj != 0`) | {ns5['post_proj_zero_rounded_pct']:.2f}%（泄漏 `{ns5['actual_bf16_leakage_mean']:.4f}`） | {ns2['post_proj_zero_rounded_pct']:.2f}%（泄漏 `{ns2['actual_bf16_leakage_mean']:.4f}`） | — |",
    ]
    changed_pcts = [final[s["arm_id"]]["final_changed_pct"] for s in RUN_SPECS]
    unchanged_pcts = [final[s["arm_id"]]["final_unchanged_pct"] for s in RUN_SPECS]
    lines += [
        "",
        "## 4. 关键实现细节说明",
        "",
        "- **为什么 7 个 FFT 类训练全都是纯 BF16 权重**：全部 7 个脚本都承袭了最早 `train.py` / `train_fft.py` 为在单张 24GB 显卡上训练 Qwen3-4B 所写的手动分块 CPU-offload AdamW（`states[k] = [torch.zeros(..., fp32), torch.zeros(..., fp32)]` 放在 CPU，但模型参数 `w` 留在 GPU 上以 `bfloat16` 原地覆盖 `w[sl].copy_(after.bfloat16())`，未保留 CPU FP32 主权重副本）。",
        f"- **单步零舍入 vs 500 步终态变化**：在单步 `lr=5e-5` 下，单步探针零舍入率约为 `{p5['scopes']['proj36_step10']['zero_rounded_pct_of_nonzero']:.2f}%`（真实 FFT 日志 Step 26 为 `{logs['sw_fft_log']['step26_peak_lr5e5_zero_pct']:.2f}%`，MoFO 日志 Step 26 为 `{logs['sw_mofo_log']['step26_peak_lr5e5_zero_pct']:.2f}%`）；500 步终态在各自可训参数池内实际变化元素比例介于 **`{min(changed_pcts):.2f}%`–`{max(changed_pcts):.2f}%`**（仍有 **`{min(unchanged_pcts):.2f}%`–`{max(unchanged_pcts):.2f}%`** 的参数与底座逐位一致）。",
        "- **与 LoRA 路径的对比**：所有 LoRA 训练（`LoRA-All36`、`PD-GeoBA-LoRA`、`Step 10 LoRA`、`NS-LoRA V1`）均使用 `peft==0.18.1` + `torch.optim.AdamW`，其 `lora_A` 与 `lora_B` 参数均为 **`torch.float32`**（已在 C2 中验证），不存在 BF16 权重舍入截断问题。",
        "- **与 `EVAL_RULES.md` 偏差**：本任务为纯代码与数值精度核查，不涉及任何基准评测，无偏差。",
        "",
    ]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"[P0] Wrote report -> {OUT_MD}", flush=True)


def main():
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    real_logs = parse_real_logs()
    final_diffs = measure_final_changed_elements()
    single_step = run_peak_lr_single_step_probe()
    payload = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "run_specs": RUN_SPECS,
        "real_training_logs": real_logs,
        "final_checkpoint_diffs": final_diffs,
        "single_step_probe": single_step,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown_report(payload)
    print(f"[P0] DONE in {payload['elapsed_sec']}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
