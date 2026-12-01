#!/usr/bin/env python3
"""
Step 9C-2: Null-Space Projected Multilingual Fine-Tuning Prototype Trainer (LoRA & FFT).
Zero hard-frozen layers (all 36 blocks open!) with exact apples-to-apples data, order,
CE loss, LR schedule, and LoRA/FFT hyperparameters matching Step 5 / Table 2A & 2B.

Supported null-space modes (--ns-mode):
  - none:           Standard unconstrained LoRA / FFT.
  - uniform_ridge:  Classic AlphaEdit / Ridge null-space across all layers:
                    w_i = sigma_i^2 / (sigma_i^2 + beta * sigma_1^2).
  - o32_whitened:   OUR O_32(l)-guided equal-weight whitened orthogonal null-space:
                    k_l = round(k_min + (k_max - k_min) * norm_O32(l)), w_i = 1 for i < k_l.

Optional exit-layer subspace anchor (--subspace-anchor-exit):
  - Single exit layer B_{L-1} decomposed drift inside EN's Top-32 whitened semantic
    subspace U_exit_32 (full weight on d_sub + orth_ratio * d_orth), Primal-Dual controlled.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_from_disk
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
BASE_MODEL_DIR = Path("/data0/users/lixiaoyang/models/Qwen3-4B")
TOKENIZED_DATA_DIR = Path(
    "/data0/users/lixiaoyang/reproductions/s3_functional_space_20261116/inputs/sft8k-v1/sw_train_tokenized/train"
)
ORDER_JSON = Path("/data0/users/lixiaoyang/reproductions/qwen3_sw_sparse_8k_v1/order.json")
AUX_ANCHOR_JSONL = Path("/data0/users/lixiaoyang/reproductions/s3_task_sensitive_keep_v1/assets/space-v3/rows.jsonl")
DEFAULT_NS_CACHE = Path("/data1/lixiaoyang/checkpoints/icml27_step9_cache/qwen3_4b_en_subspaces.pt")

TARGET_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
PROJ_TO_INPUT = {
    "q_proj": "qkv_in",
    "k_proj": "qkv_in",
    "v_proj": "qkv_in",
    "o_proj": "o_in",
    "gate_proj": "mlp_in",
    "up_proj": "mlp_in",
    "down_proj": "down_in",
}
DIRECT_PROJ_RE = re.compile(r"^model\.layers\.(\d+)\.(self_attn|mlp)\.(\w+_proj)\.weight$")
LORA_A_RE = re.compile(r"model\.layers\.(\d+)\.(self_attn|mlp)\.(\w+_proj)\.lora_A\.default\.weight$")


def _get_inner_transformer(model):
    if hasattr(model, "peft_config"):
        base_causal = model.base_model.model
        return base_causal.model, base_causal.lm_head
    return model.model, model.lm_head


def cosine_warmup_lr(step_idx_0: int, peak_lr: float, warmup_steps: int, total_steps: int) -> float:
    if step_idx_0 < warmup_steps:
        return peak_lr * ((step_idx_0 + 1) / float(max(1, warmup_steps)))
    progress = (step_idx_0 - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return peak_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def compute_chunked_ce_loss(model, batch: List[dict], denom_tokens: int, pad_token_id: int) -> torch.Tensor:
    length = 8 * math.ceil(max(len(r["input_ids"]) for r in batch) / 8)
    tokens = torch.full((len(batch), length), pad_token_id, dtype=torch.long)
    labels = torch.full_like(tokens, -100)
    mask = torch.zeros_like(tokens)
    for i, row in enumerate(batch):
        l = len(row["input_ids"])
        tokens[i, :l] = torch.tensor(row["input_ids"], dtype=torch.long)
        labels[i, :l] = torch.tensor(row["labels"], dtype=torch.long)
        mask[i, :l] = 1

    inner, lm_head = _get_inner_transformer(model)
    states = inner(
        input_ids=tokens.cuda(non_blocking=True),
        attention_mask=mask.cuda(non_blocking=True),
        use_cache=False,
    ).last_hidden_state[:, :-1]
    y = labels[:, 1:].cuda(non_blocking=True)
    active = y.ne(-100)
    x = states[active]
    y = y[active]

    def chunk_fn(z, t):
        return F.cross_entropy(lm_head(z).float(), t, reduction="sum")

    total = sum(
        checkpoint(chunk_fn, h, t, use_reentrant=False)
        for h, t in zip(x.split(128), y.split(128))
    )
    return total / float(denom_tokens)


def _read_exit_state(model, row: dict, exit_layer: int) -> torch.Tensor:
    inner, _ = _get_inner_transformer(model)
    device = next(inner.parameters()).device
    ids = torch.tensor([row["input_ids"]], device=device, dtype=torch.long)
    positions = [row["positions"][s] for s in row["answer_prediction_slots"]]
    saved = {}

    def hook(_mod, _inp, out):
        t = out[0] if isinstance(out, tuple) else out
        saved["h"] = t[0, positions, :]

    h = inner.layers[exit_layer].register_forward_hook(hook)
    try:
        inner(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    finally:
        h.remove()
    return saved["h"]


def compute_and_backward_exit_subspace_anchor(
    model,
    rows: List[dict],
    refs: List[torch.Tensor],
    exit_layer: int,
    u_exit_gpu: torch.Tensor,  # (D, 32) float32
    lam: float,
    orth_ratio: float = 0.1,
) -> Tuple[float, float]:
    """
    Principal-subspace decomposed exit drift:
      delta = c - r = delta_par + delta_orth
      d_sub  = ||delta_par||_F^2 / ||r_par||_F^2   (inside EN Top-32 whitened subspace)
      d_orth = ||delta_orth||_F^2 / ||r_orth||_F^2 (orthogonal complement)
    """
    n = float(len(rows))
    flags = [(m, m.training) for m in model.modules()]
    model.eval()
    sub_sum = 0.0
    orth_sum = 0.0
    try:
        for row, ref in zip(rows, refs):
            c = _read_exit_state(model, row, exit_layer).float()  # (S, D)
            r = ref.to(c.device, dtype=torch.float32)
            delta = c - r
            # Project onto U_exit_32
            d_coeff = delta @ u_exit_gpu  # (S, 32)
            r_coeff = r @ u_exit_gpu      # (S, 32)
            d_par_sq = d_coeff.square().sum()
            r_par_sq = r_coeff.square().sum().clamp_min(1e-12)
            d_tot_sq = delta.square().sum()
            r_tot_sq = r.square().sum().clamp_min(1e-12)
            d_orth_sq = (d_tot_sq - d_par_sq).clamp_min(0.0)
            r_orth_sq = (r_tot_sq - r_par_sq).clamp_min(1e-12)

            d_sub = d_par_sq / r_par_sq
            d_orth = d_orth_sq / r_orth_sq
            sub_sum += float(d_sub.detach().item())
            orth_sum += float(d_orth.detach().item())
            loss_i = (lam / n) * (d_sub + orth_ratio * d_orth)
            loss_i.backward()
    finally:
        for m, f in flags:
            m.training = f
    return sub_sum / n, orth_sum / n


def build_projectors(cache: dict, args) -> Tuple[Dict[tuple, Tuple[torch.Tensor, torch.Tensor]], dict]:
    """
    Returns dict mapping (layer_idx, input_group) -> (V_cpu_fp16 (D, r_eff), w_cpu_fp32 (r_eff,))
    where projector is P = I - V diag(w) V^T.
    """
    L = cache["n_layers"]
    o32 = np.array(cache["o32_curve"], dtype=np.float64)
    o_min, o_max = float(o32.min()), float(o32.max())
    s_norm = np.clip((o32 - o_min) / max(o_max - o_min, 1e-8), 0.0, 1.0)

    projectors: Dict[tuple, Tuple[torch.Tensor, torch.Tensor]] = {}
    meta_per_layer = []
    for b in range(L):
        if args.ns_mode == "o32_whitened":
            k_l = int(round(args.k_min + (args.k_max - args.k_min) * float(s_norm[b])))
            k_l = max(1, min(k_l, cache["rank"]))
            meta_per_layer.append({"layer": b, "o32": round(float(o32[b]), 4), "s_norm": round(float(s_norm[b]), 4), "k_l": k_l})
            for grp in ("qkv_in", "o_in", "mlp_in", "down_in"):
                V = cache["bases"][(b, grp)][:, :k_l].contiguous()  # (D, k_l) fp16 on CPU
                w = torch.ones((k_l,), dtype=torch.float32) * float(args.ns_alpha)
                projectors[(b, grp)] = (V, w)
        elif args.ns_mode == "uniform_ridge":
            r_use = min(args.ridge_rank, cache["rank"])
            meta_per_layer.append({"layer": b, "ridge_beta": args.ridge_beta, "ridge_rank": r_use})
            for grp in ("qkv_in", "o_in", "mlp_in", "down_in"):
                V = cache["bases"][(b, grp)][:, :r_use].contiguous()
                sv = cache["svals"][(b, grp)][:r_use].float()
                ev = sv * sv
                lam = float(args.ridge_beta) * float(ev[0].item())
                w = ev / (ev + max(lam, 1e-12))
                projectors[(b, grp)] = (V, w)
        else:
            pass
    return projectors, {"ns_mode": args.ns_mode, "per_layer": meta_per_layer}


def project_rows_right(mat_fp32: torch.Tensor, V_cpu_fp16: torch.Tensor, w_cpu_fp32: torch.Tensor) -> torch.Tensor:
    """Computes mat @ (I - V diag(w) V^T) = mat - ((mat @ V) * w) @ V^T cleanly on GPU."""
    V = V_cpu_fp16.to(device=mat_fp32.device, dtype=torch.float32, non_blocking=True)
    w = w_cpu_fp32.to(device=mat_fp32.device, dtype=torch.float32, non_blocking=True)
    coeff = mat_fp32 @ V          # (out, r)
    coeff.mul_(w.unsqueeze(0))    # (out, r)
    return mat_fp32 - (coeff @ V.T)


def run_training(args) -> None:
    t_start = time.monotonic()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load NS cache
    cache = torch.load(args.ns_cache, map_location="cpu", weights_only=False)
    projectors, ns_meta = build_projectors(cache, args)
    u_exit_gpu = cache["u_exit_32"].cuda() if args.subspace_anchor_exit else None

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)

    order_full = json.loads(ORDER_JSON.read_text())
    sel_order = order_full[: args.n_samples]
    ds = load_from_disk(str(TOKENIZED_DATA_DIR))

    print(f"[Step9C] Loading base model {args.base_model} (mode={args.mode}, ns={args.ns_mode}, exit_anchor={args.subspace_anchor_exit})...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).cuda()
    n_blocks = model.config.num_hidden_layers
    exit_layer = n_blocks - 1

    # Optional exit subspace anchor references (exact same 128 EN rows!)
    anchor_buckets_rows: List[List[dict]] = []
    anchor_buckets_refs: List[List[torch.Tensor]] = []
    if args.subspace_anchor_exit:
        all_a = [json.loads(l) for l in AUX_ANCHOR_JSONL.read_text().splitlines() if l.strip()]
        anchor_buckets_rows = [
            [r for r in all_a if r.get("capability") == "math"],
            [r for r in all_a if r.get("capability") != "math"],
        ]
        model.eval()
        with torch.no_grad():
            for bucket in anchor_buckets_rows:
                anchor_buckets_refs.append([_read_exit_state(model, r, exit_layer).detach().cpu() for r in bucket])
        print(f"[Step9C] Precomputed exit B{exit_layer} Top-32 subspace anchor refs on {len(all_a)} EN rows.", flush=True)

    # Configure trainable params (ALL 36 blocks open — ZERO frozen layers!)
    param_to_ns_key: Dict[int, tuple] = {}  # id(param) -> (layer_idx, input_group)
    if args.mode == "direct":
        model.requires_grad_(False)
        trainable_params: List[torch.nn.Parameter] = []
        for name, param in model.named_parameters():
            m = DIRECT_PROJ_RE.fullmatch(name)
            if m and m.group(3) in TARGET_PROJS:
                param.requires_grad_(True)
                trainable_params.append(param)
                if args.ns_mode != "none":
                    param_to_ns_key[id(param)] = (int(m.group(1)), PROJ_TO_INPUT[m.group(3)])
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        peak_lr = args.lr if args.lr is not None else 5e-5
        wd = args.weight_decay if args.weight_decay is not None else 0.01
        opt = None
        cpu_states: Dict[int, List[torch.Tensor]] = {}
        lora_a_params: List[torch.nn.Parameter] = []
    else:
        from peft import LoraConfig, get_peft_model

        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=list(TARGET_PROJS),
            layers_to_transform=list(range(n_blocks)),
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        lora_a_params = []
        if args.ns_mode != "none":
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if not param.requires_grad:
                        continue
                    m = LORA_A_RE.search(name)
                    if m and m.group(3) in TARGET_PROJS:
                        ns_key = (int(m.group(1)), PROJ_TO_INPUT[m.group(3)])
                        param_to_ns_key[id(param)] = ns_key
                        lora_a_params.append(param)
                        # Exact Projected Init: place initial random A_0 strictly inside the null-space!
                        V_cpu, w_cpu = projectors[ns_key]
                        a_proj = project_rows_right(param.data.float(), V_cpu, w_cpu)
                        param.data.copy_(a_proj.to(param.dtype))
            print(f"[Step9C] Applied Projected Init to {len(lora_a_params)} LoRA-A matrices.", flush=True)
        model.enable_input_require_grads()
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        peak_lr = args.lr if args.lr is not None else 1e-4
        wd = args.weight_decay if args.weight_decay is not None else 0.0
        opt = torch.optim.AdamW(trainable_params, lr=peak_lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=wd)
        cpu_states = {}

    trainable_numel = sum(p.numel() for p in trainable_params)
    print(
        f"[Step9C] {args.arm_name} | mode={args.mode} | ns={args.ns_mode} | trainable_params={trainable_numel:,} | "
        f"projected_mats={len(param_to_ns_key)} | lr={peak_lr}",
        flush=True,
    )

    lam_exit = float(args.pd_lam_init)
    ema_d_sub: Optional[float] = None
    bs = 16
    sample_stream = list(sel_order)
    steps_to_run = 2 if args.smoke else args.total_steps

    run_config = {
        "arm_name": args.arm_name,
        "mode": args.mode,
        "ns_mode": args.ns_mode,
        "ns_meta": ns_meta,
        "subspace_anchor_exit": args.subspace_anchor_exit,
        "orth_ratio": args.orth_ratio,
        "k_min": args.k_min,
        "k_max": args.k_max,
        "ns_alpha": args.ns_alpha,
        "ridge_beta": args.ridge_beta,
        "trainable_params": trainable_numel,
        "seed": args.seed,
        "total_steps": steps_to_run,
        "lr": peak_lr,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2, ensure_ascii=False))

    trace_path = out_dir / "train_trace.jsonl"
    with trace_path.open("w", encoding="utf-8") as trace_f:
        for step_idx in range(steps_to_run):
            t_step = time.monotonic()
            batch = [ds[i] for i in sample_stream[step_idx * bs : (step_idx + 1) * bs]]
            denom = sum(sum(t != -100 for t in row["labels"][1:]) for row in batch)

            # 1. Target SFT CE Loss
            loss_val = 0.0
            for mb in range(0, bs, 2):
                part = compute_chunked_ce_loss(model, batch[mb : mb + 2], denom, pad_id)
                part.backward()
                loss_val += float(part.detach().item())
            assert math.isfinite(loss_val), f"Non-finite loss at step {step_idx + 1}"

            # 2. Optional Single Exit-Layer Top-32 Subspace Anchor
            d_sub_val, d_orth_val = 0.0, 0.0
            if args.subspace_anchor_exit:
                n_bk = len(anchor_buckets_rows)
                a_rows, a_refs = [], []
                for k in range(args.anchor_batch):
                    bi = (step_idx * args.anchor_batch + k) % n_bk
                    idx_in_b = ((step_idx * args.anchor_batch + k) // n_bk) % len(anchor_buckets_rows[bi])
                    a_rows.append(anchor_buckets_rows[bi][idx_in_b])
                    a_refs.append(anchor_buckets_refs[bi][idx_in_b])
                d_sub_val, d_orth_val = compute_and_backward_exit_subspace_anchor(
                    model, a_rows, a_refs, exit_layer, u_exit_gpu, lam=lam_exit, orth_ratio=args.orth_ratio
                )
                ema_d_sub = d_sub_val if ema_d_sub is None else (1.0 - args.pd_ema) * ema_d_sub + args.pd_ema * d_sub_val
                rel_err = (ema_d_sub - args.pd_eps) / max(args.pd_eps, 1e-8)
                lam_exit = float(min(args.pd_lam_max, max(args.pd_lam_min, lam_exit + args.pd_eta * rel_err)))

            # 3. Exact Projected Optimizer Step (immune to AdamW coordinate-wise rotation!)
            lr = cosine_warmup_lr(step_idx, peak_lr, args.warmup_steps, args.total_steps)
            if args.mode == "direct":
                with torch.no_grad():
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0, error_if_nonfinite=True).item())
                    bc1 = 1.0 - (0.9 ** (step_idx + 1))
                    bc2 = 1.0 - (0.999 ** (step_idx + 1))
                    for k_idx, p in enumerate(trainable_params):
                        ns_key = param_to_ns_key.get(id(p))
                        w_prev = p.data.float().clone() if ns_key is not None else None
                        w = p.view(-1)
                        grad = p.grad.view(-1)
                        if k_idx not in cpu_states:
                            cpu_states[k_idx] = [
                                torch.zeros(w.numel(), dtype=torch.float32),
                                torch.zeros(w.numel(), dtype=torch.float32),
                            ]
                        first, second = cpu_states[k_idx]
                        for pos in range(0, w.numel(), 4194304):
                            sl = slice(pos, pos + 4194304)
                            m_t = first[sl].cuda(non_blocking=True)
                            v_t = second[sl].cuda(non_blocking=True)
                            g_t = grad[sl].float()
                            m_t.mul_(0.9).add_(g_t, alpha=0.1)
                            v_t.mul_(0.999).addcmul_(g_t, g_t, value=0.001)
                            after = (
                                w[sl].float() * (1.0 - lr * wd)
                                - (lr / bc1) * m_t / (v_t.sqrt() / math.sqrt(bc2) + 1e-8)
                            ).bfloat16()
                            w[sl].copy_(after)
                            first[sl].copy_(m_t, non_blocking=False)
                            second[sl].copy_(v_t, non_blocking=False)
                        p.grad = None
                        if ns_key is not None:
                            V_cpu, w_cpu = projectors[ns_key]
                            dW = p.data.float() - w_prev
                            dW_proj = project_rows_right(dW, V_cpu, w_cpu)
                            p.data.copy_((w_prev + dW_proj).bfloat16())
                            del w_prev, dW, dW_proj
            else:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0, error_if_nonfinite=True).item())
                for pg in opt.param_groups:
                    pg["lr"] = lr
                if lora_a_params:
                    prev_a = [p.data.float().clone() for p in lora_a_params]
                opt.step()
                opt.zero_grad(set_to_none=True)
                if lora_a_params:
                    with torch.no_grad():
                        for p, a_prev in zip(lora_a_params, prev_a):
                            V_cpu, w_cpu = projectors[param_to_ns_key[id(p)]]
                            dA = p.data.float() - a_prev
                            dA_proj = project_rows_right(dA, V_cpu, w_cpu)
                            p.data.copy_((a_prev + dA_proj).to(p.dtype))
                    del prev_a

            rec = {
                "step": step_idx + 1,
                "loss": round(loss_val, 5),
                "d_sub": round(d_sub_val, 5) if args.subspace_anchor_exit else None,
                "d_orth": round(d_orth_val, 5) if args.subspace_anchor_exit else None,
                "lam_exit": round(lam_exit, 4) if args.subspace_anchor_exit else None,
                "lr": lr,
                "grad_norm": round(grad_norm, 4),
                "step_sec": round(time.monotonic() - t_step, 3),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
            }
            trace_f.write(json.dumps(rec) + "\n")
            if (step_idx + 1) in (1, 10, 50, 100, 200, 300, 400, steps_to_run) or (step_idx + 1) % 100 == 0:
                print(
                    f"  [step {step_idx + 1:3d}/{steps_to_run}] loss={loss_val:.4f} gnorm={grad_norm:.3f} "
                    f"d_sub={d_sub_val:.4f} lam={lam_exit:.3f} sec={rec['step_sec']:.2f} vram={rec['peak_vram_gb']:.2f}G",
                    flush=True,
                )

    # Save checkpoint
    if args.mode == "direct":
        model.save_pretrained(str(out_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(out_dir))
    else:
        model.save_pretrained(str(out_dir), safe_serialization=True)

    done_meta = {
        "arm_name": args.arm_name,
        "mode": args.mode,
        "ns_mode": args.ns_mode,
        "subspace_anchor_exit": args.subspace_anchor_exit,
        "trainable_params": trainable_numel,
        "steps": steps_to_run,
        "wall_seconds": round(time.monotonic() - t_start, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
    }
    (out_dir / "DONE.json").write_text(json.dumps(done_meta, indent=2, ensure_ascii=False))
    print(f"[Step9C] DONE {args.arm_name} in {done_meta['wall_seconds']}s (peak VRAM {done_meta['peak_vram_gb']}G)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-name", required=True)
    ap.add_argument("--base-model", default=str(BASE_MODEL_DIR))
    ap.add_argument("--mode", choices=["direct", "lora"], required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ns-cache", default=str(DEFAULT_NS_CACHE))
    ap.add_argument("--ns-mode", choices=["none", "uniform_ridge", "o32_whitened"], required=True)
    ap.add_argument("--k-min", type=int, default=32)
    ap.add_argument("--k-max", type=int, default=192)
    ap.add_argument("--ns-alpha", type=float, default=1.0)
    ap.add_argument("--ridge-beta", type=float, default=0.01)
    ap.add_argument("--ridge-rank", type=int, default=256)

    ap.add_argument("--subspace-anchor-exit", action="store_true")
    ap.add_argument("--orth-ratio", type=float, default=0.1)
    ap.add_argument("--anchor-batch", type=int, default=4)
    ap.add_argument("--pd-eps", type=float, default=0.015)
    ap.add_argument("--pd-eta", type=float, default=0.05)
    ap.add_argument("--pd-ema", type=float, default=0.15)
    ap.add_argument("--pd-lam-init", type=float, default=0.5)
    ap.add_argument("--pd-lam-min", type=float, default=0.05)
    ap.add_argument("--pd-lam-max", type=float, default=3.0)

    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-samples", type=int, default=8000)
    ap.add_argument("--total-steps", type=int, default=500)
    ap.add_argument("--warmup-steps", type=int, default=25)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=128)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
