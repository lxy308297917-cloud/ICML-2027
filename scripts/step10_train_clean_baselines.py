#!/usr/bin/env python3
"""
Step 10B: Clean, Verified Classic Continual Learning Baseline Trainer (LoRA & FFT) on Qwen3-4B SW 8k.

Supports 4 rigorously audited baselines on identical 8k SW data/order/schedule:
  1. self_replay:  True 10% On-Policy Self-Replay (800 Qwen3-4B Base self-generated EN answers,
                   2 EN + 16 SW per step, weight = 0.125 = 2/16). Zero 2023 Alpaca poisoning!
  2. lwf_en:       Symmetric top-128 Teacher KL Distillation on the 800 On-Policy EN trajectories.
                   Tuned stably for FFT (e.g. w=0.05, T=1.5, en_batch=4).
  3. lwf_sw:       Strict Data-Free Original CV-style LwF (ZERO English data!):
                   Symmetric top-128 Teacher KL directly on the SW training batch itself!
  4. ewc:          Exact Diagonal Empirical Fisher EWC using normalized F_hat (mean=1.0):
                   - FFT:  L_EWC = (lambda / (2 * n_mods)) * sum_m <F_hat_m, (W_m - W0_m)^2>
                   - LoRA: L_EWC = (lambda / (2 * n_mods)) * sum_m <F_hat_m, ((alpha/r) B_m A_m)^2>
                     (Exact analytical gradient on full-weight Fisher — avoids the B_0=0 => F_A=0 bug!)
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from datasets import load_from_disk
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fp32_master_adamw import FP32MasterCPUAdamW

BASE_MODEL_DIR = Path("/data0/users/lixiaoyang/models/Qwen3-4B")
TOKENIZED_DATA_DIR = Path(
    "/data0/users/lixiaoyang/reproductions/s3_functional_space_20261116/inputs/sft8k-v1/sw_train_tokenized/train"
)
ORDER_JSON = Path("/data0/users/lixiaoyang/reproductions/qwen3_sw_sparse_8k_v1/order.json")
SELF_REPLAY_JSONL = Path("/data1/lixiaoyang/checkpoints/icml27_step10_cache/qwen3_4b_self_replay_800.jsonl")
FISHER_CACHE_PT = Path("/data1/lixiaoyang/checkpoints/icml27_step10_cache/qwen3_4b_diag_fisher_fp16.pt")

TARGET_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
DIRECT_PROJ_RE = re.compile(r"^model\.layers\.(\d+)\.(self_attn|mlp)\.(\w+_proj)\.weight$")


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


def build_en_sft_row(tokenizer, obj: dict, max_len: int = 512) -> dict:
    user_msg = obj.get("instruction", "")
    if obj.get("input"):
        user_msg = f"{user_msg}\n{obj['input']}"
    ans_txt = obj.get("output", "")
    p_str = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_msg}], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    f_str = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_msg}, {"role": "assistant", "content": ans_txt}],
        tokenize=False, add_generation_prompt=False, enable_thinking=False,
    )
    p_ids = tokenizer(p_str, add_special_tokens=False)["input_ids"]
    f_ids = tokenizer(f_str, add_special_tokens=False)["input_ids"][:max_len]
    pl = min(len(p_ids), len(f_ids))
    labels = [-100] * pl + f_ids[pl:]
    return {"input_ids": f_ids, "labels": labels, "attention_mask": [1] * len(f_ids), "prefix_len": pl}


def load_self_replay_en(tokenizer, jsonl_path: Path, n_rows: int = 800, max_len: int = 512) -> List[dict]:
    all_raw = [json.loads(l) for l in jsonl_path.open("r", encoding="utf-8") if l.strip()]
    out = []
    for obj in all_raw:
        row = build_en_sft_row(tokenizer, obj, max_len=max_len)
        if sum(t != -100 for t in row["labels"][1:]) >= 8:
            out.append(row)
        if len(out) >= n_rows:
            break
    return out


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


@torch.no_grad()
def precompute_symmetric_lwf_cache(
    model, rows: List[dict], topk: int = 128, temp: float = 1.5, max_tokens_per_row: int = 64
) -> List[Tuple[List[int], torch.Tensor, torch.Tensor]]:
    """Precompute frozen-teacher top-k distribution on CPU.

    Teacher probabilities outside top-k are treated as 0 and the top-k support is
    normalized to sum to 1 (proper probability distribution supported on top-k).
    Student KL evaluates log_softmax over the FULL vocabulary so probability mass
    leaking outside the teacher's top-k is directly penalized.
    """
    inner, lm_head = _get_inner_transformer(model)
    device = next(inner.parameters()).device
    model.eval()
    cache = []
    cov_sum = 0.0
    cov_n = 0
    for row in rows:
        ids = row["input_ids"]
        pl = row["prefix_len"]
        start_pos = max(0, pl - 1)
        end_pos = max(start_pos + 1, len(ids) - 1)
        all_pos = list(range(start_pos, end_pos))
        if len(all_pos) > max_tokens_per_row:
            idx_sub = torch.linspace(0, len(all_pos) - 1, steps=max_tokens_per_row).long().tolist()
            sel_pos = sorted(set(all_pos[i] for i in idx_sub))
        else:
            sel_pos = all_pos

        ids_t = torch.tensor([ids], device=device, dtype=torch.long)
        h = inner(input_ids=ids_t, attention_mask=torch.ones_like(ids_t), use_cache=False).last_hidden_state[0, sel_pos, :]
        logits = lm_head(h).float() / temp
        log_z_full = torch.logsumexp(logits, dim=-1, keepdim=True)
        top_vals, top_idx = torch.topk(logits, k=topk, dim=-1)
        raw_top_mass = torch.exp(top_vals - log_z_full).sum(dim=-1)
        cov_sum += float(raw_top_mass.sum().item())
        cov_n += int(raw_top_mass.numel())
        p_t = F.softmax(top_vals, dim=-1).half().cpu()
        cache.append((sel_pos, top_idx.to(torch.int32).cpu(), p_t))
    if cov_n > 0:
        print(
            f"[Step10] Teacher raw full-vocab top-{topk} mass coverage at T={temp}: "
            f"{100.0 * cov_sum / cov_n:.3f}% (mean over {cov_n} positions; tail set to 0 & top-{topk} renormalized).",
            flush=True,
        )
    return cache


def _set_dropout_eval(model) -> List[Tuple[torch.nn.Module, bool]]:
    """Disable dropout deterministically WITHOUT turning off gradient checkpointing (model.training stays True!)."""
    saved = []
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            saved.append((m, m.training))
            m.training = False
    return saved


def compute_and_backward_symmetric_lwf_en(
    model,
    rows: List[dict],
    refs: List[Tuple[List[int], torch.Tensor, torch.Tensor]],
    weight: float,
    temp: float = 1.5,
) -> float:
    inner, lm_head = _get_inner_transformer(model)
    device = next(inner.parameters()).device
    n = float(len(rows))
    saved_drop = _set_dropout_eval(model)
    kl_sum = 0.0
    try:
        for row, (sel_pos, top_idx_cpu, p_t_cpu) in zip(rows, refs):
            ids_t = torch.tensor([row["input_ids"]], device=device, dtype=torch.long)
            h = inner(input_ids=ids_t, attention_mask=torch.ones_like(ids_t), use_cache=False).last_hidden_state[0, sel_pos, :]
            top_idx = top_idx_cpu.to(device=device, dtype=torch.long)
            p_t = p_t_cpu.to(device=device, dtype=torch.float32)

            logits_full = lm_head(h).float() / temp
            # Full-vocabulary log_softmax so any probability mass leaking outside teacher top-k is penalized
            log_p_s_full = F.log_softmax(logits_full, dim=-1)
            log_p_s = torch.gather(log_p_s_full, dim=-1, index=top_idx)
            log_p_t = torch.log(p_t.clamp_min(1e-12))
            kl = (temp * temp) * (p_t * (log_p_t - log_p_s)).sum(dim=-1).mean()
            kl_sum += float(kl.detach().item())
            ((weight / n) * kl).backward()
    finally:
        for m, f in saved_drop:
            m.training = f
    return kl_sum / n


def compute_and_backward_sw_only_lwf_lora(
    model,
    sw_batch: List[dict],
    weight: float,
    temp: float = 2.0,
    topk: int = 128,
    max_tokens_per_row: int = 48,
) -> float:
    """
    Strict Data-Free Original LwF (ZERO English data!):
    Uses PEFT disable_adapter() to get exact frozen-base teacher logits on each SW row,
    while keeping gradient checkpointing active (only dropouts muted) during student backward (~11 GB VRAM!).
    """
    inner, lm_head = _get_inner_transformer(model)
    device = next(inner.parameters()).device
    n = float(len(sw_batch))
    saved_drop = _set_dropout_eval(model)
    kl_sum = 0.0
    valid = 0
    try:
        for row in sw_batch:
            ids = row["input_ids"]
            lbls = row["labels"]
            active_pos = [i - 1 for i in range(1, len(ids)) if lbls[i] != -100]
            if not active_pos:
                continue
            if len(active_pos) > max_tokens_per_row:
                idx_sub = torch.linspace(0, len(active_pos) - 1, steps=max_tokens_per_row).long().tolist()
                sel_pos = sorted(set(active_pos[i] for i in idx_sub))
            else:
                sel_pos = active_pos
            ids_t = torch.tensor([ids], device=device, dtype=torch.long)
            attn_m = torch.ones_like(ids_t)

            with model.disable_adapter(), torch.no_grad():
                h_t = inner(input_ids=ids_t, attention_mask=attn_m, use_cache=False).last_hidden_state[0, sel_pos, :]
                logits_t = lm_head(h_t).float() / temp
                top_vals, top_idx = torch.topk(logits_t, k=topk, dim=-1)
                p_t = F.softmax(top_vals, dim=-1).detach()
                top_idx = top_idx.detach()

            h_s = inner(input_ids=ids_t, attention_mask=attn_m, use_cache=False).last_hidden_state[0, sel_pos, :]
            logits_s = lm_head(h_s).float() / temp
            log_p_s_full = F.log_softmax(logits_s, dim=-1)
            log_p_s = torch.gather(log_p_s_full, dim=-1, index=top_idx)
            log_p_t = torch.log(p_t.clamp_min(1e-12))
            kl = (temp * temp) * (p_t * (log_p_t - log_p_s)).sum(dim=-1).mean()
            kl_sum += float(kl.detach().item())
            ((weight / n) * kl).backward()
            valid += 1
    finally:
        for m, f in saved_drop:
            m.training = f
    return kl_sum / float(max(1, valid))


@torch.no_grad()
def accumulate_ewc_grad_lora(
    lora_ewc_items: List[Tuple[str, torch.nn.Parameter, torch.nn.Parameter, float]],
    fisher_fp16: Dict[str, torch.Tensor],
    ewc_weight: float,
) -> float:
    """
    Exact Diagonal-Fisher EWC gradient on LoRA DeltaW = scale * (B @ A):
      L_EWC = (ewc_weight / (2 * n_mods)) * sum_m <F_m, (scale * B_m A_m)^2>
      dL/dB = scale * (c * F_m * D) @ A^T
      dL/dA = scale * B^T @ (c * F_m * D),   where c = ewc_weight / n_mods, D = scale * B @ A
    Streaming one matrix at a time -> ~150 MB transient VRAM, exact & fast!
    """
    n_mods = float(len(lora_ewc_items))
    c = ewc_weight / n_mods
    total_loss = 0.0
    for w_name, p_a, p_b, scale in lora_ewc_items:
        f_gpu = fisher_fp16[w_name].cuda(non_blocking=True).float()  # (out, in)
        A = p_a.data.float()  # (r, in)
        B = p_b.data.float()  # (out, r)
        D = scale * (B @ A)  # (out, in)
        FD = f_gpu * D
        total_loss += float((FD * D).sum().item())
        G_D = c * FD
        g_B = (scale * (G_D @ A.T)).to(p_b.dtype)
        g_A = (scale * (B.T @ G_D)).to(p_a.dtype)
        if p_b.grad is None:
            p_b.grad = g_B
        else:
            p_b.grad.add_(g_B)
        if p_a.grad is None:
            p_a.grad = g_A
        else:
            p_a.grad.add_(g_A)
    return 0.5 * c * total_loss


@torch.no_grad()
def accumulate_ewc_grad_fft(
    trainable_named: List[Tuple[str, torch.nn.Parameter]],
    w0_cpu: Dict[str, torch.Tensor],
    fisher_fp16: Dict[str, torch.Tensor],
    ewc_weight: float,
    cpu_opt: Optional[FP32MasterCPUAdamW] = None,
) -> float:
    """
    Exact Diagonal-Fisher EWC gradient on 3.63B full-parameter FFT:
      L_EWC = (ewc_weight / (2 * n_mods)) * sum_m <F_m, (W_m - W0_m)^2>
      dL/dW = (ewc_weight / n_mods) * F_m * (W_m - W0_m)
    Uses FP32 master weights & FP32 gradient accumulation buffer when cpu_opt is provided.
    """
    n_mods = float(len(trainable_named))
    c = ewc_weight / n_mods
    total_loss = 0.0
    for name, p in trainable_named:
        w_flat = p.data.view(-1)
        w0_flat = w0_cpu[name].view(-1)
        f_flat = fisher_fp16[name].view(-1)
        master_flat = cpu_opt.master[cpu_opt.name_to_idx[name]] if (cpu_opt is not None and cpu_opt.fp32_master) else None
        for pos in range(0, w_flat.numel(), 4194304):
            sl = slice(pos, min(pos + 4194304, w_flat.numel()))
            w_cur = master_flat[sl].cuda(non_blocking=True) if master_flat is not None else w_flat[sl].float()
            dw = w_cur - w0_flat[sl].cuda(non_blocking=True).float()
            f_c = f_flat[sl].cuda(non_blocking=True).float()
            fdw = f_c * dw
            total_loss += float((fdw * dw).sum().item())
            if cpu_opt is not None:
                cpu_opt.add_fp32_grad_slice(name, sl, c * fdw)
            else:
                p.grad.view(-1)[sl].add_((c * fdw).to(p.grad.dtype))
    return 0.5 * c * total_loss


def run_training(args) -> None:
    t_start = time.monotonic()
    torch.set_num_threads(16)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)

    order_full = json.loads(ORDER_JSON.read_text())
    sel_order = order_full[: args.n_samples]
    ds = load_from_disk(str(TOKENIZED_DATA_DIR))

    en_rows: List[dict] = []
    if args.method in ("self_replay", "lwf_en"):
        en_rows = load_self_replay_en(tokenizer, Path(args.en_jsonl), n_rows=args.en_n, max_len=args.en_max_len)
        print(f"[Step10] Loaded {len(en_rows)} On-Policy Self-Replay EN rows from {args.en_jsonl}", flush=True)

    fisher_fp16: Dict[str, torch.Tensor] = {}
    if args.method == "ewc":
        print(f"[Step10] Loading normalized Diagonal Fisher cache from {args.fisher_cache}...", flush=True)
        payload = torch.load(args.fisher_cache, map_location="cpu", weights_only=False)
        fisher_fp16 = payload["fisher_fp16"]
        print(f"[Step10] Loaded Fisher for {len(fisher_fp16)} matrices (n_seq={payload['n_sequences']}).", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).cuda()
    n_blocks = model.config.num_hidden_layers

    lwf_refs = None
    if args.method == "lwf_en":
        t_pc = time.monotonic()
        print(f"[Step10] Precomputing symmetric top-{args.lwf_topk} teacher logits (T={args.lwf_temp}) across {len(en_rows)} On-Policy EN rows...", flush=True)
        lwf_refs = precompute_symmetric_lwf_cache(
            model, en_rows, topk=args.lwf_topk, temp=args.lwf_temp, max_tokens_per_row=args.lwf_max_toks
        )
        print(f"[Step10] Precomputed symmetric LwF cache in {time.monotonic() - t_pc:.1f}s.", flush=True)

    trainable_named: List[Tuple[str, torch.nn.Parameter]] = []
    lora_ewc_items: List[Tuple[str, torch.nn.Parameter, torch.nn.Parameter, float]] = []
    w0_cpu: Dict[str, torch.Tensor] = {}

    if args.mode == "direct":
        model.requires_grad_(False)
        trainable_params = []
        for name, param in model.named_parameters():
            m = DIRECT_PROJ_RE.fullmatch(name)
            if m and m.group(3) in TARGET_PROJS:
                param.requires_grad_(True)
                trainable_params.append(param)
                trainable_named.append((name, param))
                if args.method == "ewc":
                    w0_cpu[name] = param.data.detach().cpu().clone()
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        peak_lr = args.lr if args.lr is not None else 5e-5
        wd = args.weight_decay if args.weight_decay is not None else 0.01
        opt = None
        cpu_opt = FP32MasterCPUAdamW(
            named_params=trainable_named,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=wd,
            max_grad_norm=1.0,
            fp32_master=True,
            fp32_grad_accum=True,
        )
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
        if args.method == "ewc":
            for mod_name, mod in model.named_modules():
                if hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and "default" in mod.lora_A:
                    # mod_name looks like "base_model.model.model.layers.0.self_attn.q_proj"
                    clean_w = mod_name.replace("base_model.model.", "") + ".weight"
                    assert clean_w in fisher_fp16, f"Missing Fisher key: {clean_w}"
                    lora_ewc_items.append((
                        clean_w,
                        mod.lora_A["default"].weight,
                        mod.lora_B["default"].weight,
                        float(mod.scaling["default"]),
                    ))
            print(f"[Step10] Linked Diagonal Fisher EWC to {len(lora_ewc_items)} LoRA modules.", flush=True)
        model.enable_input_require_grads()
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        peak_lr = args.lr if args.lr is not None else 1e-4
        wd = args.weight_decay if args.weight_decay is not None else 0.0
        opt = torch.optim.AdamW(trainable_params, lr=peak_lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=wd)
        cpu_opt = None

    trainable_numel = sum(p.numel() for p in trainable_params)
    bs = 16
    steps_to_run = args.smoke_steps if args.smoke_steps > 0 else args.total_steps

    run_config = {
        "arm_name": args.arm_name,
        "method": args.method,
        "mode": args.mode,
        "en_n": len(en_rows),
        "en_batch": args.en_batch,
        "replay_weight": args.replay_weight if args.method == "self_replay" else 0.0,
        "lwf_weight": args.lwf_weight if args.method in ("lwf_en", "lwf_sw") else 0.0,
        "lwf_temp": args.lwf_temp,
        "ewc_weight": args.ewc_weight if args.method == "ewc" else 0.0,
        "trainable_params": trainable_numel,
        "lr": peak_lr,
        "seed": args.seed,
        "total_steps": steps_to_run,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2, ensure_ascii=False))
    print(f"[Step10] Starting {args.arm_name} | method={args.method} | mode={args.mode} | params={trainable_numel:,} | lr={peak_lr}", flush=True)

    save_steps_set = {int(x.strip()) for x in getattr(args, "save_steps", "").split(",") if x.strip()}
    trace_path = out_dir / "train_trace.jsonl"
    with trace_path.open("w", encoding="utf-8") as trace_f:
        for step_idx in range(steps_to_run):
            t_step = time.monotonic()
            batch = [ds[i] for i in sel_order[step_idx * bs : (step_idx + 1) * bs]]
            denom = sum(sum(t != -100 for t in row["labels"][1:]) for row in batch)

            # 1. Target SW SFT CE Loss
            loss_val = 0.0
            for mb in range(0, bs, 2):
                part = compute_chunked_ce_loss(model, batch[mb : mb + 2], denom, pad_id)
                part.backward()
                loss_val += float(part.detach().item())
            assert math.isfinite(loss_val), f"Non-finite SW loss at step {step_idx + 1}"

            # 2. Clean Baseline Regularizer
            aux_val = 0.0
            if args.method == "self_replay":
                en_indices = [(step_idx * args.en_batch + k) % len(en_rows) for k in range(args.en_batch)]
                en_b = [en_rows[j] for j in en_indices]
                r_denom = sum(sum(t != -100 for t in r["labels"][1:]) for r in en_b)
                for mb in range(0, len(en_b), 2):
                    part = args.replay_weight * compute_chunked_ce_loss(model, en_b[mb : mb + 2], r_denom, pad_id)
                    part.backward()
                    aux_val += float(part.detach().item())
            elif args.method == "lwf_en":
                en_indices = [(step_idx * args.en_batch + k) % len(en_rows) for k in range(args.en_batch)]
                en_b = [en_rows[j] for j in en_indices]
                en_refs = [lwf_refs[j] for j in en_indices]
                aux_val = compute_and_backward_symmetric_lwf_en(
                    model, en_b, en_refs, weight=args.lwf_weight, temp=args.lwf_temp
                )
            elif args.method == "lwf_sw":
                assert args.mode == "lora", "lwf_sw uses adapter-disable teacher; run in lora mode"
                aux_val = compute_and_backward_sw_only_lwf_lora(
                    model, batch, weight=args.lwf_weight, temp=args.lwf_temp, topk=args.lwf_topk
                )
            elif args.method == "ewc":
                if args.mode == "lora":
                    aux_val = accumulate_ewc_grad_lora(lora_ewc_items, fisher_fp16, args.ewc_weight)
                else:
                    aux_val = accumulate_ewc_grad_fft(trainable_named, w0_cpu, fisher_fp16, args.ewc_weight, cpu_opt=cpu_opt)
            assert math.isfinite(aux_val), f"Non-finite aux loss at step {step_idx + 1}"

            # 3. Optimizer Step (Shared FP32-Master + FP32-Grad-Accum CPU-Offload AdamW for direct FFT)
            lr = cosine_warmup_lr(step_idx, peak_lr, args.warmup_steps, args.total_steps)
            if args.mode == "direct":
                grad_norm, _ = cpu_opt.step(step_idx + 1, lr)
            else:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0, error_if_nonfinite=True).item())
                for pg in opt.param_groups:
                    pg["lr"] = lr
                opt.step()
                opt.zero_grad(set_to_none=True)

            rec = {
                "step": step_idx + 1,
                "loss": round(loss_val, 5),
                "aux": round(aux_val, 6),
                "lr": lr,
                "grad_norm": round(grad_norm, 4),
                "step_sec": round(time.monotonic() - t_step, 3),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
            }
            trace_f.write(json.dumps(rec) + "\n")
            if (step_idx + 1) in (1, 2, 5, 10, 20, 50, 100, 200, 300, 400, steps_to_run) or (step_idx + 1) % 100 == 0:
                print(
                    f"  [step {step_idx + 1:3d}/{steps_to_run}] loss={loss_val:.4f} aux={aux_val:.6f} "
                    f"gnorm={grad_norm:.3f} sec={rec['step_sec']:.2f} vram={rec['peak_vram_gb']:.2f}G",
                    flush=True,
                )

            cur_step = step_idx + 1
            if args.mode == "direct" and cur_step in save_steps_set and cur_step < steps_to_run:
                from fp32_master_adamw import save_step_checkpoint_cpu
                save_step_checkpoint_cpu(model, tokenizer, args.base_model, out_dir, cur_step, args.arm_name, peak_lr, loss_val)

    if args.mode == "direct" and cpu_opt is not None:
        cpu_opt.sync_master_to_model()
        cpu_opt.remove_hooks()

    if args.smoke_steps == 0:
        if args.mode == "direct":
            final_dir = (out_dir / f"step_{steps_to_run}") if (steps_to_run in save_steps_set) else out_dir
            final_dir.mkdir(parents=True, exist_ok=True)
            model.config.use_cache = True
            model.save_pretrained(str(final_dir), safe_serialization=True)
            tokenizer.save_pretrained(str(final_dir))
            gen_cfg = Path(args.base_model) / "generation_config.json"
            if gen_cfg.exists():
                import shutil as _shutil
                _shutil.copy2(gen_cfg, final_dir / "generation_config.json")
            if steps_to_run in save_steps_set:
                (final_dir / "CKPT_DONE.json").write_text(json.dumps({"arm_name": args.arm_name, "step": steps_to_run, "lr_peak": peak_lr}, indent=2))
        else:
            model.save_pretrained(str(out_dir), safe_serialization=True)

    done_meta = {
        "arm_name": args.arm_name,
        "method": args.method,
        "mode": args.mode,
        "fp32_master": (args.mode == "direct"),
        "fp32_grad_accum": (args.mode == "direct"),
        "steps": steps_to_run,
        "wall_seconds": round(time.monotonic() - t_start, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
    }
    (out_dir / "DONE.json").write_text(json.dumps(done_meta, indent=2, ensure_ascii=False))
    print(f"[Step10] DONE {args.arm_name} in {done_meta['wall_seconds']}s (peak VRAM {done_meta['peak_vram_gb']}G)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-name", required=True)
    ap.add_argument("--base-model", default=str(BASE_MODEL_DIR))
    ap.add_argument("--method", choices=["self_replay", "lwf_en", "lwf_sw", "ewc"], required=True)
    ap.add_argument("--mode", choices=["direct", "lora"], required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--en-jsonl", default=str(SELF_REPLAY_JSONL))
    ap.add_argument("--fisher-cache", default=str(FISHER_CACHE_PT))
    ap.add_argument("--en-n", type=int, default=800)
    ap.add_argument("--en-max-len", type=int, default=512)
    ap.add_argument("--en-batch", type=int, default=2)
    ap.add_argument("--replay-weight", type=float, default=0.125)
    ap.add_argument("--lwf-weight", type=float, default=0.05)
    ap.add_argument("--lwf-temp", type=float, default=1.5)
    ap.add_argument("--lwf-topk", type=int, default=128)
    ap.add_argument("--lwf-max-toks", type=int, default=64)
    ap.add_argument("--ewc-weight", type=float, default=2.0)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=128)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--n-samples", type=int, default=8000)
    ap.add_argument("--total-steps", type=int, default=500)
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke-steps", type=int, default=0)
    ap.add_argument("--save-steps", type=str, default="")
    args = ap.parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
