#!/usr/bin/env python3
"""
Full-Parameter Fine-Tuning (FFT) with Shared FP32-Master + FP32-Grad-Accum CPU-Offload AdamW (Rev1204 R0/R1).

Exact hyperparameter parity with /data0/users/lixiaoyang/reproductions/sw_fft8k_seed42/code/train_fft.py:
  - Model: Qwen3-4B loaded in bfloat16, ALL 4,022,468,096 parameters trainable
  - Data: tokenized_bactrian_sw_8k in exact order.json sequence
  - Batch size: 16 (micro-batch 2 x 8 accumulation steps, accumulated in FP32 CPU buffer)
  - Optimizer: shared FP32MasterCPUAdamW (betas=(0.9, 0.999), eps=1e-8, wd=0.01, max_grad_norm=1.0)
  - LR schedule: peak_lr=5e-5, warmup_steps=25, cosine decay to 0 over 500 steps
  - Seed: 42
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List

import torch
import torch.nn.functional as F
from datasets import load_from_disk
from safetensors import safe_open
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
sys.path.insert(0, str(ROOT / "scripts"))
import step9c_train_nullspace as s9c
from fp32_master_adamw import FP32MasterCPUAdamW

BASE_MODEL = Path("/data0/users/lixiaoyang/models/Qwen3-4B")
TOKENIZED_DATA_DIR = s9c.TOKENIZED_DATA_DIR
ORDER_JSON = s9c.ORDER_JSON


def cosine_warmup_lr(step_idx_0: int, peak_lr: float, warmup_steps: int, total_steps: int) -> float:
    if step_idx_0 < warmup_steps:
        return peak_lr * ((step_idx_0 + 1) / float(max(1, warmup_steps)))
    progress = (step_idx_0 - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return peak_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def compute_chunked_ce_loss(model, batch: List[dict], denom_tokens: int, pad_token_id: int = 151643) -> torch.Tensor:
    length = 8 * math.ceil(max(len(r["input_ids"]) for r in batch) / 8)
    tokens = torch.full((len(batch), length), pad_token_id, dtype=torch.long)
    labels = torch.full_like(tokens, -100)
    mask = torch.zeros_like(tokens)
    for i, row in enumerate(batch):
        l = len(row["input_ids"])
        tokens[i, :l] = torch.tensor(row["input_ids"], dtype=torch.long)
        labels[i, :l] = torch.tensor(row["labels"], dtype=torch.long)
        mask[i, :l] = 1
    states = model.model(
        input_ids=tokens.cuda(non_blocking=True),
        attention_mask=mask.cuda(non_blocking=True),
        use_cache=False,
    ).last_hidden_state[:, :-1]
    y = labels[:, 1:].cuda(non_blocking=True)
    active = y.ne(-100)
    x = states[active]
    y = y[active]

    def chunk_fn(z, t):
        # Logits explicitly cast to FP32 before cross-entropy loss
        return F.cross_entropy(model.lm_head(z).float(), t, reduction="sum")

    total = sum(
        checkpoint(chunk_fn, h, t, use_reentrant=False)
        for h, t in zip(x.split(128), y.split(128))
    )
    return total / float(denom_tokens)


def count_bitwise_unchanged_vs_base(model, base_dir: Path) -> Tuple[int, int]:
    idx_file = base_dir / "model.safetensors.index.json"
    wmap = json.loads(idx_file.read_text())["weight_map"]
    shards = {}
    for k, sf in wmap.items():
        shards.setdefault(base_dir / sf, []).append(k)
    pmap = dict(model.named_parameters())
    unchanged = 0
    total = 0
    with torch.no_grad():
        for sf, keys in shards.items():
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                for k in keys:
                    if k not in pmap:
                        continue
                    cur = pmap[k].detach().cpu()
                    ref = f.get_tensor(k)
                    unchanged += int((cur == ref).sum().item())
                    total += cur.numel()
    return unchanged, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-name", type=str, default="sw_fft_fp32m")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--base-model", type=str, default=str(BASE_MODEL))
    ap.add_argument("--total-steps", type=int, default=500)
    ap.add_argument("--warmup-steps", type=int, default=25)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke-steps", type=int, default=0)
    ap.add_argument("--save-steps", type=str, default="", help="Comma-separated steps to save intermediate checkpoints into out_dir/step_<S>")
    ap.add_argument("--num-threads", type=int, default=24)
    ap.add_argument("--no-fp32-master", action="store_true", help="Disable FP32 master (legacy probe only)")
    ap.add_argument("--no-fp32-grad-accum", action="store_true", help="Disable FP32 grad accum (legacy probe only)")
    args = ap.parse_args()

    save_steps = sorted({int(x.strip()) for x in args.save_steps.split(",") if x.strip()})
    t0 = time.monotonic()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(args.num_threads)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 151643
    order = json.loads(ORDER_JSON.read_text(encoding="utf-8"))
    ds = load_from_disk(str(TOKENIZED_DATA_DIR))

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).cuda()
    model.train()
    model.requires_grad_(True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    named_params = list(model.named_parameters())
    trainable_numel = sum(p.numel() for _, p in named_params if p.requires_grad)
    assert trainable_numel == 4022468096, f"Unexpected trainable_numel={trainable_numel}"

    cpu_opt = FP32MasterCPUAdamW(
        named_params=named_params,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=args.weight_decay,
        max_grad_norm=1.0,
        fp32_master=not args.no_fp32_master,
        fp32_grad_accum=not args.no_fp32_grad_accum,
    )

    steps_to_run = args.smoke_steps if args.smoke_steps > 0 else args.total_steps
    bs = 16
    run_cfg = {
        "arm_name": args.arm_name,
        "method": "FFT",
        "mode": "direct",
        "fp32_master": not args.no_fp32_master,
        "fp32_grad_accum": not args.no_fp32_grad_accum,
        "base_model": args.base_model,
        "seed": args.seed,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "warmup_steps": args.warmup_steps,
        "total_steps": args.total_steps,
        "steps_to_run": steps_to_run,
        "batch_size": bs,
        "trainable_params": trainable_numel,
        "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_cfg, indent=2), encoding="utf-8")
    print(
        f"[FFT-FP32M] Starting {args.arm_name} | fp32_master={run_cfg['fp32_master']} "
        f"| fp32_grad_accum={run_cfg['fp32_grad_accum']} | params={trainable_numel:,} | steps={steps_to_run}",
        flush=True,
    )

    n_in = 0
    n_sup = 0
    trace_path = out_dir / "train_trace.jsonl"
    with trace_path.open("w", encoding="utf-8") as tf:
        for step_idx in range(steps_to_run):
            t_step = time.monotonic()
            batch = [ds[i] for i in order[step_idx * bs : (step_idx + 1) * bs]]
            den = sum(sum(t != -100 for t in row["labels"][1:]) for row in batch)
            n_in += sum(len(r["input_ids"]) for r in batch)
            n_sup += den

            loss_val = 0.0
            for i in range(0, bs, 2):
                part = compute_chunked_ce_loss(model, batch[i : i + 2], den, pad_token_id=pad_id)
                part.backward()
                loss_val += float(part.item())
            assert math.isfinite(loss_val), f"Non-finite loss at step {step_idx + 1}"

            lr = cosine_warmup_lr(step_idx, args.lr, args.warmup_steps, args.total_steps)
            grad_norm, changed_step = cpu_opt.step(step_idx + 1, lr)
            rec = {
                "step": step_idx + 1,
                "loss": round(loss_val, 5),
                "lr": lr,
                "grad_norm": round(grad_norm, 4),
                "step_bf16_changed": int(changed_step),
                "step_sec": round(time.monotonic() - t_step, 3),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
            }
            tf.write(json.dumps(rec) + "\n")
            if (step_idx + 1) in (1, 2, 5, 10, 25, 26, 50, 100, 200, 300, 400, steps_to_run) or (step_idx + 1) % 100 == 0:
                print(
                    f"  [step {step_idx+1:3d}/{steps_to_run}] loss={loss_val:.4f} lr={lr:.2e} "
                    f"gnorm={grad_norm:.3f} step_chg={changed_step:,} sec={rec['step_sec']:.2f} vram={rec['peak_vram_gb']:.2f}G",
                    flush=True,
                )

            cur_step = step_idx + 1
            if cur_step in save_steps and cur_step < steps_to_run:
                ckpt_dir = out_dir / f"step_{cur_step}"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                t_sv = time.monotonic()
                cpu_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                old_uc = model.config.use_cache
                model.config.use_cache = True
                model.save_pretrained(str(ckpt_dir), state_dict=cpu_sd, safe_serialization=True)
                model.config.use_cache = old_uc
                del cpu_sd
                tokenizer.save_pretrained(str(ckpt_dir))
                gen_cfg = Path(args.base_model) / "generation_config.json"
                if gen_cfg.exists():
                    shutil.copy2(gen_cfg, ckpt_dir / "generation_config.json")
                (ckpt_dir / "CKPT_DONE.json").write_text(json.dumps({
                    "arm_name": args.arm_name, "step": cur_step, "lr_peak": args.lr, "lr_cur": lr,
                    "loss": round(loss_val, 5), "save_sec": round(time.monotonic() - t_sv, 1),
                    "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
                }, indent=2), encoding="utf-8")
                print(f"  [FFT-FP32M] Saved checkpoint step_{cur_step} -> {ckpt_dir} ({time.monotonic()-t_sv:.1f}s)", flush=True)

    cpu_opt.sync_master_to_model()
    cpu_opt.remove_hooks()
    unchanged_vs_base, total_checked = count_bitwise_unchanged_vs_base(model, Path(args.base_model))
    unchanged_pct = round(100.0 * unchanged_vs_base / max(1, total_checked), 3)

    if args.smoke_steps == 0:
        assert (n_in, n_sup) == (2324271, 1729678), f"Token lock mismatch: {(n_in, n_sup)}"
        final_dir = (out_dir / f"step_{steps_to_run}") if (steps_to_run in save_steps) else out_dir
        final_dir.mkdir(parents=True, exist_ok=True)
        model.config.use_cache = True
        model.cpu().save_pretrained(str(final_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(final_dir))
        gen_cfg = Path(args.base_model) / "generation_config.json"
        if gen_cfg.exists():
            shutil.copy2(gen_cfg, final_dir / "generation_config.json")
        if steps_to_run in save_steps:
            (final_dir / "CKPT_DONE.json").write_text(json.dumps({
                "arm_name": args.arm_name, "step": steps_to_run, "lr_peak": args.lr,
                "bitwise_unchanged_pct": unchanged_pct,
                "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
            }, indent=2), encoding="utf-8")

    done_meta = {
        "arm_name": args.arm_name,
        "method": "FFT",
        "fp32_master": not args.no_fp32_master,
        "fp32_grad_accum": not args.no_fp32_grad_accum,
        "steps": steps_to_run,
        "seed": args.seed,
        "trainable_params": trainable_numel,
        "input_tokens": n_in,
        "supervised_tokens": n_sup,
        "bitwise_unchanged_vs_base": unchanged_vs_base,
        "total_checked_params": total_checked,
        "bitwise_unchanged_pct": unchanged_pct,
        "wall_seconds": round(time.monotonic() - t0, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
    }
    (out_dir / "DONE.json").write_text(json.dumps(done_meta, indent=2), encoding="utf-8")
    print(f"[FFT-FP32M] DONE {args.arm_name} in {done_meta['wall_seconds']}s | unchanged_vs_base={unchanged_pct:.3f}%", flush=True)


if __name__ == "__main__":
    main()
