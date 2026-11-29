#!/usr/bin/env python3
"""
Step 1B-Rung3: Tiny-Data Recovery Probe (Spurious vs True Forgetting Diagnostic).

Takes a fine-tuned Qwen3-4B checkpoint (from Suite A SW 8k), runs a tiny 25-step
English recovery fine-tuning using 64 strictly held-out English instruction rows
(indices order[7936:8000] from Bactrian-X EN, 100% disjoint from space-v3 anchors,
SW 1k few-shot, and all formal benchmarks), and saves the recovered model for
before/after GSM8K + IFEval + HumanEval+ + 36-layer drift evaluation.

Protocol (following Zheng et al., ICLR 2025 Spurious Forgetting):
  - 64 EN instruction rows, effective batch size = 8 (micro=2 x accum=4), 25 steps
  - Direct BF16 updates on all 36 blocks (7 linear projections), CPU-offloaded FP32 AdamW
  - Peak lr = 1e-5, warmup = 3 steps, cosine decay, wd = 0.01, grad clip = 1.0, seed = 42
"""

import argparse
import gc
import json
import math
import os
import re
import shutil
import time
from pathlib import Path
from typing import List

import torch
import torch.nn.functional as F
from datasets import load_from_disk
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
EN_TOKENIZED_DIR = Path("/data0/users/lixiaoyang/reproductions/en_sw_paired_lora8k/inputs/en_train_tokenized/train")
ORDER_JSON = Path("/data0/users/lixiaoyang/reproductions/qwen3_sw_sparse_8k_v1/order.json")
PROJ_RE = re.compile(r"^model\.layers\.(\d+)\.(self_attn|mlp)\.(\w+_proj)\.weight$")


def compute_chunked_ce_loss(model, batch: List[dict], denom_tokens: int) -> torch.Tensor:
    length = 8 * math.ceil(max(len(r["input_ids"]) for r in batch) / 8)
    tokens = torch.full((len(batch), length), 151643, dtype=torch.long)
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
        return F.cross_entropy(model.lm_head(z).float(), t, reduction="sum")

    total = sum(
        checkpoint(chunk_fn, h, t, use_reentrant=False)
        for h, t in zip(x.split(128), y.split(128))
    )
    return total / float(denom_tokens)


def cosine_warmup_lr(step_0: int, peak_lr: float, warmup: int, total: int) -> float:
    if step_0 < warmup:
        return peak_lr * ((step_0 + 1) / float(warmup))
    prog = (step_0 - warmup) / float(max(1, total - warmup))
    return peak_lr * 0.5 * (1.0 + math.cos(math.pi * prog))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--n-rows", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.monotonic()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)

    order = json.loads(ORDER_JSON.read_text())
    ds = load_from_disk(str(EN_TOKENIZED_DIR))
    sel_idx = order[-args.n_rows :]  # strictly held-out tail 64 EN rows
    rows = [ds[i] for i in sel_idx]

    print(f"[Recovery] name={args.name} | src={args.model_path} | rows={len(rows)} | steps={args.steps} | lr={args.lr}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    ).cuda()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Train all 36 blocks' 7 linear projections with CPU-offloaded FP32 AdamW
    trainable = []
    for name, p in model.named_parameters():
        if PROJ_RE.match(name):
            p.requires_grad_(True)
            trainable.append((name, p))
        else:
            p.requires_grad_(False)

    # CPU FP32 master weights + AdamW states
    master = {n: p.detach().float().cpu() for n, p in trainable}
    exp_avg = {n: torch.zeros_like(w) for n, w in master.items()}
    exp_avg_sq = {n: torch.zeros_like(w) for n, w in master.items()}
    beta1, beta2, eps, wd = 0.9, 0.999, 1e-8, 0.01

    rng = torch.Generator().manual_seed(args.seed)
    # Build deterministic stream of batches (bs=8, micro=2 x accum=4)
    bs, micro = 8, 2
    stream = []
    while len(stream) < args.steps * bs:
        perm = torch.randperm(len(rows), generator=rng).tolist()
        stream.extend(perm)

    trace = []
    model.train()
    for step in range(args.steps):
        batch_ids = stream[step * bs : (step + 1) * bs]
        batch_rows = [rows[i] for i in batch_ids]
        denom = sum(sum(1 for t in r["labels"][1:] if t != -100) for r in batch_rows)

        for _, p in trainable:
            p.grad = None

        loss_val = 0.0
        for mb_i in range(0, bs, micro):
            mb = batch_rows[mb_i : mb_i + micro]
            l = compute_chunked_ce_loss(model, mb, denom)
            l.backward()
            loss_val += float(l.detach().cpu())

        # Clip grad norm
        gn_sq = 0.0
        for _, p in trainable:
            if p.grad is not None:
                gn_sq += float(p.grad.detach().float().pow(2).sum().cpu())
        gn = math.sqrt(gn_sq)
        clip_scale = min(1.0, 1.0 / max(gn, 1e-12))

        lr = cosine_warmup_lr(step, args.lr, warmup=3, total=args.steps)
        bc1 = 1.0 - beta1 ** (step + 1)
        bc2 = 1.0 - beta2 ** (step + 1)

        with torch.no_grad():
            for n, p in trainable:
                g = p.grad.detach().float().cpu() * clip_scale
                p.grad = None
                w = master[n]
                m = exp_avg[n]
                v = exp_avg_sq[n]
                w.mul_(1.0 - lr * wd)
                m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                step_size = lr / bc1
                denom_v = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                w.addcdiv_(m, denom_v, value=-step_size)
                p.copy_(w.to(dtype=torch.bfloat16, device=p.device, non_blocking=True))

        rec = {"step": step + 1, "loss": round(loss_val, 5), "grad_norm": round(gn, 4), "lr": lr}
        trace.append(rec)
        if (step + 1) in (1, 5, 10, 15, 20, 25):
            print(f"  step {step+1:2d}/{args.steps} | loss={loss_val:.4f} | gn={gn:.3f} | lr={lr:.2e}", flush=True)

    # Save recovered model + tokenizer files copied from source
    model.save_pretrained(str(out_dir), safe_serialization=True)
    src_p = Path(args.model_path)
    for fname in ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json", "generation_config.json", "added_tokens.json"]:
        fp = src_p / fname
        if fp.exists():
            shutil.copy2(fp, out_dir / fname)

    meta = {
        "name": args.name,
        "source_model": args.model_path,
        "n_rows": args.n_rows,
        "row_indices_in_order": sel_idx[:5],
        "steps": args.steps,
        "lr": args.lr,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "trace": trace,
    }
    (out_dir / "recovery_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[Recovery] DONE {args.name} in {meta['elapsed_sec']:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
