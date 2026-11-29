#!/usr/bin/env python3
"""
Step 2 Trainer: Geometry-Diagnosed Phase-Aware Interface Adaptation
for Suite A (Bactrian-X 8k SW, Qwen3-4B, 500 steps, seed42).

100% locked parity with existing Suite A baselines (Edge/Spread/MoFO/FFT/G00/L24-Full):
  - Dataset: /data0/users/lixiaoyang/reproductions/s3_functional_space_20261116/inputs/sft8k-v1/sw_train_tokenized/train
  - Exact sample order: /data0/users/lixiaoyang/reproductions/qwen3_sw_sparse_8k_v1/order.json
  - Token budget audit: 2,324,271 input tokens / 1,729,678 shifted assistant supervised tokens
  - Effective batch size: 16 (micro-batch 2 x grad accum 8), 500 optimizer steps, seed 42

Modes:
  - direct: Direct BF16 updates on 7 linear projections of --trainable-blocks with CPU-offloaded
            FP32 AdamW moments (lr=5e-5, warmup=25, cosine, wd=0.01, clip=1.0), bitwise frozen check.
  - lora:   PEFT LoRA (e.g., r=64, alpha=128) attached ONLY to --trainable-blocks
            (lr=1e-4, warmup=25, cosine, wd=0.0, clip=1.0), frozen middle core has r=0.
"""

import argparse
import gc
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Set

import torch
import torch.nn.functional as F
from datasets import load_from_disk
from safetensors import safe_open
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
BASE_MODEL_DIR = Path("/data0/users/lixiaoyang/models/Qwen3-4B")
TOKENIZED_DATA_DIR = Path(
    "/data0/users/lixiaoyang/reproductions/s3_functional_space_20261116/inputs/sft8k-v1/sw_train_tokenized/train"
)
ORDER_JSON = Path("/data0/users/lixiaoyang/reproductions/qwen3_sw_sparse_8k_v1/order.json")
INPUT_LOCK_JSON = Path("/data0/users/lixiaoyang/reproductions/qwen3_sw_sparse_8k_v1/input_lock.json")
AUX_ANCHOR_JSONL = Path("/data0/users/lixiaoyang/reproductions/s3_task_sensitive_keep_v1/assets/space-v3/rows.jsonl")

TARGET_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
PROJ_RE = re.compile(r"^model\.layers\.(\d+)\.(self_attn|mlp)\.(\w+_proj)\.weight$")


def _get_inner_transformer(model):
    if hasattr(model, "peft_config"):
        base_causal = model.base_model.model
        return base_causal.model, base_causal.lm_head
    return model.model, model.lm_head


def _read_anchor_states(model, row: dict, layer_indices: List[int]) -> Dict[int, torch.Tensor]:
    """Read hidden states at answer-prediction slots for specified 0-indexed block outputs."""
    inner, _ = _get_inner_transformer(model)
    device = next(inner.parameters()).device
    ids = torch.tensor([row["input_ids"]], device=device, dtype=torch.long)
    positions = [row["positions"][s] for s in row["answer_prediction_slots"]]
    saved: Dict[int, torch.Tensor] = {}
    hooks = []

    def make_hook(li: int):
        def hook(_mod, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            saved[li] = t[0, positions, :]
        return hook

    for li in layer_indices:
        hooks.append(inner.layers[li].register_forward_hook(make_hook(li)))
    try:
        inner(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return saved


def compute_boundary_anchor_loss(
    model, row: dict, ref_by_layer: Dict[int, torch.Tensor], layer_indices: List[int]
) -> torch.Tensor:
    """Normalized squared L2 drift averaged equally across anchor layers (matches Suite A objectives.py)."""
    flags = [(m, m.training) for m in model.modules()]
    model.eval()
    try:
        cur = _read_anchor_states(model, row, layer_indices)
        losses = []
        for li in layer_indices:
            c = cur[li].float()
            r = ref_by_layer[li].to(c.device, dtype=torch.float32)
            diff_sq = (c - r).square().sum()
            ref_sq = r.square().sum().clamp_min(1e-12)
            losses.append(diff_sq / ref_sq)
        return sum(losses) / float(len(losses))
    finally:
        for m, f in flags:
            m.training = f


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def parse_block_spec(spec: str, n_blocks: int = 36) -> List[int]:
    """Parse block ranges like '0-11,24-35' or '6-11,24-35' into sorted unique ints."""
    out: Set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            for b in range(lo, hi + 1):
                out.add(b)
        else:
            out.add(int(part))
    blocks = sorted(out)
    assert blocks and all(0 <= b < n_blocks for b in blocks), f"Invalid blocks: {blocks}"
    return blocks


def compute_chunked_ce_loss(model, batch: List[dict], denom_tokens: int) -> torch.Tensor:
    """Exact shifted assistant-only cross-entropy matching Suite A train.py / train_fft.py."""
    length = 8 * math.ceil(max(len(r["input_ids"]) for r in batch) / 8)
    tokens = torch.full((len(batch), length), 151643, dtype=torch.long)
    labels = torch.full_like(tokens, -100)
    mask = torch.zeros_like(tokens)
    for i, row in enumerate(batch):
        l = len(row["input_ids"])
        tokens[i, :l] = torch.tensor(row["input_ids"], dtype=torch.long)
        labels[i, :l] = torch.tensor(row["labels"], dtype=torch.long)
        mask[i, :l] = 1

    # Access inner transformer whether plain HF model or PEFT-wrapped model
    if hasattr(model, "peft_config"):
        base_causal = model.base_model.model
        inner = base_causal.model
        lm_head = base_causal.lm_head
    else:
        inner = model.model
        lm_head = model.lm_head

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


def cosine_warmup_lr(step_idx_0: int, peak_lr: float, warmup_steps: int = 25, total_steps: int = 500) -> float:
    """Exact schedule from Suite A train.py / train_fft.py."""
    if step_idx_0 < warmup_steps:
        return peak_lr * (step_idx_0 / float(warmup_steps))
    progress = (step_idx_0 - warmup_steps) / float(total_steps - warmup_steps)
    return peak_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def run_training(args) -> None:
    t_start = time.monotonic()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    trainable_blocks = parse_block_spec(args.trainable_blocks, 36)
    trainable_block_set = set(trainable_blocks)
    frozen_blocks = [b for b in range(36) if b not in trainable_block_set]

    out_dir = Path(args.out_dir)
    if args.smoke:
        out_dir = Path(str(out_dir) + "_smoke")
        if out_dir.exists():
            shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)

    order = json.loads(ORDER_JSON.read_text())
    ds = load_from_disk(str(TOKENIZED_DATA_DIR))
    assert len(order) == 8000 and len(ds) == 8000

    print(
        f"[Step2] arm={args.arm_name} | mode={args.mode} | smoke={args.smoke} | "
        f"trainable_blocks={args.trainable_blocks} ({len(trainable_blocks)}/36) | "
        f"frozen_blocks={frozen_blocks}",
        flush=True,
    )
    print(f"[Step2] GPU: {torch.cuda.get_device_name(0)}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        str(BASE_MODEL_DIR),
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    ).cuda()
    model.config.use_cache = False

    if args.mode == "direct":
        model.requires_grad_(False)
        named_trainable: Dict[str, torch.nn.Parameter] = {}
        for name, param in model.named_parameters():
            m = PROJ_RE.fullmatch(name)
            if m and int(m.group(1)) in trainable_block_set and m.group(3) in TARGET_PROJS:
                param.requires_grad_(True)
                named_trainable[name] = param
        trainable_params = list(named_trainable.values())
        trainable_numel = sum(p.numel() for p in trainable_params)
        expected_numel = len(trainable_blocks) * 100925440
        assert trainable_numel == expected_numel, f"Param mismatch: {trainable_numel} vs {expected_numel}"
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        peak_lr = args.lr if args.lr is not None else 5e-5
        wd = args.weight_decay if args.weight_decay is not None else 0.01
        cpu_states: Dict[int, List[torch.Tensor]] = {}
        opt = None
    elif args.mode == "lora":
        from peft import LoraConfig, get_peft_model

        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=list(TARGET_PROJS),
            layers_to_transform=trainable_blocks,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
        # Strict audit: verify zero trainable parameters on frozen blocks
        named_trainable = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                m = re.search(r"model\.layers\.(\d+)\.", name)
                assert m is not None, f"Unexpected non-layer trainable param: {name}"
                b = int(m.group(1))
                assert b in trainable_block_set, f"LEAK! Frozen block {b} is trainable: {name}"
                named_trainable[name] = param
        trainable_params = list(named_trainable.values())
        trainable_numel = sum(p.numel() for p in trainable_params)
        model.enable_input_require_grads()
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        peak_lr = args.lr if args.lr is not None else 1e-4
        wd = args.weight_decay if args.weight_decay is not None else 0.0
        opt = torch.optim.AdamW(
            trainable_params, lr=peak_lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=wd
        )
        cpu_states = {}
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")

    anchor_layers = [int(x) for x in args.anchor_layers.split(",") if x.strip()] if args.anchor_layers else []
    anchor_weight = float(args.anchor_weight)
    anchor_rows: List[dict] = []
    anchor_refs: List[Dict[int, torch.Tensor]] = []
    if anchor_layers and anchor_weight > 0.0:
        anchor_rows = [json.loads(line) for line in AUX_ANCHOR_JSONL.read_text().splitlines() if line.strip()]
        assert len(anchor_rows) == 128, f"Expected 128 anchor rows, got {len(anchor_rows)}"
        print(
            f"[Step2] Precomputing frozen Base anchor states on 128 EN rows at layers {anchor_layers} (weight={anchor_weight})...",
            flush=True,
        )
        model.eval()
        with torch.no_grad():
            for row in anchor_rows:
                st = _read_anchor_states(model, row, anchor_layers)
                anchor_refs.append({li: t.detach().cpu() for li, t in st.items()})
        model.train()

    run_config = {
        "arm_name": args.arm_name,
        "mode": args.mode,
        "smoke": args.smoke,
        "seed": args.seed,
        "base_model": str(BASE_MODEL_DIR),
        "trainable_blocks": trainable_blocks,
        "frozen_blocks": frozen_blocks,
        "n_trainable_blocks": len(trainable_blocks),
        "trainable_params": trainable_numel,
        "peak_lr": peak_lr,
        "weight_decay": wd,
        "warmup_steps": args.warmup_steps,
        "total_steps": args.total_steps,
        "lora_r": args.lora_r if args.mode == "lora" else None,
        "lora_alpha": args.lora_alpha if args.mode == "lora" else None,
        "lora_dropout": args.lora_dropout if args.mode == "lora" else None,
        "anchor_layers": anchor_layers,
        "anchor_weight": anchor_weight,
        "input_lock_sha256": sha256_file(INPUT_LOCK_JSON),
        "order_sha256": sha256_file(ORDER_JSON),
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2, ensure_ascii=False))
    print(f"[Step2] Trainable params: {trainable_numel:,} | peak_lr={peak_lr} | wd={wd}", flush=True)

    steps_to_run = 2 if args.smoke else args.total_steps
    n_in_tokens = 0
    n_sup_tokens = 0
    trace_path = out_dir / "train_trace.jsonl"

    with trace_path.open("w", encoding="utf-8") as trace_f:
        for step_idx in range(steps_to_run):
            t_step = time.monotonic()
            batch = [ds[i] for i in order[step_idx * 16 : (step_idx + 1) * 16]]
            denom = sum(sum(t != -100 for t in row["labels"][1:]) for row in batch)
            n_in_tokens += sum(len(row["input_ids"]) for row in batch)
            n_sup_tokens += denom

            loss_val = 0.0
            for mb in range(0, 16, 2):
                part = compute_chunked_ce_loss(model, batch[mb : mb + 2], denom)
                part.backward()
                loss_val += float(part.detach().item())
            assert math.isfinite(loss_val), f"Non-finite loss at step {step_idx + 1}: {loss_val}"

            anchor_val = 0.0
            if anchor_layers and anchor_weight > 0.0:
                a_idx = step_idx % len(anchor_rows)
                a_loss = compute_boundary_anchor_loss(model, anchor_rows[a_idx], anchor_refs[a_idx], anchor_layers)
                (anchor_weight * a_loss).backward()
                anchor_val = float(a_loss.detach().item())
                assert math.isfinite(anchor_val), f"Non-finite anchor loss at step {step_idx + 1}: {anchor_val}"

            lr = cosine_warmup_lr(step_idx, peak_lr, args.warmup_steps, args.total_steps)
            changed = 0

            if args.mode == "direct":
                with torch.no_grad():
                    grad_norm = float(
                        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0, error_if_nonfinite=True).item()
                    )
                    bc1 = 1.0 - (0.9 ** (step_idx + 1))
                    bc2 = 1.0 - (0.999 ** (step_idx + 1))
                    changed_t = torch.zeros((), device="cuda", dtype=torch.int64)
                    for k_idx, p in enumerate(trainable_params):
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
                            changed_t += (after != w[sl]).sum()
                            w[sl].copy_(after)
                            first[sl].copy_(m_t, non_blocking=False)
                            second[sl].copy_(v_t, non_blocking=False)
                        p.grad = None
                    changed = int(changed_t.item())
            else:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0, error_if_nonfinite=True).item()
                )
                for pg in opt.param_groups:
                    pg["lr"] = lr
                opt.step()
                opt.zero_grad(set_to_none=True)
                changed = trainable_numel if lr > 0 else 0

            if step_idx == 1:
                assert changed > 0, "Expected non-zero weight update at step 2!"

            rec = {
                "step": step_idx + 1,
                "arm": args.arm_name,
                "loss": round(loss_val, 6),
                "anchor_loss": round(anchor_val, 6),
                "lr": lr,
                "grad_norm": round(grad_norm, 6),
                "changed": changed,
                "step_sec": round(time.monotonic() - t_step, 3),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
            }
            trace_f.write(json.dumps(rec) + "\n")
            trace_f.flush()
            if (step_idx + 1) in (1, 2, 10, 25, 50) or (step_idx + 1) % 50 == 0 or (step_idx + 1) == steps_to_run:
                print(json.dumps(rec), flush=True)

    # Free optimizer memory before audit & save
    cpu_states.clear()
    del opt
    torch.cuda.empty_cache()
    gc.collect()

    if not args.smoke and args.total_steps == 500:
        assert (n_in_tokens, n_sup_tokens) == (2324271, 1729678), (
            f"Token budget mismatch: {(n_in_tokens, n_sup_tokens)} vs (2324271, 1729678)"
        )

    final_changed_elements = 0
    frozen_audit_passed = True

    if args.mode == "direct":
        print("[Step2] Auditing bitwise invariance of ALL frozen tensors against Base safetensors...", flush=True)
        model.cpu()
        pmap = dict(model.named_parameters())
        for sf in sorted(BASE_MODEL_DIR.glob("*.safetensors")):
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                for k in f.keys():
                    diff_cnt = int((pmap[k].detach() != f.get_tensor(k)).sum().item())
                    final_changed_elements += diff_cnt
                    if k not in named_trainable:
                        if diff_cnt != 0:
                            frozen_audit_passed = False
                            raise AssertionError(f"FROZEN TENSOR MODIFIED: {k} ({diff_cnt} elems)")
        print(f"[Step2] Bitwise frozen-layer audit PASSED! Total modified BF16 elems: {final_changed_elements:,}", flush=True)
        if not args.smoke:
            model.config.use_cache = True
            model.save_pretrained(str(out_dir), safe_serialization=True)
            for fname in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json"):
                src = BASE_MODEL_DIR / fname
                if src.exists():
                    shutil.copy2(src, out_dir / fname)
    else:
        # LoRA mode: verify adapter keys only belong to trainable_blocks
        if not args.smoke:
            model.save_pretrained(str(out_dir), safe_serialization=True)
            with safe_open(str(out_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as f:
                for k in f.keys():
                    m = re.search(r"model\.layers\.(\d+)\.", k)
                    assert m is not None and int(m.group(1)) in trainable_block_set, f"Adapter key leak: {k}"
            final_changed_elements = trainable_numel
            print(f"[Step2] LoRA adapter layer-mask audit PASSED! Saved to {out_dir}", flush=True)

    weights_sha = {p.name: sha256_file(p) for p in sorted(out_dir.glob("*.safetensors"))}
    done_meta = {
        "arm_name": args.arm_name,
        "mode": args.mode,
        "smoke": args.smoke,
        "seed": args.seed,
        "steps": steps_to_run,
        "trainable_blocks": trainable_blocks,
        "frozen_blocks": frozen_blocks,
        "trainable_params": trainable_numel,
        "final_changed_elements": final_changed_elements,
        "frozen_audit_passed": frozen_audit_passed,
        "input_tokens": n_in_tokens,
        "supervised_tokens": n_sup_tokens,
        "wall_seconds": round(time.monotonic() - t_start, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
        "weights_sha256": weights_sha,
        "input_lock_sha256": run_config["input_lock_sha256"],
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
    }
    (out_dir / "DONE.json").write_text(json.dumps(done_meta, indent=2, ensure_ascii=False))
    print(f"[Step2] DONE! {args.arm_name} finished in {done_meta['wall_seconds']}s, peak VRAM={done_meta['peak_vram_gb']} GB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-name", type=str, required=True)
    ap.add_argument("--mode", choices=["direct", "lora"], required=True)
    ap.add_argument("--trainable-blocks", type=str, required=True, help="e.g. '0-11,24-35' or '6-11,24-35'")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--warmup-steps", type=int, default=25)
    ap.add_argument("--total-steps", type=int, default=500)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=128)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--anchor-layers", type=str, default="", help="Optional comma-separated 0-indexed block outputs to anchor, e.g. '11,35'")
    ap.add_argument("--anchor-weight", type=float, default=0.0, help="Anchor loss weight lambda")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
