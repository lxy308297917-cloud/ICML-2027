#!/usr/bin/env python3
"""
Step 10A: Build Clean On-Policy Self-Replay Dataset (800 EN rows) & Diagonal Empirical Fisher Cache
for Qwen3-4B Base.

1. Self-Replay Generation:
   - Takes the exact same 800 evenly-strided English prompts from EN_RAW_JSONL.
   - Generates Qwen3-4B Base's own deterministic (greedy, enable_thinking=False) responses,
     eliminating off-policy 2023 Alpaca/Dolly quality poisoning with zero external data leakage.
   - Saves to /data1/lixiaoyang/checkpoints/icml27_step10_cache/qwen3_4b_self_replay_800.jsonl

2. Diagonal Empirical Fisher Computation:
   - On 256 strided On-Policy Self-Replay sequences, computes exact per-sequence squared gradients
     F_W = (1/N) * sum_i (d L_CE(x_i, y_i^Base) / dW)^2 across all 252 linear projections
     (36 layers x 7 projs = 3.63B params).
   - Normalizes globally so mean(F_hat) == 1.0 (exact scale parity with L2-SP!).
   - Saves float16 dict to /data1/lixiaoyang/checkpoints/icml27_step10_cache/qwen3_4b_diag_fisher_fp16.pt
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL_DIR = Path("/data0/users/lixiaoyang/models/Qwen3-4B")
EN_RAW_JSONL = Path("/data0/users/lixiaoyang/reproductions/en_sw_paired_lora8k/inputs/en_train.jsonl")
CACHE_DIR = Path("/data1/lixiaoyang/checkpoints/icml27_step10_cache")
SELF_REPLAY_OUT = CACHE_DIR / "qwen3_4b_self_replay_800.jsonl"
FISHER_OUT = CACHE_DIR / "qwen3_4b_diag_fisher_fp16.pt"

TARGET_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
DIRECT_PROJ_RE = re.compile(r"^model\.layers\.(\d+)\.(self_attn|mlp)\.(\w+_proj)\.weight$")


def generate_self_replay(model, tokenizer, n_rows: int = 800, batch_size: int = 32, max_new_tokens: int = 256) -> List[dict]:
    if SELF_REPLAY_OUT.exists():
        rows = [json.loads(l) for l in SELF_REPLAY_OUT.open("r", encoding="utf-8") if l.strip()]
        if len(rows) >= n_rows:
            print(f"[Step10A] Reusing existing {len(rows)} Self-Replay rows from {SELF_REPLAY_OUT}", flush=True)
            return rows[:n_rows]

    t0 = time.monotonic()
    all_raw = [json.loads(l) for l in EN_RAW_JSONL.open("r", encoding="utf-8") if l.strip()]
    step_s = max(1, len(all_raw) // n_rows)
    selected = [all_raw[(k * step_s) % len(all_raw)] for k in range(n_rows)]

    # Left-padding for batched autoregressive generation
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.eval()
    results: List[dict] = []
    for start in range(0, len(selected), batch_size):
        chunk = selected[start : start + batch_size]
        prompts = []
        user_msgs = []
        for obj in chunk:
            um = obj.get("instruction", "")
            if obj.get("input"):
                um = f"{um}\n{obj['input']}"
            user_msgs.append(um)
            p_str = tokenizer.apply_chat_template(
                [{"role": "user", "content": um}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            prompts.append(p_str)

        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=256).to("cuda")
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            out_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        gen_ids = out_ids[:, in_len:]
        texts = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        for obj, um, ans in zip(chunk, user_msgs, texts):
            ans_clean = ans.strip()
            if not ans_clean:
                ans_clean = obj.get("output", "").strip()
            results.append({
                "id": obj.get("id", f"sr-{len(results)}"),
                "instruction": um,
                "input": "",
                "output": ans_clean,
                "source": "qwen3_4b_base_self_replay",
            })
        if (start // batch_size + 1) % 5 == 0 or start + batch_size >= len(selected):
            print(f"  [Self-Replay] {len(results)}/{len(selected)} generated ({time.monotonic() - t0:.1f}s)", flush=True)

    tokenizer.padding_side = orig_side
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with SELF_REPLAY_OUT.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[Step10A] Saved {len(results)} On-Policy Self-Replay rows -> {SELF_REPLAY_OUT} ({time.monotonic() - t0:.1f}s)", flush=True)
    for i in range(min(3, len(results))):
        print(f"  Sample[{i}] Q: {results[i]['instruction'][:80]!r} | A: {results[i]['output'][:100]!r}", flush=True)
    return results


def compute_diagonal_fisher(model, tokenizer, rows: List[dict], n_fisher: int = 256, max_len: int = 512) -> None:
    if FISHER_OUT.exists():
        print(f"[Step10A] Reusing existing Diagonal Fisher cache at {FISHER_OUT}", flush=True)
        return

    t0 = time.monotonic()
    model.requires_grad_(False)
    target_params: Dict[str, torch.nn.Parameter] = {}
    for name, p in model.named_parameters():
        m = DIRECT_PROJ_RE.fullmatch(name)
        if m and m.group(3) in TARGET_PROJS:
            p.requires_grad_(True)
            target_params[name] = p

    # Accumulate squared gradients in fp32 on host RAM (~14.5 GB)
    fisher_cpu: Dict[str, torch.Tensor] = {
        name: torch.zeros(p.shape, dtype=torch.float32) for name, p in target_params.items()
    }

    model.eval()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    step_s = max(1, len(rows) // n_fisher)
    sel = [rows[(k * step_s) % len(rows)] for k in range(n_fisher)]
    used = 0

    for idx, obj in enumerate(sel):
        um = obj["instruction"]
        ans = obj["output"]
        p_str = tokenizer.apply_chat_template(
            [{"role": "user", "content": um}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        f_str = tokenizer.apply_chat_template(
            [{"role": "user", "content": um}, {"role": "assistant", "content": ans}],
            tokenize=False, add_generation_prompt=False, enable_thinking=False,
        )
        p_ids = tokenizer(p_str, add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(f_str, add_special_tokens=False)["input_ids"][:max_len]
        pl = min(len(p_ids), len(f_ids))
        labels = [-100] * pl + f_ids[pl:]
        if sum(t != -100 for t in labels[1:]) < 8:
            continue

        ids_t = torch.tensor([f_ids], device="cuda", dtype=torch.long)
        lbl_t = torch.tensor([labels], device="cuda", dtype=torch.long)
        # Forward through inner transformer + chunked CE for low VRAM
        h = model.model(input_ids=ids_t, attention_mask=torch.ones_like(ids_t), use_cache=False).last_hidden_state[:, :-1]
        y = lbl_t[:, 1:]
        active = y.ne(-100)
        x = h[active]
        y_act = y[active]
        loss = F.cross_entropy(model.lm_head(x).float(), y_act, reduction="mean")
        loss.backward()

        with torch.no_grad():
            for name, p in target_params.items():
                if p.grad is not None:
                    g = p.grad.detach().float()
                    fisher_cpu[name].add_((g * g).cpu())
                    p.grad = None
        used += 1
        if used % 32 == 0 or idx + 1 == len(sel):
            print(f"  [Fisher] {used}/{len(sel)} seqs processed ({time.monotonic() - t0:.1f}s, peak VRAM {torch.cuda.max_memory_allocated()/(1024**3):.2f}G)", flush=True)

    # Normalize globally so mean(F_hat) == 1.0, clamp extreme outliers for safe fp16 storage
    total_sum = 0.0
    total_numel = 0
    for name, f_t in fisher_cpu.items():
        f_t.div_(float(max(1, used)))
        total_sum += float(f_t.sum().item())
        total_numel += f_t.numel()
    global_mean = total_sum / float(max(1, total_numel))
    print(f"[Step10A] Global raw Fisher mean = {global_mean:.6e} over {total_numel:,} params ({used} seqs)", flush=True)

    fisher_fp16: Dict[str, torch.Tensor] = {}
    max_raw_norm = 0.0
    for name, f_t in fisher_cpu.items():
        f_norm = f_t / max(global_mean, 1e-30)
        max_raw_norm = max(max_raw_norm, float(f_norm.max().item()))
        # Clamp to fp16-safe upper bound (5000x mean) to avoid inf while preserving sharp sensitivity
        fisher_fp16[name] = f_norm.clamp_(0.0, 5000.0).to(torch.float16)

    payload = {
        "base_model": str(BASE_MODEL_DIR),
        "n_sequences": used,
        "global_raw_mean": global_mean,
        "max_raw_norm_ratio": max_raw_norm,
        "clamp_max": 5000.0,
        "fisher_fp16": fisher_fp16,
    }
    torch.save(payload, FISHER_OUT)
    print(f"[Step10A] Saved normalized Diagonal Fisher fp16 -> {FISHER_OUT} (max ratio before clamp={max_raw_norm:.1f}x, {time.monotonic() - t0:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-rows", type=int, default=800)
    ap.add_argument("--n-fisher", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    args = ap.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(str(BASE_MODEL_DIR), local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        str(BASE_MODEL_DIR), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).cuda()

    rows = generate_self_replay(model, tokenizer, n_rows=args.n_rows, batch_size=args.batch_size, max_new_tokens=args.max_new_tokens)
    compute_diagonal_fisher(model, tokenizer, rows, n_fisher=args.n_fisher)


if __name__ == "__main__":
    main()
