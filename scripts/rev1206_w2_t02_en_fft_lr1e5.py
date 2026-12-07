#!/usr/bin/env python3
"""
Rev1206 W2-3 (R2): T0.2 English Bactrian-X 8k FFT Control at Locked lr=1e-5 + FP32-Master.

Closes R2 from REVISION_TRACKER.md:
  Re-runs EN-FFT 8k (exact ID-matched 8,000 English Alpaca/Dolly pairs in locked order.json)
  with FP32MasterCPUAdamW + locked peak lr=1e-5 (500 steps, bs=16, warmup=25, wd=0.01, seed=42),
  then evaluates V2 Belebele-EN (n=900, clip=0) + locked EN3 (GSM8K, IFEval, HumanEval+).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List

WORKTREE_ROOT = Path(__file__).resolve().parents[1]
BASE_MODEL = Path("/data0/users/lixiaoyang/models/Qwen3-4B")
EN_TOK_DIR = Path("/data0/users/lixiaoyang/reproductions/en_sw_paired_lora8k/inputs/en_train_tokenized")
ORDER_JSON = Path("/data0/users/lixiaoyang/reproductions/qwen3_sw_sparse_8k_v1/order.json")
CKPT_DIR = Path("/data1/lixiaoyang/checkpoints/rev1206_w2_t02/en_fft_8k_lr1e5_fp32m")
OUT_DIR = WORKTREE_ROOT / "results" / "rev1206_w2_t02"
PY_TRAIN = "/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python"


def train_en_fft_lr1e5():
    if (CKPT_DIR / "DONE.json").exists():
        print(f"[W2-T02] SKIP training (DONE.json exists at {CKPT_DIR})", flush=True)
        return json.loads((CKPT_DIR / "DONE.json").read_text(encoding="utf-8"))

    import torch
    import torch.nn.functional as F
    from datasets import load_from_disk
    from torch.utils.checkpoint import checkpoint
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(WORKTREE_ROOT / "scripts"))
    from fp32_master_adamw import FP32MasterCPUAdamW
    import train_fft_fp32m as tfft

    t0 = time.monotonic()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    if CKPT_DIR.exists():
        shutil.rmtree(CKPT_DIR)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    ds_loaded = load_from_disk(str(EN_TOK_DIR))
    ds = ds_loaded["train"] if hasattr(ds_loaded, "keys") else ds_loaded
    order = json.loads(ORDER_JSON.read_text(encoding="utf-8"))
    assert len(ds) == 8000 and len(order) == 8000

    tokenizer = AutoTokenizer.from_pretrained(str(BASE_MODEL), local_files_only=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 151643
    model = AutoModelForCausalLM.from_pretrained(
        str(BASE_MODEL), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).cuda()
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(True)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    named_params = list(model.named_parameters())
    trainable_numel = sum(p.numel() for _, p in named_params if p.requires_grad)
    cpu_opt = FP32MasterCPUAdamW(
        named_params=named_params,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
        max_grad_norm=1.0,
        fp32_master=True,
        fp32_grad_accum=True,
    )

    total_steps = 500
    warmup_steps = 25
    peak_lr = 1e-5
    bs = 16
    n_in = 0
    n_sup = 0
    print(f"[W2-T02] Training en_fft_8k_lr1e5_fp32m | params={trainable_numel:,} | lr={peak_lr} | steps={total_steps}", flush=True)

    with (CKPT_DIR / "train_trace.jsonl").open("w", encoding="utf-8") as tf:
        for step_idx in range(total_steps):
            t_step = time.monotonic()
            batch = [ds[i] for i in order[step_idx * bs : (step_idx + 1) * bs]]
            den = sum(sum(t != -100 for t in row["labels"][1:]) for row in batch)
            n_in += sum(len(r["input_ids"]) for r in batch)
            n_sup += den

            loss_val = 0.0
            for i in range(0, bs, 2):
                part = tfft.compute_chunked_ce_loss(model, batch[i : i + 2], den, pad_token_id=pad_id)
                part.backward()
                loss_val += float(part.item())
            assert math.isfinite(loss_val), f"Non-finite loss at step {step_idx+1}"

            lr = tfft.cosine_warmup_lr(step_idx, peak_lr, warmup_steps, total_steps)
            grad_norm, changed_step = cpu_opt.step(step_idx + 1, lr)
            rec = {
                "step": step_idx + 1, "loss": round(loss_val, 5), "lr": lr,
                "grad_norm": round(grad_norm, 4), "step_bf16_changed": int(changed_step),
                "step_sec": round(time.monotonic() - t_step, 3),
            }
            tf.write(json.dumps(rec) + "\n")
            if (step_idx + 1) in (1, 10, 25, 50, 100, 200, 300, 400, 500):
                print(
                    f"  [step {step_idx+1:3d}/500] loss={loss_val:.4f} lr={lr:.2e} gnorm={grad_norm:.3f} sec={rec['step_sec']:.2f}",
                    flush=True,
                )

    cpu_opt.sync_master_to_model()
    cpu_opt.remove_hooks()
    unchanged_vs_base, total_checked = tfft.count_bitwise_unchanged_vs_base(model, BASE_MODEL)
    unchanged_pct = round(100.0 * unchanged_vs_base / max(1, total_checked), 3)

    model.config.use_cache = True
    model.cpu().save_pretrained(str(CKPT_DIR), safe_serialization=True)
    tokenizer.save_pretrained(str(CKPT_DIR))
    gen_cfg = BASE_MODEL / "generation_config.json"
    if gen_cfg.exists():
        shutil.copy2(gen_cfg, CKPT_DIR / "generation_config.json")

    done_meta = {
        "arm_name": "en_fft_8k_lr1e5_fp32m",
        "fp32_master": True,
        "lr": peak_lr,
        "steps": total_steps,
        "seed": 42,
        "input_tokens": n_in,
        "supervised_tokens": n_sup,
        "bitwise_unchanged_pct": unchanged_pct,
        "wall_seconds": round(time.monotonic() - t0, 1),
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
    }
    (CKPT_DIR / "DONE.json").write_text(json.dumps(done_meta, indent=2), encoding="utf-8")
    del model, cpu_opt
    gc.collect()
    torch.cuda.empty_cache()
    return done_meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-uuid", type=str, required=True)
    args = ap.parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid
    os.environ["HF_HUB_OFFLINE"] = "1"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_meta = train_en_fft_lr1e5()

    env = dict(os.environ)
    # 1. V2 Belebele-EN (n=900, clip=0)
    v2_out = OUT_DIR / "v2_mc"
    v2_sum = v2_out / "runs" / "en_fft_8k_lr1e5_fp32m" / "summary.json"
    if not v2_sum.exists():
        print("[W2-T02] >>> V2 Belebele-EN ...", flush=True)
        subprocess.run([
            PY_TRAIN, "-u", str(WORKTREE_ROOT / "scripts" / "eval_unified_v2.py"),
            "--config", str(WORKTREE_ROOT / "configs" / "eval_protocol_v2.yaml"),
            "--out-dir", str(v2_out),
            "--arm-id", "en_fft_8k_lr1e5_fp32m",
            "--base-model", str(BASE_MODEL),
            "--checkpoint", str(CKPT_DIR),
            "--kind", "full",
            "--tasks", "belebele:en",
        ], env=env, cwd=str(WORKTREE_ROOT), check=True)
    v2_d = json.loads(v2_sum.read_text(encoding="utf-8"))
    assert int(v2_d["total_n_clipped"]) == 0
    bel_en = round(float(v2_d["results"]["belebele:en"]["acc"]), 2)

    # 2. Locked EN3 generation (GSM8K, IFEval, HumanEval+) via step2_eval_runner.py
    gen_dir = OUT_DIR / "gen_eval" / "en_fft_8k_lr1e5_fp32m"
    sys.path.insert(0, str(WORKTREE_ROOT / "scripts"))
    import step2_eval_runner as s2e
    for stage in ("core", "humaneval"):
        print(f"[W2-T02] >>> EN3 stage={stage} ...", flush=True)
        s2e.run_stage(
            arm_name="en_fft_8k_lr1e5_fp32m",
            ckpt_path=str(CKPT_DIR),
            kind="full",
            lora_r=0,
            task=stage,
            gpu_uuid=args.gpu_uuid,
            eval_root=gen_dir,
            max_user_gpus=4,
        )
    ps = s2e.parse_scores(gen_dir)
    (gen_dir / "parsed_scores.json").write_text(json.dumps(ps, indent=2), encoding="utf-8")
    gsm = round(float(ps["core:sft_v1_gsm8k"]["exact_match,flexible-extract"]) * 100.0, 2)
    ife = round(float(ps["core:sft_v1_ifeval"]["prompt_level_strict_acc,none"]) * 100.0, 2)
    he = round(float(ps["humaneval"]["plus_pass_at_1"]), 2)
    en3 = round((gsm + ife + he) / 3.0, 2)

    summary = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
        "arm_name": "en_fft_8k_lr1e5_fp32m",
        "train": train_meta,
        "belebele_en": bel_en,
        "gsm8k": gsm,
        "ifeval": ife,
        "humaneval_plus": he,
        "en3": en3,
        "delta_en3_vs_base": round(en3 - 79.80, 2),
        "reference_sw_fft_lr1e5_s500": {"gsm8k": 77.79, "ifeval": 70.61, "humaneval_plus": 69.51, "en3": 72.66, "delta_en3_vs_base": -7.14},
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# Rev1206 W2-3 (R2): T0.2 英文 Bactrian-X 8k FFT 对照复测（`lr=1e-5`, FP32-Master）",
        "",
        f"- 日期：{summary['date']} | 训练耗时：{train_meta['wall_seconds']}s | unchanged_vs_base={train_meta['bitwise_unchanged_pct']}%",
        "- 设置：与主实验 `SW-FFT (lr=1e-5, s500, FP32-master)` 完全对齐的超参（500 步、`bs=16`、`lr=1e-5`、`wd=0.01`、`seed=42`、精确同 ID 配对 8,000 条英文样本）。",
        "",
        "| 模型 / 实验组 | GSM8K | IFEval | HumanEval+ | **EN3 均值** | **ΔEN3 vs Base** | Belebele-EN (v2, `n=900, clip=0`) |",
        "|---|---:|---:|---:|---:|---:|---:|",
        "| **Qwen3-4B Base**（参考） | 84.08 | 79.11 | 76.22 | **79.80** | 0.00 pp | **89.67%** |",
        "| **SW-FFT 8k (`lr=1e-5`, FP32-master)**（参考） | 77.79 | 70.61 | 69.51 | **72.66** | **-7.14 pp** | — |",
        f"| **EN-FFT 8k (`lr=1e-5`, FP32-master)**（本复测） | **{gsm:.2f}** | **{ife:.2f}** | **{he:.2f}** | **{en3:.2f}** | **{en3-79.80:+.2f} pp** | **{bel_en:.2f}%** |",
        "| *旧纯 BF16 `EN-FFT 8k (lr=5e-5)`（对照）* | 77.79 | 61.92 | 62.20 | 67.30 | -12.50 pp | 90.67% |",
        "",
    ]
    report_path = WORKTREE_ROOT / "docs" / "REV1206_W2_T02_EN_FFT_LR1E5_REPORT.md"
    report_path.write_text("\n".join(md), encoding="utf-8")
    print(f"[W2-T02] DONE -> EN3={en3:.2f} (Bel-EN={bel_en:.2f}%) | {report_path}", flush=True)


if __name__ == "__main__":
    main()
