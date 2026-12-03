#!/usr/bin/env python3
"""
Rev1203 T0.2: English Bactrian-X 8k Control Experiment (FFT & LoRA-All36 r=64).

Purpose:
  Test whether EN3 forgetting (GSM8K / IFEval / HumanEval+) during multilingual SFT
  is specific to cross-lingual adaptation or caused by off-policy SFT itself.

Exact Hyperparameter Parity with SW 8k Main Experiment (scripts/step2v1_train_geoba.py):
  - Dataset: /data0/users/lixiaoyang/reproductions/en_sw_paired_lora8k/inputs/en_train_tokenized
    (8,000 exact ID-matched pairs to SW 8k: 6,250 Alpaca + 1,750 Dolly original EN answers;
     note: unlike SW Bactrian-X which uses gpt-3.5-turbo outputs, EN uses original Alpaca/Dolly answers.)
  - Sample order: exact locked /data0/users/lixiaoyang/reproductions/qwen3_sw_sparse_8k_v1/order.json
  - Budget: 500 steps, bs=16, warmup=25, cosine LR schedule, seed=42, bf16, grad_clip=1.0
  - FFT (en_fft_8k): all 36 blocks (0-35) 7 projections, lr=5e-5, weight_decay=0.01 (CPU-offloaded AdamW)
  - LoRA-All36 (en_lora_r64_all36_8k): all 36 blocks, r=64, alpha=128, dropout=0.05, lr=1e-4, wd=0.0
  - Checkpoints stored on /data1/lixiaoyang/checkpoints/rev1203_en_control/
  - Evaluations:
      1. Locked EN3 generation tasks (GSM8K, IFEval, HumanEval+) via step2_eval_runner.run_stage()
         writing exclusively into results/rev1203_en_control/eval/<arm>/
      2. Unified Belebele-EN (all 900 items, max_length=2048, bs=1, bf16) via eval_unified_v2.py
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch
from datasets import load_from_disk
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_unified_v2 as ev2
import step2_eval_runner as s2e
import step2v1_train_geoba as s2t

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
BASE_MODEL_DIR = Path("/data0/users/lixiaoyang/models/Qwen3-4B")
EN_TOK_DIR = Path("/data0/users/lixiaoyang/reproductions/en_sw_paired_lora8k/inputs/en_train_tokenized")
EN_RAW_JSONL = Path("/data0/users/lixiaoyang/reproductions/en_sw_paired_lora8k/inputs/en_train.jsonl")
ORDER_JSON = Path("/data0/users/lixiaoyang/reproductions/qwen3_sw_sparse_8k_v1/order.json")

CKPT_ROOT = Path("/data1/lixiaoyang/checkpoints/rev1203_en_control")
OUT_ROOT = PROJECT_ROOT / "results" / "rev1203_en_control"


def train_en_arm(arm_name: str, mode: str, out_dir: Path, seed: int = 42, total_steps: int = 500, warmup_steps: int = 25):
    if (out_dir / "DONE.json").exists():
        print(f"[T0.2] SKIP training {arm_name} (DONE.json exists at {out_dir})", flush=True)
        return json.loads((out_dir / "DONE.json").read_text(encoding="utf-8"))

    t0 = time.monotonic()
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds_loaded = load_from_disk(str(EN_TOK_DIR))
    ds = ds_loaded["train"] if hasattr(ds_loaded, "keys") else ds_loaded
    order_full = json.loads(ORDER_JSON.read_text(encoding="utf-8"))
    assert len(ds) == 8000 and len(order_full) == 8000

    model = AutoModelForCausalLM.from_pretrained(
        str(BASE_MODEL_DIR),
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    ).cuda()
    model.config.use_cache = False
    n_blocks = model.config.num_hidden_layers
    all_blocks = list(range(n_blocks))

    if mode == "direct":
        for p in model.parameters():
            p.requires_grad_(False)
        named_trainable: Dict[str, torch.nn.Parameter] = {}
        for name, param in model.named_parameters():
            if s2t.PROJ_RE.match(name):
                param.requires_grad_(True)
                named_trainable[name] = param
        trainable_params = list(named_trainable.values())
        trainable_numel = sum(p.numel() for p in trainable_params)
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        peak_lr, wd = 5e-5, 0.01
        cpu_states: Dict[int, List[torch.Tensor]] = {}
        opt = None
    elif mode == "lora":
        lora_cfg = LoraConfig(
            r=64,
            lora_alpha=128,
            lora_dropout=0.05,
            target_modules=list(s2t.TARGET_PROJS),
            layers_to_transform=all_blocks,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        trainable_numel = sum(p.numel() for p in trainable_params)
        model.enable_input_require_grads()
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        peak_lr, wd = 1e-4, 0.0
        opt = torch.optim.AdamW(trainable_params, lr=peak_lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=wd)
        cpu_states = {}
    else:
        raise ValueError(mode)

    bs = 16
    sample_stream = list(order_full)
    print(
        f"[T0.2] Training {arm_name} | mode={mode} | steps={total_steps} | bs={bs} | "
        f"lr={peak_lr} | wd={wd} | params={trainable_numel:,}",
        flush=True,
    )

    n_in_tokens = 0
    n_sup_tokens = 0
    trace_path = out_dir / "train_trace.jsonl"
    with trace_path.open("w", encoding="utf-8") as tf:
        for step_idx in range(total_steps):
            t_step = time.monotonic()
            batch = [ds[i] for i in sample_stream[step_idx * bs : (step_idx + 1) * bs]]
            denom = sum(sum(t != -100 for t in row["labels"][1:]) for row in batch)
            n_in_tokens += sum(len(row["input_ids"]) for row in batch)
            n_sup_tokens += denom

            loss_val = 0.0
            for micro_start in range(0, bs, 2):
                loss = s2t.compute_chunked_ce_loss(model, batch[micro_start : micro_start + 2], denom)
                loss.backward()
                loss_val += float(loss.detach().item())

            lr = s2t.cosine_warmup_lr(step_idx, peak_lr, warmup_steps, total_steps)
            if mode == "direct":
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0, error_if_nonfinite=True).item())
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
                        w = p.data
                        g = p.grad
                        rows_n = w.shape[0]
                        for r0 in range(0, rows_n, 2048):
                            r1 = min(r0 + 2048, rows_n)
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
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0, error_if_nonfinite=True).item())
                for pg in opt.param_groups:
                    pg["lr"] = lr
                opt.step()
                opt.zero_grad(set_to_none=True)

            rec = {
                "step": step_idx + 1,
                "arm": arm_name,
                "loss": round(loss_val, 5),
                "lr": lr,
                "grad_norm": round(grad_norm, 4),
                "step_sec": round(time.monotonic() - t_step, 3),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
            }
            tf.write(json.dumps(rec) + "\n")
            tf.flush()
            if (step_idx + 1) in (1, 10, 50) or (step_idx + 1) % 100 == 0 or (step_idx + 1) == total_steps:
                print(json.dumps(rec), flush=True)

    cpu_states.clear()
    del opt
    torch.cuda.empty_cache()
    gc.collect()

    if mode == "direct":
        model.cpu()
        model.config.use_cache = True
        model.save_pretrained(str(out_dir), safe_serialization=True)
        for fname in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json"):
            src = BASE_MODEL_DIR / fname
            if src.exists():
                shutil.copy2(src, out_dir / fname)
    else:
        model.save_pretrained(str(out_dir), safe_serialization=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    done_meta = {
        "arm_name": arm_name,
        "mode": mode,
        "seed": seed,
        "steps": total_steps,
        "peak_lr": peak_lr,
        "weight_decay": wd,
        "trainable_params": trainable_numel,
        "input_tokens": n_in_tokens,
        "supervised_tokens": n_sup_tokens,
        "wall_seconds": round(time.monotonic() - t0, 2),
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
    }
    (out_dir / "DONE.json").write_text(json.dumps(done_meta, indent=2, ensure_ascii=False))
    print(f"[T0.2] Finished training {arm_name} in {done_meta['wall_seconds']}s -> {out_dir}", flush=True)
    return done_meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-uuid", required=True)
    args = ap.parse_args()

    t_all = time.monotonic()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    CKPT_ROOT.mkdir(parents=True, exist_ok=True)

    # 1. Train EN-FFT-8k and EN-LoRA-All36-8k
    fft_dir = CKPT_ROOT / "en_fft_8k"
    lora_dir = CKPT_ROOT / "en_lora_r64_all36_8k"
    meta_fft = train_en_arm("en_fft_8k", "direct", fft_dir)
    meta_lora = train_en_arm("en_lora_r64_all36_8k", "lora", lora_dir)

    # 2. Evaluate EN3 (GSM8K, IFEval, HumanEval+) using exact locked generation protocol
    # Merge LoRA into temporary /data1 dir before vLLM (same pattern as Step 9D/10, avoids vLLM Punica rank bug)
    lora_merged_dir = CKPT_ROOT / "en_lora_r64_all36_8k_merged_tmp"
    if not (OUT_ROOT / "eval" / "en_lora_r64_all36_8k" / "humaneval" / "DONE.json").exists():
        if not (lora_merged_dir / "config.json").exists():
            from peft import PeftModel
            print(f"[T0.2] Merging {lora_dir} -> {lora_merged_dir} for vLLM EN3 eval...", flush=True)
            bm = AutoModelForCausalLM.from_pretrained(str(BASE_MODEL_DIR), dtype=torch.bfloat16, local_files_only=True)
            pm = PeftModel.from_pretrained(bm, str(lora_dir))
            mm = pm.merge_and_unload()
            lora_merged_dir.mkdir(parents=True, exist_ok=True)
            mm.save_pretrained(str(lora_merged_dir), safe_serialization=True)
            for fname in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json"):
                src = BASE_MODEL_DIR / fname
                if src.exists():
                    shutil.copy2(src, lora_merged_dir / fname)
            del mm, pm, bm
            gc.collect()

    en3_scores = {}
    for arm, ckpt, kind in [
        ("en_fft_8k", str(fft_dir), "full"),
        ("en_lora_r64_all36_8k", str(lora_merged_dir), "full"),
    ]:
        eval_root = OUT_ROOT / "eval" / arm
        eval_root.mkdir(parents=True, exist_ok=True)
        for stage in ("core", "humaneval"):
            s2e.run_stage(arm, ckpt, kind, 64, stage, args.gpu_uuid, eval_root, max_user_gpus=8)
        parsed = s2e.parse_scores(eval_root)
        gsm = round(parsed["core:sft_v1_gsm8k"]["exact_match,flexible-extract"] * 100.0, 2)
        ife = round(parsed["core:sft_v1_ifeval"]["prompt_level_strict_acc,none"] * 100.0, 2)
        he = round(float(parsed["humaneval"]["plus_pass_at_1"]), 2)
        en3_scores[arm] = {
            "gsm8k": gsm,
            "ifeval": ife,
            "humaneval_plus": he,
            "en3": round((gsm + ife + he) / 3.0, 2),
            "parsed_scores_json": str(eval_root / "parsed_scores.json"),
        }
    if lora_merged_dir.exists():
        shutil.rmtree(lora_merged_dir, ignore_errors=True)

    # 3. Evaluate Belebele-EN under Unified Protocol v2 (900@2048, bs=1, bf16)
    cfg = ev2.load_protocol_config()
    bel_en_out = OUT_ROOT / "belebele_en"
    bel_en = {}
    for arm, ckpt, kind in [
        ("qwen3_4b_base", None, "base"),
        ("en_fft_8k", str(fft_dir), "full"),
        ("en_lora_r64_all36_8k", str(lora_dir), "lora"),
    ]:
        res = ev2.run_single_arm(
            cfg=cfg,
            arm_id=arm,
            base_model=str(BASE_MODEL_DIR),
            checkpoint=ckpt,
            kind=kind,
            task_lang_pairs=[("belebele", "en")],
            out_dir=bel_en_out,
        )
        bel_en[arm] = res["results"]["belebele:en"]

    # Reference locked Base & SW 8k EN3 scores from historical read-only JSONs
    sw_lora_p = PROJECT_ROOT / "eval_runs" / "baseline_lora_r64_all36" / "parsed_scores.json"
    sw_lora_d = json.loads(sw_lora_p.read_text(encoding="utf-8"))
    sw_lora_gsm = round(sw_lora_d["core:sft_v1_gsm8k"]["exact_match,flexible-extract"] * 100.0, 2)
    sw_lora_ife = round(sw_lora_d["core:sft_v1_ifeval"]["prompt_level_strict_acc,none"] * 100.0, 2)
    sw_lora_he = round(float(sw_lora_d["humaneval"]["plus_pass_at_1"]), 2)

    summary = {
        "task_id": "T0.2",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "gpu_uuid": args.gpu_uuid,
        "elapsed_sec": round(time.monotonic() - t_all, 1),
        "dataset_note": (
            "8,000 exact ID-matched pairs to SW 8k (6,250 alpaca + 1,750 dolly) in identical order.json order. "
            "Important caveat: EN Bactrian-X uses original Alpaca/Dolly answers rather than gpt-3.5-turbo responses used in SW."
        ),
        "train_meta": {"en_fft_8k": meta_fft, "en_lora_r64_all36_8k": meta_lora},
        "reference_en3": {
            "qwen3_4b_base": {"gsm8k": 84.08, "ifeval": 79.11, "humaneval_plus": 76.22, "en3": 79.80},
            "sw_fft_8k": {"gsm8k": 77.41, "ifeval": 71.35, "humaneval_plus": 65.24, "en3": 71.33},
            "sw_lora_r64_all36_8k": {
                "gsm8k": sw_lora_gsm,
                "ifeval": sw_lora_ife,
                "humaneval_plus": sw_lora_he,
                "en3": round((sw_lora_gsm + sw_lora_ife + sw_lora_he) / 3.0, 2),
            },
        },
        "en_control_en3": en3_scores,
        "belebele_en_v2": {k: {"acc": v["acc"], "n_samples": v["n_samples"], "slot_a_pct": v["slot_a_pct"]} for k, v in bel_en.items()},
    }
    out_json = OUT_ROOT / "t02_en_control_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[T0.2] ALL DONE in {summary['elapsed_sec']}s -> {out_json}", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
