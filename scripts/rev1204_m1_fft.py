#!/usr/bin/env python3
"""
Rev1204 Item 3: M1-FFT (Freeze B12-23) with Shared FP32-Master CPU-Offload AdamW.

- Trains 500 steps at the selected peak LR (warmup=25, cosine, wd=0.01, seed=42),
  freezing B12..B23 (model.layers.12.* through model.layers.23.*).
- Saves checkpoints every 100 steps (step_100, step_200, step_300, step_400, step_500).
- Evaluates all 5 checkpoints on the locked Dev protocol (docs/FFT_DEV_PROTOCOL.md),
  selects the winning checkpoint strictly by target-language dev
  (max SIB-200 SW dev accuracy, tie-break min SW held-out SFT loss; zero EN/test leakage).
- Runs full V2 MC (Belebele, G-MMLU 14k, SIB, XNLI 3-cyclic, clip=0) + locked Gen
  (TyDiQA, GSM8K, IFEval, HumanEval+ -> EN3) on the selected checkpoint.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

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
CKPT_ROOT = Path("/data1/lixiaoyang/checkpoints/rev1204_m1_fft")
OUT_ROOT = ROOT / "results" / "rev1204_m1_fft"
REPORT_MD = ROOT / "docs" / "M1_FFT_REPORT.md"

TRAIN_PYTHON = "/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python"
VLLM_PYTHON = "/data1/lixiaoyang/envs/qwen3-eval-vllm-20261101/bin/python"
EVAL_V2_PY = str(ROOT / "scripts" / "eval_unified_v2.py")
SWEEP_EVAL_PY = str(ROOT / "scripts" / "rev1204_fft_lr_sweep_eval.py")
HARNESS_PY = "/data0/users/lixiaoyang/10.31/multilingual-research/scripts/sft_v1/harness.py"
EVAL_TASKS_DIR = "/data0/users/lixiaoyang/10.31/multilingual-research/configs/sft_v1/eval_tasks"
TYDIQA_TASKS_DIR = "/data0/users/lixiaoyang/reproductions/multilingual_transfer_eval8k/tydiqa"
GEN_CODE_PY = "/data0/users/lixiaoyang/10.31/multilingual-research/scripts/representation_benchmarks_20261109/generate_code.py"
EXEC_CODE_PY = "/data0/users/lixiaoyang/Documents/Codex/2026-11-10/new-chat/work/benchmark-expansion-20261113/execute_code.py"
HE_DATASET = "/data0/users/lixiaoyang/Documents/Codex/2026-11-10/new-chat/work/benchmark-expansion-20261113/code-assets-v1/humaneval_plus_v2"

LAYER_RE = re.compile(r"model\.layers\.(\d+)\.")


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
        return F.cross_entropy(model.lm_head(z).float(), t, reduction="sum")

    total = sum(
        checkpoint(chunk_fn, h, t, use_reentrant=False)
        for h, t in zip(x.split(128), y.split(128))
    )
    return total / float(denom_tokens)


def verify_diffs_vs_base(model, base_dir: Path, frozen_blocks: set) -> dict:
    idx_file = base_dir / "model.safetensors.index.json"
    wmap = json.loads(idx_file.read_text())["weight_map"]
    shards: Dict[Path, List[str]] = {}
    for k, sf in wmap.items():
        shards.setdefault(base_dir / sf, []).append(k)
    pmap = dict(model.named_parameters())

    total_all = 0
    unchanged_all = 0
    frozen_total = 0
    frozen_changed = 0
    trainable_total = 0
    trainable_unchanged = 0
    diff_sq = 0.0
    base_sq = 0.0

    with torch.no_grad():
        for sf, keys in shards.items():
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                for k in keys:
                    if k not in pmap:
                        continue
                    cur = pmap[k].detach().cpu()
                    ref = f.get_tensor(k)
                    n = cur.numel()
                    eq = int((cur == ref).sum().item())
                    total_all += n
                    unchanged_all += eq
                    m = LAYER_RE.search(k)
                    is_frozen = (m is not None) and (int(m.group(1)) in frozen_blocks)
                    if is_frozen:
                        frozen_total += n
                        frozen_changed += (n - eq)
                    else:
                        trainable_total += n
                        trainable_unchanged += eq
                    d = cur.float() - ref.float()
                    diff_sq += float(d.square().sum().item())
                    base_sq += float(ref.float().square().sum().item())

    return {
        "total_params": total_all,
        "unchanged_all_pct": round(100.0 * unchanged_all / max(1, total_all), 3),
        "frozen_total_params": frozen_total,
        "frozen_changed_scalars": frozen_changed,
        "frozen_bitwise_zero_pass": frozen_changed == 0,
        "trainable_total_params": trainable_total,
        "trainable_unchanged_pct": round(100.0 * trainable_unchanged / max(1, trainable_total), 3),
        "rel_dW_pct": round(100.0 * math.sqrt(diff_sq / max(base_sq, 1e-12)), 4),
    }


def worker_train(args) -> None:
    t0 = time.monotonic()
    frozen_blocks = set(range(args.freeze_start, args.freeze_end + 1))
    save_steps = sorted({int(x.strip()) for x in args.save_steps.split(",") if x.strip()})
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(args.num_threads)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(str(BASE_MODEL), local_files_only=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 151643
    order = json.loads(ORDER_JSON.read_text(encoding="utf-8"))
    ds = load_from_disk(str(TOKENIZED_DATA_DIR))

    model = AutoModelForCausalLM.from_pretrained(
        str(BASE_MODEL), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).cuda()
    model.train()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    trainable_named = []
    frozen_numel = 0
    trainable_numel = 0
    frozen_layers_seen = set()
    for name, param in model.named_parameters():
        m = LAYER_RE.search(name)
        if m and int(m.group(1)) in frozen_blocks:
            param.requires_grad_(False)
            frozen_numel += param.numel()
            frozen_layers_seen.add(int(m.group(1)))
        else:
            param.requires_grad_(True)
            trainable_numel += param.numel()
            trainable_named.append((name, param))

    assert frozen_layers_seen == frozen_blocks, f"Expected frozen {frozen_blocks}, got {frozen_layers_seen}"
    assert frozen_numel + trainable_numel == 4022468096, f"Param sum mismatch: {frozen_numel + trainable_numel}"

    cpu_opt = FP32MasterCPUAdamW(
        named_params=trainable_named,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=args.weight_decay,
        max_grad_norm=1.0,
        fp32_master=True,
        fp32_grad_accum=True,
    )

    bs = 16
    steps_to_run = args.total_steps
    run_cfg = {
        "arm_name": args.arm_name,
        "method": f"M1-FFT-Freeze-B{args.freeze_start}-{args.freeze_end}",
        "fp32_master": True,
        "fp32_grad_accum": True,
        "base_model": str(BASE_MODEL),
        "seed": args.seed,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "warmup_steps": args.warmup_steps,
        "total_steps": args.total_steps,
        "save_steps": save_steps,
        "batch_size": bs,
        "frozen_blocks": sorted(frozen_blocks),
        "frozen_params": frozen_numel,
        "trainable_params": trainable_numel,
        "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_cfg, indent=2), encoding="utf-8")
    print(
        f"[M1-FFT] Starting {args.arm_name} | freeze=B{args.freeze_start}-{args.freeze_end} "
        f"| frozen={frozen_numel:,} | trainable={trainable_numel:,} | lr={args.lr} | steps={steps_to_run} | save_steps={save_steps}",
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
            cur_step = step_idx + 1
            if cur_step in (1, 2, 5, 10, 25, 50, 100, 200, 300, 400, steps_to_run):
                print(
                    f"  [step {cur_step:3d}/{steps_to_run}] loss={loss_val:.4f} lr={lr:.2e} "
                    f"gnorm={grad_norm:.3f} step_chg={changed_step:,} sec={rec['step_sec']:.2f} vram={rec['peak_vram_gb']:.2f}G",
                    flush=True,
                )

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
                gen_cfg = BASE_MODEL / "generation_config.json"
                if gen_cfg.exists():
                    shutil.copy2(gen_cfg, ckpt_dir / "generation_config.json")
                (ckpt_dir / "CKPT_DONE.json").write_text(json.dumps({
                    "arm_name": args.arm_name, "step": cur_step, "lr_peak": args.lr, "lr_cur": lr,
                    "loss": round(loss_val, 5), "save_sec": round(time.monotonic() - t_sv, 1),
                    "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
                }, indent=2), encoding="utf-8")
                print(f"  [M1-FFT] Saved checkpoint step_{cur_step} -> {ckpt_dir} ({time.monotonic()-t_sv:.1f}s)", flush=True)

    cpu_opt.sync_master_to_model()
    cpu_opt.remove_hooks()
    diff_info = verify_diffs_vs_base(model, BASE_MODEL, frozen_blocks)
    assert diff_info["frozen_bitwise_zero_pass"], f"FROZEN BLOCKS MODIFIED: {diff_info}"
    assert (n_in, n_sup) == (2324271, 1729678), f"Token lock mismatch: {(n_in, n_sup)}"

    final_dir = out_dir / f"step_{steps_to_run}"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.config.use_cache = True
    model.cpu().save_pretrained(str(final_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(final_dir))
    gen_cfg = BASE_MODEL / "generation_config.json"
    if gen_cfg.exists():
        shutil.copy2(gen_cfg, final_dir / "generation_config.json")
    (final_dir / "CKPT_DONE.json").write_text(json.dumps({
        "arm_name": args.arm_name, "step": steps_to_run, "lr_peak": args.lr,
        **diff_info, "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
    }, indent=2), encoding="utf-8")

    done_meta = {
        **run_cfg,
        "input_tokens": n_in,
        "supervised_tokens": n_sup,
        **diff_info,
        "wall_seconds": round(time.monotonic() - t0, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
    }
    (out_dir / "DONE.json").write_text(json.dumps(done_meta, indent=2), encoding="utf-8")
    print(
        f"[M1-FFT] DONE {args.arm_name} in {done_meta['wall_seconds']}s | "
        f"frozen_changed={diff_info['frozen_changed_scalars']} (PASS) | "
        f"unchanged_all={diff_info['unchanged_all_pct']:.3f}% | rel_dW={diff_info['rel_dW_pct']:.4f}%",
        flush=True,
    )


def run_cmd(cmd: List[str], env: dict, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
        raise RuntimeError(f"Failed rc={proc.returncode}: {' '.join(cmd)}\nTAIL:\n{tail}")


def run_full_pipeline(args) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    arm_id = args.arm_name
    out_dir = Path(args.out_dir)
    gpu_uuid = args.gpu_uuid
    save_steps = sorted({int(x.strip()) for x in args.save_steps.split(",") if x.strip()})

    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    env["AYA_EXPECTED_GPU_UUID"] = gpu_uuid

    # 1. Train 500 steps saving every 100 steps
    if not (out_dir / "DONE.json").exists():
        print(f"[M1-FFT] >>> Training {arm_id} (5 ckpts) on {gpu_uuid}", flush=True)
        run_cmd(
            [
                TRAIN_PYTHON, __file__, "--worker-train",
                "--arm-name", arm_id, "--out-dir", str(out_dir),
                "--lr", str(args.lr), "--warmup-steps", str(args.warmup_steps),
                "--total-steps", str(args.total_steps), "--save-steps", args.save_steps,
                "--weight-decay", str(args.weight_decay), "--seed", str(args.seed),
                "--freeze-start", str(args.freeze_start), "--freeze-end", str(args.freeze_end),
                "--num-threads", str(args.num_threads),
            ],
            env=env, log_path=OUT_ROOT / "logs" / f"{arm_id}_train.log",
        )

    # 2. Dev eval on all 5 checkpoints (step_100..500)
    dev_by_step: Dict[int, dict] = {}
    for st in save_steps:
        ckpt_dir = out_dir / f"step_{st}"
        dev_json = OUT_ROOT / "dev" / f"{arm_id}_s{st}.json"
        if not dev_json.exists():
            print(f"[M1-FFT] >>> Dev eval {arm_id} step_{st}", flush=True)
            run_cmd(
                [TRAIN_PYTHON, SWEEP_EVAL_PY, "--worker-dev-ckpt", str(ckpt_dir), "--worker-dev-out", str(dev_json)],
                env=env, log_path=OUT_ROOT / "logs" / f"{arm_id}_s{st}_dev.log",
            )
        dev_by_step[st] = json.loads(dev_json.read_text(encoding="utf-8"))

    # 3. Select winning checkpoint strictly by target-language dev rule (max SIB-dev correct, tie-break min SW-loss)
    sel_step = sorted(
        save_steps,
        key=lambda s: (-int(dev_by_step[s]["sib_dev_correct"]), float(dev_by_step[s]["sw_heldout_loss"])),
    )[0]
    sel_arm_id = f"{arm_id}_s{sel_step}"
    sel_ckpt = out_dir / f"step_{sel_step}"
    print(
        f"[M1-FFT] Selected {sel_arm_id} by locked dev rule: "
        f"SIB-dev={dev_by_step[sel_step]['sib_dev_acc']:.2f}% ({dev_by_step[sel_step]['sib_dev_correct']}/99), "
        f"SW-loss={dev_by_step[sel_step]['sw_heldout_loss']:.4f}",
        flush=True,
    )

    # 4. Full V2 MC + Locked Gen on the selected checkpoint
    v2_sum = OUT_ROOT / "v2_mc" / "runs" / sel_arm_id / "summary.json"
    if not v2_sum.exists():
        print(f"[M1-FFT] >>> V2 MC {sel_arm_id}", flush=True)
        run_cmd(
            [
                TRAIN_PYTHON, EVAL_V2_PY,
                "--out-dir", str(OUT_ROOT / "v2_mc"),
                "--arm-id", sel_arm_id,
                "--kind", "full",
                "--checkpoint", str(sel_ckpt),
                "--tasks", "belebele:sw,gmmlu:sw,sib:sw,xnli:sw",
                "--cyclic-tasks", "xnli",
            ],
            env=env, log_path=OUT_ROOT / "logs" / f"{sel_arm_id}_v2_mc.log",
        )

    gen_dir = OUT_ROOT / "gen_eval" / sel_arm_id
    parsed_p = gen_dir / "parsed_gen.json"
    if not parsed_p.exists():
        if not (gen_dir / "core" / "DONE.json").exists():
            print(f"[M1-FFT] >>> Core GSM8K+IFEval {sel_arm_id}", flush=True)
            (gen_dir / "core" / "results").mkdir(parents=True, exist_ok=True)
            env_c = env.copy()
            env_c.update({
                "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                "HF_HOME": "/data1/lixiaoyang/hf-cache-qwen3",
                "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "TOKENIZERS_PARALLELISM": "false",
                "NLTK_DATA": "/data1/lixiaoyang/datasets/qwen3-nltk-data-20261031",
                "VLLM_WORKER_MULTIPROC_METHOD": "spawn", "VLLM_USE_V1": "0",
                "SFT_VLLM_TRACE": str(gen_dir / "core" / "completion-metadata.jsonl"),
            })
            run_cmd(
                [
                    VLLM_PYTHON, HARNESS_PY, "run", "--model", "vllm",
                    "--model_args",
                    f"pretrained={sel_ckpt},tokenizer={BASE_MODEL},dtype=bfloat16,max_model_len=8192,"
                    "gpu_memory_utilization=0.82,max_num_seqs=32,max_num_batched_tokens=8192,"
                    "enable_prefix_caching=True,seed=42,enforce_eager=True,enable_thinking=False",
                    "--tasks", "sft_v1_gsm8k,sft_v1_ifeval",
                    "--include_path", EVAL_TASKS_DIR,
                    "--apply_chat_template", "--batch_size", "auto",
                    "--output_path", str(gen_dir / "core" / "results"),
                    "--log_samples", "--seed", "42",
                ],
                env=env_c, log_path=gen_dir / "core" / "run.log",
            )
            (gen_dir / "core" / "DONE.json").write_text(json.dumps({"arm_id": sel_arm_id}))

        if not (gen_dir / "humaneval" / "DONE.json").exists():
            print(f"[M1-FFT] >>> HumanEval+ {sel_arm_id}", flush=True)
            he_gen = gen_dir / "humaneval" / "generation"
            he_exec = gen_dir / "humaneval" / "execution"
            he_gen.parent.mkdir(parents=True, exist_ok=True)
            env_he = env.copy()
            env_he.update({
                "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                "HF_HOME": "/data1/lixiaoyang/hf-cache-qwen3",
                "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "TOKENIZERS_PARALLELISM": "false",
                "NLTK_DATA": "/data1/lixiaoyang/datasets/qwen3-nltk-data-20261031",
                "VLLM_WORKER_MULTIPROC_METHOD": "spawn", "VLLM_USE_V1": "1",
            })
            if not (he_gen / "DONE.json").exists():
                time.sleep(10)
                for attempt in range(3):
                    if he_gen.exists():
                        shutil.rmtree(he_gen)
                    try:
                        run_cmd(
                            [
                                VLLM_PYTHON, GEN_CODE_PY, "--dataset", HE_DATASET,
                                "--model", str(sel_ckpt), "--tokenizer", str(BASE_MODEL),
                                "--method", "full", "--gpu-uuid", gpu_uuid,
                                "--output", str(he_gen), "--scope", "full",
                                "--batch-size", "8", "--max-user-gpus", "8",
                            ],
                            env=env_he, log_path=gen_dir / "humaneval" / "gen.log",
                        )
                        break
                    except RuntimeError:
                        if attempt == 2:
                            raise
                        time.sleep(20)
            if he_exec.exists():
                shutil.rmtree(he_exec)
            run_cmd(
                [TRAIN_PYTHON, EXEC_CODE_PY, "--generation", str(he_gen), "--output", str(he_exec), "--dataset", "humaneval"],
                env=env_he, log_path=gen_dir / "humaneval" / "score.log",
            )
            (gen_dir / "humaneval" / "DONE.json").write_text(json.dumps({"arm_id": sel_arm_id}))

        if not (gen_dir / "tydiqa" / "DONE.json").exists():
            print(f"[M1-FFT] >>> TyDiQA {sel_arm_id}", flush=True)
            (gen_dir / "tydiqa" / "results").mkdir(parents=True, exist_ok=True)
            env_t = env.copy()
            env_t.update({
                "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                "HF_HOME": "/data1/lixiaoyang/hf-cache-qwen3",
                "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "TOKENIZERS_PARALLELISM": "false",
                "NLTK_DATA": "/data1/lixiaoyang/datasets/qwen3-nltk-data-20261031",
            })
            run_cmd(
                [
                    TRAIN_PYTHON, "-m", "lm_eval", "run", "--model", "hf",
                    "--model_args", f"pretrained={sel_ckpt},tokenizer={BASE_MODEL},dtype=bfloat16,enable_thinking=False,max_batch_size=4",
                    "--tasks", "transfer_goldp_sw", "--include_path", TYDIQA_TASKS_DIR,
                    "--num_fewshot", "0", "--apply_chat_template", "--batch_size", "4",
                    "--device", "cuda:0", "--output_path", str(gen_dir / "tydiqa" / "results"),
                    "--log_samples", "--seed", "42",
                ],
                env=env_t, log_path=gen_dir / "tydiqa" / "run.log",
            )
            (gen_dir / "tydiqa" / "DONE.json").write_text(json.dumps({"arm_id": sel_arm_id}))

        cd = json.loads(sorted((gen_dir / "core" / "results").rglob("results_*.json"))[-1].read_text())["results"]
        gsm = round(100.0 * float(cd["sft_v1_gsm8k"]["exact_match,flexible-extract"]), 2)
        ife = round(100.0 * float(cd["sft_v1_ifeval"]["prompt_level_strict_acc,none"]), 2)
        he_r = float(json.loads((gen_dir / "humaneval" / "execution" / "scores.json").read_text())["plus_pass_at_1"])
        he = round(he_r * 100.0 if he_r <= 1.0 else he_r, 2)
        td = json.loads(sorted((gen_dir / "tydiqa" / "results").rglob("results_*.json"))[-1].read_text())["results"]
        tydi_r = float(td["transfer_goldp_sw"]["f1,none"])
        tydi = round(tydi_r * 100.0 if tydi_r <= 1.5 else tydi_r, 2)
        parsed = {"tydi": tydi, "gsm": gsm, "ife": ife, "he": he, "en3": round((gsm + ife + he) / 3.0, 2)}
        parsed_p.write_text(json.dumps(parsed, indent=2), encoding="utf-8")

    # 5. Aggregate & Report
    train_meta = json.loads((out_dir / "DONE.json").read_text())
    v2_data = json.loads(v2_sum.read_text())
    gen_res = json.loads(parsed_p.read_text())
    mc_res = {
        "belebele": round(float(v2_data["results"]["belebele:sw"]["acc"]), 2),
        "gmmlu": round(float(v2_data["results"]["gmmlu:sw"]["acc"]), 2),
        "sib": round(float(v2_data["results"]["sib:sw"]["acc"]), 2),
        "xnli": round(float(v2_data["cyclic"]["xnli:sw"]["mean_acc"]), 2),
        "n_clipped": sum(int(v.get("n_clipped", 0)) for v in v2_data["results"].values()),
    }
    sw3 = round((mc_res["belebele"] + mc_res["gmmlu"] + mc_res["xnli"]) / 3.0, 2)

    sweep_p = ROOT / "results" / "rev1204_fft_lr_sweep" / "fft_lr_sweep_summary.json"
    matched_fft = None
    if sweep_p.exists():
        for r in json.loads(sweep_p.read_text()).get("rows", []):
            if r["arm_id"] == args.matched_fft_arm:
                matched_fft = r
                break

    summary = {
        "arm_id": arm_id,
        "selected_step": sel_step,
        "selected_arm_id": sel_arm_id,
        "matched_fft_arm": args.matched_fft_arm,
        "train_meta": train_meta,
        "dev_all_steps": {str(k): v for k, v in dev_by_step.items()},
        "mc": mc_res,
        "sw3_large_mean": sw3,
        "gen": gen_res,
        "matched_fft_record": matched_fft,
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
    }
    (OUT_ROOT / f"{arm_id}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    def fmt(v, f=".2f"):
        return format(v, f) if isinstance(v, (int, float)) else "TBD"

    mt = matched_fft["test"] if matched_fft else {}
    md_d = matched_fft["dev"] if matched_fft else {}
    m_sw3 = round((mt["belebele"] + mt["gmmlu"] + mt["xnli"]) / 3.0, 2) if all(isinstance(mt.get(k), (int, float)) for k in ("belebele", "gmmlu", "xnli")) else None
    base_sw3 = round((44.67 + 32.19 + 36.84) / 3.0, 2)
    sel_d = dev_by_step[sel_step]

    md = [
        f"# M1-FFT（冻结 B{args.freeze_start}–{args.freeze_end}）5-Checkpoint 选点与 V2 评测报告（`rev1204/M1-fft`）",
        "",
        f"- 完成时间：{summary['finished_at']} | 数据真源：`results/rev1204_m1_fft/{arm_id}_summary.json`",
        f"- 共用学习率：`lr={args.lr}`（500 步 cosine，warmup={args.warmup_steps}，wd={args.weight_decay}，seed={args.seed}，FP32-master CPU AdamW，每 100 步存 checkpoint）",
        f"- 冻结验证：`B{args.freeze_start}–{args.freeze_end}` 共 `{train_meta['frozen_params']:,}` 参数，500 步后逐位对比 Base 改动标量数 **`{train_meta['frozen_changed_scalars']}`**（PASS）；全模型未改动 `{train_meta['unchanged_all_pct']:.3f}%`，`‖ΔW‖_F/‖W0‖_F = {train_meta['rel_dW_pct']:.4f}%`，V2 `n_clipped = {mc_res['n_clipped']}`。",
        f"- **按锁定目标语言 dev 规则选定**：`step_{sel_step}`（`SIB-dev {sel_d['sib_dev_acc']:.2f}%` [{sel_d['sib_dev_correct']}/99]，`SW-loss {sel_d['sw_heldout_loss']:.4f}`）。",
        "",
        "## 1. M1-FFT 5 个 Checkpoint 验证集（Dev）轨迹",
        "",
        "| Step | **SIB-dev (99, 主选)** | **SW-loss (并列)** | GSM-dev (200) | MBPP-dev (100) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for st in save_steps:
        d = dev_by_step[st]
        mark = " ★" if st == sel_step else ""
        md.append(f"| {st}{mark} | {d['sib_dev_acc']:.2f} ({d['sib_dev_correct']}/99) | {d['sw_heldout_loss']:.4f} | {d['gsm8k_dev200_acc']:.2f} | {d['mbpp_dev100_pass1']:.2f} |")

    md.extend([
        "",
        "## 2. 选定 M1-FFT vs 选定无约束 FFT vs Base 对照表（V2 全套评测）",
        "",
        "| 方法 | 选定步 | SIB-dev | SW-loss | Belebele | G-MMLU (14k) | SIB-test | XNLI (3cyc) | **SW-3 均值** | TyDiQA | GSM8K | IFEval | HE+ | **EN3** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| **Base (`Qwen3-4B`)** | 0 | 55.56 | 3.0746 | 44.67 | 32.19 | 66.18 | 36.84 | {base_sw3:.2f} | 20.87 | 84.08 | 79.11 | 76.22 | **79.80** |",
        f"| 无约束 FFT (`{args.matched_fft_arm}`) | {matched_fft['step'] if matched_fft else 'TBD'} | {fmt(md_d.get('sib_dev_acc'))} | {fmt(md_d.get('sw_heldout_loss'), '.4f')} | {fmt(mt.get('belebele'))} | {fmt(mt.get('gmmlu'))} | {fmt(mt.get('sib'))} | {fmt(mt.get('xnli'))} | {fmt(m_sw3)} | {fmt(mt.get('tydi'))} | {fmt(mt.get('gsm'))} | {fmt(mt.get('ife'))} | {fmt(mt.get('he'))} | **{fmt(mt.get('en3'))}** |",
        f"| **M1-FFT 冻结 B12–23 (`{sel_arm_id}`)** | **{sel_step}** | {sel_d['sib_dev_acc']:.2f} | {sel_d['sw_heldout_loss']:.4f} | **{mc_res['belebele']:.2f}** | **{mc_res['gmmlu']:.2f}** | **{mc_res['sib']:.2f}** | **{mc_res['xnli']:.2f}** | **{sw3:.2f}** | **{gen_res['tydi']:.2f}** | **{gen_res['gsm']:.2f}** | **{gen_res['ife']:.2f}** | **{gen_res['he']:.2f}** | **{gen_res['en3']:.2f}** |",
    ])
    if matched_fft and isinstance(mt.get("en3"), (int, float)) and m_sw3 is not None:
        md.append(
            f"| ↳ Δ (M1 − 无约束 FFT) | — | {sel_d['sib_dev_acc'] - md_d['sib_dev_acc']:+.2f} | {sel_d['sw_heldout_loss'] - md_d['sw_heldout_loss']:+.4f} | "
            f"{mc_res['belebele'] - mt['belebele']:+.2f} | {mc_res['gmmlu'] - mt['gmmlu']:+.2f} | {mc_res['sib'] - mt['sib']:+.2f} | "
            f"{mc_res['xnli'] - mt['xnli']:+.2f} | {sw3 - m_sw3:+.2f} | {gen_res['tydi'] - mt['tydi']:+.2f} | "
            f"{gen_res['gsm'] - mt['gsm']:+.2f} | {gen_res['ife'] - mt['ife']:+.2f} | {gen_res['he'] - mt['he']:+.2f} | "
            f"**{gen_res['en3'] - mt['en3']:+.2f}** |"
        )
    REPORT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[M1-FFT] Wrote {REPORT_MD} | sel=step_{sel_step} | SW3={sw3:.2f} | EN3={gen_res['en3']:.2f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-train", action="store_true")
    ap.add_argument("--gpu-uuid", default=os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    ap.add_argument("--arm-name", required=True)
    ap.add_argument("--matched-fft-arm", default="")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--warmup-steps", type=int, default=25)
    ap.add_argument("--total-steps", type=int, default=500)
    ap.add_argument("--save-steps", type=str, default="100,200,300,400,500")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--freeze-start", type=int, default=12)
    ap.add_argument("--freeze-end", type=int, default=23)
    ap.add_argument("--num-threads", type=int, default=16)
    args = ap.parse_args()
    if not args.out_dir:
        args.out_dir = str(CKPT_ROOT / args.arm_name)

    if args.worker_train:
        worker_train(args)
    else:
        assert args.gpu_uuid, "--gpu-uuid required"
        run_full_pipeline(args)


if __name__ == "__main__":
    main()
