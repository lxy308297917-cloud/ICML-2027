#!/usr/bin/env python3
"""
Rev1206 Tasks W1-1 & W1-2: Parallel Full-Parameter Runner at Locked LR (1e-5, FP32-Master).

Supports running any subset of the 7 Week-1 full-parameter arms on an assigned GPU UUID,
with per-arm atomic JSON persistence + flock-protected combined report rebuild so 2-4 GPUs
can run safely in parallel with zero race conditions.

Arms:
  [W1-1 Repaired Classic CL Baselines]
    1. self_replay_fft_lr1e5_max768        (Self-Replay FFT with max768 unclipped data, max_len=1024)
    2. lwf_kl_fullvocab_fft_lr1e5_w0p05    (Full-vocab fixed LwF-KL FFT, lambda=0.05)
    3. lwf_kl_fullvocab_fft_lr1e5_w0p20    (Full-vocab fixed LwF-KL FFT, lambda=0.20)
  [W1-2 GeoNS-FFT V2 & Core Mechanism Ablations (all sharing 256 balanced math+inst+code calib)]
    4. geons_fft_v2_k32_192                (GeoNS-FFT V2: o32_whitened k_min=32, k_max=192)
    5. uniform_ns_gpm_fft                  (Uniform-NS / GPM: uniform_whitened, exact equal total rank)
    6. geons_fft_v2_k0_192                 (GeoNS-FFT V2 outer-open: o32_whitened k_min=0, k_max=192)
    7. uniform_ridge_fft                   (AlphaEdit-style uniform_ridge: ridge_rank=192, beta=0.01)

For every arm:
  - Trains 500 steps (lr=1e-5 cosine, FP32-master, seed=42), saving step_100..500.
  - Evaluates all 5 ckpts on locked Dev protocol (FFT_DEV_PROTOCOL.md).
  - Selects winning step strictly by target-lang dev (max SIB-dev 99, tie-break min SW-loss).
  - Evaluates BOTH dev-selected step AND step_500 (if different) on full V2 MC + TyDiQA + EN3.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

WT = Path("/data1/lixiaoyang/worktrees/icml27_rev1206")
BASE_MODEL = Path("/data0/users/lixiaoyang/models/Qwen3-4B")
CKPT_ROOT = Path("/data1/lixiaoyang/checkpoints/rev1206_week1")
OUT_ROOT = WT / "results" / "rev1206_week1"
REPORT_MD = WT / "docs" / "REV1206_WEEK1_FULL_PARAM_REPORT.md"

SELF_REPLAY_MAX768 = "/data1/lixiaoyang/checkpoints/icml27_step10_cache/qwen3_4b_self_replay_800_max768.jsonl"
NS_CACHE_V2 = "/data1/lixiaoyang/checkpoints/icml27_step9_cache/qwen3_4b_en_subspaces_v2_256bal.pt"

TRAIN_PYTHON = "/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python"
VLLM_PYTHON = "/data1/lixiaoyang/envs/qwen3-eval-vllm-20261101/bin/python"
EVAL_V2_PY = str(WT / "scripts" / "eval_unified_v2.py")
SWEEP_EVAL_PY = str(WT / "scripts" / "rev1204_fft_lr_sweep_eval.py")
HARNESS_PY = "/data0/users/lixiaoyang/10.31/multilingual-research/scripts/sft_v1/harness.py"
EVAL_TASKS_DIR = "/data0/users/lixiaoyang/10.31/multilingual-research/configs/sft_v1/eval_tasks"
TYDIQA_TASKS_DIR = "/data0/users/lixiaoyang/reproductions/multilingual_transfer_eval8k/tydiqa"
GEN_CODE_PY = "/data0/users/lixiaoyang/10.31/multilingual-research/scripts/representation_benchmarks_20261109/generate_code.py"
EXEC_CODE_PY = "/data0/users/lixiaoyang/Documents/Codex/2026-11-10/new-chat/work/benchmark-expansion-20261113/execute_code.py"
HE_DATASET = "/data0/users/lixiaoyang/Documents/Codex/2026-11-10/new-chat/work/benchmark-expansion-20261113/code-assets-v1/humaneval_plus_v2"

SAVE_STEPS = [100, 200, 300, 400, 500]
SAVE_STEPS_STR = "100,200,300,400,500"


def build_specs() -> Dict[str, dict]:
    specs = [
        {
            "arm_id": "self_replay_fft_lr1e5_max768",
            "group": "W1-1",
            "label": "Self-Replay FFT (`1e-5`, max768)",
            "train_cmd": lambda out_dir: [
                TRAIN_PYTHON, str(WT / "scripts" / "step10_train_clean_baselines.py"),
                "--arm-name", "self_replay_fft_lr1e5_max768",
                "--mode", "direct",
                "--method", "self_replay",
                "--en-jsonl", SELF_REPLAY_MAX768,
                "--en-n", "800",
                "--en-max-len", "1024",
                "--en-batch", "2",
                "--replay-weight", "0.125",
                "--total-steps", "500",
                "--warmup-steps", "20",
                "--lr", "1e-5",
                "--weight-decay", "0.01",
                "--seed", "42",
                "--save-steps", SAVE_STEPS_STR,
                "--out-dir", str(out_dir),
            ],
        },
        {
            "arm_id": "lwf_kl_fullvocab_fft_lr1e5_w0p05",
            "group": "W1-1",
            "label": "LwF-KL FullVocab FFT (`1e-5, λ=0.05`)",
            "train_cmd": lambda out_dir: [
                TRAIN_PYTHON, str(WT / "scripts" / "step10_train_clean_baselines.py"),
                "--arm-name", "lwf_kl_fullvocab_fft_lr1e5_w0p05",
                "--mode", "direct",
                "--method", "lwf_en",
                "--en-jsonl", SELF_REPLAY_MAX768,
                "--en-n", "800",
                "--en-max-len", "1024",
                "--en-batch", "4",
                "--lwf-weight", "0.05",
                "--lwf-temp", "1.5",
                "--lwf-topk", "128",
                "--lwf-max-toks", "64",
                "--total-steps", "500",
                "--warmup-steps", "20",
                "--lr", "1e-5",
                "--weight-decay", "0.01",
                "--seed", "42",
                "--save-steps", SAVE_STEPS_STR,
                "--out-dir", str(out_dir),
            ],
        },
        {
            "arm_id": "lwf_kl_fullvocab_fft_lr1e5_w0p20",
            "group": "W1-1",
            "label": "LwF-KL FullVocab FFT (`1e-5, λ=0.20`)",
            "train_cmd": lambda out_dir: [
                TRAIN_PYTHON, str(WT / "scripts" / "step10_train_clean_baselines.py"),
                "--arm-name", "lwf_kl_fullvocab_fft_lr1e5_w0p20",
                "--mode", "direct",
                "--method", "lwf_en",
                "--en-jsonl", SELF_REPLAY_MAX768,
                "--en-n", "800",
                "--en-max-len", "1024",
                "--en-batch", "4",
                "--lwf-weight", "0.20",
                "--lwf-temp", "1.5",
                "--lwf-topk", "128",
                "--lwf-max-toks", "64",
                "--total-steps", "500",
                "--warmup-steps", "20",
                "--lr", "1e-5",
                "--weight-decay", "0.01",
                "--seed", "42",
                "--save-steps", SAVE_STEPS_STR,
                "--out-dir", str(out_dir),
            ],
        },
        {
            "arm_id": "geons_fft_v2_k32_192",
            "group": "W1-2",
            "label": "**GeoNS-FFT V2 (`k=32..192`, 256bal)**",
            "train_cmd": lambda out_dir: [
                TRAIN_PYTHON, str(WT / "scripts" / "step9c_train_nullspace.py"),
                "--arm-name", "geons_fft_v2_k32_192",
                "--mode", "direct",
                "--ns-mode", "o32_whitened",
                "--ns-cache", NS_CACHE_V2,
                "--k-min", "32",
                "--k-max", "192",
                "--ns-alpha", "1.0",
                "--total-steps", "500",
                "--warmup-steps", "25",
                "--lr", "1e-5",
                "--weight-decay", "0.01",
                "--seed", "42",
                "--save-steps", SAVE_STEPS_STR,
                "--out-dir", str(out_dir),
            ],
        },
        {
            "arm_id": "uniform_ns_gpm_fft",
            "group": "W1-2",
            "label": "Uniform-NS / GPM FFT (equal rank)",
            "train_cmd": lambda out_dir: [
                TRAIN_PYTHON, str(WT / "scripts" / "step9c_train_nullspace.py"),
                "--arm-name", "uniform_ns_gpm_fft",
                "--mode", "direct",
                "--ns-mode", "uniform_whitened",
                "--ns-cache", NS_CACHE_V2,
                "--k-min", "32",
                "--k-max", "192",
                "--ns-alpha", "1.0",
                "--total-steps", "500",
                "--warmup-steps", "25",
                "--lr", "1e-5",
                "--weight-decay", "0.01",
                "--seed", "42",
                "--save-steps", SAVE_STEPS_STR,
                "--out-dir", str(out_dir),
            ],
        },
        {
            "arm_id": "geons_fft_v2_k0_192",
            "group": "W1-2",
            "label": "GeoNS-FFT V2 (`k=0..192`, outer-open)",
            "train_cmd": lambda out_dir: [
                TRAIN_PYTHON, str(WT / "scripts" / "step9c_train_nullspace.py"),
                "--arm-name", "geons_fft_v2_k0_192",
                "--mode", "direct",
                "--ns-mode", "o32_whitened",
                "--ns-cache", NS_CACHE_V2,
                "--k-min", "0",
                "--k-max", "192",
                "--ns-alpha", "1.0",
                "--total-steps", "500",
                "--warmup-steps", "25",
                "--lr", "1e-5",
                "--weight-decay", "0.01",
                "--seed", "42",
                "--save-steps", SAVE_STEPS_STR,
                "--out-dir", str(out_dir),
            ],
        },
        {
            "arm_id": "uniform_ridge_fft",
            "group": "W1-2",
            "label": "Uniform-Ridge FFT (AlphaEdit, `β=0.01`)",
            "train_cmd": lambda out_dir: [
                TRAIN_PYTHON, str(WT / "scripts" / "step9c_train_nullspace.py"),
                "--arm-name", "uniform_ridge_fft",
                "--mode", "direct",
                "--ns-mode", "uniform_ridge",
                "--ns-cache", NS_CACHE_V2,
                "--ridge-rank", "192",
                "--ridge-beta", "0.01",
                "--total-steps", "500",
                "--warmup-steps", "25",
                "--lr", "1e-5",
                "--weight-decay", "0.01",
                "--seed", "42",
                "--save-steps", SAVE_STEPS_STR,
                "--out-dir", str(out_dir),
            ],
        },
    ]
    return {s["arm_id"]: s for s in specs}


def run_cmd(cmd: List[str], env: dict, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
        raise RuntimeError(f"Failed rc={proc.returncode}: {' '.join(cmd)}\nTAIL:\n{tail}")


def eval_ckpt_v2_and_gen(tag: str, ckpt_dir: Path, gpu_uuid: str, env: dict) -> dict:
    v2_sum = OUT_ROOT / "v2_mc" / "runs" / tag / "summary.json"
    need_v2 = not v2_sum.exists()
    if not need_v2 and "xnli:sw" not in json.loads(v2_sum.read_text(encoding="utf-8")).get("cyclic", {}):
        need_v2 = True
    if need_v2:
        print(f"[W1] >>> V2 MC {tag} on {gpu_uuid}", flush=True)
        run_cmd(
            [
                TRAIN_PYTHON, EVAL_V2_PY,
                "--out-dir", str(OUT_ROOT / "v2_mc"),
                "--arm-id", tag,
                "--kind", "full",
                "--checkpoint", str(ckpt_dir),
                "--tasks", "belebele:sw,gmmlu:sw,sib:sw,xnli:sw",
                "--cyclic-tasks", "xnli",
            ],
            env=env, log_path=OUT_ROOT / "logs" / f"{tag}_v2_mc.log",
        )

    gen_dir = OUT_ROOT / "gen_eval" / tag
    parsed_p = gen_dir / "parsed_gen.json"
    if not parsed_p.exists():
        # Core GSM8K + IFEval
        if not (gen_dir / "core" / "DONE.json").exists():
            print(f"[W1] >>> Core GSM8K+IFEval {tag}", flush=True)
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
                    f"pretrained={ckpt_dir},tokenizer={BASE_MODEL},dtype=bfloat16,max_model_len=8192,"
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
            (gen_dir / "core" / "DONE.json").write_text(json.dumps({"tag": tag}))

        # TyDiQA-SW
        if not (gen_dir / "tydiqa" / "DONE.json").exists():
            print(f"[W1] >>> TyDiQA-SW {tag}", flush=True)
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
                    "--model_args",
                    f"pretrained={ckpt_dir},tokenizer={BASE_MODEL},dtype=bfloat16,enable_thinking=False,max_batch_size=4",
                    "--tasks", "transfer_goldp_sw",
                    "--include_path", TYDIQA_TASKS_DIR,
                    "--num_fewshot", "0", "--apply_chat_template", "--batch_size", "4",
                    "--device", "cuda:0",
                    "--output_path", str(gen_dir / "tydiqa" / "results"),
                    "--log_samples", "--seed", "42",
                ],
                env=env_t, log_path=gen_dir / "tydiqa" / "run.log",
            )
            (gen_dir / "tydiqa" / "DONE.json").write_text(json.dumps({"tag": tag}))

        # HumanEval+
        if not (gen_dir / "humaneval" / "DONE.json").exists():
            print(f"[W1] >>> HumanEval+ {tag}", flush=True)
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
                time.sleep(8)
                for attempt in range(3):
                    if he_gen.exists():
                        shutil.rmtree(he_gen)
                    try:
                        run_cmd(
                            [
                                VLLM_PYTHON, GEN_CODE_PY, "--dataset", HE_DATASET,
                                "--model", str(ckpt_dir), "--tokenizer", str(BASE_MODEL),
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
                        time.sleep(15)
            if he_exec.exists():
                shutil.rmtree(he_exec)
            run_cmd(
                [TRAIN_PYTHON, EXEC_CODE_PY, "--generation", str(he_gen), "--output", str(he_exec), "--dataset", "humaneval"],
                env=env_he, log_path=gen_dir / "humaneval" / "score.log",
            )
            (gen_dir / "humaneval" / "DONE.json").write_text(json.dumps({"tag": tag}))

        cd = json.loads(sorted((gen_dir / "core" / "results").rglob("results_*.json"))[-1].read_text())["results"]
        td = json.loads(sorted((gen_dir / "tydiqa" / "results").rglob("results_*.json"))[-1].read_text())["results"]
        gsm = round(100.0 * float(cd["sft_v1_gsm8k"]["exact_match,flexible-extract"]), 2)
        ife = round(100.0 * float(cd["sft_v1_ifeval"]["prompt_level_strict_acc,none"]), 2)
        tydi_r = float(td["transfer_goldp_sw"]["f1,none"])
        tydi = round(tydi_r * 100.0 if tydi_r <= 1.5 else tydi_r, 2)
        he_r = float(json.loads((gen_dir / "humaneval" / "execution" / "scores.json").read_text())["plus_pass_at_1"])
        he = round(he_r * 100.0 if he_r <= 1.0 else he_r, 2)
        parsed = {"tydiqa": tydi, "gsm": gsm, "ife": ife, "he": he, "en3": round((gsm + ife + he) / 3.0, 2)}
        parsed_p.write_text(json.dumps(parsed, indent=2), encoding="utf-8")

    v2 = json.loads(v2_sum.read_text(encoding="utf-8"))
    gen = json.loads(parsed_p.read_text(encoding="utf-8"))
    tm = v2.get("results", {})
    cyc = v2.get("cyclic", {})
    bel = round(float(tm["belebele:sw"]["acc"]), 2)
    gml = round(float(tm["gmmlu:sw"]["acc"]), 2)
    sib = round(float(tm["sib:sw"]["acc"]), 2)
    xnli = round(float(cyc["xnli:sw"]["mean_acc"]), 2)
    n_clip = sum(int(v.get("n_clipped", 0)) for v in tm.values())
    assert n_clip == 0, f"EVAL_RULES violation: n_clipped={n_clip} on {tag}"
    return {
        "tag": tag,
        "belebele": bel, "gmmlu": gml, "sib": sib, "xnli": xnli,
        "sw3": round((bel + gml + xnli) / 3.0, 2),
        "tydiqa": gen["tydiqa"], "gsm8k": gen["gsm"], "ifeval": gen["ife"], "he_plus": gen["he"], "en3": gen["en3"],
        "n_clipped": n_clip,
    }


def run_arm(spec: dict, gpu_uuid: str) -> None:
    arm_id = spec["arm_id"]
    arm_json = OUT_ROOT / "arms" / f"{arm_id}.json"
    if arm_json.exists():
        print(f"[W1] {arm_id} already complete at {arm_json}, skipping.", flush=True)
        rebuild_combined_report()
        return

    out_dir = CKPT_ROOT / arm_id
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    env["AYA_EXPECTED_GPU_UUID"] = gpu_uuid

    # 1. Train 500 steps (saving step_100..500)
    if not (out_dir / "DONE.json").exists():
        print(f"[W1] >>> Training {arm_id} on {gpu_uuid}", flush=True)
        run_cmd(spec["train_cmd"](out_dir), env=env, log_path=OUT_ROOT / "logs" / f"{arm_id}_train.log")

    # 2. Dev eval on all 5 checkpoints
    dev_by_step: Dict[int, dict] = {}
    for s in SAVE_STEPS:
        ckpt_dir = out_dir / f"step_{s}"
        dev_out = OUT_ROOT / "dev" / f"{arm_id}_s{s}_dev.json"
        if not dev_out.exists():
            dev_out.parent.mkdir(parents=True, exist_ok=True)
            print(f"[W1] >>> Dev eval {arm_id} step_{s}", flush=True)
            run_cmd(
                [
                    TRAIN_PYTHON, SWEEP_EVAL_PY,
                    "--worker-dev-ckpt", str(ckpt_dir),
                    "--worker-dev-out", str(dev_out),
                ],
                env=env, log_path=OUT_ROOT / "logs" / f"{arm_id}_s{s}_dev.log",
            )
        dev_by_step[s] = json.loads(dev_out.read_text(encoding="utf-8"))

    # 3. Target-language-only dev selection (FFT_DEV_PROTOCOL.md)
    best_step = sorted(
        SAVE_STEPS,
        key=lambda s: (-int(dev_by_step[s]["sib_dev_correct"]), float(dev_by_step[s]["sw_heldout_loss"])),
    )[0]
    print(f"[W1] {arm_id} dev-selected: step_{best_step} (SIB-dev={dev_by_step[best_step]['sib_dev_acc']:.2f}%, loss={dev_by_step[best_step]['sw_heldout_loss']:.4f})", flush=True)

    # 4. Full V2 + Gen eval on dev-selected step AND step_500
    sel_eval = eval_ckpt_v2_and_gen(f"{arm_id}_s{best_step}", out_dir / f"step_{best_step}", gpu_uuid, env)
    if best_step == 500:
        s500_eval = sel_eval
    else:
        s500_eval = eval_ckpt_v2_and_gen(f"{arm_id}_s500", out_dir / "step_500", gpu_uuid, env)

    done_meta = json.loads((out_dir / "DONE.json").read_text(encoding="utf-8"))
    rec = {
        "arm_id": arm_id,
        "group": spec["group"],
        "label": spec["label"],
        "selected_step": best_step,
        "dev_by_step": {str(s): dev_by_step[s] for s in SAVE_STEPS},
        "selected_eval": sel_eval,
        "step500_eval": s500_eval,
        "train_meta": done_meta,
        "completed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
    }
    arm_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = arm_json.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    tmp.replace(arm_json)
    print(f"[W1] SAVED {arm_id}: sel(s{best_step}) SW3={sel_eval['sw3']} EN3={sel_eval['en3']} | s500 SW3={s500_eval['sw3']} EN3={s500_eval['en3']}", flush=True)
    rebuild_combined_report()


def rebuild_combined_report() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    lock_p = OUT_ROOT / ".report.lock"
    with lock_p.open("w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        arms_dir = OUT_ROOT / "arms"
        arm_records = {}
        if arms_dir.exists():
            for p in sorted(arms_dir.glob("*.json")):
                d = json.loads(p.read_text(encoding="utf-8"))
                arm_records[d["arm_id"]] = d

        # Load prior lr=1e-5 references + W1-3 step_500 if ready
        w13_p = WT / "results" / "rev1206_w1_3" / "w1_3_summary.json"
        w13 = json.loads(w13_p.read_text()) if w13_p.exists() else {}
        s500_extra = w13.get("step500_parity", {})

        prior_rows = [
            ("Base (`Qwen3-4B`)", 0, 55.56, 3.0746, 44.67, 32.19, 66.18, 36.84, 37.90, 20.87, 84.08, 79.11, 76.22, 79.80),
            ("FFT (`1e-5`)", 500, 71.72, 1.3764, 63.56, 39.01, 77.45, 52.26, 51.61, 38.55, 79.15, 71.16, 67.68, 72.66),
            ("GeoFreeze / M1-FFT (`B12–23`)", 500, 68.69, 1.4011, 62.44, 38.04, 76.96, 46.58, 49.02, 43.34, 84.00, 77.82, 71.34, 77.72),
            ("NS-FFT V1 (`1e-5`, 0-code calib)", 300, 73.74, 1.4608, 61.78, 37.92, 74.51, 48.39, 49.36, 36.79, 85.06, 80.41, 74.39, 79.95),
            ("EWC FFT (`1e-5`)", 500, 69.70, 1.3967, 61.67, 39.08, 76.47, 51.84, 50.86, 36.50, 79.61, 75.60, 71.34, 75.52),
            ("MoFO (`1e-5`)", 500, 69.70, 1.4748, 59.78, 37.77, 76.47, 53.07, 50.21, 36.37, 79.45, 74.86, 63.41, 72.57),
            ("PD-GeoBA-Full (`1e-5`)", 200, 67.68, 1.5803, 55.56, 35.63, 73.04, 46.22, 45.80, 37.63, 84.23, 81.15, 76.83, 80.74),
        ]

        order_ids = [
            "self_replay_fft_lr1e5_max768",
            "lwf_kl_fullvocab_fft_lr1e5_w0p05",
            "lwf_kl_fullvocab_fft_lr1e5_w0p20",
            "geons_fft_v2_k32_192",
            "geons_fft_v2_k0_192",
            "uniform_ns_gpm_fft",
            "uniform_ridge_fft",
        ]

        md = [
            "# Rev1206 Week 1 全参主对照报告（`lr=1e-5`, FP32-Master, V2 全量零截断）",
            "",
            f"- 更新时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S CST')} | 数据真源：`results/rev1206_week1/week1_full_param_summary.json`",
            f"- 已完成 Week-1 新方法：**`{len(arm_records)}/{len(order_ids)}`**",
            "",
            "## 1. 目标语 Dev 选定步主表（严格遵循 `FFT_DEV_PROTOCOL.md`）",
            "",
            "| 方法 | 选定步 | SIB-dev | SW-loss | Belebele | G-MMLU (14k) | SIB-test | XNLI (3cyc) | **SW-3 均值** | TyDiQA | GSM8K | IFEval | HE+ | **EN3** |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in prior_rows:
            md.append(f"| {r[0]} | {r[1]} | {r[2]:.2f} | {r[3]:.4f} | {r[4]:.2f} | {r[5]:.2f} | {r[6]:.2f} | {r[7]:.2f} | **{r[8]:.2f}** | {r[9]:.2f} | {r[10]:.2f} | {r[11]:.2f} | {r[12]:.2f} | **{r[13]:.2f}** |")
        for aid in order_ids:
            if aid not in arm_records:
                md.append(f"| `{aid}` | `RUNNING/TBD` | — | — | — | — | — | — | — | — | — | — | — | — |")
                continue
            d = arm_records[aid]
            st = d["selected_step"]
            dv = d["dev_by_step"][str(st)]
            ev = d["selected_eval"]
            md.append(f"| {d['label']} | {st} | {dv['sib_dev_acc']:.2f} | {dv['sw_heldout_loss']:.4f} | {ev['belebele']:.2f} | {ev['gmmlu']:.2f} | {ev['sib']:.2f} | {ev['xnli']:.2f} | **{ev['sw3']:.2f}** | {ev['tydiqa']:.2f} | {ev['gsm8k']:.2f} | {ev['ifeval']:.2f} | {ev['he_plus']:.2f} | **{ev['en3']:.2f}** |")

        md += [
            "",
            "## 2. 统一终点 `step_500` 对齐表（消除 `SIB-dev` 99 题选步噪声）",
            "",
            "| 方法 | Belebele | G-MMLU (14k) | SIB-test | XNLI (3cyc) | **SW-3 均值** | TyDiQA | GSM8K | IFEval | HE+ | **EN3** |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            "| Base (`Qwen3-4B`) | 44.67 | 32.19 | 66.18 | 36.84 | 37.90 | 20.87 | 84.08 | 79.11 | 76.22 | **79.80** |",
            "| FFT (`s500`) | 63.56 | 39.01 | 77.45 | 52.26 | **51.61** | 38.55 | 79.15 | 71.16 | 67.68 | **72.66** |",
            "| GeoFreeze / M1-FFT (`s500`) | 62.44 | 38.04 | 76.96 | 46.58 | **49.02** | 43.34 | 84.00 | 77.82 | 71.34 | **77.72** |",
            "| EWC FFT (`s500`) | 61.67 | 39.08 | 76.47 | 51.84 | **50.86** | 36.50 | 79.61 | 75.60 | 71.34 | **75.52** |",
            "| MoFO (`s500`) | 59.78 | 37.77 | 76.47 | 53.07 | **50.21** | 36.37 | 79.45 | 74.86 | 63.41 | **72.57** |",
        ]
        for k, lbl in [("ns_fft_v1_lr1e5_s500", "NS-FFT V1 (`s500`)"), ("pd_geoba_full_lr1e5_s500", "PD-GeoBA-Full (`s500`)")]:
            if k in s500_extra:
                ev = s500_extra[k]
                md.append(f"| {lbl} | {ev['belebele']:.2f} | {ev['gmmlu']:.2f} | {ev['sib']:.2f} | {ev['xnli']:.2f} | **{ev['sw3']:.2f}** | {ev['tydiqa']:.2f} | {ev['gsm8k']:.2f} | {ev['ifeval']:.2f} | {ev['he_plus']:.2f} | **{ev['en3']:.2f}** |")
        for aid in order_ids:
            if aid not in arm_records:
                continue
            d = arm_records[aid]
            ev = d["step500_eval"]
            md.append(f"| {d['label']} (`s500`) | {ev['belebele']:.2f} | {ev['gmmlu']:.2f} | {ev['sib']:.2f} | {ev['xnli']:.2f} | **{ev['sw3']:.2f}** | {ev['tydiqa']:.2f} | {ev['gsm8k']:.2f} | {ev['ifeval']:.2f} | {ev['he_plus']:.2f} | **{ev['en3']:.2f}** |")

        summary = {
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
            "completed_arms": list(arm_records.keys()),
            "arms": arm_records,
        }
        (OUT_ROOT / "week1_full_param_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        REPORT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
        fcntl.flock(lf, fcntl.LOCK_UN)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", required=True, help="Comma-separated arm IDs to run sequentially on this GPU")
    ap.add_argument("--gpu-uuid", required=True)
    args = ap.parse_args()

    specs = build_specs()
    arm_list = [x.strip() for x in args.arms.split(",") if x.strip()]
    for aid in arm_list:
        if aid not in specs:
            raise ValueError(f"Unknown arm: {aid}. Valid: {list(specs.keys())}")
    for aid in arm_list:
        run_arm(specs[aid], args.gpu_uuid)


if __name__ == "__main__":
    main()
