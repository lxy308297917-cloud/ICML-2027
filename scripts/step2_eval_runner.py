#!/usr/bin/env python3
"""
Step 2 Locked Formal Evaluation Runner for Suite A (Bactrian-X 8k SW, Qwen3-4B).
Reuses the EXACT locked PLAN.json commands from Suite A (PCA32-screen8k-seed42-v1)
and TyDiQA (lora_keep_review_20261119) so every number is 100% apples-to-apples
with all 17 existing baselines.

Outputs all raw logs, per-sample jsonl, PLAN.json, DONE.json, and parsed summary.json
cleanly into:
  /data0/users/lixiaoyang/multilingual-cl-icml27/eval_runs/<arm_name>/
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
BASE_MODEL = "/data0/users/lixiaoyang/models/Qwen3-4B"
OLD_PLANS = Path("/data0/users/lixiaoyang/logs/s3_task_sensitive_keep_v1")
SEED_RUN = "PCA32-screen8k-seed42-v1"
RESEARCH_DIR = "/data0/users/lixiaoyang/10.31/multilingual-research"

DEFAULT_STAGES = [
    "reading",     # Belebele SW (900, ~1.5 min)
    "core",        # GSM8K + IFEval (~9 min)
    "humaneval",   # HumanEval+ pass@1 (~3 min)
    "tydiqa",      # TyDiQA-GoldP SW (499, ~8 min)
    "sib",         # SIB-200 SW (~0.7 min)
    "xnli",        # XNLI SW (~2 min)
    "gmmlu",       # Global-MMLU SW (5-shot, ~55 min — run last!)
]


def build_env(gpu_uuid: str, task: str, out_dir: Path) -> dict:
    env = dict(os.environ)
    env.update(
        {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": gpu_uuid,
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HOME": "/data1/lixiaoyang/hf-cache-qwen3",
            "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "TOKENIZERS_PARALLELISM": "false",
            "NLTK_DATA": "/data1/lixiaoyang/datasets/qwen3-nltk-data-20261031",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "VLLM_USE_V1": "0" if task == "core" else "1",
            "AYA_EXPECTED_GPU_UUID": gpu_uuid,
            "SFT_VLLM_TRACE": str(out_dir / "completion-metadata.jsonl"),
        }
    )
    return env


def run_stage(arm_name: str, ckpt_path: str, kind: str, lora_r: int, task: str, gpu_uuid: str, eval_root: Path, max_user_gpus: int = 8):
    out_dir = eval_root / task
    if (out_dir / "DONE.json").exists():
        print(f"[eval] Skipping {arm_name}/{task} (DONE.json exists)", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    if task == "tydiqa":
        # Exact locked TyDiQA-GoldP SW command (transfer_goldp_sw, 0-shot, thinking=False)
        model_args = (
            f"pretrained={ckpt_path},tokenizer={BASE_MODEL},dtype=bfloat16,enable_thinking=False,max_batch_size=4"
            if kind == "full"
            else f"pretrained={BASE_MODEL},tokenizer={BASE_MODEL},dtype=bfloat16,enable_thinking=False,max_batch_size=4,peft={ckpt_path}"
        )
        cmd = [
            "/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python",
            "-m",
            "lm_eval",
            "run",
            "--model",
            "hf",
            "--model_args",
            model_args,
            "--tasks",
            "transfer_goldp_sw",
            "--include_path",
            "/data0/users/lixiaoyang/reproductions/multilingual_transfer_eval8k/tydiqa",
            "--num_fewshot",
            "0",
            "--apply_chat_template",
            "--batch_size",
            "4",
            "--device",
            "cuda:0",
            "--output_path",
            str(out_dir / "results"),
            "--log_samples",
            "--seed",
            "42",
        ]
        score_cmd = None
    else:
        family = "screen8k-v1" if task in ("reading", "xnli", "sib", "gmmlu", "summary") else "retention-v1"
        old_dir = OLD_PLANS / family / SEED_RUN / task
        src_plan = json.loads((old_dir / "PLAN.json").read_text())
        cmd = [x.replace(str(old_dir), str(out_dir)) for x in src_plan["command"]]
        score_cmd = src_plan.get("score") or src_plan.get("scoring")
        if score_cmd:
            score_cmd = [x.replace(str(old_dir), str(out_dir)) for x in score_cmd]

        if "--model_args" in cmd:
            idx = cmd.index("--model_args") + 1
            fields = [
                f
                for f in cmd[idx].split(",")
                if not f.startswith(("peft=", "lora_local_path=", "max_lora_rank="))
            ]
            if kind == "full":
                fields = [
                    f"pretrained={ckpt_path}" if f.startswith("pretrained=") else f
                    for f in fields
                ]
            else:
                if "--model" in cmd and cmd[cmd.index("--model") + 1] == "vllm":
                    fields.append(f"lora_local_path={ckpt_path}")
                    fields.append(f"max_lora_rank={lora_r}")
                else:
                    fields.append(f"peft={ckpt_path}")
            cmd[idx] = ",".join(fields)
        else:
            # generate_code.py (humaneval)
            if kind == "full":
                if "--adapter" in cmd:
                    ai = cmd.index("--adapter")
                    del cmd[ai : ai + 2]
                cmd[cmd.index("--model") + 1] = ckpt_path
                cmd[cmd.index("--method") + 1] = "full"
            else:
                cmd[cmd.index("--adapter") + 1] = ckpt_path
                cmd[cmd.index("--method") + 1] = "lora"
            cmd[cmd.index("--gpu-uuid") + 1] = gpu_uuid
            if "--max-user-gpus" in cmd:
                cmd[cmd.index("--max-user-gpus") + 1] = str(max_user_gpus)

    plan_meta = {
        "arm": arm_name,
        "kind": kind,
        "checkpoint": ckpt_path,
        "task": task,
        "gpu_uuid": gpu_uuid,
        "command": cmd,
        "score_command": score_cmd,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
    }
    (out_dir / "PLAN.json").write_text(json.dumps(plan_meta, indent=2, ensure_ascii=False))

    t0 = time.monotonic()
    if task == "humaneval":
        import shutil
        shutil.rmtree(out_dir / "generation", ignore_errors=True)
    env = build_env(gpu_uuid, task, out_dir)
    print(f"[eval] >>> Running {arm_name} / {task} on {gpu_uuid} ...", flush=True)
    with (out_dir / "run.log").open("w", encoding="utf-8") as log_f:
        subprocess.run(cmd, cwd=RESEARCH_DIR, env=env, stdout=log_f, stderr=log_f, check=True)
        if score_cmd:
            score_env = dict(env, CUDA_VISIBLE_DEVICES="")
            subprocess.run(score_cmd, cwd=RESEARCH_DIR, env=score_env, stdout=log_f, stderr=log_f, check=True)

    elapsed = round(time.monotonic() - t0, 2)
    (out_dir / "DONE.json").write_text(
        json.dumps(
            {
                "arm": arm_name,
                "task": task,
                "status": "done",
                "elapsed_sec": elapsed,
                "finished_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    print(f"[eval] <<< Finished {arm_name} / {task} in {elapsed}s", flush=True)


def parse_scores(eval_root: Path) -> dict:
    scores = {}
    for task in ("reading", "core", "gmmlu", "xnli", "sib", "tydiqa"):
        res_files = sorted(glob.glob(str(eval_root / task / "results" / "**" / "results_*.json"), recursive=True))
        if not res_files:
            continue
        data = json.loads(Path(res_files[-1]).read_text())
        for t_name, vals in data.get("results", {}).items():
            scores[f"{task}:{t_name}"] = vals
    he_score = eval_root / "humaneval" / "execution" / "scores.json"
    if he_score.exists():
        scores["humaneval"] = json.loads(he_score.read_text())
    (eval_root / "parsed_scores.json").write_text(json.dumps(scores, indent=2, ensure_ascii=False))
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-name", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--kind", choices=["full", "lora"], required=True)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--gpu-uuid", required=True)
    ap.add_argument("--stages", type=str, default=",".join(DEFAULT_STAGES))
    ap.add_argument("--max-user-gpus", type=int, default=8)
    args = ap.parse_args()

    eval_root = PROJECT_ROOT / "eval_runs" / args.arm_name
    eval_root.mkdir(parents=True, exist_ok=True)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    for task in stages:
        run_stage(args.arm_name, args.checkpoint, args.kind, args.lora_r, task, args.gpu_uuid, eval_root, args.max_user_gpus)
    parsed = parse_scores(eval_root)
    print(f"[eval] Parsed scores saved to {eval_root / 'parsed_scores.json'}", flush=True)
    print(json.dumps(parsed, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
