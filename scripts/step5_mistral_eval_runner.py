#!/usr/bin/env python3
"""
Step 5 Locked Evaluation Runner for Non-Qwen 3rd Model Family: Mistral-7B-v0.1 (32L, Base Model).
Evaluates WITHOUT --apply_chat_template on 100% locked offline benchmarks:
  - Target SW (3 tasks): belebele_swh_Latn_study (0-shot), s3fs_sib_sw (0-shot), s3fs_xnli_sw (0-shot)
  - EN Retention (2-3 tasks): belebele_eng_Latn_study (0-shot), sft_v1_gsm8k (5-shot via vLLM),
                              and EvalPlus HumanEval+ (base code completion via generate_code_8b.py).
"""

import argparse
import glob
import json
import os
import subprocess
import time
from pathlib import Path

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
BASE_MODEL = "/data0/users/lixiaoyang/models/Mistral-7B-v0.1"
RESEARCH_DIR = "/data0/users/lixiaoyang/10.31/multilingual-research"
GEN_CODE_8B = PROJECT_ROOT / "scripts" / "generate_code_8b.py"
OLD_PLANS = Path("/data0/users/lixiaoyang/logs/s3_task_sensitive_keep_v1")
SEED_RUN = "PCA32-screen8k-seed42-v1"

DEFAULT_STAGES = ["reading_sw", "sib_sw", "xnli_sw", "reading_en", "gsm8k_en", "humaneval"]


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
            "VLLM_USE_V1": "0" if task == "gsm8k_en" else "1",
            "AYA_EXPECTED_GPU_UUID": gpu_uuid,
            "SFT_VLLM_TRACE": str(out_dir / "completion-metadata.jsonl"),
        }
    )
    return env


def run_stage(arm_name: str, ckpt_path: str, task: str, gpu_uuid: str, eval_root: Path, max_user_gpus: int = 4):
    out_dir = eval_root / task
    if (out_dir / "DONE.json").exists():
        print(f"[mistral_eval] Skipping {arm_name}/{task} (DONE.json exists)", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    score_cmd = None
    lm_py = "/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python"
    vllm_py = "/data1/lixiaoyang/envs/qwen3-eval-vllm-20261101/bin/python"
    hf_args = f"pretrained={ckpt_path},tokenizer={BASE_MODEL},dtype=bfloat16,max_batch_size=4"

    if task == "reading_sw":
        cmd = [
            lm_py, "-m", "lm_eval", "run", "--model", "hf", "--model_args", hf_args,
            "--tasks", "belebele_swh_Latn_study",
            "--include_path", "/data0/users/lixiaoyang/reproductions/s3_task_sensitive_keep_v1/configs/belebele",
            "--num_fewshot", "0", "--batch_size", "auto:4", "--device", "cuda:0",
            "--output_path", str(out_dir / "results"), "--log_samples", "--seed", "42",
        ]
    elif task == "reading_en":
        cmd = [
            lm_py, "-m", "lm_eval", "run", "--model", "hf", "--model_args", hf_args,
            "--tasks", "belebele_eng_Latn_study",
            "--include_path", "/data0/users/lixiaoyang/reproductions/s3_task_sensitive_keep_v1/configs/belebele",
            "--num_fewshot", "0", "--batch_size", "auto:4", "--device", "cuda:0",
            "--output_path", str(out_dir / "results"), "--log_samples", "--seed", "42",
        ]
    elif task == "sib_sw":
        cmd = [
            lm_py, "-m", "lm_eval", "run", "--model", "hf", "--model_args", hf_args,
            "--tasks", "s3fs_sib_sw",
            "--include_path", "/data0/users/lixiaoyang/reproductions/s3_task_sensitive_keep_v1/configs/multitask-v2",
            "--num_fewshot", "0", "--batch_size", "4", "--device", "cuda:0",
            "--output_path", str(out_dir / "results"), "--log_samples", "--seed", "42",
        ]
    elif task == "xnli_sw":
        cmd = [
            lm_py, "-m", "lm_eval", "run", "--model", "hf", "--model_args", hf_args,
            "--tasks", "s3fs_xnli_sw",
            "--include_path", "/data0/users/lixiaoyang/reproductions/s3_task_sensitive_keep_v1/configs/multitask-v2",
            "--num_fewshot", "0", "--batch_size", "4", "--device", "cuda:0",
            "--output_path", str(out_dir / "results"), "--log_samples", "--seed", "42",
        ]
    elif task == "gsm8k_en":
        vllm_args = (
            f"pretrained={ckpt_path},tokenizer={BASE_MODEL},dtype=bfloat16,"
            f"max_model_len=4096,gpu_memory_utilization=0.88,max_num_seqs=16,"
            f"max_num_batched_tokens=4096,seed=42,enforce_eager=True"
        )
        cmd = [
            vllm_py,
            "/data0/users/lixiaoyang/10.31/multilingual-research/scripts/sft_v1/harness.py",
            "run", "--model", "vllm", "--model_args", vllm_args,
            "--tasks", "sft_v1_gsm8k",
            "--include_path", "/data0/users/lixiaoyang/10.31/multilingual-research/configs/sft_v1/eval_tasks",
            "--batch_size", "auto",
            "--output_path", str(out_dir / "results"), "--log_samples", "--seed", "42",
        ]
    elif task == "humaneval":
        old_dir = OLD_PLANS / "retention-v1" / SEED_RUN / "humaneval"
        src_plan = json.loads((old_dir / "PLAN.json").read_text())
        cmd = [x.replace(str(old_dir), str(out_dir)) for x in src_plan["command"]]
        score_cmd = [x.replace(str(old_dir), str(out_dir)) for x in (src_plan.get("score") or src_plan.get("scoring") or [])]
        cmd[1] = str(GEN_CODE_8B)
        if "--adapter" in cmd:
            ai = cmd.index("--adapter")
            del cmd[ai : ai + 2]
        cmd[cmd.index("--model") + 1] = ckpt_path
        cmd[cmd.index("--tokenizer") + 1] = BASE_MODEL
        cmd[cmd.index("--method") + 1] = "base" if arm_name == "mistral7b_base" else "full"
        cmd[cmd.index("--batch-size") + 1] = "4"
        cmd[cmd.index("--gpu-uuid") + 1] = gpu_uuid
        if "--max-user-gpus" in cmd:
            cmd[cmd.index("--max-user-gpus") + 1] = str(max_user_gpus)
    else:
        raise ValueError(f"Unknown task: {task}")

    (out_dir / "PLAN.json").write_text(json.dumps({"arm": arm_name, "task": task, "command": cmd, "score": score_cmd}, indent=2))
    t0 = time.monotonic()
    env = build_env(gpu_uuid, task, out_dir)
    print(f"[mistral_eval] >>> Running {arm_name} / {task} on {gpu_uuid} ...", flush=True)
    with (out_dir / "run.log").open("w", encoding="utf-8") as log_f:
        subprocess.run(cmd, cwd=RESEARCH_DIR, env=env, stdout=log_f, stderr=log_f, check=True)
        if score_cmd:
            score_env = dict(env, CUDA_VISIBLE_DEVICES="")
            subprocess.run(score_cmd, cwd=RESEARCH_DIR, env=score_env, stdout=log_f, stderr=log_f, check=True)
    elapsed = round(time.monotonic() - t0, 2)
    (out_dir / "DONE.json").write_text(json.dumps({"arm": arm_name, "task": task, "status": "done", "elapsed_sec": elapsed}, indent=2))
    print(f"[mistral_eval] <<< Finished {arm_name} / {task} in {elapsed}s", flush=True)


def parse_scores(eval_root: Path) -> dict:
    scores = {}
    for task in ("reading_sw", "sib_sw", "xnli_sw", "reading_en", "gsm8k_en"):
        fs = sorted(glob.glob(str(eval_root / task / "results" / "**" / "results_*.json"), recursive=True))
        if not fs:
            continue
        data = json.loads(Path(fs[-1]).read_text())
        for t_name, vals in data.get("results", {}).items():
            scores[f"{task}:{t_name}"] = vals
    he = eval_root / "humaneval" / "execution" / "scores.json"
    if he.exists():
        scores["humaneval"] = json.loads(he.read_text())
    (eval_root / "parsed_scores.json").write_text(json.dumps(scores, indent=2, ensure_ascii=False))
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-name", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--gpu-uuid", required=True)
    ap.add_argument("--stages", type=str, default=",".join(DEFAULT_STAGES))
    ap.add_argument("--max-user-gpus", type=int, default=4)
    args = ap.parse_args()

    eval_root = PROJECT_ROOT / "eval_runs_mistral7b" / args.arm_name
    eval_root.mkdir(parents=True, exist_ok=True)
    for task in [s.strip() for s in args.stages.split(",") if s.strip()]:
        run_stage(args.arm_name, args.checkpoint, task, args.gpu_uuid, eval_root, args.max_user_gpus)
    parsed = parse_scores(eval_root)
    print(json.dumps(parsed, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
