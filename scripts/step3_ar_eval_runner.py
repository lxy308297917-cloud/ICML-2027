#!/usr/bin/env python3
"""
Step 3 Locked Formal Evaluation Runner for Arabic (AR 8k, Qwen3-4B).
Reuses the EXACT locked evaluation_protocol.json commands from
/data0/users/lixiaoyang/reproductions/qwen3_ar_mofo_8k_v1/records/evaluation_protocol.json
so every score is 100% apples-to-apples with existing locked AR Base / G00 / FFT / MoFO.
"""

import argparse
import glob
import json
import os
import subprocess
import time
from pathlib import Path

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
AR_PROTO_JSON = Path("/data0/users/lixiaoyang/reproductions/qwen3_ar_mofo_8k_v1/records/evaluation_protocol.json")
RESEARCH_DIR = "/data0/users/lixiaoyang/10.31/multilingual-research"
DEFAULT_STAGES = ["reading", "core", "humaneval", "qa", "sib", "xnli", "gmmlu"]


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


def run_stage(arm_name: str, ckpt_path: str, task: str, gpu_uuid: str, eval_root: Path, proto_fft: dict, max_user_gpus: int):
    out_dir = eval_root / task
    if (out_dir / "DONE.json").exists():
        print(f"[ar_eval] Skipping {arm_name}/{task} (DONE.json exists)", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = proto_fft[task]
    old_ckpt = "/data0/users/lixiaoyang/models/checkpoint/qwen3_ar_mofo_8k_v1/FFT"
    old_out = f"/data0/users/lixiaoyang/logs/qwen3_ar_mofo_8k_v1/evaluation/FFT/{task}"
    cmd = [x.replace(old_ckpt, ckpt_path).replace(old_out, str(out_dir)) for x in spec["command"]]
    score_cmd = [x.replace(old_ckpt, ckpt_path).replace(old_out, str(out_dir)) for x in (spec.get("score") or [])]

    if "--gpu-uuid" in cmd:
        cmd[cmd.index("--gpu-uuid") + 1] = gpu_uuid
    if "--max-user-gpus" in cmd:
        cmd[cmd.index("--max-user-gpus") + 1] = str(max_user_gpus)

    (out_dir / "PLAN.json").write_text(
        json.dumps(
            {
                "arm": arm_name,
                "task": task,
                "checkpoint": ckpt_path,
                "gpu_uuid": gpu_uuid,
                "command": cmd,
                "score_command": score_cmd,
                "started_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    t0 = time.monotonic()
    if task == "humaneval":
        import shutil
        shutil.rmtree(out_dir / "generation", ignore_errors=True)
    env = build_env(gpu_uuid, task, out_dir)
    print(f"[ar_eval] >>> Running {arm_name} / {task} on {gpu_uuid} ...", flush=True)
    with (out_dir / "run.log").open("w", encoding="utf-8") as log_f:
        subprocess.run(cmd, cwd=RESEARCH_DIR, env=env, stdout=log_f, stderr=log_f, check=True)
        if score_cmd:
            score_env = dict(env, CUDA_VISIBLE_DEVICES="")
            subprocess.run(score_cmd, cwd=RESEARCH_DIR, env=score_env, stdout=log_f, stderr=log_f, check=True)
    elapsed = round(time.monotonic() - t0, 2)
    (out_dir / "DONE.json").write_text(
        json.dumps({"arm": arm_name, "task": task, "status": "done", "elapsed_sec": elapsed}, indent=2)
    )
    print(f"[ar_eval] <<< Finished {arm_name} / {task} in {elapsed}s", flush=True)


def parse_scores(eval_root: Path) -> dict:
    scores = {}
    for task in ("reading", "core", "gmmlu", "xnli", "sib", "qa"):
        fs = sorted(glob.glob(str(eval_root / task / "results" / "**" / "results_*.json"), recursive=True))
        if not fs:
            continue
        data = json.loads(Path(fs[-1]).read_text())
        for t_name, vals in data.get("results", {}).items():
            if "gmmlu_ar_" in t_name:
                continue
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
    ap.add_argument("--max-user-gpus", type=int, default=8)
    args = ap.parse_args()

    proto_fft = json.loads(AR_PROTO_JSON.read_text())["FFT"]
    eval_root = PROJECT_ROOT / "eval_runs_ar" / args.arm_name
    eval_root.mkdir(parents=True, exist_ok=True)
    for task in [s.strip() for s in args.stages.split(",") if s.strip()]:
        run_stage(args.arm_name, args.checkpoint, task, args.gpu_uuid, eval_root, proto_fft, args.max_user_gpus)
    parsed = parse_scores(eval_root)
    print(f"[ar_eval] Parsed scores saved -> {eval_root / 'parsed_scores.json'}", flush=True)
    print(json.dumps(parsed, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
