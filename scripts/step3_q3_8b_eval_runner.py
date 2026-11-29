#!/usr/bin/env python3
"""
Step 3 Locked Formal Evaluation Runner for 3rd Scale (Qwen3-8B, 36L, SW 8k).
Uses identical locked SW & EN benchmarks (Belebele SW, SIB SW, XNLI SW, TyDiQA SW,
GSM8K, IFEval, HumanEval+), with vLLM gpu_memory_utilization=0.90 / max_model_len=4096
so 8B BF16 (~15.3 GB) fits cleanly on a single 24 GB RTX 3090.
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
BASE_MODEL = "/data0/users/lixiaoyang/models/Qwen3-8B"
OLD_PLANS = Path("/data0/users/lixiaoyang/logs/s3_task_sensitive_keep_v1")
SEED_RUN = "PCA32-screen8k-seed42-v1"
RESEARCH_DIR = "/data0/users/lixiaoyang/10.31/multilingual-research"
GEN_CODE_SRC = Path("/data0/users/lixiaoyang/10.31/multilingual-research/scripts/representation_benchmarks_20261109/generate_code.py")
GEN_CODE_8B = PROJECT_ROOT / "scripts" / "generate_code_8b.py"

DEFAULT_STAGES = ["reading", "core", "humaneval", "tydiqa", "sib", "xnli"]


def ensure_generate_code_8b():
    if not GEN_CODE_8B.exists():
        txt = GEN_CODE_SRC.read_text(encoding="utf-8")
        txt = txt.replace("gpu_memory_utilization=0.65", "gpu_memory_utilization=0.90")
        txt = txt.replace("'gpu_memory_utilization':0.65", "'gpu_memory_utilization':0.90")
        txt = txt.replace("max_model_len=cfg['max_model_len']", "max_model_len=4096")
        txt = txt.replace("max_num_batched_tokens=8192", "max_num_batched_tokens=4096")
        txt = txt.replace("max_num_seqs=8", "max_num_seqs=4")
        txt = txt.replace("root=Path(__file__).resolve().parents[2]", "root=Path('/data0/users/lixiaoyang/10.31/multilingual-research')")
        txt = txt.replace("Path(__file__).resolve().parents[2]", "Path('/data0/users/lixiaoyang/10.31/multilingual-research')")
        GEN_CODE_8B.write_text(txt, encoding="utf-8")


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


def run_stage(arm_name: str, ckpt_path: str, task: str, gpu_uuid: str, eval_root: Path, max_user_gpus: int = 4):
    out_dir = eval_root / task
    if (out_dir / "DONE.json").exists():
        print(f"[q3_8b_eval] Skipping {arm_name}/{task} (DONE.json exists)", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    score_cmd = None
    lm_py = "/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python"
    hf_args = f"pretrained={ckpt_path},tokenizer={BASE_MODEL},dtype=bfloat16,enable_thinking=False,max_batch_size=2"

    if task == "tydiqa":
        cmd = [
            lm_py, "-m", "lm_eval", "run", "--model", "hf", "--model_args", hf_args,
            "--tasks", "transfer_goldp_sw",
            "--include_path", "/data0/users/lixiaoyang/reproductions/multilingual_transfer_eval8k/tydiqa",
            "--num_fewshot", "0", "--apply_chat_template", "--batch_size", "2",
            "--device", "cuda:0", "--output_path", str(out_dir / "results"),
            "--log_samples", "--seed", "42",
        ]
    else:
        family = "screen8k-v1" if task in ("reading", "xnli", "sib") else "retention-v1"
        old_dir = OLD_PLANS / family / SEED_RUN / task
        src_plan = json.loads((old_dir / "PLAN.json").read_text())
        cmd = [x.replace(str(old_dir), str(out_dir)) for x in src_plan["command"]]
        score_cmd = src_plan.get("score") or src_plan.get("scoring")
        if score_cmd:
            score_cmd = [x.replace(str(old_dir), str(out_dir)) for x in score_cmd]

        if "--model_args" in cmd:
            idx = cmd.index("--model_args") + 1
            fields = [
                f for f in cmd[idx].split(",")
                if not f.startswith(("peft=", "lora_local_path=", "max_lora_rank="))
            ]
            new_fields = []
            for f in fields:
                if f.startswith("pretrained="):
                    new_fields.append(f"pretrained={ckpt_path}")
                elif f.startswith("tokenizer="):
                    new_fields.append(f"tokenizer={BASE_MODEL}")
                elif f.startswith("gpu_memory_utilization="):
                    new_fields.append("gpu_memory_utilization=0.90")
                elif f.startswith("max_model_len="):
                    new_fields.append("max_model_len=4096")
                elif f.startswith("max_num_seqs="):
                    new_fields.append("max_num_seqs=16")
                elif f.startswith("max_num_batched_tokens="):
                    new_fields.append("max_num_batched_tokens=4096")
                elif f.startswith("max_batch_size="):
                    new_fields.append("max_batch_size=2")
                else:
                    new_fields.append(f)
            cmd[idx] = ",".join(new_fields)
            if "--batch_size" in cmd and cmd[cmd.index("--batch_size") + 1] == "auto:4":
                cmd[cmd.index("--batch_size") + 1] = "auto:2"
        else:
            ensure_generate_code_8b()
            cmd[1] = str(GEN_CODE_8B)
            if "--adapter" in cmd:
                ai = cmd.index("--adapter")
                del cmd[ai : ai + 2]
            cmd[cmd.index("--model") + 1] = ckpt_path
            cmd[cmd.index("--tokenizer") + 1] = BASE_MODEL
            cmd[cmd.index("--method") + 1] = "base" if arm_name == "q3_8b_base" else "full"
            cmd[cmd.index("--batch-size") + 1] = "4"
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
    env = build_env(gpu_uuid, task, out_dir)
    print(f"[q3_8b_eval] >>> Running {arm_name} / {task} on {gpu_uuid} ...", flush=True)
    with (out_dir / "run.log").open("w", encoding="utf-8") as log_f:
        subprocess.run(cmd, cwd=RESEARCH_DIR, env=env, stdout=log_f, stderr=log_f, check=True)
        if score_cmd:
            score_env = dict(env, CUDA_VISIBLE_DEVICES="")
            subprocess.run(score_cmd, cwd=RESEARCH_DIR, env=score_env, stdout=log_f, stderr=log_f, check=True)
    elapsed = round(time.monotonic() - t0, 2)
    (out_dir / "DONE.json").write_text(
        json.dumps({"arm": arm_name, "task": task, "status": "done", "elapsed_sec": elapsed}, indent=2)
    )
    print(f"[q3_8b_eval] <<< Finished {arm_name} / {task} in {elapsed}s", flush=True)


def parse_scores(eval_root: Path) -> dict:
    scores = {}
    for task in ("reading", "core", "xnli", "sib", "tydiqa"):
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

    eval_root = PROJECT_ROOT / "eval_runs_q3_8b" / args.arm_name
    eval_root.mkdir(parents=True, exist_ok=True)
    for task in [s.strip() for s in args.stages.split(",") if s.strip()]:
        run_stage(args.arm_name, args.checkpoint, task, args.gpu_uuid, eval_root, args.max_user_gpus)
    parsed = parse_scores(eval_root)
    print(f"[q3_8b_eval] Parsed scores saved -> {eval_root / 'parsed_scores.json'}", flush=True)
    print(json.dumps(parsed, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
