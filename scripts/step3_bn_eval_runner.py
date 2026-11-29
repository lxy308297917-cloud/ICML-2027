#!/usr/bin/env python3
"""
Step 3 Locked Formal Evaluation Runner for Bengali (BN 8k, Qwen3-4B).
Uses 100% locked evaluation parity with SW & AR:
  - reading : belebele_ben_Beng_study (900)
  - core    : sft_v1_gsm8k + sft_v1_ifeval
  - humaneval : EvalPlus HumanEval+ pass@1
  - tydiqa  : transfer_goldp_bn
  - sib     : s3fs_sib_bn (built verbatim from sw_bn_p_8k_v1/inputs/bn_sib.tsv)
  - gmmlu   : s3fs_gmmlu_bn (5-shot, built verbatim from sw_bn_p_8k_v1/inputs/bn_gmmlu_*.parquet)
"""

import argparse
import csv
import glob
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
BASE_MODEL = "/data0/users/lixiaoyang/models/Qwen3-4B"
OLD_PLANS = Path("/data0/users/lixiaoyang/logs/s3_task_sensitive_keep_v1")
SEED_RUN = "PCA32-screen8k-seed42-v1"
RESEARCH_DIR = "/data0/users/lixiaoyang/10.31/multilingual-research"
BN_INPUTS = Path("/data0/users/lixiaoyang/reproductions/sw_bn_p_8k_v1/inputs")
BN_EVAL_CACHE = PROJECT_ROOT / "data_cache" / "bn_eval"

DEFAULT_STAGES = ["reading", "core", "humaneval", "tydiqa", "sib", "gmmlu"]


def prepare_bn_task_configs():
    """Create locked s3fs_sib_bn and s3fs_gmmlu_bn YAML configs once, 100% matching SW templates."""
    BN_EVAL_CACHE.mkdir(parents=True, exist_ok=True)

    # 1. SIB-200 BN JSONL + YAML
    sib_jsonl = BN_EVAL_CACHE / "sib_bn_test.jsonl"
    sib_yaml = BN_EVAL_CACHE / "s3fs_sib_bn.yaml"
    if not sib_jsonl.exists():
        rows = []
        with (BN_INPUTS / "bn_sib.tsv").open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for r in reader:
                rows.append({"text": r["text"], "label": r["category"]})
        sib_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    if not sib_yaml.exists():
        sib_yaml.write_text(
            f"""task: s3fs_sib_bn
dataset_path: json
dataset_kwargs:
  data_files:
    test: {sib_jsonl}
test_split: test
output_type: multiple_choice
doc_to_text: 'Classify the topic of the following text. Choose exactly one label from:
  science/technology, travel, politics, sports, health, entertainment, geography.


  Text: {{{{text}}}}

  Topic:'
doc_to_choice:
- science/technology
- travel
- politics
- sports
- health
- entertainment
- geography
doc_to_target: '{{{{label}}}}'
target_delimiter: ' '
num_fewshot: 0
metric_list:
- metric: acc_norm
  aggregation: mean
  higher_is_better: true
- metric: acc
  aggregation: mean
  higher_is_better: true
metadata:
  version: 1
""",
            encoding="utf-8",
        )

    # 2. Global-MMLU BN YAML dir (copied verbatim from gmmlu_sw, swapping sw -> bn + parquet paths)
    gmmlu_dst = BN_EVAL_CACHE / "gmmlu_bn"
    if not (gmmlu_dst / "_s3fs_gmmlu_bn.yaml").exists():
        gmmlu_src = Path("/data0/users/lixiaoyang/reproductions/s3_functional_space_20261116/configs/multitask-v2/gmmlu_sw")
        gmmlu_dst.mkdir(parents=True, exist_ok=True)
        for p in gmmlu_src.iterdir():
            if p.name == "__pycache__":
                continue
            if p.name == "utils.py":
                shutil.copy2(p, gmmlu_dst / "utils.py")
            elif p.name == "_template_yaml":
                txt = p.read_text(encoding="utf-8")
                txt = txt.replace(
                    "/data0/users/lixiaoyang/reproductions/s3_functional_space_20261116/inputs/sources/global_mmlu/sw/dev.parquet",
                    str(BN_INPUTS / "bn_gmmlu_dev.parquet"),
                ).replace(
                    "/data0/users/lixiaoyang/reproductions/s3_functional_space_20261116/inputs/sources/global_mmlu/sw/test.parquet",
                    str(BN_INPUTS / "bn_gmmlu_test.parquet"),
                )
                (gmmlu_dst / "_template_yaml").write_text(txt, encoding="utf-8")
            elif p.suffix == ".yaml":
                new_name = p.name.replace("_sw", "_bn")
                txt = p.read_text(encoding="utf-8").replace("s3fs_gmmlu_sw", "s3fs_gmmlu_bn")
                (gmmlu_dst / new_name).write_text(txt, encoding="utf-8")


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
        print(f"[bn_eval] Skipping {arm_name}/{task} (DONE.json exists)", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    score_cmd = None

    lm_py = "/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python"
    hf_args = f"pretrained={ckpt_path},tokenizer={BASE_MODEL},dtype=bfloat16,enable_thinking=False,max_batch_size=4"

    if task == "reading":
        cmd = [
            lm_py, "-m", "lm_eval", "run", "--model", "hf", "--model_args", hf_args,
            "--tasks", "belebele_ben_Beng_study",
            "--include_path", "/data0/users/lixiaoyang/reproductions/ja_bn_transfer8k/config",
            "--num_fewshot", "0", "--apply_chat_template", "--batch_size", "auto:4",
            "--device", "cuda:0", "--output_path", str(out_dir / "results"),
            "--log_samples", "--seed", "42",
        ]
    elif task == "tydiqa":
        cmd = [
            lm_py, "-m", "lm_eval", "run", "--model", "hf", "--model_args", hf_args,
            "--tasks", "transfer_goldp_bn",
            "--include_path", "/data0/users/lixiaoyang/reproductions/multilingual_transfer_eval8k/tydiqa",
            "--num_fewshot", "0", "--apply_chat_template", "--batch_size", "4",
            "--device", "cuda:0", "--output_path", str(out_dir / "results"),
            "--log_samples", "--seed", "42",
        ]
    elif task == "sib":
        cmd = [
            lm_py, "-m", "lm_eval", "run", "--model", "hf", "--model_args", hf_args,
            "--tasks", "s3fs_sib_bn",
            "--include_path", str(BN_EVAL_CACHE),
            "--num_fewshot", "0", "--apply_chat_template", "--batch_size", "auto:4",
            "--device", "cuda:0", "--output_path", str(out_dir / "results"),
            "--log_samples", "--seed", "42",
        ]
    elif task == "gmmlu":
        cmd = [
            lm_py, "-m", "lm_eval", "run", "--model", "hf", "--model_args", hf_args,
            "--tasks", "s3fs_gmmlu_bn",
            "--include_path", str(BN_EVAL_CACHE / "gmmlu_bn"),
            "--num_fewshot", "5", "--apply_chat_template", "--batch_size", "auto:4",
            "--device", "cuda:0", "--output_path", str(out_dir / "results"),
            "--log_samples", "--seed", "42",
        ]
    elif task in ("core", "humaneval"):
        old_dir = OLD_PLANS / "retention-v1" / SEED_RUN / task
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
            fields = [f"pretrained={ckpt_path}" if f.startswith("pretrained=") else f for f in fields]
            cmd[idx] = ",".join(fields)
        else:
            if "--adapter" in cmd:
                ai = cmd.index("--adapter")
                del cmd[ai : ai + 2]
            cmd[cmd.index("--model") + 1] = ckpt_path
            cmd[cmd.index("--method") + 1] = "full"
            cmd[cmd.index("--gpu-uuid") + 1] = gpu_uuid
            if "--max-user-gpus" in cmd:
                cmd[cmd.index("--max-user-gpus") + 1] = str(max_user_gpus)
    else:
        raise ValueError(f"Unsupported task: {task}")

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
    print(f"[bn_eval] >>> Running {arm_name} / {task} on {gpu_uuid} ...", flush=True)
    with (out_dir / "run.log").open("w", encoding="utf-8") as log_f:
        subprocess.run(cmd, cwd=RESEARCH_DIR, env=env, stdout=log_f, stderr=log_f, check=True)
        if score_cmd:
            score_env = dict(env, CUDA_VISIBLE_DEVICES="")
            subprocess.run(score_cmd, cwd=RESEARCH_DIR, env=score_env, stdout=log_f, stderr=log_f, check=True)
    elapsed = round(time.monotonic() - t0, 2)
    (out_dir / "DONE.json").write_text(
        json.dumps({"arm": arm_name, "task": task, "status": "done", "elapsed_sec": elapsed}, indent=2)
    )
    print(f"[bn_eval] <<< Finished {arm_name} / {task} in {elapsed}s", flush=True)


def parse_scores(eval_root: Path) -> dict:
    scores = {}
    for task in ("reading", "core", "gmmlu", "sib", "tydiqa"):
        fs = sorted(glob.glob(str(eval_root / task / "results" / "**" / "results_*.json"), recursive=True))
        if not fs:
            continue
        data = json.loads(Path(fs[-1]).read_text())
        for t_name, vals in data.get("results", {}).items():
            if "gmmlu_bn_" in t_name:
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
    ap.add_argument("--max-user-gpus", type=int, default=4)
    args = ap.parse_args()

    prepare_bn_task_configs()
    eval_root = PROJECT_ROOT / "eval_runs_bn" / args.arm_name
    eval_root.mkdir(parents=True, exist_ok=True)
    for task in [s.strip() for s in args.stages.split(",") if s.strip()]:
        run_stage(args.arm_name, args.checkpoint, task, args.gpu_uuid, eval_root, args.max_user_gpus)
    parsed = parse_scores(eval_root)
    print(f"[bn_eval] Parsed scores saved -> {eval_root / 'parsed_scores.json'}", flush=True)
    print(json.dumps(parsed, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
