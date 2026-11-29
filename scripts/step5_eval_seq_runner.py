#!/usr/bin/env python3
"""
Step 5 Sequential Multilingual Continual Learning Evaluator (Base -> SW -> AR -> BN).
Evaluates a single merged checkpoint across ALL active languages in the sequence:
  - EN : GSM8K + IFEval + HumanEval+ (retention-v1 locked)
  - SW : Belebele SW + SIB-200 SW + XNLI SW + (optional Global-MMLU SW)
  - AR : Belebele AR + SIB-200 AR + XNLI AR + (optional Global-MMLU AR)
  - BN : Belebele BN + SIB-200 BN + (optional Global-MMLU BN)
Every command reuses the exact locked Suite A / Step 3 protocols!
"""

import argparse
import glob
import json
import os
import subprocess
import time
from pathlib import Path

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
SW_RUNNER = PROJECT_ROOT / "scripts" / "step2_eval_runner.py"
AR_RUNNER = PROJECT_ROOT / "scripts" / "step3_ar_eval_runner.py"
BN_RUNNER = PROJECT_ROOT / "scripts" / "step3_bn_eval_runner.py"
PYTHON = "/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python"


def run_cmd(cmd: list, log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(f"\n=== CMD: {' '.join(cmd)} ===\n")
        f.flush()
        subprocess.run(cmd, stdout=f, stderr=f, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-name", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--gpu-uuid", required=True)
    ap.add_argument("--langs", type=str, default="sw,ar,bn", help="Comma-separated languages to evaluate")
    ap.add_argument("--include-gmmlu", action="store_true", help="Also run 5-shot Global-MMLU (slower, ~50m/lang)")
    ap.add_argument("--max-user-gpus", type=int, default=4)
    args = ap.parse_args()

    langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    log_dir = PROJECT_ROOT / "eval_runs_seq" / args.arm_name
    log_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    # 1. SW + EN (core, humaneval, reading, sib, xnli [, gmmlu])
    sw_stages = ["reading", "sib", "xnli", "core", "humaneval"]
    if args.include_gmmlu:
        sw_stages.append("gmmlu")
    if "sw" in langs:
        print(f"[seq_eval] {args.arm_name}: evaluating SW + EN ({','.join(sw_stages)})...", flush=True)
        run_cmd(
            [
                PYTHON, str(SW_RUNNER),
                "--arm-name", f"seq_{args.arm_name}",
                "--checkpoint", args.checkpoint,
                "--kind", "full",
                "--gpu-uuid", args.gpu_uuid,
                "--stages", ",".join(sw_stages),
                "--max-user-gpus", str(args.max_user_gpus),
            ],
            log_dir / "sw_en.log",
        )

    # 2. AR (reading, sib, xnli [, gmmlu]) — skip core/humaneval since already evaluated above!
    if "ar" in langs:
        ar_stages = ["reading", "sib", "xnli"]
        if args.include_gmmlu:
            ar_stages.append("gmmlu")
        print(f"[seq_eval] {args.arm_name}: evaluating AR ({','.join(ar_stages)})...", flush=True)
        run_cmd(
            [
                PYTHON, str(AR_RUNNER),
                "--arm-name", f"seq_{args.arm_name}",
                "--checkpoint", args.checkpoint,
                "--gpu-uuid", args.gpu_uuid,
                "--stages", ",".join(ar_stages),
                "--max-user-gpus", str(args.max_user_gpus),
            ],
            log_dir / "ar.log",
        )

    # 3. BN (reading, sib [, gmmlu])
    if "bn" in langs:
        bn_stages = ["reading", "sib"]
        if args.include_gmmlu:
            bn_stages.append("gmmlu")
        print(f"[seq_eval] {args.arm_name}: evaluating BN ({','.join(bn_stages)})...", flush=True)
        run_cmd(
            [
                PYTHON, str(BN_RUNNER),
                "--arm-name", f"seq_{args.arm_name}",
                "--checkpoint", args.checkpoint,
                "--gpu-uuid", args.gpu_uuid,
                "--stages", ",".join(bn_stages),
                "--max-user-gpus", str(args.max_user_gpus),
            ],
            log_dir / "bn.log",
        )

    # Aggregate into one clean summary JSON
    summary = {"arm_name": args.arm_name, "checkpoint": args.checkpoint, "langs": langs, "elapsed_sec": round(time.monotonic() - t0, 1)}
    for tag, sub in (("sw_en", PROJECT_ROOT / "eval_runs" / f"seq_{args.arm_name}" / "parsed_scores.json"),
                     ("ar", PROJECT_ROOT / "eval_runs_ar" / f"seq_{args.arm_name}" / "parsed_scores.json"),
                     ("bn", PROJECT_ROOT / "eval_runs_bn" / f"seq_{args.arm_name}" / "parsed_scores.json")):
        if sub.exists():
            summary[tag] = json.loads(sub.read_text())
    (log_dir / "seq_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[seq_eval] DONE {args.arm_name} in {summary['elapsed_sec']}s -> {log_dir / 'seq_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
