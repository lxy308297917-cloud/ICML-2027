#!/usr/bin/env python3
"""
Rev1204 R1: Rerun all 7 Full-Parameter (FFT-class) models with FP32 Master Weights
& FP32 Gradient Accumulation (identical hyperparameters; suffix _fp32m).

Order (per user PS override — MoFO moved to the end):
  1. sw_fft_fp32m                  (FFT)
  2. clean_ewc_fft_fp32m           (EWC FFT)
  3. clean_lwf_kl_fft_fp32m        (LwF-KL FFT)
  4. clean_self_replay_fft_fp32m   (Self-Replay FFT)
  5. s9_ns_o32_whitened_fft_fp32m  (NS-FFT V1)
  6. pd_geoba_full_fp32m           (PD-GeoBA-Full)
  7. sw_mofo_fp32m                 (MoFO)

For each completed checkpoint:
  - Computes 500-step bitwise-unchanged-vs-Base % over trainable scope
  - Evaluates V2 MC (Belebele 900, G-MMLU 14042, SIB 204, XNLI 5010x3 cyclic)
  - Evaluates Generation (TyDiQA-GoldP SW, GSM8K, IFEval, HumanEval+)
  - Updates results/rev1204_r1_fp32m/r1_fft_rerun_table.{json,md} and docs/R1_FFT_RERUN_REPORT.md

Old pure-BF16 checkpoints and results are strictly read-only and never modified.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
from safetensors import safe_open

ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
BASE_MODEL = Path("/data0/users/lixiaoyang/models/Qwen3-4B")
CKPT_ROOT = Path("/data1/lixiaoyang/checkpoints/rev1204_r1_fp32m")
OUT_ROOT = ROOT / "results" / "rev1204_r1_fp32m"
TIER1_JSON = ROOT / "results" / "rev1203_unified_eval" / "tables" / "tier1_23_unified_v2_table.json"
P0_JSON = ROOT / "results" / "rev1203_p0_fft_precision" / "p0_fft_precision_audit.json"
REPORT_MD = ROOT / "docs" / "R1_FFT_RERUN_REPORT.md"

TRAIN_PYTHON = "/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python"
VLLM_PYTHON = "/data1/lixiaoyang/envs/qwen3-eval-vllm-20261101/bin/python"
EVAL_V2_PY = str(ROOT / "scripts" / "eval_unified_v2.py")
HARNESS_PY = "/data0/users/lixiaoyang/10.31/multilingual-research/scripts/sft_v1/harness.py"
EVAL_TASKS_DIR = "/data0/users/lixiaoyang/10.31/multilingual-research/configs/sft_v1/eval_tasks"
TYDIQA_TASKS_DIR = "/data0/users/lixiaoyang/reproductions/multilingual_transfer_eval8k/tydiqa"
GEN_CODE_PY = "/data0/users/lixiaoyang/10.31/multilingual-research/scripts/representation_benchmarks_20261109/generate_code.py"
EXEC_CODE_PY = "/data0/users/lixiaoyang/Documents/Codex/2026-11-10/new-chat/work/benchmark-expansion-20261113/execute_code.py"
HE_DATASET = "/data0/users/lixiaoyang/Documents/Codex/2026-11-10/new-chat/work/benchmark-expansion-20261113/code-assets-v1/humaneval_plus_v2"

PROJ_RE = re.compile(r"^model\.layers\.(\d+)\.(self_attn|mlp)\.(q|k|v|o|gate|up|down)_proj\.weight$")


def build_arm_specs() -> List[dict]:
    return [
        {
            "arm_id": "sw_fft_fp32m",
            "old_arm_id": "sw_fft",
            "label": "FFT",
            "scope": "all_4b",
            "train_cmd": lambda out_dir: [
                TRAIN_PYTHON, str(ROOT / "scripts" / "train_fft_fp32m.py"),
                "--arm-name", "sw_fft_fp32m",
                "--out-dir", str(out_dir),
                "--total-steps", "500",
                "--warmup-steps", "25",
                "--lr", "5e-5",
                "--weight-decay", "0.01",
                "--seed", "42",
            ],
        },
        {
            "arm_id": "clean_ewc_fft_fp32m",
            "old_arm_id": "clean_ewc_fft",
            "label": "EWC FFT",
            "scope": "proj36",
            "train_cmd": lambda out_dir: [
                TRAIN_PYTHON, str(ROOT / "scripts" / "step10_train_clean_baselines.py"),
                "--arm-name", "clean_ewc_fft_fp32m",
                "--mode", "direct",
                "--method", "ewc",
                "--ewc-weight", "2.0",
                "--total-steps", "500",
                "--warmup-steps", "20",
                "--lr", "5e-5",
                "--weight-decay", "0.01",
                "--seed", "42",
                "--out-dir", str(out_dir),
            ],
        },
        {
            "arm_id": "clean_lwf_kl_fft_fp32m",
            "old_arm_id": "clean_lwf_kl_fft",
            "label": "LwF-KL FFT",
            "scope": "proj36",
            "train_cmd": lambda out_dir: [
                TRAIN_PYTHON, str(ROOT / "scripts" / "step10_train_clean_baselines.py"),
                "--arm-name", "clean_lwf_kl_fft_fp32m",
                "--mode", "direct",
                "--method", "lwf_en",
                "--en-n", "800",
                "--en-batch", "4",
                "--lwf-weight", "0.05",
                "--lwf-temp", "1.5",
                "--lwf-topk", "128",
                "--lwf-max-toks", "64",
                "--total-steps", "500",
                "--warmup-steps", "20",
                "--lr", "5e-5",
                "--weight-decay", "0.01",
                "--seed", "42",
                "--out-dir", str(out_dir),
            ],
        },
        {
            "arm_id": "clean_self_replay_fft_fp32m",
            "old_arm_id": "clean_self_replay_fft",
            "label": "Self-Replay FFT",
            "scope": "proj36",
            "train_cmd": lambda out_dir: [
                TRAIN_PYTHON, str(ROOT / "scripts" / "step10_train_clean_baselines.py"),
                "--arm-name", "clean_self_replay_fft_fp32m",
                "--mode", "direct",
                "--method", "self_replay",
                "--en-n", "800",
                "--en-batch", "2",
                "--replay-weight", "0.125",
                "--total-steps", "500",
                "--warmup-steps", "20",
                "--lr", "5e-5",
                "--weight-decay", "0.01",
                "--seed", "42",
                "--out-dir", str(out_dir),
            ],
        },
        {
            "arm_id": "s9_ns_o32_whitened_fft_fp32m",
            "old_arm_id": "s9_ns_o32_whitened_fft",
            "label": "NS-FFT V1",
            "scope": "proj36",
            "train_cmd": lambda out_dir: [
                TRAIN_PYTHON, str(ROOT / "scripts" / "step9c_train_nullspace.py"),
                "--arm-name", "s9_ns_o32_whitened_fft_fp32m",
                "--mode", "direct",
                "--ns-mode", "o32_whitened",
                "--k-min", "32",
                "--k-max", "192",
                "--ns-alpha", "1.0",
                "--total-steps", "500",
                "--warmup-steps", "25",
                "--lr", "5e-5",
                "--weight-decay", "0.01",
                "--seed", "42",
                "--out-dir", str(out_dir),
            ],
        },
        {
            "arm_id": "pd_geoba_full_fp32m",
            "old_arm_id": "pd_geoba_full",
            "label": "PD-GeoBA-Full",
            "scope": "geoba_outer26",
            "train_cmd": lambda out_dir: [
                TRAIN_PYTHON, str(ROOT / "scripts" / "step2v1_train_geoba.py"),
                "--arm-name", "pd_geoba_full_fp32m",
                "--mode", "direct",
                "--auto-core-tau", "0.85",
                "--pd-anchor",
                "--pd-eps", "0.015",
                "--pd-eta", "0.05",
                "--pd-lam-init", "0.5",
                "--pd-lam-min", "0.05",
                "--pd-lam-max", "3.0",
                "--anchor-batch", "4",
                "--total-steps", "500",
                "--warmup-steps", "25",
                "--lr", "5e-5",
                "--weight-decay", "0.01",
                "--seed", "42",
                "--out-dir", str(out_dir),
            ],
        },
        {
            "arm_id": "sw_mofo_fp32m",
            "old_arm_id": "sw_mofo",
            "label": "MoFO",
            "scope": "proj36",
            "train_cmd": lambda out_dir: [
                TRAIN_PYTHON, str(ROOT / "scripts" / "train_mofo_fp32m.py"),
                "--arm-name", "sw_mofo_fp32m",
                "--out-dir", str(out_dir),
                "--total-steps", "500",
                "--warmup-steps", "25",
                "--lr", "5e-5",
                "--weight-decay", "0.01",
                "--seed", "42",
            ],
        },
    ]


def run_cmd(cmd: List[str], env: dict, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\nTAIL:\n{tail}")


def _load_safetensors_index(model_dir: Path) -> Dict[str, Path]:
    idx_file = model_dir / "model.safetensors.index.json"
    if idx_file.exists():
        wm = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
        return {k: model_dir / v for k, v in wm.items()}
    single = model_dir / "model.safetensors"
    assert single.exists(), f"No safetensors found in {model_dir}"
    with safe_open(str(single), framework="pt", device="cpu") as f:
        return {k: single for k in f.keys()}


def compute_weight_diff_vs_base(arm_id: str, ckpt_dir: Path, scope: str) -> dict:
    diff_path = OUT_ROOT / "weight_diffs" / f"{arm_id}.json"
    if diff_path.exists():
        return json.loads(diff_path.read_text(encoding="utf-8"))
    diff_path.parent.mkdir(parents=True, exist_ok=True)

    trainable_blocks = None
    if scope == "geoba_outer26":
        rc = ckpt_dir / "run_config.json"
        if rc.exists():
            trainable_blocks = set(json.loads(rc.read_text(encoding="utf-8")).get("trainable_blocks", []))
        if not trainable_blocks:
            trainable_blocks = set(list(range(0, 14)) + list(range(24, 36)))

    base_map = _load_safetensors_index(BASE_MODEL)
    ckpt_map = _load_safetensors_index(ckpt_dir)

    base_by_shard: Dict[Path, List[str]] = {}
    for k, p in ckpt_map.items():
        if k not in base_map:
            continue
        base_by_shard.setdefault(base_map[k], []).append(k)

    ckpt_handles = {p: safe_open(str(p), framework="pt", device="cpu") for p in set(ckpt_map.values())}
    total_all = 0
    changed_all = 0
    elig_total = 0
    elig_changed = 0
    sq_diff_sum = 0.0
    sq_base_sum = 0.0

    for b_shard, keys in base_by_shard.items():
        with safe_open(str(b_shard), framework="pt", device="cpu") as bf:
            for k in keys:
                tb = bf.get_tensor(k)
                tc = ckpt_handles[ckpt_map[k]].get_tensor(k)
                n = tb.numel()
                chg = int((tc.view(torch.int16) != tb.view(torch.int16)).sum().item()) if tb.dtype == torch.bfloat16 else int((tc != tb).sum().item())
                total_all += n
                changed_all += chg
                is_elig = False
                if scope == "all_4b":
                    is_elig = True
                elif scope == "proj36":
                    is_elig = PROJ_RE.fullmatch(k) is not None
                elif scope == "geoba_outer26":
                    m = PROJ_RE.fullmatch(k)
                    is_elig = (m is not None) and (int(m.group(1)) in trainable_blocks)
                if is_elig:
                    elig_total += n
                    elig_changed += chg
                    diff = tc.float() - tb.float()
                    sq_diff_sum += float(diff.square().sum().item())
                    sq_base_sum += float(tb.float().square().sum().item())
    del ckpt_handles
    gc.collect()

    out = {
        "arm_id": arm_id,
        "scope": scope,
        "total_params_all": total_all,
        "changed_params_all": changed_all,
        "eligible_params": elig_total,
        "changed_in_eligible": elig_changed,
        "final_changed_pct": round(100.0 * elig_changed / max(1, elig_total), 2),
        "final_unchanged_pct": round(100.0 * (elig_total - elig_changed) / max(1, elig_total), 2),
        "rel_delta_frob_pct": round(100.0 * (sq_diff_sum ** 0.5) / max(sq_base_sum ** 0.5, 1e-12), 4),
    }
    diff_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"[R1:diff] {arm_id}: unchanged={out['final_unchanged_pct']:.2f}% "
        f"changed={out['final_changed_pct']:.2f}% rel_dW={out['rel_delta_frob_pct']:.4f}%",
        flush=True,
    )
    return out


def parse_gen_scores(gen_dir: Path) -> dict:
    # Core: GSM8K + IFEval
    core_jsons = sorted((gen_dir / "core" / "results").rglob("results_*.json"))
    assert core_jsons, f"Missing core results in {gen_dir / 'core' / 'results'}"
    cd = json.loads(core_jsons[-1].read_text(encoding="utf-8"))["results"]
    gsm = round(100.0 * float(cd["sft_v1_gsm8k"]["exact_match,flexible-extract"]), 2)
    ife = round(100.0 * float(cd["sft_v1_ifeval"]["prompt_level_strict_acc,none"]), 2)

    # HumanEval+
    he_path = gen_dir / "humaneval" / "execution" / "scores.json"
    assert he_path.exists(), f"Missing {he_path}"
    he_raw = float(json.loads(he_path.read_text(encoding="utf-8"))["plus_pass_at_1"])
    he = round(he_raw * 100.0 if he_raw <= 1.0 else he_raw, 2)

    # TyDiQA
    tydi_jsons = sorted((gen_dir / "tydiqa" / "results").rglob("results_*.json"))
    assert tydi_jsons, f"Missing tydiqa results in {gen_dir / 'tydiqa' / 'results'}"
    td = json.loads(tydi_jsons[-1].read_text(encoding="utf-8"))["results"]
    tydi_raw = float(td["transfer_goldp_sw"]["f1,none"])
    tydi = round(tydi_raw * 100.0 if tydi_raw <= 1.5 else tydi_raw, 2)

    en3 = round((gsm + ife + he) / 3.0, 2)
    parsed = {"tydi": tydi, "gsm": gsm, "ife": ife, "he": he, "en3": en3}
    (gen_dir / "parsed_gen.json").write_text(json.dumps(parsed, indent=2), encoding="utf-8")
    return parsed


def eval_arm(spec: dict, gpu_uuid: str) -> None:
    aid = spec["arm_id"]
    ckpt_dir = CKPT_ROOT / aid
    assert (ckpt_dir / "DONE.json").exists(), f"Checkpoint not finished: {ckpt_dir}"

    # 0. Weight diff vs Base
    compute_weight_diff_vs_base(aid, ckpt_dir, spec["scope"])

    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    env["AYA_EXPECTED_GPU_UUID"] = gpu_uuid

    # 1. V2 MC (Belebele 900, G-MMLU 14042, SIB 204, XNLI 5010x3 cyclic)
    v2_summary = OUT_ROOT / "v2_mc" / "runs" / aid / "summary.json"
    v2_done = False
    if v2_summary.exists():
        v2d = json.loads(v2_summary.read_text(encoding="utf-8"))
        if (
            v2d.get("protocol_version") == "v2"
            and set(["belebele:sw", "gmmlu:sw", "sib:sw"]).issubset(v2d.get("results", {}).keys())
            and "xnli:sw" in v2d.get("cyclic", {})
        ):
            v2_done = True
            print(f"[R1:eval] SKIP V2 MC ({aid}) — already complete", flush=True)

    if not v2_done:
        t0 = time.time()
        print(f"[R1:eval] >>> V2 MC ({aid}: belebele, gmmlu, sib, xnli-cyclic) on {gpu_uuid} ...", flush=True)
        run_cmd(
            [
                TRAIN_PYTHON, EVAL_V2_PY,
                "--out-dir", str(OUT_ROOT / "v2_mc"),
                "--arm-id", aid,
                "--kind", "full",
                "--checkpoint", str(ckpt_dir),
                "--tasks", "belebele:sw,gmmlu:sw,sib:sw,xnli:sw",
                "--cyclic-tasks", "xnli",
            ],
            env=env,
            log_path=OUT_ROOT / "logs" / f"{aid}_v2_mc.log",
        )
        print(f"[R1:eval] <<< V2 MC ({aid}) done in {time.time()-t0:.1f}s", flush=True)

    gen_dir = OUT_ROOT / "gen_eval" / aid

    # 2. Core (GSM8K + IFEval)
    core_done = gen_dir / "core" / "DONE.json"
    if not core_done.exists():
        t0 = time.time()
        print(f"[R1:eval] >>> EN3 Core GSM8K+IFEval ({aid}) on {gpu_uuid} ...", flush=True)
        (gen_dir / "core" / "results").mkdir(parents=True, exist_ok=True)
        env_core = env.copy()
        env_core.update({
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HOME": "/data1/lixiaoyang/hf-cache-qwen3",
            "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "TOKENIZERS_PARALLELISM": "false",
            "NLTK_DATA": "/data1/lixiaoyang/datasets/qwen3-nltk-data-20261031",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "VLLM_USE_V1": "0",
            "SFT_VLLM_TRACE": str(gen_dir / "core" / "completion-metadata.jsonl"),
        })
        run_cmd(
            [
                VLLM_PYTHON, HARNESS_PY, "run",
                "--model", "vllm",
                "--model_args",
                f"pretrained={ckpt_dir},tokenizer={BASE_MODEL},dtype=bfloat16,max_model_len=8192,"
                "gpu_memory_utilization=0.82,max_num_seqs=32,max_num_batched_tokens=8192,"
                "enable_prefix_caching=True,seed=42,enforce_eager=True,enable_thinking=False",
                "--tasks", "sft_v1_gsm8k,sft_v1_ifeval",
                "--include_path", EVAL_TASKS_DIR,
                "--apply_chat_template",
                "--batch_size", "auto",
                "--output_path", str(gen_dir / "core" / "results"),
                "--log_samples",
                "--seed", "42",
            ],
            env=env_core,
            log_path=gen_dir / "core" / "run.log",
        )
        core_done.write_text(json.dumps({"arm_id": aid, "elapsed_sec": round(time.time() - t0, 1)}))
        print(f"[R1:eval] <<< EN3 Core ({aid}) done in {time.time()-t0:.1f}s", flush=True)

    # 3. HumanEval+
    he_done = gen_dir / "humaneval" / "DONE.json"
    if not he_done.exists():
        t0 = time.time()
        print(f"[R1:eval] >>> HumanEval+ ({aid}) on {gpu_uuid} ...", flush=True)
        he_gen = gen_dir / "humaneval" / "generation"
        he_exec = gen_dir / "humaneval" / "execution"
        he_gen.parent.mkdir(parents=True, exist_ok=True)
        env_he = env.copy()
        env_he.update({
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HOME": "/data1/lixiaoyang/hf-cache-qwen3",
            "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "TOKENIZERS_PARALLELISM": "false",
            "NLTK_DATA": "/data1/lixiaoyang/datasets/qwen3-nltk-data-20261031",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "VLLM_USE_V1": "1",
        })
        time.sleep(10)
        for attempt in range(3):
            if he_gen.exists():
                shutil.rmtree(he_gen)
            try:
                run_cmd(
                    [
                        VLLM_PYTHON, GEN_CODE_PY,
                        "--dataset", HE_DATASET,
                        "--model", str(ckpt_dir),
                        "--tokenizer", str(BASE_MODEL),
                        "--method", "full",
                        "--gpu-uuid", gpu_uuid,
                        "--output", str(he_gen),
                        "--scope", "full",
                        "--batch-size", "8",
                        "--max-user-gpus", "8",
                    ],
                    env=env_he,
                    log_path=gen_dir / "humaneval" / "gen.log",
                )
                break
            except RuntimeError as exc:
                if "preflight" in str(exc) and attempt < 2:
                    print(f"[R1:eval] Preflight retry {attempt+1}/3 for {aid} ...", flush=True)
                    time.sleep(20)
                    continue
                raise
        if he_exec.exists():
            shutil.rmtree(he_exec)
        run_cmd(
            [
                TRAIN_PYTHON, EXEC_CODE_PY,
                "--generation", str(he_gen),
                "--output", str(he_exec),
                "--dataset", "humaneval",
            ],
            env=env_he,
            log_path=gen_dir / "humaneval" / "score.log",
        )
        he_done.write_text(json.dumps({"arm_id": aid, "elapsed_sec": round(time.time() - t0, 1)}))
        print(f"[R1:eval] <<< HumanEval+ ({aid}) done in {time.time()-t0:.1f}s", flush=True)

    # 4. TyDiQA-GoldP SW
    tydi_done = gen_dir / "tydiqa" / "DONE.json"
    if not tydi_done.exists():
        t0 = time.time()
        print(f"[R1:eval] >>> TyDiQA-GoldP SW ({aid}) on {gpu_uuid} ...", flush=True)
        (gen_dir / "tydiqa" / "results").mkdir(parents=True, exist_ok=True)
        env_tydi = env.copy()
        env_tydi.update({
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HOME": "/data1/lixiaoyang/hf-cache-qwen3",
            "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "TOKENIZERS_PARALLELISM": "false",
            "NLTK_DATA": "/data1/lixiaoyang/datasets/qwen3-nltk-data-20261031",
        })
        run_cmd(
            [
                TRAIN_PYTHON, "-m", "lm_eval", "run",
                "--model", "hf",
                "--model_args", f"pretrained={ckpt_dir},tokenizer={BASE_MODEL},dtype=bfloat16,enable_thinking=False,max_batch_size=4",
                "--tasks", "transfer_goldp_sw",
                "--include_path", TYDIQA_TASKS_DIR,
                "--num_fewshot", "0",
                "--apply_chat_template",
                "--batch_size", "4",
                "--device", "cuda:0",
                "--output_path", str(gen_dir / "tydiqa" / "results"),
                "--log_samples",
                "--seed", "42",
            ],
            env=env_tydi,
            log_path=gen_dir / "tydiqa" / "run.log",
        )
        tydi_done.write_text(json.dumps({"arm_id": aid, "elapsed_sec": round(time.time() - t0, 1)}))
        print(f"[R1:eval] <<< TyDiQA-GoldP SW ({aid}) done in {time.time()-t0:.1f}s", flush=True)

    parsed = parse_gen_scores(gen_dir)
    print(f"[R1:eval] Parsed {aid}: {parsed}", flush=True)


def aggregate_and_write_report() -> dict:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    tier1_data = json.loads(TIER1_JSON.read_text(encoding="utf-8"))
    tier1_by_id = {r["arm_id"]: r for r in tier1_data["rows"]}
    p0_data = json.loads(P0_JSON.read_text(encoding="utf-8"))
    p0_diffs = p0_data.get("final_checkpoint_diffs", {})

    def extract_tier1_flat(r: dict) -> dict:
        mc = r.get("mc") or {}
        gen = r.get("gen") or {}
        return {
            "belebele": mc.get("bel"),
            "gmmlu": mc.get("gml"),
            "sib": mc.get("sib_acc"),
            "xnli": mc.get("xnli_3cyc"),
            "tydi": gen.get("tydi"),
            "gsm": gen.get("gsm"),
            "ife": gen.get("ife"),
            "he": gen.get("he"),
            "en3": gen.get("en3"),
        }

    base_row = extract_tier1_flat(tier1_by_id["qwen3_4b_base"])
    specs = build_arm_specs()

    rows_out = []
    for sp in specs:
        aid = sp["arm_id"]
        old_id = sp["old_arm_id"]
        old_r = extract_tier1_flat(tier1_by_id.get(old_id, {}))
        old_unch = p0_diffs.get(old_id, {}).get("final_unchanged_pct")

        ckpt_done = CKPT_ROOT / aid / "DONE.json"
        diff_p = OUT_ROOT / "weight_diffs" / f"{aid}.json"
        v2_p = OUT_ROOT / "v2_mc" / "runs" / aid / "summary.json"
        gen_p = OUT_ROOT / "gen_eval" / aid / "parsed_gen.json"

        train_meta = json.loads(ckpt_done.read_text(encoding="utf-8")) if ckpt_done.exists() else None
        diff_meta = json.loads(diff_p.read_text(encoding="utf-8")) if diff_p.exists() else None
        v2_meta = json.loads(v2_p.read_text(encoding="utf-8")) if v2_p.exists() else None
        gen_meta = json.loads(gen_p.read_text(encoding="utf-8")) if gen_p.exists() else None

        new_r = {}
        if v2_meta is not None:
            res = v2_meta.get("results", {})
            cyc = v2_meta.get("cyclic", {})
            new_r["belebele"] = round(float(res["belebele:sw"]["acc"]), 2) if "belebele:sw" in res else None
            new_r["gmmlu"] = round(float(res["gmmlu:sw"]["acc"]), 2) if "gmmlu:sw" in res else None
            new_r["sib"] = round(float(res["sib:sw"]["acc"]), 2) if "sib:sw" in res else None
            new_r["xnli"] = round(float(cyc["xnli:sw"]["mean_acc"]), 2) if "xnli:sw" in cyc else None
            new_r["xnli_std"] = round(float(cyc["xnli:sw"]["std_acc"]), 2) if "xnli:sw" in cyc else None
            new_r["total_n_clipped"] = int(v2_meta.get("total_n_clipped", -1))
            new_r["protocol_version"] = v2_meta.get("protocol_version")
        if gen_meta is not None:
            new_r.update(gen_meta)
        if diff_meta is not None:
            new_r["final_unchanged_pct"] = diff_meta["final_unchanged_pct"]
            new_r["rel_delta_frob_pct"] = diff_meta["rel_delta_frob_pct"]
        if train_meta is not None:
            new_r["wall_seconds"] = train_meta.get("wall_seconds")
            new_r["peak_vram_gb"] = train_meta.get("peak_vram_gb")

        status = "DONE" if (v2_meta and gen_meta and diff_meta) else ("TRAINED" if train_meta else "PENDING")
        rows_out.append({
            "arm_id": aid,
            "old_arm_id": old_id,
            "label": sp["label"],
            "status": status,
            "old": {
                "belebele": old_r.get("belebele"),
                "gmmlu": old_r.get("gmmlu"),
                "sib": old_r.get("sib"),
                "xnli": old_r.get("xnli"),
                "tydi": old_r.get("tydi"),
                "gsm": old_r.get("gsm"),
                "ife": old_r.get("ife"),
                "he": old_r.get("he"),
                "en3": old_r.get("en3"),
                "final_unchanged_pct": old_unch,
            },
            "new": new_r,
        })

    payload = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "protocol_version": "v2",
        "base": {
            "belebele": base_row.get("belebele"),
            "gmmlu": base_row.get("gmmlu"),
            "sib": base_row.get("sib"),
            "xnli": base_row.get("xnli"),
            "tydi": base_row.get("tydi"),
            "gsm": base_row.get("gsm"),
            "ife": base_row.get("ife"),
            "he": base_row.get("he"),
            "en3": base_row.get("en3"),
        },
        "rows": rows_out,
    }
    (OUT_ROOT / "r1_fft_rerun_table.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def fmt(v):
        return f"{v:.2f}" if isinstance(v, (int, float)) else "TBD"

    def fdelta(nv, ov):
        if isinstance(nv, (int, float)) and isinstance(ov, (int, float)):
            return f"{nv - ov:+.2f}"
        return "TBD"

    md = [
        "# R1：全参（FFT 类）FP32 主权重重跑对照表（V2 协议）",
        "",
        f"- 更新时间：{payload['updated_at']}",
        "- 评测协议：`EVAL_RULES.md` V2（`eval_unified_v2.py`，`max_length=8192`，`clip=0`，XNLI 3 循环全量 5,010，G-MMLU 全量 14,042，Belebele 900，SIB 204）+ 锁定生成评测（TyDiQA-GoldP SW / GSM8K / IFEval / HumanEval+）。",
        "- 说明：旧行（`pure_bf16`）来自只读表 `results/rev1203_unified_eval/tables/tier1_23_unified_v2_table.json`；新行（`_fp32m`）超参、数据、种子与旧训练完全一致，唯一变量为启用 CPU FP32 主权重与 FP32 梯度累积。",
        "",
        "## 1. 新旧对照总表（Base vs 旧纯 BF16 vs 新 `_fp32m`）",
        "",
        "| 方法 / 运行 ID | 状态 | 未改动参数% (500步) | Belebele | G-MMLU | SIB-200 | XNLI (3cyc) | TyDiQA F1 | GSM8K | IFEval | HE+ | EN3 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| **Base (`base_qwen3_4b`)** | REF | — | {fmt(base_row['belebele'])} | {fmt(base_row['gmmlu'])} | {fmt(base_row['sib'])} | {fmt(base_row['xnli'])} | {fmt(base_row['tydi'])} | {fmt(base_row['gsm'])} | {fmt(base_row['ife'])} | {fmt(base_row['he'])} | {fmt(base_row['en3'])} |",
    ]
    for row in rows_out:
        o = row["old"]
        n = row["new"]
        md.append(
            f"| {row['label']} 旧 (`{row['old_arm_id']}`, bf16) | OLD | {fmt(o.get('final_unchanged_pct'))}% | "
            f"{fmt(o.get('belebele'))} | {fmt(o.get('gmmlu'))} | {fmt(o.get('sib'))} | {fmt(o.get('xnli'))} | "
            f"{fmt(o.get('tydi'))} | {fmt(o.get('gsm'))} | {fmt(o.get('ife'))} | {fmt(o.get('he'))} | {fmt(o.get('en3'))} |"
        )
        md.append(
            f"| **{row['label']} 新 (`{row['arm_id']}`)** | {row['status']} | {fmt(n.get('final_unchanged_pct'))}% | "
            f"{fmt(n.get('belebele'))} | {fmt(n.get('gmmlu'))} | {fmt(n.get('sib'))} | {fmt(n.get('xnli'))} | "
            f"{fmt(n.get('tydi'))} | {fmt(n.get('gsm'))} | {fmt(n.get('ife'))} | {fmt(n.get('he'))} | {fmt(n.get('en3'))} |"
        )
        md.append(
            f"| ↳ Δ (新 − 旧) | — | {fdelta(n.get('final_unchanged_pct'), o.get('final_unchanged_pct'))} | "
            f"{fdelta(n.get('belebele'), o.get('belebele'))} | {fdelta(n.get('gmmlu'), o.get('gmmlu'))} | {fdelta(n.get('sib'), o.get('sib'))} | {fdelta(n.get('xnli'), o.get('xnli'))} | "
            f"{fdelta(n.get('tydi'), o.get('tydi'))} | {fdelta(n.get('gsm'), o.get('gsm'))} | {fdelta(n.get('ife'), o.get('ife'))} | {fdelta(n.get('he'), o.get('he'))} | {fdelta(n.get('en3'), o.get('en3'))} |"
        )

    md += [
        "",
        "## 2. 训练耗时与显存记录",
        "",
        "| 运行 ID | 状态 | 训练耗时 (s) | 峰值 VRAM (GB) | 相对权重变化 ‖ΔW‖_F/‖W0‖_F | V2 clip 数 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in rows_out:
        n = row["new"]
        ws = f"{n['wall_seconds']:.1f}" if isinstance(n.get("wall_seconds"), (int, float)) else "TBD"
        vr = f"{n['peak_vram_gb']:.2f}" if isinstance(n.get("peak_vram_gb"), (int, float)) else "TBD"
        rdw = f"{n['rel_delta_frob_pct']:.4f}%" if isinstance(n.get("rel_delta_frob_pct"), (int, float)) else "TBD"
        cl = str(n["total_n_clipped"]) if "total_n_clipped" in n else "TBD"
        md.append(f"| `{row['arm_id']}` | {row['status']} | {ws} | {vr} | {rdw} | {cl} |")

    text = "\n".join(md) + "\n"
    (OUT_ROOT / "r1_fft_rerun_table.md").write_text(text, encoding="utf-8")
    REPORT_MD.write_text(text, encoding="utf-8")
    print(f"[R1] Updated {OUT_ROOT / 'r1_fft_rerun_table.md'} & {REPORT_MD}", flush=True)
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-uuid", default=os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    ap.add_argument("--arms", default="", help="Comma-separated subset of arm_ids (default: all 7 in priority order)")
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()

    if args.aggregate_only:
        aggregate_and_write_report()
        return

    assert args.gpu_uuid, "--gpu-uuid or CUDA_VISIBLE_DEVICES required"
    specs = build_arm_specs()
    if args.arms.strip():
        want = [x.strip() for x in args.arms.split(",") if x.strip()]
        by_id = {s["arm_id"]: s for s in specs}
        specs = [by_id[a] for a in want]

    CKPT_ROOT.mkdir(parents=True, exist_ok=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid

    for sp in specs:
        aid = sp["arm_id"]
        ckpt_dir = CKPT_ROOT / aid
        if not args.skip_train:
            if (ckpt_dir / "DONE.json").exists():
                print(f"[R1:train] SKIP {aid} (DONE.json exists)", flush=True)
            else:
                t0 = time.time()
                print(f"[R1:train] >>> Starting {aid} on {args.gpu_uuid} ...", flush=True)
                run_cmd(sp["train_cmd"](ckpt_dir), env=env, log_path=OUT_ROOT / "logs" / f"{aid}_train.log")
                print(f"[R1:train] <<< Finished {aid} in {time.time()-t0:.1f}s", flush=True)
        if not args.skip_eval:
            eval_arm(sp, args.gpu_uuid)
        aggregate_and_write_report()


if __name__ == "__main__":
    main()
