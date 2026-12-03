#!/usr/bin/env python3
"""
Rev1203 Task E4: Mid-Rollback (B12-23) and Outer-Rollback (B0-11 + B24-35)
on FFT, LoRA-All36, and MoFO checkpoints.

Evaluates each of the 6 rolled-back checkpoints strictly under EVAL_RULES.md:
  - Multiple-choice (V2, max_length=8192, clip=0, bs=1, bf16):
      belebele:sw (n=900, shift=0), sib:sw (n=204, A-G), gmmlu:sw (n=14042, full)
  - Generation EN3 (exact locked Suite A / T0.2 harness: chat template, enable_thinking=False, greedy):
      GSM8K (1319), IFEval (541), HumanEval+ (164)

Supports --shard-idx / --num-shards or --arms for multi-GPU parallel execution.
Cleans up temporary merged safetensors on /data1 after both V2 and EN3 DONE.json succeed.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
BASE_MODEL = Path("/data0/users/lixiaoyang/models/Qwen3-4B")
TRAIN_PYTHON = "/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python"
VLLM_PYTHON = "/data1/lixiaoyang/envs/qwen3-eval-vllm-20261101/bin/python"
HARNESS_PY = "/data0/users/lixiaoyang/10.31/multilingual-research/scripts/sft_v1/harness.py"
EVAL_TASKS_DIR = "/data0/users/lixiaoyang/10.31/multilingual-research/configs/sft_v1/eval_tasks"
GEN_CODE_PY = "/data0/users/lixiaoyang/10.31/multilingual-research/scripts/representation_benchmarks_20261109/generate_code.py"
EXEC_CODE_PY = "/data0/users/lixiaoyang/Documents/Codex/2026-11-10/new-chat/work/benchmark-expansion-20261113/execute_code.py"
HE_DATASET = "/data0/users/lixiaoyang/Documents/Codex/2026-11-10/new-chat/work/benchmark-expansion-20261113/code-assets-v1/humaneval_plus_v2"
EVAL_V2_PY = str(PROJECT_ROOT / "scripts" / "eval_unified_v2.py")

TMP_CKPT_ROOT = Path("/data1/lixiaoyang/checkpoints/rev1203_e4_rollback")
OUT_ROOT = PROJECT_ROOT / "results" / "rev1203_e4_rollback"
TIER1_RUNS = PROJECT_ROOT / "results" / "rev1203_unified_eval" / "runs"
LEGACY_SUITE_A = PROJECT_ROOT / "results" / "legacy" / "legacy_suite_a_all_locked_eval_scores.json"

MID_BLOCKS = list(range(12, 24))                           # B12..B23 (12 blocks)
OUTER_BLOCKS = list(range(0, 12)) + list(range(24, 36))    # B0..B11 + B24..B35 (24 blocks)

E4_ARMS = [
    {
        "arm_id": "fft_mid_b12_23",
        "family": "FFT",
        "variant": "mid_rollback_b12_23",
        "kind": "full",
        "source_ckpt": "/data0/users/lixiaoyang/models/checkpoint/sw_fft8k_seed42/FFT",
        "rollback_blocks": MID_BLOCKS,
    },
    {
        "arm_id": "fft_outer_b0_11_24_35",
        "family": "FFT",
        "variant": "outer_rollback_b0_11_24_35",
        "kind": "full",
        "source_ckpt": "/data0/users/lixiaoyang/models/checkpoint/sw_fft8k_seed42/FFT",
        "rollback_blocks": OUTER_BLOCKS,
    },
    {
        "arm_id": "lora_mid_b12_23",
        "family": "LoRA-All36",
        "variant": "mid_rollback_b12_23",
        "kind": "lora",
        "source_ckpt": "/data0/users/lixiaoyang/multilingual-cl-icml27/checkpoints/baseline_lora_r64_all36",
        "rollback_blocks": MID_BLOCKS,
    },
    {
        "arm_id": "lora_outer_b0_11_24_35",
        "family": "LoRA-All36",
        "variant": "outer_rollback_b0_11_24_35",
        "kind": "lora",
        "source_ckpt": "/data0/users/lixiaoyang/multilingual-cl-icml27/checkpoints/baseline_lora_r64_all36",
        "rollback_blocks": OUTER_BLOCKS,
    },
    {
        "arm_id": "mofo_mid_b12_23",
        "family": "MoFO",
        "variant": "mid_rollback_b12_23",
        "kind": "full",
        "source_ckpt": "/data0/users/lixiaoyang/models/checkpoint/qwen3_sw_sparse_8k_v1/MoFO",
        "rollback_blocks": MID_BLOCKS,
    },
    {
        "arm_id": "mofo_outer_b0_11_24_35",
        "family": "MoFO",
        "variant": "outer_rollback_b0_11_24_35",
        "kind": "full",
        "source_ckpt": "/data0/users/lixiaoyang/models/checkpoint/qwen3_sw_sparse_8k_v1/MoFO",
        "rollback_blocks": OUTER_BLOCKS,
    },
]


def build_rolled_back_checkpoint(arm: dict, dst_dir: Path) -> Path:
    done_flag = dst_dir / "BUILD_DONE.json"
    if done_flag.exists():
        print(f"[E4:build] Reusing existing rolled-back ckpt {dst_dir}", flush=True)
        return dst_dir

    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    rb_set = set(arm["rollback_blocks"])
    t0 = time.time()
    print(f"[E4:build] Materializing {arm['arm_id']} (kind={arm['kind']}, rollback={len(rb_set)} blocks) -> {dst_dir}", flush=True)

    if arm["kind"] == "lora":
        from peft import PeftModel
        base = AutoModelForCausalLM.from_pretrained(str(BASE_MODEL), dtype=torch.bfloat16, local_files_only=True)
        model = PeftModel.from_pretrained(base, arm["source_ckpt"], local_files_only=True)
        # Zero out LoRA weights on rollback_blocks BEFORE merge -> exact base weights on rollback_blocks!
        zeroed = 0
        for name, param in model.named_parameters():
            if "lora_" in name:
                for b in rb_set:
                    if f".layers.{b}." in name:
                        param.data.zero_()
                        zeroed += 1
                        break
        merged = model.merge_and_unload()
        merged.save_pretrained(str(dst_dir), safe_serialization=True)
        del model, merged, base
        restored_info = {"zeroed_lora_tensors": zeroed}
    else:
        ft = AutoModelForCausalLM.from_pretrained(arm["source_ckpt"], dtype=torch.bfloat16, local_files_only=True)
        base = AutoModelForCausalLM.from_pretrained(str(BASE_MODEL), dtype=torch.bfloat16, local_files_only=True)
        ft_sd = ft.state_dict()
        base_sd = base.state_dict()
        restored = 0
        for k in list(ft_sd.keys()):
            for b in rb_set:
                if k.startswith(f"model.layers.{b}."):
                    ft_sd[k].copy_(base_sd[k])
                    restored += 1
                    break
        ft.save_pretrained(str(dst_dir), safe_serialization=True)
        del ft, base, ft_sd, base_sd
        restored_info = {"restored_base_tensors": restored}

    tok = AutoTokenizer.from_pretrained(str(BASE_MODEL), local_files_only=True)
    tok.save_pretrained(str(dst_dir))
    gc.collect()
    done_flag.write_text(json.dumps({
        "arm_id": arm["arm_id"],
        "source_ckpt": arm["source_ckpt"],
        "rollback_blocks": arm["rollback_blocks"],
        "elapsed_sec": round(time.time() - t0, 1),
        **restored_info,
    }, indent=2))
    print(f"[E4:build] Built {arm['arm_id']} in {time.time()-t0:.1f}s ({restored_info})", flush=True)
    return dst_dir


def run_cmd(cmd: List[str], env: dict, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\nTAIL:\n{tail}")


def parse_en3(arm_eval_dir: Path) -> dict:
    # Parse GSM8K & IFEval from lm-eval results JSON
    res_jsons = sorted((arm_eval_dir / "core" / "results").rglob("results_*.json"))
    assert res_jsons, f"Missing core results json in {arm_eval_dir / 'core' / 'results'}"
    cd = json.loads(res_jsons[-1].read_text(encoding="utf-8"))["results"]
    gsm8k = round(100.0 * float(cd["sft_v1_gsm8k"]["exact_match,flexible-extract"]), 2)
    ifeval = round(100.0 * float(cd["sft_v1_ifeval"]["prompt_level_strict_acc,none"]), 2)

    # Parse HumanEval+ from execution/scores.json
    scores_path = arm_eval_dir / "humaneval" / "execution" / "scores.json"
    assert scores_path.exists(), f"Missing {scores_path}"
    he_obj = json.loads(scores_path.read_text(encoding="utf-8"))
    v = float(he_obj["plus_pass_at_1"])
    he_val = round(v * 100.0 if v <= 1.0 else v, 2)

    en3 = round((gsm8k + ifeval + he_val) / 3.0, 2)
    parsed = {
        "gsm8k": gsm8k,
        "ifeval": ifeval,
        "humaneval_plus": he_val,
        "en3": en3,
    }
    (arm_eval_dir / "parsed_en3.json").write_text(json.dumps(parsed, indent=2))
    return parsed


def eval_arm(arm: dict, gpu_uuid: str, keep_ckpt: bool = False) -> dict:
    aid = arm["arm_id"]
    arm_eval_dir = OUT_ROOT / "eval" / aid
    v2_summary_path = OUT_ROOT / "v2_mc" / "runs" / aid / "summary.json"
    en3_parsed_path = arm_eval_dir / "parsed_en3.json"

    if v2_summary_path.exists() and en3_parsed_path.exists():
        v2d = json.loads(v2_summary_path.read_text(encoding="utf-8"))
        if set(["belebele:sw", "sib:sw", "gmmlu:sw"]).issubset(v2d.get("results", {}).keys()):
            print(f"[E4] SKIP {aid} (V2 MC and EN3 already complete)", flush=True)
            return {"v2": v2d, "en3": json.loads(en3_parsed_path.read_text(encoding="utf-8"))}

    ckpt_dir = build_rolled_back_checkpoint(arm, TMP_CKPT_ROOT / aid)
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    env["AYA_EXPECTED_GPU_UUID"] = gpu_uuid

    # 1. V2 Multiple-Choice (belebele:sw, sib:sw, gmmlu:sw — NO XNLI per E4 spec)
    v2_done = False
    if v2_summary_path.exists():
        v2d_tmp = json.loads(v2_summary_path.read_text(encoding="utf-8"))
        if set(["belebele:sw", "sib:sw", "gmmlu:sw"]).issubset(v2d_tmp.get("results", {}).keys()):
            v2_done = True
            print(f"[E4] SKIP V2 MC ({aid}) — already complete", flush=True)
    if not v2_done:
        t1 = time.time()
        print(f"[E4] >>> V2 MC ({aid}) on {gpu_uuid} ...", flush=True)
        run_cmd(
            [
                TRAIN_PYTHON, EVAL_V2_PY,
                "--out-dir", str(OUT_ROOT / "v2_mc"),
                "--arm-id", aid,
                "--kind", "full",
                "--checkpoint", str(ckpt_dir),
                "--tasks", "belebele:sw,sib:sw,gmmlu:sw",
            ],
            env=env,
            log_path=arm_eval_dir / "v2_mc.log",
        )
        print(f"[E4] <<< V2 MC ({aid}) done in {time.time()-t1:.1f}s", flush=True)

    # 2. EN3 Core (GSM8K + IFEval via vLLM harness — exact env matching step2_eval_runner.py)
    core_done = arm_eval_dir / "core" / "DONE.json"
    if not core_done.exists():
        t2 = time.time()
        print(f"[E4] >>> EN3 Core GSM8K+IFEval ({aid}) on {gpu_uuid} ...", flush=True)
        (arm_eval_dir / "core" / "results").mkdir(parents=True, exist_ok=True)
        env_core = env.copy()
        env_core.update({
            "HF_HOME": "/data1/lixiaoyang/hf-cache-qwen3",
            "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "TOKENIZERS_PARALLELISM": "false",
            "NLTK_DATA": "/data1/lixiaoyang/datasets/qwen3-nltk-data-20261031",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "VLLM_USE_V1": "0",
            "SFT_VLLM_TRACE": str(arm_eval_dir / "core" / "completion-metadata.jsonl"),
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
                "--output_path", str(arm_eval_dir / "core" / "results"),
                "--log_samples",
                "--seed", "42",
            ],
            env=env_core,
            log_path=arm_eval_dir / "core" / "run.log",
        )
        core_done.write_text(json.dumps({"arm_id": aid, "elapsed_sec": round(time.time() - t2, 1)}))
        print(f"[E4] <<< EN3 Core ({aid}) done in {time.time()-t2:.1f}s", flush=True)

    # 3. EN3 HumanEval+
    he_done = arm_eval_dir / "humaneval" / "DONE.json"
    if not he_done.exists():
        t3 = time.time()
        print(f"[E4] >>> EN3 HumanEval+ ({aid}) on {gpu_uuid} ...", flush=True)
        gen_dir = arm_eval_dir / "humaneval" / "generation"
        exec_dir = arm_eval_dir / "humaneval" / "execution"
        if gen_dir.exists():
            shutil.rmtree(gen_dir)
        if exec_dir.exists():
            shutil.rmtree(exec_dir)
        gen_dir.parent.mkdir(parents=True, exist_ok=True)
        env_he = env.copy()
        env_he.update({
            "HF_HOME": "/data1/lixiaoyang/hf-cache-qwen3",
            "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "TOKENIZERS_PARALLELISM": "false",
            "NLTK_DATA": "/data1/lixiaoyang/datasets/qwen3-nltk-data-20261031",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "VLLM_USE_V1": "1",
        })
        # Let prior vLLM process fully release GPU memory before preflight check
        time.sleep(10)
        for attempt in range(3):
            if gen_dir.exists():
                shutil.rmtree(gen_dir)
            try:
                run_cmd(
                    [
                        VLLM_PYTHON, GEN_CODE_PY,
                        "--dataset", HE_DATASET,
                        "--model", str(ckpt_dir),
                        "--tokenizer", str(BASE_MODEL),
                        "--method", "full",
                        "--gpu-uuid", gpu_uuid,
                        "--output", str(gen_dir),
                        "--scope", "full",
                        "--batch-size", "8",
                        "--max-user-gpus", "8",
                    ],
                    env=env_he,
                    log_path=arm_eval_dir / "humaneval" / "gen.log",
                )
                break
            except RuntimeError as exc:
                if "preflight" in str(exc) and attempt < 2:
                    print(f"[E4] Preflight transient reject on {aid} (attempt {attempt+1}/3), waiting 20s ...", flush=True)
                    time.sleep(20)
                    continue
                raise
        run_cmd(
            [
                TRAIN_PYTHON, EXEC_CODE_PY,
                "--generation", str(gen_dir),
                "--output", str(exec_dir),
                "--dataset", "humaneval",
            ],
            env=env_he,
            log_path=arm_eval_dir / "humaneval" / "score.log",
        )
        he_done.write_text(json.dumps({"arm_id": aid, "elapsed_sec": round(time.time() - t3, 1)}))
        print(f"[E4] <<< EN3 HumanEval+ ({aid}) done in {time.time()-t3:.1f}s", flush=True)

    parsed_en3 = parse_en3(arm_eval_dir)
    v2d = json.loads(v2_summary_path.read_text(encoding="utf-8"))
    print(
        f"[E4] LOCKED {aid} | Bel={v2d['results']['belebele:sw']['acc']:.2f} "
        f"GMMLU={v2d['results']['gmmlu:sw']['acc']:.2f} SIB={v2d['results']['sib:sw']['acc']:.2f} | "
        f"EN3={parsed_en3['en3']:.2f} (GSM={parsed_en3['gsm8k']:.2f} IF={parsed_en3['ifeval']:.2f} HE+={parsed_en3['humaneval_plus']:.2f})",
        flush=True,
    )

    if not keep_ckpt and ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
        print(f"[E4] Cleaned temporary merged ckpt {ckpt_dir}", flush=True)

    return {"v2": v2d, "en3": parsed_en3}


def compile_report() -> None:
    """Compiles final E4 summary JSON and report MD once all 6 rolled-back arms finish."""
    base_v2 = json.loads((TIER1_RUNS / "qwen3_4b_base" / "summary.json").read_text(encoding="utf-8"))["results"]
    base_row = {
        "belebele": base_v2["belebele:sw"]["acc"],
        "gmmlu": base_v2["gmmlu:sw"]["acc"],
        "sib": base_v2["sib:sw"]["acc"],
        "gsm8k": 84.08,
        "ifeval": 79.11,
        "humaneval_plus": 76.22,
        "en3": 79.80,
    }
    orig_refs = {
        "FFT": ("sw_fft", {"gsm8k": 77.41, "ifeval": 71.35, "humaneval_plus": 65.24, "en3": 71.33}),
        "LoRA-All36": ("baseline_lora_r64_all36", {"gsm8k": 78.62, "ifeval": 70.79, "humaneval_plus": 64.02, "en3": 71.14}),
        "MoFO": ("sw_mofo", {"gsm8k": 78.39, "ifeval": 70.43, "humaneval_plus": 62.80, "en3": 70.54}),
    }
    # Check exact locked MoFO EN3 from legacy Suite A json (generation tasks unchanged per EVAL_RULES.md)
    if LEGACY_SUITE_A.exists():
        sa = json.loads(LEGACY_SUITE_A.read_text(encoding="utf-8"))
        for fam, (aid, fallback) in list(orig_refs.items()):
            for k in (aid, fam.lower(), "mofo" if fam == "MoFO" else aid):
                if k in sa and isinstance(sa[k], dict) and "en3" in sa[k]:
                    fallback.update({
                        "gsm8k": sa[k].get("gsm8k", fallback["gsm8k"]),
                        "ifeval": sa[k].get("ifeval", fallback["ifeval"]),
                        "humaneval_plus": sa[k].get("humaneval_plus", fallback["humaneval_plus"]),
                        "en3": sa[k].get("en3", fallback["en3"]),
                    })

    rows = []
    for fam in ("FFT", "LoRA-All36", "MoFO"):
        orig_aid, orig_en3 = orig_refs[fam]
        ov2 = json.loads((TIER1_RUNS / orig_aid / "summary.json").read_text(encoding="utf-8"))["results"]
        orig_bel = ov2["belebele:sw"]["acc"]
        orig_gm = ov2["gmmlu:sw"]["acc"]
        orig_sib = ov2["sib:sw"]["acc"]
        orig_avg2 = round((orig_bel + orig_gm) / 2.0, 2)
        base_avg2 = round((base_row["belebele"] + base_row["gmmlu"]) / 2.0, 2)
        orig_gain_avg2 = orig_avg2 - base_avg2
        orig_gain_bel = orig_bel - base_row["belebele"]
        orig_gain_gm = orig_gm - base_row["gmmlu"]
        orig_gain_sib = orig_sib - base_row["sib"]

        orig_en3_drop = base_row["en3"] - orig_en3["en3"]
        rows.append({
            "family": fam, "variant": "original", "arm_id": orig_aid,
            "belebele": orig_bel, "gmmlu": orig_gm, "sib": orig_sib, "bel_gmmlu_mean": orig_avg2,
            "delta_bel": round(orig_gain_bel, 2), "delta_gmmlu": round(orig_gain_gm, 2),
            "delta_sib": round(orig_gain_sib, 2), "delta_bel_gmmlu": round(orig_gain_avg2, 2),
            "retained_bel_pct": 100.0, "retained_gmmlu_pct": 100.0, "retained_sib_pct": 100.0,
            "retained_bel_gmmlu_pct": 100.0,
            **orig_en3, "delta_en3": round(orig_en3["en3"] - base_row["en3"], 2),
            "en3_recovery_pct": 0.0,
        })

        for arm in [a for a in E4_ARMS if a["family"] == fam]:
            aid = arm["arm_id"]
            v2p = OUT_ROOT / "v2_mc" / "runs" / aid / "summary.json"
            enp = OUT_ROOT / "eval" / aid / "parsed_en3.json"
            if not (v2p.exists() and enp.exists()):
                print(f"[E4:compile] Pending {aid} — skipping final report generation.")
                return
            v2d = json.loads(v2p.read_text(encoding="utf-8"))
            assert v2d.get("protocol_version") == "v2" and int(v2d.get("total_n_clipped", -1)) == 0
            en3d = json.loads(enp.read_text(encoding="utf-8"))
            bel = v2d["results"]["belebele:sw"]["acc"]
            gm = v2d["results"]["gmmlu:sw"]["acc"]
            sib = v2d["results"]["sib:sw"]["acc"]
            avg2 = round((bel + gm) / 2.0, 2)
            en3_rec = round(100.0 * (en3d["en3"] - orig_en3["en3"]) / orig_en3_drop, 1) if abs(orig_en3_drop) > 1e-6 else None
            rows.append({
                "family": fam, "variant": arm["variant"], "arm_id": aid,
                "belebele": bel, "gmmlu": gm, "sib": sib, "bel_gmmlu_mean": avg2,
                "delta_bel": round(bel - base_row["belebele"], 2),
                "delta_gmmlu": round(gm - base_row["gmmlu"], 2),
                "delta_sib": round(sib - base_row["sib"], 2),
                "delta_bel_gmmlu": round(avg2 - base_avg2, 2),
                "retained_bel_pct": round(100.0 * (bel - base_row["belebele"]) / orig_gain_bel, 1) if abs(orig_gain_bel) > 1e-6 else None,
                "retained_gmmlu_pct": round(100.0 * (gm - base_row["gmmlu"]) / orig_gain_gm, 1) if abs(orig_gain_gm) > 1e-6 else None,
                "retained_sib_pct": round(100.0 * (sib - base_row["sib"]) / orig_gain_sib, 1) if abs(orig_gain_sib) > 1e-6 else None,
                "retained_bel_gmmlu_pct": round(100.0 * (avg2 - base_avg2) / orig_gain_avg2, 1) if abs(orig_gain_avg2) > 1e-6 else None,
                **en3d, "delta_en3": round(en3d["en3"] - base_row["en3"], 2),
                "en3_recovery_pct": en3_rec,
            })

    summary = {
        "task_id": "E4-rollback-v2",
        "protocol_version": "v2",
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
        "usage_scope": "Chapter 4 mechanism analysis only (NOT a method baseline)",
        "mid_rollback_blocks": MID_BLOCKS,
        "outer_rollback_blocks": OUTER_BLOCKS,
        "base_scores": base_row,
        "rows": rows,
    }
    out_json = OUT_ROOT / "e4_rollback_v2_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# E4 报告：中层回滚（B12–23）与外层回滚（B0–11, B24–35）V2 目标语言与 EN3 评测",
        "",
        f"- **日期**：{summary['date']}",
        "- **用途定位**：仅用于第 4 章双重分离机制分析，不作为方法基线。",
        "- **评测口径**：选择题严格按 `EVAL_RULES.md`（V2、`max_length=8192`、`clip=0`、`bs=1`、`bf16`；Belebele-SW `n=900 shift=0`、G-MMLU-SW `n=14,042`、SIB-SW `n=204 A–G`）；生成题 EN3 按锁定协议（chat template、`enable_thinking=False`、贪心）。",
        "- **汇总 JSON**：`results/rev1203_e4_rollback/e4_rollback_v2_summary.json`",
        "- **与 EVAL_RULES.md 的偏差**：无（XNLI 未测，按任务文档要求仅测 Belebele/G-MMLU/SIB + EN3）。",
        "",
        "## 完整结果表",
        "",
        "| 模型 / 条件 | Belebele-SW (Δ) | G-MMLU-SW (Δ) | SIB-SW (Δ) | **目标提升保留率 (Bel / GML / Bel+GML / SIB)** | GSM8K | IFEval | HE+ | **EN3 (Δ)** | **EN3 恢复比例** |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|",
        f"| **Qwen3-4B Base** | {base_row['belebele']:.2f} (+0.00) | {base_row['gmmlu']:.2f} (+0.00) | {base_row['sib']:.2f} (+0.00) | — | {base_row['gsm8k']:.2f} | {base_row['ifeval']:.2f} | {base_row['humaneval_plus']:.2f} | **{base_row['en3']:.2f}** (+0.00) | — |",
    ]
    for r in rows:
        md.append(
            f"| `{r['family']}` / `{r['variant']}` | {r['belebele']:.2f} ({r['delta_bel']:+.2f}) | "
            f"{r['gmmlu']:.2f} ({r['delta_gmmlu']:+.2f}) | {r['sib']:.2f} ({r['delta_sib']:+.2f}) | "
            f"**{r['retained_bel_pct']:.1f}% / {r['retained_gmmlu_pct']:.1f}% / {r['retained_bel_gmmlu_pct']:.1f}% / {r['retained_sib_pct']:.1f}%** | "
            f"{r['gsm8k']:.2f} | {r['ifeval']:.2f} | {r['humaneval_plus']:.2f} | **{r['en3']:.2f} ({r['delta_en3']:+.2f})** | **{r['en3_recovery_pct']:.1f}%** |"
        )
    out_md = PROJECT_ROOT / "docs" / "E4_ROLLBACK_V2_REPORT.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[E4:compile] Wrote {out_json} and {out_md}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-uuid", required=True)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--arms", type=str, default="")
    ap.add_argument("--compile-only", action="store_true")
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    if args.compile_only:
        compile_report()
        return

    if args.arms:
        want = set(args.arms.split(","))
        selected = [a for a in E4_ARMS if a["arm_id"] in want]
    else:
        selected = [a for i, a in enumerate(E4_ARMS) if i % args.num_shards == args.shard_idx]

    print(f"[E4] Running {len(selected)} arms on {args.gpu_uuid}: {[a['arm_id'] for a in selected]}", flush=True)
    for arm in selected:
        eval_arm(arm, gpu_uuid=args.gpu_uuid)
    compile_report()


if __name__ == "__main__":
    main()
