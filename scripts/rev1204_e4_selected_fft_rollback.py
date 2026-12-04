#!/usr/bin/env python3
"""
Rev1204 Item 2 (HIGHEST PRIORITY): E4 Core vs Outer Block Rollback on the Selected FP32-Master FFT Model.

Arms:
  1. core_b12_23:        Restore model.layers.{12..23}.* to Base Qwen3-4B (keep B0-11, B24-35, embed/norm/lm_head from FFT)
  2. outer_b0_11_24_35:  Restore model.layers.{0..11, 24..35}.* to Base Qwen3-4B (keep B12-23, embed/norm/lm_head from FFT)

Protocol (strict EVAL_RULES.md V2, clip=0):
  - MC: belebele:sw (900), gmmlu:sw (14,042), sib:sw (204)
  - EN3: GSM8K (1,319), IFEval (541), HumanEval+ (164)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Set

import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
BASE_MODEL = Path("/data0/users/lixiaoyang/models/Qwen3-4B")
CKPT_ROOT = Path("/data1/lixiaoyang/checkpoints/rev1204_e4_selected_fft")
OUT_ROOT = ROOT / "results" / "rev1204_e4_selected_fft"
REPORT_MD = ROOT / "docs" / "E4_SELECTED_FFT_ROLLBACK_REPORT.md"

TRAIN_PYTHON = "/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python"
VLLM_PYTHON = "/data1/lixiaoyang/envs/qwen3-eval-vllm-20261101/bin/python"
EVAL_V2_PY = str(ROOT / "scripts" / "eval_unified_v2.py")
HARNESS_PY = "/data0/users/lixiaoyang/10.31/multilingual-research/scripts/sft_v1/harness.py"
EVAL_TASKS_DIR = "/data0/users/lixiaoyang/10.31/multilingual-research/configs/sft_v1/eval_tasks"
GEN_CODE_PY = "/data0/users/lixiaoyang/10.31/multilingual-research/scripts/representation_benchmarks_20261109/generate_code.py"
EXEC_CODE_PY = "/data0/users/lixiaoyang/Documents/Codex/2026-11-10/new-chat/work/benchmark-expansion-20261113/execute_code.py"
HE_DATASET = "/data0/users/lixiaoyang/Documents/Codex/2026-11-10/new-chat/work/benchmark-expansion-20261113/code-assets-v1/humaneval_plus_v2"

LAYER_RE = re.compile(r"model\.layers\.(\d+)\.")

ARM_ROLLBACK_BLOCKS: Dict[str, List[int]] = {
    "core_b12_23": list(range(12, 24)),
    "outer_b0_11_24_35": list(range(0, 12)) + list(range(24, 36)),
}


def materialize_rollback_ckpt(fft_ckpt: Path, arm_key: str, out_dir: Path) -> dict:
    done_p = out_dir / "ROLLBACK_DONE.json"
    if done_p.exists():
        return json.loads(done_p.read_text(encoding="utf-8"))

    t0 = time.monotonic()
    rb_blocks: Set[int] = set(ARM_ROLLBACK_BLOCKS[arm_key])
    print(f"[E4] Materializing {arm_key} (CPU-only, rollback blocks={sorted(rb_blocks)}) -> {out_dir}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(str(fft_ckpt), dtype=torch.bfloat16, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(str(BASE_MODEL), local_files_only=True)

    idx_file = BASE_MODEL / "model.safetensors.index.json"
    wmap = json.loads(idx_file.read_text())["weight_map"]
    shards: Dict[Path, List[str]] = {}
    for k, sf in wmap.items():
        shards.setdefault(BASE_MODEL / sf, []).append(k)

    pmap = dict(model.named_parameters())
    rb_tensors = 0
    rb_params = 0
    kept_params = 0
    rb_diff_after = 0

    with torch.no_grad():
        for sf, keys in shards.items():
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                for k in keys:
                    if k not in pmap:
                        continue
                    m = LAYER_RE.search(k)
                    if m and int(m.group(1)) in rb_blocks:
                        ref = f.get_tensor(k).to(dtype=pmap[k].dtype)
                        pmap[k].copy_(ref)
                        rb_tensors += 1
                        rb_params += pmap[k].numel()
                        rb_diff_after += int((pmap[k] != ref).sum().item())
                    else:
                        kept_params += pmap[k].numel()

    assert rb_diff_after == 0, f"Rollback verification failed: {rb_diff_after} scalars differ from Base"
    assert rb_tensors > 0, "Zero tensors rolled back!"

    out_dir.mkdir(parents=True, exist_ok=True)
    model.config.use_cache = True
    model.save_pretrained(str(out_dir), safe_serialization=True)
    tok.save_pretrained(str(out_dir))
    gen_cfg = BASE_MODEL / "generation_config.json"
    if gen_cfg.exists():
        shutil.copy2(gen_cfg, out_dir / "generation_config.json")

    meta = {
        "arm_key": arm_key,
        "fft_ckpt": str(fft_ckpt),
        "base_model": str(BASE_MODEL),
        "rollback_blocks": sorted(rb_blocks),
        "rollback_tensors": rb_tensors,
        "rollback_params": rb_params,
        "kept_params": kept_params,
        "rollback_diff_vs_base_scalars": rb_diff_after,
        "bitwise_zero_pass": rb_diff_after == 0,
        "wall_sec": round(time.monotonic() - t0, 1),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
    }
    done_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    del model
    print(f"[E4] Saved {arm_key} ({rb_params:,} rolled back, diff=0 PASS) in {meta['wall_sec']}s", flush=True)
    return meta


def run_cmd(cmd: List[str], env: dict, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
        raise RuntimeError(f"Failed rc={proc.returncode}: {' '.join(cmd)}\nTAIL:\n{tail}")


def eval_arm(fft_arm_id: str, fft_ckpt: Path, arm_key: str, gpu_uuid: str) -> None:
    arm_id = f"e4_{fft_arm_id}_{arm_key}"
    ckpt_dir = CKPT_ROOT / arm_id
    materialize_rollback_ckpt(fft_ckpt, arm_key, ckpt_dir)

    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    env["AYA_EXPECTED_GPU_UUID"] = gpu_uuid

    # 1. V2 MC: Belebele-SW (900), G-MMLU-SW (14,042), SIB-SW (204)
    v2_sum = OUT_ROOT / "v2_mc" / "runs" / arm_id / "summary.json"
    if not v2_sum.exists():
        print(f"[E4] >>> V2 MC {arm_id} (belebele, gmmlu, sib) on {gpu_uuid}", flush=True)
        run_cmd(
            [
                TRAIN_PYTHON, EVAL_V2_PY,
                "--out-dir", str(OUT_ROOT / "v2_mc"),
                "--arm-id", arm_id,
                "--kind", "full",
                "--checkpoint", str(ckpt_dir),
                "--tasks", "belebele:sw,gmmlu:sw,sib:sw",
            ],
            env=env, log_path=OUT_ROOT / "logs" / f"{arm_id}_v2_mc.log",
        )

    # 2. EN3: GSM8K + IFEval + HumanEval+
    gen_dir = OUT_ROOT / "gen_eval" / arm_id
    parsed_p = gen_dir / "parsed_en3.json"
    if not parsed_p.exists():
        if not (gen_dir / "core" / "DONE.json").exists():
            print(f"[E4] >>> Core GSM8K+IFEval {arm_id}", flush=True)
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
            (gen_dir / "core" / "DONE.json").write_text(json.dumps({"arm_id": arm_id}))

        if not (gen_dir / "humaneval" / "DONE.json").exists():
            print(f"[E4] >>> HumanEval+ {arm_id}", flush=True)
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
                        time.sleep(20)
            if he_exec.exists():
                shutil.rmtree(he_exec)
            run_cmd(
                [TRAIN_PYTHON, EXEC_CODE_PY, "--generation", str(he_gen), "--output", str(he_exec), "--dataset", "humaneval"],
                env=env_he, log_path=gen_dir / "humaneval" / "score.log",
            )
            (gen_dir / "humaneval" / "DONE.json").write_text(json.dumps({"arm_id": arm_id}))

        cd = json.loads(sorted((gen_dir / "core" / "results").rglob("results_*.json"))[-1].read_text())["results"]
        gsm = round(100.0 * float(cd["sft_v1_gsm8k"]["exact_match,flexible-extract"]), 2)
        ife = round(100.0 * float(cd["sft_v1_ifeval"]["prompt_level_strict_acc,none"]), 2)
        he_r = float(json.loads((gen_dir / "humaneval" / "execution" / "scores.json").read_text())["plus_pass_at_1"])
        he = round(he_r * 100.0 if he_r <= 1.0 else he_r, 2)
        parsed = {"gsm": gsm, "ife": ife, "he": he, "en3": round((gsm + ife + he) / 3.0, 2)}
        parsed_p.write_text(json.dumps(parsed, indent=2), encoding="utf-8")
        print(f"[E4] Parsed {arm_id}: {parsed}", flush=True)

    aggregate_report(fft_arm_id, fft_ckpt)


def aggregate_report(fft_arm_id: str, fft_ckpt: Path) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    # Load selected FFT reference from sweep summary
    sweep_p = ROOT / "results" / "rev1204_fft_lr_sweep" / "fft_lr_sweep_summary.json"
    fft_ref = {}
    if sweep_p.exists():
        for r in json.loads(sweep_p.read_text()).get("rows", []):
            if r["arm_id"] == fft_arm_id:
                fft_ref = r["test"]
                break

    arms_out = {}
    for arm_key in ("core_b12_23", "outer_b0_11_24_35"):
        arm_id = f"e4_{fft_arm_id}_{arm_key}"
        v2_p = OUT_ROOT / "v2_mc" / "runs" / arm_id / "summary.json"
        en_p = OUT_ROOT / "gen_eval" / arm_id / "parsed_en3.json"
        rb_p = CKPT_ROOT / arm_id / "ROLLBACK_DONE.json"
        rec = {"arm_id": arm_id, "arm_key": arm_key, "rollback_blocks": ARM_ROLLBACK_BLOCKS[arm_key]}
        if rb_p.exists():
            rec["rollback_meta"] = json.loads(rb_p.read_text())
        if v2_p.exists():
            vd = json.loads(v2_p.read_text())
            res = vd.get("results", {})
            rec["belebele"] = round(float(res["belebele:sw"]["acc"]), 2)
            rec["gmmlu"] = round(float(res["gmmlu:sw"]["acc"]), 2)
            rec["sib"] = round(float(res["sib:sw"]["acc"]), 2)
            rec["n_clipped"] = sum(int(v.get("n_clipped", 0)) for v in res.values())
        if en_p.exists():
            rec.update(json.loads(en_p.read_text()))
        arms_out[arm_key] = rec

    payload = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
        "selected_fft_arm_id": fft_arm_id,
        "selected_fft_ckpt": str(fft_ckpt),
        "base_ref": {"belebele": 44.67, "gmmlu": 32.19, "sib": 66.18, "gsm": 84.08, "ife": 79.11, "he": 76.22, "en3": 79.80},
        "selected_fft_ref": fft_ref,
        "rollback_arms": arms_out,
    }
    pid = os.getpid()
    tmp_j = OUT_ROOT / f"e4_selected_fft_rollback_summary.json.tmp.{pid}"
    tmp_j.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_j, OUT_ROOT / "e4_selected_fft_rollback_summary.json")

    def f(v):
        return f"{v:.2f}" if isinstance(v, (int, float)) else "TBD"

    def fd(a, b):
        return f"{a - b:+.2f}" if isinstance(a, (int, float)) and isinstance(b, (int, float)) else "TBD"

    b = payload["base_ref"]
    s = fft_ref
    c = arms_out["core_b12_23"]
    o = arms_out["outer_b0_11_24_35"]

    md = [
        f"# E4 核心层 vs 外层块回滚实验报告（选定 FP32-Master FFT：`{fft_arm_id}`）",
        "",
        f"- 更新时间：{payload['updated_at']} | 数据真源：`results/rev1204_e4_selected_fft/e4_selected_fft_rollback_summary.json`",
        f"- 基准 FFT checkpoint：`{fft_ckpt}`（由 Task 3 事前锁定目标语言 dev 规则选定）",
        "- 评测协议：`EVAL_RULES.md` V2（`eval_unified_v2.py`，`clip=0`，Belebele-SW 900 / G-MMLU-SW 14,042 / SIB-SW 204）+ 锁定 EN3（GSM8K 1,319 / IFEval 541 / HumanEval+ 164）。",
        "",
        "## 1. 回滚对照总表",
        "",
        "| 配置 | 回滚块 | Belebele-SW | G-MMLU-SW | SIB-SW | GSM8K | IFEval | HE+ | **EN3** | clip |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| **Base (`Qwen3-4B`)** | 全部 | {b['belebele']:.2f} | {b['gmmlu']:.2f} | {b['sib']:.2f} | {b['gsm']:.2f} | {b['ife']:.2f} | {b['he']:.2f} | **{b['en3']:.2f}** | 0 |",
        f"| **选定 FFT (`{fft_arm_id}`)** | 无 | {f(s.get('belebele'))} | {f(s.get('gmmlu'))} | {f(s.get('sib'))} | {f(s.get('gsm'))} | {f(s.get('ife'))} | {f(s.get('he'))} | **{f(s.get('en3'))}** | 0 |",
        f"| **核心回滚（Rollback B12–23）** | B12–23 (12层) | **{f(c.get('belebele'))}** | **{f(c.get('gmmlu'))}** | **{f(c.get('sib'))}** | {f(c.get('gsm'))} | {f(c.get('ife'))} | {f(c.get('he'))} | **{f(c.get('en3'))}** | {c.get('n_clipped', 'TBD')} |",
        f"| ↳ Δ (核心回滚 − 选定 FFT) | — | {fd(c.get('belebele'), s.get('belebele'))} | {fd(c.get('gmmlu'), s.get('gmmlu'))} | {fd(c.get('sib'), s.get('sib'))} | {fd(c.get('gsm'), s.get('gsm'))} | {fd(c.get('ife'), s.get('ife'))} | {fd(c.get('he'), s.get('he'))} | **{fd(c.get('en3'), s.get('en3'))}** | — |",
        f"| **外层回滚（Rollback B0–11+B24–35）** | B0–11, B24–35 (24层) | **{f(o.get('belebele'))}** | **{f(o.get('gmmlu'))}** | **{f(o.get('sib'))}** | {f(o.get('gsm'))} | {f(o.get('ife'))} | {f(o.get('he'))} | **{f(o.get('en3'))}** | {o.get('n_clipped', 'TBD')} |",
        f"| ↳ Δ (外层回滚 − 选定 FFT) | — | {fd(o.get('belebele'), s.get('belebele'))} | {fd(o.get('gmmlu'), s.get('gmmlu'))} | {fd(o.get('sib'), s.get('sib'))} | {fd(o.get('gsm'), s.get('gsm'))} | {fd(o.get('ife'), s.get('ife'))} | {fd(o.get('he'), s.get('he'))} | **{fd(o.get('en3'), s.get('en3'))}** | — |",
    ]
    tmp_m = REPORT_MD.parent / f"{REPORT_MD.name}.tmp.{pid}"
    tmp_m.write_text("\n".join(md) + "\n", encoding="utf-8")
    os.replace(tmp_m, REPORT_MD)
    print(f"[E4] Updated {REPORT_MD}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fft-arm-id", required=True)
    ap.add_argument("--fft-ckpt", required=True)
    ap.add_argument("--arm", choices=["core_b12_23", "outer_b0_11_24_35", "both"], default="both")
    ap.add_argument("--gpu-uuid", default=os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()

    if args.aggregate_only:
        aggregate_report(args.fft_arm_id, Path(args.fft_ckpt))
        return
    assert args.gpu_uuid, "--gpu-uuid required"
    arms = ["core_b12_23", "outer_b0_11_24_35"] if args.arm == "both" else [args.arm]
    for ak in arms:
        eval_arm(args.fft_arm_id, Path(args.fft_ckpt), ak, args.gpu_uuid)


if __name__ == "__main__":
    main()
