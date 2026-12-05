#!/usr/bin/env python3
"""
Rev1204 Item 6: Rerun Full-Parameter Continual Learning Methods at Selected LR (1e-5).

Order (per author decision 2026-12-05 00:50):
  1. ns_fft_v1_lr1e5       (NS-FFT V1)
  2. ewc_fft_lr1e5         (EWC FFT)
  3. mofo_fft_lr1e5        (MoFO)
  4. pd_geoba_full_lr1e5   (PD-GeoBA-Full)
  [Self-Replay and LwF are HELD pending author review of docs/SELF_REPLAY_DATA_AUDIT.md]

For each method:
  - Trains 500 steps at peak lr=1e-5 with FP32-master CPU AdamW, saving checkpoints at steps 100,200,300,400,500.
  - Evaluates all 5 checkpoints on the locked Dev protocol (docs/FFT_DEV_PROTOCOL.md).
  - Selects the winning checkpoint strictly by target-language dev
    (max SIB-200 SW dev accuracy, tie-break min SW held-out SFT loss; zero EN/test leakage).
  - Evaluates the selected checkpoint on full V2 MC (Belebele, G-MMLU 14k, SIB, XNLI 3-cyclic, clip=0)
    + locked Gen (TyDiQA-GoldP SW, GSM8K, IFEval, HumanEval+ -> EN3).
  - Atomically updates results/rev1204_lr1e5_methods/lr1e5_methods_table.json and docs/LR1E5_FULL_PARAM_METHODS_REPORT.md.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
BASE_MODEL = Path("/data0/users/lixiaoyang/models/Qwen3-4B")
CKPT_ROOT = Path("/data1/lixiaoyang/checkpoints/rev1204_lr1e5_methods")
OUT_ROOT = ROOT / "results" / "rev1204_lr1e5_methods"
REPORT_MD = ROOT / "docs" / "LR1E5_FULL_PARAM_METHODS_REPORT.md"

TRAIN_PYTHON = "/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python"
VLLM_PYTHON = "/data1/lixiaoyang/envs/qwen3-eval-vllm-20261101/bin/python"
EVAL_V2_PY = str(ROOT / "scripts" / "eval_unified_v2.py")
SWEEP_EVAL_PY = str(ROOT / "scripts" / "rev1204_fft_lr_sweep_eval.py")
HARNESS_PY = "/data0/users/lixiaoyang/10.31/multilingual-research/scripts/sft_v1/harness.py"
EVAL_TASKS_DIR = "/data0/users/lixiaoyang/10.31/multilingual-research/configs/sft_v1/eval_tasks"
TYDIQA_TASKS_DIR = "/data0/users/lixiaoyang/reproductions/multilingual_transfer_eval8k/tydiqa"
GEN_CODE_PY = "/data0/users/lixiaoyang/10.31/multilingual-research/scripts/representation_benchmarks_20261109/generate_code.py"
EXEC_CODE_PY = "/data0/users/lixiaoyang/Documents/Codex/2026-11-10/new-chat/work/benchmark-expansion-20261113/execute_code.py"
HE_DATASET = "/data0/users/lixiaoyang/Documents/Codex/2026-11-10/new-chat/work/benchmark-expansion-20261113/code-assets-v1/humaneval_plus_v2"

SAVE_STEPS = [100, 200, 300, 400, 500]
SAVE_STEPS_STR = "100,200,300,400,500"


def build_specs() -> List[dict]:
    return [
        {
            "arm_id": "ns_fft_v1_lr1e5",
            "label": "NS-FFT V1 (`1e-5`)",
            "train_cmd": lambda out_dir: [
                TRAIN_PYTHON, str(ROOT / "scripts" / "step9c_train_nullspace.py"),
                "--arm-name", "ns_fft_v1_lr1e5",
                "--mode", "direct",
                "--ns-mode", "o32_whitened",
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
            "arm_id": "ewc_fft_lr1e5",
            "label": "EWC FFT (`1e-5`)",
            "train_cmd": lambda out_dir: [
                TRAIN_PYTHON, str(ROOT / "scripts" / "step10_train_clean_baselines.py"),
                "--arm-name", "ewc_fft_lr1e5",
                "--mode", "direct",
                "--method", "ewc",
                "--ewc-weight", "2.0",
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
            "arm_id": "mofo_fft_lr1e5",
            "label": "MoFO (`1e-5`)",
            "train_cmd": lambda out_dir: [
                TRAIN_PYTHON, str(ROOT / "scripts" / "train_mofo_fp32m.py"),
                "--arm-name", "mofo_fft_lr1e5",
                "--out-dir", str(out_dir),
                "--total-steps", "500",
                "--warmup-steps", "25",
                "--lr", "1e-5",
                "--weight-decay", "0.01",
                "--seed", "42",
                "--save-steps", SAVE_STEPS_STR,
                "--num-threads", "16",
            ],
        },
        {
            "arm_id": "pd_geoba_full_lr1e5",
            "label": "PD-GeoBA-Full (`1e-5`)",
            "train_cmd": lambda out_dir: [
                TRAIN_PYTHON, str(ROOT / "scripts" / "step2v1_train_geoba.py"),
                "--arm-name", "pd_geoba_full_lr1e5",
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
                "--lr", "1e-5",
                "--weight-decay", "0.01",
                "--seed", "42",
                "--save-steps", SAVE_STEPS_STR,
                "--out-dir", str(out_dir),
            ],
        },
    ]


def run_cmd(cmd: List[str], env: dict, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
        raise RuntimeError(f"Failed rc={proc.returncode}: {' '.join(cmd)}\nTAIL:\n{tail}")


def run_arm(spec: dict, gpu_uuid: str) -> None:
    arm_id = spec["arm_id"]
    out_dir = CKPT_ROOT / arm_id
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    env["AYA_EXPECTED_GPU_UUID"] = gpu_uuid

    # 1. Train 500 steps (saving step_100..500)
    if not (out_dir / "DONE.json").exists():
        print(f"[LR1e5] >>> Training {arm_id} on {gpu_uuid}", flush=True)
        run_cmd(spec["train_cmd"](out_dir), env=env, log_path=OUT_ROOT / "logs" / f"{arm_id}_train.log")

    # 2. Dev eval on all 5 checkpoints
    dev_by_step: Dict[int, dict] = {}
    for st in SAVE_STEPS:
        ckpt_dir = out_dir / f"step_{st}"
        dev_json = OUT_ROOT / "dev" / f"{arm_id}_s{st}.json"
        if not dev_json.exists():
            print(f"[LR1e5] >>> Dev eval {arm_id} step_{st}", flush=True)
            run_cmd(
                [TRAIN_PYTHON, SWEEP_EVAL_PY, "--worker-dev-ckpt", str(ckpt_dir), "--worker-dev-out", str(dev_json)],
                env=env, log_path=OUT_ROOT / "logs" / f"{arm_id}_s{st}_dev.log",
            )
        dev_by_step[st] = json.loads(dev_json.read_text(encoding="utf-8"))

    # 3. Select winning step strictly by target-language dev rule
    sel_step = sorted(
        SAVE_STEPS,
        key=lambda s: (-int(dev_by_step[s]["sib_dev_correct"]), float(dev_by_step[s]["sw_heldout_loss"])),
    )[0]
    sel_arm_id = f"{arm_id}_s{sel_step}"
    sel_ckpt = out_dir / f"step_{sel_step}"
    (OUT_ROOT / "dev" / f"{arm_id}_selection.json").write_text(
        json.dumps(
            {
                "arm_id": arm_id,
                "selected_step": sel_step,
                "selected_arm_id": sel_arm_id,
                "dev_all_steps": {str(k): v for k, v in dev_by_step.items()},
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(
        f"[LR1e5] Selected {sel_arm_id}: SIB-dev={dev_by_step[sel_step]['sib_dev_acc']:.2f}% "
        f"({dev_by_step[sel_step]['sib_dev_correct']}/99), SW-loss={dev_by_step[sel_step]['sw_heldout_loss']:.4f}",
        flush=True,
    )

    # 4. Full V2 MC + Locked Gen on selected checkpoint
    v2_sum = OUT_ROOT / "v2_mc" / "runs" / sel_arm_id / "summary.json"
    if not v2_sum.exists():
        print(f"[LR1e5] >>> V2 MC {sel_arm_id}", flush=True)
        run_cmd(
            [
                TRAIN_PYTHON, EVAL_V2_PY,
                "--out-dir", str(OUT_ROOT / "v2_mc"),
                "--arm-id", sel_arm_id,
                "--kind", "full",
                "--checkpoint", str(sel_ckpt),
                "--tasks", "belebele:sw,gmmlu:sw,sib:sw,xnli:sw",
                "--cyclic-tasks", "xnli",
            ],
            env=env, log_path=OUT_ROOT / "logs" / f"{sel_arm_id}_v2_mc.log",
        )

    gen_dir = OUT_ROOT / "gen_eval" / sel_arm_id
    parsed_p = gen_dir / "parsed_gen.json"
    if not parsed_p.exists():
        if not (gen_dir / "core" / "DONE.json").exists():
            print(f"[LR1e5] >>> Core GSM8K+IFEval {sel_arm_id}", flush=True)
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
                    f"pretrained={sel_ckpt},tokenizer={BASE_MODEL},dtype=bfloat16,max_model_len=8192,"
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
            (gen_dir / "core" / "DONE.json").write_text(json.dumps({"arm_id": sel_arm_id}))

        if not (gen_dir / "humaneval" / "DONE.json").exists():
            print(f"[LR1e5] >>> HumanEval+ {sel_arm_id}", flush=True)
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
                                "--model", str(sel_ckpt), "--tokenizer", str(BASE_MODEL),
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
            (gen_dir / "humaneval" / "DONE.json").write_text(json.dumps({"arm_id": sel_arm_id}))

        if not (gen_dir / "tydiqa" / "DONE.json").exists():
            print(f"[LR1e5] >>> TyDiQA {sel_arm_id}", flush=True)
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
                    "--model_args", f"pretrained={sel_ckpt},tokenizer={BASE_MODEL},dtype=bfloat16,enable_thinking=False,max_batch_size=4",
                    "--tasks", "transfer_goldp_sw", "--include_path", TYDIQA_TASKS_DIR,
                    "--num_fewshot", "0", "--apply_chat_template", "--batch_size", "4",
                    "--device", "cuda:0", "--output_path", str(gen_dir / "tydiqa" / "results"),
                    "--log_samples", "--seed", "42",
                ],
                env=env_t, log_path=gen_dir / "tydiqa" / "run.log",
            )
            (gen_dir / "tydiqa" / "DONE.json").write_text(json.dumps({"arm_id": sel_arm_id}))

        cd = json.loads(sorted((gen_dir / "core" / "results").rglob("results_*.json"))[-1].read_text())["results"]
        gsm = round(100.0 * float(cd["sft_v1_gsm8k"]["exact_match,flexible-extract"]), 2)
        ife = round(100.0 * float(cd["sft_v1_ifeval"]["prompt_level_strict_acc,none"]), 2)
        he_r = float(json.loads((gen_dir / "humaneval" / "execution" / "scores.json").read_text())["plus_pass_at_1"])
        he = round(he_r * 100.0 if he_r <= 1.0 else he_r, 2)
        td = json.loads(sorted((gen_dir / "tydiqa" / "results").rglob("results_*.json"))[-1].read_text())["results"]
        tydi_r = float(td["transfer_goldp_sw"]["f1,none"])
        tydi = round(tydi_r * 100.0 if tydi_r <= 1.5 else tydi_r, 2)
        parsed = {"tydi": tydi, "gsm": gsm, "ife": ife, "he": he, "en3": round((gsm + ife + he) / 3.0, 2)}
        parsed_p.write_text(json.dumps(parsed, indent=2), encoding="utf-8")
        print(f"[LR1e5] Parsed {sel_arm_id}: {parsed}", flush=True)

    aggregate_table()


def aggregate_table() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    specs = build_specs()
    rows = []

    # Include M1-FFT if completed
    m1_p = ROOT / "results" / "rev1204_m1_fft" / "m1_fft_lr1e5_summary.json"
    m1_rec = json.loads(m1_p.read_text()) if m1_p.exists() else None

    for sp in specs:
        arm_id = sp["arm_id"]
        sel_p = OUT_ROOT / "dev" / f"{arm_id}_selection.json"
        rec = {"arm_id": arm_id, "label": sp["label"], "status": "PENDING"}
        if sel_p.exists():
            sd = json.loads(sel_p.read_text())
            sel_step = sd["selected_step"]
            sel_arm = sd["selected_arm_id"]
            rec["selected_step"] = sel_step
            rec["dev_all_steps"] = sd["dev_all_steps"]
            rec["dev_selected"] = sd["dev_all_steps"][str(sel_step)]
            v2_p = OUT_ROOT / "v2_mc" / "runs" / sel_arm / "summary.json"
            gen_p = OUT_ROOT / "gen_eval" / sel_arm / "parsed_gen.json"
            if v2_p.exists():
                vd = json.loads(v2_p.read_text())
                res, cyc = vd.get("results", {}), vd.get("cyclic", {})
                rec["mc"] = {
                    "belebele": round(float(res["belebele:sw"]["acc"]), 2) if "belebele:sw" in res else None,
                    "gmmlu": round(float(res["gmmlu:sw"]["acc"]), 2) if "gmmlu:sw" in res else None,
                    "sib": round(float(res["sib:sw"]["acc"]), 2) if "sib:sw" in res else None,
                    "xnli": round(float(cyc["xnli:sw"]["mean_acc"]), 2) if "xnli:sw" in cyc else None,
                    "n_clipped": sum(int(v.get("n_clipped", 0)) for v in res.values()),
                }
            if gen_p.exists():
                rec["gen"] = json.loads(gen_p.read_text())
            if "mc" in rec and all(isinstance(rec["mc"].get(k), (int, float)) for k in ("belebele", "gmmlu", "sib", "xnli")) and "gen" in rec:
                rec["status"] = "DONE"
        rows.append(rec)

    payload = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
        "shared_lr": "1e-5",
        "m1_fft": m1_rec,
        "methods": rows,
        "held_pending_author_decision": ["self_replay_fft_lr1e5", "lwf_kl_fft_lr1e5"],
    }
    pid = os.getpid()
    tmp_j = OUT_ROOT / f"lr1e5_methods_table.json.tmp.{pid}"
    tmp_j.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_j, OUT_ROOT / "lr1e5_methods_table.json")

    def f(v, fmt=".2f"):
        return format(v, fmt) if isinstance(v, (int, float)) else "TBD"

    md = [
        "# 全参方法在选定学习率 `lr=1e-5` 下的 5-Checkpoint 选点与 V2 评测总表",
        "",
        f"- 更新时间：{payload['updated_at']} | 数据真源：`results/rev1204_lr1e5_methods/lr1e5_methods_table.json`",
        "- 共用设置：全部方法共享 `lr=1e-5`（500 步 cosine，FP32-master CPU AdamW），每 100 步存 checkpoint，各自严格按 `docs/FFT_DEV_PROTOCOL.md`（仅目标语言 dev：`SIB-dev` 为主、`SW-loss` 并列裁决）独立选点后跑全套 V2 评测。",
        "- 注：`Self-Replay` 与 `LwF` 按作者指示暂缓启动，待审阅 `docs/SELF_REPLAY_DATA_AUDIT.md` 后决定。",
        "",
        "| 方法 | 选定步 | SIB-dev | SW-loss | Belebele | G-MMLU (14k) | SIB-test | XNLI (3cyc) | TyDiQA | GSM8K | IFEval | HE+ | **EN3** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        "| **Base (`Qwen3-4B`)** | 0 | 55.56 | 3.0746 | 44.67 | 32.19 | 66.18 | 36.84 | 20.87 | 84.08 | 79.11 | 76.22 | **79.80** |",
        "| **FFT (`sw_fft_lr1e5_s500`)** | 500 | 71.72 | 1.3764 | 63.56 | 39.01 | 77.45 | 52.26 | 38.55 | 79.15 | 71.16 | 67.68 | **72.66** |",
    ]
    if m1_rec:
        d = m1_rec["dev_all_steps"][str(m1_rec["selected_step"])]
        mc, g = m1_rec["mc"], m1_rec["gen"]
        md.append(
            f"| **M1-FFT 冻结 B12–23** | {m1_rec['selected_step']} | {f(d.get('sib_dev_acc'))} | {f(d.get('sw_heldout_loss'), '.4f')} | "
            f"{f(mc.get('belebele'))} | {f(mc.get('gmmlu'))} | {f(mc.get('sib'))} | {f(mc.get('xnli'))} | "
            f"{f(g.get('tydi'))} | {f(g.get('gsm'))} | {f(g.get('ife'))} | {f(g.get('he'))} | **{f(g.get('en3'))}** |"
        )
    for r in rows:
        d = r.get("dev_selected", {})
        mc = r.get("mc", {})
        g = r.get("gen", {})
        md.append(
            f"| {r['label']} | {r.get('selected_step', 'TBD')} | {f(d.get('sib_dev_acc'))} | {f(d.get('sw_heldout_loss'), '.4f')} | "
            f"{f(mc.get('belebele'))} | {f(mc.get('gmmlu'))} | {f(mc.get('sib'))} | {f(mc.get('xnli'))} | "
            f"{f(g.get('tydi'))} | {f(g.get('gsm'))} | {f(g.get('ife'))} | {f(g.get('he'))} | **{f(g.get('en3'))}** |"
        )
    tmp_m = REPORT_MD.parent / f"{REPORT_MD.name}.tmp.{pid}"
    tmp_m.write_text("\n".join(md) + "\n", encoding="utf-8")
    os.replace(tmp_m, REPORT_MD)
    print(f"[LR1e5] Updated {REPORT_MD}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-uuid", default=os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    ap.add_argument("--arms", required=True, help="Comma-separated: ns_fft_v1_lr1e5,ewc_fft_lr1e5,mofo_fft_lr1e5,pd_geoba_full_lr1e5")
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()
    if args.aggregate_only:
        aggregate_table()
        return
    assert args.gpu_uuid, "--gpu-uuid required"
    by_id = {s["arm_id"]: s for s in build_specs()}
    for aid in [x.strip() for x in args.arms.split(",") if x.strip()]:
        assert aid in by_id, f"Unknown arm {aid}"
        run_arm(by_id[aid], args.gpu_uuid)


if __name__ == "__main__":
    main()
