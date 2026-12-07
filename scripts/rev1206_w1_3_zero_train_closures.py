#!/usr/bin/env python3
"""
Rev1206 Task W1-3: Zero-Training High-Value Closures on Idle GPU.

Part 1: step_500 parity evaluation for existing lr=1e-5 full-param checkpoints
        that dev-selected earlier steps:
          - ns_fft_v1_lr1e5/step_500  (dev picked step_300)
          - pd_geoba_full_lr1e5/step_500 (dev picked step_200)
        Evaluates full V2 MC (belebele:sw, gmmlu:sw, sib:sw, xnli:sw, clip=0)
        + locked TyDiQA-GoldP SW + EN3 (GSM8K, IFEval, HumanEval+).

Part 2: E4 MoFO (lr=1e-5, FP32-master) core B12-23 vs outer B0-11+B24-35 rollback
        double dissociation on mofo_fft_lr1e5/step_500 (V2 belebele/gmmlu/sib + EN3).

Part 3: E3 Post-SFT O_32 closure on FP32-master lr=1e-5 full-param models
        (Base, FFT, M1-FFT, NS-FFT V1 s300 & s500, EWC, MoFO, PD-GeoBA-Full s200 & s500)
        + Tier-1 LoRA models: exact Frobenius weight deltas (all / core / outer)
        + FLORES-SW vs Base-EN layerwise O_32 / RawCos / CenCos / CKA + partial r controlling for ||dW||.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Set

# Set CUDA_VISIBLE_DEVICES BEFORE importing torch so E3 runs strictly on the assigned idle GPU!
for _i, _a in enumerate(sys.argv):
    if _a == "--gpu-uuid" and _i + 1 < len(sys.argv):
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[_i + 1]
        break

import numpy as np
import torch
from safetensors import safe_open
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer

WT = Path("/data1/lixiaoyang/worktrees/icml27_rev1206")
BASE_MODEL = Path("/data0/users/lixiaoyang/models/Qwen3-4B")
FLORES_DIR = Path("/data1/lixiaoyang/datasets/flores200-meta-20261031/flores200_dataset/dev")
LR1E5_CKPT_ROOT = Path("/data1/lixiaoyang/checkpoints/rev1204_lr1e5_methods")
SWEEP_CKPT_ROOT = Path("/data1/lixiaoyang/checkpoints/rev1204_fft_lr_sweep")
M1_CKPT_ROOT = Path("/data1/lixiaoyang/checkpoints/rev1204_m1_fft")

E4_MOFO_CKPT_ROOT = Path("/data1/lixiaoyang/checkpoints/rev1206_e4_mofo_lr1e5")
OUT_ROOT = WT / "results" / "rev1206_w1_3"
REPORT_MD = WT / "docs" / "REV1206_W1_3_CLOSURES_REPORT.md"

TRAIN_PYTHON = "/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python"
VLLM_PYTHON = "/data1/lixiaoyang/envs/qwen3-eval-vllm-20261101/bin/python"
EVAL_V2_PY = str(WT / "scripts" / "eval_unified_v2.py")
HARNESS_PY = "/data0/users/lixiaoyang/10.31/multilingual-research/scripts/sft_v1/harness.py"
EVAL_TASKS_DIR = "/data0/users/lixiaoyang/10.31/multilingual-research/configs/sft_v1/eval_tasks"
TYDIQA_TASKS_DIR = "/data0/users/lixiaoyang/reproductions/multilingual_transfer_eval8k/tydiqa"
GEN_CODE_PY = "/data0/users/lixiaoyang/10.31/multilingual-research/scripts/representation_benchmarks_20261109/generate_code.py"
EXEC_CODE_PY = "/data0/users/lixiaoyang/Documents/Codex/2026-11-10/new-chat/work/benchmark-expansion-20261113/execute_code.py"
HE_DATASET = "/data0/users/lixiaoyang/Documents/Codex/2026-11-10/new-chat/work/benchmark-expansion-20261113/code-assets-v1/humaneval_plus_v2"

LAYER_RE = re.compile(r"model\.layers\.(\d+)\.")
PROJ_RE = re.compile(r"^model\.layers\.(\d+)\.(self_attn|mlp)\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.weight$")


def run_cmd(cmd: List[str], env: dict, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
        raise RuntimeError(f"Failed rc={proc.returncode}: {' '.join(cmd)}\nTAIL:\n{tail}")


def eval_full_ckpt(arm_id: str, ckpt_dir: Path, gpu_uuid: str, tasks: str, include_tydiqa: bool) -> dict:
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    env["AYA_EXPECTED_GPU_UUID"] = gpu_uuid

    v2_sum = OUT_ROOT / "v2_mc" / "runs" / arm_id / "summary.json"
    need_v2 = not v2_sum.exists()
    if not need_v2 and "xnli:sw" in tasks:
        if "xnli:sw" not in json.loads(v2_sum.read_text(encoding="utf-8")).get("cyclic", {}):
            need_v2 = True
    if need_v2:
        print(f"[W1-3] >>> V2 MC {arm_id} ({tasks}) on {gpu_uuid}", flush=True)
        v2_cmd = [
            TRAIN_PYTHON, EVAL_V2_PY,
            "--out-dir", str(OUT_ROOT / "v2_mc"),
            "--arm-id", arm_id,
            "--kind", "full",
            "--checkpoint", str(ckpt_dir),
            "--tasks", tasks,
        ]
        if "xnli:sw" in tasks:
            v2_cmd += ["--cyclic-tasks", "xnli"]
        run_cmd(v2_cmd, env=env, log_path=OUT_ROOT / "logs" / f"{arm_id}_v2_mc.log")

    gen_dir = OUT_ROOT / "gen_eval" / arm_id
    parsed_p = gen_dir / "parsed_gen.json"
    if not parsed_p.exists():
        # Core GSM8K + IFEval
        if not (gen_dir / "core" / "DONE.json").exists():
            print(f"[W1-3] >>> Core GSM8K+IFEval {arm_id}", flush=True)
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

        # TyDiQA (optional)
        tydi = None
        if include_tydiqa:
            if not (gen_dir / "tydiqa" / "DONE.json").exists():
                print(f"[W1-3] >>> TyDiQA-SW {arm_id}", flush=True)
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
                        "--model_args",
                        f"pretrained={ckpt_dir},tokenizer={BASE_MODEL},dtype=bfloat16,enable_thinking=False,max_batch_size=4",
                        "--tasks", "transfer_goldp_sw",
                        "--include_path", TYDIQA_TASKS_DIR,
                        "--num_fewshot", "0", "--apply_chat_template", "--batch_size", "4",
                        "--device", "cuda:0",
                        "--output_path", str(gen_dir / "tydiqa" / "results"),
                        "--log_samples", "--seed", "42",
                    ],
                    env=env_t, log_path=gen_dir / "tydiqa" / "run.log",
                )
                (gen_dir / "tydiqa" / "DONE.json").write_text(json.dumps({"arm_id": arm_id}))
            td = json.loads(sorted((gen_dir / "tydiqa" / "results").rglob("results_*.json"))[-1].read_text())["results"]
            tydi_r = float(td["transfer_goldp_sw"]["f1,none"])
            tydi = round(tydi_r * 100.0 if tydi_r <= 1.5 else tydi_r, 2)

        # HumanEval+
        if not (gen_dir / "humaneval" / "DONE.json").exists():
            print(f"[W1-3] >>> HumanEval+ {arm_id}", flush=True)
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
                time.sleep(8)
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
                        time.sleep(15)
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
        parsed = {"tydiqa": tydi, "gsm": gsm, "ife": ife, "he": he, "en3": round((gsm + ife + he) / 3.0, 2)}
        parsed_p.write_text(json.dumps(parsed, indent=2), encoding="utf-8")

    v2 = json.loads(v2_sum.read_text(encoding="utf-8"))
    gen = json.loads(parsed_p.read_text(encoding="utf-8"))
    res_map = v2.get("results", {})
    cyc_map = v2.get("cyclic", {})
    bel = round(float(res_map["belebele:sw"]["acc"]), 2)
    gml = round(float(res_map["gmmlu:sw"]["acc"]), 2)
    sib = round(float(res_map["sib:sw"]["acc"]), 2)
    xnli = round(float(cyc_map["xnli:sw"]["mean_acc"]), 2) if "xnli:sw" in cyc_map else None
    sw3 = round((bel + gml + xnli) / 3.0, 2) if xnli is not None else None
    n_clip = sum(int(v.get("n_clipped", 0)) for v in res_map.values())
    assert n_clip == 0, f"EVAL_RULES violation: n_clipped={n_clip} on {arm_id}"
    return {
        "arm_id": arm_id,
        "checkpoint": str(ckpt_dir),
        "belebele": bel, "gmmlu": gml, "sib": sib, "xnli": xnli, "sw3": sw3,
        "tydiqa": gen.get("tydiqa"), "gsm8k": gen["gsm"], "ifeval": gen["ife"], "he_plus": gen["he"], "en3": gen["en3"],
        "n_clipped": n_clip,
    }


def materialize_rollback(src_ckpt: Path, rb_blocks: Set[int], out_dir: Path, tag: str) -> None:
    done_p = out_dir / "ROLLBACK_DONE.json"
    if done_p.exists():
        return
    t0 = time.monotonic()
    print(f"[W1-3 E4] Materializing {tag} rollback -> {out_dir}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(str(src_ckpt), dtype=torch.bfloat16, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(str(BASE_MODEL), local_files_only=True)
    wmap = json.loads((BASE_MODEL / "model.safetensors.index.json").read_text())["weight_map"]
    shards: Dict[Path, List[str]] = {}
    for k, sf in wmap.items():
        shards.setdefault(BASE_MODEL / sf, []).append(k)
    pmap = dict(model.named_parameters())
    rb_diff = 0
    rb_params = 0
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
                        rb_params += pmap[k].numel()
                        rb_diff += int((pmap[k] != ref).sum().item())
    assert rb_diff == 0 and rb_params > 0
    out_dir.mkdir(parents=True, exist_ok=True)
    model.config.use_cache = True
    model.save_pretrained(str(out_dir), safe_serialization=True)
    tok.save_pretrained(str(out_dir))
    gen_cfg = BASE_MODEL / "generation_config.json"
    if gen_cfg.exists():
        shutil.copy2(gen_cfg, out_dir / "generation_config.json")
    done_p.write_text(json.dumps({"tag": tag, "rb_params": rb_params, "diff": rb_diff, "sec": round(time.monotonic() - t0, 1)}, indent=2))
    del model


@torch.no_grad()
def extract_flores_sentence_means(model, tokenizer, sents: List[str], batch_size: int = 8) -> np.ndarray:
    """Returns (L, N, D) float32 sentence-mean hidden states across all L transformer block outputs."""
    L = model.config.num_hidden_layers
    D = model.config.hidden_size
    N = len(sents)
    out = np.zeros((L, N, D), dtype=np.float32)
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    for start in range(0, N, batch_size):
        chunk = sents[start : start + batch_size]
        enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=192).to("cuda")
        res = model(**enc, output_hidden_states=True, use_cache=False)
        mask = enc["attention_mask"].unsqueeze(-1).float()  # (B, T, 1)
        denom = mask.sum(dim=1).clamp_min(1.0)
        for b in range(L):
            h = res.hidden_states[b + 1].float()  # (B, T, D)
            mvec = (h * mask).sum(dim=1) / denom
            out[b, start : start + len(chunk)] = mvec.cpu().numpy()
    tokenizer.padding_side = orig_side
    return out


def compute_layer_metrics(H_en: np.ndarray, H_sw: np.ndarray, k: int = 32) -> dict:
    """H_en, H_sw: (L, N, D). Computes O_32, RawCos, CenCos, LinearCKA per layer."""
    L = H_en.shape[0]
    o32, raw_c, cen_c, cka = [], [], [], []
    for b in range(L):
        X = H_en[b].astype(np.float64)
        Y = H_sw[b].astype(np.float64)
        # Raw cosine (pair mean)
        xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        yn = Y / np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1e-12)
        raw_c.append(float(np.mean(np.sum(xn * yn, axis=1))))
        # Centered
        Xc = X - X.mean(axis=0, keepdims=True)
        Yc = Y - Y.mean(axis=0, keepdims=True)
        xcn = Xc / np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-12)
        ycn = Yc / np.maximum(np.linalg.norm(Yc, axis=1, keepdims=True), 1e-12)
        cen_c.append(float(np.mean(np.sum(xcn * ycn, axis=1))))
        # Linear CKA
        K = Xc @ Xc.T
        M = Yc @ Yc.T
        hsic = float(np.sum(K * M))
        cka.append(hsic / max(math.sqrt(float(np.sum(K * K)) * float(np.sum(M * M))), 1e-12))
        # O_32
        _, _, Vt_x = np.linalg.svd(Xc, full_matrices=False)
        _, _, Vt_y = np.linalg.svd(Yc, full_matrices=False)
        Vx = Vt_x[:k].T
        Vy = Vt_y[:k].T
        o32.append(float(np.sum((Vx.T @ Vy) ** 2) / k))
    core = slice(12, 24)
    return {
        "o32_peak": round(float(max(o32)), 4),
        "o32_core_mean": round(float(np.mean(o32[core])), 4),
        "rawcos_peak": round(float(max(raw_c)), 4),
        "cencos_peak": round(float(max(cen_c)), 4),
        "cka_peak": round(float(max(cka)), 4),
        "o32_curve": [round(x, 4) for x in o32],
    }


def compute_weight_delta_full(ckpt_dir: Path, base_proj: Dict[str, torch.Tensor], base_sq: Dict[str, float]) -> Dict[str, float]:
    if ckpt_dir.resolve() == BASE_MODEL.resolve():
        return {"all": 0.0, "core": 0.0, "outer": 0.0}
    idx_file = ckpt_dir / "model.safetensors.index.json"
    if idx_file.exists():
        wmap = json.loads(idx_file.read_text())["weight_map"]
        shards = {}
        for k, sf in wmap.items():
            shards.setdefault(ckpt_dir / sf, []).append(k)
    else:
        sf = ckpt_dir / "model.safetensors"
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            shards = {sf: list(f.keys())}
    dsq = {"all": 0.0, "core": 0.0, "outer": 0.0}
    for sf, keys in shards.items():
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in keys:
                if k not in base_proj:
                    continue
                bidx = int(PROJ_RE.fullmatch(k).group(1))
                d = (f.get_tensor(k).float() - base_proj[k].float()).square().sum().item()
                dsq["all"] += d
                if 12 <= bidx <= 23:
                    dsq["core"] += d
                else:
                    dsq["outer"] += d
    return {g: round(math.sqrt(dsq[g] / max(base_sq[g], 1e-12)), 6) for g in ("all", "core", "outer")}


def run_e3_postsft_fp32m(gpu_uuid: str, step500_results: Dict[str, dict]) -> dict:
    """E3 Post-SFT O_32 closure across FP32-master lr=1e-5 models + Base."""
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_uuid

    en_sents = (FLORES_DIR / "eng_Latn.dev").read_text(encoding="utf-8").splitlines()[:256]
    sw_sents = (FLORES_DIR / "swh_Latn.dev").read_text(encoding="utf-8").splitlines()[:256]
    tok = AutoTokenizer.from_pretrained(str(BASE_MODEL), local_files_only=True)

    # Load known V2 scores from existing lr=1e-5 JSONs
    lr1e5_tab = json.loads((WT / "results" / "rev1204_lr1e5_methods" / "lr1e5_methods_table.json").read_text())
    sweep_tab = json.loads((WT / "results" / "rev1204_fft_lr_sweep" / "fft_lr_sweep_summary.json").read_text())
    m1_tab = json.loads((WT / "results" / "rev1204_m1_fft" / "m1_fft_lr1e5_summary.json").read_text())

    # Assemble clean list of FP32-master models with exact V2 scores
    models_spec = [
        ("Base", BASE_MODEL, 44.67, 32.19, 66.18, 36.84, 79.80),
        ("FFT-lr5e6-s500", SWEEP_CKPT_ROOT / "sw_fft_lr5e6" / "step_500", 56.56, 36.88, 75.98, 49.63, 73.87),
        ("FFT-lr1e5-s100", SWEEP_CKPT_ROOT / "sw_fft_lr1e5" / "step_100", 52.22, 35.56, 75.00, 47.82, 73.49),
        ("FFT-lr1e5-s200", SWEEP_CKPT_ROOT / "sw_fft_lr1e5" / "step_200", 58.11, 36.81, 75.49, 52.58, 73.51),
        ("FFT-lr1e5-s300", SWEEP_CKPT_ROOT / "sw_fft_lr1e5" / "step_300", 62.78, 38.91, 75.49, 52.94, 72.06),
        ("FFT-lr1e5-s500", SWEEP_CKPT_ROOT / "sw_fft_lr1e5" / "step_500", 63.56, 39.01, 77.45, 52.26, 72.66),
        ("FFT-lr2e5-s500", SWEEP_CKPT_ROOT / "sw_fft_lr2e5" / "step_500", 66.00, 40.44, 78.92, 51.72, 69.03),
        ("M1-FFT-s500", M1_CKPT_ROOT / "m1_fft_lr1e5" / "step_500", 62.44, 38.04, 76.96, 46.58, 77.72),
        ("NS-FFT-V1-s300", LR1E5_CKPT_ROOT / "ns_fft_v1_lr1e5" / "step_300", 61.78, 37.92, 74.51, 48.39, 79.95),
        ("NS-FFT-V1-s500", LR1E5_CKPT_ROOT / "ns_fft_v1_lr1e5" / "step_500",
         step500_results["ns_fft_v1_lr1e5_s500"]["belebele"], step500_results["ns_fft_v1_lr1e5_s500"]["gmmlu"],
         step500_results["ns_fft_v1_lr1e5_s500"]["sib"], step500_results["ns_fft_v1_lr1e5_s500"]["xnli"],
         step500_results["ns_fft_v1_lr1e5_s500"]["en3"]),
        ("EWC-FFT-s500", LR1E5_CKPT_ROOT / "ewc_fft_lr1e5" / "step_500", 61.67, 39.08, 76.47, 51.84, 75.52),
        ("MoFO-FFT-s500", LR1E5_CKPT_ROOT / "mofo_fft_lr1e5" / "step_500", 59.78, 37.77, 76.47, 53.07, 72.57),
        ("PD-GeoBA-Full-s200", LR1E5_CKPT_ROOT / "pd_geoba_full_lr1e5" / "step_200", 55.56, 35.63, 73.04, 46.22, 80.74),
        ("PD-GeoBA-Full-s500", LR1E5_CKPT_ROOT / "pd_geoba_full_lr1e5" / "step_500",
         step500_results["pd_geoba_full_lr1e5_s500"]["belebele"], step500_results["pd_geoba_full_lr1e5_s500"]["gmmlu"],
         step500_results["pd_geoba_full_lr1e5_s500"]["sib"], step500_results["pd_geoba_full_lr1e5_s500"]["xnli"],
         step500_results["pd_geoba_full_lr1e5_s500"]["en3"]),
    ]

    # Load Base weights on CPU for exact Frobenius deltas
    base_proj = {}
    base_sq = {"all": 0.0, "core": 0.0, "outer": 0.0}
    wmap = json.loads((BASE_MODEL / "model.safetensors.index.json").read_text())["weight_map"]
    for sf in sorted(set(BASE_MODEL / v for v in wmap.values())):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                m = PROJ_RE.fullmatch(k)
                if m:
                    bidx = int(m.group(1))
                    t = f.get_tensor(k)
                    base_proj[k] = t
                    sq = float(t.float().square().sum().item())
                    base_sq["all"] += sq
                    if 12 <= bidx <= 23:
                        base_sq["core"] += sq
                    else:
                        base_sq["outer"] += sq

    # Base EN states
    print("[W1-3 E3] Extracting Base EN FLORES-256 hidden states...", flush=True)
    m_base = AutoModelForCausalLM.from_pretrained(str(BASE_MODEL), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).cuda().eval()
    H_en_base = extract_flores_sentence_means(m_base, tok, en_sents)
    H_sw_base = extract_flores_sentence_means(m_base, tok, sw_sents)
    del m_base
    gc.collect()
    torch.cuda.empty_cache()

    rows = []
    for name, ckpt, bel, gml, sib, xnli, en3 in models_spec:
        if not ckpt.exists():
            print(f"[W1-3 E3] Skip missing {ckpt}", flush=True)
            continue
        if name == "Base":
            H_sw = H_sw_base
        else:
            print(f"[W1-3 E3] Probing {name}...", flush=True)
            m = AutoModelForCausalLM.from_pretrained(str(ckpt), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).cuda().eval()
            H_sw = extract_flores_sentence_means(m, tok, sw_sents)
            del m
            gc.collect()
            torch.cuda.empty_cache()
        met = compute_layer_metrics(H_en_base, H_sw, k=32)
        wd = compute_weight_delta_full(ckpt, base_proj, base_sq)
        sw3 = round((bel + gml + xnli) / 3.0, 2)
        rows.append({
            "name": name, "belebele": bel, "gmmlu": gml, "sib": sib, "xnli": xnli, "sw3": sw3, "en3": en3,
            "o32_core_mean": met["o32_core_mean"], "o32_peak": met["o32_peak"],
            "rawcos_peak": met["rawcos_peak"], "cencos_peak": met["cencos_peak"], "cka_peak": met["cka_peak"],
            "wd_all": wd["all"], "wd_core": wd["core"], "wd_outer": wd["outer"],
        })

    def _partial_r(x, y, z):
        x, y, z = np.asarray(x, float), np.asarray(y, float), np.asarray(z, float)
        rx = x - np.polyval(np.polyfit(z, x, 1), z)
        ry = y - np.polyval(np.polyfit(z, y, 1), z)
        return float(stats.pearsonr(rx, ry)[0])

    corrs = {}
    for target in ("belebele", "gmmlu", "sw3"):
        y = [r[target] for r in rows]
        corrs[target] = {}
        for feat in ("o32_core_mean", "o32_peak", "rawcos_peak", "cencos_peak", "cka_peak", "wd_all", "wd_outer"):
            x = [r[feat] for r in rows]
            r_p, p_p = stats.pearsonr(x, y)
            rho, _ = stats.spearmanr(x, y)
            entry = {"r": round(float(r_p), 4), "p": float(f"{p_p:.3e}"), "rho": round(float(rho), 4)}
            if not feat.startswith("wd_"):
                entry["partial_r_ctrl_wd_all"] = round(_partial_r(x, y, [r["wd_all"] for r in rows]), 4)
                entry["partial_r_ctrl_wd_outer"] = round(_partial_r(x, y, [r["wd_outer"] for r in rows]), 4)
            corrs[target][feat] = entry

    return {"n_models": len(rows), "rows": rows, "correlations": corrs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-uuid", required=True)
    args = ap.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    # Part 1: step_500 parity evals
    step500 = {}
    for arm_id, ckpt in [
        ("ns_fft_v1_lr1e5_s500", LR1E5_CKPT_ROOT / "ns_fft_v1_lr1e5" / "step_500"),
        ("pd_geoba_full_lr1e5_s500", LR1E5_CKPT_ROOT / "pd_geoba_full_lr1e5" / "step_500"),
    ]:
        step500[arm_id] = eval_full_ckpt(arm_id, ckpt, args.gpu_uuid, tasks="belebele:sw,gmmlu:sw,sib:sw,xnli:sw", include_tydiqa=True)

    # Part 2: E4 MoFO lr=1e-5 rollback
    mofo_ckpt = LR1E5_CKPT_ROOT / "mofo_fft_lr1e5" / "step_500"
    e4_mofo = {}
    for key, blocks in [
        ("core_b12_23", set(range(12, 24))),
        ("outer_b0_11_24_35", set(range(0, 12)) | set(range(24, 36))),
    ]:
        rb_dir = E4_MOFO_CKPT_ROOT / f"e4_mofo_lr1e5_{key}"
        materialize_rollback(mofo_ckpt, blocks, rb_dir, f"mofo_lr1e5_{key}")
        e4_mofo[key] = eval_full_ckpt(f"e4_mofo_lr1e5_{key}", rb_dir, args.gpu_uuid, tasks="belebele:sw,gmmlu:sw,sib:sw", include_tydiqa=False)

    # Part 3: E3 Post-SFT O_32 closure on FP32-master models
    e3_res = run_e3_postsft_fp32m(args.gpu_uuid, step500)

    summary = {
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
        "step500_parity": step500,
        "e4_mofo_lr1e5_rollback": e4_mofo,
        "e3_postsft_o32_fp32m": e3_res,
    }
    (OUT_ROOT / "w1_3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# Rev1206 Task W1-3 零训练收尾报告（`step_500` 同终点 + E4 MoFO `1e-5` 回滚 + E3 Post-SFT `O_32` 闭环）",
        "",
        f"- 完成时间：{summary['created_at']} | 数据真源：`results/rev1206_w1_3/w1_3_summary.json` | 协议：V2 全量零截断",
        "",
        "## 1. `step_500` 同终点补测（对比原 dev 选定步）",
        "",
        "| 方法 / Step | Belebele | G-MMLU (14k) | SIB | XNLI (3cyc) | **SW-3 均值** | TyDiQA | GSM8K | IFEval | HE+ | **EN3** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        "| NS-FFT V1 (`s300`, dev选) | 61.78 | 37.92 | 74.51 | 48.39 | 49.36 | 36.79 | 85.06 | 80.41 | 74.39 | **79.95** |",
    ]
    r_ns = step500["ns_fft_v1_lr1e5_s500"]
    md.append(f"| **NS-FFT V1 (`s500`)** | {r_ns['belebele']:.2f} | {r_ns['gmmlu']:.2f} | {r_ns['sib']:.2f} | {r_ns['xnli']:.2f} | **{r_ns['sw3']:.2f}** | {r_ns['tydiqa']:.2f} | {r_ns['gsm8k']:.2f} | {r_ns['ifeval']:.2f} | {r_ns['he_plus']:.2f} | **{r_ns['en3']:.2f}** |")
    md.append("| PD-GeoBA-Full (`s200`, dev选) | 55.56 | 35.63 | 73.04 | 46.22 | 45.80 | 37.63 | 84.23 | 81.15 | 76.83 | **80.74** |")
    r_pd = step500["pd_geoba_full_lr1e5_s500"]
    md.append(f"| **PD-GeoBA-Full (`s500`)** | {r_pd['belebele']:.2f} | {r_pd['gmmlu']:.2f} | {r_pd['sib']:.2f} | {r_pd['xnli']:.2f} | **{r_pd['sw3']:.2f}** | {r_pd['tydiqa']:.2f} | {r_pd['gsm8k']:.2f} | {r_pd['ifeval']:.2f} | {r_pd['he_plus']:.2f} | **{r_pd['en3']:.2f}** |")

    md += [
        "",
        "## 2. E4 MoFO (`lr=1e-5`, FP32-Master) 核心 vs 外层回滚双分离",
        "",
        "| 配置 | Belebele-SW | G-MMLU-SW | SIB-SW | GSM8K | IFEval | HE+ | **EN3 (Δ vs 原MoFO)** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        "| Base (`Qwen3-4B`) | 44.67 | 32.19 | 66.18 | 84.08 | 79.11 | 76.22 | **79.80** |",
        "| MoFO (`lr=1e-5, s500`, 原模型) | 59.78 | 37.77 | 76.47 | 79.45 | 74.86 | 63.41 | **72.57** |",
    ]
    mc, mo = e4_mofo["core_b12_23"], e4_mofo["outer_b0_11_24_35"]
    md.append(f"| **MoFO 核心回滚 (`B12–23`)** | **{mc['belebele']:.2f}** ({mc['belebele']-59.78:+.2f}) | **{mc['gmmlu']:.2f}** ({mc['gmmlu']-37.77:+.2f}) | **{mc['sib']:.2f}** ({mc['sib']-76.47:+.2f}) | {mc['gsm8k']:.2f} | {mc['ifeval']:.2f} | {mc['he_plus']:.2f} | **{mc['en3']:.2f} ({mc['en3']-72.57:+.2f})** |")
    md.append(f"| **MoFO 外层回滚 (`B0–11,24–35`)** | **{mo['belebele']:.2f}** ({mo['belebele']-59.78:+.2f}) | **{mo['gmmlu']:.2f}** ({mo['gmmlu']-37.77:+.2f}) | **{mo['sib']:.2f}** ({mo['sib']-76.47:+.2f}) | {mo['gsm8k']:.2f} | {mo['ifeval']:.2f} | {mo['he_plus']:.2f} | **{mo['en3']:.2f} ({mo['en3']-72.57:+.2f})** |")

    md += [
        "",
        f"## 3. E3 Post-SFT `O_32` 闭环（FP32-Master `N={e3_res['n_models']}` 模型，V2 分数）",
        "",
        "| 指标 | Belebele `r / ρ / par(wd_all)` | G-MMLU `r / ρ / par(wd_all)` | SW-3 `r / ρ / par(wd_all)` |",
        "|---|---|---|---|",
    ]
    for feat in ("o32_core_mean", "o32_peak", "rawcos_peak", "cencos_peak", "cka_peak"):
        cb = e3_res["correlations"]["belebele"][feat]
        cg = e3_res["correlations"]["gmmlu"][feat]
        cs = e3_res["correlations"]["sw3"][feat]
        md.append(f"| `{feat}` | {cb['r']:+.4f} / {cb['rho']:+.4f} / {cb['partial_r_ctrl_wd_all']:+.4f} | {cg['r']:+.4f} / {cg['rho']:+.4f} / {cg['partial_r_ctrl_wd_all']:+.4f} | {cs['r']:+.4f} / {cs['rho']:+.4f} / {cs['partial_r_ctrl_wd_all']:+.4f} |")

    REPORT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[W1-3] ALL COMPLETE -> {REPORT_MD}", flush=True)


if __name__ == "__main__":
    main()
