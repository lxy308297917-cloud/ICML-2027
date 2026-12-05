#!/usr/bin/env python3
"""
Rev1204 Task 3 Evaluator: FFT LR Sweep Dev + Full V2 Test + EN3 Evaluation.

Strictly implements docs/FFT_DEV_PROTOCOL.md:
  1. Dev Evaluation (used for selection; ZERO overlap with test sets):
       - SIB-200 SW dev.tsv (99 items, exact V2 A-G letter logprob protocol, clip=0) [PRIMARY SELECTOR]
       - Bactrian-X SW order[7800:8000] (200 items, token-weighted SFT CE loss)      [TIE-BREAKER]
       - GSM8K train random 200 (seed 42, greedy chat enable_thinking=False, flex EM)[EN DEV MONITOR ONLY]
       - MBPP non-MBPP+ random 100 (seed 42, greedy chat, sandboxed exec pass@1)     [EN DEV MONITOR ONLY]
  2. Full Test Evaluation (APPENDIX ONLY — NEVER used for selection):
       - V2 MC: belebele:sw (900), gmmlu:sw (14042), sib:sw (204), xnli:sw (5010x3 cyclic), clip=0
       - Locked Gen: TyDiQA-GoldP SW, GSM8K test (1319), IFEval (541), HumanEval+ (164) -> EN3

Selection rule (strictly target-language dev only):
  Argmax over (lr, step) of SIB-200 SW dev accuracy; tie-break by lowest SW held-out SFT loss.
  English dev and all test sets are NEVER consulted for selection.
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
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
BASE_MODEL = Path("/data0/users/lixiaoyang/models/Qwen3-4B")
SWEEP_CKPT_ROOT = Path("/data1/lixiaoyang/checkpoints/rev1204_fft_lr_sweep")
DEV_DATA_ROOT = Path("/data1/lixiaoyang/datasets/rev1204_fft_dev")
OUT_ROOT = ROOT / "results" / "rev1204_fft_lr_sweep"
REPORT_MD = ROOT / "docs" / "FFT_LR_SWEEP_REPORT.md"

TOKENIZED_SW_DIR = Path("/data0/users/lixiaoyang/reproductions/s3_functional_space_20261116/inputs/sft8k-v1/sw_train_tokenized/train")
ORDER_JSON = Path("/data0/users/lixiaoyang/reproductions/qwen3_sw_sparse_8k_v1/order.json")
CFG_V2_YAML = ROOT / "configs" / "eval_protocol_v2.yaml"

TRAIN_PYTHON = "/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python"
VLLM_PYTHON = "/data1/lixiaoyang/envs/qwen3-eval-vllm-20261101/bin/python"
EVAL_V2_PY = str(ROOT / "scripts" / "eval_unified_v2.py")
HARNESS_PY = "/data0/users/lixiaoyang/10.31/multilingual-research/scripts/sft_v1/harness.py"
EVAL_TASKS_DIR = "/data0/users/lixiaoyang/10.31/multilingual-research/configs/sft_v1/eval_tasks"
TYDIQA_TASKS_DIR = "/data0/users/lixiaoyang/reproductions/multilingual_transfer_eval8k/tydiqa"
GEN_CODE_PY = "/data0/users/lixiaoyang/10.31/multilingual-research/scripts/representation_benchmarks_20261109/generate_code.py"
EXEC_CODE_PY = "/data0/users/lixiaoyang/Documents/Codex/2026-11-10/new-chat/work/benchmark-expansion-20261113/execute_code.py"
HE_DATASET = "/data0/users/lixiaoyang/Documents/Codex/2026-11-10/new-chat/work/benchmark-expansion-20261113/code-assets-v1/humaneval_plus_v2"

SIB_DEV_TSV = DEV_DATA_ROOT / "sib200" / "data" / "swh_Latn" / "dev.tsv"
GSM_DEV_JSONL = DEV_DATA_ROOT / "gsm8k_train_dev200_seed42.jsonl"
MBPP_DEV_JSONL = DEV_DATA_ROOT / "mbpp_nonplus_dev100_seed42.jsonl"

LR_TAGS = [
    ("5e-6", "lr5e6"),
    ("1e-5", "lr1e5"),
    ("2e-5", "lr2e5"),
    ("5e-5", "lr5e5"),
]
STEPS = [100, 200, 300, 400, 500]

NUM_RE = re.compile(r"(-?[$0-9.,]{2,})|(-?[0-9]+)")


def extract_gsm_number_flex(text: str) -> Optional[str]:
    if "####" in text:
        tail = text.split("####")[-1].strip()
        m = NUM_RE.findall(tail)
        if m:
            raw = m[0][0] or m[0][1]
            return raw.replace(",", "").replace("$", "").rstrip(".")
    matches = NUM_RE.findall(text)
    if not matches:
        return None
    raw = matches[-1][0] or matches[-1][1]
    return raw.replace(",", "").replace("$", "").rstrip(".")


def extract_gsm_gold(ans: str) -> str:
    tail = ans.split("####")[-1].strip()
    return tail.replace(",", "").replace("$", "").strip()


def extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text.strip()


def run_mbpp_test(code: str, setup_code: str, test_list: List[str], timeout: float = 4.0) -> bool:
    script = f"{setup_code}\n\n{code}\n\n" + "\n".join(test_list) + "\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
        )
        return proc.returncode == 0
    except Exception:
        return False


def eval_dev_worker(ckpt_dir: Path, out_json: Path) -> dict:
    """Runs inside a clean subprocess so parent never holds a CUDA context."""
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    cfg = yaml.safe_load(CFG_V2_YAML.read_text(encoding="utf-8"))
    sib_cfg = cfg["tasks"]["sib"]
    opt_texts = list(sib_cfg["default_option_texts"])
    cat_to_idx = {c: i for i, c in enumerate(opt_texts)}
    choices = list(sib_cfg["choices"])  # A..G
    # Match eval_unified_v2.py line 267: strip trailing newline from YAML block scalar
    tmpl = sib_cfg["prompt_template"].rstrip("\n")

    tok = AutoTokenizer.from_pretrained(str(BASE_MODEL), local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)

    model = AutoModelForCausalLM.from_pretrained(
        str(ckpt_dir), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).cuda()
    model.eval()

    # 1. SIB-200 SW dev (99 items, V2 exact letter logprob protocol)
    opt_ids = []
    for ch in choices:
        ids = tok(" " + ch, add_special_tokens=False)["input_ids"]
        assert len(ids) == 1, f"Multi-token option {ch}: {ids}"
        opt_ids.append(ids[0])
    opt_ids_t = torch.tensor(opt_ids, device="cuda", dtype=torch.long)

    lines = [l.strip().split("\t") for l in SIB_DEV_TSV.read_text(encoding="utf-8").splitlines() if l.strip()]
    hdr, sib_rows = lines[0], lines[1:]
    c_idx, t_idx = hdr.index("category"), hdr.index("text")
    sib_correct = 0
    sib_clipped = 0
    with torch.no_grad():
        for r in sib_rows:
            gold = cat_to_idx[r[c_idx].strip()]
            prompt = tmpl.format(
                text=r[t_idx].strip(),
                **{f"opt_{i}": opt_texts[i] for i in range(len(opt_texts))},
            )
            enc = tok(prompt, return_tensors="pt", truncation=True, max_length=8192)
            if enc["input_ids"].shape[1] >= 8192:
                sib_clipped += 1
            out = model(input_ids=enc["input_ids"].cuda(), attention_mask=enc["attention_mask"].cuda(), use_cache=False)
            lp = F.log_softmax(out.logits[0, -1].float(), dim=-1)[opt_ids_t]
            pred = int(lp.argmax().item())
            if pred == gold:
                sib_correct += 1
    sib_acc = round(100.0 * sib_correct / len(sib_rows), 2)

    # 2. Bactrian-X SW held-out order[7800:8000] SFT CE loss (200 items, token-weighted)
    order = json.loads(ORDER_JSON.read_text(encoding="utf-8"))
    ds = load_from_disk(str(TOKENIZED_SW_DIR))
    held_rows = [ds[i] for i in order[7800:8000]]
    total_nll = 0.0
    total_toks = 0
    with torch.no_grad():
        for s in range(0, len(held_rows), 4):
            batch = held_rows[s : s + 4]
            Lmax = 8 * math.ceil(max(len(r["input_ids"]) for r in batch) / 8)
            tokens = torch.full((len(batch), Lmax), pad_id, dtype=torch.long)
            labels = torch.full_like(tokens, -100)
            mask = torch.zeros_like(tokens)
            for bi, row in enumerate(batch):
                ll = len(row["input_ids"])
                tokens[bi, :ll] = torch.tensor(row["input_ids"], dtype=torch.long)
                labels[bi, :ll] = torch.tensor(row["labels"], dtype=torch.long)
                mask[bi, :ll] = 1
            h = model.model(
                input_ids=tokens.cuda(), attention_mask=mask.cuda(), use_cache=False
            ).last_hidden_state[:, :-1]
            y = labels[:, 1:].cuda()
            active = y.ne(-100)
            x_act = h[active]
            y_act = y[active]
            for hc, tc in zip(x_act.split(256), y_act.split(256)):
                total_nll += float(F.cross_entropy(model.lm_head(hc).float(), tc, reduction="sum").item())
            total_toks += int(y_act.numel())
    sw_heldout_loss = round(total_nll / max(total_toks, 1), 5)

    # 3. GSM8K train random 200 (greedy batched generation, chat template enable_thinking=False)
    tok.padding_side = "left"
    gsm_rows = [json.loads(l) for l in GSM_DEV_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    gsm_prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": f"Solve the following math problem step by step and end with #### followed by the final numeric answer.\n\nQuestion: {r['question']}"}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        for r in gsm_rows
    ]
    gsm_correct = 0
    with torch.no_grad():
        for s in range(0, len(gsm_prompts), 16):
            sub_p = gsm_prompts[s : s + 16]
            sub_r = gsm_rows[s : s + 16]
            enc = tok(sub_p, return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")
            in_len = enc["input_ids"].shape[1]
            gen = model.generate(**enc, max_new_tokens=512, do_sample=False, pad_token_id=pad_id)
            for bi, r in enumerate(sub_r):
                txt = tok.decode(gen[bi, in_len:], skip_special_tokens=True)
                pred_num = extract_gsm_number_flex(txt)
                gold_num = extract_gsm_gold(r["answer"])
                try:
                    if pred_num is not None and abs(float(pred_num) - float(gold_num)) < 1e-4:
                        gsm_correct += 1
                except Exception:
                    if pred_num == gold_num:
                        gsm_correct += 1
    gsm_dev_acc = round(100.0 * gsm_correct / len(gsm_rows), 2)

    # 4. MBPP non-MBPP+ random 100 (greedy generation + sandboxed unit test pass@1)
    mbpp_rows = [json.loads(l) for l in MBPP_DEV_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    mbpp_prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": f"Write a Python function to solve the following task. Provide ONLY valid Python code in a ```python``` block.\n\nTask: {r['text']}\n\nExample test:\n{r['test_list'][0]}"}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        for r in mbpp_rows
    ]
    mbpp_pass = 0
    with torch.no_grad():
        for s in range(0, len(mbpp_prompts), 16):
            sub_p = mbpp_prompts[s : s + 16]
            sub_r = mbpp_rows[s : s + 16]
            enc = tok(sub_p, return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")
            in_len = enc["input_ids"].shape[1]
            gen = model.generate(**enc, max_new_tokens=384, do_sample=False, pad_token_id=pad_id)
            for bi, r in enumerate(sub_r):
                txt = tok.decode(gen[bi, in_len:], skip_special_tokens=True)
                code = extract_python_code(txt)
                if run_mbpp_test(code, r.get("test_setup_code", ""), r["test_list"]):
                    mbpp_pass += 1
    mbpp_dev_acc = round(100.0 * mbpp_pass / len(mbpp_rows), 2)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    res = {
        "ckpt_dir": str(ckpt_dir),
        "sib_dev_acc": sib_acc,
        "sib_dev_correct": sib_correct,
        "sib_dev_n": len(sib_rows),
        "sib_dev_clipped": sib_clipped,
        "sw_heldout_loss": sw_heldout_loss,
        "sw_heldout_tokens": total_toks,
        "gsm8k_dev200_acc": gsm_dev_acc,
        "gsm8k_dev200_correct": gsm_correct,
        "mbpp_dev100_pass1": mbpp_dev_acc,
        "mbpp_dev100_pass": mbpp_pass,
        "elapsed_sec": round(time.time() - t0, 1),
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"[SweepDev] {ckpt_dir.parent.name}/{ckpt_dir.name}: SIB-dev={sib_acc:.2f}% ({sib_correct}/99) | "
        f"SW-loss={sw_heldout_loss:.4f} | GSM-dev={gsm_dev_acc:.2f}% | MBPP-dev={mbpp_dev_acc:.2f}% ({res['elapsed_sec']}s)",
        flush=True,
    )
    return res


def run_cmd(cmd: List[str], env: dict, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
        raise RuntimeError(f"Failed rc={proc.returncode}: {' '.join(cmd)}\nTAIL:\n{tail}")


def eval_full_test_for_ckpt(arm_id: str, ckpt_dir: Path, gpu_uuid: str) -> None:
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    env["AYA_EXPECTED_GPU_UUID"] = gpu_uuid

    # 1. V2 MC (belebele, gmmlu, sib, xnli 3-cyclic)
    v2_sum = OUT_ROOT / "v2_mc" / "runs" / arm_id / "summary.json"
    v2_ok = False
    if v2_sum.exists():
        vd = json.loads(v2_sum.read_text(encoding="utf-8"))
        if vd.get("protocol_version") == "v2" and set(["belebele:sw", "gmmlu:sw", "sib:sw"]).issubset(vd.get("results", {}).keys()) and "xnli:sw" in vd.get("cyclic", {}):
            v2_ok = True
    if not v2_ok:
        print(f"[SweepTest] >>> V2 MC {arm_id} on {gpu_uuid}", flush=True)
        run_cmd(
            [
                TRAIN_PYTHON, EVAL_V2_PY,
                "--out-dir", str(OUT_ROOT / "v2_mc"),
                "--arm-id", arm_id,
                "--kind", "full",
                "--checkpoint", str(ckpt_dir),
                "--tasks", "belebele:sw,gmmlu:sw,sib:sw,xnli:sw",
                "--cyclic-tasks", "xnli",
            ],
            env=env, log_path=OUT_ROOT / "logs" / f"{arm_id}_v2_mc.log",
        )

    gen_dir = OUT_ROOT / "gen_eval" / arm_id
    parsed_p = gen_dir / "parsed_gen.json"
    if parsed_p.exists():
        return

    # 2. Core (GSM8K + IFEval)
    if not (gen_dir / "core" / "DONE.json").exists():
        print(f"[SweepTest] >>> Core GSM8K+IFEval {arm_id}", flush=True)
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

    # 3. HumanEval+
    if not (gen_dir / "humaneval" / "DONE.json").exists():
        print(f"[SweepTest] >>> HumanEval+ {arm_id}", flush=True)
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

    # 4. TyDiQA-GoldP SW
    if not (gen_dir / "tydiqa" / "DONE.json").exists():
        print(f"[SweepTest] >>> TyDiQA {arm_id}", flush=True)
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
                "--model_args", f"pretrained={ckpt_dir},tokenizer={BASE_MODEL},dtype=bfloat16,enable_thinking=False,max_batch_size=4",
                "--tasks", "transfer_goldp_sw", "--include_path", TYDIQA_TASKS_DIR,
                "--num_fewshot", "0", "--apply_chat_template", "--batch_size", "4",
                "--device", "cuda:0", "--output_path", str(gen_dir / "tydiqa" / "results"),
                "--log_samples", "--seed", "42",
            ],
            env=env_t, log_path=gen_dir / "tydiqa" / "run.log",
        )
        (gen_dir / "tydiqa" / "DONE.json").write_text(json.dumps({"arm_id": arm_id}))

    # Parse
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
    print(f"[SweepTest] Parsed {arm_id}: {parsed}", flush=True)


def aggregate_report() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    # Base dev reference if available
    base_dev_p = OUT_ROOT / "dev" / "base_qwen3_4b.json"
    base_dev = json.loads(base_dev_p.read_text()) if base_dev_p.exists() else {}

    for lr_str, tag in LR_TAGS:
        for st in STEPS:
            arm_id = f"sw_fft_{tag}_s{st}"
            dev_p = OUT_ROOT / "dev" / f"{arm_id}.json"
            v2_p = OUT_ROOT / "v2_mc" / "runs" / arm_id / "summary.json"
            gen_p = OUT_ROOT / "gen_eval" / arm_id / "parsed_gen.json"

            # Reuse already-completed R1 sw_fft_fp32m test scores for (5e-5, 500)!
            if tag == "lr5e5" and st == 500:
                if not v2_p.exists():
                    alt_v2 = ROOT / "results" / "rev1204_r1_fp32m" / "v2_mc" / "runs" / "sw_fft_fp32m" / "summary.json"
                    if alt_v2.exists():
                        v2_p = alt_v2
                if not gen_p.exists():
                    alt_gen = ROOT / "results" / "rev1204_r1_fp32m" / "gen_eval" / "sw_fft_fp32m" / "parsed_gen.json"
                    if alt_gen.exists():
                        gen_p = alt_gen

            dev = json.loads(dev_p.read_text()) if dev_p.exists() else {}
            v2 = json.loads(v2_p.read_text()) if v2_p.exists() else {}
            gen = json.loads(gen_p.read_text()) if gen_p.exists() else {}
            res = v2.get("results", {})
            cyc = v2.get("cyclic", {})
            rows.append({
                "arm_id": arm_id, "lr": lr_str, "step": st,
                "dev": dev,
                "test": {
                    "belebele": round(float(res["belebele:sw"]["acc"]), 2) if "belebele:sw" in res else None,
                    "gmmlu": round(float(res["gmmlu:sw"]["acc"]), 2) if "gmmlu:sw" in res else None,
                    "sib": round(float(res["sib:sw"]["acc"]), 2) if "sib:sw" in res else None,
                    "xnli": round(float(cyc["xnli:sw"]["mean_acc"]), 2) if "xnli:sw" in cyc else None,
                    **gen,
                },
            })

    # Apply pre-registered selection rule strictly on target-language dev ONLY!
    dev_done = [r for r in rows if "sib_dev_acc" in r["dev"] and "sw_heldout_loss" in r["dev"]]
    selected = None
    if dev_done:
        selected = sorted(
            dev_done,
            key=lambda r: (-int(r["dev"]["sib_dev_correct"]), float(r["dev"]["sw_heldout_loss"])),
        )[0]

    payload = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
        "protocol_doc": "docs/FFT_DEV_PROTOCOL.md",
        "base_dev": base_dev,
        "selected_by_dev_rule": selected["arm_id"] if selected else None,
        "selected_record": selected,
        "rows": rows,
    }
    pid = os.getpid()
    tmp_json = OUT_ROOT / f"fft_lr_sweep_summary.json.tmp.{pid}"
    tmp_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_json, OUT_ROOT / "fft_lr_sweep_summary.json")

    def f(v, fmt=".2f"):
        return format(v, fmt) if isinstance(v, (int, float)) else "TBD"

    md = [
        "# FFT 学习率与 Checkpoint 探索报告（`rev1204/fft-lr-sweep`）",
        "",
        f"- 更新时间：{payload['updated_at']} | 数据真源：`results/rev1204_fft_lr_sweep/fft_lr_sweep_summary.json`",
        "- 验证协议：`docs/FFT_DEV_PROTOCOL.md`（事前锁定；仅凭 **SIB-200 SW dev 99 题准确率**为主、并列时用 **SW `order[7800:8000]` SFT loss** 选定 `(lr, step)`，**完全不参考英语与任何测试集**）。",
        f"- **当前按规则选出**：`{selected['arm_id']}`（`lr={selected['lr']}, step={selected['step']}`；SIB-dev `{selected['dev']['sib_dev_acc']:.2f}%` [{selected['dev']['sib_dev_correct']}/99]，SW loss `{selected['dev']['sw_heldout_loss']:.4f}`）" if selected else "- **当前按规则选出**：TBD",
        "",
        "## 1. 全网格 `(lr, step)` Dev 与 Test 对照总表",
        "",
        "| LR | Step | **SIB-dev (99, 主选)** | **SW-loss (并列)** | GSM-dev (200) | MBPP-dev (100) | Belebele | G-MMLU (14k) | SIB-test | XNLI (3cyc) | TyDiQA | GSM8K | IFEval | HE+ | **EN3** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| Base | 0 | {f(base_dev.get('sib_dev_acc'))} | {f(base_dev.get('sw_heldout_loss'), '.4f')} | {f(base_dev.get('gsm8k_dev200_acc'))} | {f(base_dev.get('mbpp_dev100_pass1'))} | 44.67 | 32.19 | 66.18 | 36.84 | 20.87 | 84.08 | 79.11 | 76.22 | 79.80 |",
    ]
    for r in rows:
        d, t = r["dev"], r["test"]
        mark = " ★" if (selected and r["arm_id"] == selected["arm_id"]) else ""
        md.append(
            f"| `{r['lr']}`{mark} | {r['step']} | {f(d.get('sib_dev_acc'))} | {f(d.get('sw_heldout_loss'), '.4f')} | "
            f"{f(d.get('gsm8k_dev200_acc'))} | {f(d.get('mbpp_dev100_pass1'))} | "
            f"{f(t.get('belebele'))} | {f(t.get('gmmlu'))} | {f(t.get('sib'))} | {f(t.get('xnli'))} | "
            f"{f(t.get('tydi'))} | {f(t.get('gsm'))} | {f(t.get('ife'))} | {f(t.get('he'))} | {f(t.get('en3'))} |"
        )
    tmp_md = REPORT_MD.parent / f"{REPORT_MD.name}.tmp.{pid}"
    tmp_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    os.replace(tmp_md, REPORT_MD)
    print(f"[Sweep] Updated {REPORT_MD}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-uuid", default=os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    ap.add_argument("--worker-dev-ckpt", default="")
    ap.add_argument("--worker-dev-out", default="")
    ap.add_argument("--targets", default="", help="Comma-separated arm_ids e.g. base_qwen3_4b,sw_fft_lr5e6_s100,...")
    ap.add_argument("--dev-only", action="store_true")
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()

    if args.worker_dev_ckpt:
        eval_dev_worker(Path(args.worker_dev_ckpt), Path(args.worker_dev_out))
        return
    if args.aggregate_only:
        aggregate_report()
        return

    assert args.gpu_uuid, "--gpu-uuid required"
    env_sub = os.environ.copy()
    env_sub["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env_sub["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid

    # Resolve target list
    targets = [x.strip() for x in args.targets.split(",") if x.strip()]
    if not targets:
        targets = ["base_qwen3_4b"] + [f"sw_fft_{tag}_s{st}" for _, tag in LR_TAGS for st in STEPS]

    for arm_id in targets:
        if arm_id == "base_qwen3_4b":
            ckpt_dir = BASE_MODEL
            dev_out = OUT_ROOT / "dev" / "base_qwen3_4b.json"
            if not dev_out.exists():
                subprocess.run(
                    [sys.executable, __file__, "--worker-dev-ckpt", str(ckpt_dir), "--worker-dev-out", str(dev_out)],
                    env=env_sub, check=True,
                )
            continue

        m = re.fullmatch(r"sw_fft_(lr\w+)_s(\d+)", arm_id)
        assert m, f"Bad arm_id: {arm_id}"
        tag, st = m.group(1), int(m.group(2))
        if tag == "lr5e5" and st == 500 and not (SWEEP_CKPT_ROOT / "sw_fft_lr5e5" / "step_500" / "CKPT_DONE.json").exists():
            ckpt_dir = Path("/data1/lixiaoyang/checkpoints/rev1204_r1_fp32m/sw_fft_fp32m")
        else:
            ckpt_dir = SWEEP_CKPT_ROOT / f"sw_fft_{tag}" / f"step_{st}"
            if not (ckpt_dir / "CKPT_DONE.json").exists():
                print(f"[Sweep] SKIP {arm_id} (checkpoint not ready yet: {ckpt_dir})", flush=True)
                continue

        dev_out = OUT_ROOT / "dev" / f"{arm_id}.json"
        if not dev_out.exists():
            subprocess.run(
                [sys.executable, __file__, "--worker-dev-ckpt", str(ckpt_dir), "--worker-dev-out", str(dev_out)],
                env=env_sub, check=True,
            )
        if not args.dev_only:
            if not (tag == "lr5e5" and st == 500):
                eval_full_test_for_ckpt(arm_id, ckpt_dir, args.gpu_uuid)
        aggregate_report()


if __name__ == "__main__":
    main()
