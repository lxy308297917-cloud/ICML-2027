#!/usr/bin/env python3
"""
Rev1203 T0.1: Formal Evaluation Protocol Audit (Suite A vs Step 6B/7C vs Official lm-eval).

Evaluates 4 models (Qwen3-4B Base, FFT, LoRA-All36, PD-GeoBA-LoRA) across:
  1. Suite A (lm-eval belebele_swh_Latn_study, 900 items, --apply_chat_template, enable_thinking=False)
  2. Official lm-eval plain-text (lm-eval belebele_swh_Latn_study, 900 items, NO chat template)
  3. Step 6B clipped (eval_single_token_mc, 300 matched items, plain text, " A/B/C/D", max_length=512)
  4. Step 7C unclipped 300 (eval_single_token_mc, 300 matched items, plain text, " A/B/C/D", max_length=1536)
  5. Step 7C unclipped 900 (eval_single_token_mc, all 900 items, plain text, " A/B/C/D", max_length=1536)
  6. Bonus on Base: lm-eval s3fs_xnli_sw & s3fs_sib_sw WITH vs WITHOUT --apply_chat_template

Strictly read-only on existing results/ and eval_runs*/!
Writes all new outputs exclusively under results/rev1203_eval_audit/.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step6b_multibench_metric_correlation as s6b

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
OUT_ROOT = PROJECT_ROOT / "results" / "rev1203_eval_audit"
PY = "/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python"
BASE_MODEL = "/data0/users/lixiaoyang/models/Qwen3-4B"
BELEBELE_CFG_DIR = "/data0/users/lixiaoyang/reproductions/s3_task_sensitive_keep_v1/configs/belebele"
MULTITASK_CFG_DIR = "/data0/users/lixiaoyang/reproductions/s3_task_sensitive_keep_v1/configs/multitask-v2"
BELEBELE_SW_JSONL = Path("/data0/users/lixiaoyang/reproductions/s3_functional_space_20261116/inputs/belebele/swh_Latn.jsonl")

MODELS = [
    ("qwen3_4b_base", BASE_MODEL, "full"),
    ("fft", "/data0/users/lixiaoyang/models/checkpoint/sw_fft8k_seed42/FFT", "full"),
    ("lora_all36", "/data0/users/lixiaoyang/multilingual-cl-icml27/checkpoints/baseline_lora_r64_all36", "lora"),
    ("pd_geoba_lora", "/data0/users/lixiaoyang/multilingual-cl-icml27/checkpoints/pd_geoba_lora", "lora"),
]


def build_env(gpu_uuid: str) -> dict:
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
        }
    )
    return env


def parse_lm_eval_samples(out_dir: Path) -> dict:
    res_files = sorted(out_dir.glob("**/results_*.json"))
    smp_files = sorted(out_dir.glob("**/samples_*.jsonl"))
    assert res_files and smp_files, f"Missing lm_eval output in {out_dir}"
    res_obj = json.loads(res_files[-1].read_text(encoding="utf-8"))
    rows = [json.loads(l) for l in smp_files[-1].open("r", encoding="utf-8") if l.strip()]
    n_choices = len(rows[0]["resps"])
    preds = Counter()
    golds = Counter()
    mean_lp = [0.0] * n_choices
    acc_cnt = 0
    for r in rows:
        lps = [float(x[0][0]) for x in r["resps"]]
        pred = max(range(n_choices), key=lambda i: lps[i])
        preds[pred] += 1
        golds[int(r["target"])] += 1
        if int(pred) == int(r["target"]):
            acc_cnt += 1
        for i, v in enumerate(lps):
            mean_lp[i] += v
    mean_lp = [round(x / len(rows), 4) for x in mean_lp]
    task_key = list(res_obj["results"].keys())[0]
    task_res = res_obj["results"][task_key]
    return {
        "task": task_key,
        "n_samples": len(rows),
        "acc": round(float(task_res.get("acc,none", acc_cnt / len(rows))) * 100.0, 2),
        "acc_norm": round(float(task_res.get("acc_norm,none", task_res.get("acc,none", 0.0))) * 100.0, 2),
        "pred_dist": {str(k): int(preds.get(k, 0)) for k in range(n_choices)},
        "gold_dist": {str(k): int(golds.get(k, 0)) for k in range(n_choices)},
        "mean_choice_logprob": mean_lp,
        "sample0_arg0_tail": rows[0]["arguments"]["gen_args_0"]["arg_0"][-140:],
        "sample0_arg1": rows[0]["arguments"]["gen_args_0"]["arg_1"],
        "results_json": str(res_files[-1]),
        "samples_jsonl": str(smp_files[-1]),
    }


def run_lm_eval_task(
    arm: str,
    ckpt: str,
    kind: str,
    task: str,
    include_path: str,
    apply_chat: bool,
    gpu_uuid: str,
    batch_size: str = "4",
) -> dict:
    tag = "chat" if apply_chat else "nochat"
    out_dir = OUT_ROOT / "lm_eval_raw" / f"{arm}_{task}_{tag}"
    res_existing = list(out_dir.glob("**/results_*.json"))
    if not res_existing:
        out_dir.mkdir(parents=True, exist_ok=True)
        model_args = (
            f"pretrained={ckpt},tokenizer={BASE_MODEL},dtype=bfloat16,enable_thinking=False,max_batch_size=4"
            if kind == "full"
            else f"pretrained={BASE_MODEL},tokenizer={BASE_MODEL},dtype=bfloat16,enable_thinking=False,peft={ckpt},max_batch_size=4"
        )
        cmd = [
            PY, "-m", "lm_eval", "run",
            "--model", "hf",
            "--model_args", model_args,
            "--tasks", task,
            "--include_path", include_path,
            "--num_fewshot", "0",
            "--batch_size", batch_size,
            "--device", "cuda:0",
            "--output_path", str(out_dir),
            "--log_samples",
            "--seed", "42",
        ]
        if apply_chat:
            cmd.append("--apply_chat_template")
        print(f"[T0.1] Running lm_eval {arm} / {task} ({tag}) ...", flush=True)
        t0 = time.monotonic()
        with (out_dir / "run.log").open("w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, env=build_env(gpu_uuid), stdout=lf, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            raise RuntimeError(f"lm_eval failed ({proc.returncode}) for {arm}/{task}/{tag}, see {out_dir/'run.log'}")
        print(f"[T0.1] Done {arm}/{task}/{tag} in {time.monotonic() - t0:.1f}s", flush=True)
    return parse_lm_eval_samples(out_dir)


@torch.no_grad()
def eval_step6b_detailed(
    model,
    tokenizer,
    prompts: List[str],
    golds: List[int],
    choice_letters: List[str],
    max_length: int,
    batch_size: int = 4,
) -> dict:
    device = next(model.parameters()).device
    opt_ids = [tokenizer.encode(" " + c, add_special_tokens=False)[-1] for c in choice_letters]
    opt_ids_t = torch.tensor(opt_ids, device=device, dtype=torch.long)

    # Measure exact truncation rate (how many prompts exceed max_length!)
    raw_lens = [len(tokenizer.encode(p, add_special_tokens=True)) for p in prompts]
    n_clipped = sum(1 for l in raw_lens if l > max_length)

    preds = Counter()
    gold_c = Counter(golds)
    mean_lp = np.zeros(len(choice_letters), dtype=np.float64)
    correct = 0
    n = len(prompts)

    for s in range(0, n, batch_size):
        batch = prompts[s : s + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(device)
        out = model(**enc, use_cache=False)
        attn = enc["attention_mask"]
        last_idx = (
            torch.full((attn.size(0),), attn.size(1) - 1, device=device, dtype=torch.long)
            if tokenizer.padding_side == "left"
            else attn.sum(dim=1) - 1
        )
        row_idx = torch.arange(attn.size(0), device=device)
        logits = out.logits[row_idx, last_idx, :].float()
        lp = F.log_softmax(logits, dim=-1)[:, opt_ids_t].cpu().numpy()
        mean_lp += lp.sum(axis=0)
        p_idx = np.argmax(lp, axis=1)
        for j, p in enumerate(p_idx):
            preds[int(p)] += 1
            if int(p) == int(golds[s + j]):
                correct += 1
        del enc, out

    return {
        "n_samples": n,
        "max_length": max_length,
        "n_clipped": n_clipped,
        "clipped_pct": round(100.0 * n_clipped / n, 2),
        "max_raw_tokens": max(raw_lens),
        "mean_raw_tokens": round(float(np.mean(raw_lens)), 1),
        "acc": round(100.0 * correct / n, 2),
        "pred_dist": {str(k): int(preds.get(k, 0)) for k in range(len(choice_letters))},
        "gold_dist": {str(k): int(gold_c.get(k, 0)) for k in range(len(choice_letters))},
        "mean_choice_logprob": [round(float(x / n), 4) for x in mean_lp],
    }


def load_belebele_sw_all900_step6b_format() -> Tuple[List[str], List[int]]:
    rows = [json.loads(l) for l in BELEBELE_SW_JSONL.open("r", encoding="utf-8") if l.strip()]
    prompts, golds = [], []
    for r in rows:
        p = (
            "Read the passage and question, and choose the correct option (A, B, C, or D).\n\n"
            f"Passage:\n{r['flores_passage']}\n\nQuestion:\n{r['question']}\n\n"
            f"Options:\nA. {r['mc_answer1']}\nB. {r['mc_answer2']}\n"
            f"C. {r['mc_answer3']}\nD. {r['mc_answer4']}\n\nAnswer:"
        )
        prompts.append(p)
        golds.append(int(r["correct_answer_num"]) - 1)
    return prompts, golds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-uuid", required=True)
    ap.add_argument("--gpu-idx", type=int, required=True)
    args = ap.parse_args()

    t_all = time.monotonic()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    # Part 1: lm-eval Belebele SW (900 items) WITH and WITHOUT --apply_chat_template across all 4 models
    lm_eval_summary: Dict[str, dict] = {}
    for arm, ckpt, kind in MODELS:
        lm_eval_summary[arm] = {
            "suite_a_chat_900": run_lm_eval_task(arm, ckpt, kind, "belebele_swh_Latn_study", BELEBELE_CFG_DIR, True, args.gpu_uuid),
            "official_nochat_900": run_lm_eval_task(arm, ckpt, kind, "belebele_swh_Latn_study", BELEBELE_CFG_DIR, False, args.gpu_uuid),
        }

    # Bonus Part 1B: Check Base on XNLI & SIB WITH vs WITHOUT --apply_chat_template
    base_extra = {
        "xnli_chat": run_lm_eval_task("qwen3_4b_base", BASE_MODEL, "full", "s3fs_xnli_sw", MULTITASK_CFG_DIR, True, args.gpu_uuid),
        "xnli_nochat": run_lm_eval_task("qwen3_4b_base", BASE_MODEL, "full", "s3fs_xnli_sw", MULTITASK_CFG_DIR, False, args.gpu_uuid),
        "sib_chat": run_lm_eval_task("qwen3_4b_base", BASE_MODEL, "full", "s3fs_sib_sw", MULTITASK_CFG_DIR, True, args.gpu_uuid),
        "sib_nochat": run_lm_eval_task("qwen3_4b_base", BASE_MODEL, "full", "s3fs_sib_sw", MULTITASK_CFG_DIR, False, args.gpu_uuid),
    }

    # Part 2: Step 6B / Step 7C eval_single_token_mc across all 4 models (300@512, 300@1536, 900@1536)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_idx)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    bel300_prompts, bel300_golds = s6b.load_belebele_matched(300)["sw"]
    bel900_prompts, bel900_golds = load_belebele_sw_all900_step6b_format()

    # Also measure clipping rate across ALL 20 Step 6B languages at max_length=512 vs 1536!
    all20_clip_audit = {}
    bel20 = s6b.load_belebele_matched(300)
    for short, *_ in s6b.LANG_META:
        ps, _ = bel20[short]
        lens = [len(tokenizer.encode(p, add_special_tokens=True)) for p in ps]
        all20_clip_audit[short] = {
            "n": len(ps),
            "clipped_at_512": sum(1 for l in lens if l > 512),
            "clipped_pct_512": round(100.0 * sum(1 for l in lens if l > 512) / len(ps), 2),
            "clipped_at_1536": sum(1 for l in lens if l > 1536),
            "max_tokens": max(lens),
            "mean_tokens": round(float(np.mean(lens)), 1),
        }

    step6b_summary: Dict[str, dict] = {}
    for arm, ckpt, kind in MODELS:
        print(f"[T0.1] Running Step6B/7C eval_single_token_mc on {arm} ({kind}) ...", flush=True)
        if kind == "full":
            model = AutoModelForCausalLM.from_pretrained(
                ckpt, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
            ).cuda()
        else:
            from peft import PeftModel
            base_m = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
            ).cuda()
            model = PeftModel.from_pretrained(base_m, ckpt, local_files_only=True).merge_and_unload()
        model.eval()
        step6b_summary[arm] = {
            "step6b_300_len512": eval_step6b_detailed(model, tokenizer, bel300_prompts, bel300_golds, ["A", "B", "C", "D"], max_length=512, batch_size=4),
            "step7c_300_len1536": eval_step6b_detailed(model, tokenizer, bel300_prompts, bel300_golds, ["A", "B", "C", "D"], max_length=1536, batch_size=4),
            "step7c_900_len1536": eval_step6b_detailed(model, tokenizer, bel900_prompts, bel900_golds, ["A", "B", "C", "D"], max_length=1536, batch_size=4),
        }
        del model
        torch.cuda.empty_cache()

    out_payload = {
        "task_id": "T0.1",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "gpu_uuid": args.gpu_uuid,
        "elapsed_sec": round(time.monotonic() - t_all, 1),
        "lm_eval_belebele_sw": lm_eval_summary,
        "step6b_belebele_sw": step6b_summary,
        "base_extra_xnli_sib": base_extra,
        "all20_lang_truncation_audit": all20_clip_audit,
    }
    out_path = OUT_ROOT / "t01_eval_protocol_audit_summary.json"
    out_path.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[T0.1] COMPLETE in {out_payload['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
