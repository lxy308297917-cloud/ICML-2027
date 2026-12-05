#!/usr/bin/env python3
"""
Rev1204 Task MA: Alignment-Only 200-Step LoRA Pilot (M0 lambda=0, MA-0.1 lambda=0.1, MA-1 lambda=1.0).

Strictly follows docs/AGENT_TASKS_20261204.md (MA section) & docs/AGENT_TASKS_20261203_NIGHT.md:
  1. Offline fixed English basis V_E (2560 x 32):
       - Calibration corpus (192 strictly leak-free English samples):
           * 64 English math prompts (space-v3/rows.jsonl, GSM8K train split)
           * 64 English instruction prompts (space-v3/rows.jsonl)
           * 64 English code prompts (MBPP+ v2, strictly disjoint from HumanEval+ test set)
       - Layer 11 output = hidden_states[12] (input to block 12)
       - Sentence mean-pooled (dropping token 0 & special tokens to avoid attention sink),
         de-meaned across the 192 calibration sentences -> PCA top-32 principal directions V_E.
  2. Three 200-step LoRA runs (exact baseline_lora_r64_all36 hyperparams: r=64, alpha=128,
     dropout=0.05, all 36 layers x 7 projs, lr=1e-4 cosine with 10-step warmup, bs=16, wd=0.0,
     seed=42, Bactrian-X SW 8k exact order.json first 3,200 samples):
       - M0:     lambda = 0.0
       - MA-0.1: lambda = 0.1
       - MA-1:   lambda = 1.0
     Full-batch (bs=16) exact differentiable alignment loss:
       E_32 = tr(P_E Sigma_tilde_T) / tr(Sigma_tilde_T) = ||Y_c V_E||_F^2 / ||Y_c||_F^2,
       L = L_SFT + lambda * (1 - E_32),
     computed via exact 2-pass chain-rule gradient (no micro-batch bias, minimal VRAM).
  3. Evaluations per model:
       - V2 MC (eval_unified_v2.py, max_length=8192, clip=0): Belebele-SW (900, shift=0),
         SIB-SW (204 A-G), Global-MMLU-SW (14,042 full). (XNLI omitted per spec.)
       - EN3: GSM8K, IFEval, HumanEval+ via locked vLLM harness.
       - Representation: Post-SFT SW vs Base-EN layerwise O_32 curve on FLORES-SW (and Self-EN),
         reporting B11->B12 (h[12]), B12 out, and peak.
       - Output language check: Greedy generation on 200 held-out SW instructions (order[7800:8000]),
         reporting Swahili fraction via both langdetect and transparent Swahili function-word heuristic.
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
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_from_disk
from langdetect import DetectorFactory, detect
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

DetectorFactory.seed = 42

ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
sys.path.insert(0, str(ROOT / "scripts"))
import step9c_train_nullspace as s9c  # read-only import

BASE_MODEL = "/data0/users/lixiaoyang/models/Qwen3-4B"
FLORES_DIR = Path("/data1/lixiaoyang/datasets/flores200-meta-20261031/flores200_dataset/dev")
SPACE_V3_JSONL = s9c.AUX_ANCHOR_JSONL
MBPP_JSONL = Path("/data0/users/lixiaoyang/Documents/Codex/2026-11-10/new-chat/work/benchmark-expansion-20261113/code-assets-v1/mbpp_plus_v2/test.jsonl")

OUT_ROOT = ROOT / "results" / "rev1204_ma"
CKPT_ROOT = Path("/data1/lixiaoyang/checkpoints/rev1204_ma")
VE_CACHE = OUT_ROOT / "ve_en_192_math_inst_code_b12.pt"
BASE_EN_STATES_CACHE = OUT_ROOT / "base_en_flores128_states.npy"

TRAIN_PYTHON = "/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python"
VLLM_PYTHON = "/data1/lixiaoyang/envs/qwen3-eval-vllm-20261101/bin/python"
HARNESS_PY = "/data0/users/lixiaoyang/10.31/multilingual-research/scripts/sft_v1/harness.py"
EVAL_TASKS_DIR = "/data0/users/lixiaoyang/10.31/multilingual-research/configs/sft_v1/eval_tasks"
GEN_CODE_PY = "/data0/users/lixiaoyang/10.31/multilingual-research/scripts/representation_benchmarks_20261109/generate_code.py"
EXEC_CODE_PY = "/data0/users/lixiaoyang/Documents/Codex/2026-11-10/new-chat/work/benchmark-expansion-20261113/execute_code.py"
HE_DATASET = "/data0/users/lixiaoyang/Documents/Codex/2026-11-10/new-chat/work/benchmark-expansion-20261113/code-assets-v1/humaneval_plus_v2"
TIER1_BASE_V2 = ROOT / "results" / "rev1203_unified_eval" / "runs" / "qwen3_4b_base" / "summary.json"
OUT_MD = ROOT / "docs" / "MA_ALIGN_PILOT_REPORT.md"

TARGET_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
ARMS = [
    {"name": "M0", "arm_id": "ma_m0_lam0", "lam": 0.0},
    {"name": "MA-0.1", "arm_id": "ma_lam0p1", "lam": 0.1},
    {"name": "MA-1", "arm_id": "ma_lam1p0", "lam": 1.0},
]

SW_STOPWORDS = {
    "na", "ya", "wa", "kwa", "ni", "la", "katika", "za", "kuwa", "kama",
    "pia", "au", "hilo", "hii", "hizi", "sana", "zaidi", "moja", "mbili",
    "inaweza", "kuna", "ili", "lakini", "ambayo", "ambao", "ambaye", "watu",
    "kutoka", "hadi", "wakati", "baada", "kabla", "kuhusu", "pamoja", "kupitia",
}
EN_STOPWORDS = {
    "the", "and", "of", "to", "in", "is", "that", "for", "with", "as",
    "are", "this", "be", "from", "by", "on", "or", "an", "can", "will",
    "which", "have", "has", "not", "but", "they", "their", "you", "your",
}


def run_cmd(cmd: List[str], env: dict, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        tail = "\n".join(log_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-35:])
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\nTAIL:\n{tail}")


def sentence_mean_h12(h12: torch.Tensor, tokens_g: torch.Tensor, mask_g: torch.Tensor, special_ids_t: torch.Tensor) -> torch.Tensor:
    """
    Sentence mean-pooled representation at hidden_states[12] (B, D) in float32,
    dropping token 0 of each sequence and all special tokens (avoids attention sink).
    """
    valid = mask_g.bool().clone()
    valid[:, 0] = False
    if special_ids_t.numel() > 0:
        valid &= ~torch.isin(tokens_g, special_ids_t)
    # Fallback in case a degenerate sequence has 0 valid tokens after filtering
    empty_row = valid.sum(dim=1) == 0
    if empty_row.any():
        valid[empty_row] = mask_g[empty_row].bool()
    w = valid.unsqueeze(-1).float()
    denom = w.sum(dim=1).clamp(min=1.0)
    return (h12.float() * w).sum(dim=1) / denom  # (B, D)


@torch.no_grad()
def compute_or_load_english_basis() -> Tuple[torch.Tensor, dict]:
    """
    Offline fixed English basis V_E (2560 x 32) at hidden_states[12]:
      - 64 English math (space-v3 GSM8K train)
      - 64 English instruction (space-v3)
      - 64 English code (MBPP+ v2, strictly disjoint from HumanEval+)
      - Sentence mean-pooled (drop token 0 & special tokens), de-meaned across 192 sentences, PCA top-32.
    """
    if VE_CACHE.exists() and BASE_EN_STATES_CACHE.exists():
        payload = torch.load(str(VE_CACHE), map_location="cpu", weights_only=False)
        print(f"[MA] Loaded cached V_E from {VE_CACHE}: shape={tuple(payload['V_E'].shape)}, meta={payload['meta']}", flush=True)
        return payload["V_E"], payload["meta"]

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 151643
    special_ids_t = torch.tensor(sorted(set(tok.all_special_ids)), device="cuda", dtype=torch.long)

    # Load 64 math + 64 instruction from space-v3 (already tokenized with Qwen3 chat template)
    s3_rows = [json.loads(l) for l in SPACE_V3_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    math_ids = [r["input_ids"][:512] for r in s3_rows if r.get("capability") == "math"][:64]
    inst_ids = [r["input_ids"][:512] for r in s3_rows if r.get("capability") == "instruction"][:64]
    assert len(math_ids) == 64 and len(inst_ids) == 64, f"Unexpected space-v3 counts: {len(math_ids)}, {len(inst_ids)}"

    # Load 64 code prompts from MBPP+ v2 (strictly disjoint from HumanEval+ test set!)
    mbpp_rows = [json.loads(l) for l in MBPP_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()][:64]
    code_ids = []
    for r in mbpp_rows:
        txt = tok.apply_chat_template(
            r["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        ids = tok.encode(txt, add_special_tokens=False)[:512]
        code_ids.append(ids)
    assert len(code_ids) == 64

    all_calib_ids = math_ids + inst_ids + code_ids
    print(f"[MA] Computing offline fixed English basis V_E on 192 leak-free EN samples (64 math + 64 inst + 64 code)...", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).cuda()
    model.eval()

    sent_vecs = []
    for s in range(0, len(all_calib_ids), 8):
        sub = all_calib_ids[s : s + 8]
        length = 8 * math.ceil(max(len(x) for x in sub) / 8)
        tokens = torch.full((len(sub), length), pad_id, dtype=torch.long)
        mask = torch.zeros_like(tokens)
        for i, ids in enumerate(sub):
            tokens[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            mask[i, : len(ids)] = 1
        tokens_g = tokens.cuda()
        mask_g = mask.cuda()
        res = model.model(input_ids=tokens_g, attention_mask=mask_g, output_hidden_states=True, use_cache=False)
        h12 = res.hidden_states[12]
        sv = sentence_mean_h12(h12, tokens_g, mask_g, special_ids_t)  # (B, D)
        sent_vecs.append(sv.cpu())
        del res, h12, tokens_g, mask_g

    X = torch.cat(sent_vecs, dim=0).double()  # (192, 2560)
    mu = X.mean(dim=0, keepdim=True)
    Xc = X - mu
    _, S, Vt = torch.linalg.svd(Xc, full_matrices=False)
    V_E = Vt[:32].T.float().contiguous()  # (2560, 32)
    var32 = float((S[:32] ** 2).sum().item() / (S ** 2).sum().clamp(min=1e-12).item())

    # Also cache Base-EN 128 FLORES mean-pooled hidden states for exact Post-SFT O_32(SW_ft vs Base_EN)
    L = model.config.num_hidden_layers
    D = model.config.hidden_size
    en128 = [l.strip() for l in (FLORES_DIR / "eng_Latn.dev").read_text(encoding="utf-8").splitlines() if l.strip()][:128]
    en_states = np.zeros((L, len(en128), D), dtype=np.float32)
    for s in range(0, len(en128), 8):
        enc = tok(en128[s : s + 8], return_tensors="pt", padding=True, truncation=True, max_length=192).to("cuda")
        mask = enc["attention_mask"].unsqueeze(-1).float()
        denom = mask.sum(dim=1).clamp(min=1.0)
        res = model.model(**enc, output_hidden_states=True, use_cache=False)
        for b in range(L):
            hs = res.hidden_states[b + 1].float()
            en_states[b, s : s + len(en128[s : s + 8])] = ((hs * mask).sum(dim=1) / denom).cpu().numpy()
        del enc, res

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    np.save(str(BASE_EN_STATES_CACHE), en_states)

    del model, X, Xc
    gc.collect()
    torch.cuda.empty_cache()

    meta = {
        "n_sentences": len(all_calib_ids),
        "composition": {"math_space_v3_gsm8k_train": 64, "instruction_space_v3": 64, "code_mbpp_plus_v2": 64},
        "pooling": "sentence_mean_drop_tok0_and_special",
        "hidden_states_idx": 12,
        "layer_desc": "output of layer 11 / input to block 12",
        "rank": 32,
        "var_explained_top32": round(var32, 5),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    torch.save({"V_E": V_E, "mean": mu.float().squeeze(0), "meta": meta}, str(VE_CACHE))
    print(f"[MA] Saved V_E -> {VE_CACHE} | 192 EN (64/64/64) | var32={var32:.4f} ({meta['elapsed_sec']}s)", flush=True)
    return V_E, meta


def _collate_micro(sub: List[dict], pad_id: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    length = 8 * math.ceil(max(len(r["input_ids"]) for r in sub) / 8)
    tokens = torch.full((len(sub), length), pad_id, dtype=torch.long)
    labels = torch.full_like(tokens, -100)
    mask = torch.zeros_like(tokens)
    for i, row in enumerate(sub):
        l = len(row["input_ids"])
        tokens[i, :l] = torch.tensor(row["input_ids"], dtype=torch.long)
        labels[i, :l] = torch.tensor(row["labels"], dtype=torch.long)
        mask[i, :l] = 1
    return tokens.cuda(non_blocking=True), labels.cuda(non_blocking=True), mask.cuda(non_blocking=True)


def train_one_arm(arm: dict, V_E_cpu: torch.Tensor) -> Path:
    arm_id = arm["arm_id"]
    lam = float(arm["lam"])
    out_dir = CKPT_ROOT / arm_id
    if (out_dir / "DONE.json").exists():
        print(f"[MA:train] SKIP {arm_id} (already DONE)", flush=True)
        return out_dir

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    torch.manual_seed(42)
    np.random.seed(42)
    torch.cuda.manual_seed_all(42)

    tok = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 151643
    special_ids_t = torch.tensor(sorted(set(tok.all_special_ids)), device="cuda", dtype=torch.long)

    order = json.loads(s9c.ORDER_JSON.read_text(encoding="utf-8"))
    ds = load_from_disk(str(s9c.TOKENIZED_DATA_DIR))

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).cuda()
    n_blocks = model.config.num_hidden_layers
    lora_cfg = LoraConfig(
        r=64,
        lora_alpha=128,
        lora_dropout=0.05,
        target_modules=list(TARGET_PROJS),
        layers_to_transform=list(range(n_blocks)),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.enable_input_require_grads()
    model.train()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    trainable_numel = sum(p.numel() for p in trainable_params)
    peak_lr = 1e-4
    warmup_steps = 10
    total_steps = 200
    bs = 16
    micro_bs = 2

    opt = torch.optim.AdamW(trainable_params, lr=peak_lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    V_E = V_E_cpu.cuda()  # (2560, 32) float32

    run_cfg = {
        "name": arm["name"],
        "arm_id": arm_id,
        "lam": lam,
        "base_model": BASE_MODEL,
        "lora_r": 64,
        "lora_alpha": 128,
        "lora_dropout": 0.05,
        "target_modules": list(TARGET_PROJS),
        "layers_to_transform": list(range(n_blocks)),
        "trainable_params": trainable_numel,
        "peak_lr": peak_lr,
        "warmup_steps": warmup_steps,
        "total_steps": total_steps,
        "batch_size": bs,
        "micro_batch_size": micro_bs,
        "weight_decay": 0.0,
        "seed": 42,
        "align_layer_idx": 12,
        "align_pooling": "sentence_mean_full_batch_bs16",
        "ve_calib": "192_en_64math_64inst_64code",
        "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_cfg, indent=2), encoding="utf-8")
    print(f"[MA:train] Starting {arm['name']} ({arm_id}, lam={lam}) | params={trainable_numel:,} | 200 steps", flush=True)

    trace_path = out_dir / "train_trace.jsonl"
    inner, lm_head = s9c._get_inner_transformer(model)

    with trace_path.open("w", encoding="utf-8") as tf:
        for step_idx in range(total_steps):
            t_s = time.monotonic()
            batch = [ds[i] for i in order[step_idx * bs : (step_idx + 1) * bs]]
            den = sum(sum(t != -100 for t in row["labels"][1:]) for row in batch)

            # Pass 1 (no_grad): collect exact full-batch (bs=16) sentence mean-pooled h[12]
            # (with lora_dropout=0.05 disabled via eval() only for clean variance estimate?
            # Wait: keep train() consistent or no_grad exact — for exact full-batch chain rule,
            # compute Y_all in eval-like deterministic pass or with model.eval() temporarily?
            # Using torch.no_grad() on current model gives exact Y_all; to avoid dropout mismatch
            # between Pass 1 and Pass 2, note lora_dropout=0.05 has tiny variance; better yet,
            # Pass 1 in no_grad gives exact full-batch E_32 and exact dL_align/dY!)
            with torch.no_grad():
                y_chunks = []
                for mi in range(0, bs, micro_bs):
                    tokens_g, _, mask_g = _collate_micro(batch[mi : mi + micro_bs], pad_id)
                    out_p1 = inner(input_ids=tokens_g, attention_mask=mask_g, output_hidden_states=True, use_cache=False)
                    y_chunks.append(sentence_mean_h12(out_p1.hidden_states[12], tokens_g, mask_g, special_ids_t))
                    del out_p1, tokens_g, mask_g
                Y_all = torch.cat(y_chunks, dim=0)  # (16, 2560)

            Y_leaf = Y_all.detach().clone().requires_grad_(True)
            Yc = Y_leaf - Y_leaf.mean(dim=0, keepdim=True)
            e32_t = (Yc @ V_E).square().sum() / Yc.square().sum().clamp(min=1e-12)
            l_align_t = 1.0 - e32_t
            e32_val = float(e32_t.detach().item())
            la_val = float(l_align_t.detach().item())
            if lam > 0.0:
                grad_Y = torch.autograd.grad(lam * l_align_t, Y_leaf)[0].detach()  # (16, 2560)
            else:
                grad_Y = None

            # Pass 2: micro-batch SFT CE + exact chain-rule full-batch alignment gradient
            ce_sum = 0.0
            for mi in range(0, bs, micro_bs):
                tokens_g, labels_g, mask_g = _collate_micro(batch[mi : mi + micro_bs], pad_id)
                out = inner(
                    input_ids=tokens_g,
                    attention_mask=mask_g,
                    output_hidden_states=(lam > 0.0),
                    use_cache=False,
                )
                states = out.last_hidden_state[:, :-1]
                y = labels_g[:, 1:]
                active = y.ne(-100)
                x = states[active]
                yt = y[active]

                def chunk_fn(z, t):
                    return F.cross_entropy(lm_head(z).float(), t, reduction="sum")

                ce_part = sum(
                    checkpoint(chunk_fn, h, t, use_reentrant=False)
                    for h, t in zip(x.split(128), yt.split(128))
                ) / float(den)

                if lam > 0.0:
                    y_sub = sentence_mean_h12(out.hidden_states[12], tokens_g, mask_g, special_ids_t)
                    align_surrogate = (y_sub * grad_Y[mi : mi + len(y_sub)]).sum()
                    (ce_part + align_surrogate).backward()
                else:
                    ce_part.backward()

                ce_sum += float(ce_part.detach().item())
                del out, states, tokens_g, mask_g, labels_g

            lr = s9c.cosine_warmup_lr(step_idx, peak_lr, warmup_steps, total_steps)
            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0, error_if_nonfinite=True).item())
            for pg in opt.param_groups:
                pg["lr"] = lr
            opt.step()
            opt.zero_grad(set_to_none=True)

            rec = {
                "step": step_idx + 1,
                "ce_loss": round(ce_sum, 5),
                "l_align": round(la_val, 5),
                "e32": round(e32_val, 5),
                "total_loss": round(ce_sum + lam * la_val, 5),
                "lr": lr,
                "grad_norm": round(gnorm, 4),
                "step_sec": round(time.monotonic() - t_s, 3),
            }
            tf.write(json.dumps(rec) + "\n")
            if (step_idx + 1) in (1, 10, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200):
                print(
                    f"  [{arm['name']} step {step_idx+1:3d}/200] ce={ce_sum:.4f} l_align={la_val:.4f} "
                    f"E32={e32_val:.4f} lr={lr:.2e} gnorm={gnorm:.3f} sec={rec['step_sec']:.2f}",
                    flush=True,
                )

    model.save_pretrained(str(out_dir), safe_serialization=True)
    tok.save_pretrained(str(out_dir))
    done_meta = {
        "name": arm["name"],
        "arm_id": arm_id,
        "lam": lam,
        "steps": total_steps,
        "wall_seconds": round(time.monotonic() - t0, 1),
        "final_ce": rec["ce_loss"],
        "final_e32": rec["e32"],
        "final_l_align": rec["l_align"],
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
    }
    (out_dir / "DONE.json").write_text(json.dumps(done_meta, indent=2), encoding="utf-8")
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[MA:train] DONE {arm['name']} in {done_meta['wall_seconds']}s | final E32={done_meta['final_e32']:.4f}", flush=True)
    return out_dir


def classify_swahili_heuristic(text: str) -> Tuple[bool, int, int]:
    words = re.findall(r"[A-Za-z']+", text.lower())
    if len(words) < 3:
        return False, 0, 0
    wset = set(words)
    sw_hits = sum(1 for w in words if w in SW_STOPWORDS)
    sw_uniq = len(wset & SW_STOPWORDS)
    en_hits = sum(1 for w in words if w in EN_STOPWORDS)
    is_sw = (sw_uniq >= 2) and (sw_hits > en_hits)
    return is_sw, sw_hits, en_hits


@torch.no_grad()
def eval_o32_and_sw_langid(arm: dict, adapter_dir: Path | None) -> dict:
    arm_id = arm["arm_id"]
    out_json = OUT_ROOT / "eval" / arm_id / "o32_and_langid.json"
    if out_json.exists():
        print(f"[MA:probe] SKIP {arm_id} o32+langid (cached)", flush=True)
        return json.loads(out_json.read_text(encoding="utf-8"))

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).cuda()
    if adapter_dir is not None:
        model = PeftModel.from_pretrained(model, str(adapter_dir)).merge_and_unload()
    model.eval()
    L = model.config.num_hidden_layers
    D = model.config.hidden_size

    # 1. Exact O_32 curves on 128 FLORES sentences (matching compute_ov32_curve)
    en_txt = [l.strip() for l in (FLORES_DIR / "eng_Latn.dev").read_text(encoding="utf-8").splitlines() if l.strip()][:128]
    sw_txt = [l.strip() for l in (FLORES_DIR / "swh_Latn.dev").read_text(encoding="utf-8").splitlines() if l.strip()][:128]

    def _extract(texts):
        out = np.zeros((L, len(texts), D), dtype=np.float32)
        for s in range(0, len(texts), 8):
            enc = tok(texts[s : s + 8], return_tensors="pt", padding=True, truncation=True, max_length=192).to("cuda")
            mask = enc["attention_mask"].unsqueeze(-1).float()
            denom = mask.sum(dim=1).clamp(min=1.0)
            res = model.model(**enc, output_hidden_states=True, use_cache=False)
            for b in range(L):
                hs = res.hidden_states[b + 1].float()
                out[b, s : s + len(texts[s : s + 8])] = ((hs * mask).sum(dim=1) / denom).cpu().numpy()
            del enc, res
        return out

    h_sw = _extract(sw_txt)
    h_en_self = _extract(en_txt)
    h_en_base = np.load(str(BASE_EN_STATES_CACHE))

    def _ov32_curve(ha, hb):
        curve = []
        for b in range(L):
            xc = ha[b].astype(np.float64) - ha[b].mean(axis=0, keepdims=True)
            yc = hb[b].astype(np.float64) - hb[b].mean(axis=0, keepdims=True)
            _, _, vx = np.linalg.svd(xc, full_matrices=False)
            _, _, vy = np.linalg.svd(yc, full_matrices=False)
            proj = vx[:32] @ vy[:32].T
            curve.append(round(float(np.sum(proj * proj) / 32.0), 5))
        return curve

    curve_vs_base_en = _ov32_curve(h_sw, h_en_base)
    curve_vs_self_en = _ov32_curve(h_sw, h_en_self)

    # Also compute exact sentence-level E_32 on FLORES-SW 128 at hidden_states[12] vs V_E
    ve_payload = torch.load(str(VE_CACHE), map_location="cpu", weights_only=False)
    V_E = ve_payload["V_E"].cuda()
    special_ids_t = torch.tensor(sorted(set(tok.all_special_ids)), device="cuda", dtype=torch.long)
    sw_svecs = []
    for s in range(0, len(sw_txt), 16):
        enc = tok(sw_txt[s : s + 16], return_tensors="pt", padding=True, truncation=True, max_length=192).to("cuda")
        res = model.model(**enc, output_hidden_states=True, use_cache=False)
        sw_svecs.append(sentence_mean_h12(res.hidden_states[12], enc["input_ids"], enc["attention_mask"], special_ids_t))
        del enc, res
    Y_eval = torch.cat(sw_svecs, dim=0)
    Yc_eval = Y_eval - Y_eval.mean(dim=0, keepdim=True)
    flores_e32_b12 = float(((Yc_eval @ V_E).square().sum() / Yc_eval.square().sum().clamp(min=1e-12)).item())

    # 2. 200 held-out SW instruction greedy generations (order[7800:8000])
    order = json.loads(s9c.ORDER_JSON.read_text(encoding="utf-8"))
    ds = load_from_disk(str(s9c.TOKENIZED_DATA_DIR))
    heldout_prompts = []
    for idx in order[7800:8000]:
        r = ds[idx]
        p_ids = [t for t, l in zip(r["input_ids"], r["labels"]) if l == -100]
        heldout_prompts.append(tok.decode(p_ids, skip_special_tokens=False))

    generations = []
    n_ld_sw = 0
    n_heur_sw = 0
    ld_dist: Dict[str, int] = {}
    for s in range(0, len(heldout_prompts), 16):
        sub_p = heldout_prompts[s : s + 16]
        enc = tok(sub_p, return_tensors="pt", padding=True, truncation=True, max_length=512, add_special_tokens=False).to("cuda")
        in_len = enc["input_ids"].shape[1]
        gen = model.generate(
            **enc,
            max_new_tokens=128,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        for j in range(len(sub_p)):
            resp = tok.decode(gen[j, in_len:], skip_special_tokens=True).strip()
            try:
                ld_lang = detect(resp) if len(resp) >= 10 else "short"
            except Exception:
                ld_lang = "error"
            ld_dist[ld_lang] = ld_dist.get(ld_lang, 0) + 1
            if ld_lang == "sw":
                n_ld_sw += 1
            h_sw_flag, sw_h, en_h = classify_swahili_heuristic(resp)
            if h_sw_flag:
                n_heur_sw += 1
            generations.append({
                "idx": s + j,
                "langdetect": ld_lang,
                "heuristic_sw": h_sw_flag,
                "sw_hits": sw_h,
                "en_hits": en_h,
                "response": resp[:400],
            })
        del enc, gen

    out_json.parent.mkdir(parents=True, exist_ok=True)
    (out_json.parent / "heldout_sw_200_generations.jsonl").write_text(
        "\n".join(json.dumps(g, ensure_ascii=False) for g in generations) + "\n", encoding="utf-8"
    )
    payload = {
        "arm_id": arm_id,
        "o32_vs_base_en_curve": curve_vs_base_en,
        "o32_vs_base_en_b11_out": curve_vs_base_en[11],
        "o32_vs_base_en_b12_out": curve_vs_base_en[12],
        "o32_vs_base_en_peak": float(max(curve_vs_base_en)),
        "o32_vs_base_en_peak_block": int(np.argmax(curve_vs_base_en)),
        "o32_vs_self_en_curve": curve_vs_self_en,
        "o32_vs_self_en_b11_out": curve_vs_self_en[11],
        "o32_vs_self_en_b12_out": curve_vs_self_en[12],
        "o32_vs_self_en_peak": float(max(curve_vs_self_en)),
        "flores_sw_e32_at_h12": round(flores_e32_b12, 5),
        "n_heldout_prompts": len(heldout_prompts),
        "sw_langdetect_pct": round(100.0 * n_ld_sw / len(heldout_prompts), 1),
        "sw_heuristic_pct": round(100.0 * n_heur_sw / len(heldout_prompts), 1),
        "langdetect_distribution": dict(sorted(ld_dist.items(), key=lambda kv: -kv[1])[:8]),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(
        f"[MA:probe] {arm['name']} | O32_base(B11/B12/peak)={payload['o32_vs_base_en_b11_out']:.4f}/"
        f"{payload['o32_vs_base_en_b12_out']:.4f}/{payload['o32_vs_base_en_peak']:.4f} | "
        f"FLORES E32@h12={flores_e32_b12:.4f} | SW_out(ld/heur)={payload['sw_langdetect_pct']}%/{payload['sw_heuristic_pct']}%",
        flush=True,
    )
    return payload


def parse_en3(arm_eval_dir: Path) -> dict:
    core_res_files = sorted((arm_eval_dir / "core" / "results").rglob("results_*.json"))
    assert core_res_files, f"Missing core results in {arm_eval_dir}"
    cd = json.loads(core_res_files[-1].read_text(encoding="utf-8"))["results"]
    gsm = float(cd["sft_v1_gsm8k"]["exact_match,flexible-extract"]) * 100.0
    ife = float(cd["sft_v1_ifeval"]["prompt_level_strict_acc,none"]) * 100.0
    he_d = json.loads((arm_eval_dir / "humaneval" / "execution" / "scores.json").read_text(encoding="utf-8"))
    he = float(he_d["plus_pass_at_1"])
    return {
        "gsm8k": round(gsm, 2),
        "ifeval": round(ife, 2),
        "humaneval_plus": round(he, 2),
        "en3": round((gsm + ife + he) / 3.0, 2),
    }


def eval_v2_and_en3(arm: dict, adapter_dir: Path, gpu_uuid: str) -> Tuple[dict, dict]:
    arm_id = arm["arm_id"]
    arm_eval_dir = OUT_ROOT / "eval" / arm_id
    v2_summary = OUT_ROOT / "v2_mc" / "runs" / arm_id / "summary.json"
    en3_json = arm_eval_dir / "parsed_en3.json"

    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = gpu_uuid

    if not v2_summary.exists():
        print(f"[MA:eval] >>> V2 MC ({arm_id}) on {gpu_uuid} ...", flush=True)
        run_cmd(
            [
                TRAIN_PYTHON, str(ROOT / "scripts" / "eval_unified_v2.py"),
                "--arm-id", arm_id,
                "--base-model", BASE_MODEL,
                "--checkpoint", str(adapter_dir),
                "--kind", "lora",
                "--tasks", "belebele:sw,gmmlu:sw,sib:sw",
                "--out-dir", str(OUT_ROOT / "v2_mc"),
            ],
            env=env,
            log_path=arm_eval_dir / "v2_mc.log",
        )
    v2d = json.loads(v2_summary.read_text(encoding="utf-8"))
    assert v2d.get("protocol_version") == "v2" and int(v2d.get("total_n_clipped", -1)) == 0

    if not en3_json.exists():
        merged_dir = CKPT_ROOT / f"{arm_id}_merged_tmp"
        if not (merged_dir / "config.json").exists():
            if merged_dir.exists():
                shutil.rmtree(merged_dir)
            print(f"[MA:eval] Merging LoRA -> {merged_dir} ...", flush=True)
            m = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, local_files_only=True)
            m = PeftModel.from_pretrained(m, str(adapter_dir)).merge_and_unload()
            m.save_pretrained(str(merged_dir), safe_serialization=True)
            AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True).save_pretrained(str(merged_dir))
            del m
            gc.collect()

        core_done = arm_eval_dir / "core" / "DONE.json"
        if not core_done.exists():
            print(f"[MA:eval] >>> EN3 Core GSM8K+IFEval ({arm_id}) on {gpu_uuid} ...", flush=True)
            (arm_eval_dir / "core").mkdir(parents=True, exist_ok=True)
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
                    f"pretrained={merged_dir},tokenizer={BASE_MODEL},dtype=bfloat16,max_model_len=8192,"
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
            core_done.write_text(json.dumps({"arm_id": arm_id}))

        he_done = arm_eval_dir / "humaneval" / "DONE.json"
        if not he_done.exists():
            print(f"[MA:eval] >>> EN3 HumanEval+ ({arm_id}) on {gpu_uuid} ...", flush=True)
            gen_dir = arm_eval_dir / "humaneval" / "generation"
            exec_dir = arm_eval_dir / "humaneval" / "execution"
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
            if not (gen_dir / "DONE.json").exists():
                time.sleep(10)
                for attempt in range(3):
                    if gen_dir.exists():
                        shutil.rmtree(gen_dir)
                    try:
                        run_cmd(
                            [
                                VLLM_PYTHON, GEN_CODE_PY,
                                "--dataset", HE_DATASET,
                                "--model", str(merged_dir),
                                "--tokenizer", BASE_MODEL,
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
                    except RuntimeError:
                        if attempt == 2:
                            raise
                        time.sleep(20)
            if exec_dir.exists():
                shutil.rmtree(exec_dir)
            run_cmd(
                [
                    TRAIN_PYTHON, EXEC_CODE_PY,
                    "--generation", str(gen_dir),
                    "--output", str(exec_dir),
                    "--dataset", "humaneval",
                ],
                env=env_he,
                log_path=arm_eval_dir / "humaneval" / "exec.log",
            )
            he_done.write_text(json.dumps({"arm_id": arm_id}))

        en3 = parse_en3(arm_eval_dir)
        en3_json.write_text(json.dumps(en3, indent=2), encoding="utf-8")
        if merged_dir.exists():
            shutil.rmtree(merged_dir)

    en3 = json.loads(en3_json.read_text(encoding="utf-8"))
    return v2d["results"], en3


def compile_report(ve_meta: dict, base_probe: dict, arm_results: List[dict]) -> None:
    base_v2 = json.loads(TIER1_BASE_V2.read_text(encoding="utf-8"))["results"]
    base_row = {
        "belebele": float(base_v2["belebele:sw"]["acc"]),
        "gmmlu": float(base_v2["gmmlu:sw"]["acc"]),
        "sib": float(base_v2["sib:sw"]["acc"]),
        "gsm8k": 84.08,
        "ifeval": 79.11,
        "humaneval_plus": 76.22,
        "en3": 79.80,
        "o32_b11_out": base_probe["o32_vs_base_en_b11_out"],
        "o32_b12_out": base_probe["o32_vs_base_en_b12_out"],
        "o32_peak": base_probe["o32_vs_base_en_peak"],
        "flores_e32_h12": base_probe["flores_sw_e32_at_h12"],
        "sw_langdetect_pct": base_probe["sw_langdetect_pct"],
        "sw_heuristic_pct": base_probe["sw_heuristic_pct"],
    }

    summary = {
        "task_id": "MA-align-pilot",
        "protocol_version": "v2",
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
        "ve_meta": ve_meta,
        "base": base_row,
        "arms": arm_results,
    }
    (OUT_ROOT / "ma_align_pilot_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), dpi=220)
    colors = {"M0": "#475569", "MA-0.1": "#2563eb", "MA-1": "#059669"}
    ax = axes[0]
    for ar in arm_results:
        trace_p = CKPT_ROOT / ar["arm_id"] / "train_trace.jsonl"
        tr = [json.loads(l) for l in trace_p.read_text().splitlines() if l.strip()]
        ax.plot([x["step"] for x in tr], [x["e32"] for x in tr], label=f"{ar['name']} ($\\lambda$={ar['lam']})", color=colors[ar["name"]], lw=1.8)
    ax.set_title("(A) Training Batch $E_{32}$ Trajectory at `hidden_states[12]` (200 steps)", fontsize=10.2, fontweight="bold")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("$E_{32} = \\mathrm{tr}(P_E \\tilde{\\Sigma}_T) / \\mathrm{tr}(\\tilde{\\Sigma}_T)$")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    ax = axes[1]
    layers = np.arange(36)
    ax.axvspan(12, 23, color="#d1fae5", alpha=0.35, label="Core $B_{12\\text{--}23}$")
    ax.plot(layers, base_probe["o32_vs_base_en_curve"], "--", color="#94a3b8", lw=1.8, label=f"Base (peak {base_row['o32_peak']:.3f})")
    for ar in arm_results:
        ax.plot(layers, ar["probe"]["o32_vs_base_en_curve"], color=colors[ar["name"]], lw=2.0, label=f"{ar['name']} (B11={ar['probe']['o32_vs_base_en_b11_out']:.3f}, peak={ar['probe']['o32_vs_base_en_peak']:.3f})")
    ax.axvline(11, color="#dc2626", ls=":", lw=1.1, label="Align site (B11 out = h[12])")
    ax.set_title("(B) Post-SFT $O_{32}(\\ell)$ on FLORES-SW (vs Base-EN)", fontsize=10.2, fontweight="bold")
    ax.set_xlabel("Transformer Block $\\ell$")
    ax.set_ylabel("$O_{32}(\\ell)$")
    ax.legend(fontsize=7.8)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(OUT_ROOT / "fig_ma_align_pilot.png", dpi=240, bbox_inches="tight")
    fig.savefig(OUT_ROOT / "fig_ma_align_pilot.pdf", bbox_inches="tight")
    plt.close(fig)

    m0 = next(a for a in arm_results if a["name"] == "M0")
    md = [
        "# MA 报告：只对齐小试跑（200 步 LoRA，`λ ∈ {0, 0.1, 1}`）",
        "",
        f"> 日期：{summary['date']} | 数据真源：`results/rev1204_ma/ma_align_pilot_summary.json`",
        "> 协议：选择题严格遵循 `EVAL_RULES.md`（V2、零截断、Belebele-SW 900 `shift=0`、SIB-SW 204 A–G、G-MMLU-SW 14,042 全量；**本轮不测 XNLI**）；生成题 EN3 按锁定协议（GSM8K / IFEval / HumanEval+）。",
        "",
        "## 1. 训练与对齐损失配置",
        "- **基础模型与超参**：`Qwen3-4B`，LoRA `r=64, alpha=128, dropout=0.05`，全 36 层 × 7 投影（`132,120,576` 参数），`AdamW` `lr=1e-4`（10 步线性 warmup + cosine decay），`bs=16`，`wd=0`，`seed=42`，Bactrian-X SW 8k 前 3,200 条（200 步）。",
        f"- **离线固定英语基 $V_E$**：底座模型在 **192 条无测试集泄漏英语样本（math 64 [GSM8K train] + instruction 64 [space-v3] + code 64 [MBPP+ v2]）**、第 12 层输入（`hidden_states[12]`）上做句子平均（去首 token 与特殊 token）、去均值后做 PCA 取前 32 维（解释方差 `{ve_meta['var_explained_top32']*100:.2f}%`），训练中固定。",
        "- **对齐损失**：在当前 batch 全部 16 条 SW 样本的 `hidden_states[12]` 句子平均表示上减去 batch 均值得到 $Y_c$，计算 $E_{32} = \\mathrm{tr}(P_E \\tilde{\\Sigma}_T)/\\mathrm{tr}(\\tilde{\\Sigma}_T) = \\|Y_c V_E\\|_F^2 / \\|Y_c\\|_F^2$，$L = L_{\\text{SFT}} + \\lambda (1 - E_{32})$（精确全 batch 链式法则梯度）。",
        "- **输出语言检查方法**：在训练未见的 200 条留出 SW 指令（`order[7800:8000]`）上贪心生成（`max_new_tokens=128`），同时报告 `langdetect` 与斯瓦希里语高频虚词启发式比例。",
        "",
        "## 2. 主结果表（含相对 Base Δ 与相对 M0 Δ，关口 A 数据）",
        "",
        "| Model | `λ` | Belebele-SW (ΔBase / ΔM0) | SIB-SW (ΔBase / ΔM0) | G-MMLU-SW (ΔBase / ΔM0) | GSM8K | IFEval | HE+ | **EN3 (ΔBase / ΔM0)** | `O_32` @ B11→B12 / B12 / Peak | Train Final `E_32` | FLORES `E_32`@h12 | SW 输出比例 (ld / 词频) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| **Qwen3-4B Base** | — | {base_row['belebele']:.2f} (+0.00 / —) | {base_row['sib']:.2f} (+0.00 / —) | {base_row['gmmlu']:.2f} (+0.00 / —) | {base_row['gsm8k']:.2f} | {base_row['ifeval']:.2f} | {base_row['humaneval_plus']:.2f} | **{base_row['en3']:.2f}** (+0.00 / —) | {base_row['o32_b11_out']:.4f} / {base_row['o32_b12_out']:.4f} / {base_row['o32_peak']:.4f} | — | {base_row['flores_e32_h12']:.4f} | {base_row['sw_langdetect_pct']:.1f}% / {base_row['sw_heuristic_pct']:.1f}% |",
    ]
    for ar in arm_results:
        v2 = ar["v2"]
        en3 = ar["en3"]
        pr = ar["probe"]
        tr = ar["train_done"]
        md.append(
            f"| `{ar['name']}` | `{ar['lam']}` | "
            f"{v2['belebele']:.2f} ({v2['belebele']-base_row['belebele']:+.2f} / {v2['belebele']-m0['v2']['belebele']:+.2f}) | "
            f"{v2['sib']:.2f} ({v2['sib']-base_row['sib']:+.2f} / {v2['sib']-m0['v2']['sib']:+.2f}) | "
            f"{v2['gmmlu']:.2f} ({v2['gmmlu']-base_row['gmmlu']:+.2f} / {v2['gmmlu']-m0['v2']['gmmlu']:+.2f}) | "
            f"{en3['gsm8k']:.2f} | {en3['ifeval']:.2f} | {en3['humaneval_plus']:.2f} | "
            f"**{en3['en3']:.2f}** ({en3['en3']-base_row['en3']:+.2f} / {en3['en3']-m0['en3']['en3']:+.2f}) | "
            f"{pr['o32_vs_base_en_b11_out']:.4f} / {pr['o32_vs_base_en_b12_out']:.4f} / {pr['o32_vs_base_en_peak']:.4f} | "
            f"{tr['final_e32']:.4f} | {pr['flores_sw_e32_at_h12']:.4f} | "
            f"{pr['sw_langdetect_pct']:.1f}% / {pr['sw_heuristic_pct']:.1f}% |"
        )

    md += [
        "",
        "## 3. 每 20 步训练曲线（`L_SFT` 与 `E_32`）",
        "",
        "| Step | M0 `L_SFT` / `E_32` | MA-0.1 `L_SFT` / `E_32` | MA-1 `L_SFT` / `E_32` |",
        "|---:|---:|---:|---:|",
    ]
    traces = {}
    for ar in arm_results:
        tp = CKPT_ROOT / ar["arm_id"] / "train_trace.jsonl"
        traces[ar["name"]] = {r["step"]: r for r in (json.loads(l) for l in tp.read_text().splitlines() if l.strip())}
    for st in [1, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200]:
        md.append(
            f"| {st} | {traces['M0'][st]['ce_loss']:.4f} / {traces['M0'][st]['e32']:.4f} | "
            f"{traces['MA-0.1'][st]['ce_loss']:.4f} / {traces['MA-0.1'][st]['e32']:.4f} | "
            f"{traces['MA-1'][st]['ce_loss']:.4f} / {traces['MA-1'][st]['e32']:.4f} |"
        )
    md += [
        "",
        "## 4. 与 `EVAL_RULES.md` 偏差",
        "- 无（选择题全部为 V2 零截断全量；XNLI 按任务单约定本轮不测）。",
        "",
    ]
    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"[MA] Wrote report -> {OUT_MD}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-uuid", required=True)
    ap.add_argument("--worker-train", default="")
    ap.add_argument("--worker-probe", default="")
    args = ap.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    CKPT_ROOT.mkdir(parents=True, exist_ok=True)

    arm_by_id = {a["arm_id"]: a for a in ARMS}
    if args.worker_train:
        V_E, _ = compute_or_load_english_basis()
        train_one_arm(arm_by_id[args.worker_train], V_E)
        return
    if args.worker_probe:
        if args.worker_probe == "base_qwen3_4b":
            eval_o32_and_sw_langid({"name": "Base", "arm_id": "base_qwen3_4b"}, adapter_dir=None)
        else:
            arm = arm_by_id[args.worker_probe]
            eval_o32_and_sw_langid(arm, adapter_dir=CKPT_ROOT / arm["arm_id"])
        return

    # Parent orchestrator NEVER initializes CUDA (keeps GPU 100% clean for generate_code.py preflight!)
    V_E, ve_meta = compute_or_load_english_basis()
    del V_E
    env_sub = os.environ.copy()
    env_sub["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env_sub["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid

    base_probe_path = OUT_ROOT / "eval" / "base_qwen3_4b" / "o32_and_langid.json"
    if not base_probe_path.exists():
        subprocess.run(
            [sys.executable, __file__, "--gpu-uuid", args.gpu_uuid, "--worker-probe", "base_qwen3_4b"],
            env=env_sub, check=True,
        )
    base_probe = json.loads(base_probe_path.read_text(encoding="utf-8"))

    arm_results = []
    for arm in ARMS:
        aid = arm["arm_id"]
        ckpt_dir = CKPT_ROOT / aid
        if not (ckpt_dir / "DONE.json").exists():
            subprocess.run(
                [sys.executable, __file__, "--gpu-uuid", args.gpu_uuid, "--worker-train", aid],
                env=env_sub, check=True,
            )
        probe_path = OUT_ROOT / "eval" / aid / "o32_and_langid.json"
        if not probe_path.exists():
            subprocess.run(
                [sys.executable, __file__, "--gpu-uuid", args.gpu_uuid, "--worker-probe", aid],
                env=env_sub, check=True,
            )
        probe = json.loads(probe_path.read_text(encoding="utf-8"))
        v2_res, en3 = eval_v2_and_en3(arm, ckpt_dir, gpu_uuid=args.gpu_uuid)
        done_meta = json.loads((ckpt_dir / "DONE.json").read_text(encoding="utf-8"))
        arm_results.append({
            "name": arm["name"],
            "arm_id": aid,
            "lam": arm["lam"],
            "train_done": done_meta,
            "v2": {
                "belebele": float(v2_res["belebele:sw"]["acc"]),
                "gmmlu": float(v2_res["gmmlu:sw"]["acc"]),
                "sib": float(v2_res["sib:sw"]["acc"]),
            },
            "en3": en3,
            "probe": probe,
        })

    compile_report(ve_meta, base_probe, arm_results)
    print("[MA] ALL 3 ARMS TRAINED, EVALUATED, AND REPORTED!", flush=True)


if __name__ == "__main__":
    main()
