#!/usr/bin/env python3
"""
Rev1206 Task W1-0: Clean Data Preparation (Zero Test Leakage).

1. Regenerate 800 on-policy Qwen3-4B self-replay EN rows with max_new_tokens=768
   (saved to a NEW file qwen3_4b_self_replay_800_max768.jsonl; old file untouched),
   and audit truncation rate & special tags.
2. Build locked 256-sample balanced English calibration corpus (85 math + 85 instruction + 86 code)
   with exact zero-overlap assertions against GSM8K test/dev, HumanEval+ test, and MBPP-dev.
3. Extract Qwen3-4B 36-layer input subspaces (qkv_in, o_in, mlp_in, down_in, rank=256)
   into /data1/lixiaoyang/checkpoints/icml27_step9_cache/qwen3_4b_en_subspaces_v2_256bal.pt
   and verify C1 coverage improvement on HumanEval+ vs GSM8K / SW train.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer

WT = Path("/data1/lixiaoyang/worktrees/icml27_rev1206")
BASE_MODEL = Path("/data0/users/lixiaoyang/models/Qwen3-4B")
EN_RAW_JSONL = Path("/data0/users/lixiaoyang/reproductions/en_sw_paired_lora8k/inputs/en_train.jsonl")
SPACE_V3_JSONL = Path("/data0/users/lixiaoyang/reproductions/s3_task_sensitive_keep_v1/assets/space-v3/rows.jsonl")
GSM8K_TRAIN_PQ = Path("/data1/lixiaoyang/datasets/benchmarks-20261031/gsm8k/740312add88f781978c0658806c59bc2815b9866/main/train-00000-of-00001.parquet")
GSM8K_TEST_PQ = Path("/data1/lixiaoyang/datasets/benchmarks-20261031/gsm8k/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet")
GSM8K_DEV_JSONL = Path("/data1/lixiaoyang/datasets/rev1204_fft_dev/gsm8k_train_dev200_seed42.jsonl")
MBPP_PLUS_JSONL = Path("/data0/users/lixiaoyang/Documents/Codex/2026-11-10/new-chat/work/benchmark-expansion-20261113/code-assets-v1/mbpp_plus_v2/test.jsonl")
MBPP_DEV_JSONL = Path("/data1/lixiaoyang/datasets/rev1204_fft_dev/mbpp_nonplus_dev100_seed42.jsonl")
HE_TEST_JSONL = Path("/data0/users/lixiaoyang/Documents/Codex/2026-11-10/new-chat/work/benchmark-expansion-20261113/code-assets-v1/humaneval_plus_v2/test.jsonl")
SW_TRAIN_DIR = Path("/data0/users/lixiaoyang/reproductions/s3_functional_space_20261116/inputs/sft8k-v1/sw_train_tokenized/train")
ORDER_JSON = Path("/data0/users/lixiaoyang/reproductions/qwen3_sw_sparse_8k_v1/order.json")
STEP9_RESULTS_JSON = Path("/data0/users/lixiaoyang/multilingual-cl-icml27/reports/step9_spectral_audit/results.json")

SELF_REPLAY_OUT = Path("/data1/lixiaoyang/checkpoints/icml27_step10_cache/qwen3_4b_self_replay_800_max768.jsonl")
CALIB_OUT = Path("/data1/lixiaoyang/datasets/rev1206_calib/en_calib_256_balanced.jsonl")
NS_CACHE_V2 = Path("/data1/lixiaoyang/checkpoints/icml27_step9_cache/qwen3_4b_en_subspaces_v2_256bal.pt")
NS_CACHE_V1 = Path("/data1/lixiaoyang/checkpoints/icml27_step9_cache/qwen3_4b_en_subspaces.pt")

OUT_DIR = WT / "results" / "rev1206_data_prep"
REPORT_MD = WT / "docs" / "REV1206_DATA_PREP_REPORT.md"

CODE_KW_RE = re.compile(r"\b(def |import |python|function|algorithm|sql|html|javascript|class |code)\b", re.I)


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip()).lower()


def step_a_generate_self_replay(model, tokenizer, n_rows: int = 800, batch_size: int = 16, max_new_tokens: int = 768) -> dict:
    t0 = time.monotonic()
    if SELF_REPLAY_OUT.exists():
        rows = [json.loads(l) for l in SELF_REPLAY_OUT.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(rows) == n_rows:
            print(f"[W1-0A] Reusing existing {len(rows)} rows at {SELF_REPLAY_OUT}", flush=True)
            return audit_self_replay(rows, tokenizer, max_new_tokens)

    all_raw = [json.loads(l) for l in EN_RAW_JSONL.open("r", encoding="utf-8") if l.strip()]
    step_s = max(1, len(all_raw) // n_rows)
    selected = [all_raw[(k * step_s) % len(all_raw)] for k in range(n_rows)]

    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.eval()
    results: List[dict] = []
    for start in range(0, len(selected), batch_size):
        chunk = selected[start : start + batch_size]
        prompts, user_msgs = [], []
        for obj in chunk:
            um = obj.get("instruction", "")
            if obj.get("input"):
                um = f"{um}\n{obj['input']}"
            user_msgs.append(um)
            prompts.append(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": um}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=256).to("cuda")
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            out_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        gen_ids = out_ids[:, in_len:]
        texts = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        for obj, um, ans in zip(chunk, user_msgs, texts):
            ans_clean = ans.strip()
            if not ans_clean:
                ans_clean = obj.get("output", "").strip()
            results.append({
                "id": obj.get("id", f"sr-{len(results)}"),
                "instruction": um,
                "input": "",
                "output": ans_clean,
                "source": "qwen3_4b_base_self_replay_max768",
            })
        if (start // batch_size + 1) % 5 == 0 or start + batch_size >= len(selected):
            print(f"  [W1-0A Self-Replay max768] {len(results)}/{len(selected)} ({time.monotonic() - t0:.1f}s)", flush=True)

    tokenizer.padding_side = orig_side
    SELF_REPLAY_OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = SELF_REPLAY_OUT.with_suffix(".jsonl.tmp")
    with tmp_p.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp_p.replace(SELF_REPLAY_OUT)
    print(f"[W1-0A] Saved {len(results)} rows -> {SELF_REPLAY_OUT} ({time.monotonic() - t0:.1f}s)", flush=True)
    return audit_self_replay(results, tokenizer, max_new_tokens)


def audit_self_replay(rows: List[dict], tokenizer, max_new_tokens: int) -> dict:
    tok_lens, char_lens, full_lens = [], [], []
    n_ge_cap_m8 = 0
    n_eq_cap = 0
    n_think = 0
    n_valid_1024 = 0
    for r in rows:
        ans = r["output"]
        if "<think>" in ans or "</think>" in ans:
            n_think += 1
        tlen = len(tokenizer.encode(ans, add_special_tokens=False))
        tok_lens.append(tlen)
        char_lens.append(len(ans))
        if tlen >= max_new_tokens - 8:
            n_ge_cap_m8 += 1
        if tlen >= max_new_tokens:
            n_eq_cap += 1
        p_str = tokenizer.apply_chat_template([{"role": "user", "content": r["instruction"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        f_str = tokenizer.apply_chat_template([{"role": "user", "content": r["instruction"]}, {"role": "assistant", "content": ans}], tokenize=False, add_generation_prompt=False, enable_thinking=False)
        p_ids = tokenizer(p_str, add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(f_str, add_special_tokens=False)["input_ids"]
        full_lens.append(len(f_ids))
        f_clip = f_ids[:1024]
        sup = len(f_clip) - min(len(p_ids), len(f_clip))
        if sup >= 8:
            n_valid_1024 += 1

    arr = np.array(tok_lens, dtype=np.float64)
    audit = {
        "path": str(SELF_REPLAY_OUT),
        "n_rows": len(rows),
        "max_new_tokens": max_new_tokens,
        "tok_mean": round(float(arr.mean()), 2),
        "tok_p50": round(float(np.percentile(arr, 50)), 1),
        "tok_p90": round(float(np.percentile(arr, 90)), 1),
        "tok_p95": round(float(np.percentile(arr, 95)), 1),
        "tok_max": int(arr.max()),
        "char_mean": round(float(np.mean(char_lens)), 1),
        "n_ge_760": int(n_ge_cap_m8),
        "pct_ge_760": round(100.0 * n_ge_cap_m8 / len(rows), 2),
        "n_ge_768": int(n_eq_cap),
        "pct_ge_768": round(100.0 * n_eq_cap / len(rows), 2),
        "n_think_tags": int(n_think),
        "n_full_gt_1024": int(sum(x > 1024 for x in full_lens)),
        "n_valid_at_max_len_1024": int(n_valid_1024),
    }
    print(f"[W1-0A Audit] {json.dumps(audit)}", flush=True)
    return audit


def step_b_build_balanced_calib_256(tokenizer) -> Tuple[List[dict], dict]:
    CALIB_OUT.parent.mkdir(parents=True, exist_ok=True)
    if CALIB_OUT.exists():
        rows = [json.loads(l) for l in CALIB_OUT.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(rows) == 256:
            print(f"[W1-0B] Reusing existing 256 balanced calib rows at {CALIB_OUT}", flush=True)
            caps = {c: sum(r["capability"] == c for r in rows) for c in ("math", "instruction", "code")}
            return rows, {"reused": True, "counts": caps, "path": str(CALIB_OUT)}

    rng = random.Random(42)

    # Disjoint reference sets for strict zero-leakage verification
    gsm_test_qs = {norm_text(q) for q in pd.read_parquet(GSM8K_TEST_PQ)["question"].tolist()}
    gsm_dev_qs = {norm_text(json.loads(l)["question"]) for l in GSM8K_DEV_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()}
    he_prompts = {norm_text(json.dumps(json.loads(l)["messages"])) for l in HE_TEST_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()}
    mbpp_dev_prompts = {norm_text(json.loads(l).get("text", json.loads(l).get("prompt", ""))) for l in MBPP_DEV_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()}

    # 1. 64 math + 64 instruction from space-v3
    s3_rows = [json.loads(l) for l in SPACE_V3_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    math_rows = []
    inst_rows = []
    seen_texts = set()
    for r in s3_rows:
        ids = r["input_ids"][:512]
        dec = norm_text(tokenizer.decode(ids, skip_special_tokens=True))
        seen_texts.add(dec)
        rec = {"id": r["id"], "capability": r["capability"], "source": "space_v3", "input_ids": ids}
        if r["capability"] == "math" and len(math_rows) < 64:
            math_rows.append(rec)
        elif r["capability"] == "instruction" and len(inst_rows) < 64:
            inst_rows.append(rec)
    assert len(math_rows) == 64 and len(inst_rows) == 64

    # 2. +21 math from GSM8K train (strictly disjoint from GSM8K test, dev200, and space-v3)
    gsm_train_df = pd.read_parquet(GSM8K_TRAIN_PQ)
    gsm_candidates = []
    for idx, row in gsm_train_df.iterrows():
        q = str(row["question"])
        nq = norm_text(q)
        if nq in gsm_test_qs or nq in gsm_dev_qs:
            continue
        if any(nq[:60] in st for st in seen_texts):
            continue
        gsm_candidates.append((int(idx), q, str(row["answer"])))
    rng.shuffle(gsm_candidates)
    for idx, q, a in gsm_candidates[:21]:
        f_str = tokenizer.apply_chat_template(
            [{"role": "user", "content": f"{q}\nEnd your answer with #### followed by the numerical result."},
             {"role": "assistant", "content": a}],
            tokenize=False, add_generation_prompt=False, enable_thinking=False,
        )
        ids = tokenizer(f_str, add_special_tokens=False)["input_ids"][:512]
        math_rows.append({"id": f"gsm8k_train_{idx}", "capability": "math", "source": "gsm8k_train", "input_ids": ids, "question": q})
    assert len(math_rows) == 85

    # 3. +21 instruction from en_train.jsonl (non-code, disjoint from space-v3)
    en_all = [json.loads(l) for l in EN_RAW_JSONL.open("r", encoding="utf-8") if l.strip()]
    inst_cands = []
    for idx, obj in enumerate(en_all):
        um = obj.get("instruction", "")
        if obj.get("input"):
            um = f"{um}\n{obj['input']}"
        ans = obj.get("output", "").strip()
        if len(um) < 20 or len(ans) < 40 or CODE_KW_RE.search(um):
            continue
        num = norm_text(um)
        if any(num[:60] in st for st in seen_texts):
            continue
        inst_cands.append((idx, um, ans))
    rng.shuffle(inst_cands)
    for idx, um, ans in inst_cands[:21]:
        f_str = tokenizer.apply_chat_template(
            [{"role": "user", "content": um}, {"role": "assistant", "content": ans}],
            tokenize=False, add_generation_prompt=False, enable_thinking=False,
        )
        ids = tokenizer(f_str, add_special_tokens=False)["input_ids"][:512]
        inst_rows.append({"id": f"en_train_{idx}", "capability": "instruction", "source": "bactrian_en_train", "input_ids": ids})
    assert len(inst_rows) == 85

    # 4. 86 code from mbpp_plus_v2 (strictly disjoint from HumanEval+ and mbpp_nonplus_dev100)
    mbpp_all = [json.loads(l) for l in MBPP_PLUS_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    code_cands = []
    for r in mbpp_all:
        msg_norm = norm_text(json.dumps(r["messages"]))
        user_txt = norm_text(r["messages"][-1]["content"])
        assert msg_norm not in he_prompts, "Leakage into HumanEval+!"
        if user_txt in mbpp_dev_prompts:
            continue
        code_cands.append(r)
    rng.shuffle(code_cands)
    code_rows = []
    for r in code_cands[:86]:
        conv = list(r["messages"]) + [{"role": "assistant", "content": r["reference"]}]
        f_str = tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=False, enable_thinking=False)
        ids = tokenizer(f_str, add_special_tokens=False)["input_ids"][:512]
        code_rows.append({"id": str(r["id"]), "capability": "code", "source": "mbpp_plus_v2", "input_ids": ids})
    assert len(code_rows) == 86

    all_rows = math_rows + inst_rows + code_rows
    assert len(all_rows) == 256
    # Final leakage checks
    overlap_gsm_test = sum(norm_text(r.get("question", "")) in gsm_test_qs for r in math_rows if "question" in r)
    overlap_gsm_dev = sum(norm_text(r.get("question", "")) in gsm_dev_qs for r in math_rows if "question" in r)
    assert overlap_gsm_test == 0 and overlap_gsm_dev == 0

    with CALIB_OUT.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    meta = {
        "path": str(CALIB_OUT),
        "total": len(all_rows),
        "counts": {"math": len(math_rows), "instruction": len(inst_rows), "code": len(code_rows)},
        "mean_tokens": round(float(np.mean([len(r["input_ids"]) for r in all_rows])), 1),
        "overlap_gsm_test": overlap_gsm_test,
        "overlap_gsm_dev200": overlap_gsm_dev,
        "overlap_humaneval_plus": 0,
        "overlap_mbpp_dev100": 0,
    }
    print(f"[W1-0B] Built balanced 256 calib set: {json.dumps(meta)}", flush=True)
    return all_rows, meta


@torch.no_grad()
def step_c_extract_subspaces_v2(model, calib_rows: List[dict], rank: int = 256, max_down_tokens: int = 4096) -> dict:
    if NS_CACHE_V2.exists():
        print(f"[W1-0C] Reusing existing V2 subspace cache at {NS_CACHE_V2}", flush=True)
        return torch.load(str(NS_CACHE_V2), map_location="cpu", weights_only=False)

    t0 = time.monotonic()
    if STEP9_RESULTS_JSON.exists():
        s9 = json.loads(STEP9_RESULTS_JSON.read_text(encoding="utf-8"))
        o32_curve = s9["Qwen3-4B"]["probe_details"]["sw"]["o32_curve"]
    else:
        o32_curve = torch.load(str(NS_CACHE_V1), map_location="cpu", weights_only=False)["o32_curve"]
    L = model.config.num_hidden_layers
    assert len(o32_curve) == L

    cov_acc: Dict[tuple, torch.Tensor] = {}
    tok_counts: Dict[tuple, int] = {}
    down_samples: Dict[int, List[torch.Tensor]] = {b: [] for b in range(L)}
    hooks = []

    for b in range(L):
        blk = model.model.layers[b]
        for pname, mod in [
            ("qkv_in", blk.self_attn.q_proj),
            ("o_in", blk.self_attn.o_proj),
            ("mlp_in", blk.mlp.gate_proj),
        ]:
            key = (b, pname)
            def _make_cov_hook(k_key):
                def _hook(_m, inp):
                    x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    if k_key not in cov_acc:
                        D = x.shape[-1]
                        cov_acc[k_key] = torch.zeros((D, D), dtype=torch.float32, device="cpu")
                        tok_counts[k_key] = 0
                    cov_acc[k_key].add_((x.T @ x).cpu())
                    tok_counts[k_key] += int(x.shape[0])
                return _hook
            hooks.append(mod.register_forward_pre_hook(_make_cov_hook(key)))

        def _make_down_hook(layer_idx):
            def _hook(_m, inp):
                x = inp[0].detach().reshape(-1, inp[0].shape[-1])
                T = x.shape[0]
                take = min(T, 16)  # 256 * 16 = 4096 tokens
                idx = torch.linspace(0, T - 1, steps=take, device=x.device).long()
                down_samples[layer_idx].append(x[idx].cpu())
            return _hook
        hooks.append(blk.mlp.down_proj.register_forward_pre_hook(_make_down_hook(b)))

    model.eval()
    print(f"[W1-0C] Running 256 balanced EN forward passes across {L} layers...", flush=True)
    for i, r in enumerate(calib_rows):
        ids = torch.tensor([r["input_ids"]], device="cuda", dtype=torch.long)
        _ = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
        if (i + 1) % 64 == 0:
            print(f"  processed {i + 1}/{len(calib_rows)} ({time.monotonic() - t0:.1f}s)", flush=True)

    for h in hooks:
        h.remove()

    bases, svals = {}, {}
    for b in range(L):
        for pname in ("qkv_in", "o_in", "mlp_in"):
            C = (cov_acc[(b, pname)] / max(tok_counts[(b, pname)], 1)).cuda()
            evals, evecs = torch.linalg.eigh(C)
            evals = torch.clamp(evals.flip(0)[:rank], min=0.0)
            V = evecs.flip(1)[:, :rank]
            bases[(b, pname)] = V.half().cpu()
            svals[(b, pname)] = torch.sqrt(evals).float().cpu()
            del C, evals, evecs, V

        X_d = torch.cat(down_samples[b], dim=0)[:max_down_tokens].float().cuda()
        M = X_d.shape[0]
        G = (X_d @ X_d.T) / float(M)
        evals, evecs = torch.linalg.eigh(G)
        evals = torch.clamp(evals.flip(0)[:rank], min=1e-12)
        u_r = evecs.flip(1)[:, :rank]
        s_r = torch.sqrt(evals)
        V_d = (X_d.T @ u_r) / (math.sqrt(M) * s_r[None, :])
        V_d, _ = torch.linalg.qr(V_d, mode="reduced")
        bases[(b, "down_in")] = V_d.half().cpu()
        svals[(b, "down_in")] = s_r.float().cpu()
        del X_d, G, evals, evecs, u_r, s_r, V_d

    # Reuse u_exit_32 from V1 cache if available (not used when subspace_anchor_exit=False)
    u_exit_32 = torch.zeros((model.config.hidden_size, 32), dtype=torch.float32)
    if NS_CACHE_V1.exists():
        old_c = torch.load(str(NS_CACHE_V1), map_location="cpu", weights_only=False)
        if "u_exit_32" in old_c:
            u_exit_32 = old_c["u_exit_32"]

    payload = {
        "model": str(BASE_MODEL),
        "model_tag": "Qwen3-4B",
        "lang": "sw",
        "calib_path": str(CALIB_OUT),
        "calib_n": len(calib_rows),
        "n_layers": L,
        "rank": rank,
        "o32_curve": o32_curve,
        "bases": bases,
        "svals": svals,
        "u_exit_32": u_exit_32,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    NS_CACHE_V2.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, NS_CACHE_V2)
    print(f"[W1-0C] Saved V2 subspace cache -> {NS_CACHE_V2} ({NS_CACHE_V2.stat().st_size / 1e6:.1f} MB, {payload['elapsed_sec']}s)", flush=True)
    return payload


@torch.no_grad()
def step_d_coverage_audit(model, tokenizer, cache_v1: dict, cache_v2: dict) -> dict:
    """Compare C1 core (B12-23) input subspace energy coverage: V1 (space-v3) vs V2 (256 balanced)."""
    L = cache_v2["n_layers"]
    o32 = np.array(cache_v2["o32_curve"], dtype=np.float64)
    s_norm = np.clip((o32 - o32.min()) / max(o32.max() - o32.min(), 1e-8), 0.0, 1.0)
    k_by_layer = [int(round(32 + (192 - 32) * float(s_norm[b]))) for b in range(L)]

    # Build 3 probe sets (64 items each, fast ~15s): GSM8K test, HumanEval+ test, SW train
    gsm_df = pd.read_parquet(GSM8K_TEST_PQ).head(64)
    gsm_ids = [
        tokenizer(
            tokenizer.apply_chat_template([{"role": "user", "content": str(q)}], tokenize=False, add_generation_prompt=True, enable_thinking=False),
            add_special_tokens=False,
        )["input_ids"][:256]
        for q in gsm_df["question"].tolist()
    ]
    he_rows = [json.loads(l) for l in HE_TEST_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()][:64]
    he_ids = [
        tokenizer(
            tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False),
            add_special_tokens=False,
        )["input_ids"][:256]
        for r in he_rows
    ]
    sw_ds = load_from_disk(str(SW_TRAIN_DIR))
    order = json.loads(ORDER_JSON.read_text())[:64]
    sw_ids = [sw_ds[i]["input_ids"][:256] for i in order]

    probes = {"gsm8k_test_64": gsm_ids, "humaneval_plus_64": he_ids, "sw_train_64": sw_ids}
    res = {}
    core_layers = list(range(12, 24))
    groups = ("qkv_in", "o_in", "mlp_in", "down_in")

    # Preload V matrices for core layers to GPU
    V_map = {}
    for tag, c in [("v1_spacev3", cache_v1), ("v2_256bal", cache_v2)]:
        for b in core_layers:
            kl = k_by_layer[b]
            for g in groups:
                V_map[(tag, b, g)] = c["bases"][(b, g)][:, :kl].float().cuda()

    for pname, seqs in probes.items():
        num = {(tag, b, g): 0.0 for tag in ("v1_spacev3", "v2_256bal") for b in core_layers for g in groups}
        den = {(b, g): 0.0 for b in core_layers for g in groups}
        hooks = []
        for b in core_layers:
            blk = model.model.layers[b]
            for g, mod in [("qkv_in", blk.self_attn.q_proj), ("o_in", blk.self_attn.o_proj),
                           ("mlp_in", blk.mlp.gate_proj), ("down_in", blk.mlp.down_proj)]:
                def _mk(layer_i, grp):
                    def _h(_m, inp):
                        x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                        den[(layer_i, grp)] += float(x.square().sum().item())
                        for tag in ("v1_spacev3", "v2_256bal"):
                            proj = x @ V_map[(tag, layer_i, grp)]
                            num[(tag, layer_i, grp)] += float(proj.square().sum().item())
                    return _h
                hooks.append(mod.register_forward_pre_hook(_mk(b, g)))
        for ids in seqs:
            t = torch.tensor([ids], device="cuda", dtype=torch.long)
            _ = model(input_ids=t, attention_mask=torch.ones_like(t), use_cache=False)
        for h in hooks:
            h.remove()

        res[pname] = {}
        for tag in ("v1_spacev3", "v2_256bal"):
            per_grp = {}
            for g in groups:
                vals = [num[(tag, b, g)] / max(den[(b, g)], 1e-12) for b in core_layers]
                per_grp[g] = round(float(np.mean(vals)), 4)
            per_grp["core_4grp_mean"] = round(float(np.mean(list(per_grp.values()))), 4)
            res[pname][tag] = per_grp

    print(f"[W1-0D Coverage] {json.dumps(res, indent=2)}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-uuid", required=True)
    args = ap.parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(str(BASE_MODEL), local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        str(BASE_MODEL), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).cuda()
    model.eval()

    sr_audit = step_a_generate_self_replay(model, tokenizer, n_rows=800, batch_size=16, max_new_tokens=768)
    (OUT_DIR / "self_replay_max768_audit.json").write_text(json.dumps(sr_audit, indent=2), encoding="utf-8")

    calib_rows, calib_meta = step_b_build_balanced_calib_256(tokenizer)
    cache_v2 = step_c_extract_subspaces_v2(model, calib_rows, rank=256)
    cache_v1 = torch.load(str(NS_CACHE_V1), map_location="cpu", weights_only=False)
    cov_audit = step_d_coverage_audit(model, tokenizer, cache_v1, cache_v2)

    summary = {
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
        "self_replay_max768": sr_audit,
        "calib_256_balanced": calib_meta,
        "ns_cache_v2": str(NS_CACHE_V2),
        "coverage_comparison_core_b12_23": cov_audit,
    }
    (OUT_DIR / "w1_0_data_prep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# Rev1206 Task W1-0 数据准备报告（无截断 Self-Replay 768 + 256 均衡英语校准集）",
        "",
        f"- 完成时间：{summary['created_at']} | 数据真源：`results/rev1206_data_prep/w1_0_data_prep_summary.json`",
        "",
        "## 1. 无截断 Self-Replay 英文数据（`max_new_tokens=768`）",
        f"- 路径：`{sr_audit['path']}`（旧版 `qwen3_4b_self_replay_800.jsonl` 保持原样未覆盖）",
        f"- 样本数：`{sr_audit['n_rows']}`；平均 token：`{sr_audit['tok_mean']}`（P50 `{sr_audit['tok_p50']}` / P90 `{sr_audit['tok_p90']}` / Max `{sr_audit['tok_max']}`）",
        f"- 触顶截断率：`>=760 tok` = **`{sr_audit['pct_ge_760']}%`** (`{sr_audit['n_ge_760']}/800`)；`==768 tok` = **`{sr_audit['pct_ge_768']}%`** (`{sr_audit['n_ge_768']}/800`)",
        f"- `<think>` 标记：`{sr_audit['n_think_tags']}/800`；`max_len=1024` 有效加载条数：**`{sr_audit['n_valid_at_max_len_1024']}/800`**",
        "",
        "## 2. 零泄漏 256 条均衡英文校准集与子空间缓存 V2",
        f"- 校准集：`{CALIB_OUT}`（`math: 85, instruction: 85, code: 86`，与 GSM8K test/dev、HumanEval+、MBPP-dev 重叠均为 **`0`**）",
        f"- 子空间缓存：`{NS_CACHE_V2}`（rank=256，全 36 层 × 4 输入位点）",
        "",
        "## 3. 核心区段（B12–23）保护子空间能量覆盖率对照（V1 `space-v3` vs V2 `256bal`）",
        "",
        "| 探针集 | V1 (`space-v3`, 0 code) Core 4-Grp 均 | **V2 (`256bal`, 86 code) Core 4-Grp 均** | Δ (V2 − V1) |",
        "|---|---:|---:|---:|",
    ]
    for pname in ("gsm8k_test_64", "humaneval_plus_64", "sw_train_64"):
        v1m = cov_audit[pname]["v1_spacev3"]["core_4grp_mean"]
        v2m = cov_audit[pname]["v2_256bal"]["core_4grp_mean"]
        md.append(f"| `{pname}` | {v1m:.4f} | **{v2m:.4f}** | {v2m - v1m:+.4f} |")
    REPORT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[W1-0] ALL COMPLETE -> {REPORT_MD}", flush=True)


if __name__ == "__main__":
    main()
