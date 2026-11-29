#!/usr/bin/env python3
"""
Step 2-v1 Module 1 Verification: Zero-Training Auto-Core Geometry Partition
across multiple model scales & families (Qwen3-4B, Qwen3-8B, Qwen2.5-1.5B-Instruct,
Mistral-7B-v0.1) AND domain-independence check (FLORES-200 vs Bactrian-X EN-SW prompts).

Computes Top-32 mean-centered principal subspace overlap O_32(l) across all blocks
B0..B_{L-1}, applies unified threshold tau in {0.80, 0.85, 0.90} to extract the
longest contiguous semantic core C(M, L) = [c_start, c_end], and records:
  - peak block, peak overlap
  - auto-detected core range, width, relative depth [c_start/L, c_end/L]
  - auto-detected boundary layers (b_in = c_start - 1, b_out = L - 1)
"""

import gc
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
FLORES_DIR = PROJECT_ROOT / "data_cache" / "flores200_dev"
OUT_DIR = PROJECT_ROOT / "reports" / "step2v1_autocore_multimodel"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SW_RAW = Path("/data0/users/lixiaoyang/reproductions/s3_functional_space_20261116/inputs/sft8k-v1/sw_train.jsonl")
EN_RAW = Path("/data0/users/lixiaoyang/reproductions/en_sw_paired_lora8k/inputs/en_train.jsonl")
ORDER_JSON = Path("/data0/users/lixiaoyang/reproductions/qwen3_sw_sparse_8k_v1/order.json")

LANGS = ["eng_Latn", "spa_Latn", "fra_Latn", "rus_Cyrl", "arb_Arab", "hin_Deva", "ben_Beng", "swh_Latn"]

MODELS = [
    ("Qwen3-1.7B", "/data0/users/lixiaoyang/models/Qwen3-1.7B"),
    ("Qwen3-4B", "/data0/users/lixiaoyang/models/Qwen3-4B"),
    ("Qwen3-8B", "/data0/users/lixiaoyang/models/Qwen3-8B"),
    ("Qwen2.5-1.5B-Instruct", "/data0/users/lixiaoyang/models/Qwen2.5-1.5B-Instruct"),
    ("Mistral-7B-v0.1", "/data0/users/lixiaoyang/models/Mistral-7B-v0.1"),
]


def load_flores_texts(n: int = 128) -> Dict[str, List[str]]:
    data = {}
    for lg in LANGS:
        lines = [l.strip() for l in (FLORES_DIR / f"{lg}.dev").read_text().splitlines() if l.strip()]
        data[lg] = lines[:n]
    return data


def load_bactrian_prompts(n: int = 128) -> Tuple[List[str], List[str]]:
    order = json.loads(ORDER_JSON.read_text())[:n]
    sw_all = [json.loads(l)["instruction"] for l in SW_RAW.open()]
    en_all = [json.loads(l)["instruction"] for l in EN_RAW.open()]
    return [en_all[i] for i in order], [sw_all[i] for i in order]


@torch.no_grad()
def extract_mean_pooled_blocks(model, tokenizer, texts: List[str], batch_size: int = 16, max_len: int = 256) -> np.ndarray:
    """Returns (n_blocks, N, hidden_dim) float32 mean-pooled block outputs (B0..B_{L-1})."""
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    n_blocks = model.config.num_hidden_layers
    chunks: List[List[np.ndarray]] = [[] for _ in range(n_blocks)]

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_len)
        ids = enc["input_ids"].cuda()
        mask = enc["attention_mask"].cuda()
        out = model.model(input_ids=ids, attention_mask=mask, output_hidden_states=True, use_cache=False)
        # hidden_states[0] is embedding; hidden_states[1..L] are B0..B_{L-1}
        m_f = mask.unsqueeze(-1).float()
        denom = m_f.sum(dim=1).clamp_min(1.0)
        for b in range(n_blocks):
            h = out.hidden_states[b + 1].float()
            pooled = ((h * m_f).sum(dim=1) / denom).cpu().numpy()
            chunks[b].append(pooled)

    return np.stack([np.concatenate(c, axis=0) for c in chunks], axis=0)


def topk_subspace_overlap(h_en: np.ndarray, h_tgt: np.ndarray, k: int = 32) -> Tuple[float, float]:
    """Returns (top-k principal subspace overlap, mean-centered cosine)."""
    x = h_en.astype(np.float64)
    y = h_tgt.astype(np.float64)
    xc = x - x.mean(axis=0, keepdims=True)
    yc = y - y.mean(axis=0, keepdims=True)
    # Centered cosine
    xn = np.linalg.norm(xc, axis=1, keepdims=True).clip(min=1e-12)
    yn = np.linalg.norm(yc, axis=1, keepdims=True).clip(min=1e-12)
    ccos = float(np.mean(np.sum((xc / xn) * (yc / yn), axis=1)))
    # Top-k right singular vectors via economy SVD
    _, _, vtx = np.linalg.svd(xc, full_matrices=False)
    _, _, vty = np.linalg.svd(yc, full_matrices=False)
    ke = min(k, vtx.shape[0], vty.shape[0])
    vx = vtx[:ke]
    vy = vty[:ke]
    ov = float(np.sum((vx @ vy.T) ** 2) / ke)
    return ov, ccos


def auto_partition(ov_curve: List[float], tau: float = 0.85) -> dict:
    L = len(ov_curve)
    # Exclude first/last 2 interface blocks when locating interior semantic core peak
    interior = ov_curve[2 : L - 2]
    mx = max(interior)
    pk = 2 + int(np.argmax(interior))
    idx = [i for i in range(2, L - 2) if ov_curve[i] >= tau * mx]
    best, cur = [], []
    for i in idx:
        if not cur or i == cur[-1] + 1:
            cur.append(i)
        else:
            if len(cur) > len(best):
                best = cur
            cur = [i]
    if len(cur) > len(best):
        best = cur
    c_start, c_end = best[0], best[-1]
    return {
        "tau": tau,
        "peak_block": pk,
        "peak_overlap": round(mx, 4),
        "core_start": c_start,
        "core_end": c_end,
        "core_len": len(best),
        "core_rel_range": [round(c_start / L, 3), round((c_end + 1) / L, 3)],
        "b_in": max(0, c_start - 1),
        "b_out": L - 1,
    }


def main():
    t0 = time.monotonic()
    flores = load_flores_texts(128)
    bac_en, bac_sw = load_bactrian_prompts(128)
    results = {"meta": {"n_probe": 128, "subspace_k": 32}, "models": {}}

    for mname, mpath in MODELS:
        tm = time.monotonic()
        print(f"\n[AutoCore] === {mname} ({mpath}) ===", flush=True)
        tok = AutoTokenizer.from_pretrained(mpath, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            mpath, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        ).cuda()
        model.eval()
        L = model.config.num_hidden_layers
        d = model.config.hidden_size

        h_en = extract_mean_pooled_blocks(model, tok, flores["eng_Latn"])
        m_res = {"num_layers": L, "hidden_size": d, "flores": {}, "bactrian_sw_check": {}}

        for lg in LANGS[1:]:
            h_lg = extract_mean_pooled_blocks(model, tok, flores[lg])
            ov_list, cc_list = [], []
            for b in range(L):
                ov, cc = topk_subspace_overlap(h_en[b], h_lg[b], k=32)
                ov_list.append(round(ov, 5))
                cc_list.append(round(cc, 5))
            parts = {f"tau_{t:.2f}": auto_partition(ov_list, t) for t in (0.80, 0.85, 0.90)}
            m_res["flores"][lg] = {"ov32": ov_list, "centered_cos": cc_list, "partitions": parts}
            p85 = parts["tau_0.85"]
            print(
                f"  {lg:8s} | peak=B{p85['peak_block']:2d} ({p85['peak_overlap']:.3f}) | "
                f"tau=0.85 -> core B{p85['core_start']}-B{p85['core_end']} ({p85['core_len']:2d}/{L}L, "
                f"rel={p85['core_rel_range']}), b_in=B{p85['b_in']}",
                flush=True,
            )

        # Domain-independence check: Bactrian-X 128 EN-SW prompts
        hb_en = extract_mean_pooled_blocks(model, tok, bac_en)
        hb_sw = extract_mean_pooled_blocks(model, tok, bac_sw)
        ov_b, cc_b = [], []
        for b in range(L):
            ov, cc = topk_subspace_overlap(hb_en[b], hb_sw[b], k=32)
            ov_b.append(round(ov, 5))
            cc_b.append(round(cc, 5))
        parts_b = {f"tau_{t:.2f}": auto_partition(ov_b, t) for t in (0.80, 0.85, 0.90)}
        m_res["bactrian_sw_check"] = {"ov32": ov_b, "centered_cos": cc_b, "partitions": parts_b}
        pb85 = parts_b["tau_0.85"]
        print(
            f"  BACTRIAN-SW | peak=B{pb85['peak_block']:2d} ({pb85['peak_overlap']:.3f}) | "
            f"tau=0.85 -> core B{pb85['core_start']}-B{pb85['core_end']} ({pb85['core_len']:2d}/{L}L, "
            f"rel={pb85['core_rel_range']}), b_in=B{pb85['b_in']}",
            flush=True,
        )

        m_res["elapsed_sec"] = round(time.monotonic() - tm, 1)
        results["models"][mname] = m_res

        del model, tok, h_en, hb_en, hb_sw
        gc.collect()
        torch.cuda.empty_cache()

    results["total_elapsed_sec"] = round(time.monotonic() - t0, 1)
    out_json = OUT_DIR / "autocore_multimodel.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\n[AutoCore] ALL DONE in {results['total_elapsed_sec']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
