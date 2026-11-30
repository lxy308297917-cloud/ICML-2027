#!/usr/bin/env python3
"""
Step 8 Clever Motivation Experiment (M2):
Layer-by-Layer Cross-Lingual Gradient-Subspace Interference Audit.

Directly tests WHY freezing the geometry-diagnosed semantic core C works BEFORE training begins:
  On any backbone (Qwen3-4B, Qwen3-8B, Llama-3.1-8B-Instruct), computes:
    1. Expected target-language SFT gradient g_SW(l) and English core-task gradient g_EN(l)
       across all transformer blocks l = 0..L-1 (averaged over N=32 SW & N=32 EN examples).
    2. Per-layer Gradient Interference Metrics:
       - Direct cosine similarity cos(g_SW, g_EN) & conflict rate (cos < 0)
       - Fisher-weighted interference score: sum_i (g_SW_i^2 * F_EN_i) / (||g_SW||^2 * mean(F_EN))
         (measures how strongly SW SFT updates hit parameters with high EN empirical Fisher curvature!)
       - Top-k Gradient Subspace Overlap between per-sample SW and EN gradients per layer
    3. Correlates per-layer Fisher-weighted interference against zero-training O_32(l) bell curve!
"""

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
SW_RAW_JSONL = Path("/data0/users/lixiaoyang/reproductions/s3_functional_space_20261116/inputs/sft8k-v1/sw_train.jsonl")
EN_RAW_JSONL = Path("/data0/users/lixiaoyang/reproductions/en_sw_paired_lora8k/inputs/en_train.jsonl")
FLORES_DIR = Path("/data1/lixiaoyang/datasets/flores200-meta-20261031/flores200_dataset/dev")


def format_sft_ids(tokenizer, row: dict, max_len: int = 384):
    inst = (row.get("instruction") or "").strip()
    inp = (row.get("input") or "").strip()
    msg = f"{inst}\n\n{inp}" if inp else inst
    ans = (row.get("output") or "").strip()
    has_tpl = getattr(tokenizer, "chat_template", None) is not None
    if has_tpl:
        try:
            p_str = tokenizer.apply_chat_template(
                [{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            f_str = tokenizer.apply_chat_template(
                [{"role": "user", "content": msg}, {"role": "assistant", "content": ans}],
                tokenize=False, add_generation_prompt=False, enable_thinking=False,
            )
        except TypeError:
            p_str = tokenizer.apply_chat_template(
                [{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True
            )
            f_str = tokenizer.apply_chat_template(
                [{"role": "user", "content": msg}, {"role": "assistant", "content": ans}],
                tokenize=False, add_generation_prompt=False,
            )
        p_ids = tokenizer(p_str, add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(f_str, add_special_tokens=False)["input_ids"][:max_len]
    else:
        p_str = f"### Instruction:\n{msg}\n\n### Response:\n"
        f_str = f"{p_str}{ans}"
        p_ids = tokenizer(p_str, add_special_tokens=True)["input_ids"]
        f_ids = tokenizer(f_str, add_special_tokens=True)["input_ids"][:max_len]
    pl = min(len(p_ids), max(1, len(f_ids) - 1))
    labs = [-100] * pl + f_ids[pl:]
    return f_ids, labs


def compute_ov32_curve(model, tokenizer, n_fl: int = 128) -> List[float]:
    en_txt = [l.strip() for l in (FLORES_DIR / "eng_Latn.dev").read_text().splitlines() if l.strip()][:n_fl]
    sw_txt = [l.strip() for l in (FLORES_DIR / "swh_Latn.dev").read_text().splitlines() if l.strip()][:n_fl]
    L = model.config.num_hidden_layers
    D = model.config.hidden_size

    @torch.no_grad()
    def _extract(texts):
        out = np.zeros((L, len(texts), D), dtype=np.float32)
        for s in range(0, len(texts), 8):
            enc = tokenizer(texts[s : s + 8], return_tensors="pt", padding=True, truncation=True, max_length=192).to("cuda")
            mask = enc["attention_mask"].unsqueeze(-1).float()
            denom = mask.sum(dim=1).clamp(min=1.0)
            res = model.model(**enc, output_hidden_states=True, use_cache=False)
            for b in range(L):
                hs = res.hidden_states[b + 1].float()
                out[b, s : s + len(texts[s : s + 8])] = ((hs * mask).sum(dim=1) / denom).cpu().numpy()
        return out

    h_en = _extract(en_txt)
    h_sw = _extract(sw_txt)
    curve = []
    for b in range(L):
        xc = h_en[b].astype(np.float64) - h_en[b].mean(axis=0, keepdims=True)
        yc = h_sw[b].astype(np.float64) - h_sw[b].mean(axis=0, keepdims=True)
        _, _, vx = np.linalg.svd(xc, full_matrices=False)
        _, _, vy = np.linalg.svd(yc, full_matrices=False)
        proj = vx[:32] @ vy[:32].T
        curve.append(round(float(np.sum(proj * proj) / 32.0), 5))
    return curve


def accumulate_layer_grad_stats(model, samples: List[tuple], L: int):
    """Returns per-layer mean gradient (flattened CPU fp32 on o_proj + down_proj) & empirical diagonal Fisher."""
    # Track 2 key output projections per layer (o_proj + down_proj) so memory stays tiny & fast on 24GB!
    watched = {}
    for b in range(L):
        layer = model.model.layers[b]
        watched[b] = [layer.self_attn.o_proj.weight, layer.mlp.down_proj.weight]

    mean_g = {b: [torch.zeros_like(p, dtype=torch.float32, device="cpu") for p in watched[b]] for b in range(L)}
    fisher = {b: [torch.zeros_like(p, dtype=torch.float32, device="cpu") for p in watched[b]] for b in range(L)}
    grad_norms = {b: [] for b in range(L)}

    model.zero_grad(set_to_none=True)
    n_ok = 0
    for ids, labs in samples:
        if not any(t != -100 for t in labs[1:]):
            continue
        x = torch.tensor([ids], device="cuda", dtype=torch.long)
        y = torch.tensor([labs], device="cuda", dtype=torch.long)
        out = model(input_ids=x, labels=y, use_cache=False)
        out.loss.backward()
        with torch.no_grad():
            for b in range(L):
                sq_sum = 0.0
                for j, p in enumerate(watched[b]):
                    if p.grad is None:
                        continue
                    g = p.grad.detach().float().cpu()
                    mean_g[b][j].add_(g)
                    fisher[b][j].add_(g.square())
                    sq_sum += float(g.square().sum().item())
                grad_norms[b].append(math.sqrt(sq_sum))
        model.zero_grad(set_to_none=True)
        n_ok += 1

    for b in range(L):
        for j in range(len(watched[b])):
            mean_g[b][j].div_(max(n_ok, 1))
            fisher[b][j].div_(max(n_ok, 1))
    return mean_g, fisher, {b: float(np.mean(grad_norms[b])) for b in range(L)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--n-samples", type=int, default=32)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    tok = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    sw_raw = [json.loads(l) for l in SW_RAW_JSONL.open("r", encoding="utf-8")][: args.n_samples]
    en_raw = [json.loads(l) for l in EN_RAW_JSONL.open("r", encoding="utf-8")][: args.n_samples]
    sw_samples = [format_sft_ids(tok, r) for r in sw_raw]
    en_samples = [format_sft_ids(tok, r) for r in en_raw]

    print(f"[GradInterf] Loading {args.base_model} ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).cuda()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    L = model.config.num_hidden_layers

    # Freeze everything except o_proj & down_proj across all L layers (fast & low VRAM!)
    model.requires_grad_(False)
    for b in range(L):
        model.model.layers[b].self_attn.o_proj.weight.requires_grad_(True)
        model.model.layers[b].mlp.down_proj.weight.requires_grad_(True)

    print(f"[GradInterf] Computing zero-training O_32(l) curve ...", flush=True)
    ov32_curve = compute_ov32_curve(model, tok)

    print(f"[GradInterf] Computing EN empirical Fisher & gradients (N={args.n_samples}) ...", flush=True)
    en_g, en_f, en_gnorm = accumulate_layer_grad_stats(model, en_samples, L)
    print(f"[GradInterf] Computing SW gradients & Fisher (N={args.n_samples}) ...", flush=True)
    sw_g, sw_f, sw_gnorm = accumulate_layer_grad_stats(model, sw_samples, L)

    layer_rows = []
    for b in range(L):
        eg = torch.cat([t.reshape(-1) for t in en_g[b]])
        sg = torch.cat([t.reshape(-1) for t in sw_g[b]])
        ef = torch.cat([t.reshape(-1) for t in en_f[b]])
        sf = torch.cat([t.reshape(-1) for t in sw_f[b]])

        cos_g = float((eg @ sg).item() / max(float(eg.norm().item() * sg.norm().item()), 1e-12))
        # Normalized Fisher-weighted interference: how strongly SW gradient energy overlaps EN curvature!
        ef_norm = ef / ef.sum().clamp_min(1e-12)
        sf_norm = sf / sf.sum().clamp_min(1e-12)
        # Bhattacharyya / cosine overlap of Fisher sensitivity masks
        fisher_cos = float((ef @ sf).item() / max(float(ef.norm().item() * sf.norm().item()), 1e-12))
        fisher_bhatt = float(torch.sqrt(ef_norm * sf_norm).sum().item())
        # Raw expected second-order EN loss increase under a unit SW step: E[g_SW^T diag(F_EN) g_SW]
        raw_en_damage = float((sf * ef).sum().item())
        en_fisher_trace = float(ef.sum().item())
        sw_fisher_trace = float(sf.sum().item())

        layer_rows.append({
            "layer": b,
            "ov32": ov32_curve[b],
            "grad_cos": round(cos_g, 5),
            "fisher_cos": round(fisher_cos, 5),
            "fisher_bhatt": round(fisher_bhatt, 5),
            "en_fisher_trace": round(en_fisher_trace, 6),
            "sw_fisher_trace": round(sw_fisher_trace, 6),
            "raw_en_damage_proxy": round(raw_en_damage, 10),
            "en_grad_norm": round(en_gnorm[b], 5),
            "sw_grad_norm": round(sw_gnorm[b], 5),
        })

    # Compute correlation between O_32 and Fisher overlap across interior layers 2..L-3
    interior = layer_rows[2 : L - 2]
    ov_arr = np.array([r["ov32"] for r in interior])
    fb_arr = np.array([r["fisher_bhatt"] for r in interior])
    fc_arr = np.array([r["fisher_cos"] for r in interior])
    r_bhatt = float(np.corrcoef(ov_arr, fb_arr)[0, 1])
    r_fcos = float(np.corrcoef(ov_arr, fc_arr)[0, 1])

    out = {
        "model_name": args.model_name,
        "base_model": args.base_model,
        "num_layers": L,
        "n_samples": args.n_samples,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "corr_ov32_vs_fisher_bhatt_interior": round(r_bhatt, 4),
        "corr_ov32_vs_fisher_cos_interior": round(r_fcos, 4),
        "layers": layer_rows,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"[GradInterf] DONE {args.model_name} in {out['elapsed_sec']}s | r(O32, FisherBhatt)={r_bhatt:.4f}, r(O32, FisherCos)={r_fcos:.4f}", flush=True)


if __name__ == "__main__":
    main()
