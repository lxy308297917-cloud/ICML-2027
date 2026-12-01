#!/usr/bin/env python3
"""
Step 7A: Non-BOS Prefix Drift & Final RMSNorm Local Gain Audit (Qwen3-4B, 64 held-out Belebele-EN).
Directly answers two high-level theoretical reviewer questions on Section 4.1 & 4.3:
  1. Is full-prefix drift 20x-80x smaller than answer-slot drift ONLY because token 0 (BOS / attention sink)
     has a huge L2 norm that inflates the denominator?
     -> We measure:
        (a) Full sequence Frobenius norm drift (0..T-1)
        (b) Non-BOS Prefix Frobenius norm drift (1..T-2, strictly excluding token 0 AND answer slot T-1)
        (c) Per-token mean relative L2 drift over non-BOS prefix (mean_{t=1..T-2} ||dh_t||_2 / ||h_t||_2)
        (d) Answer-slot norm drift (T-1)
  2. What is the empirical local Lipschitz gain L_norm of the final RMSNorm right before lm_head?
     -> Measures ||RMSNorm(h_35) - RMSNorm(h_35^0)|| / ||RMSNorm(h_35^0)|| divided by ||h_35 - h_35^0|| / ||h_35^0||.
"""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
BASE_MODEL = "/data0/users/lixiaoyang/models/Qwen3-4B"
BELEBELE_EN = Path("/data0/users/lixiaoyang/reproductions/s3_functional_space_20261116/inputs/belebele/eng_Latn.jsonl")
OUT_JSON = PROJECT_ROOT / "results" / "step7a_nonbos_prefix_and_rmsnorm_audit.json"


def load_heldout_belebele_en(n: int = 64) -> List[dict]:
    rows = [json.loads(l) for l in BELEBELE_EN.open("r", encoding="utf-8")]
    return rows[250 : 250 + n]


def format_belebele_prompt(tokenizer, item: dict) -> str:
    txt = (
        f"{item['flores_passage']}\n\nQuestion: {item['question']}\n"
        f"A: {item['mc_answer1']}\nB: {item['mc_answer2']}\n"
        f"C: {item['mc_answer3']}\nD: {item['mc_answer4']}\nAnswer:"
    )
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": txt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


@torch.no_grad()
def extract_states(model, tokenizer, items: List[dict], b_in: int = 13):
    inner = model.base_model.model.model if hasattr(model, "peft_config") else model.model
    model.eval()
    watch = [b_in, 35]
    b13_seqs = []
    b35_pre = []
    b35_post = []

    for item in items:
        p = format_belebele_prompt(tokenizer, item)
        enc = tokenizer(p, return_tensors="pt", truncation=True, max_length=512)
        ids = enc["input_ids"].cuda()
        saved = {}
        hooks = []
        for li in watch:
            def _mk(idx):
                def _h(_m, _inp, out):
                    t = out[0] if isinstance(out, tuple) else out
                    saved[idx] = t[0].float().cpu()
                return _h
            hooks.append(inner.layers[li].register_forward_hook(_mk(li)))
        try:
            out = inner(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
            post_last = out.last_hidden_state[0, -1].float().cpu()
        finally:
            for h in hooks:
                h.remove()
        b13_seqs.append(saved[b_in])        # (T, d)
        b35_pre.append(saved[35][-1])       # (d,)
        b35_post.append(post_last)          # (d,)

    return {
        "b13_seqs": b13_seqs,
        "b35_pre": torch.stack(b35_pre, dim=0),
        "b35_post": torch.stack(b35_post, dim=0),
    }


def main():
    t0 = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    items = load_heldout_belebele_en(64)

    models_spec = [
        ("PD-GeoBA-LoRA", "lora", str(PROJECT_ROOT / "checkpoints/pd_geoba_lora"), True),
        ("PD-GeoBA-Full", "full", str(PROJECT_ROOT / "checkpoints/pd_geoba_full"), True),
        ("b_in-Only-Full", "full", str(PROJECT_ROOT / "checkpoints/sw_ablation_bin_only_full"), True),
        ("b_out-Only-Full", "full", str(PROJECT_ROOT / "checkpoints/sw_ablation_bout_only_full"), True),
        ("All-Layer-PD-LoRA", "lora", str(PROJECT_ROOT / "checkpoints/all_layer_pd_lora"), False),
        ("LoRA-All36", "lora", str(PROJECT_ROOT / "checkpoints/baseline_lora_r64_all36"), False),
        ("LwF-KL-LoRA", "lora", str(PROJECT_ROOT / "checkpoints/baseline_lwf_kl_lora"), False),
        ("L2-SP-LoRA", "lora", str(PROJECT_ROOT / "checkpoints/baseline_l2sp_lora"), False),
        ("Replay-800-LoRA", "lora", str(PROJECT_ROOT / "checkpoints/baseline_replay800_lora"), False),
        ("FFT", "full", "/data0/users/lixiaoyang/models/checkpoint/sw_fft8k_seed42/FFT", False),
    ]

    print("[Step7A] Extracting Base reference...", flush=True)
    base_m = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).cuda()
    base_ref = extract_states(base_m, tokenizer, items)
    # Check BOS vs non-BOS norm ratio in Base itself
    bos_norms = [float(s[0].norm().item()) for s in base_ref["b13_seqs"]]
    nonbos_norms = [float(s[1:-1].norm(dim=-1).mean().item()) for s in base_ref["b13_seqs"]]
    slot_norms = [float(s[-1].norm().item()) for s in base_ref["b13_seqs"]]
    base_norm_stats = {
        "mean_bos_token0_l2": round(float(np.mean(bos_norms)), 2),
        "mean_nonbos_prefix_token_l2": round(float(np.mean(nonbos_norms)), 2),
        "mean_answer_slot_l2": round(float(np.mean(slot_norms)), 2),
        "bos_to_nonbos_ratio": round(float(np.mean(bos_norms) / np.mean(nonbos_norms)), 2),
    }
    print(f"[Step7A] Base B13 token norms: {base_norm_stats}", flush=True)
    del base_m
    torch.cuda.empty_cache()
    gc.collect()

    results = []
    for name, kind, path, frozen in models_spec:
        if not Path(path).exists():
            print(f"[Skip missing] {name}")
            continue
        if kind == "full":
            m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).cuda()
        else:
            bm = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).cuda()
            m = PeftModel.from_pretrained(bm, path)
        cur = extract_states(m, tokenizer, items)
        del m
        torch.cuda.empty_cache()
        gc.collect()

        # 1. Full sequence (0..T-1)
        num_full = sum(float((a - b).square().sum().item()) for a, b in zip(cur["b13_seqs"], base_ref["b13_seqs"]))
        den_full = sum(float(b.square().sum().item()) for b in base_ref["b13_seqs"]) + 1e-12
        norm_full = math.sqrt(num_full / den_full)

        # 2. Non-BOS prefix ONLY (1..T-2) — strictly excludes BOS token 0 AND answer slot T-1
        num_nb = sum(float((a[1:-1] - b[1:-1]).square().sum().item()) for a, b in zip(cur["b13_seqs"], base_ref["b13_seqs"]))
        den_nb = sum(float(b[1:-1].square().sum().item()) for b in base_ref["b13_seqs"]) + 1e-12
        norm_nonbos_pfx = math.sqrt(num_nb / den_nb)

        # 3. Per-token mean relative L2 drift over non-BOS prefix (1..T-2)
        tok_drifts = []
        for a, b in zip(cur["b13_seqs"], base_ref["b13_seqs"]):
            d_t = (a[1:-1] - b[1:-1]).norm(dim=-1) / b[1:-1].norm(dim=-1).clamp_min(1e-8)
            tok_drifts.append(float(d_t.mean().item()))
        mean_per_tok_nonbos = float(np.mean(tok_drifts))

        # 4. Answer slot (T-1)
        num_sl = sum(float((a[-1] - b[-1]).square().sum().item()) for a, b in zip(cur["b13_seqs"], base_ref["b13_seqs"]))
        den_sl = sum(float(b[-1].square().sum().item()) for b in base_ref["b13_seqs"]) + 1e-12
        norm_slot = math.sqrt(num_sl / den_sl)

        # 5. Exit pre-RMSNorm vs post-RMSNorm
        exit_pre = math.sqrt(float((cur["b35_pre"] - base_ref["b35_pre"]).square().sum().item()) / (float(base_ref["b35_pre"].square().sum().item()) + 1e-12))
        exit_post = math.sqrt(float((cur["b35_post"] - base_ref["b35_post"]).square().sum().item()) / (float(base_ref["b35_post"].square().sum().item()) + 1e-12))
        rmsnorm_gain = exit_post / max(exit_pre, 1e-8)

        rec = {
            "model": name,
            "core_frozen": frozen,
            "norm_full_seq_0_T": round(norm_full, 5),
            "norm_nonbos_prefix_1_Tm2": round(norm_nonbos_pfx, 5),
            "mean_per_tok_nonbos_1_Tm2": round(mean_per_tok_nonbos, 5),
            "norm_slot_in_B13": round(norm_slot, 5),
            "slot_to_nonbos_ratio": round(norm_slot / max(norm_nonbos_pfx, 1e-8), 2),
            "exit_pre_rmsnorm": round(exit_pre, 5),
            "exit_post_rmsnorm": round(exit_post, 5),
            "rmsnorm_local_gain": round(rmsnorm_gain, 4),
        }
        results.append(rec)
        print(
            f"  {name:18s} | full={norm_full:.4f} | nonBOS_pfx={norm_nonbos_pfx:.4f} (perTok={mean_per_tok_nonbos:.4f}) "
            f"| slot={norm_slot:.4f} ({rec['slot_to_nonbos_ratio']:.2f}x) | RMSNorm_gain={rmsnorm_gain:.3f}x",
            flush=True,
        )

    out = {
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "n_heldout": len(items),
        "base_b13_token_norms": base_norm_stats,
        "results": results,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Step7A] Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
