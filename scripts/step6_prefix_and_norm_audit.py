#!/usr/bin/env python3
"""
Step 6 Full-Prefix vs Answer-Slot Perturbation & Choice-Margin Audit (Qwen3-4B).
Directly addresses the causal self-attention prefix gap in Proposition 1:
  On the SAME held-out Belebele-EN batch (N=64, strictly disjoint from anchor rows),
  simultaneously measures:
    1. Entry full-prefix norm drift:    ||H_{b_in, 1:T}(theta) - H_{b_in, 1:T}(theta_0)||_F / ||H_{b_in, 1:T}(theta_0)||_F
    2. Entry answer-slot norm drift:    ||H_{b_in, last}(theta) - H_{b_in, last}(theta_0)||_F / ||H_{b_in, last}(theta_0)||_F
    3. Max core norm drift (B14..B23):  max_{l in C} ||H_{l, last}(theta) - H_{l, last}(theta_0)||_F / ||H_{l, last}(theta_0)||_F
    4. Exit answer-slot norm drift:     ||H_{35, last}(theta) - H_{35, last}(theta_0)||_F / ||H_{35, last}(theta_0)||_F
    5. Downstream Belebele-EN logprob accuracy & mean correct-vs-runner-up logit margin!
All quantities are strictly on the unified NORM scale (zero norm-vs-squared mixing).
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
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
BASE_MODEL = "/data0/users/lixiaoyang/models/Qwen3-4B"
BELEBELE_EN = Path("/data0/users/lixiaoyang/reproductions/s3_functional_space_20261116/inputs/belebele/eng_Latn.jsonl")
OUT_PATH = PROJECT_ROOT / "reports" / "step5_theorem1_and_cl" / "step6_prefix_and_margin_audit.json"


def load_heldout_belebele_en(n: int = 64) -> List[dict]:
    rows = [json.loads(l) for l in BELEBELE_EN.open("r", encoding="utf-8")]
    # Use tail slice (strictly disjoint from Step 1B first-200 probe!)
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
def extract_prefix_core_exit(model, tokenizer, items: List[dict], b_in: int = 13, core_lo: int = 14, core_hi: int = 23):
    inner = model.base_model.model.model if hasattr(model, "peft_config") else model.model
    lm_head = model.base_model.model.lm_head if hasattr(model, "peft_config") else model.lm_head
    model.eval()

    opt_ids = [tokenizer.encode(c, add_special_tokens=False)[-1] for c in ("A", "B", "C", "D")]
    watch = [b_in] + list(range(core_lo, core_hi + 1)) + [35]

    prefix_in_list = []
    last_states = {li: [] for li in watch}
    margins = []
    correct = 0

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
                    saved[idx] = t[0].float().cpu()  # (T, d)
                return _h
            hooks.append(inner.layers[li].register_forward_hook(_mk(li)))
        try:
            out = inner(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
            logits_last = lm_head(out.last_hidden_state[:, -1:, :])[0, 0, opt_ids].float().cpu().numpy()
        finally:
            for h in hooks:
                h.remove()

        prefix_in_list.append(saved[b_in])  # full sequence (T, d)
        for li in watch:
            last_states[li].append(saved[li][-1])  # last token (d,)

        gold = int(item["correct_answer_num"]) - 1
        gold_s = logits_last[gold]
        other_s = max(logits_last[j] for j in range(4) if j != gold)
        margins.append(float(gold_s - other_s))
        if int(np.argmax(logits_last)) == gold:
            correct += 1

    return {
        "prefix_in": prefix_in_list,
        "last_states": {li: torch.stack(v, dim=0) for li, v in last_states.items()},
        "acc": round(correct / len(items) * 100.0, 2),
        "mean_margin": round(float(np.mean(margins)), 4),
    }


def main():
    t0 = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    items = load_heldout_belebele_en(64)

    models_spec = [
        ("Base", "full", BASE_MODEL, True),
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

    print("[Step6-PrefixAudit] Extracting Base reference on 64 held-out Belebele-EN items...", flush=True)
    base_m = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).cuda()
    base_ref = extract_prefix_core_exit(base_m, tokenizer, items)
    del base_m
    torch.cuda.empty_cache()
    gc.collect()

    results = []
    for name, kind, path, frozen in models_spec:
        if name == "Base":
            results.append({
                "model": name, "core_frozen": True,
                "norm_prefix_in_B13": 0.0, "norm_slot_in_B13": 0.0,
                "norm_core_max": 0.0, "norm_exit_B35": 0.0,
                "ratio_vs_prefix": 0.0, "ratio_vs_slot": 0.0,
                "bel_en_acc": base_ref["acc"], "mean_margin": base_ref["mean_margin"],
            })
            continue
        if not Path(path).exists():
            print(f"[Skip missing] {name}: {path}")
            continue
        print(f"[Step6-PrefixAudit] Auditing {name} ({kind})...", flush=True)
        if kind == "full":
            m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).cuda()
        else:
            bm = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).cuda()
            m = PeftModel.from_pretrained(bm, path)
        cur = extract_prefix_core_exit(m, tokenizer, items)
        del m
        torch.cuda.empty_cache()
        gc.collect()

        # Full-prefix norm drift at B13
        num_p = sum(float((a - b).square().sum().item()) for a, b in zip(cur["prefix_in"], base_ref["prefix_in"]))
        den_p = sum(float(b.square().sum().item()) for b in base_ref["prefix_in"]) + 1e-12
        norm_prefix_in = math.sqrt(num_p / den_p)

        def _slot_norm(li: int) -> float:
            diff = cur["last_states"][li] - base_ref["last_states"][li]
            return math.sqrt(float(diff.square().sum().item()) / (float(base_ref["last_states"][li].square().sum().item()) + 1e-12))

        norm_slot_in = _slot_norm(13)
        norm_core_max = max(_slot_norm(li) for li in range(14, 24))
        norm_exit = _slot_norm(35)

        rec = {
            "model": name,
            "core_frozen": frozen,
            "norm_prefix_in_B13": round(norm_prefix_in, 5),
            "norm_slot_in_B13": round(norm_slot_in, 5),
            "norm_core_max": round(norm_core_max, 5),
            "norm_exit_B35": round(norm_exit, 5),
            "ratio_vs_prefix": round(norm_core_max / max(norm_prefix_in, 1e-8), 4),
            "ratio_vs_slot": round(norm_core_max / max(norm_slot_in, 1e-8), 4),
            "bel_en_acc": cur["acc"],
            "mean_margin": cur["mean_margin"],
            "margin_delta": round(cur["mean_margin"] - base_ref["mean_margin"], 4),
        }
        results.append(rec)
        print(
            f"  {name:20s} | prefix_in={norm_prefix_in:.4f} slot_in={norm_slot_in:.4f} "
            f"core_max={norm_core_max:.4f} (vs_pfx={rec['ratio_vs_prefix']:.2f}x, vs_slot={rec['ratio_vs_slot']:.2f}x) "
            f"exit={norm_exit:.4f} | EN_Acc={cur['acc']:.1f} margin={cur['mean_margin']:.3f}",
            flush=True,
        )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps({"elapsed_sec": round(time.monotonic() - t0, 1), "n_heldout": len(items), "results": results}, indent=2))
    print(f"[Step6-PrefixAudit] Saved -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
