#!/usr/bin/env python3
"""
Step 7C: Unclipped (max_length=1536) 20-Language Belebele Re-Audit on Qwen3-4B Base.
Eliminates token truncation on high-fertility scripts (TE 5.73x, BN 4.70x, EL 4.52x, HI 4.16x)
and recomputes the full Step 6B correlation summary cleanly into a new locked JSON without overwriting.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step6b_multibench_metric_correlation as s6b

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
ORIG_JSON = PROJECT_ROOT / "results" / "step6b_multibench_correlation.json"
OUT_DIR = PROJECT_ROOT / "reports" / "step6b_multibench_correlation_unclipped"
OUT_RES = PROJECT_ROOT / "results" / "step6b_multibench_correlation_unclipped.json"


def main():
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(ORIG_JSON.read_text(encoding="utf-8"))

    tokenizer = AutoTokenizer.from_pretrained(s6b.DEFAULT_MODEL, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        s6b.DEFAULT_MODEL, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).cuda()
    model.eval()

    print("[Step7C] Re-evaluating Belebele (300 matched items, max_length=1536, zero clipping) across 20 languages...", flush=True)
    bel_data = s6b.load_belebele_matched(300)
    new_bel = {}
    for short, *_ in s6b.LANG_META:
        prompts, golds = bel_data[short]
        acc = s6b.eval_single_token_mc(model, tokenizer, prompts, golds, ["A", "B", "C", "D"], batch_size=4, max_length=1536)
        old = data["scores"]["belebele"][short]
        new_bel[short] = acc
        print(f"  Belebele {short.upper():2s}: {old:5.2f}% -> {acc:5.2f}% (delta {acc - old:+5.2f})", flush=True)

    data["scores"]["belebele"] = new_bel
    data["belebele_max_length"] = 1536
    metric_keys = [
        "raw_cosine_peak", "raw_cosine_mid", "centered_cosine_peak",
        "linear_cka_peak", "ov32_parallel_peak", "ov32_parallel_mid",
        "ov32_nonparallel_peak", "ov32_nonparallel_mid",
    ]
    all_tgt = [l for l in new_bel if l != "en"]
    data["correlations"]["belebele"]["all"] = s6b.compute_corr_summary(all_tgt, data["geometry"], new_bel, metric_keys)
    s7 = [l for l in all_tgt if l in s6b.STEP1A_7]
    data["correlations"]["belebele"]["step1a_overlap"] = s6b.compute_corr_summary(s7, data["geometry"], new_bel, metric_keys)

    print("\n=== UNCLIPPED BELEBELE (19 LANGS, max_length=1536) CORRELATIONS ===", flush=True)
    for mk in ("raw_cosine_peak", "centered_cosine_peak", "linear_cka_peak", "ov32_parallel_peak", "ov32_nonparallel_peak"):
        st = data["correlations"]["belebele"]["all"][mk]
        print(f"  {mk:22s} | r={st['pearson_r']:.4f} | rho={st['spearman_rho']:.4f} | partial_r={st['partial_r_ctrl_fert']:.4f}", flush=True)

    data["unclipped_belebele_elapsed_sec"] = round(time.monotonic() - t0, 1)
    OUT_RES.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "results.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Step7C] Saved -> {OUT_RES}", flush=True)


if __name__ == "__main__":
    main()
