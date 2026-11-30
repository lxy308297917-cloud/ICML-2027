#!/usr/bin/env python3
"""
Step 7B: Cross-Language Post-SFT O_32 Evolution & Centered Cosine Ablation on Arabic (AR) and Bengali (BN).
Extends our 17-model SW post-SFT geometric closure to ALL THREE target languages (SW + AR + BN)!
Also verifies whether Raw Cosine & Centered Cosine fail on AR and BN post-SFT models just like on SW.
"""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from peft import PeftModel
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
BASE_MODEL = "/data0/users/lixiaoyang/models/Qwen3-4B"
FLORES_DIR = Path("/data1/lixiaoyang/datasets/flores200-meta-20261031/flores200_dataset/dev")
OUT_JSON = PROJECT_ROOT / "results" / "step7b_post_sft_ar_bn_o32.json"


def compute_metrics(h_en_ref: np.ndarray, h_tgt: np.ndarray, k: int = 32) -> Dict[str, float]:
    x = h_en_ref.astype(np.float64)
    y = h_tgt.astype(np.float64)
    xn = np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-12)
    yn = np.linalg.norm(y, axis=1, keepdims=True).clip(min=1e-12)
    raw_cos = float(np.mean(np.sum((x / xn) * (y / yn), axis=1)))

    xc = x - x.mean(axis=0, keepdims=True)
    yc = y - y.mean(axis=0, keepdims=True)
    xcn = np.linalg.norm(xc, axis=1, keepdims=True).clip(min=1e-12)
    ycn = np.linalg.norm(yc, axis=1, keepdims=True).clip(min=1e-12)
    cen_cos = float(np.mean(np.sum((xc / xcn) * (yc / ycn), axis=1)))

    gx = xc @ xc.T
    gy = yc @ yc.T
    np.fill_diagonal(gx, 0.0)
    np.fill_diagonal(gy, 0.0)
    m = gx.shape[0]

    def _hsic(a, b):
        return float((np.sum(a * b) + (np.sum(a) * np.sum(b)) / ((m - 1) * (m - 2)) - (2.0 / (m - 2)) * np.sum(a.sum(axis=1) * b.sum(axis=1))) / (m * (m - 3)))

    cka = float(np.clip(_hsic(gx, gy) / math.sqrt(max(_hsic(gx, gx), 1e-24) * max(_hsic(gy, gy), 1e-24)), -1.0, 1.0))

    def _top_k_vt(m_c: np.ndarray, kk: int) -> np.ndarray:
        n_r, d_c = m_c.shape
        k_e = min(kk, n_r - 1, d_c)
        if n_r <= d_c:
            ev, evec = np.linalg.eigh(m_c @ m_c.T)
            idx = np.argsort(ev)[::-1][:k_e]
            return (evec[:, idx].T @ m_c) / np.sqrt(np.maximum(ev[idx], 1e-24))[:, None]
        return np.linalg.svd(m_c, full_matrices=False)[2][:k_e]

    vtx = _top_k_vt(xc, k)
    vty = _top_k_vt(yc, k)
    ov32 = float(np.sum((vtx @ vty.T) ** 2) / vtx.shape[0])
    return {"raw_cos": raw_cos, "cen_cos": cen_cos, "cka": cka, "ov32": ov32}


@torch.no_grad()
def extract_flores(model, tokenizer, texts: List[str], batch_size: int = 16, max_length: int = 192) -> np.ndarray:
    device = next(model.parameters()).device
    n_blocks = model.config.num_hidden_layers
    hidden_dim = model.config.hidden_size
    out = np.zeros((n_blocks, len(texts), hidden_dim), dtype=np.float32)
    for s in range(0, len(texts), batch_size):
        batch = texts[s : s + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(device)
        mask = enc["attention_mask"].unsqueeze(-1).float()
        denom = mask.sum(dim=1).clamp(min=1.0)
        res = model(**enc, output_hidden_states=True, use_cache=False)
        for b in range(n_blocks):
            hs = res.hidden_states[b + 1].float()
            out[b, s : s + len(batch)] = ((hs * mask).sum(dim=1) / denom).cpu().numpy()
        del enc, res
    return out


def load_eval_ar(arm: str) -> dict:
    if arm == "Base":
        return {"bel": 46.22, "gml": 47.69, "en3": 79.80}
    if arm == "AR-FFT":
        return {"bel": 80.33, "gml": 52.86, "en3": 69.31}
    p = PROJECT_ROOT / "eval_runs_ar" / arm / "parsed_scores.json"
    if not p.exists():
        return {}
    d = json.loads(p.read_text())
    bel = d[[k for k in d if k.startswith("reading:")][0]]["acc,none"] * 100
    gml_k = [k for k in d if k.startswith("gmmlu:") and d[k].get("sample_len", 0) > 5000][0]
    gml = d[gml_k]["acc,none"] * 100
    xnli = d[[k for k in d if k.startswith("xnli:")][0]]["acc,none"] * 100
    sib = d[[k for k in d if k.startswith("sib:")][0]]["acc_norm,none"] * 100
    en3 = (d["core:sft_v1_gsm8k"]["exact_match,flexible-extract"] * 100 + d["core:sft_v1_ifeval"]["prompt_level_strict_acc,none"] * 100 + d["humaneval"]["plus_pass_at_1"]) / 3
    return {"bel": round(bel, 2), "gml": round(gml, 2), "xnli": round(xnli, 2), "sib": round(sib, 2), "en3": round(en3, 2)}


def load_eval_bn(arm: str) -> dict:
    if arm == "Base":
        return {"bel": 28.11, "gml": 40.81, "sib": 69.12, "tydi": 31.80, "c4": 42.46, "en3": 79.80}
    p = PROJECT_ROOT / "eval_runs_bn" / arm / "parsed_scores.json"
    if not p.exists():
        return {}
    d = json.loads(p.read_text())
    bel = d[[k for k in d if k.startswith("reading:")][0]]["acc,none"] * 100
    gml_k = [k for k in d if k.startswith("gmmlu:") and d[k].get("sample_len", 0) > 5000][0]
    gml = d[gml_k]["acc,none"] * 100
    sib = d[[k for k in d if k.startswith("sib:")][0]]["acc_norm,none"] * 100
    tydi = d[[k for k in d if k.startswith("tydiqa:")][0]]["f1,none"]
    if tydi < 1.5: tydi *= 100
    en3 = (d["core:sft_v1_gsm8k"]["exact_match,flexible-extract"] * 100 + d["core:sft_v1_ifeval"]["prompt_level_strict_acc,none"] * 100 + d["humaneval"]["plus_pass_at_1"]) / 3
    return {"bel": round(bel, 2), "gml": round(gml, 2), "sib": round(sib, 2), "tydi": round(tydi, 2), "c4": round((bel + gml + sib + tydi) / 4, 2), "en3": round(en3, 2)}


def main():
    t0 = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    en_texts = [l.strip() for l in (FLORES_DIR / "eng_Latn.dev").read_text().splitlines() if l.strip()][:256]
    ar_texts = [l.strip() for l in (FLORES_DIR / "arb_Arab.dev").read_text().splitlines() if l.strip()][:256]
    bn_texts = [l.strip() for l in (FLORES_DIR / "ben_Beng.dev").read_text().splitlines() if l.strip()][:256]

    print("[Step7B] Extracting Base EN/AR/BN references...", flush=True)
    base_m = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).cuda()
    base_m.eval()
    en_base = extract_flores(base_m, tokenizer, en_texts)
    ar_base = extract_flores(base_m, tokenizer, ar_texts)
    bn_base = extract_flores(base_m, tokenizer, bn_texts)
    del base_m
    torch.cuda.empty_cache()
    gc.collect()

    def _summarize(tgt_states, core_lo, core_hi):
        per_l = [compute_metrics(en_base[b], tgt_states[b], k=32) for b in range(36)]
        return {
            "ov32_peak": round(max(x["ov32"] for x in per_l), 5),
            "ov32_core_mid": round(float(np.mean([per_l[b]["ov32"] for b in range(core_lo, core_hi + 1)])), 5),
            "raw_cos_peak": round(max(x["raw_cos"] for x in per_l), 5),
            "cen_cos_peak": round(max(x["cen_cos"] for x in per_l), 5),
            "cka_peak": round(max(x["cka"] for x in per_l), 5),
            "ov32_curve": [round(x["ov32"], 5) for x in per_l],
        }

    ar_specs = [
        ("Base", "base", BASE_MODEL, "Base"),
        ("AR-Late4", "full", str(PROJECT_ROOT / "checkpoints/ar_linguamap_late4"), "ar_linguamap_late4"),
        ("AR-FFT", "full", "/data1/lixiaoyang/checkpoints/qwen3_ar_mofo_8k_v1/FFT", "AR-FFT"),
        ("AR-Geo15-NoAnchor", "lora", str(PROJECT_ROOT / "checkpoints/s6_ar_geo_b11_25_noanchor"), "s6_ar_geo_b11_25_noanchor"),
        ("AR-Fix10-NoAnchor", "lora", str(PROJECT_ROOT / "checkpoints/s6_ar_fixed_center_b13_22_noanchor"), "s6_ar_fixed_center_b13_22_noanchor"),
        ("AR-Fix10-PD", "lora", str(PROJECT_ROOT / "checkpoints/s6_ar_fixed_center_b13_22_pd"), "s6_ar_fixed_center_b13_22_pd"),
        ("AR-PD-GeoBA-LoRA", "lora", str(PROJECT_ROOT / "checkpoints/ar_pd_geoba_lora"), "ar_pd_geoba_lora"),
        ("AR-PD-GeoBA-Full", "full", str(PROJECT_ROOT / "checkpoints/ar_pd_geoba_full"), "ar_pd_geoba_full"),
    ]
    bn_specs = [
        ("Base", "base", BASE_MODEL, "Base"),
        ("BN-Late4", "full", str(PROJECT_ROOT / "checkpoints/bn_linguamap_late4"), "bn_linguamap_late4"),
        ("BN-LoRA-All36", "lora", str(PROJECT_ROOT / "checkpoints/bn_lora_all36"), "bn_lora_all36"),
        ("BN-FFT", "full", str(PROJECT_ROOT / "checkpoints/bn_fft"), "bn_fft"),
        ("BN-PD-GeoBA-LoRA", "lora", str(PROJECT_ROOT / "checkpoints/bn_pd_geoba_lora"), "bn_pd_geoba_lora"),
        ("BN-PD-GeoBA-Full", "full", str(PROJECT_ROOT / "checkpoints/bn_pd_geoba_full"), "bn_pd_geoba_full"),
    ]

    def _run_group(lang_name, texts, base_tgt, specs, core_lo, core_hi, eval_fn):
        print(f"\n[Step7B] Auditing {lang_name} ({len(specs)} models)...", flush=True)
        out_rows = []
        for name, kind, path, eval_key in specs:
            if kind == "base":
                geom = _summarize(base_tgt, core_lo, core_hi)
            else:
                if not Path(path).exists():
                    print(f"  [Skip missing] {name}: {path}")
                    continue
                if kind == "full":
                    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).cuda()
                else:
                    bm = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).cuda()
                    m = PeftModel.from_pretrained(bm, path)
                m.eval()
                st = extract_flores(m, tokenizer, texts)
                geom = _summarize(st, core_lo, core_hi)
                del m, st
                torch.cuda.empty_cache()
                gc.collect()
            ev = eval_fn(eval_key)
            rec = {"model": name, **geom, "eval": ev}
            out_rows.append(rec)
            print(
                f"  {name:20s} | O32={geom['ov32_peak']:.4f} (mid={geom['ov32_core_mid']:.4f}) "
                f"| Raw={geom['raw_cos_peak']:.4f} Cen={geom['cen_cos_peak']:.4f} CKA={geom['cka_peak']:.4f} | Bel={ev.get('bel')} GML={ev.get('gml')} EN3={ev.get('en3')}",
                flush=True,
            )
        # Correlations with Belebele & G-MMLU
        corrs = {}
        for target_k in ("bel", "gml"):
            sub = [r for r in out_rows if target_k in r["eval"]]
            ys = [r["eval"][target_k] for r in sub]
            corrs[target_k] = {
                mk: round(float(stats.pearsonr([r[mk] for r in sub], ys)[0]), 4)
                for mk in ("raw_cos_peak", "cen_cos_peak", "cka_peak", "ov32_peak", "ov32_core_mid")
            }
        print(f"  [{lang_name} Correlations]: {corrs}", flush=True)
        return {"models": out_rows, "correlations": corrs}

    ar_res = _run_group("AR", ar_texts, ar_base, ar_specs, 11, 25, load_eval_ar)
    bn_res = _run_group("BN", bn_texts, bn_base, bn_specs, 12, 23, load_eval_bn)

    payload = {"elapsed_sec": round(time.monotonic() - t0, 1), "ar": ar_res, "bn": bn_res}
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Step7B] Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
