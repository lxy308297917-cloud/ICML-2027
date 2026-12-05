#!/usr/bin/env python3
"""
Gate 1 Section F: Causal Ablation of Attention Sink in Layerwise Raw Cosine
across 5 Models (4 Families) x 19 Target Languages (FLORES-200 dev, N=256).

Spec: docs/THEORY_AND_GATE1_SPEC_20261203.md (Part 2, Section F):
  Recompute 19-language layerwise Raw Cosine on 5 models under 4 conditions:
    (0) original: full-token mean-pooled Raw Cosine (baseline)
    (a) drop_token0: exclude position 0 (BOS / first token) from mean pooling
    (b) drop_top3_dims: zero out the top-3 highest-energy spike dimensions per layer
    (c) remove_sink_proj: subtract projection onto the unit sink direction (mean token-0 vector on EN)
  Also computes Centered Cosine and O_32 on original mean-pooled states as reference,
  and inspects whether the shallow plateau (e.g. B6) and 0.95-0.99 value compression disappear.

Outputs:
  - results/gate1/sink_ablation_rawcos.json
  - results/gate1/fig_sink_ablation_rawcos.png
  - results/gate1/fig_sink_ablation_rawcos.pdf
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step6b_multibench_metric_correlation as s6b

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
OUT_DIR = PROJECT_ROOT / "results" / "gate1"

MODELS = [
    ("qwen3_4b", "Qwen3-4B", "/data0/users/lixiaoyang/models/Qwen3-4B"),
    ("qwen3_8b", "Qwen3-8B", "/data0/users/lixiaoyang/models/Qwen3-8B"),
    ("qwen25_1p5b", "Qwen2.5-1.5B-Inst", "/data0/users/lixiaoyang/models/Qwen2.5-1.5B-Instruct"),
    ("mistral_7b", "Mistral-7B-v0.1", "/data0/users/lixiaoyang/models/Mistral-7B-v0.1"),
    ("llama31_8b", "Llama-3.1-8B-Inst", "/data1/lixiaoyang/models/Llama-3.1-8B-Instruct"),
]

# Representative 5 languages spanning scripts & tiers for clean curve overlays
HIGHLIGHT_LANGS = ["es", "zh", "ar", "bn", "sw"]


@torch.no_grad()
def extract_pooled_and_tok0(
    model,
    tokenizer,
    texts: List[str],
    batch_size: int = 16,
    max_length: int = 192,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (n_blocks, N, d) float32 arrays:
      - h_full: mean over all valid tokens [0..T-1]
      - h_no0:  mean over tokens [1..T-1] (fallback [0] if T==1)
      - h_tok0: hidden state at token position 0
      - tok_norm_ratio: (n_blocks,) mean(||h_tok0||) / mean(||h_non0||)
    """
    device = next(model.parameters()).device
    n_blocks = model.config.num_hidden_layers
    d = model.config.hidden_size
    n = len(texts)

    h_full = np.empty((n_blocks, n, d), dtype=np.float32)
    h_no0 = np.empty((n_blocks, n, d), dtype=np.float32)
    h_tok0 = np.empty((n_blocks, n, d), dtype=np.float32)
    sum_norm_tok0 = np.zeros(n_blocks, dtype=np.float64)
    sum_norm_non0 = np.zeros(n_blocks, dtype=np.float64)
    cnt_non0 = 0

    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    for s in range(0, n, batch_size):
        batch = texts[s : s + batch_size]
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
            add_special_tokens=True,
        ).to(device)
        mask = enc["attention_mask"]  # (B, T)
        b_sz, seq_len = mask.shape
        mask_f = mask.unsqueeze(-1).float()
        denom_full = mask_f.sum(dim=1).clamp_min(1.0)

        # Mask excluding position 0 (fallback to pos 0 if seq has only 1 valid token)
        mask_no0 = mask.clone()
        if seq_len > 1:
            valid_lens = mask.sum(dim=1)
            mask_no0[:, 0] = (valid_lens <= 1).long()
        mask_no0_f = mask_no0.unsqueeze(-1).float()
        denom_no0 = mask_no0_f.sum(dim=1).clamp_min(1.0)

        out = model(**enc, output_hidden_states=True, use_cache=False)
        for b in range(n_blocks):
            hs = out.hidden_states[b + 1].float()  # (B, T, d)
            h_full[b, s : s + b_sz] = ((hs * mask_f).sum(dim=1) / denom_full).cpu().numpy()
            h_no0[b, s : s + b_sz] = ((hs * mask_no0_f).sum(dim=1) / denom_no0).cpu().numpy()
            t0 = hs[:, 0, :]
            h_tok0[b, s : s + b_sz] = t0.cpu().numpy()
            sum_norm_tok0[b] += float(torch.linalg.vector_norm(t0, dim=-1).sum().item())
            if seq_len > 1:
                non0_mask = mask.clone()
                non0_mask[:, 0] = 0
                non0_norms = torch.linalg.vector_norm(hs, dim=-1) * non0_mask.float()
                sum_norm_non0[b] += float(non0_norms.sum().item())
        if seq_len > 1:
            non0_mask = mask.clone()
            non0_mask[:, 0] = 0
            cnt_non0 += int(non0_mask.sum().item())
        del enc, out

    mean_tok0_norm = sum_norm_tok0 / max(n, 1)
    mean_non0_norm = sum_norm_non0 / max(cnt_non0, 1)
    ratio = mean_tok0_norm / np.maximum(mean_non0_norm, 1e-12)
    return h_full, h_no0, h_tok0, ratio


def raw_cosine_pair(x: np.ndarray, y: np.ndarray) -> float:
    x64 = x.astype(np.float64)
    y64 = y.astype(np.float64)
    xn = np.linalg.norm(x64, axis=1, keepdims=True).clip(min=1e-12)
    yn = np.linalg.norm(y64, axis=1, keepdims=True).clip(min=1e-12)
    return float(np.mean(np.sum((x64 / xn) * (y64 / yn), axis=1)))


def centered_cosine_pair(x: np.ndarray, y: np.ndarray) -> float:
    xc = x.astype(np.float64) - x.astype(np.float64).mean(axis=0, keepdims=True)
    yc = y.astype(np.float64) - y.astype(np.float64).mean(axis=0, keepdims=True)
    return raw_cosine_pair(xc, yc)


def analyze_model(model_key: str, display_name: str, model_path: str, flores: Dict[str, List[str]]) -> dict:
    t0 = time.monotonic()
    print(f"\n[Gate1-F] >>> Loading {display_name} ({model_path}) ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).cuda()
    model.eval()
    n_blocks = model.config.num_hidden_layers
    d = model.config.hidden_size
    bs = 16 if "8b" not in model_key and "7b" not in model_key else 8

    # Extract EN pivot
    en_full, en_no0, en_tok0, en_tok0_ratio = extract_pooled_and_tok0(model, tokenizer, flores["en"], batch_size=bs)

    # Identify per-layer sink direction & top-3 spike dims from EN
    sink_dirs = np.zeros((n_blocks, d), dtype=np.float64)
    top3_dims_tok0: List[List[int]] = []
    top3_dims_pooled: List[List[int]] = []
    top3_energy_frac_tok0: List[float] = []
    top3_energy_frac_pooled: List[float] = []
    tok0_dir_alignment: List[float] = []

    for b in range(n_blocks):
        t0_b = en_tok0[b].astype(np.float64)
        mu_t0 = t0_b.mean(axis=0)
        s_hat = mu_t0 / max(float(np.linalg.norm(mu_t0)), 1e-12)
        sink_dirs[b] = s_hat
        # Average cosine of EN token-0 states with mean sink direction
        t0_norms = np.linalg.norm(t0_b, axis=1).clip(min=1e-12)
        tok0_dir_alignment.append(round(float(np.mean((t0_b @ s_hat) / t0_norms)), 4))

        e_t0 = np.mean(t0_b ** 2, axis=0)
        idx_t0 = np.argsort(e_t0)[::-1][:3].tolist()
        top3_dims_tok0.append(idx_t0)
        top3_energy_frac_tok0.append(round(float(e_t0[idx_t0].sum() / max(e_t0.sum(), 1e-12)), 4))

        f_b = en_full[b].astype(np.float64)
        e_f = np.mean(f_b ** 2, axis=0)
        idx_f = np.argsort(e_f)[::-1][:3].tolist()
        top3_dims_pooled.append(idx_f)
        top3_energy_frac_pooled.append(round(float(e_f[idx_f].sum() / max(e_f.sum(), 1e-12)), 4))

    target_langs = [s for s, *_ in s6b.TARGET_LANGS]
    conditions = ["original", "drop_token0", "drop_top3_dims", "remove_sink_proj", "centered_cosine", "o32_ref"]
    curves: Dict[str, Dict[str, List[float]]] = {c: {} for c in conditions}

    for lang in target_langs:
        tg_full, tg_no0, _, _ = extract_pooled_and_tok0(model, tokenizer, flores[lang], batch_size=bs)
        for c in conditions:
            curves[c][lang] = []
        for b in range(n_blocks):
            xf = en_full[b].astype(np.float64)
            yf = tg_full[b].astype(np.float64)

            # (0) Original full-token mean-pooled Raw Cosine
            curves["original"][lang].append(round(raw_cosine_pair(xf, yf), 5))

            # (a) Drop token 0
            curves["drop_token0"][lang].append(round(raw_cosine_pair(en_no0[b], tg_no0[b]), 5))

            # (b) Drop top-3 spike dims (from token-0 spike energy; note: verified identical/aligned with pooled)
            d3 = top3_dims_tok0[b]
            xb = xf.copy()
            yb = yf.copy()
            xb[:, d3] = 0.0
            yb[:, d3] = 0.0
            curves["drop_top3_dims"][lang].append(round(raw_cosine_pair(xb, yb), 5))

            # (c) Subtract projection onto unit sink direction s_hat
            s_hat = sink_dirs[b]
            xc_s = xf - np.outer(xf @ s_hat, s_hat)
            yc_s = yf - np.outer(yf @ s_hat, s_hat)
            curves["remove_sink_proj"][lang].append(round(raw_cosine_pair(xc_s, yc_s), 5))

            # Reference: Centered Cosine & O_32 on original full-token mean-pooled
            curves["centered_cosine"][lang].append(round(centered_cosine_pair(xf, yf), 5))
            curves["o32_ref"][lang].append(round(s6b.compute_subspace_overlap(xf, yf, k=32), 5))

        print(
            f"  [{model_key}] {lang:2s} | orig_pk={max(curves['original'][lang]):.4f}@B{int(np.argmax(curves['original'][lang]))} | "
            f"no0_pk={max(curves['drop_token0'][lang]):.4f}@B{int(np.argmax(curves['drop_token0'][lang]))} | "
            f"no3d_pk={max(curves['drop_top3_dims'][lang]):.4f}@B{int(np.argmax(curves['drop_top3_dims'][lang]))} | "
            f"nosink_pk={max(curves['remove_sink_proj'][lang]):.4f}@B{int(np.argmax(curves['remove_sink_proj'][lang]))}",
            flush=True,
        )

    # Summarize plateau & 0.95-0.99 compression diagnostics for each condition
    summary = {}
    for c in conditions:
        peaks = {}
        peak_layers = {}
        for lang in target_langs:
            arr = curves[c][lang]
            # Interior peak (exclude B0 and B_{L-1} trivial boundary if needed; report BOTH global and interior [1..L-2])
            g_idx = int(np.argmax(arr))
            peaks[lang] = arr[g_idx]
            peak_layers[lang] = g_idx
        vals = list(peaks.values())
        lyrs = list(peak_layers.values())
        # Check plateau concentration: modal peak layer count
        uniq, cnts = np.unique(lyrs, return_counts=True)
        modal_idx = int(np.argmax(cnts))
        modal_layer = int(uniq[modal_idx])
        modal_count = int(cnts[modal_idx])
        # Also compute layerwise mean across 19 langs
        mat = np.array([curves[c][l] for l in target_langs], dtype=np.float64)  # (19, L)
        mean_curve = mat.mean(axis=0)
        std_curve = mat.std(axis=0)
        min_curve = mat.min(axis=0)
        max_curve = mat.max(axis=0)
        summary[c] = {
            "peak_min": round(float(np.min(vals)), 4),
            "peak_max": round(float(np.max(vals)), 4),
            "peak_median": round(float(np.median(vals)), 4),
            "peak_spread": round(float(np.max(vals) - np.min(vals)), 4),
            "frac_ge_095": round(float(np.mean([v >= 0.95 for v in vals])), 4),
            "count_ge_095": int(sum(v >= 0.95 for v in vals)),
            "modal_peak_layer": modal_layer,
            "modal_peak_count": modal_count,
            "unique_peak_layers": sorted(int(u) for u in uniq),
            "mean_peak_layer": round(float(np.mean(lyrs)), 2),
            "peak_layers_by_lang": peak_layers,
            "peak_values_by_lang": {l: round(float(peaks[l]), 4) for l in target_langs},
            "mean_curve": [round(float(x), 5) for x in mean_curve],
            "std_curve": [round(float(x), 5) for x in std_curve],
            "min_curve": [round(float(x), 5) for x in min_curve],
            "max_curve": [round(float(x), 5) for x in max_curve],
        }

    del model
    gc.collect()
    torch.cuda.empty_cache()

    elapsed = round(time.monotonic() - t0, 1)
    print(f"[Gate1-F] <<< Finished {display_name} in {elapsed}s", flush=True)
    return {
        "model_key": model_key,
        "display_name": display_name,
        "model_path": model_path,
        "n_blocks": n_blocks,
        "hidden_size": d,
        "elapsed_sec": elapsed,
        "tok0_to_non0_norm_ratio_by_layer": [round(float(x), 2) for x in en_tok0_ratio],
        "max_tok0_norm_ratio": round(float(np.max(en_tok0_ratio)), 2),
        "max_tok0_norm_ratio_layer": int(np.argmax(en_tok0_ratio)),
        "tok0_dir_alignment_by_layer": tok0_dir_alignment,
        "top3_dims_tok0": top3_dims_tok0,
        "top3_dims_pooled": top3_dims_pooled,
        "top3_energy_frac_tok0": top3_energy_frac_tok0,
        "top3_energy_frac_pooled": top3_energy_frac_pooled,
        "summary": summary,
        "curves": curves,
    }


def make_comparison_figure(all_res: Dict[str, dict], out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(21.0, 8.2), dpi=220)
    styles = [
        ("original", "(0) Original Raw Cosine", "#dc2626", "-", 2.2),
        ("drop_token0", "(a) Drop Token 0", "#2563eb", "-", 1.9),
        ("drop_top3_dims", "(b) Drop Top-3 Spike Dims", "#d97706", "--", 1.9),
        ("remove_sink_proj", "(c) Subtract Sink Proj", "#059669", "-.", 2.0),
    ]

    for col, (mkey, dname, _) in enumerate(MODELS):
        m = all_res[mkey]
        L = m["n_blocks"]
        xs = np.arange(L)

        # Row 0: 19-language mean curve + min-max band for the 4 Raw Cosine conditions
        ax0 = axes[0, col]
        for ckey, label, color, ls, lw in styles:
            st = m["summary"][ckey]
            mu = np.array(st["mean_curve"])
            lo = np.array(st["min_curve"])
            hi = np.array(st["max_curve"])
            ax0.plot(xs, mu, label=label if col == 0 else None, color=color, linestyle=ls, linewidth=lw)
            ax0.fill_between(xs, lo, hi, color=color, alpha=0.11)
        ax0.axhline(0.95, color="#94a3b8", linestyle=":", linewidth=1.0)
        ax0.set_title(f"{dname} ({L}L)\nmax tok0/non0 norm = {m['max_tok0_norm_ratio']:.1f}x", fontsize=10.5, fontweight="bold")
        ax0.set_xlabel("Transformer Block", fontsize=9)
        if col == 0:
            ax0.set_ylabel("Raw Cosine (19-lang mean & min-max)", fontsize=9.5)
        ax0.set_ylim(-0.05, 1.05)
        ax0.grid(alpha=0.25)

        # Row 1: Peak Raw Cosine value distribution across 19 languages + peak layer scatter
        ax1 = axes[1, col]
        cond_keys = ["original", "drop_token0", "drop_top3_dims", "remove_sink_proj"]
        short_lbls = ["Orig", "(a)\n-Tok0", "(b)\n-Top3", "(c)\n-SinkP"]
        colors = ["#dc2626", "#2563eb", "#d97706", "#059669"]
        for xi, (ckey, color) in enumerate(zip(cond_keys, colors)):
            st = m["summary"][ckey]
            vals = list(st["peak_values_by_lang"].values())
            lyrs = list(st["peak_layers_by_lang"].values())
            jitter = np.linspace(-0.18, 0.18, len(vals))
            ax1.scatter(xi + jitter, vals, color=color, s=26, alpha=0.82, edgecolors="white", linewidth=0.4)
            ax1.hlines(np.median(vals), xi - 0.28, xi + 0.28, color="#0f172a", linewidth=2.0)
            ax1.text(
                xi,
                0.04,
                f"spread={st['peak_spread']:.2f}\n≥.95:{st['count_ge_095']}/19\nmode=B{st['modal_peak_layer']}({st['modal_peak_count']})",
                ha="center",
                va="bottom",
                fontsize=7.3,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cbd5e1", alpha=0.85),
            )
        ax1.axhline(0.95, color="#94a3b8", linestyle=":", linewidth=1.0)
        ax1.set_xticks(range(len(short_lbls)))
        ax1.set_xticklabels(short_lbls, fontsize=8.5)
        ax1.set_ylim(0.0, 1.06)
        if col == 0:
            ax1.set_ylabel("Per-Language Peak Raw Cosine (19 langs)", fontsize=9.5)
        ax1.grid(axis="y", alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True, fontsize=10, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(
        "Causal Ablation of Attention Sink in Layerwise Raw Cosine (5 Models x 19 Languages, FLORES-200 N=256)",
        fontsize=12.5,
        fontweight="bold",
        y=1.035,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "fig_sink_ablation_rawcos.png", bbox_inches="tight", dpi=220)
    fig.savefig(out_dir / "fig_sink_ablation_rawcos.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[Gate1-F] Saved figure -> {out_dir / 'fig_sink_ablation_rawcos.png'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-samples", type=int, default=256)
    ap.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    args = ap.parse_args()

    t_all = time.monotonic()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    flores = s6b.load_flores_dev(args.n_samples)

    all_res = {}
    for mkey, dname, mpath in MODELS:
        all_res[mkey] = analyze_model(mkey, dname, mpath, flores)

    payload = {
        "task_id": "Gate1-SectionF",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "n_flores_sentences": args.n_samples,
        "n_target_languages": len(s6b.TARGET_LANGS),
        "target_languages": [s for s, *_ in s6b.TARGET_LANGS],
        "elapsed_sec": round(time.monotonic() - t_all, 1),
        "models": all_res,
    }
    out_json = out_dir / "sink_ablation_rawcos.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    make_comparison_figure(all_res, out_dir)
    print(f"\n[Gate1-F] ALL DONE in {payload['elapsed_sec']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
