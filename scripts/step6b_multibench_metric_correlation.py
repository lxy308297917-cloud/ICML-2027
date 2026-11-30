#!/usr/bin/env python3
"""
Step 6B: Multi-Benchmark & Expanded-Language (19 Languages x 4 Benchmarks)
Validation of De-Meaned Top-32 Principal Subspace Overlap O_32(l) vs Raw Cosine / CKA.

Measures on Qwen3-4B Base (zero training, pure forward-pass inference, ~9.5 GB VRAM):
  Part A. FLORES-200 dev (N=256) representation geometry across 19 target languages (11 scripts):
      - Raw Cosine (LinguaMap Eq. 5)
      - Mean-Centered Cosine
      - Unbiased Linear CKA
      - O_32 Parallel (Top-32 principal subspace overlap on matched 256 sentences)
      - O_32 Non-Parallel (strictly disjoint EN [0:128] vs Target [128:256], zero parallel pairs!)
      - Token Fertility (mean target tokens / mean EN tokens) & Auto-Core Span (tau=0.85)
  Part B. Downstream zero-shot logprob accuracy on 4 distinct benchmarks:
      1. Belebele (Reading Comprehension, 4-choice, N=300 matched, ALL 19 target langs)
      2. XNLI (Natural Language Inference, 3-choice, N=500 matched, ALL 14 XNLI target langs)
      3. Global-MMLU (Knowledge & Reasoning, 4-choice, N=500 matched, ALL 8 local target langs)
      4. SIB-200 (Topic Classification, 7-choice acc_norm, full 204 test, ALL 7 official local langs)
  Part C. Full statistical audit (Pearson r, Spearman rho, p-values, Partial r controlling for
      Token Fertility, and Parallel vs Non-Parallel O_32 agreement) + publication figure.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
DEFAULT_MODEL = "/data0/users/lixiaoyang/models/Qwen3-4B"
OUT_DIR = PROJECT_ROOT / "reports" / "step6b_multibench_correlation"

FLORES_DIR = Path("/data1/lixiaoyang/datasets/flores200-meta-20261031/flores200_dataset/dev")
BELEBELE_ZIP = Path("/data1/lixiaoyang/datasets/belebele-official-20261031/Belebele.zip")
XNLI_PARQUET = Path("/data1/lixiaoyang/datasets/unified-language-cl-20261104/sources/facebook--xnli/all_languages/test-00000-of-00001.parquet")
GMMLU_JSONL = Path("/data0/users/lixiaoyang/reproductions/multilingual_geometry_20261119/inputs/mmlu.jsonl")
GMMLU_AR_PARQUET = Path("/data0/users/lixiaoyang/reproductions/qwen3_ar_mofo_8k_v1/inputs/gmmlu_test.parquet")
SIB_ROOT = Path("/data1/lixiaoyang/datasets/unified-language-cl-20261104/sources/Davlan--sib200/data")
SIB_5P5 = Path("/data1/lixiaoyang/datasets/benchmark-5plus5-20261109/v1")
SIB_BN_TSV = Path("/data0/users/lixiaoyang/reproductions/sw_bn_p_8k_v1/inputs/bn_sib.tsv")

# 20 Languages: 1 EN pivot + 19 diverse target languages across 11 scripts & resource tiers
LANG_META = [
    ("en", "eng_Latn", "English", "pivot"),
    ("es", "spa_Latn", "Spanish", "high_latin"),
    ("fr", "fra_Latn", "French", "high_latin"),
    ("de", "deu_Latn", "German", "high_latin"),
    ("id", "ind_Latn", "Indonesian", "mid_latin"),
    ("vi", "vie_Latn", "Vietnamese", "mid_latin"),
    ("tr", "tur_Latn", "Turkish", "mid_latin"),
    ("ru", "rus_Cyrl", "Russian", "high_nonlatin"),
    ("zh", "zho_Hans", "Chinese", "high_nonlatin"),
    ("el", "ell_Grek", "Greek", "mid_nonlatin"),
    ("bg", "bul_Cyrl", "Bulgarian", "mid_nonlatin"),
    ("ar", "arb_Arab", "Arabic", "mid_nonlatin"),
    ("th", "tha_Thai", "Thai", "mid_nonlatin"),
    ("hi", "hin_Deva", "Hindi", "mid_nonlatin"),
    ("ur", "urd_Arab", "Urdu", "low_nonlatin"),
    ("bn", "ben_Beng", "Bengali", "low_nonlatin"),
    ("te", "tel_Telu", "Telugu", "low_nonlatin"),
    ("sw", "swh_Latn", "Swahili", "low_latin"),
    ("ha", "hau_Latn", "Hausa", "ultralow_latin"),
    ("yo", "yor_Latn", "Yoruba", "ultralow_latin"),
]
TARGET_LANGS = [x for x in LANG_META if x[0] != "en"]
STEP1A_7 = {"es", "fr", "ru", "ar", "hi", "bn", "sw"}

SIB_LABELS = [
    "science/technology",
    "travel",
    "politics",
    "sports",
    "health",
    "entertainment",
    "geography",
]


# ---------------------------------------------------------------------------
# Geometry Metrics
# ---------------------------------------------------------------------------
def _top_k_right_sv(xc: np.ndarray, k_eff: int) -> np.ndarray:
    """Exact top-k right singular vectors of centered xc (N x d) via Gram eigh (100x faster when N <= d)."""
    n, d = xc.shape
    if n <= d:
        gram = xc @ xc.T
        evals, evecs = np.linalg.eigh(gram)
        order = np.argsort(evals)[::-1][:k_eff]
        evals_k = np.maximum(evals[order], 1e-24)
        u_k = evecs[:, order]
        return (u_k.T @ xc) / np.sqrt(evals_k)[:, None]
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    return vt[:k_eff]


def compute_subspace_overlap(x: np.ndarray, y: np.ndarray, k: int = 32) -> float:
    xc = x.astype(np.float64) - x.mean(axis=0, keepdims=True)
    yc = y.astype(np.float64) - y.mean(axis=0, keepdims=True)
    k_eff = min(k, xc.shape[0] - 1, yc.shape[0] - 1, xc.shape[1])
    vt_x = _top_k_right_sv(xc, k_eff)
    vt_y = _top_k_right_sv(yc, k_eff)
    proj = vt_x @ vt_y.T
    return float(np.sum(proj * proj) / k_eff)


def compute_layer_metrics(h_en: np.ndarray, h_tgt: np.ndarray, k: int = 32) -> Dict[str, float]:
    x = h_en.astype(np.float64)
    y = h_tgt.astype(np.float64)
    # 1. Raw cosine (LinguaMap Eq. 5)
    xn = np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-12)
    yn = np.linalg.norm(y, axis=1, keepdims=True).clip(min=1e-12)
    raw_cos = float(np.mean(np.sum((x / xn) * (y / yn), axis=1)))

    # 2. Mean-centered cosine
    xc = x - x.mean(axis=0, keepdims=True)
    yc = y - y.mean(axis=0, keepdims=True)
    xcn = np.linalg.norm(xc, axis=1, keepdims=True).clip(min=1e-12)
    ycn = np.linalg.norm(yc, axis=1, keepdims=True).clip(min=1e-12)
    centered_cos = float(np.mean(np.sum((xc / xcn) * (yc / ycn), axis=1)))

    # 3. Unbiased Linear CKA
    gx = xc @ xc.T
    gy = yc @ yc.T
    np.fill_diagonal(gx, 0.0)
    np.fill_diagonal(gy, 0.0)
    m = gx.shape[0]

    def _hsic(a: np.ndarray, b: np.ndarray) -> float:
        t1 = np.sum(a * b)
        t2 = (np.sum(a) * np.sum(b)) / ((m - 1) * (m - 2))
        t3 = (2.0 / (m - 2)) * np.sum(a.sum(axis=1) * b.sum(axis=1))
        return float((t1 + t2 - t3) / (m * (m - 3)))

    hxy = _hsic(gx, gy)
    hxx = max(_hsic(gx, gx), 1e-24)
    hyy = max(_hsic(gy, gy), 1e-24)
    cka = float(np.clip(hxy / math.sqrt(hxx * hyy), -1.0, 1.0))

    # 4. O_32 parallel (all 256 matched sentences)
    ov32_par = compute_subspace_overlap(x, y, k=k)

    # 5. O_32 non-parallel (strictly disjoint split-half: EN [0:128] vs TGT [128:256])
    half = m // 2
    ov32_nonpar = compute_subspace_overlap(x[:half], y[half : 2 * half], k=k)

    return {
        "raw_cosine": raw_cos,
        "centered_cosine": centered_cos,
        "linear_cka": cka,
        "ov32_parallel": ov32_par,
        "ov32_nonparallel": ov32_nonpar,
    }


def diagnose_core(curve: List[float], tau: float = 0.85) -> dict:
    """Exact Module-1 longest-contiguous-core rule on interior blocks [2, L-3]."""
    L = len(curve)
    lo, hi = 2, L - 3
    interior = curve[lo : hi + 1]
    peak_val = max(interior)
    peak_block = lo + int(np.argmax(interior))
    thresh = tau * peak_val

    best_s, best_e = peak_block, peak_block
    cur_s = None
    for b in range(lo, hi + 1):
        if curve[b] >= thresh:
            if cur_s is None:
                cur_s = b
            if (b - cur_s) > (best_e - best_s):
                best_s, best_e = cur_s, b
        else:
            cur_s = None
    return {
        "peak_block": int(peak_block),
        "peak_val": round(float(peak_val), 5),
        "core_start": int(best_s),
        "core_end": int(best_e),
        "core_len": int(best_e - best_s + 1),
    }


# ---------------------------------------------------------------------------
# Feature Extraction & Zero-Shot Evaluators
# ---------------------------------------------------------------------------
@torch.no_grad()
def extract_flores_states(
    model, tokenizer, texts: List[str], batch_size: int = 16, max_length: int = 192
) -> Tuple[np.ndarray, float]:
    """Returns (L, N, D) mean-pooled block outputs (blocks 0..L-1) and mean token length."""
    device = next(model.parameters()).device
    n_blocks = model.config.num_hidden_layers
    hidden_dim = model.config.hidden_size
    n = len(texts)
    out = np.zeros((n_blocks, n, hidden_dim), dtype=np.float32)
    tok_lens = []

    for s in range(0, n, batch_size):
        batch = texts[s : s + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(device)
        mask = enc["attention_mask"].unsqueeze(-1).float()
        tok_lens.extend(enc["attention_mask"].sum(dim=1).cpu().tolist())
        denom = mask.sum(dim=1).clamp(min=1.0)
        res = model(**enc, output_hidden_states=True, use_cache=False)
        # hidden_states[1..L] are transformer block outputs B0..B_{L-1}
        for b in range(n_blocks):
            hs = res.hidden_states[b + 1].float()
            out[b, s : s + len(batch)] = ((hs * mask).sum(dim=1) / denom).cpu().numpy()
        del enc, res
    return out, float(np.mean(tok_lens))


@torch.no_grad()
def eval_single_token_mc(
    model,
    tokenizer,
    prompts: List[str],
    gold_indices: List[int],
    choice_letters: List[str],
    batch_size: int = 8,
    max_length: int = 512,
) -> float:
    """Fast batched single-token logprob multiple-choice evaluation."""
    device = next(model.parameters()).device
    opt_ids = [tokenizer.encode(" " + c, add_special_tokens=False)[-1] for c in choice_letters]
    opt_ids_t = torch.tensor(opt_ids, device=device, dtype=torch.long)

    correct = 0
    n = len(prompts)
    for s in range(0, n, batch_size):
        batch = prompts[s : s + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(device)
        out = model(**enc, use_cache=False)
        attn = enc["attention_mask"]
        if tokenizer.padding_side == "left":
            last_idx = torch.full((attn.size(0),), attn.size(1) - 1, device=device, dtype=torch.long)
        else:
            last_idx = attn.sum(dim=1) - 1
        row_idx = torch.arange(attn.size(0), device=device)
        logits = out.logits[row_idx, last_idx, :].float()
        lp = F.log_softmax(logits, dim=-1)[:, opt_ids_t].cpu().numpy()
        preds = np.argmax(lp, axis=1)
        for j, p in enumerate(preds):
            if int(p) == int(gold_indices[s + j]):
                correct += 1
        del enc, out
    return round(100.0 * correct / n, 2)


@torch.no_grad()
def eval_sib200_acc_norm(
    model, tokenizer, rows: List[Tuple[str, str]], batch_size: int = 16, max_length: int = 384
) -> float:
    """Official SIB-200 7-way length-normalized log-likelihood accuracy (acc_norm)."""
    device = next(model.parameters()).device
    label_to_idx = {lbl: i for i, lbl in enumerate(SIB_LABELS)}
    # Encode each candidate completion with leading space
    cand_toks = [tokenizer.encode(" " + lbl, add_special_tokens=False) for lbl in SIB_LABELS]
    cand_char_lens = [len(lbl) for lbl in SIB_LABELS]

    correct = 0
    for text, gold_lbl in rows:
        prompt = (
            "Classify the topic of the following text. Choose exactly one label from: "
            "science/technology, travel, politics, sports, health, entertainment, geography.\n\n"
            f"Text: {text}\n\nTopic:"
        )
        p_ids = tokenizer.encode(prompt, add_special_tokens=True, truncation=True, max_length=max_length - 16)
        p_len = len(p_ids)
        # Build all 7 candidates in one mini-batch of size 7!
        seqs = [p_ids + ct for ct in cand_toks]
        max_l = max(len(x) for x in seqs)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        input_ids = torch.full((len(seqs), max_l), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
        for i, seq in enumerate(seqs):
            input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            attn_mask[i, : len(seq)] = 1

        logits = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits.float()
        log_probs = F.log_softmax(logits, dim=-1)
        scores = []
        for i, ct in enumerate(cand_toks):
            # Sum log probs of completion tokens predicted at positions p_len-1 .. p_len+len(ct)-2
            ll = 0.0
            for t_off, tok_id in enumerate(ct):
                ll += float(log_probs[i, p_len - 1 + t_off, tok_id].item())
            scores.append(ll / max(cand_char_lens[i], 1))
        if int(np.argmax(scores)) == label_to_idx[gold_lbl]:
            correct += 1
        del input_ids, attn_mask, logits, log_probs
    return round(100.0 * correct / len(rows), 2)


# ---------------------------------------------------------------------------
# Dataset Loaders
# ---------------------------------------------------------------------------
def load_flores_dev(n_samples: int = 256) -> Dict[str, List[str]]:
    out = {}
    for short, code, *_ in LANG_META:
        p = FLORES_DIR / f"{code}.dev"
        lines = [l.strip() for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        out[short] = lines[:n_samples]
    return out


def load_belebele_matched(n_samples: int = 300) -> Dict[str, Tuple[List[str], List[int]]]:
    zf = zipfile.ZipFile(BELEBELE_ZIP)
    raw = {}
    for short, code, *_ in LANG_META:
        with zf.open(f"Belebele/{code}.jsonl") as f:
            rows = [json.loads(line) for line in f]
        raw[short] = {(r["link"], int(r["question_number"])): r for r in rows}

    en_keys = list(raw["en"].keys())
    common = [k for k in en_keys if all(k in raw[s] for s, *_ in LANG_META)][:n_samples]
    out = {}
    for short, *_ in LANG_META:
        prompts, golds = [], []
        for k in common:
            r = raw[short][k]
            p = (
                "Read the passage and question, and choose the correct option (A, B, C, or D).\n\n"
                f"Passage:\n{r['flores_passage']}\n\nQuestion:\n{r['question']}\n\n"
                f"Options:\nA. {r['mc_answer1']}\nB. {r['mc_answer2']}\n"
                f"C. {r['mc_answer3']}\nD. {r['mc_answer4']}\n\nAnswer:"
            )
            prompts.append(p)
            golds.append(int(r["correct_answer_num"]) - 1)
        out[short] = (prompts, golds)
    return out


def load_xnli_matched(n_samples: int = 500) -> Dict[str, Tuple[List[str], List[int]]]:
    tbl = pq.read_table(XNLI_PARQUET)
    rows = tbl.slice(0, n_samples).to_pylist()
    xnli_langs = ["en", "es", "fr", "de", "vi", "tr", "ru", "zh", "el", "bg", "ar", "th", "hi", "ur", "sw"]
    out = {l: ([], []) for l in xnli_langs}
    for r in rows:
        hypo = dict(zip(r["hypothesis"]["language"], r["hypothesis"]["translation"]))
        gold = int(r["label"])
        for l in xnli_langs:
            prem = r["premise"][l]
            hyp = hypo[l]
            p = (
                "Determine the relation between the premise and the hypothesis.\n\n"
                f"Premise: {prem}\nHypothesis: {hyp}\n\n"
                "A. Entailment\nB. Neutral\nC. Contradiction\nAnswer:"
            )
            out[l][0].append(p)
            out[l][1].append(gold)
    return out


def load_gmmlu_matched(n_samples: int = 500) -> Dict[str, Tuple[List[str], List[int]]]:
    base_rows = [json.loads(l) for l in GMMLU_JSONL.open("r", encoding="utf-8")]
    # Load Arabic Global-MMLU test rows indexed by sample_id so all 8 target langs + EN share EXACT items!
    ar_tbl = pq.read_table(GMMLU_AR_PARQUET)
    ar_map = {r["sample_id"]: r for r in ar_tbl.to_pylist()}

    matched = [r for r in base_rows if r["id"] in ar_map][:n_samples]
    letter_to_idx = {"A": 0, "B": 1, "C": 2, "D": 3}
    langs = ["en", "es", "fr", "id", "ar", "bn", "te", "sw", "ha"]
    out = {l: ([], []) for l in langs}
    for r in matched:
        gold = letter_to_idx[r["gold"].strip().upper()]
        for l in langs:
            if l == "ar":
                ar_r = ar_map[r["id"]]
                body = (
                    f"{ar_r['question']}\n"
                    f"A. {ar_r['option_a']}\nB. {ar_r['option_b']}\n"
                    f"C. {ar_r['option_c']}\nD. {ar_r['option_d']}"
                )
            else:
                body = r["body"][l]
            p = f"Choose the single best option (A, B, C, or D) for the question below.\n\n{body}\n\nAnswer:"
            out[l][0].append(p)
            out[l][1].append(gold)
    return out


def load_sib200_local() -> Dict[str, List[Tuple[str, str]]]:
    out = {}
    # 1. Official Davlan--sib200 TSVs (en, fr, es, th)
    for short, code in [("en", "eng_Latn"), ("fr", "fra_Latn"), ("es", "spa_Latn"), ("th", "tha_Thai")]:
        tsv = SIB_ROOT / code / "test.tsv"
        with tsv.open("r", encoding="utf-8") as f:
            rows = [(r["text"], r["category"]) for r in csv.DictReader(f, delimiter="\t")]
        out[short] = rows
    # 2. Official benchmark-5plus5 JSONLs (ar, ru, sw)
    for short in ("ar", "ru", "sw"):
        p = SIB_5P5 / f"{short}.jsonl"
        rows = [(r["text"], r["category"]) for r in (json.loads(l) for l in p.open("r", encoding="utf-8"))]
        out[short] = rows
    # 3. Official bn_sib.tsv (bn)
    with SIB_BN_TSV.open("r", encoding="utf-8") as f:
        out["bn"] = [(r["text"], r["category"]) for r in csv.DictReader(f, delimiter="\t")]
    return out


# ---------------------------------------------------------------------------
# Statistical Helpers
# ---------------------------------------------------------------------------
def partial_pearson(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> Tuple[float, float]:
    """Partial Pearson correlation between x and y controlling for covariate z."""
    zx = np.polyfit(z, x, 1)
    zy = np.polyfit(z, y, 1)
    rx = x - np.polyval(zx, z)
    ry = y - np.polyval(zy, z)
    r, p = stats.pearsonr(rx, ry)
    return float(r), float(p)


def compute_corr_summary(
    langs: List[str],
    geo_by_lang: Dict[str, dict],
    bench_scores: Dict[str, float],
    metric_keys: List[str],
) -> Dict[str, dict]:
    y = np.array([bench_scores[l] for l in langs], dtype=np.float64)
    fert = np.array([geo_by_lang[l]["fertility"] for l in langs], dtype=np.float64)
    res = {}
    for mk in metric_keys:
        x = np.array([geo_by_lang[l][mk] for l in langs], dtype=np.float64)
        pr, pp = stats.pearsonr(x, y)
        sr, sp = stats.spearmanr(x, y)
        par_r, par_p = partial_pearson(x, y, fert) if len(langs) >= 5 else (float("nan"), float("nan"))
        res[mk] = {
            "n": len(langs),
            "pearson_r": round(float(pr), 4),
            "pearson_p": round(float(pp), 6),
            "spearman_rho": round(float(sr), 4),
            "spearman_p": round(float(sp), 6),
            "partial_r_ctrl_fert": round(float(par_r), 4),
            "partial_p_ctrl_fert": round(float(par_p), 6),
        }
    return res


def plot_results(out_dir: Path, geo: Dict[str, dict], scores: Dict[str, Dict[str, float]], corrs: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bench_specs = [
        ("belebele", "Belebele Reading (19 langs)"),
        ("xnli", "XNLI Inference (14 langs)"),
        ("gmmlu", "Global-MMLU Knowledge (8 langs)"),
        ("sib200", "SIB-200 Topic (7 langs)"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 7.6), dpi=220)
    tier_colors = {
        "high_latin": "#1d4ed8",
        "high_nonlatin": "#0284c7",
        "mid_latin": "#0f766e",
        "mid_nonlatin": "#059669",
        "low_nonlatin": "#d97706",
        "low_latin": "#dc2626",
        "ultralow_latin": "#7c2d12",
    }
    tier_map = {s: t for s, _, _, t in LANG_META}

    for col, (bkey, btitle) in enumerate(bench_specs):
        langs = [l for l in scores[bkey].keys() if l != "en"]
        ys = np.array([scores[bkey][l] for l in langs])
        for row, (mkey, mlabel) in enumerate([("raw_cosine_peak", "Raw Cosine Peak (LinguaMap)"), ("ov32_parallel_peak", "De-Meaned Top-32 Overlap $O_{32}$ (Ours)")]):
            ax = axes[row, col]
            xs = np.array([geo[l][mkey] for l in langs])
            for x, y, l in zip(xs, ys, langs):
                c = tier_colors.get(tier_map[l], "#334155")
                ax.scatter(x, y, s=52, color=c, edgecolors="white", linewidth=0.6, zorder=3)
                ax.annotate(l.upper(), (x, y), xytext=(4, 2), textcoords="offset points", fontsize=7.5, color="#1f2937")
            # Linear trend line
            slope, intercept = np.polyfit(xs, ys, 1)
            xline = np.linspace(xs.min(), xs.max(), 50)
            ax.plot(xline, slope * xline + intercept, "--", color="#64748b" if row == 0 else "#0f766e", lw=1.4, alpha=0.85)
            st = corrs[bkey]["all"][mkey]
            ax.text(
                0.04, 0.94,
                f"r = {st['pearson_r']:.3f}, ρ = {st['spearman_rho']:.3f}\npartial r = {st['partial_r_ctrl_fert']:.3f}",
                transform=ax.transAxes, va="top", ha="left", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.25", fc="#fff7ed" if row == 0 else "#ecfdf5", ec="#cbd5e1", lw=0.8),
            )
            if row == 0:
                ax.set_title(btitle, fontsize=10.5, fontweight="bold")
            ax.set_xlabel(mlabel, fontsize=8.8)
            if col == 0:
                ax.set_ylabel("Zero-Shot Accuracy (%)", fontsize=9)
            ax.grid(True, linestyle=":", alpha=0.45)

    plt.tight_layout()
    fig.savefig(out_dir / "fig_multibench_correlation.png", dpi=240, bbox_inches="tight")
    fig.savefig(out_dir / "fig_multibench_correlation.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    parser.add_argument("--flores-n", type=int, default=256)
    parser.add_argument("--belebele-n", type=int, default=300)
    parser.add_argument("--belebele-max-len", type=int, default=1536)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--xnli-n", type=int, default=500)
    parser.add_argument("--gmmlu-n", type=int, default=500)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    print(f"[Step6B] Loading {args.model} (BF16, eval, no_grad)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).cuda()
    model.eval()
    n_blocks = model.config.num_hidden_layers
    mid_lo, mid_hi = n_blocks // 3, (2 * n_blocks) // 3  # B12..B23 for 36L

    # ------------------------------------------------------------------
    # Part A: FLORES-200 Geometry across ALL 20 languages
    # ------------------------------------------------------------------
    print(f"[Step6B] Part A: Extracting FLORES-200 ({args.flores_n} sents) across 20 languages...", flush=True)
    flores_texts = load_flores_dev(args.flores_n)
    en_states, en_tok_len = extract_flores_states(model, tokenizer, flores_texts["en"])
    print(f"  EN pivot mean_tokens={en_tok_len:.2f}", flush=True)

    geo: Dict[str, dict] = {}
    for short, code, name, tier in TARGET_LANGS:
        tgt_states, tgt_tok_len = extract_flores_states(model, tokenizer, flores_texts[short])
        fert = tgt_tok_len / max(en_tok_len, 1e-6)
        per_layer = [compute_layer_metrics(en_states[b], tgt_states[b], k=32) for b in range(n_blocks)]

        def _curve(k):
            return [pl[k] for pl in per_layer]

        c_raw = _curve("raw_cosine")
        c_cen = _curve("centered_cosine")
        c_cka = _curve("linear_cka")
        c_ovp = _curve("ov32_parallel")
        c_ovn = _curve("ov32_nonparallel")

        core_par = diagnose_core(c_ovp, tau=0.85)
        core_nonpar = diagnose_core(c_ovn, tau=0.85)
        # Span IoU between parallel and non-parallel core
        s_p = set(range(core_par["core_start"], core_par["core_end"] + 1))
        s_n = set(range(core_nonpar["core_start"], core_nonpar["core_end"] + 1))
        iou = len(s_p & s_n) / max(len(s_p | s_n), 1)

        geo[short] = {
            "code": code,
            "name": name,
            "tier": tier,
            "mean_tokens": round(tgt_tok_len, 2),
            "fertility": round(fert, 4),
            "raw_cosine_peak": round(max(c_raw), 5),
            "raw_cosine_peak_block": int(np.argmax(c_raw)),
            "raw_cosine_mid": round(float(np.mean(c_raw[mid_lo:mid_hi])), 5),
            "centered_cosine_peak": round(max(c_cen), 5),
            "centered_cosine_mid": round(float(np.mean(c_cen[mid_lo:mid_hi])), 5),
            "linear_cka_peak": round(max(c_cka), 5),
            "linear_cka_mid": round(float(np.mean(c_cka[mid_lo:mid_hi])), 5),
            "ov32_parallel_peak": round(max(c_ovp), 5),
            "ov32_parallel_mid": round(float(np.mean(c_ovp[mid_lo:mid_hi])), 5),
            "ov32_nonparallel_peak": round(max(c_ovn), 5),
            "ov32_nonparallel_mid": round(float(np.mean(c_ovn[mid_lo:mid_hi])), 5),
            "core_parallel": core_par,
            "core_nonparallel": core_nonpar,
            "core_par_vs_nonpar_iou": round(iou, 4),
        }
        print(
            f"  {short.upper():2s} ({tier:14s}) | fert={fert:4.2f}x | raw={geo[short]['raw_cosine_peak']:.4f}(B{geo[short]['raw_cosine_peak_block']:02d}) "
            f"| O32_par={geo[short]['ov32_parallel_peak']:.4f}(B{core_par['core_start']}-{core_par['core_end']}) "
            f"| O32_nonpar={geo[short]['ov32_nonparallel_peak']:.4f}(B{core_nonpar['core_start']}-{core_nonpar['core_end']}, IoU={iou:.2f})",
            flush=True,
        )
        del tgt_states

    # ------------------------------------------------------------------
    # Part B: Zero-Shot Benchmark Evaluations
    # ------------------------------------------------------------------
    scores: Dict[str, Dict[str, float]] = {"belebele": {}, "xnli": {}, "gmmlu": {}, "sib200": {}}

    print(f"\n[Step6B] Part B1: Belebele ({args.belebele_n} matched items, max_len={args.belebele_max_len}, 20 languages)...", flush=True)
    bel_data = load_belebele_matched(args.belebele_n)
    for short, *_ in LANG_META:
        prompts, golds = bel_data[short]
        acc = eval_single_token_mc(
            model, tokenizer, prompts, golds, ["A", "B", "C", "D"],
            batch_size=max(2, args.batch_size // 2) if args.belebele_max_len > 768 else args.batch_size,
            max_length=args.belebele_max_len,
        )
        scores["belebele"][short] = acc
        print(f"  Belebele {short.upper():2s}: {acc:.2f}%", flush=True)

    print(f"\n[Step6B] Part B2: XNLI ({args.xnli_n} matched items, 15 languages)...", flush=True)
    xnli_data = load_xnli_matched(args.xnli_n)
    for short, (prompts, golds) in xnli_data.items():
        acc = eval_single_token_mc(model, tokenizer, prompts, golds, ["A", "B", "C"], batch_size=args.batch_size * 2, max_length=384)
        scores["xnli"][short] = acc
        print(f"  XNLI     {short.upper():2s}: {acc:.2f}%", flush=True)

    print(f"\n[Step6B] Part B3: Global-MMLU ({args.gmmlu_n} matched items, 9 languages)...", flush=True)
    gmmlu_data = load_gmmlu_matched(args.gmmlu_n)
    for short, (prompts, golds) in gmmlu_data.items():
        acc = eval_single_token_mc(model, tokenizer, prompts, golds, ["A", "B", "C", "D"], batch_size=args.batch_size, max_length=768)
        scores["gmmlu"][short] = acc
        print(f"  G-MMLU   {short.upper():2s}: {acc:.2f}%", flush=True)

    print("\n[Step6B] Part B4: SIB-200 (204 test items, acc_norm, 8 languages)...", flush=True)
    sib_data = load_sib200_local()
    for short, rows in sib_data.items():
        acc = eval_sib200_acc_norm(model, tokenizer, rows)
        scores["sib200"][short] = acc
        print(f"  SIB-200  {short.upper():2s}: {acc:.2f}%", flush=True)

    # ------------------------------------------------------------------
    # Part C: Correlations & Parallel vs Non-Parallel Agreement
    # ------------------------------------------------------------------
    metric_keys = [
        "raw_cosine_peak",
        "raw_cosine_mid",
        "centered_cosine_peak",
        "linear_cka_peak",
        "ov32_parallel_peak",
        "ov32_parallel_mid",
        "ov32_nonparallel_peak",
        "ov32_nonparallel_mid",
    ]
    corrs = {}
    for bkey in ("belebele", "xnli", "gmmlu", "sib200"):
        all_tgt = [l for l in scores[bkey].keys() if l != "en"]
        corrs[bkey] = {"all": compute_corr_summary(all_tgt, geo, scores[bkey], metric_keys)}
        s7 = [l for l in all_tgt if l in STEP1A_7]
        if len(s7) >= 5:
            corrs[bkey]["step1a_overlap"] = compute_corr_summary(s7, geo, scores[bkey], metric_keys)

    # Parallel vs Non-Parallel O_32 agreement across all 19 target languages
    p_vals = np.array([geo[l]["ov32_parallel_peak"] for l, *_ in TARGET_LANGS])
    np_vals = np.array([geo[l]["ov32_nonparallel_peak"] for l, *_ in TARGET_LANGS])
    par_vs_nonpar = {
        "n_langs": len(TARGET_LANGS),
        "peak_pearson_r": round(float(stats.pearsonr(p_vals, np_vals)[0]), 5),
        "peak_spearman_rho": round(float(stats.spearmanr(p_vals, np_vals)[0]), 5),
        "mean_core_iou": round(float(np.mean([geo[l]["core_par_vs_nonpar_iou"] for l, *_ in TARGET_LANGS])), 4),
        "mean_peak_block_abs_diff": round(
            float(np.mean([abs(geo[l]["core_parallel"]["peak_block"] - geo[l]["core_nonparallel"]["peak_block"]) for l, *_ in TARGET_LANGS])), 3
        ),
    }

    elapsed = round(time.monotonic() - t0, 1)
    payload = {
        "model": args.model,
        "elapsed_sec": elapsed,
        "en_mean_tokens": round(en_tok_len, 2),
        "geometry": geo,
        "scores": scores,
        "correlations": corrs,
        "parallel_vs_nonparallel_o32": par_vs_nonpar,
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Render clean Chinese Markdown report
    lines = [
        "# Step 6B 多基准 × 19 语种几何度量相关性与非平行一致性全量报告",
        "",
        f"- **底座模型**：`{args.model}`（零训练纯前向推理，总耗时 `{elapsed}s`）",
        f"- **平行 vs 非平行 $O_{{32}}$（19 语严格零句对重合）**：峰值 Pearson `r = {par_vs_nonpar['peak_pearson_r']}`，Spearman `ρ = {par_vs_nonpar['peak_spearman_rho']}`，核心区间平均 IoU = `{par_vs_nonpar['mean_core_iou']}`，峰位平均层差 = `{par_vs_nonpar['mean_peak_block_abs_diff']}` 层。",
        "",
        "## 一、4 大基准相关性汇总（Pearson r / Spearman ρ / 控词元膨胀偏相关）",
        "",
        "| Benchmark (语种数) | 指标 | Pearson r (p) | Spearman ρ (p) | 控 Fertility 偏相关 r (p) |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ]
    for bkey, bname in [("belebele", "Belebele (19 langs)"), ("xnli", "XNLI (14 langs)"), ("gmmlu", "Global-MMLU (8 langs)"), ("sib200", "SIB-200 (7 langs)")]:
        for mk in ("raw_cosine_peak", "raw_cosine_mid", "centered_cosine_peak", "linear_cka_peak", "ov32_parallel_peak", "ov32_nonparallel_peak"):
            s = corrs[bkey]["all"][mk]
            lines.append(
                f"| {bname} | `{mk}` | **{s['pearson_r']:.4f}** ({s['pearson_p']:.4g}) | **{s['spearman_rho']:.4f}** ({s['spearman_p']:.4g}) | **{s['partial_r_ctrl_fert']:.4f}** ({s['partial_p_ctrl_fert']:.4g}) |"
            )
    lines += [
        "",
        "## 二、全量 19 语种逐项明细（几何度量 + 4 项下游准确率）",
        "",
        "| 语言 | 层级 | Fertility | RawCos(Peak/层) | CKA | $O_{32}$平行(核) | $O_{32}$非平行(核) | Belebele | XNLI | G-MMLU | SIB-200 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for short, _, _, tier in TARGET_LANGS:
        g = geo[short]
        cp, cn = g["core_parallel"], g["core_nonparallel"]
        b_s = f"{scores['belebele'].get(short, 0):.2f}" if short in scores["belebele"] else "—"
        x_s = f"{scores['xnli'].get(short, 0):.2f}" if short in scores["xnli"] else "—"
        m_s = f"{scores['gmmlu'].get(short, 0):.2f}" if short in scores["gmmlu"] else "—"
        s_s = f"{scores['sib200'].get(short, 0):.2f}" if short in scores["sib200"] else "—"
        lines.append(
            f"| **{short.upper()}** | {tier} | {g['fertility']:.2f}× | {g['raw_cosine_peak']:.4f} (B{g['raw_cosine_peak_block']}) | {g['linear_cka_peak']:.4f} | "
            f"{g['ov32_parallel_peak']:.4f} (B{cp['core_start']}–{cp['core_end']}) | {g['ov32_nonparallel_peak']:.4f} (B{cn['core_start']}–{cn['core_end']}) | "
            f"{b_s} | {x_s} | {m_s} | {s_s} |"
        )
    (out_dir / "SUMMARY_ZH.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    plot_results(out_dir, geo, scores, corrs)
    print(f"\n[Step6B] COMPLETE in {elapsed}s! Saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
