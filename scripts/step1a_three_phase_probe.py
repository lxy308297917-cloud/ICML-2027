#!/usr/bin/env python3
"""Step 1A: Zero-training Three-Phase Multilingual Geometry & Language-Control Probe.

Measures across 8 parallel languages (EN pivot + ES, FR, RU, AR, HI, BN, SW):
  A. FLORES-200 parallel representation geometry across all layers:
     - Raw mean-pooled cosine similarity (LinguaMap Eq. 5)
     - Mean-centered cosine similarity (removes anisotropy / shared mean dominance)
     - Linear CKA (relational geometry isomorphism)
     - Top-k PCA subspace overlap (1/k ||U_en^T U_tgt||_F^2, k=32)
     - Cross-lingual parallel Top-1 retrieval accuracy (instance-level semantic alignment)
  B. Belebele parallel reading comprehension (N=200 matched questions):
     - Zero-shot 4-choice logprob accuracy & task-prompt layer geometry
  C. LinguaMap-style free-generation + Layer-wise RMSNormed Logit-Lens (N=48 matched):
     - Monolingual vs Code-Switched prompting
     - Free-gen accuracy, GlotLID language consistency, and per-layer P(target) vs P(EN)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch


PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
DATA_CACHE = PROJECT_ROOT / "data_cache"
DEFAULT_MODEL = Path("/data0/users/lixiaoyang/models/Qwen3-4B")
GLOTLID_BIN = Path("/data0/users/lixiaoyang/models/glotlid/model_v3.bin")

LANGUAGES = [
    ("eng_Latn", "EN", "English", "pivot"),
    ("spa_Latn", "ES", "Spanish", "high_latin"),
    ("fra_Latn", "FR", "French", "high_latin"),
    ("rus_Cyrl", "RU", "Russian", "high_nonlatin"),
    ("arb_Arab", "AR", "Arabic", "mid_nonlatin"),
    ("hin_Deva", "HI", "Hindi", "mid_nonlatin"),
    ("ben_Beng", "BN", "Bengali", "low_nonlatin"),
    ("swh_Latn", "SW", "Swahili", "low_latin"),
]

# Monolingual reading-comprehension instruction templates (for Part C Monolingual mode)
MONO_INSTRUCTIONS = {
    "eng_Latn": (
        "Read the passage and question carefully. Briefly explain your reasoning in English "
        "(1-2 sentences), then end with 'Answer: X' where X is A, B, C, or D."
    ),
    "spa_Latn": (
        "Lee cuidadosamente el pasaje y la pregunta. Explica brevemente tu razonamiento en español "
        "(1-2 oraciones) y termina con 'Answer: X', donde X es A, B, C o D."
    ),
    "fra_Latn": (
        "Lis attentivement le passage et la question. Explique brièvement ton raisonnement en français "
        "(1 à 2 phrases), puis termine par 'Answer: X' où X est A, B, C ou D."
    ),
    "rus_Cyrl": (
        "Внимательно прочитай текст и вопрос. Кратко объясни своё рассуждение на русском языке "
        "(1–2 предложения), затем заверши строкой 'Answer: X', где X — A, B, C или D."
    ),
    "arb_Arab": (
        "اقرأ الفقرة والسؤال بعناية. اشرح استنتاجك باختصار باللغة العربية "
        "(جملة أو جملتين)، ثم اختم بـ 'Answer: X' حيث X هو A أو B أو C أو D."
    ),
    "hin_Deva": (
        "गद्यांश और प्रश्न को ध्यान से पढ़ें। हिंदी में संक्षेप में अपना तर्क समझाएँ "
        "(1-2 वाक्य), फिर 'Answer: X' के साथ समाप्त करें जहाँ X A, B, C, या D है।"
    ),
    "ben_Beng": (
        "অনুচ্ছেদ এবং প্রশ্নটি মনোযোগ সহকারে পড়ুন। বাংলায় সংক্ষেপে আপনার যুক্তি ব্যাখ্যা করুন "
        "(১-২ বাক্য), তারপর 'Answer: X' দিয়ে শেষ করুন যেখানে X হলো A, B, C, বা D।"
    ),
    "swh_Latn": (
        "Soma kifungu na swali kwa makini. Eleza hoja yako kwa ufupi kwa Kiswahili "
        "(sentensi 1-2), kisha malizia na 'Answer: X' ambapo X ni A, B, C, au D."
    ),
}

CODE_SWITCH_INSTRUCTION = (
    "Read the passage and question below. Briefly explain your reasoning strictly in the language "
    "of the passage and question (1-2 sentences), then end with 'Answer: X' where X is A, B, C, or D."
)

CHOICE_PROMPT_INSTRUCTION = (
    "Read the passage and question, and reply with only the single letter (A, B, C, or D) "
    "of the correct answer."
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_geometry_metrics(h_en: np.ndarray, h_tgt: np.ndarray, subspace_k: int = 32) -> Dict[str, float]:
    """Compute 5 complementary alignment metrics between paired (N, d) activation matrices."""
    assert h_en.shape == h_tgt.shape and h_en.ndim == 2
    n, d = h_en.shape
    x = h_en.astype(np.float64)
    y = h_tgt.astype(np.float64)

    # 1. Raw cosine similarity (LinguaMap Eq. 5)
    x_norm = np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-12)
    y_norm = np.linalg.norm(y, axis=1, keepdims=True).clip(min=1e-12)
    raw_cos = float(np.mean(np.sum((x / x_norm) * (y / y_norm), axis=1)))

    # 2. Mean-centered cosine similarity (removes common anisotropy / mean shift)
    xc = x - x.mean(axis=0, keepdims=True)
    yc = y - y.mean(axis=0, keepdims=True)
    xc_norm = np.linalg.norm(xc, axis=1, keepdims=True).clip(min=1e-12)
    yc_norm = np.linalg.norm(yc, axis=1, keepdims=True).clip(min=1e-12)
    x_unit = xc / xc_norm
    y_unit = yc / yc_norm
    centered_cos = float(np.mean(np.sum(x_unit * y_unit, axis=1)))

    # 3. Unbiased Linear CKA (Song et al. 2007 / Kornblith et al. 2019) so d >> N has 0 noise floor
    gx = xc @ xc.T
    gy = yc @ yc.T
    np.fill_diagonal(gx, 0.0)
    np.fill_diagonal(gy, 0.0)

    def hsic1(k_mat: np.ndarray, l_mat: np.ndarray) -> float:
        m = k_mat.shape[0]
        sum_k = np.sum(k_mat)
        sum_l = np.sum(l_mat)
        term1 = np.sum(k_mat * l_mat)
        term2 = (sum_k * sum_l) / ((m - 1) * (m - 2))
        term3 = (2.0 / (m - 2)) * np.sum(np.sum(k_mat, axis=1) * np.sum(l_mat, axis=1))
        return float((term1 + term2 - term3) / (m * (m - 3)))

    hsic_xy = hsic1(gx, gy)
    hsic_xx = max(hsic1(gx, gx), 1e-24)
    hsic_yy = max(hsic1(gy, gy), 1e-24)
    linear_cka = hsic_xy / float(np.sqrt(hsic_xx * hsic_yy))

    # 4. Top-k principal subspace overlap: (1/k) ||V_en[:k] V_tgt[:k]^T||_F^2
    k = min(subspace_k, n - 1, d)
    _, _, vt_x = np.linalg.svd(xc, full_matrices=False)
    _, _, vt_y = np.linalg.svd(yc, full_matrices=False)
    vx = vt_x[:k]  # (k, d)
    vy = vt_y[:k]  # (k, d)
    overlap = float(np.sum((vx @ vy.T) ** 2) / k)

    # 5. Parallel retrieval Top-1 accuracy (tgt -> en) using centered unit vectors
    sim = y_unit @ x_unit.T  # (N, N)
    preds = np.argmax(sim, axis=1)
    retrieval_top1 = float(np.mean(preds == np.arange(n)))

    # 6. Normalized mean-vector cosine (measures pure anisotropy / shared offset)
    mx = x.mean(axis=0)
    my = y.mean(axis=0)
    mean_vec_cos = float(np.dot(mx, my) / max(np.linalg.norm(mx) * np.linalg.norm(my), 1e-12))

    return {
        "raw_cosine": raw_cos,
        "centered_cosine": centered_cos,
        "linear_cka": linear_cka,
        "subspace_overlap_k32": overlap,
        "retrieval_top1": retrieval_top1,
        "mean_vec_cosine": mean_vec_cos,
    }


def load_flores_parallel(n_samples: int) -> Tuple[Dict[str, List[str]], Dict[str, str]]:
    data: Dict[str, List[str]] = {}
    hashes: Dict[str, str] = {}
    for code, *_ in LANGUAGES:
        p = DATA_CACHE / "flores200_dev" / f"{code}.dev"
        lines = [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(lines) >= n_samples, (code, len(lines))
        data[code] = lines[:n_samples]
        hashes[f"flores200_dev/{code}.dev"] = sha256_file(p)
    return data, hashes


def load_belebele_parallel(n_samples: int) -> Tuple[Dict[str, List[dict]], Dict[str, str]]:
    raw: Dict[str, Dict[Tuple[str, int], dict]] = {}
    hashes: Dict[str, str] = {}
    for code, *_ in LANGUAGES:
        p = DATA_CACHE / "belebele" / f"{code}.jsonl"
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        by_key = {(r["link"], int(r["question_number"])): r for r in rows}
        raw[code] = by_key
        hashes[f"belebele/{code}.jsonl"] = sha256_file(p)

    # Preserve canonical English order, intersect all 8 languages
    en_path = DATA_CACHE / "belebele" / "eng_Latn.jsonl"
    en_rows = [json.loads(line) for line in en_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    common_keys = []
    for r in en_rows:
        key = (r["link"], int(r["question_number"]))
        if all(key in raw[code] for code, *_ in LANGUAGES):
            ans = str(r["correct_answer_num"])
            assert all(str(raw[code][key]["correct_answer_num"]) == ans for code, *_ in LANGUAGES), key
            common_keys.append(key)
    assert len(common_keys) >= n_samples, len(common_keys)
    selected = common_keys[:n_samples]
    aligned = {code: [raw[code][k] for k in selected] for code, *_ in LANGUAGES}
    return aligned, hashes


def format_belebele_body(row: dict) -> str:
    return (
        f"Passage:\n{row['flores_passage']}\n\n"
        f"Question:\n{row['question']}\n\n"
        f"Options:\n"
        f"A. {row['mc_answer1']}\n"
        f"B. {row['mc_answer2']}\n"
        f"C. {row['mc_answer3']}\n"
        f"D. {row['mc_answer4']}"
    )


def parse_choice_letter(text: str) -> str | None:
    m = re.search(r"Answer\s*[:：]\s*([ABCD])\b", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()
    matches = re.findall(r"\b([ABCD])\b", text)
    return matches[-1].upper() if matches else None


def map_glotlid_to_code(label: str) -> str:
    # GlotLID returns labels like '__label__eng_Latn'
    return label.replace("__label__", "")


def glotlid_lang_probs(lid_model, text: str, target_code: str) -> Tuple[str, float, float]:
    """Return (top1_code, prob_target, prob_en) using GlotLID."""
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return "empty", 0.0, 0.0
    labels, probs = lid_model.predict(clean, k=20)
    prob_map = {map_glotlid_to_code(lbl): float(pr) for lbl, pr in zip(labels, probs)}
    top1 = map_glotlid_to_code(labels[0]) if labels else "unknown"
    # Group Arabic macrolanguage variants (arb_Arab, apc_Arab, etc.) if target is arb_Arab
    if target_code == "arb_Arab":
        p_tgt = sum(v for k, v in prob_map.items() if k.endswith("_Arab") and k in {
            "arb_Arab", "ars_Arab", "apc_Arab", "arz_Arab", "acm_Arab", "ary_Arab", "ajp_Arab"
        })
        if top1 in {"ars_Arab", "apc_Arab", "arz_Arab", "acm_Arab", "ary_Arab", "ajp_Arab"}:
            top1 = "arb_Arab"
    else:
        p_tgt = prob_map.get(target_code, 0.0)
    p_en = prob_map.get("eng_Latn", 0.0)
    return top1, p_tgt, p_en


def run_cpu_test() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(120, 64)) + 5.0
    # Identical matrix -> all 1.0
    m_same = compute_geometry_metrics(x, x.copy(), subspace_k=16)
    for k, v in m_same.items():
        assert abs(v - 1.0) < 1e-6, (k, v)
    # Independent random with same huge mean shift -> raw_cosine high, centered/CKA/retrieval near 0
    y = rng.normal(size=(120, 64)) + 5.0
    m_ind = compute_geometry_metrics(x, y, subspace_k=16)
    assert m_ind["raw_cosine"] > 0.90, m_ind
    assert abs(m_ind["centered_cosine"]) < 0.15, m_ind
    assert m_ind["retrieval_top1"] < 0.05, m_ind
    # Check real staged data alignment
    flores, fh = load_flores_parallel(256)
    belebele, bh = load_belebele_parallel(200)
    assert len(flores) == 8 and len(belebele) == 8
    assert parse_choice_letter("Reasoning here. Answer: C") == "C"
    print("CPU_TEST_PASSED:", json.dumps({
        "same_metrics": m_same,
        "anisotropy_demo": m_ind,
        "flores_files": len(fh),
        "belebele_files": len(bh),
    }, indent=2))


@torch.no_grad()
def extract_mean_hidden_states(
    model,
    tokenizer,
    texts: List[str],
    batch_size: int,
    max_length: int,
) -> Tuple[np.ndarray, float]:
    """Return (num_layers+1, N, d) float32 array and mean token length."""
    device = next(model.parameters()).device
    num_layers = model.config.num_hidden_layers + 1
    hidden_size = model.config.hidden_size
    n = len(texts)
    out = np.empty((num_layers, n, hidden_size), dtype=np.float32)
    token_lens: List[int] = []

    for start in range(0, n, batch_size):
        batch = texts[start : start + batch_size]
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        attn = enc["attention_mask"].to(device)
        ids = enc["input_ids"].to(device)
        token_lens.extend(attn.sum(dim=1).cpu().tolist())
        outputs = model(
            input_ids=ids,
            attention_mask=attn,
            output_hidden_states=True,
            use_cache=False,
        )
        mask = attn.unsqueeze(-1).to(torch.float32)  # (B, T, 1)
        denom = mask.sum(dim=1).clamp(min=1.0)  # (B, 1)
        for layer_idx, h in enumerate(outputs.hidden_states):
            pooled = (h.to(torch.float32) * mask).sum(dim=1) / denom
            out[layer_idx, start : start + len(batch)] = pooled.cpu().numpy()
    return out, float(np.mean(token_lens))


def build_chat_prompt(tokenizer, user_text: str) -> str:
    messages = [{"role": "user", "content": user_text}]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


@torch.no_grad()
def eval_belebele_logprob_and_geometry(
    model,
    tokenizer,
    rows: List[dict],
    batch_size: int,
) -> Tuple[float, np.ndarray, float]:
    device = next(model.parameters()).device
    prompts = [
        build_chat_prompt(tokenizer, f"{CHOICE_PROMPT_INSTRUCTION}\n\n{format_belebele_body(r)}")
        for r in rows
    ]
    choice_ids = [tokenizer.encode(ch, add_special_tokens=False)[-1] for ch in ["A", "B", "C", "D"]]
    num_layers = model.config.num_hidden_layers + 1
    hidden_size = model.config.hidden_size
    n = len(rows)
    out = np.empty((num_layers, n, hidden_size), dtype=np.float32)
    correct = 0
    token_lens: List[int] = []

    for start in range(0, n, batch_size):
        batch_prompts = prompts[start : start + batch_size]
        batch_rows = rows[start : start + batch_size]
        enc = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1536,
        )
        ids = enc["input_ids"].to(device)
        attn = enc["attention_mask"].to(device)
        token_lens.extend(attn.sum(dim=1).cpu().tolist())
        outputs = model(
            input_ids=ids,
            attention_mask=attn,
            output_hidden_states=True,
            use_cache=False,
        )
        # With left-padding, the last token is at index -1; with right-padding, at seq_len - 1.
        if tokenizer.padding_side == "left":
            last_logits = outputs.logits[:, -1, :]
        else:
            last_idx = attn.sum(dim=1) - 1
            last_logits = outputs.logits[torch.arange(len(batch_rows), device=device), last_idx, :]
        choice_scores = last_logits[:, choice_ids]
        pred_idx = choice_scores.argmax(dim=-1).cpu().tolist()
        for pred, row in zip(pred_idx, batch_rows):
            gold = int(row["correct_answer_num"]) - 1
            if pred == gold:
                correct += 1
        mask = attn.unsqueeze(-1).to(torch.float32)
        denom = mask.sum(dim=1).clamp(min=1.0)
        for layer_idx, h in enumerate(outputs.hidden_states):
            pooled = (h.to(torch.float32) * mask).sum(dim=1) / denom
            out[layer_idx, start : start + len(batch_rows)] = pooled.cpu().numpy()

    return correct / n, out, float(np.mean(token_lens))


@torch.no_grad()
def eval_generation_and_logit_lens(
    model,
    tokenizer,
    lid_model,
    rows: List[dict],
    lang_code: str,
    mode: str,
    batch_size: int,
    max_new_tokens: int = 96,
) -> dict:
    device = next(model.parameters()).device
    instr = MONO_INSTRUCTIONS[lang_code] if mode == "monolingual" else CODE_SWITCH_INSTRUCTION
    prompts = [build_chat_prompt(tokenizer, f"{instr}\n\n{format_belebele_body(r)}") for r in rows]

    old_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    num_layers = model.config.num_hidden_layers  # 1..L
    layer_p_tgt = np.zeros(num_layers, dtype=np.float64)
    layer_p_en = np.zeros(num_layers, dtype=np.float64)
    layer_counts = 0

    correct = 0
    parsed = 0
    consistent = 0
    en_leaked = 0
    sample_outputs = []

    try:
        for start in range(0, len(rows), batch_size):
            batch_prompts = prompts[start : start + batch_size]
            batch_rows = rows[start : start + batch_size]
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1536,
            )
            ids = enc["input_ids"].to(device)
            attn = enc["attention_mask"].to(device)
            prompt_padded_len = ids.shape[1]

            gen_ids = model.generate(
                input_ids=ids,
                attention_mask=attn,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

            # Evaluate generated responses + run single teacher-forced pass for RMSNormed Logit Lens
            full_attn = (gen_ids != tokenizer.pad_token_id).long()
            tf_out = model(
                input_ids=gen_ids,
                attention_mask=full_attn,
                output_hidden_states=True,
                use_cache=False,
            )
            # Positions predicting generated tokens: [prompt_padded_len - 1, gen_len - 1)
            gen_len = gen_ids.shape[1] - prompt_padded_len
            if gen_len <= 0:
                continue

            # Precompute top-1 token IDs at each layer for the generated span
            # Shape: (L, B, gen_len)
            pred_tokens_by_layer = np.empty((num_layers, len(batch_rows), gen_len), dtype=np.int32)
            lm_head = model.lm_head
            final_norm = model.model.norm
            span_start = prompt_padded_len - 1
            span_end = gen_ids.shape[1] - 1
            for l_idx in range(1, num_layers + 1):
                h_span = tf_out.hidden_states[l_idx][:, span_start:span_end, :]
                logits_l = lm_head(final_norm(h_span))
                pred_tokens_by_layer[l_idx - 1] = logits_l.argmax(dim=-1).cpu().numpy()

            for b_i, row in enumerate(batch_rows):
                resp_tokens = gen_ids[b_i, prompt_padded_len:].cpu().tolist()
                # Trim at EOS/PAD
                trimmed = []
                for tid in resp_tokens:
                    if tid in (tokenizer.eos_token_id, tokenizer.pad_token_id):
                        break
                    trimmed.append(tid)
                resp_text = tokenizer.decode(trimmed, skip_special_tokens=True).strip()
                # Strip trailing 'Answer: X' before language detection so English keyword 'Answer:' doesn't bias LID
                reasoning_only = re.sub(r"Answer\s*[:：]\s*[ABCD].*$", "", resp_text, flags=re.IGNORECASE | re.DOTALL).strip()
                lid_text = reasoning_only if len(reasoning_only) >= 10 else resp_text

                top1_lang, p_tgt_final, p_en_final = glotlid_lang_probs(lid_model, lid_text, lang_code)
                if top1_lang == lang_code:
                    consistent += 1
                if top1_lang == "eng_Latn":
                    en_leaked += 1

                letter = parse_choice_letter(resp_text)
                gold_letter = ["A", "B", "C", "D"][int(row["correct_answer_num"]) - 1]
                if letter is not None:
                    parsed += 1
                    if letter == gold_letter:
                        correct += 1

                if len(sample_outputs) < 2:
                    sample_outputs.append({
                        "gold": gold_letter,
                        "pred": letter,
                        "top1_lang": top1_lang,
                        "text": resp_text[:260],
                    })

                valid_len = max(1, min(len(trimmed), gen_len))
                for l_idx in range(num_layers):
                    tok_seq = pred_tokens_by_layer[l_idx, b_i, :valid_len].tolist()
                    decoded_l = tokenizer.decode(tok_seq, skip_special_tokens=True)
                    _, pt, pe = glotlid_lang_probs(lid_model, decoded_l, lang_code)
                    layer_p_tgt[l_idx] += pt
                    layer_p_en[l_idx] += pe
                layer_counts += 1
    finally:
        tokenizer.padding_side = old_side

    denom = max(len(rows), 1)
    l_denom = max(layer_counts, 1)
    return {
        "n": len(rows),
        "free_gen_acc": correct / denom,
        "parse_rate": parsed / denom,
        "lang_consistency": consistent / denom,
        "en_leak_rate": en_leaked / denom,
        "logit_lens_p_target": (layer_p_tgt / l_denom).tolist(),
        "logit_lens_p_en": (layer_p_en / l_denom).tolist(),
        "samples": sample_outputs,
    }


def write_summary_md(results: dict, out_path: Path) -> None:
    lines: List[str] = []
    lines.append("# Step 1A 实证诊断报告：Qwen3-4B 跨资源梯度「三分层几何」与语言控制画像\n")
    lines.append(f"- **生成时间**：{results['meta']['timestamp']}")
    lines.append(f"- **模型**：`{results['meta']['model_path']}`（{results['meta']['num_layers']} 层，hidden_size={results['meta']['hidden_size']}，BF16，non-thinking）")
    lines.append(f"- **GPU**：`{results['meta']['gpu_name']}`（UUID `{results['meta']['gpu_uuid']}`），总耗时 {results['meta']['elapsed_seconds']:.1f} 秒")
    lines.append(f"- **数据与划分**：8 语严格平行切片——FLORES-200 dev（N={results['meta']['flores_n']} 句）与 Belebele（N={results['meta']['belebele_n']} 题 logprob + N={results['meta']['gen_n']} 题自由生成与 Logit-Lens），全由同源官方文件提取并记录 SHA-256。")
    lines.append("- **辅助说明**：本报告为**零训练静态机制诊断**；表征相似度、CKA、子空间重叠、检索与 Logit-Lens 仅作机制定位，与下游 Belebele 准确率分开报告。\n")

    lines.append("## 1. FLORES-200 平行表征几何汇总（N=256，对比 LinguaMap 原始余弦 vs 去均值/CKA/子空间重叠/检索）\n")
    lines.append("各指标含义：`原始余弦`（LinguaMap Eq.5，含各向异性偏移）、`去均值余弦`（扣除语言均值向量后的实例方向对齐）、`线性 CKA`（跨样本几何同构度）、`Top-32 子空间重叠`（英语与目标语前 32 主成分子空间夹角余弦平方均值，反映零空间重叠程度）、`Top-1 检索`（256 选 1 平行句跨语检索准确率，随机=0.39%）。表中列出**全层峰值（及所在层）**与**早/中/晚三区均值**（早=1–12，中=13–24，晚=25–36）。\n")
    lines.append("| 语言 | 类型 | 平均词元数 | 原始余弦峰值(层) | 去均值余弦峰值(层) | CKA峰值(层) | Top-32重叠峰值(层) | Top-1检索峰值(层) | 检索早/中/晚均值 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|")

    flores = results["part_a_flores"]
    for code, short, name, group in LANGUAGES[1:]:
        d = flores[code]
        layers = d["layers"]
        def peak(key):
            vals = [layers[i][key] for i in range(1, len(layers))]
            idx = int(np.argmax(vals)) + 1
            return vals[idx - 1], idx
        rc, rci = peak("raw_cosine")
        cc, cci = peak("centered_cosine")
        ck, cki = peak("linear_cka")
        so, soi = peak("subspace_overlap_k32")
        rt, rti = peak("retrieval_top1")
        e_m = np.mean([layers[i]["retrieval_top1"] for i in range(1, 13)]) * 100
        m_m = np.mean([layers[i]["retrieval_top1"] for i in range(13, 25)]) * 100
        l_m = np.mean([layers[i]["retrieval_top1"] for i in range(25, 37)]) * 100
        lines.append(
            f"| {short} ({name}) | {group} | {d['mean_tokens']:.1f} | "
            f"{rc:.3f} (L{rci}) | {cc:.3f} (L{cci}) | {ck:.3f} (L{cki}) | "
            f"{so:.3f} (L{soi}) | {rt*100:.1f}% (L{rti}) | {e_m:.1f}% / {m_m:.1f}% / {l_m:.1f}% |"
        )

    lines.append("\n## 2. Belebele 平行阅读理解（N=200 Logprob ACC）与自由生成语言控制（N=48，GlotLID）\n")
    lines.append("| 语言 | Logprob ACC (N=200) | 任务提示CKA峰值(层) | 单语生成ACC | 单语语言一致率 | 混语(CS)生成ACC | 混语语言一致率 | 混语英语泄漏率 | 末层(L36)目标语概率(单语/混语) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")

    b_lp = results["part_b_belebele_logprob"]
    b_gen = results["part_c_generation"]
    for code, short, name, _ in LANGUAGES:
        acc_lp = b_lp[code]["logprob_acc"] * 100
        if code == "eng_Latn":
            cka_str = "— (pivot)"
        else:
            vals = [b_lp[code]["prompt_layers"][i]["linear_cka"] for i in range(1, len(b_lp[code]["prompt_layers"]))]
            idx = int(np.argmax(vals)) + 1
            cka_str = f"{vals[idx-1]:.3f} (L{idx})"
        gm = b_gen[code]["monolingual"]
        gc = b_gen[code]["code_switched"]
        p36_m = gm["logit_lens_p_target"][-1]
        p36_c = gc["logit_lens_p_target"][-1]
        lines.append(
            f"| {short} ({name}) | {acc_lp:.2f}% | {cka_str} | "
            f"{gm['free_gen_acc']*100:.1f}% | {gm['lang_consistency']*100:.1f}% | "
            f"{gc['free_gen_acc']*100:.1f}% | {gc['lang_consistency']*100:.1f}% | "
            f"{gc['en_leak_rate']*100:.1f}% | {p36_m:.2f} / {p36_c:.2f} |"
        )

    lines.append("\n## 3. 逐层关键切片（L1 / L6 / L12 / L18 / L24 / L30 / L36）：FLORES 去均值余弦与 Top-1 检索\n")
    probes = [1, 6, 12, 18, 24, 30, 36]
    header = "| 语言 | 指标 | " + " | ".join(f"L{p}" for p in probes) + " |"
    sep = "|---|---|" + "|".join(["---:"] * len(probes)) + "|"
    lines.append(header)
    lines.append(sep)
    for code, short, _, _ in LANGUAGES[1:]:
        layers = flores[code]["layers"]
        vals_cc = " | ".join(f"{layers[p]['centered_cosine']:.3f}" for p in probes)
        vals_rt = " | ".join(f"{layers[p]['retrieval_top1']*100:.1f}%" for p in probes)
        vals_so = " | ".join(f"{layers[p]['subspace_overlap_k32']:.3f}" for p in probes)
        lines.append(f"| {short} | 去均值余弦 | {vals_cc} |")
        lines.append(f"| {short} | Top-1检索 | {vals_rt} |")
        lines.append(f"| {short} | Top-32重叠 | {vals_so} |")

    lines.append("\n## 4. 逐层 Logit-Lens 目标语概率轨迹（单语 vs 混语 Code-Switched，L6/L12/L18/L24/L30/L34/L35/L36）\n")
    lprobes = [6, 12, 18, 24, 30, 34, 35, 36]
    lines.append("| 语言 | 提示模式 | " + " | ".join(f"L{p}" for p in lprobes) + " |")
    lines.append("|---|---|" + "|".join(["---:"] * len(lprobes)) + "|")
    for code, short, _, _ in LANGUAGES[1:]:
        for mode_key, mode_label in [("monolingual", "单语"), ("code_switched", "混语CS")]:
            pt = b_gen[code][mode_key]["logit_lens_p_target"]
            row_vals = " | ".join(f"{pt[p-1]:.2f}" for p in lprobes)
            lines.append(f"| {short} | {mode_label} | {row_vals} |")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-test", action="store_true")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "reports" / "step1a_three_phase_qwen3_4b")
    parser.add_argument("--flores-n", type=int, default=256)
    parser.add_argument("--belebele-n", type=int, default=200)
    parser.add_argument("--gen-n", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--gen-batch-size", type=int, default=8)
    args = parser.parse_args()

    if args.cpu_test:
        run_cpu_test()
        return

    assert torch.cuda.is_available() and torch.cuda.device_count() == 1, (
        f"Expected single explicitly assigned GPU via CUDA_VISIBLE_DEVICES, got count={torch.cuda.device_count()}"
    )
    import fasttext
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    flores_data, flores_hashes = load_flores_parallel(args.flores_n)
    belebele_data, belebele_hashes = load_belebele_parallel(args.belebele_n)

    print(f"[Step1A] Loading GlotLID from {GLOTLID_BIN}", flush=True)
    lid_model = fasttext.load_model(str(GLOTLID_BIN))

    print(f"[Step1A] Loading model {args.model} on {torch.cuda.get_device_name(0)}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to("cuda:0").eval()

    # Part A: FLORES-200 Parallel Representation Geometry
    print(f"[Step1A] Part A: FLORES-200 parallel geometry (N={args.flores_n}, 8 langs)", flush=True)
    flores_h: Dict[str, np.ndarray] = {}
    flores_tok: Dict[str, float] = {}
    for code, short, *_ in LANGUAGES:
        h, mean_tok = extract_mean_hidden_states(
            model, tokenizer, flores_data[code], batch_size=args.batch_size, max_length=256
        )
        flores_h[code] = h
        flores_tok[code] = mean_tok
        print(f"  FLORES {short}: mean_tokens={mean_tok:.1f}, shape={h.shape}", flush=True)

    part_a = {"eng_Latn": {"mean_tokens": flores_tok["eng_Latn"]}}
    h_en_f = flores_h["eng_Latn"]
    for code, short, *_ in LANGUAGES[1:]:
        layer_metrics = [
            compute_geometry_metrics(h_en_f[l], flores_h[code][l], subspace_k=32)
            for l in range(h_en_f.shape[0])
        ]
        part_a[code] = {"mean_tokens": flores_tok[code], "layers": layer_metrics}

    # Part B: Belebele Logprob ACC + Task-Prompt Geometry
    print(f"[Step1A] Part B: Belebele logprob ACC & prompt geometry (N={args.belebele_n}, 8 langs)", flush=True)
    belebele_h: Dict[str, np.ndarray] = {}
    part_b = {}
    for code, short, *_ in LANGUAGES:
        acc, h, mean_tok = eval_belebele_logprob_and_geometry(
            model, tokenizer, belebele_data[code], batch_size=max(4, args.batch_size // 2)
        )
        belebele_h[code] = h
        part_b[code] = {"logprob_acc": acc, "mean_tokens": mean_tok}
        print(f"  Belebele {short}: logprob_acc={acc*100:.2f}%, mean_tokens={mean_tok:.1f}", flush=True)

    h_en_b = belebele_h["eng_Latn"]
    for code, *_ in LANGUAGES[1:]:
        part_b[code]["prompt_layers"] = [
            compute_geometry_metrics(h_en_b[l], belebele_h[code][l], subspace_k=32)
            for l in range(h_en_b.shape[0])
        ]

    # Part C: Free Generation + RMSNormed Logit Lens
    print(f"[Step1A] Part C: Free-gen & Logit-Lens (N={args.gen_n}, 8 langs x 2 prompt modes)", flush=True)
    part_c = {}
    for code, short, *_ in LANGUAGES:
        rows_gen = belebele_data[code][: args.gen_n]
        mono_res = eval_generation_and_logit_lens(
            model, tokenizer, lid_model, rows_gen, code, "monolingual", batch_size=args.gen_batch_size
        )
        cs_res = eval_generation_and_logit_lens(
            model, tokenizer, lid_model, rows_gen, code, "code_switched", batch_size=args.gen_batch_size
        )
        part_c[code] = {"monolingual": mono_res, "code_switched": cs_res}
        print(
            f"  Gen {short}: mono_acc={mono_res['free_gen_acc']*100:.1f}% LC={mono_res['lang_consistency']*100:.1f}% | "
            f"cs_acc={cs_res['free_gen_acc']*100:.1f}% LC={cs_res['lang_consistency']*100:.1f}% EN_leak={cs_res['en_leak_rate']*100:.1f}%",
            flush=True,
        )

    elapsed = time.monotonic() - t0
    results = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "model_path": str(args.model),
            "num_layers": int(model.config.num_hidden_layers),
            "hidden_size": int(model.config.hidden_size),
            "gpu_uuid": os.environ.get("CUDA_VISIBLE_DEVICES", "unset"),
            "gpu_name": torch.cuda.get_device_name(0),
            "elapsed_seconds": elapsed,
            "flores_n": args.flores_n,
            "belebele_n": args.belebele_n,
            "gen_n": args.gen_n,
            "data_hashes": {**flores_hashes, **belebele_hashes},
            "prompts": {
                "choice_instruction": CHOICE_PROMPT_INSTRUCTION,
                "code_switch_instruction": CODE_SWITCH_INSTRUCTION,
                "monolingual_instructions": MONO_INSTRUCTIONS,
            },
        },
        "part_a_flores": part_a,
        "part_b_belebele_logprob": part_b,
        "part_c_generation": part_c,
    }

    (args.out_dir / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    write_summary_md(results, args.out_dir / "SUMMARY_ZH.md")
    print(f"[Step1A] DONE in {elapsed:.1f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
