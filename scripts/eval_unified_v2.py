#!/usr/bin/env python3
"""
Unified Multiple-Choice Evaluation Runner v2 (Rev1203 T0.1b).

Reads ALL prompt templates, task settings, and dataset paths from:
  configs/eval_protocol_v2.yaml

Protocol (Author Decision 1 - Scheme 1):
  - Plain-text explicit instruction prompt (NO chat template)
  - Single-token letter logprob scoring (" A", " B", ...)
  - Full test sets (Belebele 900, XNLI 5010, Global-MMLU 14042 [or 1000 for extra 19-lang], SIB-200 204)
  - max_length = 2048, batch_size = 1 (zero padding, deterministic), bfloat16, sdpa
  - SIB-200 uses letter options A-G and reports raw acc
  - Saves per-item prediction JSONL for paired bootstrap (T0.3)
  - Supports cyclic option permutation robustness checks (--cyclic-shifts)
  - Supports in-memory block rollback to Base (--rollback-blocks e.g. 14-23)

Strictly read-only on historical results/ and eval_runs*/.
Writes outputs ONLY under --out-dir (default: results/rev1203_unified_eval/).
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import re
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
import yaml
from peft import PeftModel
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "eval_protocol_v2.yaml"
DEFAULT_OUT_DIR = PROJECT_ROOT / "results" / "rev1203_unified_eval"


def load_protocol_config(cfg_path: Path = DEFAULT_CONFIG) -> dict:
    raw = cfg_path.read_bytes()
    cfg = yaml.safe_load(raw.decode("utf-8"))
    cfg["_config_path"] = str(cfg_path)
    cfg["_config_sha256"] = hashlib.sha256(raw).hexdigest()
    return cfg


def parse_block_spec(spec: str) -> List[int]:
    out = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            for b in range(int(lo), int(hi) + 1):
                out.add(b)
        else:
            out.add(int(part))
    return sorted(out)


def rotate_options(options: Sequence[str], gold_idx: int, shift: int) -> Tuple[List[str], int]:
    """
    Cyclically shift options by `shift` slots forward:
      orig option k moves to displayed slot (k + shift) % C.
      Therefore displayed slot j receives orig[(j - shift) % C].
    """
    c = len(options)
    s = shift % c
    if s == 0:
        return list(options), int(gold_idx)
    rotated = [options[(j - s) % c] for j in range(c)]
    new_gold = (int(gold_idx) + s) % c
    return rotated, new_gold


# ---------------------------------------------------------------------------
# Dataset Loaders (100% driven by configs/eval_protocol_v2.yaml)
# ---------------------------------------------------------------------------
_DATA_CACHE: Dict[Tuple[str, str], List[dict]] = {}


def load_task_items(cfg: dict, task: str, lang: str) -> List[dict]:
    """
    Returns canonical list of dicts:
      {"id": str, "fields": dict, "options": List[str], "gold": int}
    """
    cache_key = (task, lang)
    if cache_key in _DATA_CACHE:
        return _DATA_CACHE[cache_key]

    tcfg = cfg["tasks"][task if task != "gmmlu_1k" else "gmmlu"]
    items: List[dict] = []

    if task == "belebele":
        code = tcfg["lang_to_code"][lang]
        with zipfile.ZipFile(tcfg["source_zip"]) as zf:
            with zf.open(f"Belebele/{code}.jsonl") as f:
                rows = [json.loads(line) for line in f]
        for idx, r in enumerate(rows):
            items.append(
                {
                    "id": f"{r['link']}#{r['question_number']}",
                    "fields": {
                        "passage": r["flores_passage"],
                        "question": r["question"],
                    },
                    "options": [
                        r["mc_answer1"],
                        r["mc_answer2"],
                        r["mc_answer3"],
                        r["mc_answer4"],
                    ],
                    "gold": int(r["correct_answer_num"]) - 1,
                }
            )

    elif task == "xnli":
        assert lang in tcfg["languages"], f"Unsupported XNLI lang: {lang}"
        tbl = pq.read_table(tcfg["source_parquet"])
        rows = tbl.to_pylist()
        opt_texts = list(tcfg["default_option_texts"])
        for idx, r in enumerate(rows):
            hypo_map = dict(zip(r["hypothesis"]["language"], r["hypothesis"]["translation"]))
            items.append(
                {
                    "id": f"xnli_{idx}",
                    "fields": {
                        "premise": r["premise"][lang],
                        "hypothesis": hypo_map[lang],
                    },
                    "options": opt_texts,
                    "gold": int(r["label"]),
                }
            )

    elif task == "gmmlu":
        pq_path = tcfg["full_parquets"][lang]
        tbl = pq.read_table(pq_path)
        rows = tbl.to_pylist()
        letter_to_idx = {"A": 0, "B": 1, "C": 2, "D": 3}
        for idx, r in enumerate(rows):
            ans_str = str(r["answer"]).strip().upper()
            items.append(
                {
                    "id": str(r.get("sample_id", f"gmmlu_{idx}")),
                    "fields": {"question": str(r["question"]).strip()},
                    "options": [
                        str(r["option_a"]).strip(),
                        str(r["option_b"]).strip(),
                        str(r["option_c"]).strip(),
                        str(r["option_d"]).strip(),
                    ],
                    "gold": letter_to_idx[ans_str],
                }
            )

    elif task == "gmmlu_1k":
        # All 1000 items from matched cross-lingual mmlu.jsonl (plus matched AR parquet)
        base_rows = [json.loads(l) for l in Path(tcfg["matched_1k_jsonl"]).open("r", encoding="utf-8")]
        letter_to_idx = {"A": 0, "B": 1, "C": 2, "D": 3}
        ar_map = None
        if lang == "ar":
            ar_tbl = pq.read_table(tcfg["full_parquets"]["ar"])
            ar_map = {str(r["sample_id"]): r for r in ar_tbl.to_pylist()}
        for idx, r in enumerate(base_rows):
            gold = letter_to_idx[str(r["gold"]).strip().upper()]
            if lang == "ar":
                ar_r = ar_map.get(str(r["id"]))
                if ar_r is None:
                    continue
                items.append(
                    {
                        "id": str(r["id"]),
                        "fields": {"question": str(ar_r["question"]).strip()},
                        "options": [
                            str(ar_r["option_a"]).strip(),
                            str(ar_r["option_b"]).strip(),
                            str(ar_r["option_c"]).strip(),
                            str(ar_r["option_d"]).strip(),
                        ],
                        "gold": gold,
                    }
                )
            else:
                # Parse body "{question}\nA. ...\nB. ...\nC. ...\nD. ..." cleanly so cyclic shift also works
                body = r["body"][lang]
                m = re.search(
                    r"^(.*?)\nA\.\s*(.*?)\nB\.\s*(.*?)\nC\.\s*(.*?)\nD\.\s*(.*)$",
                    body,
                    flags=re.DOTALL,
                )
                if m:
                    q_txt, o0, o1, o2, o3 = [g.strip() for g in m.groups()]
                    items.append(
                        {
                            "id": str(r["id"]),
                            "fields": {"question": q_txt},
                            "options": [o0, o1, o2, o3],
                            "gold": gold,
                        }
                    )
                else:
                    # Fallback if formatting differs: keep raw body verbatim (shift=0 only)
                    items.append(
                        {
                            "id": str(r["id"]),
                            "fields": {"raw_body": body},
                            "options": ["A", "B", "C", "D"],
                            "gold": gold,
                        }
                    )

    elif task == "sib":
        src = tcfg["sources"][lang]
        opt_texts = list(tcfg["default_option_texts"])
        lbl_to_idx = {lbl: i for i, lbl in enumerate(opt_texts)}
        p = Path(src["path"])
        if src["type"] == "tsv":
            with p.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f, delimiter="\t"))
        else:
            rows = [json.loads(l) for l in p.open("r", encoding="utf-8") if l.strip()]
        for idx, r in enumerate(rows):
            cat = r["category"].strip()
            items.append(
                {
                    "id": str(r.get("index_id", f"sib_{idx}")),
                    "fields": {"text": r["text"].strip()},
                    "options": opt_texts,
                    "gold": lbl_to_idx[cat],
                }
            )
    else:
        raise ValueError(f"Unknown task: {task}")

    _DATA_CACHE[cache_key] = items
    return items


def format_prompt(cfg: dict, task: str, item: dict, shift: int = 0) -> Tuple[str, int]:
    tcfg = cfg["tasks"][task if task != "gmmlu_1k" else "gmmlu"]
    if "raw_body" in item["fields"]:
        assert shift == 0, "Cannot cyclically shift unparsed raw_body item"
        prompt = (
            "Choose the single best option (A, B, C, or D) for the question below.\n\n"
            f"{item['fields']['raw_body']}\n\nAnswer:"
        )
        return prompt, int(item["gold"])

    opts, new_gold = rotate_options(item["options"], item["gold"], shift)
    fmt_kwargs = dict(item["fields"])
    for i, o in enumerate(opts):
        fmt_kwargs[f"opt_{i}"] = o
    # Strip trailing single newline from YAML block scalar so prompt ends cleanly with "Answer:"
    tmpl = tcfg["prompt_template"].rstrip("\n")
    return tmpl.format(**fmt_kwargs), new_gold


# ---------------------------------------------------------------------------
# Model Loading (Full, LoRA, Optional In-Memory Block Rollback)
# ---------------------------------------------------------------------------
def load_model_and_tokenizer(
    base_model: str,
    checkpoint: Optional[str],
    kind: str,
    rollback_blocks: Optional[List[int]] = None,
    dtype_str: str = "bfloat16",
    attn_impl: str = "sdpa",
):
    dtype = torch.bfloat16 if dtype_str == "bfloat16" else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(base_model, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if kind == "base" or checkpoint is None or checkpoint == base_model:
        model = AutoModelForCausalLM.from_pretrained(
            base_model, dtype=dtype, attn_implementation=attn_impl, local_files_only=True
        ).cuda()
    elif kind == "full":
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint, dtype=dtype, attn_implementation=attn_impl, local_files_only=True
        ).cuda()
        if rollback_blocks:
            rb_set = set(rollback_blocks)
            pat = re.compile(r"^model\.layers\.(\d+)\.")
            pmap = dict(model.named_parameters())
            restored = 0
            for sf in sorted(Path(base_model).glob("*.safetensors")):
                with safe_open(str(sf), framework="pt", device="cpu") as f:
                    for k in f.keys():
                        m = pat.match(k)
                        if m and int(m.group(1)) in rb_set and k in pmap:
                            with torch.no_grad():
                                pmap[k].copy_(f.get_tensor(k).to(device=pmap[k].device, dtype=pmap[k].dtype))
                            restored += 1
            print(f"[eval_v2] In-memory FULL rollback blocks={rollback_blocks} -> restored {restored} tensors from base.", flush=True)
    elif kind == "lora":
        base_m = AutoModelForCausalLM.from_pretrained(
            base_model, dtype=dtype, attn_implementation=attn_impl, local_files_only=True
        ).cuda()
        model = PeftModel.from_pretrained(base_m, checkpoint, is_trainable=False)
        if rollback_blocks:
            rb_set = set(rollback_blocks)
            pat = re.compile(r"model\.layers\.(\d+)\.")
            zeroed = 0
            for name, param in model.named_parameters():
                if "lora_" in name:
                    m = pat.search(name)
                    if m and int(m.group(1)) in rb_set:
                        with torch.no_grad():
                            param.zero_()
                        zeroed += 1
            print(f"[eval_v2] In-memory LoRA rollback blocks={rollback_blocks} -> zeroed {zeroed} LoRA tensors.", flush=True)
        model = model.merge_and_unload()
    else:
        raise ValueError(f"Unknown kind: {kind}")

    model.eval()
    return model, tokenizer


# ---------------------------------------------------------------------------
# Core Deterministic bs=1 Single-Token Logprob Evaluator
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_mc_task(
    model,
    tokenizer,
    cfg: dict,
    task: str,
    lang: str,
    shift: int = 0,
    max_length_override: Optional[int] = None,
    items_out_path: Optional[Path] = None,
    limit: Optional[int] = None,
    model_path: str = "",
    allow_clipped: bool = False,
) -> dict:
    t0 = time.monotonic()
    mc_cfg = cfg["mc_protocol"]
    seed = int(mc_cfg.get("seed", 42))
    torch.manual_seed(seed)
    np.random.seed(seed)
    max_len = int(max_length_override if max_length_override is not None else mc_cfg["max_length"])
    prefix = mc_cfg["option_token_prefix"]
    tcfg = cfg["tasks"][task if task != "gmmlu_1k" else "gmmlu"]
    choice_letters: List[str] = list(tcfg["choices"])
    n_choices = len(choice_letters)

    opt_ids = [tokenizer.encode(prefix + c, add_special_tokens=False)[-1] for c in choice_letters]
    opt_decoded = [tokenizer.decode([tid]) for tid in opt_ids]
    opt_ids_t = torch.tensor(opt_ids, device=next(model.parameters()).device, dtype=torch.long)
    device = next(model.parameters()).device

    items = load_task_items(cfg, task, lang)
    if limit is not None:
        items = items[:limit]

    n = len(items)
    slot_preds = Counter()
    orig_preds = Counter()
    slot_golds = Counter()
    orig_golds = Counter()
    mean_lp = np.zeros(n_choices, dtype=np.float64)
    n_clipped = 0
    max_raw_tokens = 0
    sum_raw_tokens = 0
    correct = 0

    f_out = None
    if items_out_path is not None:
        items_out_path.parent.mkdir(parents=True, exist_ok=True)
        f_out = items_out_path.open("w", encoding="utf-8")

    try:
        for idx, item in enumerate(items):
            prompt, gold_slot = format_prompt(cfg, task, item, shift=shift)
            raw_ids = tokenizer.encode(prompt, add_special_tokens=True)
            raw_len = len(raw_ids)
            sum_raw_tokens += raw_len
            if raw_len > max_raw_tokens:
                max_raw_tokens = raw_len
            if raw_len > max_len:
                n_clipped += 1
                ids = raw_ids[:max_len]
            else:
                ids = raw_ids

            input_ids = torch.tensor([ids], device=device, dtype=torch.long)
            out = model(input_ids=input_ids, use_cache=False)
            logits = out.logits[0, -1, :].float()
            lp = F.log_softmax(logits, dim=-1)[opt_ids_t].cpu().numpy()
            pred_slot = int(np.argmax(lp))
            pred_orig = (pred_slot - (shift % n_choices)) % n_choices
            gold_orig = int(item["gold"])

            is_corr = int(pred_slot == gold_slot)
            correct += is_corr
            slot_preds[pred_slot] += 1
            orig_preds[pred_orig] += 1
            slot_golds[gold_slot] += 1
            orig_golds[gold_orig] += 1
            mean_lp += lp

            if f_out is not None:
                f_out.write(
                    json.dumps(
                        {
                            "idx": idx,
                            "id": item["id"],
                            "shift": shift,
                            "gold_slot": gold_slot,
                            "pred_slot": pred_slot,
                            "gold_orig": gold_orig,
                            "pred_orig": pred_orig,
                            "correct": is_corr,
                            "lps": [round(float(x), 4) for x in lp],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    finally:
        if f_out is not None:
            f_out.close()

    elapsed = time.monotonic() - t0
    if n_clipped > 0 and mc_cfg.get("require_zero_clipping", True) and not allow_clipped:
        raise RuntimeError(
            f"EVAL_RULES.md violation: {task}:{lang} (shift={shift}) had n_clipped={n_clipped} > 0 "
            f"at max_length={max_len} (max_raw_tokens={max_raw_tokens}). Increase max_length in configs/eval_protocol_v2.yaml!"
        )
    acc = round(100.0 * correct / n, 2) if n > 0 else 0.0
    slot_a_pct = round(100.0 * slot_preds.get(0, 0) / n, 2) if n > 0 else 0.0
    pred_dist_slot = {choice_letters[k]: int(slot_preds.get(k, 0)) for k in range(n_choices)}
    pred_dist_slot_pct = {choice_letters[k]: round(100.0 * slot_preds.get(k, 0) / max(n, 1), 2) for k in range(n_choices)}
    return {
        "protocol_version": "v2",
        "config_sha256": cfg.get("_config_sha256", ""),
        "model_path": model_path,
        "seed": seed,
        "date": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "task": task,
        "lang": lang,
        "shift": shift,
        "n_samples": n,
        "max_length": max_len,
        "batch_size": 1,
        "dtype": mc_cfg["dtype"],
        "acc": acc,
        "correct": correct,
        "slot_a_pct": slot_a_pct,
        "pred_dist_slot": pred_dist_slot,
        "pred_dist_slot_pct": pred_dist_slot_pct,
        "pred_dist_orig": {str(k): int(orig_preds.get(k, 0)) for k in range(n_choices)},
        "gold_dist_slot": {choice_letters[k]: int(slot_golds.get(k, 0)) for k in range(n_choices)},
        "mean_choice_logprob": [round(float(x / max(n, 1)), 4) for x in mean_lp],
        "option_token_ids": opt_ids,
        "option_tokens_decoded": opt_decoded,
        "n_clipped": n_clipped,
        "clipped_pct": round(100.0 * n_clipped / max(n, 1), 2),
        "max_raw_tokens": max_raw_tokens,
        "mean_raw_tokens": round(sum_raw_tokens / max(n, 1), 1),
        "elapsed_sec": round(elapsed, 2),
        "ms_per_item": round(1000.0 * elapsed / max(n, 1), 2),
        "items_jsonl": str(items_out_path) if items_out_path is not None else None,
    }


def compute_metric_a_summary(task_scores: Dict[str, dict], lang: str, cyclic_results: Optional[Dict[str, dict]] = None) -> dict:
    """Author Decision 3 (Metric A): raw accuracies + large-benchmark mean, SIB separate.
    Uses 3-shift cyclic mean for XNLI when available (Author XNLI cyclic rule)."""
    bel = task_scores.get(f"belebele:{lang}", {}).get("acc")
    gml = task_scores.get(f"gmmlu:{lang}", {}).get("acc")
    xnli_cyc = (cyclic_results or {}).get(f"xnli:{lang}", {}).get("mean_acc")
    xnli = xnli_cyc if xnli_cyc is not None else task_scores.get(f"xnli:{lang}", {}).get("acc")
    sib = task_scores.get(f"sib:{lang}", {}).get("acc")
    big_vals = [v for v in (bel, gml, xnli) if v is not None]
    big_keys = [k for k, v in (("belebele", bel), ("gmmlu", gml), ("xnli", xnli)) if v is not None]
    return {
        "lang": lang,
        "belebele": bel,
        "gmmlu": gml,
        "xnli": xnli,
        "xnli_is_cyclic_mean": xnli_cyc is not None,
        "large_bench_mean": round(float(np.mean(big_vals)), 2) if big_vals else None,
        "large_bench_tasks": big_keys,
        "sib_separate": sib,
    }


# ---------------------------------------------------------------------------
# Entrypoint Modes: single / manifest / regression
# ---------------------------------------------------------------------------
def _entry_is_valid_v2(entry: Optional[dict], expected_n: Optional[int], require_zero_clip: bool) -> bool:
    if not entry:
        return False
    if require_zero_clip and int(entry.get("n_clipped", 0)) > 0:
        return False
    if expected_n is not None and int(entry.get("n_samples", -1)) != int(expected_n):
        return False
    return True


def _backfill_v2_metadata(entry: dict, cfg: dict, model_path: str) -> dict:
    """Stamp EVAL_RULES.md Rule II.1 fields onto valid 0-clipped full-count cached entries."""
    e = dict(entry)
    e["protocol_version"] = "v2"
    e["config_sha256"] = cfg.get("_config_sha256", "")
    e.setdefault("model_path", model_path)
    e.setdefault("seed", int(cfg["mc_protocol"].get("seed", 42)))
    e.setdefault("date", time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    if "pred_dist_slot" in e and "pred_dist_slot_pct" not in e:
        n = max(int(e.get("n_samples", 1)), 1)
        e["pred_dist_slot_pct"] = {k: round(100.0 * int(v) / n, 2) for k, v in e["pred_dist_slot"].items()}
    return e


def run_single_arm(
    cfg: dict,
    arm_id: str,
    base_model: str,
    checkpoint: Optional[str],
    kind: str,
    task_lang_pairs: List[Tuple[str, str]],
    out_dir: Path,
    rollback_blocks: Optional[List[int]] = None,
    cyclic_tasks: Optional[set] = None,
    max_length_override: Optional[int] = None,
    force: bool = False,
    limit: Optional[int] = None,
    allow_clipped: bool = False,
) -> dict:
    arm_dir = out_dir / "runs" / arm_id
    arm_dir.mkdir(parents=True, exist_ok=True)
    summary_path = arm_dir / "summary.json"
    existing = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    task_results: Dict[str, Any] = dict(existing.get("results", {}))
    cyclic_results: Dict[str, Any] = dict(existing.get("cyclic", {}))
    model_path = checkpoint if checkpoint else base_model
    req_zero_clip = bool(cfg["mc_protocol"].get("require_zero_clipping", True)) and not allow_clipped
    exp_counts = cfg.get("expected_full_counts", {})

    # Determine which evaluations still need to run (auto-rerun clipped or incomplete entries!)
    pending_std = []
    for task, lang in task_lang_pairs:
        key = f"{task}:{lang}" if max_length_override is None else f"{task}:{lang}:len{max_length_override}"
        exp_n = limit if limit is not None else exp_counts.get(task)
        if force or not _entry_is_valid_v2(task_results.get(key), exp_n, req_zero_clip):
            pending_std.append((task, lang, key))
        else:
            task_results[key] = _backfill_v2_metadata(task_results[key], cfg, model_path)

    pending_cyc = []
    for task, lang in task_lang_pairs:
        if cyclic_tasks and task in cyclic_tasks:
            ckey = f"{task}:{lang}"
            exp_n = limit if limit is not None else exp_counts.get(task)
            c_ent = cyclic_results.get(ckey)
            tcfg = cfg["tasks"][task if task != "gmmlu_1k" else "gmmlu"]
            n_ch = len(tcfg["choices"])
            cyc_ok = (
                c_ent is not None
                and all(
                    _entry_is_valid_v2(c_ent.get("shifts", {}).get(f"shift_{s}"), exp_n, req_zero_clip)
                    for s in range(n_ch)
                )
            )
            if force or not cyc_ok:
                pending_cyc.append((task, lang, ckey))
            else:
                for s in range(n_ch):
                    c_ent["shifts"][f"shift_{s}"] = _backfill_v2_metadata(c_ent["shifts"][f"shift_{s}"], cfg, model_path)

    if not pending_std and not pending_cyc:
        _save_arm_summary(summary_path, cfg, arm_id, base_model, checkpoint, kind, rollback_blocks, task_results, cyclic_results)
        print(f"[eval_v2] SKIP {arm_id} (all requested tasks valid v2 & 0-clipped in {summary_path})", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    print(
        f"[eval_v2] >>> Loading {arm_id} (kind={kind}, ckpt={checkpoint}, rollback={rollback_blocks}) "
        f"| pending_std={len(pending_std)}, pending_cyc={len(pending_cyc)}",
        flush=True,
    )
    model, tokenizer = load_model_and_tokenizer(
        base_model=base_model,
        checkpoint=checkpoint,
        kind=kind,
        rollback_blocks=rollback_blocks,
        dtype_str=cfg["mc_protocol"]["dtype"],
        attn_impl=cfg["mc_protocol"]["attn_implementation"],
    )

    try:
        for task, lang, key in pending_std:
            suffix = "" if max_length_override is None else f"_len{max_length_override}"
            items_p = arm_dir / f"items_{task}_{lang}{suffix}.jsonl"
            res = evaluate_mc_task(
                model,
                tokenizer,
                cfg,
                task,
                lang,
                shift=0,
                max_length_override=max_length_override,
                items_out_path=items_p,
                limit=limit,
                model_path=model_path,
                allow_clipped=allow_clipped,
            )
            task_results[key] = res
            print(
                f"  [{arm_id}] {key:20s} | n={res['n_samples']:5d} | acc={res['acc']:6.2f}% | "
                f"slotA={res['slot_a_pct']:5.1f}% | clip={res['n_clipped']} | {res['elapsed_sec']:.1f}s ({res['ms_per_item']:.1f} ms/it)",
                flush=True,
            )
            # Incremental save after each task for crash-safe resume
            _save_arm_summary(summary_path, cfg, arm_id, base_model, checkpoint, kind, rollback_blocks, task_results, cyclic_results)

        for task, lang, ckey in pending_cyc:
            tcfg = cfg["tasks"][task if task != "gmmlu_1k" else "gmmlu"]
            n_choices = len(tcfg["choices"])
            exp_n = limit if limit is not None else exp_counts.get(task)
            shifts_out = {}
            for s in range(n_choices):
                # Reuse shift=0 if already computed validly at default max_length
                if s == 0 and _entry_is_valid_v2(task_results.get(f"{task}:{lang}"), exp_n, req_zero_clip) and not force:
                    s_res = task_results[f"{task}:{lang}"]
                else:
                    items_p = arm_dir / f"items_{task}_{lang}_shift{s}.jsonl"
                    s_res = evaluate_mc_task(
                        model, tokenizer, cfg, task, lang, shift=s, items_out_path=items_p, limit=limit,
                        model_path=model_path, allow_clipped=allow_clipped,
                    )
                shifts_out[f"shift_{s}"] = s_res
                print(
                    f"  [{arm_id}] CYCLIC {ckey} s={s} | acc={s_res['acc']:6.2f}% | "
                    f"slotA={s_res['slot_a_pct']:5.1f}% | clip={s_res['n_clipped']} | slot_dist={s_res['pred_dist_slot']}",
                    flush=True,
                )
            accs = [shifts_out[f"shift_{s}"]["acc"] for s in range(n_choices)]
            slot_a_rates = [shifts_out[f"shift_{s}"]["slot_a_pct"] for s in range(n_choices)]
            cyclic_results[ckey] = {
                "protocol_version": "v2",
                "config_sha256": cfg.get("_config_sha256", ""),
                "task": task,
                "lang": lang,
                "n_samples": shifts_out["shift_0"]["n_samples"],
                "n_clipped": sum(int(shifts_out[f"shift_{s}"]["n_clipped"]) for s in range(n_choices)),
                "n_shifts": n_choices,
                "mean_acc": round(float(np.mean(accs)), 2),
                "std_acc": round(float(np.std(accs)), 2),
                "min_acc": round(float(np.min(accs)), 2),
                "max_acc": round(float(np.max(accs)), 2),
                "mean_slot_a_pct": round(float(np.mean(slot_a_rates)), 2),
                "shifts": shifts_out,
            }
            _save_arm_summary(summary_path, cfg, arm_id, base_model, checkpoint, kind, rollback_blocks, task_results, cyclic_results)
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()

    return json.loads(summary_path.read_text(encoding="utf-8"))


def _save_arm_summary(
    summary_path: Path,
    cfg: dict,
    arm_id: str,
    base_model: str,
    checkpoint: Optional[str],
    kind: str,
    rollback_blocks: Optional[List[int]],
    task_results: dict,
    cyclic_results: dict,
):
    langs_seen = sorted({k.split(":")[1] for k in task_results.keys() if len(k.split(":")) == 2})
    agg = {lang: compute_metric_a_summary(task_results, lang, cyclic_results) for lang in langs_seen}
    total_clipped = sum(int(v.get("n_clipped", 0)) for v in task_results.values()) + sum(
        int(v.get("n_clipped", 0)) for v in cyclic_results.values()
    )
    payload = {
        "protocol_version": "v2",
        "config_sha256": cfg.get("_config_sha256", ""),
        "config_path": cfg.get("_config_path", str(DEFAULT_CONFIG)),
        "arm_id": arm_id,
        "model_path": checkpoint if checkpoint else base_model,
        "base_model": base_model,
        "checkpoint": checkpoint,
        "kind": kind,
        "rollback_blocks": rollback_blocks,
        "seed": int(cfg["mc_protocol"].get("seed", 42)),
        "date": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "total_n_clipped": total_clipped,
        "metric_a_summary": agg,
        "results": task_results,
        "cyclic": cyclic_results,
    }
    summary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Unified Multiple-Choice Evaluation Runner v2 (Rev1203)")
    ap.add_argument("--config", type=str, default=str(DEFAULT_CONFIG))
    ap.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--manifest", type=str, default=None, help="JSON list of arms to evaluate in batch")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    # Single-arm arguments
    ap.add_argument("--arm-id", type=str, default=None)
    ap.add_argument("--base-model", type=str, default="/data0/users/lixiaoyang/models/Qwen3-4B")
    ap.add_argument("--checkpoint", type=str, default=None)
    ap.add_argument("--kind", choices=["base", "full", "lora"], default="base")
    ap.add_argument("--rollback-blocks", type=str, default="")
    ap.add_argument("--tasks", type=str, default="belebele:sw,xnli:sw,gmmlu:sw,sib:sw", help="Comma-separated task:lang pairs")
    ap.add_argument("--cyclic-tasks", type=str, default="", help="Comma-separated tasks for cyclic permutation check, e.g. belebele,xnli")
    ap.add_argument("--max-length-override", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--allow-clipped", action="store_true", help="Override EVAL_RULES.md zero-clipping hard fail (not for official runs)")
    args = ap.parse_args()

    cfg = load_protocol_config(Path(args.config))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cyc_set = {x.strip() for x in args.cyclic_tasks.split(",") if x.strip()}

    if args.manifest:
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        shard_arms = [a for i, a in enumerate(manifest) if i % args.num_shards == args.shard_idx]
        print(f"[eval_v2] Manifest mode: shard {args.shard_idx}/{args.num_shards} -> {len(shard_arms)}/{len(manifest)} arms", flush=True)
        for arm in shard_arms:
            pairs = [tuple(x.split(":")) for x in arm["tasks"]]
            rb = parse_block_spec(arm["rollback_blocks"]) if arm.get("rollback_blocks") else None
            arm_cyc = set(arm.get("cyclic_tasks", [])) | cyc_set
            run_single_arm(
                cfg=cfg,
                arm_id=arm["arm_id"],
                base_model=arm["base_model"],
                checkpoint=arm.get("checkpoint"),
                kind=arm["kind"],
                task_lang_pairs=pairs,
                out_dir=out_dir,
                rollback_blocks=rb,
                cyclic_tasks=arm_cyc if arm_cyc else None,
                max_length_override=args.max_length_override,
                force=args.force,
                limit=args.limit,
                allow_clipped=args.allow_clipped,
            )
    else:
        assert args.arm_id, "Provide --arm-id or --manifest"
        pairs = [tuple(x.strip().split(":")) for x in args.tasks.split(",") if x.strip()]
        rb = parse_block_spec(args.rollback_blocks) if args.rollback_blocks else None
        run_single_arm(
            cfg=cfg,
            arm_id=args.arm_id,
            base_model=args.base_model,
            checkpoint=args.checkpoint,
            kind=args.kind,
            task_lang_pairs=pairs,
            out_dir=out_dir,
            rollback_blocks=rb,
            cyclic_tasks=cyc_set if cyc_set else None,
            max_length_override=args.max_length_override,
            force=args.force,
            limit=args.limit,
            allow_clipped=args.allow_clipped,
        )


if __name__ == "__main__":
    main()
