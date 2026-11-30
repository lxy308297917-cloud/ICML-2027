#!/usr/bin/env python3
"""
Step 5 Extended Trainer for ICML 2027 Deepening Suite:
  1. Classic Continual Learning Baselines (exact apples-to-apples on SW 8k):
     - LwF-KL   (--lwf-kl-weight): Output-logit top-64 KL distillation (T=2.0) on
       the EXACT same 128 EN anchor rows (zero 2x VRAM teacher model).
     - L2-SP    (--l2sp-weight):   Parameter-space L2 anchor ||theta - theta_0||_F^2.
     - Replay-N (--en-replay-weight, --en-replay-source generic_en, --en-replay-n 800):
       10% Experience Replay (800 EN rows = 6.25x our anchor pool).
  2. True Multi-Stage Sequential Multilingual Continual Learning (Base -> SW -> AR -> BN):
     - Loads Stage t-1 merged checkpoint via --base-model.
     - --multi-anchor-langs "en:64,sw:64" (Stage 2) or "en:64,sw:32,ar:32" (Stage 3):
       Constant O(1) 128-row cumulative boundary anchor pool preserving BOTH English
       and all earlier acquired languages simultaneously!
  3. Non-Qwen 3rd Model Family (--retokenize-raw, e.g. Mistral-7B-v0.1 32L):
     - Dynamically detects chat template vs base Instruction/Response formatting,
       dynamic pad_token_id, and on-the-fly tokenization of locked raw SW 8k order.
"""

import argparse
import gc
import hashlib
import json
import math
import os
import re
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_from_disk
from safetensors import safe_open
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
BASE_MODEL_DIR = Path("/data0/users/lixiaoyang/models/Qwen3-4B")
TOKENIZED_DATA_DIR = Path(
    "/data0/users/lixiaoyang/reproductions/s3_functional_space_20261116/inputs/sft8k-v1/sw_train_tokenized/train"
)
SW_RAW_JSONL = Path("/data0/users/lixiaoyang/reproductions/s3_functional_space_20261116/inputs/sft8k-v1/sw_train.jsonl")
EN_RAW_JSONL = Path("/data0/users/lixiaoyang/reproductions/en_sw_paired_lora8k/inputs/en_train.jsonl")
AR_RAW_JSONL = Path("/data0/users/lixiaoyang/reproductions/qwen3_ar_mofo_8k_v1/inputs/ar_train.jsonl")
BN_RAW_JSONL = Path("/data0/users/lixiaoyang/reproductions/sw_bn_p_8k_v1/inputs/bn_train.jsonl")
ORDER_JSON = Path("/data0/users/lixiaoyang/reproductions/qwen3_sw_sparse_8k_v1/order.json")
INPUT_LOCK_JSON = Path("/data0/users/lixiaoyang/reproductions/qwen3_sw_sparse_8k_v1/input_lock.json")
AUX_ANCHOR_JSONL = Path("/data0/users/lixiaoyang/reproductions/s3_task_sensitive_keep_v1/assets/space-v3/rows.jsonl")

TARGET_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
PROJ_RE = re.compile(r"^model\.layers\.(\d+)\.(self_attn|mlp)\.(\w+_proj)\.weight$")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def parse_block_spec(spec: str, n_blocks: int = 36) -> List[int]:
    out: Set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            for b in range(int(lo_s), int(hi_s) + 1):
                out.add(b)
        else:
            out.add(int(part))
    blocks = sorted(out)
    assert blocks and all(0 <= b < n_blocks for b in blocks), f"Invalid blocks: {blocks}"
    return blocks


def _get_inner_transformer(model):
    if hasattr(model, "peft_config"):
        base_causal = model.base_model.model
        return base_causal.model, base_causal.lm_head
    return model.model, model.lm_head


def format_prompt_and_full(tokenizer, user_msg: str, ans_txt: str) -> Tuple[List[int], List[int]]:
    """Works cleanly for Qwen3 (thinking=False), Qwen2.5-Instruct, and base models (Mistral-7B-v0.1)."""
    has_template = getattr(tokenizer, "chat_template", None) is not None
    if has_template:
        try:
            p_str = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            f_str = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_msg}, {"role": "assistant", "content": ans_txt}],
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
        except TypeError:
            p_str = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
            )
            f_str = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_msg}, {"role": "assistant", "content": ans_txt}],
                tokenize=False,
                add_generation_prompt=False,
            )
        p_ids = tokenizer(p_str, add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(f_str, add_special_tokens=False)["input_ids"]
    else:
        p_str = f"### Instruction:\n{user_msg}\n\n### Response:\n"
        f_str = f"{p_str}{ans_txt}"
        p_ids = tokenizer(p_str, add_special_tokens=True)["input_ids"]
        f_ids = tokenizer(f_str, add_special_tokens=True)["input_ids"]
        if tokenizer.eos_token_id is not None and (not f_ids or f_ids[-1] != tokenizer.eos_token_id):
            f_ids = f_ids + [tokenizer.eos_token_id]
    return p_ids, f_ids


def build_anchor_row_from_raw(tokenizer, row_raw: dict, row_id: str, cap: str, max_len: int = 512) -> dict:
    inst_txt = (row_raw.get("instruction") or "").strip()
    inp_txt = (row_raw.get("input") or "").strip()
    user_msg = f"{inst_txt}\n\n{inp_txt}" if inp_txt else inst_txt
    ans_txt = (row_raw.get("output") or "").strip()
    p_ids, f_ids = format_prompt_and_full(tokenizer, user_msg, ans_txt)
    full_ids = f_ids[:max_len]
    if len(full_ids) < 8:
        full_ids = (p_ids + [tokenizer.eos_token_id or 0])[:max_len]
    pl = min(len(p_ids), max(1, len(full_ids) - 1))
    n_ans = max(1, len(full_ids) - pl)
    slots = [
        max(0, pl - 1),
        min(len(full_ids) - 1, pl + n_ans // 4),
        min(len(full_ids) - 1, pl + n_ans // 2),
        min(len(full_ids) - 1, pl + (3 * n_ans) // 4),
    ]
    return {
        "id": row_id,
        "capability": cap,
        "input_ids": full_ids,
        "prefix_length": pl,
        "positions": [max(0, pl - 1)] + slots,
        "answer_prediction_slots": [1, 2, 3, 4],
    }


def build_sft_row_from_raw(tokenizer, row_raw: dict, max_len: int = 1024) -> dict:
    inst_txt = (row_raw.get("instruction") or "").strip()
    inp_txt = (row_raw.get("input") or "").strip()
    user_msg = f"{inst_txt}\n\n{inp_txt}" if inp_txt else inst_txt
    ans_txt = (row_raw.get("output") or "").strip()
    p_ids, f_ids = format_prompt_and_full(tokenizer, user_msg, ans_txt)
    full_ids = f_ids[:max_len]
    pl = min(len(p_ids), len(full_ids))
    labels = [-100] * pl + full_ids[pl:]
    return {"input_ids": full_ids, "labels": labels, "attention_mask": [1] * len(full_ids)}


# ---------------------------------------------------------------------------
# Module 1: Zero-Training Auto-Core Geometry Partition
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_auto_core_partition(
    model,
    tokenizer,
    en_prompts: List[str],
    tgt_prompts: List[str],
    tau: float = 0.85,
    subspace_k: int = 32,
) -> dict:
    t0 = time.monotonic()
    inner, _ = _get_inner_transformer(model)
    n_blocks = model.config.num_hidden_layers
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    def encode_pool(texts: List[str]) -> np.ndarray:
        chunks: List[List[np.ndarray]] = [[] for _ in range(n_blocks)]
        for i in range(0, len(texts), 16):
            enc = tokenizer(texts[i : i + 16], return_tensors="pt", padding=True, truncation=True, max_length=256)
            ids = enc["input_ids"].cuda()
            mask = enc["attention_mask"].cuda()
            out = inner(input_ids=ids, attention_mask=mask, output_hidden_states=True, use_cache=False)
            mf = mask.unsqueeze(-1).float()
            denom = mf.sum(dim=1).clamp_min(1.0)
            for b in range(n_blocks):
                h = out.hidden_states[b + 1].float()
                chunks[b].append(((h * mf).sum(dim=1) / denom).cpu().numpy())
        return np.stack([np.concatenate(c, axis=0) for c in chunks], axis=0)

    model.eval()
    h_en = encode_pool(en_prompts)
    h_tgt = encode_pool(tgt_prompts)

    ov_curve = []
    for b in range(n_blocks):
        xc = h_en[b].astype(np.float64)
        yc = h_tgt[b].astype(np.float64)
        xc = xc - xc.mean(axis=0, keepdims=True)
        yc = yc - yc.mean(axis=0, keepdims=True)
        _, _, vtx = np.linalg.svd(xc, full_matrices=False)
        _, _, vty = np.linalg.svd(yc, full_matrices=False)
        ke = min(subspace_k, vtx.shape[0], vty.shape[0])
        ov = float(np.sum((vtx[:ke] @ vty[:ke].T) ** 2) / ke)
        ov_curve.append(round(ov, 5))

    interior = ov_curve[2 : n_blocks - 2]
    mx = max(interior)
    pk = 2 + int(np.argmax(interior))
    idx = [i for i in range(2, n_blocks - 2) if ov_curve[i] >= tau * mx]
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
        "n_probe": len(en_prompts),
        "subspace_k": subspace_k,
        "peak_block": pk,
        "peak_overlap": round(mx, 5),
        "core_blocks": list(range(c_start, c_end + 1)),
        "trainable_blocks": [b for b in range(n_blocks) if b < c_start or b > c_end],
        "b_in": max(0, c_start - 1),
        "b_out": n_blocks - 1,
        "ov_curve": ov_curve,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Module 2: Boundary Task-State Anchor Loss
# ---------------------------------------------------------------------------
def _read_anchor_states(model, row: dict, layer_indices: List[int]) -> Dict[int, torch.Tensor]:
    inner, _ = _get_inner_transformer(model)
    device = next(inner.parameters()).device
    ids = torch.tensor([row["input_ids"]], device=device, dtype=torch.long)
    positions = [row["positions"][s] for s in row["answer_prediction_slots"]]
    saved: Dict[int, torch.Tensor] = {}
    hooks = []

    def make_hook(li: int):
        def hook(_mod, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            saved[li] = t[0, positions, :]
        return hook

    for li in layer_indices:
        hooks.append(inner.layers[li].register_forward_hook(make_hook(li)))
    try:
        inner(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return saved


def compute_and_backward_anchor_microbatch(
    model,
    rows: List[dict],
    refs: List[Dict[int, torch.Tensor]],
    layer_indices: List[int],
    lambdas: Dict[int, float],
) -> Dict[int, float]:
    n = float(len(rows))
    layer_scale = 1.0 / float(len(layer_indices))
    flags = [(m, m.training) for m in model.modules()]
    model.eval()
    sums = {li: 0.0 for li in layer_indices}
    try:
        for row, ref in zip(rows, refs):
            cur = _read_anchor_states(model, row, layer_indices)
            weighted_total = None
            for li in layer_indices:
                c = cur[li].float()
                r = ref[li].to(c.device, dtype=torch.float32)
                d_li = (c - r).square().sum() / r.square().sum().clamp_min(1e-12)
                sums[li] += float(d_li.detach().item())
                term = (lambdas[li] * layer_scale / n) * d_li
                weighted_total = term if weighted_total is None else (weighted_total + term)
            weighted_total.backward()
    finally:
        for m, f in flags:
            m.training = f
    return {li: sums[li] / n for li in layer_indices}


# ---------------------------------------------------------------------------
# Classic CL Baseline 1: LwF Output-Logit Top-K KL Distillation (Zero 2x VRAM!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def precompute_lwf_teacher_topk(model, rows: List[dict], topk: int = 64, temp: float = 2.0) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    inner, lm_head = _get_inner_transformer(model)
    device = next(inner.parameters()).device
    model.eval()
    cache = []
    for row in rows:
        ids = torch.tensor([row["input_ids"]], device=device, dtype=torch.long)
        positions = [row["positions"][s] for s in row["answer_prediction_slots"]]
        h = inner(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).last_hidden_state[0, positions, :]
        logits = lm_head(h).float() / temp  # (S, V)
        top_vals, top_idx = torch.topk(logits, k=topk, dim=-1)
        # Normalize probabilities over top-k support (captures >99.5% of mass cleanly)
        p_teacher = F.softmax(top_vals, dim=-1).cpu()
        cache.append((top_idx.cpu(), p_teacher))
    return cache


def compute_and_backward_lwf_microbatch(
    model,
    rows: List[dict],
    teacher_refs: List[Tuple[torch.Tensor, torch.Tensor]],
    weight: float,
    temp: float = 2.0,
) -> float:
    inner, lm_head = _get_inner_transformer(model)
    device = next(inner.parameters()).device
    n = float(len(rows))
    flags = [(m, m.training) for m in model.modules()]
    model.eval()
    kl_sum = 0.0
    try:
        for row, (top_idx_cpu, p_t_cpu) in zip(rows, teacher_refs):
            ids = torch.tensor([row["input_ids"]], device=device, dtype=torch.long)
            positions = [row["positions"][s] for s in row["answer_prediction_slots"]]
            h = inner(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).last_hidden_state[0, positions, :]
            logits = lm_head(h).float() / temp  # (S, V)
            log_p_full = F.log_softmax(logits, dim=-1)
            top_idx = top_idx_cpu.to(device)
            p_t = p_t_cpu.to(device)
            log_p_s = torch.gather(log_p_full, dim=-1, index=top_idx)
            log_p_t = torch.log(p_t.clamp_min(1e-12))
            kl = (temp * temp) * (p_t * (log_p_t - log_p_s)).sum(dim=-1).mean()
            kl_sum += float(kl.detach().item())
            ((weight / n) * kl).backward()
    finally:
        for m, f in flags:
            m.training = f
    return kl_sum / n


# ---------------------------------------------------------------------------
# Classic CL Baseline 2: L2-SP Parameter-Space Regularization
# ---------------------------------------------------------------------------
def compute_and_backward_l2sp_lora(model, weight: float) -> float:
    """Exact ||Delta W||_F^2 = ||(alpha/r) * B @ A||_F^2 averaged over LoRA layers."""
    total_sq = None
    n_mods = 0
    for mod in model.modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and "default" in mod.lora_A:
            A = mod.lora_A["default"].weight.float()  # (r, in)
            B = mod.lora_B["default"].weight.float()  # (out, r)
            scale = float(mod.scaling["default"])
            # Tr((B A)^T (B A)) = Tr((B^T B)(A A^T)) -> O(r^2 (in+out)), exact & fast!
            btb = B.T @ B
            aat = A @ A.T
            sq = (scale * scale) * (btb * aat).sum()
            total_sq = sq if total_sq is None else (total_sq + sq)
            n_mods += 1
    if total_sq is None:
        return 0.0
    loss = (weight * 0.5) * (total_sq / float(max(1, n_mods)))
    loss.backward()
    return float(loss.detach().item())


# ---------------------------------------------------------------------------
# Standard Chunked SFT CE Loss (Dynamic pad_token_id!)
# ---------------------------------------------------------------------------
def compute_chunked_ce_loss(model, batch: List[dict], denom_tokens: int, pad_token_id: int) -> torch.Tensor:
    length = 8 * math.ceil(max(len(r["input_ids"]) for r in batch) / 8)
    tokens = torch.full((len(batch), length), pad_token_id, dtype=torch.long)
    labels = torch.full_like(tokens, -100)
    mask = torch.zeros_like(tokens)
    for i, row in enumerate(batch):
        l = len(row["input_ids"])
        tokens[i, :l] = torch.tensor(row["input_ids"], dtype=torch.long)
        labels[i, :l] = torch.tensor(row["labels"], dtype=torch.long)
        mask[i, :l] = 1

    inner, lm_head = _get_inner_transformer(model)
    states = inner(
        input_ids=tokens.cuda(non_blocking=True),
        attention_mask=mask.cuda(non_blocking=True),
        use_cache=False,
    ).last_hidden_state[:, :-1]
    y = labels[:, 1:].cuda(non_blocking=True)
    active = y.ne(-100)
    x = states[active]
    y = y[active]

    def chunk_fn(z, t):
        return F.cross_entropy(lm_head(z).float(), t, reduction="sum")

    total = sum(
        checkpoint(chunk_fn, h, t, use_reentrant=False)
        for h, t in zip(x.split(128), y.split(128))
    )
    return total / float(denom_tokens)


def cosine_warmup_lr(step_idx_0: int, peak_lr: float, warmup_steps: int, total_steps: int) -> float:
    if step_idx_0 < warmup_steps:
        return peak_lr * ((step_idx_0 + 1) / float(max(1, warmup_steps)))
    progress = (step_idx_0 - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return peak_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def run_training(args) -> None:
    t_start = time.monotonic()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    out_dir = Path(args.out_dir)
    if args.smoke:
        out_dir = Path(str(out_dir) + "_smoke")
        if out_dir.exists():
            shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)

    base_model_dir = Path(args.base_model)
    tokenizer = AutoTokenizer.from_pretrained(str(base_model_dir), local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)
    tok_len = len(tokenizer)
    is_qwen3 = tok_len > 151666
    strip_think = (not args.retokenize_raw) and (not is_qwen3)

    # Load dataset + probe texts
    fl_dir = PROJECT_ROOT / "data_cache" / "flores200_dev"
    if args.lang == "sw":
        order_path = ORDER_JSON
        lock_path = INPUT_LOCK_JSON
        order_full = json.loads(order_path.read_text())
        n_samples = args.n_samples
        sel_order = order_full[:n_samples]
        sw_raw_rows = [json.loads(l) for l in SW_RAW_JSONL.open("r", encoding="utf-8")]
        en_raw_rows = [json.loads(l) for l in EN_RAW_JSONL.open("r", encoding="utf-8")]
        probe_en_texts = [en_raw_rows[i]["instruction"] for i in sel_order[: min(128, n_samples)]]
        probe_tgt_texts = [sw_raw_rows[i]["instruction"] for i in sel_order[: min(128, n_samples)]]
        if args.retokenize_raw:
            print(f"[Step5] Re-tokenizing SW raw JSONL ({n_samples} rows) with {base_model_dir.name} tokenizer...", flush=True)
            ds = {i: build_sft_row_from_raw(tokenizer, sw_raw_rows[i], max_len=1024) for i in sel_order}
        else:
            ds = load_from_disk(str(TOKENIZED_DATA_DIR))
    elif args.lang == "ar":
        ar_root = Path("/data0/users/lixiaoyang/reproductions/qwen3_ar_mofo_8k_v1")
        order_path = ar_root / "order.json"
        lock_path = ar_root / "input_lock.json"
        order_full = json.loads(order_path.read_text())
        ds_loaded = load_from_disk(str(ar_root / "inputs" / "ar_train_tokenized"))
        ds = ds_loaded["train"] if hasattr(ds_loaded, "keys") else ds_loaded
        n_samples = args.n_samples
        sel_order = order_full[:n_samples]
        probe_en_texts = [l.strip() for l in (fl_dir / "eng_Latn.dev").read_text().splitlines() if l.strip()][:128]
        probe_tgt_texts = [l.strip() for l in (fl_dir / "arb_Arab.dev").read_text().splitlines() if l.strip()][:128]
    elif args.lang == "bn":
        bn_root = Path("/data0/users/lixiaoyang/reproductions/sw_bn_p_8k_v1")
        order_path = bn_root / "inputs" / "ids.json"
        lock_path = bn_root / "records" / "data_lock.json"
        ds_loaded = load_from_disk(str(bn_root / "inputs" / "bn_train_tokens"))
        ds = ds_loaded["train"] if hasattr(ds_loaded, "keys") else ds_loaded
        order_full = list(range(len(ds)))
        n_samples = args.n_samples
        sel_order = order_full[:n_samples]
        probe_en_texts = [l.strip() for l in (fl_dir / "eng_Latn.dev").read_text().splitlines() if l.strip()][:128]
        probe_tgt_texts = [l.strip() for l in (fl_dir / "ben_Beng.dev").read_text().splitlines() if l.strip()][:128]
    else:
        raise ValueError(f"Unsupported --lang: {args.lang}")

    def _strip_qwen3_think_row(row: dict) -> dict:
        ids = list(row["input_ids"])
        labs = list(row["labels"])
        mask = list(row["attention_mask"])
        out_ids, out_labs, out_mask = [], [], []
        i, n_len = 0, len(ids)
        while i < n_len:
            if i + 3 < n_len and ids[i] == 151667 and ids[i + 2] == 151668:
                i += 4
                continue
            if ids[i] >= tok_len:
                i += 1
                continue
            out_ids.append(ids[i])
            out_labs.append(labs[i])
            out_mask.append(mask[i])
            i += 1
        return {"input_ids": out_ids, "labels": out_labs, "attention_mask": out_mask}

    def _strip_qwen3_think_anchor(row: dict) -> dict:
        ids = list(row["input_ids"])
        keep_idx = []
        old_to_new = {}
        i, n_len = 0, len(ids)
        while i < n_len:
            if i + 3 < n_len and ids[i] == 151667 and ids[i + 2] == 151668:
                fallback = max(0, len(keep_idx) - 1)
                for j in range(i, i + 4):
                    old_to_new[j] = fallback
                i += 4
                continue
            if ids[i] >= tok_len:
                old_to_new[i] = max(0, len(keep_idx) - 1)
                i += 1
                continue
            old_to_new[i] = len(keep_idx)
            keep_idx.append(i)
            i += 1
        r2 = dict(row)
        r2["input_ids"] = [ids[k] for k in keep_idx]
        r2["positions"] = [old_to_new[p] for p in row["positions"]]
        return r2

    model = AutoModelForCausalLM.from_pretrained(
        str(base_model_dir),
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    ).cuda()
    model.config.use_cache = False
    n_blocks = model.config.num_hidden_layers

    # Module 1: Auto-Core Geometry Partition OR Manual Override
    auto_core_info = None
    if args.auto_core_tau is not None:
        print(f"[Step5] Running Module 1 Auto-Core Partition (lang={args.lang}, tau={args.auto_core_tau})...", flush=True)
        auto_core_info = run_auto_core_partition(model, tokenizer, probe_en_texts, probe_tgt_texts, tau=args.auto_core_tau)
        trainable_blocks = auto_core_info["trainable_blocks"]
        frozen_blocks = auto_core_info["core_blocks"]
        default_anchor_layers = [auto_core_info["b_in"], auto_core_info["b_out"]]
        print(
            f"[Step5] Auto-Core ({auto_core_info['elapsed_sec']}s): peak=B{auto_core_info['peak_block']} "
            f"({auto_core_info['peak_overlap']:.4f}) -> frozen B{frozen_blocks[0]}-B{frozen_blocks[-1]} "
            f"({len(frozen_blocks)}L), boundaries=(B{default_anchor_layers[0]}, B{default_anchor_layers[1]})",
            flush=True,
        )
    else:
        assert args.trainable_blocks, "Provide either --auto-core-tau or --trainable-blocks"
        trainable_blocks = parse_block_spec(args.trainable_blocks, n_blocks)
        tset = set(trainable_blocks)
        frozen_blocks = [b for b in range(n_blocks) if b not in tset]
        default_anchor_layers = []

    trainable_block_set = set(trainable_blocks)
    if args.anchor_layers:
        anchor_layers = [int(x) for x in args.anchor_layers.split(",") if x.strip()]
    else:
        anchor_layers = default_anchor_layers

    # Build Anchor Buckets (supports single-lang EN OR cumulative multilingual EN+SW+AR!)
    anchor_buckets_rows: List[List[dict]] = []
    anchor_buckets_refs: List[List[Dict[int, torch.Tensor]]] = []
    use_anchor = bool(anchor_layers) and (args.pd_anchor or args.anchor_weight > 0.0)

    def _load_en_space_v3(n_take: int) -> List[dict]:
        all_a = [json.loads(line) for line in AUX_ANCHOR_JSONL.read_text().splitlines() if line.strip()]
        half_n = max(4, n_take // 2)
        m_all = [r for r in all_a if r.get("capability") == "math"][:half_n]
        i_all = [r for r in all_a if r.get("capability") != "math"][:half_n]
        out = m_all + i_all
        if strip_think:
            out = [_strip_qwen3_think_anchor(r) for r in out]
        return out

    def _load_raw_anchor(jsonl_path: Path, n_take: int, tag: str) -> List[dict]:
        rows_raw = [json.loads(l) for l in jsonl_path.open("r", encoding="utf-8")]
        # Deterministic evenly spaced slice across dataset
        step_s = max(1, len(rows_raw) // max(1, n_take))
        chosen = [rows_raw[(k * step_s) % len(rows_raw)] for k in range(n_take)]
        return [build_anchor_row_from_raw(tokenizer, r, f"{tag}-{k}", tag) for k, r in enumerate(chosen)]

    if use_anchor:
        if args.multi_anchor_langs:
            # e.g. "en:64,sw:64" or "en:64,sw:32,ar:32"
            specs = [s.strip() for s in args.multi_anchor_langs.split(",") if s.strip()]
            for sp in specs:
                lg, cnt_s = sp.split(":")
                cnt = int(cnt_s)
                if lg == "en":
                    if args.anchor_source == "space_v3" and not args.retokenize_raw:
                        en_rows = _load_en_space_v3(cnt)
                        anchor_buckets_rows.append([r for r in en_rows if r.get("capability") == "math"])
                        anchor_buckets_rows.append([r for r in en_rows if r.get("capability") != "math"])
                    else:
                        anchor_buckets_rows.append(_load_raw_anchor(EN_RAW_JSONL, cnt, "en"))
                elif lg == "sw":
                    anchor_buckets_rows.append(_load_raw_anchor(SW_RAW_JSONL, cnt, "sw"))
                elif lg == "ar":
                    anchor_buckets_rows.append(_load_raw_anchor(AR_RAW_JSONL, cnt, "ar"))
                elif lg == "bn":
                    anchor_buckets_rows.append(_load_raw_anchor(BN_RAW_JSONL, cnt, "bn"))
                else:
                    raise ValueError(f"Unsupported anchor lang: {lg}")
        else:
            if args.anchor_source == "space_v3" and not args.retokenize_raw:
                all_a = _load_en_space_v3(args.anchor_n)
                anchor_buckets_rows.append([r for r in all_a if r.get("capability") == "math"])
                anchor_buckets_rows.append([r for r in all_a if r.get("capability") != "math"])
            else:
                en_a = _load_raw_anchor(EN_RAW_JSONL, args.anchor_n, "en")
                anchor_buckets_rows.append(en_a[: len(en_a) // 2])
                anchor_buckets_rows.append(en_a[len(en_a) // 2 :])

        total_a = sum(len(b) for b in anchor_buckets_rows)
        print(
            f"[Step5] Precomputing frozen reference anchor states: {len(anchor_buckets_rows)} buckets, "
            f"total={total_a} rows at layers {anchor_layers}...",
            flush=True,
        )
        model.eval()
        with torch.no_grad():
            for bucket in anchor_buckets_rows:
                refs_b = []
                for row in bucket:
                    st = {li: t.detach().cpu() for li, t in _read_anchor_states(model, row, anchor_layers).items()}
                    refs_b.append(st)
                anchor_buckets_refs.append(refs_b)

    # Classic CL Baseline 1: LwF Output-Logit KL Distillation on exact same 128 EN rows
    lwf_rows_m: List[dict] = []
    lwf_rows_i: List[dict] = []
    lwf_refs_m: List[Tuple[torch.Tensor, torch.Tensor]] = []
    lwf_refs_i: List[Tuple[torch.Tensor, torch.Tensor]] = []
    if args.lwf_kl_weight > 0.0:
        if args.retokenize_raw or args.anchor_source == "generic_en":
            all_lwf = _load_raw_anchor(EN_RAW_JSONL, 128, "en")
            lwf_rows_m = all_lwf[: len(all_lwf) // 2]
            lwf_rows_i = all_lwf[len(all_lwf) // 2 :]
        else:
            all_lwf = _load_en_space_v3(128)
            lwf_rows_m = [r for r in all_lwf if r.get("capability") == "math"]
            lwf_rows_i = [r for r in all_lwf if r.get("capability") != "math"]
        print(f"[Step5] Precomputing LwF teacher top-64 logits (T={args.lwf_temp}) on 128 EN rows...", flush=True)
        lwf_refs_m = precompute_lwf_teacher_topk(model, lwf_rows_m, topk=64, temp=args.lwf_temp)
        lwf_refs_i = precompute_lwf_teacher_topk(model, lwf_rows_i, topk=64, temp=args.lwf_temp)

    # Classic CL Baseline 3: Experience Replay SFT (128 space_v3 OR 800 generic_en!)
    replay_rows: List[dict] = []
    if args.en_replay_weight > 0.0:
        if args.en_replay_source == "space_v3":
            for row in [json.loads(l) for l in AUX_ANCHOR_JSONL.read_text().splitlines() if l.strip()]:
                ids = list(row["input_ids"])
                pl = int(row["prefix_length"])
                sft_r = {"input_ids": ids, "labels": [-100] * pl + ids[pl:], "attention_mask": [1] * len(ids)}
                if strip_think:
                    sft_r = _strip_qwen3_think_row(sft_r)
                replay_rows.append(sft_r)
        else:
            en_all = [json.loads(l) for l in EN_RAW_JSONL.open("r", encoding="utf-8")]
            step_s = max(1, len(en_all) // args.en_replay_n)
            for k in range(args.en_replay_n):
                r_sft = build_sft_row_from_raw(tokenizer, en_all[(k * step_s) % len(en_all)], max_len=512)
                if any(t != -100 for t in r_sft["labels"][1:]):
                    replay_rows.append(r_sft)
        print(f"[Step5] Loaded {len(replay_rows)} EN Experience Replay rows (source={args.en_replay_source}, w={args.en_replay_weight}).", flush=True)

    # Configure Trainable Parameters (Direct vs LoRA)
    if args.mode == "direct":
        model.requires_grad_(False)
        named_trainable: Dict[str, torch.nn.Parameter] = {}
        for name, param in model.named_parameters():
            m = PROJ_RE.fullmatch(name)
            if m and int(m.group(1)) in trainable_block_set and m.group(3) in TARGET_PROJS:
                param.requires_grad_(True)
                named_trainable[name] = param
        trainable_params = list(named_trainable.values())
        trainable_numel = sum(p.numel() for p in trainable_params)
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        peak_lr = args.lr if args.lr is not None else 5e-5
        wd = args.weight_decay if args.weight_decay is not None else 0.01
        cpu_states: Dict[int, List[torch.Tensor]] = {}
        opt = None
    else:
        from peft import LoraConfig, get_peft_model

        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=list(TARGET_PROJS),
            layers_to_transform=trainable_blocks,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
        named_trainable = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                m = re.search(r"model\.layers\.(\d+)\.", name)
                assert m is not None and int(m.group(1)) in trainable_block_set, f"Leak: {name}"
                named_trainable[name] = param
        trainable_params = list(named_trainable.values())
        trainable_numel = sum(p.numel() for p in trainable_params)
        model.enable_input_require_grads()
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        peak_lr = args.lr if args.lr is not None else 1e-4
        wd = args.weight_decay if args.weight_decay is not None else 0.0
        opt = torch.optim.AdamW(trainable_params, lr=peak_lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=wd)
        cpu_states = {}

    # Initialize Primal-Dual multipliers
    lambdas: Dict[int, float] = {}
    ema_drifts: Dict[int, Optional[float]] = {li: None for li in anchor_layers}
    if use_anchor:
        init_lam = args.pd_lam_init if args.pd_anchor else args.anchor_weight
        for li in anchor_layers:
            lambdas[li] = float(init_lam)

    rng = torch.Generator().manual_seed(args.seed)
    steps_to_run = 2 if args.smoke else args.total_steps
    bs = 16
    if n_samples == 8000 and args.total_steps == 500:
        sample_stream = list(sel_order)
    else:
        sample_stream = []
        ep = 0
        while len(sample_stream) < args.total_steps * bs:
            if ep == 0:
                sample_stream.extend(sel_order)
            else:
                perm = torch.randperm(n_samples, generator=rng).tolist()
                sample_stream.extend([sel_order[p] for p in perm])
            ep += 1

    run_config = {
        "arm_name": args.arm_name,
        "base_model": str(base_model_dir),
        "lang": args.lang,
        "mode": args.mode,
        "seed": args.seed,
        "n_samples": n_samples,
        "total_steps": args.total_steps,
        "auto_core_info": auto_core_info,
        "trainable_blocks": trainable_blocks,
        "frozen_blocks": frozen_blocks,
        "trainable_params": trainable_numel,
        "anchor_layers": anchor_layers,
        "pd_anchor": args.pd_anchor,
        "pd_eps": args.pd_eps if args.pd_anchor else None,
        "multi_anchor_langs": args.multi_anchor_langs,
        "lwf_kl_weight": args.lwf_kl_weight,
        "l2sp_weight": args.l2sp_weight,
        "en_replay_weight": args.en_replay_weight,
        "en_replay_source": args.en_replay_source if args.en_replay_weight > 0 else None,
        "en_replay_n": len(replay_rows),
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2, ensure_ascii=False))
    print(
        f"[Step5] {args.arm_name} | base={base_model_dir.name} | lang={args.lang} | mode={args.mode} | "
        f"params={trainable_numel:,} | anchor={anchor_layers} ({args.multi_anchor_langs or args.anchor_source}) | "
        f"lwf={args.lwf_kl_weight} | l2sp={args.l2sp_weight} | replay={len(replay_rows)}",
        flush=True,
    )

    n_in_tokens = 0
    n_sup_tokens = 0
    trace_path = out_dir / "train_trace.jsonl"

    with trace_path.open("w", encoding="utf-8") as trace_f:
        for step_idx in range(steps_to_run):
            t_step = time.monotonic()
            batch = [ds[i] for i in sample_stream[step_idx * bs : (step_idx + 1) * bs]]
            if strip_think:
                batch = [_strip_qwen3_think_row(r) for r in batch]
            denom = sum(sum(t != -100 for t in row["labels"][1:]) for row in batch)
            n_in_tokens += sum(len(row["input_ids"]) for row in batch)
            n_sup_tokens += denom

            # 1. Target SFT Loss
            loss_val = 0.0
            for mb in range(0, bs, 2):
                part = compute_chunked_ce_loss(model, batch[mb : mb + 2], denom, pad_id)
                part.backward()
                loss_val += float(part.detach().item())
            assert math.isfinite(loss_val), f"Non-finite SFT loss at step {step_idx + 1}"

            # 1b. Experience Replay SFT (if enabled)
            replay_loss_val = 0.0
            if args.en_replay_weight > 0.0 and replay_rows:
                rb_n = args.anchor_batch
                r_batch = [replay_rows[(step_idx * rb_n + k) % len(replay_rows)] for k in range(rb_n)]
                r_denom = sum(sum(t != -100 for t in r["labels"][1:]) for r in r_batch)
                for mb in range(0, len(r_batch), 2):
                    part = args.en_replay_weight * compute_chunked_ce_loss(model, r_batch[mb : mb + 2], r_denom, pad_id)
                    part.backward()
                    replay_loss_val += float(part.detach().item())

            # 1c. LwF Output Logit KL (if enabled)
            lwf_kl_val = 0.0
            if args.lwf_kl_weight > 0.0 and lwf_rows_m:
                half = max(1, args.anchor_batch // 2)
                m_ids = [(step_idx * half + k) % len(lwf_rows_m) for k in range(half)]
                i_ids = [(step_idx * half + k) % len(lwf_rows_i) for k in range(half)]
                lr_batch = [lwf_rows_m[j] for j in m_ids] + [lwf_rows_i[j] for j in i_ids]
                lf_batch = [lwf_refs_m[j] for j in m_ids] + [lwf_refs_i[j] for j in i_ids]
                lwf_kl_val = compute_and_backward_lwf_microbatch(
                    model, lr_batch, lf_batch, weight=args.lwf_kl_weight, temp=args.lwf_temp
                )

            # 1d. L2-SP Parameter Regularization (if enabled)
            l2sp_val = 0.0
            if args.l2sp_weight > 0.0 and args.mode == "lora":
                l2sp_val = compute_and_backward_l2sp_lora(model, args.l2sp_weight)

            # 2. Boundary Primal-Dual Anchor (stratified across active buckets)
            drifts_step: Dict[int, float] = {}
            if use_anchor:
                n_bk = len(anchor_buckets_rows)
                a_rows, a_refs = [], []
                for k in range(args.anchor_batch):
                    bi = (step_idx * args.anchor_batch + k) % n_bk
                    idx_in_b = ((step_idx * args.anchor_batch + k) // n_bk) % len(anchor_buckets_rows[bi])
                    a_rows.append(anchor_buckets_rows[bi][idx_in_b])
                    a_refs.append(anchor_buckets_refs[bi][idx_in_b])
                drifts_step = compute_and_backward_anchor_microbatch(model, a_rows, a_refs, anchor_layers, lambdas)
                for li in anchor_layers:
                    d_v = drifts_step[li]
                    assert math.isfinite(d_v), f"Non-finite drift at layer {li} step {step_idx + 1}"
                    ema_drifts[li] = d_v if ema_drifts[li] is None else (1.0 - args.pd_ema) * ema_drifts[li] + args.pd_ema * d_v
                    if args.pd_anchor:
                        rel_err = (ema_drifts[li] - args.pd_eps) / max(args.pd_eps, 1e-8)
                        lambdas[li] = float(min(args.pd_lam_max, max(args.pd_lam_min, lambdas[li] + args.pd_eta * rel_err)))

            # 3. Optimizer Step
            lr = cosine_warmup_lr(step_idx, peak_lr, args.warmup_steps, args.total_steps)
            if args.mode == "direct":
                with torch.no_grad():
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0, error_if_nonfinite=True).item())
                    bc1 = 1.0 - (0.9 ** (step_idx + 1))
                    bc2 = 1.0 - (0.999 ** (step_idx + 1))
                    for k_idx, p in enumerate(trainable_params):
                        w = p.view(-1)
                        grad = p.grad.view(-1)
                        if k_idx not in cpu_states:
                            cpu_states[k_idx] = [
                                torch.zeros(w.numel(), dtype=torch.float32),
                                torch.zeros(w.numel(), dtype=torch.float32),
                            ]
                        first, second = cpu_states[k_idx]
                        for pos in range(0, w.numel(), 4194304):
                            sl = slice(pos, pos + 4194304)
                            m_t = first[sl].cuda(non_blocking=True)
                            v_t = second[sl].cuda(non_blocking=True)
                            g_t = grad[sl].float()
                            m_t.mul_(0.9).add_(g_t, alpha=0.1)
                            v_t.mul_(0.999).addcmul_(g_t, g_t, value=0.001)
                            after = (
                                w[sl].float() * (1.0 - lr * wd)
                                - (lr / bc1) * m_t / (v_t.sqrt() / math.sqrt(bc2) + 1e-8)
                            ).bfloat16()
                            w[sl].copy_(after)
                            first[sl].copy_(m_t, non_blocking=False)
                            second[sl].copy_(v_t, non_blocking=False)
                        p.grad = None
            else:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0, error_if_nonfinite=True).item())
                for pg in opt.param_groups:
                    pg["lr"] = lr
                opt.step()
                opt.zero_grad(set_to_none=True)

            rec = {
                "step": step_idx + 1,
                "arm": args.arm_name,
                "loss": round(loss_val, 5),
                "replay_loss": round(replay_loss_val, 5) if args.en_replay_weight > 0 else None,
                "lwf_kl": round(lwf_kl_val, 5) if args.lwf_kl_weight > 0 else None,
                "l2sp": round(l2sp_val, 5) if args.l2sp_weight > 0 else None,
                "drifts": {str(k): round(v, 5) for k, v in drifts_step.items()},
                "ema_drifts": {str(k): round(ema_drifts[k], 5) for k in anchor_layers if ema_drifts[k] is not None},
                "lambdas": {str(k): round(lambdas[k], 4) for k in anchor_layers},
                "lr": lr,
                "grad_norm": round(grad_norm, 4),
                "step_sec": round(time.monotonic() - t_step, 3),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
            }
            trace_f.write(json.dumps(rec) + "\n")
            trace_f.flush()
            if (step_idx + 1) in (1, 2, 10, 50) or (step_idx + 1) % 50 == 0 or (step_idx + 1) == steps_to_run:
                print(json.dumps(rec), flush=True)

    cpu_states.clear()
    del opt
    torch.cuda.empty_cache()
    gc.collect()

    if args.mode == "direct":
        model.cpu()
        if not args.smoke:
            model.config.use_cache = True
            model.save_pretrained(str(out_dir), safe_serialization=True)
            for fname in ("tokenizer.json", "tokenizer_config.json", "tokenizer.model", "vocab.json", "merges.txt", "generation_config.json", "special_tokens_map.json"):
                src = base_model_dir / fname
                if src.exists():
                    shutil.copy2(src, out_dir / fname)
    else:
        if not args.smoke:
            model.save_pretrained(str(out_dir), safe_serialization=True)
            with safe_open(str(out_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as f:
                for k in f.keys():
                    m = re.search(r"model\.layers\.(\d+)\.", k)
                    assert m is not None and int(m.group(1)) in trainable_block_set, f"Adapter leak: {k}"
            print(f"[Step5] LoRA layer-mask audit PASSED! Saved -> {out_dir}", flush=True)

    done_meta = {
        "arm_name": args.arm_name,
        "base_model": str(base_model_dir),
        "lang": args.lang,
        "mode": args.mode,
        "smoke": args.smoke,
        "seed": args.seed,
        "steps": steps_to_run,
        "trainable_blocks": trainable_blocks,
        "frozen_blocks": frozen_blocks,
        "anchor_layers": anchor_layers,
        "final_lambdas": {str(k): round(lambdas[k], 4) for k in anchor_layers},
        "final_ema_drifts": {str(k): round(ema_drifts[k], 5) for k in anchor_layers if ema_drifts[k] is not None},
        "trainable_params": trainable_numel,
        "input_tokens": n_in_tokens,
        "supervised_tokens": n_sup_tokens,
        "wall_seconds": round(time.monotonic() - t_start, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
    }
    (out_dir / "DONE.json").write_text(json.dumps(done_meta, indent=2, ensure_ascii=False))
    print(f"[Step5] DONE {args.arm_name} in {done_meta['wall_seconds']}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-name", required=True)
    ap.add_argument("--base-model", type=str, default=str(BASE_MODEL_DIR))
    ap.add_argument("--lang", choices=["sw", "ar", "bn"], default="sw")
    ap.add_argument("--mode", choices=["direct", "lora"], required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-samples", type=int, default=8000)
    ap.add_argument("--total-steps", type=int, default=500)
    ap.add_argument("--warmup-steps", type=int, default=25)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=128)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--retokenize-raw", action="store_true")

    # Module 1
    ap.add_argument("--auto-core-tau", type=float, default=None)
    ap.add_argument("--trainable-blocks", type=str, default="")

    # Module 2: PD Boundary Anchor (+ Cumulative Multilingual Anchor)
    ap.add_argument("--anchor-layers", type=str, default="")
    ap.add_argument("--anchor-weight", type=float, default=0.0)
    ap.add_argument("--anchor-batch", type=int, default=4)
    ap.add_argument("--anchor-source", choices=["space_v3", "generic_en"], default="space_v3")
    ap.add_argument("--anchor-n", type=int, default=128)
    ap.add_argument("--multi-anchor-langs", type=str, default="", help='e.g. "en:64,sw:64" or "en:64,sw:32,ar:32"')
    ap.add_argument("--pd-anchor", action="store_true")
    ap.add_argument("--pd-eps", type=float, default=0.015)
    ap.add_argument("--pd-eta", type=float, default=0.05)
    ap.add_argument("--pd-ema", type=float, default=0.15)
    ap.add_argument("--pd-lam-init", type=float, default=0.5)
    ap.add_argument("--pd-lam-min", type=float, default=0.05)
    ap.add_argument("--pd-lam-max", type=float, default=3.0)

    # Classic CL Baselines
    ap.add_argument("--lwf-kl-weight", type=float, default=0.0)
    ap.add_argument("--lwf-temp", type=float, default=2.0)
    ap.add_argument("--l2sp-weight", type=float, default=0.0)
    ap.add_argument("--en-replay-weight", type=float, default=0.0)
    ap.add_argument("--en-replay-source", choices=["space_v3", "generic_en"], default="space_v3")
    ap.add_argument("--en-replay-n", type=int, default=128)

    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
