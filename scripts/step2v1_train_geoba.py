#!/usr/bin/env python3
"""
Step 2-v1 Trainer: GeoBA (BA-FCIA v1 — Geometry-Diagnosed Boundary-Anchored
Primal-Dual Continual Adaptation with optional Interface-to-Core Alignment).

Upgrades BA-FCIA v0 (pilot) into a fully principled, non-heuristic algorithm:
  Module 1 (--auto-core-tau 0.85):
    Zero-training SVD Top-32 mean-centered principal subspace overlap on 128
    in-domain EN-SW prompt pairs (0 benchmark overlap!) -> automatically sets
    frozen semantic core C = [c_start, c_end], trainable interfaces E U O,
    and phase boundaries (b_in = c_start - 1, b_out = L - 1).
  Module 2 (--pd-anchor):
    Stratified micro-batch (2 math + 2 instruction = 4 rows/step) English
    task-state anchoring with independent per-boundary Primal-Dual multipliers:
      lambda_b <- clip(lambda_b + eta * (ema(d_b) - eps_b) / eps_b, lam_min, lam_max)
    Unified physical drift budget eps works across BOTH Full (direct) and LoRA
    without manual lambda tuning or single-sample gradient spikes.
  Module 3 (--ica-weight gamma):
    Interface-to-Core Alignment at b_in using mean-centered InfoNCE pulling
    target-language prompt representations toward cached frozen Base-EN
    coordinates at b_in (zero extra task labels; forward stops at b_in!).
  Few-Shot & Fair Control:
    --n-samples N (uses exact prefix order[:N] of Suite A)
    --add-translation-pairs (interleaves parallel EN<->SW prompt translation SFT
    from the exact same N pairs as a strict anti-free-lunch control for ICA).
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


# ---------------------------------------------------------------------------
# Module 1: Zero-Training Auto-Core Geometry Partition
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_auto_core_partition(
    model,
    tokenizer,
    en_prompts: List[str],
    sw_prompts: List[str],
    tau: float = 0.85,
    subspace_k: int = 32,
) -> dict:
    """Compute Top-k mean-centered principal subspace overlap O_k(l) on Base model."""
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
    h_sw = encode_pool(sw_prompts)

    ov_curve = []
    for b in range(n_blocks):
        xc = h_en[b].astype(np.float64)
        yc = h_sw[b].astype(np.float64)
        xc = xc - xc.mean(axis=0, keepdims=True)
        yc = yc - yc.mean(axis=0, keepdims=True)
        _, _, vtx = np.linalg.svd(xc, full_matrices=False)
        _, _, vty = np.linalg.svd(yc, full_matrices=False)
        ke = min(subspace_k, vtx.shape[0], vty.shape[0])
        ov = float(np.sum((vtx[:ke] @ vty[:ke].T) ** 2) / ke)
        ov_curve.append(round(ov, 5))

    # Exclude first/last 2 extreme interface blocks when identifying interior core peak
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
# Module 2: Boundary Task-State Anchor Loss (Micro-batch + Per-Layer Dict)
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
    """
    Accumulates weighted anchor gradients over a stratified micro-batch of EN rows
    and returns mean per-layer relative squared L2 drift d_l.
    """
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
# Module 3: Interface-to-Core Alignment (ICA) at b_in (Early-Exit Forward!)
# ---------------------------------------------------------------------------
def _forward_to_block(
    model, input_ids: torch.Tensor, attention_mask: torch.Tensor, target_block: int, pool: str = "mean"
) -> torch.Tensor:
    """
    Forward ONLY through embedding + blocks 0..target_block, returning either
    mean-pooled or last-nonpad-token representation at target_block.
    """
    inner, _ = _get_inner_transformer(model)
    captured = {}

    class _EarlyStop(Exception):
        pass

    def hook(_mod, _inp, out):
        t = out[0] if isinstance(out, tuple) else out
        captured["h"] = t
        raise _EarlyStop()

    h_handle = inner.layers[target_block].register_forward_hook(hook)
    try:
        inner(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    except _EarlyStop:
        pass
    finally:
        h_handle.remove()

    h = captured["h"].float()
    if pool == "last":
        last_idx = attention_mask.sum(dim=1).long().clamp_min(1) - 1
        b_idx = torch.arange(h.size(0), device=h.device)
        return h[b_idx, last_idx, :]
    mf = attention_mask.unsqueeze(-1).float()
    return (h * mf).sum(dim=1) / mf.sum(dim=1).clamp_min(1.0)


def _format_clean_chat_prompts(tokenizer, prompts: List[str]) -> List[str]:
    return [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for p in prompts
    ]


@torch.no_grad()
def precompute_ica_en_refs(
    model, tokenizer, en_prompts: List[str], target_block: int, batch_size: int = 32, ica_mode: str = "infonce"
) -> torch.Tensor:
    """Returns CPU float32 tensor (N, d) of frozen Base-EN states at b_in."""
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model.eval()
    use_clean = ica_mode == "clean_l2"
    pool = "last" if use_clean else "mean"
    max_len = 256 if use_clean else 192
    texts = _format_clean_chat_prompts(tokenizer, en_prompts) if use_clean else en_prompts
    outs = []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(texts[i : i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=max_len)
        pooled = _forward_to_block(model, enc["input_ids"].cuda(), enc["attention_mask"].cuda(), target_block, pool=pool)
        outs.append(pooled.cpu())
    return torch.cat(outs, dim=0)


def compute_ica_infonce_loss(
    model,
    tokenizer,
    sw_prompts: List[str],
    en_ref_vecs: torch.Tensor,
    target_block: int,
    temperature: float = 0.1,
    ica_mode: str = "infonce",
) -> Tuple[torch.Tensor, float, float]:
    """
    Interface-to-Core Alignment at b_in pulling SW prompts toward frozen Base-EN.
    Modes:
      - infonce:  Mean-centered InfoNCE on unit hypersphere (tested: warps Euclidean norm)
      - l2:       Raw un-templated normalized Euclidean MSE (tested: template mismatch)
      - clean_l2: Qwen3 Chat-Templated last-token + batch-centered residual normalized L2
                  (matches semantic structure & variance while preserving language mean offset!)
    Returns (loss_tensor, mean_centered_cos, batch_top1_acc).
    """
    use_clean = ica_mode == "clean_l2"
    pool = "last" if use_clean else "mean"
    max_len = 256 if use_clean else 192
    texts = _format_clean_chat_prompts(tokenizer, sw_prompts) if use_clean else sw_prompts
    enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_len)
    z_sw = _forward_to_block(model, enc["input_ids"].cuda(), enc["attention_mask"].cuda(), target_block, pool=pool)
    z_en = en_ref_vecs.to(z_sw.device, dtype=torch.float32)

    z_sw_c = z_sw - z_sw.mean(dim=0, keepdim=True)
    z_en_c = z_en - z_en.mean(dim=0, keepdim=True)
    z_sw_n = F.normalize(z_sw_c, dim=-1, eps=1e-8)
    z_en_n = F.normalize(z_en_c, dim=-1, eps=1e-8)
    logits = (z_sw_n @ z_en_n.T) / temperature
    targets = torch.arange(logits.size(0), device=logits.device)

    if ica_mode == "clean_l2":
        loss = (z_sw_c - z_en_c).square().sum() / z_en_c.square().sum().clamp_min(1e-12)
    elif ica_mode == "l2":
        loss = (z_sw - z_en).square().sum() / z_en.square().sum().clamp_min(1e-12)
    else:
        loss = F.cross_entropy(logits, targets)

    with torch.no_grad():
        diag_cos = float((z_sw_n * z_en_n).sum(dim=-1).mean().item())
        top1 = float((logits.argmax(dim=-1) == targets).float().mean().item())
    return loss, diag_cos, top1


# ---------------------------------------------------------------------------
# Standard SFT Loss + Fair Translation Pair Builder
# ---------------------------------------------------------------------------
def compute_chunked_ce_loss(model, batch: List[dict], denom_tokens: int) -> torch.Tensor:
    length = 8 * math.ceil(max(len(r["input_ids"]) for r in batch) / 8)
    tokens = torch.full((len(batch), length), 151643, dtype=torch.long)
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


def build_translation_sft_rows(tokenizer, en_prompts: List[str], sw_prompts: List[str]) -> List[dict]:
    """Build Qwen3 chat (thinking=False) bidirectional EN<->SW translation SFT rows."""
    rows = []
    for i, (en_p, sw_p) in enumerate(zip(en_prompts, sw_prompts)):
        if i % 2 == 0:
            user_msg = f"Translate the following Swahili text into English:\n\n{sw_p}"
            asst_msg = en_p
        else:
            user_msg = f"Tafsiri maandishi yafuatayo ya Kiingereza kwenda Kiswahili:\n\n{en_p}"
            asst_msg = sw_p
        prompt_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        full_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}, {"role": "assistant", "content": asst_msg}],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        p_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"][:512]
        labels = [-100] * min(len(p_ids), len(f_ids)) + f_ids[min(len(p_ids), len(f_ids)) :]
        if any(t != -100 for t in labels[1:]):
            rows.append({"input_ids": f_ids, "labels": labels})
    return rows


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

    if args.lang == "sw":
        order_path = ORDER_JSON
        lock_path = INPUT_LOCK_JSON
        tok_dir = TOKENIZED_DATA_DIR
        order_full = json.loads(order_path.read_text())
        ds = load_from_disk(str(tok_dir))
        n_samples = args.n_samples
        assert 16 <= n_samples <= len(order_full)
        sel_order = order_full[:n_samples]
        sw_raw_all = [json.loads(l)["instruction"] for l in SW_RAW_JSONL.open()]
        en_raw_all = [json.loads(l)["instruction"] for l in EN_RAW_JSONL.open()]
        sel_en_prompts = [en_raw_all[i] for i in sel_order]
        sel_sw_prompts = [sw_raw_all[i] for i in sel_order]
        probe_en_texts = sel_en_prompts[: min(128, n_samples)]
        probe_tgt_texts = sel_sw_prompts[: min(128, n_samples)]
    elif args.lang == "ar":
        ar_root = Path("/data0/users/lixiaoyang/reproductions/qwen3_ar_mofo_8k_v1")
        order_path = ar_root / "order.json"
        lock_path = ar_root / "input_lock.json"
        tok_dir = ar_root / "inputs" / "ar_train_tokenized"
        order_full = json.loads(order_path.read_text())
        ds_loaded = load_from_disk(str(tok_dir))
        ds = ds_loaded["train"] if hasattr(ds_loaded, "keys") else ds_loaded
        n_samples = args.n_samples
        assert 16 <= n_samples <= len(order_full)
        sel_order = order_full[:n_samples]
        sel_en_prompts, sel_sw_prompts = [], []
        fl_dir = PROJECT_ROOT / "data_cache" / "flores200_dev"
        probe_en_texts = [l.strip() for l in (fl_dir / "eng_Latn.dev").read_text().splitlines() if l.strip()][:128]
        probe_tgt_texts = [l.strip() for l in (fl_dir / "arb_Arab.dev").read_text().splitlines() if l.strip()][:128]
    elif args.lang == "bn":
        bn_root = Path("/data0/users/lixiaoyang/reproductions/sw_bn_p_8k_v1")
        order_path = bn_root / "inputs" / "ids.json"
        lock_path = bn_root / "records" / "data_lock.json"
        tok_dir = bn_root / "inputs" / "bn_train_tokens"
        ds_loaded = load_from_disk(str(tok_dir))
        ds = ds_loaded["train"] if hasattr(ds_loaded, "keys") else ds_loaded
        order_full = list(range(len(ds)))
        n_samples = args.n_samples
        assert 16 <= n_samples <= len(order_full)
        sel_order = order_full[:n_samples]
        sel_en_prompts, sel_sw_prompts = [], []
        fl_dir = PROJECT_ROOT / "data_cache" / "flores200_dev"
        probe_en_texts = [l.strip() for l in (fl_dir / "eng_Latn.dev").read_text().splitlines() if l.strip()][:128]
        probe_tgt_texts = [l.strip() for l in (fl_dir / "ben_Beng.dev").read_text().splitlines() if l.strip()][:128]
    else:
        raise ValueError(f"Unsupported --lang: {args.lang}")

    base_model_dir = Path(args.base_model)
    tokenizer = AutoTokenizer.from_pretrained(str(base_model_dir), local_files_only=True)
    tok_len = len(tokenizer)
    strip_think = tok_len <= 151666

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
        new_pos = [old_to_new[p] for p in row["positions"]]
        r2 = dict(row)
        r2["input_ids"] = [ids[k] for k in keep_idx]
        r2["positions"] = new_pos
        return r2

    model = AutoModelForCausalLM.from_pretrained(
        str(base_model_dir),
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    ).cuda()
    model.config.use_cache = False
    n_blocks = model.config.num_hidden_layers

    # -----------------------------------------------------------------------
    # Module 1: Auto-Core Geometry Partition OR Manual Override
    # -----------------------------------------------------------------------
    auto_core_info = None
    if args.auto_core_tau is not None:
        print(f"[GeoBA] Running Module 1 Auto-Core Partition (lang={args.lang}, tau={args.auto_core_tau}, n_probe={len(probe_en_texts)})...", flush=True)
        auto_core_info = run_auto_core_partition(
            model, tokenizer, probe_en_texts, probe_tgt_texts, tau=args.auto_core_tau
        )
        trainable_blocks = auto_core_info["trainable_blocks"]
        frozen_blocks = auto_core_info["core_blocks"]
        default_anchor_layers = [auto_core_info["b_in"], auto_core_info["b_out"]]
        ica_block = auto_core_info["b_in"]
        print(
            f"[GeoBA] Auto-Core result ({auto_core_info['elapsed_sec']}s): "
            f"peak=B{auto_core_info['peak_block']} ({auto_core_info['peak_overlap']:.4f}) -> "
            f"frozen core B{frozen_blocks[0]}-B{frozen_blocks[-1]} ({len(frozen_blocks)}L), "
            f"trainable={len(trainable_blocks)}L, boundaries=(B{default_anchor_layers[0]}, B{default_anchor_layers[1]})",
            flush=True,
        )
    else:
        assert args.trainable_blocks, "Provide either --auto-core-tau or --trainable-blocks"
        trainable_blocks = parse_block_spec(args.trainable_blocks, n_blocks)
        trainable_set_tmp = set(trainable_blocks)
        frozen_blocks = [b for b in range(n_blocks) if b not in trainable_set_tmp]
        default_anchor_layers = []
        ica_block = args.ica_block if args.ica_block is not None else 11

    trainable_block_set = set(trainable_blocks)
    if args.anchor_layers:
        anchor_layers = [int(x) for x in args.anchor_layers.split(",") if x.strip()]
    else:
        anchor_layers = default_anchor_layers

    if args.ica_block is not None:
        ica_block = args.ica_block

    # -----------------------------------------------------------------------
    # Precompute frozen Base references BEFORE modifying weights / attaching LoRA
    # -----------------------------------------------------------------------
    anchor_rows_math: List[dict] = []
    anchor_rows_inst: List[dict] = []
    anchor_refs_math: List[Dict[int, torch.Tensor]] = []
    anchor_refs_inst: List[Dict[int, torch.Tensor]] = []
    use_anchor = bool(anchor_layers) and (args.pd_anchor or args.anchor_weight > 0.0)
    if use_anchor:
        if args.anchor_source == "space_v3":
            all_a = [json.loads(line) for line in AUX_ANCHOR_JSONL.read_text().splitlines() if line.strip()]
            assert len(all_a) == 128
            if args.anchor_n < 128:
                half_n = max(4, args.anchor_n // 2)
                m_all = [r for r in all_a if r.get("capability") == "math"][:half_n]
                i_all = [r for r in all_a if r.get("capability") != "math"][:half_n]
                all_a = m_all + i_all
        elif args.anchor_source == "generic_en":
            en_all_rows = [json.loads(line) for line in EN_RAW_JSONL.open("r", encoding="utf-8")]
            order_sw = json.loads(ORDER_JSON.read_text())
            chosen_idx = order_sw[-args.anchor_n:]
            all_a = []
            for idx_i, row_i in enumerate(chosen_idx):
                r_raw = en_all_rows[row_i]
                inst_txt = (r_raw.get("instruction") or "").strip()
                inp_txt = (r_raw.get("input") or "").strip()
                user_msg = f"{inst_txt}\n\n{inp_txt}" if inp_txt else inst_txt
                ans_txt = (r_raw.get("output") or "").strip()
                try:
                    p_str = tokenizer.apply_chat_template(
                        [{"role": "user", "content": user_msg}],
                        tokenize=False, add_generation_prompt=True, enable_thinking=False,
                    )
                except TypeError:
                    p_str = tokenizer.apply_chat_template(
                        [{"role": "user", "content": user_msg}],
                        tokenize=False, add_generation_prompt=True,
                    )
                p_ids = tokenizer(p_str, add_special_tokens=False)["input_ids"]
                a_ids = tokenizer(ans_txt, add_special_tokens=False)["input_ids"][:192]
                full_ids = (p_ids + a_ids)[:512]
                pl = min(len(p_ids), len(full_ids) - 1)
                n_ans = max(1, len(full_ids) - pl)
                slots = [
                    max(0, pl - 1),
                    min(len(full_ids) - 1, pl + n_ans // 4),
                    min(len(full_ids) - 1, pl + n_ans // 2),
                    min(len(full_ids) - 1, pl + (3 * n_ans) // 4),
                ]
                all_a.append({
                    "id": f"generic-en-{row_i}",
                    "capability": "math" if idx_i % 2 == 0 else "inst",
                    "input_ids": full_ids,
                    "prefix_length": pl,
                    "positions": [max(0, pl - 1)] + slots,
                    "answer_prediction_slots": [1, 2, 3, 4],
                })
        else:
            raise ValueError(f"Unknown --anchor-source: {args.anchor_source}")

        print(f"[GeoBA] Precomputing frozen Base EN anchor states ({args.anchor_source}, N={len(all_a)}) at layers {anchor_layers}...", flush=True)
        model.eval()
        with torch.no_grad():
            for row in all_a:
                if strip_think and args.anchor_source == "space_v3":
                    row = _strip_qwen3_think_anchor(row)
                st = {li: t.detach().cpu() for li, t in _read_anchor_states(model, row, anchor_layers).items()}
                if row.get("capability") == "math":
                    anchor_rows_math.append(row)
                    anchor_refs_math.append(st)
                else:
                    anchor_rows_inst.append(row)
                    anchor_refs_inst.append(st)
        assert len(anchor_rows_math) > 0 and len(anchor_rows_inst) > 0

    replay_rows_math: List[dict] = []
    replay_rows_inst: List[dict] = []
    if args.en_replay_weight > 0.0:
        all_r = [json.loads(line) for line in AUX_ANCHOR_JSONL.read_text().splitlines() if line.strip()]
        assert len(all_r) == 128
        for row in all_r:
            ids = list(row["input_ids"])
            pl = int(row["prefix_length"])
            labs = [-100] * pl + ids[pl:]
            sft_r = {"input_ids": ids, "labels": labs, "attention_mask": [1] * len(ids)}
            if strip_think:
                sft_r = _strip_qwen3_think_row(sft_r)
            if row.get("capability") == "math":
                replay_rows_math.append(sft_r)
            else:
                replay_rows_inst.append(sft_r)
        assert len(replay_rows_math) == 64 and len(replay_rows_inst) == 64
        print(f"[GeoBA] Loaded 128 EN Experience Replay SFT rows (weight={args.en_replay_weight}, batch={args.anchor_batch}).", flush=True)

    ica_en_refs: Optional[torch.Tensor] = None
    if args.ica_weight > 0.0:
        print(f"[GeoBA] Precomputing frozen Base-EN ICA prompt states at B{ica_block} (N={n_samples}, mode={args.ica_mode})...", flush=True)
        ica_en_refs = precompute_ica_en_refs(model, tokenizer, sel_en_prompts, target_block=ica_block, ica_mode=args.ica_mode)

    trans_sft_rows: List[dict] = []
    if args.add_translation_pairs:
        print(f"[GeoBA] Building fair parallel translation SFT rows (N={n_samples})...", flush=True)
        trans_sft_rows = build_translation_sft_rows(tokenizer, sel_en_prompts, sel_sw_prompts)
        print(f"[GeoBA] Built {len(trans_sft_rows)} translation SFT rows.", flush=True)

    # -----------------------------------------------------------------------
    # Configure Trainable Parameters (Direct vs LoRA)
    # -----------------------------------------------------------------------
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

    # Initialize Primal-Dual multipliers & EMA trackers
    lambdas: Dict[int, float] = {}
    ema_drifts: Dict[int, Optional[float]] = {li: None for li in anchor_layers}
    if use_anchor:
        init_lam = args.pd_lam_init if args.pd_anchor else args.anchor_weight
        for li in anchor_layers:
            lambdas[li] = float(init_lam)

    # Build deterministic sample schedule over sel_order (exact parity for n_samples=8000, steps=500)
    rng = torch.Generator().manual_seed(args.seed)
    steps_to_run = 2 if args.smoke else args.total_steps
    bs = 16
    if n_samples == 8000 and args.total_steps == 500:
        sample_stream = list(sel_order)  # exact Suite A order!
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
        "mode": args.mode,
        "smoke": args.smoke,
        "seed": args.seed,
        "n_samples": n_samples,
        "total_steps": args.total_steps,
        "warmup_steps": args.warmup_steps,
        "auto_core_info": auto_core_info,
        "trainable_blocks": trainable_blocks,
        "frozen_blocks": frozen_blocks,
        "trainable_params": trainable_numel,
        "peak_lr": peak_lr,
        "weight_decay": wd,
        "lora_r": args.lora_r if args.mode == "lora" else None,
        "anchor_layers": anchor_layers,
        "pd_anchor": args.pd_anchor,
        "pd_eps": args.pd_eps if args.pd_anchor else None,
        "pd_eta": args.pd_eta if args.pd_anchor else None,
        "pd_lam_init": args.pd_lam_init if args.pd_anchor else args.anchor_weight,
        "pd_lam_min": args.pd_lam_min if args.pd_anchor else None,
        "pd_lam_max": args.pd_lam_max if args.pd_anchor else None,
        "anchor_batch": args.anchor_batch if use_anchor else 0,
        "ica_weight": args.ica_weight,
        "ica_block": ica_block if args.ica_weight > 0.0 else None,
        "ica_temp": args.ica_temp if args.ica_weight > 0.0 else None,
        "add_translation_pairs": args.add_translation_pairs,
        "lang": args.lang,
        "ica_mode": args.ica_mode if args.ica_weight > 0.0 else None,
        "input_lock_sha256": sha256_file(lock_path),
        "order_sha256": sha256_file(order_path),
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2, ensure_ascii=False))
    print(
        f"[GeoBA] {args.arm_name} | mode={args.mode} | N={n_samples} | steps={steps_to_run} | "
        f"params={trainable_numel:,} | anchor={anchor_layers} (pd={args.pd_anchor}, eps={args.pd_eps}, mb={args.anchor_batch}) | "
        f"ica={args.ica_weight} (B{ica_block}) | trans_ctrl={args.add_translation_pairs}",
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

            # 1. Target-language SFT loss
            loss_val = 0.0
            for mb in range(0, bs, 2):
                part = compute_chunked_ce_loss(model, batch[mb : mb + 2], denom)
                part.backward()
                loss_val += float(part.detach().item())
            assert math.isfinite(loss_val), f"Non-finite SFT loss at step {step_idx + 1}"

            # 1b. Optional Fair Parallel-Translation SFT Control (same N prompt pairs)
            trans_loss_val = 0.0
            if args.add_translation_pairs and trans_sft_rows:
                t_start_i = (step_idx * 8) % len(trans_sft_rows)
                t_batch = [trans_sft_rows[(t_start_i + k) % len(trans_sft_rows)] for k in range(8)]
                t_denom = sum(sum(t != -100 for t in r["labels"][1:]) for r in t_batch)
                for mb in range(0, 8, 2):
                    part = args.trans_weight * compute_chunked_ce_loss(model, t_batch[mb : mb + 2], t_denom)
                    part.backward()
                    trans_loss_val += float(part.detach().item())

            # 1c. Optional Classic Experience Replay SFT Baseline (exact same 128 EN rows, 4/step)
            if args.en_replay_weight > 0.0 and replay_rows_math:
                half = max(1, args.anchor_batch // 2)
                m_ids = [(step_idx * half + k) % 64 for k in range(half)]
                i_ids = [(step_idx * half + k) % 64 for k in range(half)]
                r_batch = [replay_rows_math[j] for j in m_ids] + [replay_rows_inst[j] for j in i_ids]
                r_denom = sum(sum(t != -100 for t in r["labels"][1:]) for r in r_batch)
                for mb in range(0, len(r_batch), 2):
                    part = args.en_replay_weight * compute_chunked_ce_loss(model, r_batch[mb : mb + 2], r_denom)
                    part.backward()

            # 2. Module 3: Optional Interface-to-Core Alignment (ICA) at b_in
            ica_loss_val, ica_cos, ica_top1 = 0.0, 0.0, 0.0
            if args.ica_weight > 0.0 and ica_en_refs is not None:
                ica_bs = min(args.ica_batch, n_samples)
                ica_ids = [(step_idx * ica_bs + k) % n_samples for k in range(ica_bs)]
                sw_p_batch = [sel_sw_prompts[idx] for idx in ica_ids]
                en_v_batch = ica_en_refs[ica_ids]
                ica_l, ica_cos, ica_top1 = compute_ica_infonce_loss(
                    model,
                    tokenizer,
                    sw_p_batch,
                    en_v_batch,
                    target_block=ica_block,
                    temperature=args.ica_temp,
                    ica_mode=args.ica_mode,
                )
                (args.ica_weight * ica_l).backward()
                ica_loss_val = float(ica_l.detach().item())
                assert math.isfinite(ica_loss_val), f"Non-finite ICA loss at step {step_idx + 1}"

            # 3. Module 2: Stratified Micro-Batch Boundary Anchor (+ Primal-Dual Update)
            drifts_step: Dict[int, float] = {}
            if use_anchor:
                half = max(1, args.anchor_batch // 2)
                m_ids = [(step_idx * half + k) % len(anchor_rows_math) for k in range(half)]
                i_ids = [(step_idx * half + k) % len(anchor_rows_inst) for k in range(half)]
                a_rows = [anchor_rows_math[j] for j in m_ids] + [anchor_rows_inst[j] for j in i_ids]
                a_refs = [anchor_refs_math[j] for j in m_ids] + [anchor_refs_inst[j] for j in i_ids]
                drifts_step = compute_and_backward_anchor_microbatch(model, a_rows, a_refs, anchor_layers, lambdas)

                # Update EMA & Dual multipliers
                for li in anchor_layers:
                    d_v = drifts_step[li]
                    assert math.isfinite(d_v), f"Non-finite anchor drift at layer {li} step {step_idx + 1}"
                    if ema_drifts[li] is None:
                        ema_drifts[li] = d_v
                    else:
                        ema_drifts[li] = (1.0 - args.pd_ema) * ema_drifts[li] + args.pd_ema * d_v
                    if args.pd_anchor:
                        rel_err = (ema_drifts[li] - args.pd_eps) / max(args.pd_eps, 1e-8)
                        new_lam = lambdas[li] + args.pd_eta * rel_err
                        lambdas[li] = float(min(args.pd_lam_max, max(args.pd_lam_min, new_lam)))

            # 4. Optimizer Step
            lr = cosine_warmup_lr(step_idx, peak_lr, args.warmup_steps, args.total_steps)
            changed = 0
            if args.mode == "direct":
                with torch.no_grad():
                    grad_norm = float(
                        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0, error_if_nonfinite=True).item()
                    )
                    bc1 = 1.0 - (0.9 ** (step_idx + 1))
                    bc2 = 1.0 - (0.999 ** (step_idx + 1))
                    changed_t = torch.zeros((), device="cuda", dtype=torch.int64)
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
                            changed_t += (after != w[sl]).sum()
                            w[sl].copy_(after)
                            first[sl].copy_(m_t, non_blocking=False)
                            second[sl].copy_(v_t, non_blocking=False)
                        p.grad = None
                    changed = int(changed_t.item())
            else:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0, error_if_nonfinite=True).item()
                )
                for pg in opt.param_groups:
                    pg["lr"] = lr
                opt.step()
                opt.zero_grad(set_to_none=True)
                changed = trainable_numel if lr > 0 else 0

            rec = {
                "step": step_idx + 1,
                "arm": args.arm_name,
                "loss": round(loss_val, 5),
                "trans_loss": round(trans_loss_val, 5) if args.add_translation_pairs else None,
                "ica_loss": round(ica_loss_val, 5) if args.ica_weight > 0 else None,
                "ica_cos": round(ica_cos, 4) if args.ica_weight > 0 else None,
                "ica_top1": round(ica_top1, 4) if args.ica_weight > 0 else None,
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
            if (step_idx + 1) in (1, 2, 10, 25, 50) or (step_idx + 1) % 50 == 0 or (step_idx + 1) == steps_to_run:
                print(json.dumps(rec), flush=True)

    # Cleanup optimizer state
    cpu_states.clear()
    del opt
    torch.cuda.empty_cache()
    gc.collect()

    if not args.smoke and args.lang == "sw" and base_model_dir == BASE_MODEL_DIR and n_samples == 8000 and args.total_steps == 500:
        assert (n_in_tokens, n_sup_tokens) == (2324271, 1729678), f"Token mismatch: {(n_in_tokens, n_sup_tokens)}"

    final_changed_elements = 0
    frozen_audit_passed = True
    if args.mode == "direct":
        print("[GeoBA] Auditing bitwise invariance of ALL frozen tensors...", flush=True)
        model.cpu()
        pmap = dict(model.named_parameters())
        for sf in sorted(base_model_dir.glob("*.safetensors")):
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                for k in f.keys():
                    diff_cnt = int((pmap[k].detach() != f.get_tensor(k)).sum().item())
                    final_changed_elements += diff_cnt
                    if k not in named_trainable and diff_cnt != 0:
                        frozen_audit_passed = False
                        raise AssertionError(f"FROZEN TENSOR MODIFIED: {k} ({diff_cnt} elems)")
        print(f"[GeoBA] Bitwise frozen audit PASSED! Modified BF16 elems: {final_changed_elements:,}", flush=True)
        if not args.smoke:
            model.config.use_cache = True
            model.save_pretrained(str(out_dir), safe_serialization=True)
            for fname in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json"):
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
            final_changed_elements = trainable_numel
            print(f"[GeoBA] LoRA layer-mask audit PASSED! Saved -> {out_dir}", flush=True)

    weights_sha = {p.name: sha256_file(p) for p in sorted(out_dir.glob("*.safetensors"))}
    done_meta = {
        "arm_name": args.arm_name,
        "mode": args.mode,
        "smoke": args.smoke,
        "seed": args.seed,
        "n_samples": n_samples,
        "steps": steps_to_run,
        "trainable_blocks": trainable_blocks,
        "frozen_blocks": frozen_blocks,
        "anchor_layers": anchor_layers,
        "final_lambdas": {str(k): round(lambdas[k], 4) for k in anchor_layers},
        "final_ema_drifts": {str(k): round(ema_drifts[k], 5) for k in anchor_layers if ema_drifts[k] is not None},
        "trainable_params": trainable_numel,
        "final_changed_elements": final_changed_elements,
        "frozen_audit_passed": frozen_audit_passed,
        "input_tokens": n_in_tokens,
        "supervised_tokens": n_sup_tokens,
        "wall_seconds": round(time.monotonic() - t_start, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
        "weights_sha256": weights_sha,
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
    }
    (out_dir / "DONE.json").write_text(json.dumps(done_meta, indent=2, ensure_ascii=False))
    print(f"[GeoBA] DONE {args.arm_name} in {done_meta['wall_seconds']}s | final_lambdas={done_meta['final_lambdas']}", flush=True)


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

    # Module 1: Auto-core or manual override
    ap.add_argument("--auto-core-tau", type=float, default=None, help="e.g. 0.85 for automatic phase partition")
    ap.add_argument("--trainable-blocks", type=str, default="", help="Manual block spec when --auto-core-tau is unset")

    # Module 2: Boundary Primal-Dual Anchor
    ap.add_argument("--anchor-layers", type=str, default="", help="Override anchor layers; default uses auto-core (b_in, b_out)")
    ap.add_argument("--anchor-weight", type=float, default=0.0, help="Static lambda when --pd-anchor is False")
    ap.add_argument("--anchor-batch", type=int, default=4, help="Stratified EN micro-batch size (half math, half inst)")
    ap.add_argument("--anchor-source", choices=["space_v3", "generic_en"], default="space_v3")
    ap.add_argument("--anchor-n", type=int, default=128, help="Number of EN anchor rows")
    ap.add_argument("--pd-anchor", action="store_true", help="Enable Primal-Dual adaptive drift budget")
    ap.add_argument("--pd-eps", type=float, default=0.015, help="Target per-boundary relative squared L2 drift budget")
    ap.add_argument("--pd-eta", type=float, default=0.05, help="Dual step size")
    ap.add_argument("--pd-ema", type=float, default=0.15, help="EMA smoothing factor for boundary drift")
    ap.add_argument("--pd-lam-init", type=float, default=0.5)
    ap.add_argument("--pd-lam-min", type=float, default=0.05)
    ap.add_argument("--pd-lam-max", type=float, default=3.0)

    # Module 3: Interface-to-Core Alignment (ICA) & Translation Control
    ap.add_argument("--ica-weight", type=float, default=0.0, help="Weight gamma for b_in ICA loss")
    ap.add_argument("--ica-mode", choices=["infonce", "l2", "clean_l2"], default="infonce")
    ap.add_argument("--ica-block", type=int, default=None, help="Override ICA block; default uses auto-core b_in")
    ap.add_argument("--ica-batch", type=int, default=16)
    ap.add_argument("--ica-temp", type=float, default=0.1)
    ap.add_argument("--add-translation-pairs", action="store_true", help="Fair control: interleave EN<->SW prompt translation SFT")
    ap.add_argument("--trans-weight", type=float, default=0.5)
    ap.add_argument("--en-replay-weight", type=float, default=0.0, help="Classic Experience Replay SFT weight using exact same 128 EN rows")

    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
