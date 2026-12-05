#!/usr/bin/env python3
"""
Rev1203 Task C1 & C2: Null-Space V1 Forensic Audit (Zero modifications to step9c_train_nullspace.py).

C1: Subspace Energy Capture & Actual SW Gradient Removal Fraction
  - Loads actual projection bases from qwen3_4b_en_subspaces.pt and exact k_l per layer
    from s9_ns_o32_whitened_lora/run_config.json (identical to s9_ns_o32_whitened_fft).
  - For all 36 layers x 4 input groups (qkv_in, o_in, mlp_in, down_in), computes uncentered
    energy fraction ||X V_k||_F^2 / ||X||_F^2 across 5 prompt sets (128 samples each, all tokens):
      (1) SW train first 128 rows (exact training order)
      (2) EN anchor 128 rows (space-v3/rows.jsonl)
      (3) GSM8K test first 128 prompts
      (4) IFEval first 128 prompts
      (5) HumanEval+ first 128 prompts (code coverage check)
  - On 3 representative layers (front B4, core B19, back B31), runs an actual 16-sample SW SFT
    backward pass and computes actual gradient energy removed ||G V_k||_F^2 / ||G||_F^2 across
    all 7 linear projections.

C2: NS-FFT bf16 Precision Leakage & NS-LoRA LoRA-A Dtype Audit
  - Runs 3 exact NS-FFT V1 steps from Qwen3-4B base reusing step9c_train_nullspace functions.
  - Reports per step across all 252 projected matrices (and broken down by layer/proj):
      (a) Ideal fp32 leakage: ||dW_proj V_k||_F / ||dW_proj||_F
      (b) Actual bf16 write-back leakage: ||DeltaW_applied V_k||_F / ||DeltaW_applied||_F
      (c) Dropped update fraction: fraction of entries with dW_proj != 0 but DeltaW_applied == 0
  - Reports NS-LoRA V1 actual LoRA-A dtype (both PEFT runtime and saved safetensors) & peft.__version__.
  - Reports full composition audit of space-v3/rows.jsonl (source, capability, code-sample check).

Outputs:
  - results/rev1203_c1c2/c1c2_nullspace_audit.json
  - results/rev1203_c1c2/fig_c1c2_nullspace_audit.{png,pdf}
  - docs/C1C2_NULLSPACE_AUDIT_REPORT.md
"""
from __future__ import annotations

import gc
import json
import math
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import torch
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step9c_train_nullspace as s9c

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
NS_CACHE = s9c.DEFAULT_NS_CACHE
FFT_RUN_CFG = Path("/data1/lixiaoyang/checkpoints/icml27_step9/s9_ns_o32_whitened_fft/run_config.json")
LORA_RUN_CFG = Path("/data1/lixiaoyang/checkpoints/icml27_step9/s9_ns_o32_whitened_lora/run_config.json")
LORA_CKPT_DIR = Path("/data1/lixiaoyang/checkpoints/icml27_step9/s9_ns_o32_whitened_lora")

GSM8K_PQ = Path("/data1/lixiaoyang/datasets/benchmarks-20261031/gsm8k/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet")
IFEVAL_JSONL = Path("/data1/lixiaoyang/datasets/benchmarks-20261031/ifeval/966cd89545d6b6acfd7638bc708b98261ca58e84/ifeval_input_data.jsonl")
HE_JSONL = Path("/data0/users/lixiaoyang/Documents/Codex/2026-11-10/new-chat/work/benchmark-expansion-20261113/code-assets-v1/humaneval_plus_v2/test.jsonl")

OUT_DIR = PROJECT_ROOT / "results" / "rev1203_c1c2"
OUT_JSON = OUT_DIR / "c1c2_nullspace_audit.json"
OUT_MD = PROJECT_ROOT / "docs" / "C1C2_NULLSPACE_AUDIT_REPORT.md"

INPUT_GROUPS = ("qkv_in", "o_in", "mlp_in", "down_in")
REP_LAYERS = (4, 19, 31)  # Front, Core, Back


def format_chat_ids(tokenizer, prompts: List[str], max_len: int = 1024) -> List[List[int]]:
    ids_list = []
    for p in prompts:
        txt = tokenizer.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = tokenizer.encode(txt, add_special_tokens=False)[:max_len]
        if len(ids) >= 2:
            ids_list.append(ids)
    return ids_list


def audit_space_v3(tokenizer) -> dict:
    rows = [json.loads(l) for l in s9c.AUX_ANCHOR_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    cap_counts = dict(Counter(r.get("capability", "unknown") for r in rows))
    id_prefixes = dict(Counter(str(r.get("id", "")).split("-")[0] for r in rows))
    split_counts = dict(Counter(r.get("split", "unknown") for r in rows))

    code_re = re.compile(r"\b(def |import |class |python|javascript|c\+\+|java\b|sql\b|html|code|program|function|algorithm|script)\b", re.I)
    code_hits = []
    sample_previews = []
    for r in rows:
        txt = tokenizer.decode(r["input_ids"], skip_special_tokens=True)
        if len(sample_previews) < 4:
            sample_previews.append({"id": r["id"], "capability": r.get("capability"), "preview": txt[:160]})
        if code_re.search(txt):
            code_hits.append({"id": r["id"], "capability": r.get("capability"), "snippet": txt[:140]})

    return {
        "path": str(s9c.AUX_ANCHOR_JSONL),
        "n_rows": len(rows),
        "capability_distribution": cap_counts,
        "id_prefix_distribution": id_prefixes,
        "split_distribution": split_counts,
        "explicit_code_capability_count": cap_counts.get("code", 0),
        "keyword_code_like_hits_count": len(code_hits),
        "keyword_code_like_hits_sample": code_hits[:8],
        "sample_previews": sample_previews,
    }


@torch.no_grad()
def measure_input_subspace_capture(
    model,
    id_seqs: List[List[int]],
    V_map: Dict[Tuple[int, str], torch.Tensor],  # (layer, grp) -> (D, k_l) fp16 CPU
    batch_size: int = 4,
    pad_id: int = 0,
) -> Dict[str, List[float]]:
    """
    Computes exact uncentered energy fraction ||X V_k||_F^2 / ||X||_F^2 across ALL valid tokens
    in id_seqs for each (layer, group).
    """
    device = next(model.parameters()).device
    L = model.config.num_hidden_layers

    # Move V_map to GPU per layer on demand? Total size of all V_k across 36x4 is ~220 MB in fp16!
    # Keep on CPU and transfer per-layer inside hook or accumulate directly?
    # Actually 36 layers * (2560*3 + 9728) * ~120 * 2 bytes ≈ 150 MB -> fits easily on GPU!
    V_gpu = {k: v.to(device=device, dtype=torch.float32) for k, v in V_map.items()}
    proj_sq = {(b, g): 0.0 for b in range(L) for g in INPUT_GROUPS}
    tot_sq = {(b, g): 0.0 for b in range(L) for g in INPUT_GROUPS}
    cur_mask_holder = [None]

    def make_pre_hook(b: int, grp: str):
        V = V_gpu[(b, grp)]
        def _hook(_mod, inp):
            x = inp[0]  # (B, T, D)
            m = cur_mask_holder[0]  # (B, T) bool
            xf = x[m].float()  # (N_tok, D)
            if xf.numel() == 0:
                return
            tot_sq[(b, grp)] += float(xf.square().sum().item())
            coeff = xf @ V  # (N_tok, k_l)
            proj_sq[(b, grp)] += float(coeff.square().sum().item())
        return _hook

    handles = []
    for b in range(L):
        blk = model.model.layers[b]
        handles.append(blk.self_attn.q_proj.register_forward_pre_hook(make_pre_hook(b, "qkv_in")))
        handles.append(blk.self_attn.o_proj.register_forward_pre_hook(make_pre_hook(b, "o_in")))
        handles.append(blk.mlp.gate_proj.register_forward_pre_hook(make_pre_hook(b, "mlp_in")))
        handles.append(blk.mlp.down_proj.register_forward_pre_hook(make_pre_hook(b, "down_in")))

    try:
        for s in range(0, len(id_seqs), batch_size):
            batch = id_seqs[s : s + batch_size]
            max_l = max(len(r) for r in batch)
            tokens = torch.full((len(batch), max_l), pad_id, dtype=torch.long, device=device)
            attn = torch.zeros((len(batch), max_l), dtype=torch.long, device=device)
            for i, ids in enumerate(batch):
                tokens[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                attn[i, : len(ids)] = 1
            cur_mask_holder[0] = attn.bool()
            model.model(input_ids=tokens, attention_mask=attn, use_cache=False)
            del tokens, attn
    finally:
        for h in handles:
            h.remove()
        del V_gpu
        torch.cuda.empty_cache()

    out = {g: [] for g in INPUT_GROUPS}
    for g in INPUT_GROUPS:
        for b in range(L):
            frac = proj_sq[(b, g)] / max(tot_sq[(b, g)], 1e-12)
            out[g].append(round(float(frac), 6))
    return out


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fft_cfg = json.loads(FFT_RUN_CFG.read_text(encoding="utf-8"))
    lora_cfg = json.loads(LORA_RUN_CFG.read_text(encoding="utf-8"))
    per_layer_meta = fft_cfg["ns_meta"]["per_layer"]
    assert per_layer_meta == lora_cfg["ns_meta"]["per_layer"], "FFT and LoRA k_l schedules differ!"
    k_by_layer = {int(x["layer"]): int(x["k_l"]) for x in per_layer_meta}

    print(f"[C1C2] Loading NS cache {NS_CACHE} ...")
    cache = torch.load(NS_CACHE, map_location="cpu", weights_only=False)
    L = int(cache["n_layers"])

    # Build exact V_k map matching NS-LoRA V1 / NS-FFT V1
    V_map: Dict[Tuple[int, str], torch.Tensor] = {}
    projectors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
    for b in range(L):
        k_l = k_by_layer[b]
        for grp in INPUT_GROUPS:
            V = cache["bases"][(b, grp)][:, :k_l].contiguous()  # (D, k_l) fp16
            V_map[(b, grp)] = V
            projectors[(b, grp)] = (V, torch.ones((k_l,), dtype=torch.float32))

    tokenizer = AutoTokenizer.from_pretrained(str(s9c.BASE_MODEL_DIR), local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)

    # Audit space-v3/rows.jsonl
    space_v3_audit = audit_space_v3(tokenizer)
    print(f"[C1C2] space-v3 audit: {space_v3_audit['capability_distribution']}, code_hits={space_v3_audit['keyword_code_like_hits_count']}")

    # Prepare the 5 prompt sets (128 samples each) for C1
    order_full = json.loads(s9c.ORDER_JSON.read_text(encoding="utf-8"))
    ds_sw = load_from_disk(str(s9c.TOKENIZED_DATA_DIR))
    sw_rows_128 = [ds_sw[i] for i in order_full[:128]]
    sw_ids_128 = [list(r["input_ids"]) for r in sw_rows_128]

    en_anchor_rows = [json.loads(l) for l in s9c.AUX_ANCHOR_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    en_anchor_ids_128 = [list(r["input_ids"]) for r in en_anchor_rows[:128]]

    gsm_rows = pq.read_table(GSM8K_PQ).to_pylist()[:128]
    gsm_ids_128 = format_chat_ids(tokenizer, [str(r["question"]).strip() for r in gsm_rows])

    ifeval_rows = [json.loads(l) for l in IFEVAL_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()][:128]
    ifeval_ids_128 = format_chat_ids(tokenizer, [str(r["prompt"]).strip() for r in ifeval_rows])

    he_rows = [json.loads(l) for l in HE_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()][:128]
    he_ids_128 = format_chat_ids(tokenizer, [str(r["source"]) for r in he_rows])

    prompt_sets = {
        "sw_train_128": sw_ids_128,
        "en_anchor_128": en_anchor_ids_128,
        "gsm8k_128": gsm_ids_128,
        "ifeval_128": ifeval_ids_128,
        "humaneval_plus_128": he_ids_128,
    }

    print("[C1C2] Loading Qwen3-4B base model in bf16 ...")
    model = AutoModelForCausalLM.from_pretrained(
        str(s9c.BASE_MODEL_DIR), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).cuda()
    model.eval()

    # ------------------------------------------------------------------
    # C1 Part A: Input subspace energy capture across 5 prompt sets
    # ------------------------------------------------------------------
    c1_input_capture: Dict[str, Dict[str, List[float]]] = {}
    c1_summary: Dict[str, dict] = {}
    for sname, seqs in prompt_sets.items():
        ts = time.time()
        cap = measure_input_subspace_capture(model, seqs, V_map, batch_size=4, pad_id=pad_id)
        c1_input_capture[sname] = cap
        # Summarize all-36, core B12-23, core B14-23, and outer
        mean_all = {g: round(float(np.mean(cap[g])), 4) for g in INPUT_GROUPS}
        mean_b12_23 = {g: round(float(np.mean(cap[g][12:24])), 4) for g in INPUT_GROUPS}
        mean_b14_23 = {g: round(float(np.mean(cap[g][14:24])), 4) for g in INPUT_GROUPS}
        mean_outer = {g: round(float(np.mean(cap[g][:12] + cap[g][24:])), 4) for g in INPUT_GROUPS}
        c1_summary[sname] = {
            "n_samples": len(seqs),
            "mean_tokens": round(float(np.mean([len(x) for x in seqs])), 1),
            "all36_mean": mean_all,
            "core_b12_23_mean": mean_b12_23,
            "core_b14_23_mean": mean_b14_23,
            "outer_mean": mean_outer,
            "core_b12_23_4grp_avg": round(float(np.mean(list(mean_b12_23.values()))), 4),
            "all36_4grp_avg": round(float(np.mean(list(mean_all.values()))), 4),
        }
        print(
            f"  [C1:{sname:18s}] {time.time()-ts:.1f}s | core(B12-23) qkv={mean_b12_23['qkv_in']:.3f} "
            f"o={mean_b12_23['o_in']:.3f} mlp={mean_b12_23['mlp_in']:.3f} down={mean_b12_23['down_in']:.3f} "
            f"(avg={c1_summary[sname]['core_b12_23_4grp_avg']:.3f})"
        )

    # ------------------------------------------------------------------
    # C1 Part B: Actual SW gradient removed fraction ||G V_k||_F^2 / ||G||_F^2 on B4, B19, B31
    # AND C2: 3 exact NS-FFT V1 steps measuring ideal vs bf16 actual leakage & dropped ratio
    # ------------------------------------------------------------------
    print("[C1/C2] Running 3 exact NS-FFT V1 training steps (measuring B4/B19/B31 grad removal + bf16 leakage) ...")
    model.requires_grad_(False)
    trainable_params: List[torch.nn.Parameter] = []
    param_meta: Dict[int, Tuple[int, str, str]] = {}  # id(p) -> (layer, proj, grp)
    for name, param in model.named_parameters():
        m = s9c.DIRECT_PROJ_RE.fullmatch(name)
        if m and m.group(3) in s9c.TARGET_PROJS:
            param.requires_grad_(True)
            trainable_params.append(param)
            b = int(m.group(1))
            proj = m.group(3)
            param_meta[id(param)] = (b, proj, s9c.PROJ_TO_INPUT[proj])

    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    peak_lr = float(fft_cfg.get("lr", 5e-5))
    wd = 0.01
    warmup_steps = 25
    total_steps = 500
    bs = 16
    cpu_states: Dict[int, List[torch.Tensor]] = {}

    c1_grad_removal = {}
    c2_steps = []

    for step_idx in range(3):
        batch = [ds_sw[i] for i in order_full[step_idx * bs : (step_idx + 1) * bs]]
        denom = sum(sum(t != -100 for t in row["labels"][1:]) for row in batch)
        loss_val = 0.0
        for mb in range(0, bs, 2):
            part = s9c.compute_chunked_ce_loss(model, batch[mb : mb + 2], denom, pad_id)
            part.backward()
            loss_val += float(part.detach().item())

        # On step 0, measure C1 actual SW gradient projection removal on REP_LAYERS (B4, B19, B31)
        if step_idx == 0:
            with torch.no_grad():
                for p in trainable_params:
                    b, proj, grp = param_meta[id(p)]
                    if b not in REP_LAYERS:
                        continue
                    G = p.grad.float()
                    V = V_map[(b, grp)].to(device=G.device, dtype=torch.float32)
                    g_tot_sq = float(G.square().sum().item())
                    g_proj_sq = float((G @ V).square().sum().item())
                    frac = g_proj_sq / max(g_tot_sq, 1e-24)
                    c1_grad_removal.setdefault(f"B{b}", {})[proj] = {
                        "k_l": k_by_layer[b],
                        "input_group": grp,
                        "grad_removed_energy_frac": round(frac, 6),
                        "grad_removed_norm_ratio": round(math.sqrt(max(frac, 0.0)), 6),
                    }
            print("  [C1 Grad Removal @ step 1]:")
            for b in REP_LAYERS:
                row_s = " ".join(f"{p[:-5]}={c1_grad_removal[f'B{b}'][p]['grad_removed_energy_frac']:.3f}" for p in s9c.TARGET_PROJS)
                print(f"    B{b:2d} (k={k_by_layer[b]:3d}): {row_s}")

        # Exact Step 9C NS-FFT AdamW + bf16 projection step + C2 leakage measurement
        lr = s9c.cosine_warmup_lr(step_idx, peak_lr, warmup_steps, total_steps)
        step_ideal = []
        step_actual = []
        step_dropped = []
        step_nonzero_applied_frac = []
        per_proj_ideal: Dict[str, List[float]] = {p: [] for p in s9c.TARGET_PROJS}
        per_proj_actual: Dict[str, List[float]] = {p: [] for p in s9c.TARGET_PROJS}
        per_proj_dropped: Dict[str, List[float]] = {p: [] for p in s9c.TARGET_PROJS}
        rep_layer_details = {}

        with torch.no_grad():
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0, error_if_nonfinite=True).item())
            bc1 = 1.0 - (0.9 ** (step_idx + 1))
            bc2 = 1.0 - (0.999 ** (step_idx + 1))

            for k_idx, p in enumerate(trainable_params):
                b, proj, grp = param_meta[id(p)]
                w_before_bf16 = p.data.clone()
                w_prev = w_before_bf16.float()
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

                # Exact step9c projection + C2 leakage audit
                V_cpu, w_cpu = projectors[(b, grp)]
                dW = p.data.float() - w_prev
                dW_proj = s9c.project_rows_right(dW, V_cpu, w_cpu)
                w_after_bf16 = (w_prev + dW_proj).bfloat16()
                p.data.copy_(w_after_bf16)

                dW_applied = w_after_bf16.float() - w_prev
                V = V_cpu.to(device=dW_proj.device, dtype=torch.float32)

                n_proj = float(dW_proj.norm().item())
                n_proj_leak = float((dW_proj @ V).norm().item())
                ideal_leak = n_proj_leak / max(n_proj, 1e-24) if n_proj > 0 else 0.0

                n_app = float(dW_applied.norm().item())
                n_app_leak = float((dW_applied @ V).norm().item())
                actual_leak = n_app_leak / max(n_app, 1e-24) if n_app > 0 else 0.0

                nz_proj = dW_proj.ne(0)
                n_nz_proj = int(nz_proj.sum().item())
                n_dropped = int((nz_proj & dW_applied.eq(0)).sum().item())
                dropped_frac = n_dropped / max(n_nz_proj, 1)
                applied_nz_frac = float(dW_applied.ne(0).float().mean().item())

                step_ideal.append(ideal_leak)
                step_actual.append(actual_leak)
                step_dropped.append(dropped_frac)
                step_nonzero_applied_frac.append(applied_nz_frac)
                per_proj_ideal[proj].append(ideal_leak)
                per_proj_actual[proj].append(actual_leak)
                per_proj_dropped[proj].append(dropped_frac)

                if b in REP_LAYERS:
                    rep_layer_details.setdefault(f"B{b}", {})[proj] = {
                        "ideal_leak": round(ideal_leak, 6),
                        "actual_bf16_leak": round(actual_leak, 6),
                        "dropped_update_frac": round(dropped_frac, 6),
                        "dW_proj_norm": round(n_proj, 6),
                        "dW_applied_norm": round(n_app, 6),
                    }
                del w_before_bf16, w_prev, dW, dW_proj, w_after_bf16, dW_applied, V

        rec = {
            "step": step_idx + 1,
            "lr": lr,
            "loss": round(loss_val, 5),
            "grad_norm": round(grad_norm, 4),
            "n_matrices": len(step_ideal),
            "ideal_leak_mean": round(float(np.mean(step_ideal)), 6),
            "ideal_leak_max": round(float(np.max(step_ideal)), 6),
            "actual_bf16_leak_mean": round(float(np.mean(step_actual)), 6),
            "actual_bf16_leak_median": round(float(np.median(step_actual)), 6),
            "actual_bf16_leak_max": round(float(np.max(step_actual)), 6),
            "dropped_update_frac_mean": round(float(np.mean(step_dropped)), 6),
            "dropped_update_frac_median": round(float(np.median(step_dropped)), 6),
            "dropped_update_frac_max": round(float(np.max(step_dropped)), 6),
            "applied_nonzero_elem_frac_mean": round(float(np.mean(step_nonzero_applied_frac)), 6),
            "by_proj": {
                p: {
                    "ideal_leak_mean": round(float(np.mean(per_proj_ideal[p])), 6),
                    "actual_bf16_leak_mean": round(float(np.mean(per_proj_actual[p])), 6),
                    "dropped_update_frac_mean": round(float(np.mean(per_proj_dropped[p])), 6),
                }
                for p in s9c.TARGET_PROJS
            },
            "rep_layers": rep_layer_details,
        }
        c2_steps.append(rec)
        print(
            f"  [C2 step {step_idx+1}] lr={lr:.2e} | ideal_leak={rec['ideal_leak_mean']:.6f} | "
            f"actual_bf16_leak={rec['actual_bf16_leak_mean']:.4f} (max={rec['actual_bf16_leak_max']:.4f}) | "
            f"dropped_frac={rec['dropped_update_frac_mean']:.4f}"
        )

    del model, cpu_states
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # C2 Part B: NS-LoRA V1 actual LoRA-A dtype & PEFT version
    # ------------------------------------------------------------------
    import peft
    from safetensors import safe_open

    peft_ver = peft.__version__
    saved_a_dtypes = Counter()
    saved_b_dtypes = Counter()
    adapter_sf = LORA_CKPT_DIR / "adapter_model.safetensors"
    if adapter_sf.exists():
        with safe_open(str(adapter_sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                if "lora_A" in k:
                    saved_a_dtypes[str(t.dtype)] += 1
                elif "lora_B" in k:
                    saved_b_dtypes[str(t.dtype)] += 1

    # Also instantiate PEFT LoraConfig on bf16 base (exact step9c code) to confirm runtime training dtype
    base_tmp = AutoModelForCausalLM.from_pretrained(
        str(s9c.BASE_MODEL_DIR), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    )
    lcfg = peft.LoraConfig(
        r=64, lora_alpha=128, lora_dropout=0.05,
        target_modules=list(s9c.TARGET_PROJS),
        layers_to_transform=list(range(L)),
        bias="none", task_type="CAUSAL_LM",
    )
    peft_m = peft.get_peft_model(base_tmp, lcfg)
    runtime_a_dtypes = Counter()
    runtime_b_dtypes = Counter()
    for name, p in peft_m.named_parameters():
        if p.requires_grad:
            if "lora_A" in name:
                runtime_a_dtypes[str(p.dtype)] += 1
            elif "lora_B" in name:
                runtime_b_dtypes[str(p.dtype)] += 1
    del peft_m, base_tmp
    gc.collect()

    lora_dtype_audit = {
        "peft_version": peft_ver,
        "runtime_train_lora_A_dtypes": dict(runtime_a_dtypes),
        "runtime_train_lora_B_dtypes": dict(runtime_b_dtypes),
        "saved_ckpt_lora_A_dtypes": dict(saved_a_dtypes),
        "saved_ckpt_lora_B_dtypes": dict(saved_b_dtypes),
        "saved_ckpt_path": str(adapter_sf),
    }
    print(f"[C2 LoRA dtype] peft={peft_ver}, runtime_A={dict(runtime_a_dtypes)}, saved_A={dict(saved_a_dtypes)}")

    # ------------------------------------------------------------------
    # Save JSON
    # ------------------------------------------------------------------
    payload = {
        "task_id": "C1C2-ns-audit",
        "protocol_version": "v2",
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
        "elapsed_sec": round(time.time() - t0, 1),
        "ns_cache": str(NS_CACHE),
        "k_l_per_layer": k_by_layer,
        "space_v3_audit": space_v3_audit,
        "c1_input_subspace_capture": {
            "summary": c1_summary,
            "per_layer": c1_input_capture,
        },
        "c1_actual_sw_grad_removal_step1": c1_grad_removal,
        "c2_ns_fft_bf16_leakage": c2_steps,
        "c2_ns_lora_dtype_audit": lora_dtype_audit,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # ------------------------------------------------------------------
    # Plot C1/C2 Figure (2x3)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(16.0, 8.6), dpi=220)
    layers = np.arange(L)
    set_styles = [
        ("en_anchor_128", "EN Anchor (space-v3, 128)", "#1d4ed8", "-"),
        ("sw_train_128", "SW Train (first 128)", "#dc2626", "-"),
        ("gsm8k_128", "GSM8K (128)", "#059669", "--"),
        ("ifeval_128", "IFEval (128)", "#d97706", "--"),
        ("humaneval_plus_128", "HumanEval+ Code (128)", "#7c3aed", "-."),
    ]
    for gi, grp in enumerate(INPUT_GROUPS):
        ax = axes[gi // 2, gi % 2]
        ax.axvspan(12, 23, color="#fef3c7", alpha=0.55, label="Core B12-23" if gi == 0 else None)
        for skey, slbl, clr, ls in set_styles:
            ax.plot(layers, c1_input_capture[skey][grp], color=clr, ls=ls, lw=1.7, label=slbl if gi == 0 else None)
        ax.axhline(0.90, color="#64748b", ls=":", lw=1.0)
        ax.set_title(f"C1: Uncentered Energy in Protected $V_{{k_\\ell}}$ ({grp})", fontsize=10, fontweight="bold")
        ax.set_ylabel("$\\|X V_{k_\\ell}\\|_F^2 / \\|X\\|_F^2$")
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.25)
        if gi >= 2:
            ax.set_xlabel("Transformer Block (0..35)")
    axes[0, 0].legend(fontsize=7.3, loc="lower right")

    # Panel (0,2): C1 Actual SW gradient removal fraction on B4, B19, B31
    ax_g = axes[0, 2]
    projs_short = [p[:-5] for p in s9c.TARGET_PROJS]
    x = np.arange(len(projs_short))
    w = 0.25
    for idx_b, (b, clr) in enumerate([(4, "#2563eb"), (19, "#dc2626"), (31, "#059669")]):
        vals = [c1_grad_removal[f"B{b}"][p]["grad_removed_energy_frac"] for p in s9c.TARGET_PROJS]
        ax_g.bar(x + (idx_b - 1) * w, vals, w, color=clr, alpha=0.88, label=f"B{b} (k={k_by_layer[b]})")
    ax_g.axhline(0.90, color="#64748b", ls=":", lw=1.0)
    ax_g.set_xticks(x)
    ax_g.set_xticklabels(projs_short, fontsize=8.5)
    ax_g.set_ylim(0, 1.08)
    ax_g.set_title("C1: Actual SW Grad Removed $\\|G V\\|_F^2/\\|G\\|_F^2$", fontsize=10, fontweight="bold")
    ax_g.set_ylabel("Removed Gradient Energy Fraction")
    ax_g.legend(fontsize=8)
    ax_g.grid(axis="y", alpha=0.25)

    # Panel (1,2): C2 NS-FFT bf16 leakage & dropped fraction across steps 1-3
    ax_c2 = axes[1, 2]
    st_x = np.array([1, 2, 3])
    ax_c2.bar(st_x - 0.22, [r["actual_bf16_leak_mean"] for r in c2_steps], 0.22, color="#dc2626", label="Actual bf16 Leakage")
    ax_c2.bar(st_x, [r["dropped_update_frac_mean"] for r in c2_steps], 0.22, color="#d97706", label="Dropped Update Frac")
    ax_c2.bar(st_x + 0.22, [r["ideal_leak_mean"] for r in c2_steps], 0.22, color="#059669", label="Ideal fp32 Leakage")
    for s_i, r in enumerate(c2_steps, 1):
        ax_c2.text(s_i - 0.22, r["actual_bf16_leak_mean"] + 0.02, f"{r['actual_bf16_leak_mean']:.2f}", ha="center", fontsize=8)
        ax_c2.text(s_i, r["dropped_update_frac_mean"] + 0.02, f"{r['dropped_update_frac_mean']:.2f}", ha="center", fontsize=8)
    ax_c2.set_xticks(st_x)
    ax_c2.set_xticklabels([f"Step {i}\n(lr={r['lr']:.1e})" for i, r in enumerate(c2_steps, 1)], fontsize=8)
    ax_c2.set_ylim(0, 1.12)
    ax_c2.set_title("C2: NS-FFT V1 bf16 Leakage & Update Underflow", fontsize=10, fontweight="bold")
    ax_c2.set_ylabel("Ratio (252-matrix mean)")
    ax_c2.legend(fontsize=7.8, loc="upper right")
    ax_c2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig_c1c2_nullspace_audit.png", bbox_inches="tight", dpi=220)
    fig.savefig(OUT_DIR / "fig_c1c2_nullspace_audit.pdf", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Write factual report (numbers & facts only)
    # ------------------------------------------------------------------
    md = [
        "# C1 / C2 报告：零空间 V1（NS-LoRA / NS-FFT）投影删除比例与 bf16 精度泄漏审计",
        "",
        f"- **日期**：{payload['date']}",
        f"- **投影基与配置**：`{NS_CACHE}`、`{FFT_RUN_CFG}`、`{LORA_RUN_CFG}`（`k_min=32, k_max=192`，B12–23 区间 `k_l ∈ [{min(k_by_layer[b] for b in range(12,24))}, {max(k_by_layer[b] for b in range(12,24))}]`）",
        f"- **脚本**：`scripts/rev1203_c1c2_nullspace_audit.py`（未修改 `scripts/step9c_train_nullspace.py`，直接 import 其函数）",
        f"- **输出文件**：`results/rev1203_c1c2/c1c2_nullspace_audit.json`、`results/rev1203_c1c2/fig_c1c2_nullspace_audit.png`",
        f"- **与 EVAL_RULES.md 的偏差**：无（本项为表示与梯度/数值精度审计，不涉及评测协议变更）。",
        "",
        "## 1. `space-v3/rows.jsonl` 组成核实",
        f"- 总样本数：**{space_v3_audit['n_rows']}**；`capability` 分布：**`{space_v3_audit['capability_distribution']}`**；ID 前缀：**`{space_v3_audit['id_prefix_distribution']}`**。",
        f"- 显式代码类标签（`code`）：**{space_v3_audit['explicit_code_capability_count']} 条**；全文代码关键词正则命中：{space_v3_audit['keyword_code_like_hits_count']} 条。",
        "",
        "## 2. C1：输入落在被保护子空间 $V_{k_\\ell}$ 内的能量比例 $\\|X V_{k_\\ell}\\|_F^2 / \\|X\\|_F^2$（不去均值）",
        "",
        "### 2.1 核心区段（B12–23）均值与全 36 层均值",
        "",
        "| 样本集（128 条） | 平均 token | Core(B12–23) `qkv_in` | `o_in` | `mlp_in` | `down_in` | **Core 4 组均值** | 全 36 层 4 组均值 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for skey, slbl in [
        ("en_anchor_128", "EN Anchor (`space-v3`)"),
        ("sw_train_128", "SW Train (前 128 条)"),
        ("gsm8k_128", "GSM8K (前 128 题)"),
        ("ifeval_128", "IFEval (前 128 题)"),
        ("humaneval_plus_128", "HumanEval+ 代码 (前 128 题)"),
    ]:
        s = c1_summary[skey]
        c = s["core_b12_23_mean"]
        md.append(
            f"| {slbl} | {s['mean_tokens']:.1f} | {c['qkv_in']:.4f} | {c['o_in']:.4f} | "
            f"{c['mlp_in']:.4f} | {c['down_in']:.4f} | **{s['core_b12_23_4grp_avg']:.4f}** | {s['all36_4grp_avg']:.4f} |"
        )

    md.extend([
        "",
        "### 2.2 代表层（前段 B4、核心 B19、后段 B31）实际 SW 梯度被投影删掉的能量比例 $\\|G V_{k_\\ell}\\|_F^2 / \\|G\\|_F^2$",
        "",
        "| 层 (`k_l`) | `q_proj` | `k_proj` | `v_proj` | `o_proj` | `gate_proj` | `up_proj` | `down_proj` | **7 投影均值** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for b in REP_LAYERS:
        vals = [c1_grad_removal[f"B{b}"][p]["grad_removed_energy_frac"] for p in s9c.TARGET_PROJS]
        md.append(
            f"| B{b} (`k={k_by_layer[b]}`) | "
            + " | ".join(f"{v:.4f}" for v in vals)
            + f" | **{float(np.mean(vals)):.4f}** |"
        )

    md.extend([
        "",
        "## 3. C2：NS-FFT V1 路径 bf16 精度泄漏与更新舍弃比例（252 个被投影矩阵均值）",
        "",
        "| Step | lr | 理想 fp32 泄漏均值 (max) | **实际 bf16 泄漏均值 (median / max)** | **被 bf16 舍弃为 0 的更新比例均值 (median / max)** | 实际非零改动元素占比 |",
        "|---:|---:|---:|---:|---:|---:|",
    ])
    for r in c2_steps:
        md.append(
            f"| {r['step']} | `{r['lr']:.2e}` | `{r['ideal_leak_mean']:.6f}` (`{r['ideal_leak_max']:.6f}`) | "
            f"**`{r['actual_bf16_leak_mean']:.4f}`** (`{r['actual_bf16_leak_median']:.4f}` / `{r['actual_bf16_leak_max']:.4f}`) | "
            f"**`{r['dropped_update_frac_mean']:.4f}`** (`{r['dropped_update_frac_median']:.4f}` / `{r['dropped_update_frac_max']:.4f}`) | "
            f"`{r['applied_nonzero_elem_frac_mean']:.4f}` |"
        )

    md.extend([
        "",
        "### Step 3 分投影类型 bf16 泄漏与舍弃比例（36 层均值）",
        "",
        "| 投影 | 理想 fp32 泄漏 | 实际 bf16 泄漏 | 被 bf16 舍弃比例 |",
        "|---|---:|---:|---:|",
    ])
    for p in s9c.TARGET_PROJS:
        bp = c2_steps[-1]["by_proj"][p]
        md.append(f"| `{p}` | `{bp['ideal_leak_mean']:.6f}` | `{bp['actual_bf16_leak_mean']:.4f}` | `{bp['dropped_update_frac_mean']:.4f}` |")

    md.extend([
        "",
        "## 4. NS-LoRA V1 中 LoRA-A 参数 dtype 与 PEFT 版本",
        f"- `peft.__version__`：**`{lora_dtype_audit['peft_version']}`**",
        f"- 训练运行时 LoRA-A dtype：**`{lora_dtype_audit['runtime_train_lora_A_dtypes']}`**，LoRA-B dtype：**`{lora_dtype_audit['runtime_train_lora_B_dtypes']}`**",
        f"- 已保存 checkpoint (`adapter_model.safetensors`) LoRA-A dtype：**`{lora_dtype_audit['saved_ckpt_lora_A_dtypes']}`**，LoRA-B dtype：**`{lora_dtype_audit['saved_ckpt_lora_B_dtypes']}`**",
    ])

    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[C1C2] ALL DONE in {time.time() - t0:.1f}s -> {OUT_JSON} and {OUT_MD}")


if __name__ == "__main__":
    main()
