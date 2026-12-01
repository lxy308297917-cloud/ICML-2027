#!/usr/bin/env python3
"""
Step 9C-1: Fast (~35s) Extraction & Caching of 36-Layer English Token-Level Input
Subspaces (qkv_in, o_in, mlp_in, down_in) + Exit Top-32 Semantic Subspace + O_32(l) Curve.

Uses ONLY the exact same 128 EN rows (space_v3/rows.jsonl) as all existing baselines.
Saves cache to /data1/lixiaoyang/checkpoints/icml27_step9_cache/qwen3_4b_en_subspaces.pt.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
DEFAULT_MODEL = "/data0/users/lixiaoyang/models/Qwen3-4B"
AUX_ANCHOR_JSONL = Path("/data0/users/lixiaoyang/reproductions/s3_task_sensitive_keep_v1/assets/space-v3/rows.jsonl")
STEP9_RESULTS_JSON = PROJECT_ROOT / "reports" / "step9_spectral_audit" / "results.json"
DEFAULT_OUT = Path("/data1/lixiaoyang/checkpoints/icml27_step9_cache/qwen3_4b_en_subspaces.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--model-tag", default="Qwen3-4B")
    ap.add_argument("--lang", default="sw")
    ap.add_argument("--rank", type=int, default=256)
    ap.add_argument("--max-down-tokens", type=int, default=4096)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    t0 = time.monotonic()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load O_32(l) curve from locked Step 9 results
    s9 = json.loads(STEP9_RESULTS_JSON.read_text(encoding="utf-8"))
    o32_curve = s9[args.model_tag]["probe_details"][args.lang]["o32_curve"]

    # Load exact 128 EN space_v3 rows
    rows = [json.loads(l) for l in AUX_ANCHOR_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[ExtractNS] Loaded {len(rows)} EN anchor rows, O32 len={len(o32_curve)} (min={min(o32_curve):.4f}, max={max(o32_curve):.4f})", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).cuda()
    model.eval()
    L = model.config.num_hidden_layers
    assert len(o32_curve) == L

    # Accumulators:
    # - qkv_in (2560), o_in (4096), mlp_in (2560): exact float32 X^T X on GPU -> ultra-fast eigh
    # - down_in (9728): reservoir / evenly-strided token matrix (<= 4096 tokens) -> fast Gram eigh
    # - exit_ans (2560): answer-slot hidden states at B_{L-1} -> Top-32 centered output basis U_exit_32
    cov_acc: Dict[tuple, torch.Tensor] = {}
    tok_counts: Dict[tuple, int] = {}
    down_samples: Dict[int, List[torch.Tensor]] = {b: [] for b in range(L)}
    exit_ans_list: List[torch.Tensor] = []

    cur_ans_pos = {"pos": None}
    hooks = []

    for b in range(L):
        blk = model.model.layers[b]
        for pname, mod in [
            ("qkv_in", blk.self_attn.q_proj),
            ("o_in", blk.self_attn.o_proj),
            ("mlp_in", blk.mlp.gate_proj),
        ]:
            key = (b, pname)
            def _make_cov_hook(k_key):
                def _hook(_m, inp):
                    x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    if k_key not in cov_acc:
                        D = x.shape[-1]
                        cov_acc[k_key] = torch.zeros((D, D), dtype=torch.float32, device="cpu")
                        tok_counts[k_key] = 0
                    # Compute X^T X on GPU, accumulate on CPU to keep VRAM tiny
                    xx = (x.T @ x).cpu()
                    cov_acc[k_key].add_(xx)
                    tok_counts[k_key] += int(x.shape[0])
                return _hook
            hooks.append(mod.register_forward_pre_hook(_make_cov_hook(key)))

        # down_in: subsample ~32 tokens per sequence across 128 seqs -> ~4096 tokens!
        def _make_down_hook(layer_idx):
            def _hook(_m, inp):
                x = inp[0].detach().reshape(-1, inp[0].shape[-1])  # (T, 9728) bf16
                T = x.shape[0]
                take = min(T, 32)
                idx = torch.linspace(0, T - 1, steps=take, device=x.device).long()
                down_samples[layer_idx].append(x[idx].cpu())
            return _hook
        hooks.append(blk.mlp.down_proj.register_forward_pre_hook(_make_down_hook(b)))

    # Exit layer B_{L-1} output hook for Top-32 centered EN semantic subspace
    def _exit_hook(_m, _inp, out):
        t = out[0] if isinstance(out, tuple) else out  # (1, T, D)
        pos = cur_ans_pos["pos"]
        exit_ans_list.append(t[0, pos, :].detach().float().cpu())
    hooks.append(model.model.layers[L - 1].register_forward_hook(_exit_hook))

    print(f"[ExtractNS] Running 128 EN forward passes across {L} layers...", flush=True)
    with torch.no_grad():
        for i, row in enumerate(rows):
            ids = torch.tensor([row["input_ids"]], device="cuda", dtype=torch.long)
            cur_ans_pos["pos"] = [row["positions"][s] for s in row["answer_prediction_slots"]]
            _ = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
            if (i + 1) % 32 == 0:
                print(f"  processed {i + 1}/{len(rows)} rows ({time.monotonic() - t0:.1f}s)", flush=True)

    for h in hooks:
        h.remove()
    del model
    torch.cuda.empty_cache()

    r = args.rank
    bases = {}
    svals = {}
    print(f"[ExtractNS] Computing top-{r} orthonormal input bases on GPU (float32)...", flush=True)
    for b in range(L):
        for pname in ("qkv_in", "o_in", "mlp_in"):
            C = (cov_acc[(b, pname)] / max(tok_counts[(b, pname)], 1)).cuda()
            evals, evecs = torch.linalg.eigh(C)
            evals = torch.clamp(evals.flip(0)[:r], min=0.0)
            V = evecs.flip(1)[:, :r]  # (D, r)
            bases[(b, pname)] = V.half().cpu()
            svals[(b, pname)] = torch.sqrt(evals).float().cpu()
            del C, evals, evecs, V

        # down_in via fast GPU Gram eigendecomposition on ~4096 tokens
        X_d = torch.cat(down_samples[b], dim=0)[: args.max_down_tokens].float().cuda()  # (M, 9728)
        M = X_d.shape[0]
        G = (X_d @ X_d.T) / float(M)  # (M, M)
        evals, evecs = torch.linalg.eigh(G)
        evals = torch.clamp(evals.flip(0)[:r], min=1e-12)
        u_r = evecs.flip(1)[:, :r]  # (M, r)
        s_r = torch.sqrt(evals)
        # V = (X^T U) / (sqrt(M) * s) -> orthonormal columns (9728, r)
        V_d = (X_d.T @ u_r) / (math.sqrt(M) * s_r[None, :])
        # Re-orthonormalize via QR for exact numerical orthogonality!
        V_d, _ = torch.linalg.qr(V_d, mode="reduced")
        bases[(b, "down_in")] = V_d.half().cpu()
        svals[(b, "down_in")] = s_r.float().cpu()
        del X_d, G, evals, evecs, u_r, s_r, V_d

        if (b + 1) % 12 == 0:
            print(f"  eigendecomp {b + 1}/{L} layers done ({time.monotonic() - t0:.1f}s)", flush=True)

    # Exit Top-32 centered EN output subspace U_exit_32 (D, 32)
    H_exit = torch.cat(exit_ans_list, dim=0)  # (N_slots, D)
    H_exit_c = H_exit - H_exit.mean(dim=0, keepdim=True)
    _, _, Vt_exit = torch.linalg.svd(H_exit_c.cuda(), full_matrices=False)
    U_exit_32 = Vt_exit[:32].T.float().cpu()  # (D, 32)

    payload = {
        "model": args.model,
        "model_tag": args.model_tag,
        "lang": args.lang,
        "n_layers": L,
        "rank": r,
        "o32_curve": o32_curve,
        "bases": bases,
        "svals": svals,
        "u_exit_32": U_exit_32,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    torch.save(payload, out_path)
    sz_mb = out_path.stat().st_size / (1024 ** 2)
    print(f"[ExtractNS] COMPLETE in {payload['elapsed_sec']}s -> {out_path} ({sz_mb:.1f} MB)", flush=True)


if __name__ == "__main__":
    import math
    main()
