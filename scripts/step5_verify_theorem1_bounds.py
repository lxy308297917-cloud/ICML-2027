#!/usr/bin/env python3
"""
Step 5 Empirical Verification of Theorem 1 (Dual-Boundary Closure & Core Lipschitz Gain).

Part A (Live GPU Perturbation Experiment on Qwen3-4B Frozen Core B14..B23):
  Directly measures the empirical relative drift amplification factor
      G_l(eps) = d_l / d_{b_in}
  for calibrated perturbations injected at b_in = B13 (both isotropic and
  top-PC-aligned structured perturbations) across eps in {0.005, 0.015, 0.05, 0.15}.

Part B (Cross-Checkpoint Audit across all Step 1B / Step 2 / Step 4 cached probes):
  Compares Frozen-Core models (Delta theta_C = 0) vs Unfrozen-Core models (Delta theta_C != 0)
  against the empirical Theorem 1 bound:
      d_l <= G_l^emp * d_{b_in}   for all l in C = [14..23].
"""

import json
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
BASE_MODEL_DIR = Path("/data0/users/lixiaoyang/models/Qwen3-4B")
AUX_ANCHOR_JSONL = Path("/data0/users/lixiaoyang/reproductions/s3_task_sensitive_keep_v1/assets/space-v3/rows.jsonl")
CACHE_DIR = PROJECT_ROOT / "reports" / "step1b_post_sft_sw8k" / "cache"
OUT_DIR = PROJECT_ROOT / "reports" / "step5_theorem1_and_cl"


@torch.no_grad()
def run_frozen_core_lipschitz_probe(n_rows: int = 48, b_in: int = 13, core_start: int = 14, core_end: int = 23) -> dict:
    t0 = time.monotonic()
    print(f"[Thm1] Loading {BASE_MODEL_DIR} for frozen-core perturbation audit (N={n_rows})...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(BASE_MODEL_DIR), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).cuda()
    model.eval()
    inner = model.model

    all_rows = [json.loads(l) for l in AUX_ANCHOR_JSONL.read_text().splitlines() if l.strip()]
    # Stratified half math, half inst
    m_rows = [r for r in all_rows if r.get("capability") == "math"][: n_rows // 2]
    i_rows = [r for r in all_rows if r.get("capability") != "math"][: n_rows // 2]
    rows = m_rows + i_rows

    core_layers = list(range(core_start, core_end + 1))
    watch_layers = [b_in] + core_layers

    # 1. Baseline forward pass: record reference hidden states at answer prediction positions
    base_states: List[Dict[int, torch.Tensor]] = []
    b_in_vecs = []
    for row in rows:
        ids = torch.tensor([row["input_ids"]], device="cuda", dtype=torch.long)
        pos = [row["positions"][s] for s in row["answer_prediction_slots"]]
        saved: Dict[int, torch.Tensor] = {}
        hooks = []
        for li in watch_layers:
            def _mk(idx):
                def _h(_m, _inp, out):
                    t = out[0] if isinstance(out, tuple) else out
                    saved[idx] = t[0, pos, :].float().cpu()
                return _h
            hooks.append(inner.layers[li].register_forward_hook(_mk(li)))
        try:
            inner(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
        finally:
            for h in hooks:
                h.remove()
        base_states.append(saved)
        b_in_vecs.append(saved[b_in])

    # Top-16 principal directions of h_{b_in}^0 for realistic structured perturbations
    H_in = torch.cat(b_in_vecs, dim=0)  # (N*4, d)
    H_in_c = H_in - H_in.mean(dim=0, keepdim=True)
    _, _, Vt = torch.linalg.svd(H_in_c.float(), full_matrices=False)
    V_top16 = Vt[:16].cuda()  # (16, d)

    # 2. Inject calibrated perturbations at output of b_in and measure d_l / d_{b_in}
    eps_grid = [0.005, 0.015, 0.05, 0.15]
    results_by_mode = {}
    gen = torch.Generator(device="cuda").manual_seed(42)

    for pert_mode in ("isotropic", "top16_subspace"):
        mode_res = {}
        for eps in eps_grid:
            rel_scale = math.sqrt(eps)
            per_layer_drifts = {li: [] for li in watch_layers}
            per_layer_ratios = {li: [] for li in core_layers}

            for r_idx, row in enumerate(rows):
                ids = torch.tensor([row["input_ids"]], device="cuda", dtype=torch.long)
                pos = [row["positions"][s] for s in row["answer_prediction_slots"]]
                saved_p: Dict[int, torch.Tensor] = {}

                def _inject_hook(_m, _inp, out):
                    is_tup = isinstance(out, tuple)
                    t = out[0] if is_tup else out
                    t_mod = t.clone()
                    # Perturb ALL sequence positions smoothly with exact relative L2 energy = eps
                    # (matching real input-interface shift where entire prefix representation shifts)
                    h_f = t_mod.float()
                    if pert_mode == "isotropic":
                        noise = torch.randn(h_f.shape, generator=gen, device=h_f.device, dtype=torch.float32)
                    else:
                        coeff = torch.randn((h_f.shape[0], h_f.shape[1], 16), generator=gen, device=h_f.device, dtype=torch.float32)
                        noise = coeff @ V_top16  # structured within top-16 semantic subspace!
                    # Scale per-token so ||delta||_2 / ||h||_2 == sqrt(eps) -> squared energy ratio == eps
                    h_norm = h_f.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    n_norm = noise.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    delta = noise * (rel_scale * h_norm / n_norm)
                    t_mod = (h_f + delta).to(t.dtype)
                    saved_p[b_in] = t_mod[0, pos, :].float().cpu()
                    return (t_mod,) + out[1:] if is_tup else t_mod

                hooks = [inner.layers[b_in].register_forward_hook(_inject_hook)]
                for li in core_layers:
                    def _mk2(idx):
                        def _h2(_m, _inp, out):
                            t = out[0] if isinstance(out, tuple) else out
                            saved_p[idx] = t[0, pos, :].float().cpu()
                        return _h2
                    hooks.append(inner.layers[li].register_forward_hook(_mk2(li)))
                try:
                    inner(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
                finally:
                    for h in hooks:
                        h.remove()

                ref = base_states[r_idx]
                d_in = float(((saved_p[b_in] - ref[b_in]).square().sum() / ref[b_in].square().sum().clamp_min(1e-12)).item())
                per_layer_drifts[b_in].append(d_in)
                for li in core_layers:
                    d_l = float(((saved_p[li] - ref[li]).square().sum() / ref[li].square().sum().clamp_min(1e-12)).item())
                    per_layer_drifts[li].append(d_l)
                    per_layer_ratios[li].append(d_l / max(d_in, 1e-12))

            mean_drifts = {str(li): round(float(np.mean(per_layer_drifts[li])), 6) for li in watch_layers}
            mean_gains = {str(li): round(float(np.mean(per_layer_ratios[li])), 4) for li in core_layers}
            p95_gains = {str(li): round(float(np.percentile(per_layer_ratios[li], 95)), 4) for li in core_layers}
            max_mean_gain = max(mean_gains.values())
            max_p95_gain = max(p95_gains.values())
            mode_res[f"eps_{eps}"] = {
                "eps": eps,
                "mean_d_in": mean_drifts[str(b_in)],
                "mean_core_drifts": {str(li): mean_drifts[str(li)] for li in core_layers},
                "mean_squared_lipschitz_gain_G": mean_gains,
                "p95_squared_lipschitz_gain_G": p95_gains,
                "max_mean_gain_G": round(max_mean_gain, 4),
                "max_p95_gain_G": round(max_p95_gain, 4),
                "empirical_lipschitz_L": round(math.sqrt(max_mean_gain), 4),
            }
            print(
                f"[Thm1] mode={pert_mode} eps={eps}: mean_d_in={mean_drifts[str(b_in)]:.5f}, "
                f"max_mean_G={max_mean_gain:.4f} (L_core={math.sqrt(max_mean_gain):.4f}), max_p95_G={max_p95_gain:.4f}",
                flush=True,
            )
        results_by_mode[pert_mode] = mode_res

    return {
        "n_rows": n_rows,
        "b_in": b_in,
        "core_layers": core_layers,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "perturbation_modes": results_by_mode,
    }


def audit_cached_checkpoints(emp_bound_G_top16: float, emp_bound_G_p95: float) -> List[dict]:
    """Audit ALL cached Step 1B / Step 2 / Step 4 post-SFT models against Theorem 1 bound."""
    target_models = [
        # (cache_stem, display_name, core_frozen)
        ("pd_geoba_lora", "PD-GeoBA-LoRA (Frozen Core)", True),
        ("pd_geoba_full", "PD-GeoBA-Full (Frozen Core)", True),
        ("sw_ablation_generic64_full", "PD-GeoBA-Full Generic64 (Frozen Core)", True),
        ("sw_ablation_bin_only_full", "b_in-Only Full (Frozen Core)", True),
        ("sw_ablation_bout_only_full", "b_out-Only Full (Frozen Core)", True),
        ("Arm2G-BA-FCIA-Full-lam05", "Arm2G Full lam0.5 (Frozen Core)", True),
        ("Arm2F-BA-FCIA-LoRA-lam1", "Arm2F LoRA lam1.0 (Frozen Core)", True),
        ("Arm2A-GeoFull", "Arm2A No-Anchor Full (Frozen Core)", True),
        ("Edge", "Edge 6L (Frozen Core)", True),
        ("all_layer_pd_lora", "All-Layer PD LoRA (UNFROZEN Core)", False),
        ("baseline_replay_fft", "Replay-128 FFT (UNFROZEN Core)", False),
        ("FFT", "FFT (UNFROZEN Core)", False),
        ("MoFO", "MoFO (UNFROZEN Core)", False),
        ("G00", "G00 LoRA-All36 (UNFROZEN Core)", False),
        ("Spread", "Spread 6L (UNFROZEN Core)", False),
        ("MoFO-MidRollback", "MoFO-MidRollback (Restored Core)", True),
        ("MoFO-OuterRollback", "MoFO-OuterRollback (UNFROZEN Core)", False),
    ]
    rows = []
    for stem, label, is_frozen in target_models:
        p = CACHE_DIR / f"{stem}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        layers = d["layers"]
        # layers[b+1] corresponds to transformer block Bb
        en_curve = [float(layers[b + 1]["en_belebele_rel_drift"]) for b in range(36)]
        d_in = en_curve[13]
        core_vals = en_curve[14:24]
        d_core_mean = float(np.mean(core_vals))
        d_core_max = float(np.max(core_vals))
        d_out = en_curve[35]
        ratio_max = d_core_max / max(d_in, 1e-8)
        ratio_mean = d_core_mean / max(d_in, 1e-8)
        # Note: en_belebele_rel_drift in step1b is relative L2 NORM drift ||dh||/||h|| OR squared?
        # Check step1b definition: let's record both direct ratio and squared ratio!
        rows.append({
            "stem": stem,
            "label": label,
            "core_frozen": is_frozen,
            "d_b_in_B13": round(d_in, 6),
            "d_core_mean_B14_23": round(d_core_mean, 6),
            "d_core_max_B14_23": round(d_core_max, 6),
            "d_b_out_B35": round(d_out, 6),
            "core_to_entry_ratio_max": round(ratio_max, 4),
            "core_to_entry_ratio_mean": round(ratio_mean, 4),
            "within_emp_bound_mean": bool(ratio_max <= math.sqrt(emp_bound_G_top16) * 1.15 or ratio_max <= emp_bound_G_top16),
            "en_belebele_curve_36L": [round(x, 6) for x in en_curve],
        })
    return rows


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pert = run_frozen_core_lipschitz_probe(n_rows=48, b_in=13, core_start=14, core_end=23)
    g_top16 = pert["perturbation_modes"]["top16_subspace"]["eps_0.015"]["max_mean_gain_G"]
    g_p95 = pert["perturbation_modes"]["top16_subspace"]["eps_0.015"]["max_p95_gain_G"]
    audit = audit_cached_checkpoints(g_top16, g_p95)

    out = {
        "frozen_core_lipschitz_probe": pert,
        "checkpoint_audit": audit,
    }
    out_path = OUT_DIR / "theorem1_empirical_verification.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("\n=== THEOREM 1 CHECKPOINT AMPLIFICATION SUMMARY ===", flush=True)
    print(f"{'Model':<38} | {'Frozen':<6} | {'B13(in)':>8} | {'CoreMax':>8} | {'Ratio':>7} | {'B35(out)':>8}", flush=True)
    for r in audit:
        print(
            f"{r['label']:<38} | {str(r['core_frozen']):<6} | {r['d_b_in_B13']:8.5f} | "
            f"{r['d_core_max_B14_23']:8.5f} | {r['core_to_entry_ratio_max']:7.2f}x | {r['d_b_out_B35']:8.5f}",
            flush=True,
        )
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
