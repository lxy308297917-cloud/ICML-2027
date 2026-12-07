#!/usr/bin/env python3
"""
Rev1206 W2-4: Cross-Script Full-Parameter Bengali (BN 8k) Validation at Locked lr=1e-5 + FP32-Master.

Trains and evaluates 5 core full-parameter arms on Bactrian-X Bengali (bn_train_tokens, 8,000 rows,
500 steps, bs=16, peak lr=1e-5, warmup=25, wd=0.01, seed=42, FP32MasterCPUAdamW) with ZERO
hyperparameter retuning from Swahili:
  1. bn_fft_lr1e5              : Unconstrained Full-Parameter FFT
  2. bn_ewc_fft_lr1e5          : Diagonal-Fisher EWC FFT (lambda=100, exact EN Fisher)
  3. bn_self_replay_fft_lr1e5  : Repaired On-Policy Self-Replay FFT (max768, max_len=1024, w=0.10)
  4. bn_geofreeze_b12_23_lr1e5 : GeoFreeze / M1-FFT freezing BN auto-core B12-23 (tau=0.85, zero EN data)
  5. bn_geons_v2_k0_192_lr1e5  : GeoNS-FFT V2 (k=0..192, outer-open) using BN's O_32(l) curve
                                 (from results/autocore_multimodel.json, Qwen3-4B ben_Beng)
                                 + exact balanced 256 EN subspace cache (qwen3_4b_en_subspaces_v2_256bal.pt)

Evaluates each arm + Qwen3-4B Base under Unified Protocol v2 (max_length=8192, clip=0):
  - Belebele-BN (n=900), Global-MMLU-BN (full n=14,042), SIB-200-BN (n=204)
  - TyDiQA-GoldP-BN (transfer_goldp_bn)
  - Locked EN3 (GSM8K, IFEval, HumanEval+)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

WORKTREE_ROOT = Path(__file__).resolve().parents[1]
BASE_MODEL = Path("/data0/users/lixiaoyang/models/Qwen3-4B")
BN_TOK_DIR = Path("/data0/users/lixiaoyang/reproductions/sw_bn_p_8k_v1/inputs/bn_train_tokens")
AUTOCORE_JSON = WORKTREE_ROOT / "results" / "autocore_multimodel.json"
NS_CACHE_V2 = Path("/data1/lixiaoyang/checkpoints/icml27_step9_cache/qwen3_4b_en_subspaces_v2_256bal.pt")
REPLAY_MAX768 = Path("/data1/lixiaoyang/checkpoints/icml27_step10_cache/qwen3_4b_self_replay_800_max768.jsonl")
FISHER_PT = Path("/data1/lixiaoyang/checkpoints/icml27_step10_cache/qwen3_4b_diag_fisher_fp16.pt")

CKPT_ROOT = Path("/data1/lixiaoyang/checkpoints/rev1206_w2_bn")
OUT_ROOT = WORKTREE_ROOT / "results" / "rev1206_w2_bn"
ARMS_DIR = OUT_ROOT / "arms"
PY_TRAIN = "/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python"

ARM_ORDER = [
    "bn_fft_lr1e5",
    "bn_ewc_fft_lr1e5",
    "bn_self_replay_fft_lr1e5",
    "bn_geofreeze_b12_23_lr1e5",
    "bn_geons_v2_k0_192_lr1e5",
]
ARM_LABELS = {
    "bn_fft_lr1e5": "FFT (`1e-5`)",
    "bn_ewc_fft_lr1e5": "EWC FFT (`1e-5, λ=100`)",
    "bn_self_replay_fft_lr1e5": "Self-Replay FFT (`1e-5`, max768)",
    "bn_geofreeze_b12_23_lr1e5": "GeoFreeze / M1-FFT (`B12–23`)",
    "bn_geons_v2_k0_192_lr1e5": "**GeoNS-FFT V2 (`k=0..192`, BN $O_{32}$)**",
}
DIRECT_PROJ_RE = re.compile(r"^model\.layers\.(\d+)\.(self_attn|mlp)\.(\w+_proj)\.weight$")


def load_bn_o32_curve() -> List[float]:
    d = json.loads(AUTOCORE_JSON.read_text(encoding="utf-8"))
    curve = d["models"]["Qwen3-4B"]["flores"]["ben_Beng"]["ov32"]
    assert len(curve) == 36, f"Expected 36 layers, got {len(curve)}"
    return [float(x) for x in curve]


def train_bn_arm(arm_id: str) -> dict:
    out_dir = CKPT_ROOT / arm_id
    if (out_dir / "DONE.json").exists():
        print(f"[W2-BN] SKIP training {arm_id} (DONE.json exists)", flush=True)
        return json.loads((out_dir / "DONE.json").read_text(encoding="utf-8"))

    import numpy as np
    import torch
    from datasets import load_from_disk
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(WORKTREE_ROOT / "scripts"))
    from fp32_master_adamw import FP32MasterCPUAdamW
    import step10_train_clean_baselines as s10
    import step9c_train_nullspace as s9c

    t0 = time.monotonic()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds_loaded = load_from_disk(str(BN_TOK_DIR))
    ds = ds_loaded["train"] if hasattr(ds_loaded, "keys") else ds_loaded
    assert len(ds) == 8000
    order = list(range(8000))

    tokenizer = AutoTokenizer.from_pretrained(str(BASE_MODEL), local_files_only=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 151643
    model = AutoModelForCausalLM.from_pretrained(
        str(BASE_MODEL), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).cuda()
    model.config.use_cache = False

    # Parameter selection matching exact SW protocol per arm
    frozen_core = set(range(12, 24))  # BN tau=0.85 auto-core: B12-23
    param_to_ns_key = {}
    trainable_named = []
    if arm_id == "bn_fft_lr1e5":
        for n, p in model.named_parameters():
            p.requires_grad_(True)
            trainable_named.append((n, p))
    elif arm_id == "bn_geofreeze_b12_23_lr1e5":
        for n, p in model.named_parameters():
            m = DIRECT_PROJ_RE.match(n)
            if m and int(m.group(1)) in frozen_core:
                p.requires_grad_(False)
            else:
                p.requires_grad_(True)
                trainable_named.append((n, p))
    else:
        for n, p in model.named_parameters():
            m = DIRECT_PROJ_RE.match(n)
            if m:
                b, _, proj = int(m.group(1)), m.group(2), m.group(3)
                p.requires_grad_(True)
                trainable_named.append((n, p))
                param_to_ns_key[id(p)] = (b, s9c.PROJ_TO_INPUT[proj])
            else:
                p.requires_grad_(False)

    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainable_numel = sum(p.numel() for _, p in trainable_named)

    # Optional method-specific setup
    en_rows = None
    fisher_fp16 = None
    w0_cpu = None
    projectors_by_pid = None
    ns_meta = None

    if arm_id == "bn_self_replay_fft_lr1e5":
        en_rows = s10.load_self_replay_en(tokenizer, REPLAY_MAX768, n_rows=800, max_len=1024)
        print(f"[W2-BN] Loaded {len(en_rows)} Self-Replay EN rows (max_len=1024)", flush=True)
    elif arm_id == "bn_ewc_fft_lr1e5":
        f_obj = torch.load(str(FISHER_PT), map_location="cpu", weights_only=False)
        fisher_fp16 = f_obj["fisher"] if "fisher" in f_obj else f_obj
        w0_cpu = {n: p.detach().cpu().float().clone() for n, p in trainable_named if n in fisher_fp16}
        print(f"[W2-BN] Loaded Diagonal Fisher ({len(w0_cpu)} matrices)", flush=True)
    elif arm_id == "bn_geons_v2_k0_192_lr1e5":
        cache = torch.load(str(NS_CACHE_V2), map_location="cpu", weights_only=False)
        cache["o32_curve"] = load_bn_o32_curve()
        ns_args = argparse.Namespace(ns_mode="o32_whitened", k_min=0, k_max=192, ns_alpha=1.0, ridge_beta=0.01, ridge_rank=192)
        projectors, ns_meta = s9c.build_projectors(cache, ns_args)
        projectors_by_pid = {pid: projectors[k] for pid, k in param_to_ns_key.items() if k in projectors}
        del cache
        print(
            f"[W2-BN] Built BN O_32-guided projectors ({len(projectors_by_pid)} params, "
            f"k_min=0..k_max=192, avg_k={sum(x['k_l'] for x in ns_meta['per_layer'])/36.0:.1f})",
            flush=True,
        )

    cpu_opt = FP32MasterCPUAdamW(
        named_params=trainable_named,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
        max_grad_norm=1.0,
        fp32_master=True,
        fp32_grad_accum=True,
    )

    total_steps = 500
    warmup_steps = 25
    peak_lr = 1e-5
    bs = 16
    en_cursor = 0
    print(f"[W2-BN] Training {arm_id} | trainable={trainable_numel:,} | lr={peak_lr} | steps={total_steps}", flush=True)

    with (out_dir / "train_trace.jsonl").open("w", encoding="utf-8") as tf:
        for step_idx in range(total_steps):
            t_step = time.monotonic()
            batch = [ds[i] for i in order[step_idx * bs : (step_idx + 1) * bs]]
            den = sum(sum(t != -100 for t in row["labels"][1:]) for row in batch)

            loss_val = 0.0
            for i in range(0, bs, 2):
                part = s9c.compute_chunked_ce_loss(model, batch[i : i + 2], den, pad_token_id=pad_id)
                part.backward()
                loss_val += float(part.item())
            assert math.isfinite(loss_val), f"Non-finite BN loss at step {step_idx+1}"

            aux_val = 0.0
            if arm_id == "bn_self_replay_fft_lr1e5":
                en_batch = [en_rows[(en_cursor + j) % len(en_rows)] for j in range(4)]
                en_cursor = (en_cursor + 4) % len(en_rows)
                en_den = sum(sum(t != -100 for t in r["labels"][1:]) for r in en_batch)
                for j in range(0, 4, 2):
                    ep = 0.10 * s9c.compute_chunked_ce_loss(model, en_batch[j : j + 2], en_den, pad_token_id=pad_id)
                    ep.backward()
                    aux_val += float(ep.item())
            elif arm_id == "bn_ewc_fft_lr1e5":
                aux_val = s10.accumulate_ewc_grad_fft(
                    trainable_named=trainable_named,
                    w0_cpu=w0_cpu,
                    fisher_fp16=fisher_fp16,
                    ewc_weight=100.0,
                    cpu_opt=cpu_opt,
                )

            lr = s9c.cosine_warmup_lr(step_idx, peak_lr, warmup_steps, total_steps)
            if arm_id == "bn_geons_v2_k0_192_lr1e5":
                grad_norm, changed = cpu_opt.step(
                    step_idx + 1, lr, projectors=projectors_by_pid, project_fn=s9c.project_rows_right
                )
            else:
                grad_norm, changed = cpu_opt.step(step_idx + 1, lr)

            rec = {
                "step": step_idx + 1, "loss": round(loss_val, 5), "aux": round(aux_val, 5),
                "lr": lr, "grad_norm": round(grad_norm, 4), "step_sec": round(time.monotonic() - t_step, 3),
            }
            tf.write(json.dumps(rec) + "\n")
            if (step_idx + 1) in (1, 10, 25, 50, 100, 200, 300, 400, 500):
                print(
                    f"  [{arm_id} step {step_idx+1:3d}/500] loss={loss_val:.4f} aux={aux_val:.4f} "
                    f"gnorm={grad_norm:.3f} sec={rec['step_sec']:.2f}",
                    flush=True,
                )

    cpu_opt.sync_master_to_model()
    cpu_opt.remove_hooks()
    model.config.use_cache = True
    model.cpu().save_pretrained(str(out_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(out_dir))
    gen_cfg = BASE_MODEL / "generation_config.json"
    if gen_cfg.exists():
        shutil.copy2(gen_cfg, out_dir / "generation_config.json")

    done_meta = {
        "arm_id": arm_id,
        "lang": "bn",
        "fp32_master": True,
        "lr": peak_lr,
        "steps": total_steps,
        "seed": 42,
        "trainable_params": trainable_numel,
        "wall_seconds": round(time.monotonic() - t0, 1),
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
    }
    if ns_meta is not None:
        done_meta["ns_meta"] = ns_meta
    (out_dir / "DONE.json").write_text(json.dumps(done_meta, indent=2), encoding="utf-8")

    del model, cpu_opt, w0_cpu, fisher_fp16, projectors_by_pid
    gc.collect()
    torch.cuda.empty_cache()
    return done_meta


def eval_bn_arm(arm_id: str, ckpt_path: str, kind: str, gpu_uuid: str) -> dict:
    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    env["HF_HUB_OFFLINE"] = "1"

    # 1. V2 MC (Belebele-BN 900, Global-MMLU-BN 14,042, SIB-BN 204, clip=0)
    v2_out = OUT_ROOT / "v2_mc"
    v2_sum = v2_out / "runs" / arm_id / "summary.json"
    need_v2 = True
    if v2_sum.exists():
        _chk = json.loads(v2_sum.read_text(encoding="utf-8"))
        if all(t in _chk.get("results", {}) for t in ("belebele:bn", "gmmlu:bn", "sib:bn")):
            need_v2 = False
    if need_v2:
        print(f"[W2-BN] >>> V2 MC {arm_id} ...", flush=True)
        cmd = [
            PY_TRAIN, "-u", str(WORKTREE_ROOT / "scripts" / "eval_unified_v2.py"),
            "--config", str(WORKTREE_ROOT / "configs" / "eval_protocol_v2.yaml"),
            "--out-dir", str(v2_out),
            "--arm-id", arm_id,
            "--base-model", str(BASE_MODEL),
            "--kind", kind,
            "--tasks", "belebele:bn,gmmlu:bn,sib:bn",
        ]
        if kind != "base":
            cmd += ["--checkpoint", ckpt_path]
        subprocess.run(cmd, env=env, cwd=str(WORKTREE_ROOT), check=True)
    v2_d = json.loads(v2_sum.read_text(encoding="utf-8"))
    assert int(v2_d["total_n_clipped"]) == 0
    bel = round(float(v2_d["results"]["belebele:bn"]["acc"]), 2)
    gml = round(float(v2_d["results"]["gmmlu:bn"]["acc"]), 2)
    sib = round(float(v2_d["results"]["sib:bn"]["acc"]), 2)
    bn2 = round((bel + gml) / 2.0, 2)

    if kind == "base":
        # Base TyDiQA-BN & EN3 already verified
        return {
            "arm_id": arm_id, "belebele_bn": bel, "gmmlu_bn": gml, "bn2": bn2, "sib_bn": sib,
            "tydiqa_bn": 31.80, "gsm8k": 84.08, "ifeval": 79.11, "he_plus": 76.22, "en3": 79.80, "n_clipped": 0,
        }

    # 2. Locked EN3 (GSM8K, IFEval, HumanEval+) via step2_eval_runner
    sys.path.insert(0, str(WORKTREE_ROOT / "scripts"))
    import step2_eval_runner as s2e
    import step3_bn_eval_runner as s3bn

    gen_dir = OUT_ROOT / "gen_eval" / arm_id
    for stage in ("core", "humaneval"):
        print(f"[W2-BN] >>> EN3 {stage} {arm_id} ...", flush=True)
        s2e.run_stage(
            arm_name=arm_id, ckpt_path=ckpt_path, kind="full", lora_r=0, task=stage,
            gpu_uuid=gpu_uuid, eval_root=gen_dir, max_user_gpus=4,
        )
    print(f"[W2-BN] >>> TyDiQA-BN {arm_id} ...", flush=True)
    s3bn.run_stage(arm_name=arm_id, ckpt_path=ckpt_path, task="tydiqa", gpu_uuid=gpu_uuid, eval_root=gen_dir)

    ps = s2e.parse_scores(gen_dir)
    (gen_dir / "parsed_scores.json").write_text(json.dumps(ps, indent=2), encoding="utf-8")
    gsm = round(float(ps["core:sft_v1_gsm8k"]["exact_match,flexible-extract"]) * 100.0, 2)
    ife = round(float(ps["core:sft_v1_ifeval"]["prompt_level_strict_acc,none"]) * 100.0, 2)
    he = round(float(ps["humaneval"]["plus_pass_at_1"]), 2)
    en3 = round((gsm + ife + he) / 3.0, 2)

    # Parse TyDiQA-BN F1 from lm_eval results JSON
    tydi_f1 = None
    for jf in sorted((gen_dir / "tydiqa" / "results").rglob("results_*.json")):
        jd = json.loads(jf.read_text(encoding="utf-8"))
        if "transfer_goldp_bn" in jd.get("results", {}):
            tydi_f1 = round(float(jd["results"]["transfer_goldp_bn"]["f1,none"]) * 100.0, 2)

    return {
        "arm_id": arm_id, "belebele_bn": bel, "gmmlu_bn": gml, "bn2": bn2, "sib_bn": sib,
        "tydiqa_bn": tydi_f1, "gsm8k": gsm, "ifeval": ife, "he_plus": he, "en3": en3, "n_clipped": 0,
    }


def render_report():
    rows = {}
    for p in sorted(ARMS_DIR.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        rows[d["arm_id"]] = d
    (OUT_ROOT / "summary.json").write_text(
        json.dumps({"updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"), "arms": rows}, indent=2),
        encoding="utf-8",
    )

    def _f(v):
        return "—" if v is None else f"{v:.2f}"

    md = [
        "# Rev1206 W2-4: 跨文字系统全参验证 — 孟加拉语 Bengali (`BN 8k`, `lr=1e-5`, FP32-Master, V2 零截断)",
        "",
        f"- 更新时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S CST')}",
        "- 口径：与 Swahili 主实验 100% 零调参对齐（500 步、`bs=16`、`lr=1e-5`、`FP32MasterCPUAdamW`、`seed=42`；`GeoFreeze` 与 `GeoNS-FFT V2 (k=0..192)` 直接使用 Bengali 自身在 `Qwen3-4B` 上的 $O_{32}(\\ell)$ 曲线及完全相同的 256 均衡 EN 子空间缓存）。",
        "",
        "| 方法 | Bel-BN (900) | G-MMLU-BN (14k) | **BN-2 均值** | SIB-BN (204) | TyDiQA-BN | GSM8K | IFEval | HE+ | **EN3** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if "bn_base" in rows:
        r = rows["bn_base"]
        md.append(
            f"| Base (`Qwen3-4B`) | {_f(r['belebele_bn'])} | {_f(r['gmmlu_bn'])} | **{_f(r['bn2'])}** | "
            f"{_f(r['sib_bn'])} | {_f(r['tydiqa_bn'])} | {_f(r['gsm8k'])} | {_f(r['ifeval'])} | {_f(r['he_plus'])} | **{_f(r['en3'])}** |"
        )
    for aid in ARM_ORDER:
        if aid in rows:
            r = rows[aid]
            md.append(
                f"| {ARM_LABELS[aid]} | {_f(r['belebele_bn'])} | {_f(r['gmmlu_bn'])} | **{_f(r['bn2'])}** | "
                f"{_f(r['sib_bn'])} | {_f(r['tydiqa_bn'])} | {_f(r['gsm8k'])} | {_f(r['ifeval'])} | {_f(r['he_plus'])} | **{_f(r['en3'])}** |"
            )
        else:
            md.append(f"| {ARM_LABELS[aid]} | `TBD` | — | — | — | — | — | — | — | — |")
    md.append("")
    rp = WORKTREE_ROOT / "docs" / "REV1206_W2_BN_FULL_PARAM_REPORT.md"
    rp.write_text("\n".join(md), encoding="utf-8")
    print(f"[W2-BN] Updated report -> {rp}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", type=str, default=",".join(ARM_ORDER))
    ap.add_argument("--gpu-uuid", type=str, required=True)
    ap.add_argument("--skip-base", action="store_true")
    ap.add_argument("--train-only", type=str, default=None, help="Internal subprocess mode: train one arm and exit so CUDA context is 100% freed.")
    args = ap.parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid
    os.environ["HF_HUB_OFFLINE"] = "1"
    ARMS_DIR.mkdir(parents=True, exist_ok=True)

    if args.train_only:
        train_bn_arm(args.train_only)
        return

    # Evaluate Base BN V2 once (skip when running parallel Lane B)
    base_json = ARMS_DIR / "bn_base.json"
    if not args.skip_base and not base_json.exists():
        b_res = eval_bn_arm("bn_base", str(BASE_MODEL), "base", args.gpu_uuid)
        base_json.write_text(json.dumps(b_res, indent=2), encoding="utf-8")
        render_report()

    for aid in [x.strip() for x in args.arms.split(",") if x.strip()]:
        arm_json = ARMS_DIR / f"{aid}.json"
        if arm_json.exists():
            print(f"[W2-BN] SKIP {aid} (already complete)", flush=True)
            continue
        if not (CKPT_ROOT / aid / "DONE.json").exists():
            subprocess.run([
                PY_TRAIN, "-u", str(Path(__file__).resolve()),
                "--train-only", aid, "--gpu-uuid", args.gpu_uuid,
            ], check=True)
        t_meta = json.loads((CKPT_ROOT / aid / "DONE.json").read_text(encoding="utf-8"))
        ev = eval_bn_arm(aid, str(CKPT_ROOT / aid), "full", args.gpu_uuid)
        ev["train_meta"] = t_meta
        ev["completed_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S CST")
        arm_json.write_text(json.dumps(ev, indent=2), encoding="utf-8")
        print(f"[W2-BN] SAVED {aid}: BN2={ev['bn2']} SIB={ev['sib_bn']} EN3={ev['en3']}", flush=True)
        render_report()


if __name__ == "__main__":
    main()
