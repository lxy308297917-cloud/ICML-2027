#!/usr/bin/env python3
"""
Rev1206 Week 3 Full-Parameter Ablation & Multi-Seed Runner (Locked lr=1e-5, FP32-Master, V2).

Supported arms (--arms):
  1. sw_inverted_o32_k0_192     : Exact equal-rank Inverted-O_32 layer allocation ablation
                                  (protects outer layers, leaves O_32 core open; k_min=0, k_max=192, 256bal)
  2. sw_geons_v2_k0_192_seed43  : GeoNS-FFT V2 (k=0..192, outer-open, 256bal) with seed=43
  3. sw_geons_v2_k0_192_seed44  : GeoNS-FFT V2 (k=0..192, outer-open, 256bal) with seed=44
  4. sw_fft_lr1e5_seed43        : Unconstrained FFT (lr=1e-5, FP32-master) with seed=43
  5. sw_fft_lr1e5_seed44        : Unconstrained FFT (lr=1e-5, FP32-master) with seed=44
  6. sw_geofreeze_b12_23_seed43 : GeoFreeze / M1-FFT (B12-23 frozen, zero data) with seed=43
  7. sw_geofreeze_b12_23_seed44 : GeoFreeze / M1-FFT (B12-23 frozen, zero data) with seed=44

Note on multi-seed data order:
  Each seed>42 uses a deterministic seeded permutation of the exact locked 8,000 SW training rows
  (numpy.random.default_rng(seed).permutation(8000)) + torch.manual_seed(seed), while seed=42
  uses the locked order.json. All arms evaluate uniform step_500 under V2 zero-clipping MC +
  locked EN3 (GSM8K, IFEval, HumanEval+) + TyDiQA-SW.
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
SW_TOK_DIR = Path("/data0/users/lixiaoyang/reproductions/s3_functional_space_20261116/inputs/sft8k-v1/sw_train_tokenized/train")
ORDER_JSON = Path("/data0/users/lixiaoyang/reproductions/qwen3_sw_sparse_8k_v1/order.json")
NS_CACHE_V2 = Path("/data1/lixiaoyang/checkpoints/icml27_step9_cache/qwen3_4b_en_subspaces_v2_256bal.pt")

CKPT_ROOT = Path("/data1/lixiaoyang/checkpoints/rev1206_w3")
OUT_ROOT = WORKTREE_ROOT / "results" / "rev1206_w3"
ARMS_DIR = OUT_ROOT / "arms"
PY_TRAIN = "/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python"
DIRECT_PROJ_RE = re.compile(r"^model\.layers\.(\d+)\.(self_attn|mlp)\.(\w+_proj)\.weight$")

ARM_SPECS = {
    "sw_inverted_o32_k0_192":     {"method": "ns", "ns_mode": "inverted_o32", "k_min": 0, "k_max": 192, "seed": 42, "label": "Inverted-$O_{32}$ NS-FFT (`k=0..192`, equal rank)"},
    "sw_geons_v2_k0_192_seed43":  {"method": "ns", "ns_mode": "o32_whitened", "k_min": 0, "k_max": 192, "seed": 43, "label": "GeoNS-FFT V2 (`k=0..192`, seed=43)"},
    "sw_geons_v2_k0_192_seed44":  {"method": "ns", "ns_mode": "o32_whitened", "k_min": 0, "k_max": 192, "seed": 44, "label": "GeoNS-FFT V2 (`k=0..192`, seed=44)"},
    "sw_fft_lr1e5_seed43":        {"method": "fft", "seed": 43, "label": "FFT (`lr=1e-5`, seed=43)"},
    "sw_fft_lr1e5_seed44":        {"method": "fft", "seed": 44, "label": "FFT (`lr=1e-5`, seed=44)"},
    "sw_geofreeze_b12_23_seed43": {"method": "geofreeze", "seed": 43, "label": "GeoFreeze / M1-FFT (`B12–23`, seed=43)"},
    "sw_geofreeze_b12_23_seed44": {"method": "geofreeze", "seed": 44, "label": "GeoFreeze / M1-FFT (`B12–23`, seed=44)"},
}


def train_w3_arm(arm_id: str) -> dict:
    out_dir = CKPT_ROOT / arm_id
    if (out_dir / "DONE.json").exists():
        print(f"[W3] SKIP training {arm_id} (DONE.json exists)", flush=True)
        return json.loads((out_dir / "DONE.json").read_text(encoding="utf-8"))

    import numpy as np
    import torch
    from datasets import load_from_disk
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(WORKTREE_ROOT / "scripts"))
    from fp32_master_adamw import FP32MasterCPUAdamW
    import step9c_train_nullspace as s9c

    spec = ARM_SPECS[arm_id]
    seed = int(spec["seed"])
    t0 = time.monotonic()
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds_loaded = load_from_disk(str(SW_TOK_DIR))
    ds = ds_loaded["train"] if hasattr(ds_loaded, "keys") else ds_loaded
    assert len(ds) == 8000
    if seed == 42:
        order = json.loads(ORDER_JSON.read_text(encoding="utf-8"))
    else:
        order = np.random.default_rng(seed).permutation(8000).tolist()

    tokenizer = AutoTokenizer.from_pretrained(str(BASE_MODEL), local_files_only=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 151643
    model = AutoModelForCausalLM.from_pretrained(
        str(BASE_MODEL), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).cuda()
    model.config.use_cache = False

    frozen_core = set(range(12, 24))
    param_to_ns_key = {}
    trainable_named = []
    if spec["method"] == "fft":
        for n, p in model.named_parameters():
            p.requires_grad_(True)
            trainable_named.append((n, p))
    elif spec["method"] == "geofreeze":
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

    projectors_by_pid = None
    ns_meta = None
    if spec["method"] == "ns":
        cache = torch.load(str(NS_CACHE_V2), map_location="cpu", weights_only=False)
        ns_args = argparse.Namespace(
            ns_mode=spec["ns_mode"], k_min=spec["k_min"], k_max=spec["k_max"],
            ns_alpha=1.0, ridge_beta=0.01, ridge_rank=192
        )
        projectors, ns_meta = s9c.build_projectors(cache, ns_args)
        projectors_by_pid = {pid: projectors[k] for pid, k in param_to_ns_key.items() if k in projectors}
        del cache
        avg_k = sum(x["k_l"] for x in ns_meta["per_layer"]) / 36.0
        print(f"[W3] Built {spec['ns_mode']} projectors ({len(projectors_by_pid)} params, avg_k={avg_k:.1f})", flush=True)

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
    print(f"[W3] Training {arm_id} | seed={seed} | trainable={trainable_numel:,} | lr={peak_lr}", flush=True)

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
            assert math.isfinite(loss_val), f"Non-finite loss at step {step_idx+1}"

            lr = s9c.cosine_warmup_lr(step_idx, peak_lr, warmup_steps, total_steps)
            if projectors_by_pid is not None:
                grad_norm, _ = cpu_opt.step(
                    step_idx + 1, lr, projectors=projectors_by_pid, project_fn=s9c.project_rows_right
                )
            else:
                grad_norm, _ = cpu_opt.step(step_idx + 1, lr)
            rec = {"step": step_idx + 1, "loss": round(loss_val, 5), "lr": lr, "grad_norm": round(grad_norm, 4), "step_sec": round(time.monotonic() - t_step, 3)}
            tf.write(json.dumps(rec) + "\n")
            if (step_idx + 1) in (1, 10, 25, 50, 100, 200, 300, 400, 500):
                print(f"  [{arm_id} step {step_idx+1:3d}/500] loss={loss_val:.4f} gnorm={grad_norm:.3f} sec={rec['step_sec']:.2f}", flush=True)

    cpu_opt.sync_master_to_model()
    cpu_opt.remove_hooks()
    model.config.use_cache = True
    model.cpu().save_pretrained(str(out_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(out_dir))
    gen_cfg = BASE_MODEL / "generation_config.json"
    if gen_cfg.exists():
        shutil.copy2(gen_cfg, out_dir / "generation_config.json")

    done_meta = {
        "arm_id": arm_id, "method": spec["method"], "seed": seed, "lr": peak_lr, "steps": total_steps,
        "fp32_master": True, "trainable_params": trainable_numel,
        "wall_seconds": round(time.monotonic() - t0, 1),
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
    }
    if ns_meta is not None:
        done_meta["ns_meta"] = ns_meta
    (out_dir / "DONE.json").write_text(json.dumps(done_meta, indent=2), encoding="utf-8")

    del model, cpu_opt, projectors_by_pid
    gc.collect()
    torch.cuda.empty_cache()
    return done_meta


def eval_w3_arm(arm_id: str, ckpt_path: str, gpu_uuid: str) -> dict:
    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    env["HF_HUB_OFFLINE"] = "1"

    v2_out = OUT_ROOT / "v2_mc"
    v2_sum = v2_out / "runs" / arm_id / "summary.json"
    if not v2_sum.exists():
        print(f"[W3] >>> V2 MC {arm_id} ...", flush=True)
        subprocess.run([
            PY_TRAIN, "-u", str(WORKTREE_ROOT / "scripts" / "eval_unified_v2.py"),
            "--config", str(WORKTREE_ROOT / "configs" / "eval_protocol_v2.yaml"),
            "--out-dir", str(v2_out),
            "--arm-id", arm_id,
            "--base-model", str(BASE_MODEL),
            "--checkpoint", ckpt_path,
            "--kind", "full",
            "--tasks", "belebele:sw,gmmlu:sw,sib:sw,xnli:sw",
            "--cyclic-tasks", "xnli",
        ], env=env, cwd=str(WORKTREE_ROOT), check=True)
    v2_d = json.loads(v2_sum.read_text(encoding="utf-8"))
    assert int(v2_d["total_n_clipped"]) == 0
    bel = round(float(v2_d["results"]["belebele:sw"]["acc"]), 2)
    gml = round(float(v2_d["results"]["gmmlu:sw"]["acc"]), 2)
    sib = round(float(v2_d["results"]["sib:sw"]["acc"]), 2)
    xnl = round(float(v2_d["cyclic"]["xnli:sw"]["mean_acc"]), 2)
    sw3 = round((bel + gml + xnl) / 3.0, 2)

    sys.path.insert(0, str(WORKTREE_ROOT / "scripts"))
    import step2_eval_runner as s2e
    gen_dir = OUT_ROOT / "gen_eval" / arm_id
    for stage in ("core", "tydiqa", "humaneval"):
        print(f"[W3] >>> {stage} {arm_id} ...", flush=True)
        s2e.run_stage(
            arm_name=arm_id, ckpt_path=ckpt_path, kind="full", lora_r=0, task=stage,
            gpu_uuid=gpu_uuid, eval_root=gen_dir, max_user_gpus=4,
        )
    ps = s2e.parse_scores(gen_dir)
    (gen_dir / "parsed_scores.json").write_text(json.dumps(ps, indent=2), encoding="utf-8")
    gsm = round(float(ps["core:sft_v1_gsm8k"]["exact_match,flexible-extract"]) * 100.0, 2)
    ife = round(float(ps["core:sft_v1_ifeval"]["prompt_level_strict_acc,none"]) * 100.0, 2)
    he = round(float(ps["humaneval"]["plus_pass_at_1"]), 2)
    tydi = round(float(ps["tydiqa:transfer_goldp_sw"]["f1,none"]) * 100.0, 2)
    en3 = round((gsm + ife + he) / 3.0, 2)

    return {
        "arm_id": arm_id, "label": ARM_SPECS[arm_id]["label"], "seed": ARM_SPECS[arm_id]["seed"],
        "belebele": bel, "gmmlu": gml, "xnli": xnl, "sw3": sw3, "sib": sib,
        "tydiqa": tydi, "gsm8k": gsm, "ifeval": ife, "he_plus": he, "en3": en3, "n_clipped": 0,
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
    md = [
        "# Rev1206 Week 3 消融与多种子稳健性报告（`lr=1e-5`, FP32-Master, V2 零截断）",
        "",
        f"- 更新时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S CST')}",
        "",
        "| Arm | Seed | Bel | G-MMLU | XNLI (3cyc) | **SW-3** | SIB | TyDiQA | GSM8K | IFEval | HE+ | **EN3** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for aid in ARM_SPECS:
        if aid in rows:
            r = rows[aid]
            md.append(
                f"| {r['label']} | {r['seed']} | {r['belebele']:.2f} | {r['gmmlu']:.2f} | {r['xnli']:.2f} | **{r['sw3']:.2f}** | "
                f"{r['sib']:.2f} | {r['tydiqa']:.2f} | {r['gsm8k']:.2f} | {r['ifeval']:.2f} | {r['he_plus']:.2f} | **{r['en3']:.2f}** |"
            )
        else:
            md.append(f"| {ARM_SPECS[aid]['label']} | {ARM_SPECS[aid]['seed']} | `TBD` | — | — | — | — | — | — | — | — | — |")
    md.append("")
    rp = WORKTREE_ROOT / "docs" / "REV1206_W3_ABLATION_MULTISEED_REPORT.md"
    rp.write_text("\n".join(md), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", type=str, default="")
    ap.add_argument("--gpu-uuid", type=str, required=True)
    ap.add_argument("--train-only", type=str, default=None, help="Internal subprocess mode: train one arm and exit so CUDA context is 100% freed.")
    args = ap.parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid
    os.environ["HF_HUB_OFFLINE"] = "1"
    ARMS_DIR.mkdir(parents=True, exist_ok=True)

    if args.train_only:
        assert args.train_only in ARM_SPECS, f"Unknown arm: {args.train_only}"
        train_w3_arm(args.train_only)
        return

    for aid in [x.strip() for x in args.arms.split(",") if x.strip()]:
        assert aid in ARM_SPECS, f"Unknown arm: {aid}"
        arm_json = ARMS_DIR / f"{aid}.json"
        if arm_json.exists():
            print(f"[W3] SKIP {aid} (already complete)", flush=True)
            continue
        if not (CKPT_ROOT / aid / "DONE.json").exists():
            subprocess.run([
                PY_TRAIN, "-u", str(Path(__file__).resolve()),
                "--train-only", aid, "--gpu-uuid", args.gpu_uuid,
            ], check=True)
        t_meta = json.loads((CKPT_ROOT / aid / "DONE.json").read_text(encoding="utf-8"))
        ev = eval_w3_arm(aid, str(CKPT_ROOT / aid), args.gpu_uuid)
        ev["train_meta"] = t_meta
        ev["completed_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S CST")
        arm_json.write_text(json.dumps(ev, indent=2), encoding="utf-8")
        print(f"[W3] SAVED {aid}: SW3={ev['sw3']} EN3={ev['en3']}", flush=True)
        render_report()


if __name__ == "__main__":
    main()
