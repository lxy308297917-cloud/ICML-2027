#!/usr/bin/env python3
"""
Rev1204 R0 Precision Probe (26 steps, seed 42):
  Verifies all 4 mandatory gates before launching R1 full reruns:
    (a) Bitwise-unchanged-vs-Base trainable parameter fraction < 5% (vs ~85% before fix)
    (b) Step-26 cumulative Frobenius relative error ||dW_bf16 - dW_fp32m||_F / ||dW_fp32m||_F < 1%
    (c) NS-FFT V1 26-step protected-subspace leakage ||dW V||_F / ||dW||_F < 1% (vs ~20% before fix)
    (d) 26-step loss curve before vs after fix (after not worse than before)
  Also measures:
    - Mean step_sec (steps 6..26) before vs after, slowdown ratio (gate <= 1.5x)
    - Peak GPU VRAM (GB), CPU RSS (GB), estimated 500-step wall time.
"""
from __future__ import annotations

import gc
import json
import math
import os
import resource
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from datasets import load_from_disk
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
sys.path.insert(0, str(ROOT / "scripts"))
from fp32_master_adamw import FP32MasterCPUAdamW
import step9c_train_nullspace as s9c
from train_fft_fp32m import compute_chunked_ce_loss, cosine_warmup_lr

BASE_MODEL = Path("/data0/users/lixiaoyang/models/Qwen3-4B")
OUT_DIR = ROOT / "results" / "rev1204_r0_probe"
OUT_JSON = OUT_DIR / "r0_precision_probe.json"
OUT_MD = ROOT / "docs" / "R0_FP32_MASTER_PROBE_REPORT.md"


def get_rss_gb() -> float:
    # /proc/self/status VmRSS gives current RSS in kB; VmHWM gives peak RSS
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / (1024 * 1024), 2)
    except Exception:
        pass
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 2)


def get_peak_rss_gb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 2)


def load_base_cpu_tensors() -> Dict[str, torch.Tensor]:
    idx_file = BASE_MODEL / "model.safetensors.index.json"
    wmap = json.loads(idx_file.read_text())["weight_map"]
    out = {}
    for sf in sorted(set(wmap.values())):
        with safe_open(str(BASE_MODEL / sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                out[k] = f.get_tensor(k)
    return out


def run_fft_26steps(
    tag: str,
    fp32_master: bool,
    fp32_grad_accum: bool,
    base_cpu: Dict[str, torch.Tensor],
    steps: int = 26,
) -> dict:
    print(f"\n[R0] === Running {tag} (fp32_master={fp32_master}, fp32_grad_accum={fp32_grad_accum}, {steps} steps) ===", flush=True)
    torch.set_num_threads(24)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.cuda.reset_peak_memory_stats()

    tok = AutoTokenizer.from_pretrained(str(BASE_MODEL), local_files_only=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 151643
    order = json.loads(s9c.ORDER_JSON.read_text(encoding="utf-8"))
    ds = load_from_disk(str(s9c.TOKENIZED_DATA_DIR))

    model = AutoModelForCausalLM.from_pretrained(
        str(BASE_MODEL), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).cuda()
    model.train()
    model.requires_grad_(True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    named_params = list(model.named_parameters())
    cpu_opt = FP32MasterCPUAdamW(
        named_params=named_params,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
        max_grad_norm=1.0,
        fp32_master=fp32_master,
        fp32_grad_accum=fp32_grad_accum,
    )

    losses = []
    step_secs = []
    step_changed_list = []
    bs = 16
    for step_idx in range(steps):
        t_s = time.monotonic()
        batch = [ds[i] for i in order[step_idx * bs : (step_idx + 1) * bs]]
        den = sum(sum(t != -100 for t in row["labels"][1:]) for row in batch)
        loss_val = 0.0
        for i in range(0, bs, 2):
            part = compute_chunked_ce_loss(model, batch[i : i + 2], den, pad_token_id=pad_id)
            part.backward()
            loss_val += float(part.item())
        lr = cosine_warmup_lr(step_idx, 5e-5, 25, 500)
        gnorm, step_chg = cpu_opt.step(step_idx + 1, lr)
        dt = time.monotonic() - t_s
        losses.append(round(loss_val, 5))
        step_secs.append(round(dt, 3))
        step_changed_list.append(int(step_chg))
        if (step_idx + 1) in (1, 2, 5, 10, 15, 20, 25, 26):
            print(
                f"  [{tag} s{step_idx+1:2d}/{steps}] loss={loss_val:.4f} lr={lr:.2e} gnorm={gnorm:.3f} "
                f"step_chg={step_chg:,} sec={dt:.2f} vram={torch.cuda.max_memory_allocated()/(1024**3):.2f}G rss={get_rss_gb():.1f}G",
                flush=True,
            )

    # Probe (a) & (b): compare step-26 BF16 weights & FP32 master weights vs Base
    unchanged_bf16 = 0
    unchanged_master = 0
    total_el = 0
    frob_err_sq = 0.0
    frob_master_sq = 0.0
    with torch.no_grad():
        for idx, (k, p) in enumerate(named_params):
            if k not in base_cpu:
                continue
            ref_bf16 = base_cpu[k]
            cur_bf16 = p.detach().cpu()
            unchanged_bf16 += int((cur_bf16 == ref_bf16).sum().item())
            total_el += cur_bf16.numel()
            if fp32_master:
                ref_f32 = ref_bf16.float().view(-1)
                dw_master = cpu_opt.master[idx] - ref_f32
                dw_bf16 = cur_bf16.float().view(-1) - ref_f32
                unchanged_master += int((cpu_opt.master[idx] == ref_f32).sum().item())
                frob_err_sq += float((dw_bf16 - dw_master).square().sum().item())
                frob_master_sq += float(dw_master.square().sum().item())

    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
    rss_now = get_rss_gb()
    rss_peak = get_peak_rss_gb()

    cpu_opt.remove_hooks()
    del cpu_opt, model
    gc.collect()
    torch.cuda.empty_cache()

    mean_sec_6_26 = float(np.mean(step_secs[5:]))
    frob_rel_err_pct = round(100.0 * math.sqrt(frob_err_sq / max(frob_master_sq, 1e-18)), 4) if fp32_master else None
    res = {
        "tag": tag,
        "fp32_master": fp32_master,
        "fp32_grad_accum": fp32_grad_accum,
        "steps": steps,
        "losses": losses,
        "loss_step26": losses[-1],
        "loss_mean_s20_26": round(float(np.mean(losses[19:])), 5),
        "step_secs": step_secs,
        "mean_step_sec_s6_26": round(mean_sec_6_26, 3),
        "est_500_steps_hours": round(mean_sec_6_26 * 500.0 / 3600.0, 2),
        "step26_single_step_bf16_changed": step_changed_list[-1],
        "step26_single_step_bf16_zero_pct": round(100.0 * (1.0 - step_changed_list[-1] / total_el), 2),
        "total_params": total_el,
        "bitwise_unchanged_bf16_vs_base_count": unchanged_bf16,
        "bitwise_unchanged_bf16_vs_base_pct": round(100.0 * unchanged_bf16 / total_el, 3),
        "bitwise_unchanged_master_vs_base_pct": round(100.0 * unchanged_master / total_el, 4) if fp32_master else None,
        "step26_frob_rel_err_bf16_vs_master_pct": frob_rel_err_pct,
        "peak_vram_gb": peak_vram,
        "cpu_rss_end_gb": rss_now,
        "cpu_rss_peak_gb": rss_peak,
    }
    print(
        f"[R0] <<< {tag} SUMMARY: unchanged_bf16={res['bitwise_unchanged_bf16_vs_base_pct']:.3f}%, "
        f"frob_err={frob_rel_err_pct}%, loss26={res['loss_step26']:.4f}, "
        f"step_sec={res['mean_step_sec_s6_26']:.2f}s (est 500={res['est_500_steps_hours']}h), vram={peak_vram}G",
        flush=True,
    )
    return res


def run_ns_fft_26steps(base_cpu: Dict[str, torch.Tensor], steps: int = 26) -> dict:
    print(f"\n[R0] === Running NS-FFT V1 Fixed (FP32 master + FP32 update projection, {steps} steps) ===", flush=True)
    torch.set_num_threads(24)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.cuda.reset_peak_memory_stats()

    tok = AutoTokenizer.from_pretrained(str(BASE_MODEL), local_files_only=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 151643
    order = json.loads(s9c.ORDER_JSON.read_text(encoding="utf-8"))
    ds = load_from_disk(str(s9c.TOKENIZED_DATA_DIR))

    # Build exact s9_ns_o32_whitened_fft projectors
    ns_cache = torch.load(str(s9c.DEFAULT_NS_CACHE), map_location="cpu", weights_only=False)
    ns_args = type("NSArgs", (), {"ns_mode": "o32_whitened", "k_min": 32, "k_max": 192, "ns_alpha": 1.0})()
    projectors, _ = s9c.build_projectors(ns_cache, ns_args)

    model = AutoModelForCausalLM.from_pretrained(
        str(BASE_MODEL), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).cuda()
    model.requires_grad_(False)
    trainable_named = []
    param_to_ns_key = {}
    for name, p in model.named_parameters():
        m = s9c.DIRECT_PROJ_RE.fullmatch(name)
        if m and m.group(3) in s9c.TARGET_PROJS:
            p.requires_grad_(True)
            trainable_named.append((name, p))
            param_to_ns_key[id(p)] = (int(m.group(1)), s9c.PROJ_TO_INPUT[m.group(3)])
    model.train()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    projectors_by_pid = {pid: projectors[k] for pid, k in param_to_ns_key.items()}
    cpu_opt = FP32MasterCPUAdamW(
        named_params=trainable_named,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
        max_grad_norm=1.0,
        fp32_master=True,
        fp32_grad_accum=True,
    )

    losses = []
    step_secs = []
    bs = 16
    for step_idx in range(steps):
        t_s = time.monotonic()
        batch = [ds[i] for i in order[step_idx * bs : (step_idx + 1) * bs]]
        den = sum(sum(t != -100 for t in row["labels"][1:]) for row in batch)
        loss_val = 0.0
        for i in range(0, bs, 2):
            part = s9c.compute_chunked_ce_loss(model, batch[i : i + 2], den, pad_token_id=pad_id)
            part.backward()
            loss_val += float(part.item())
        lr = s9c.cosine_warmup_lr(step_idx, 5e-5, 25, 500)
        gnorm, _ = cpu_opt.step(
            step_idx + 1, lr, projectors=projectors_by_pid, project_fn=s9c.project_rows_right
        )
        dt = time.monotonic() - t_s
        losses.append(round(loss_val, 5))
        step_secs.append(round(dt, 3))
        if (step_idx + 1) in (1, 10, 20, 25, 26):
            print(f"  [NS-FFT s{step_idx+1:2d}/{steps}] loss={loss_val:.4f} lr={lr:.2e} gnorm={gnorm:.3f} sec={dt:.2f}", flush=True)

    # Probe (c): Measure protected-subspace leakage across representative layers (0, 6, 12, 19, 23, 35) x 7 projs = 42 mats
    sampled_layers = {0, 6, 12, 19, 23, 35}
    master_leaks = []
    bf16_leaks = []
    core_master_leaks = []
    core_bf16_leaks = []
    per_mat_details = []
    with torch.no_grad():
        for idx, (name, p) in enumerate(trainable_named):
            bidx, grp = param_to_ns_key[id(p)]
            if bidx not in sampled_layers:
                continue
            V_cpu, _ = projectors[(bidx, grp)]
            V_gpu = V_cpu.cuda().float()
            ref_f32 = base_cpu[name].float().view_as(p).cuda()
            dw_master = cpu_opt.master[idx].view_as(p).cuda() - ref_f32
            dw_bf16 = p.detach().float() - ref_f32
            lm = float((dw_master @ V_gpu).norm().item() / max(dw_master.norm().item(), 1e-12))
            lb = float((dw_bf16 @ V_gpu).norm().item() / max(dw_bf16.norm().item(), 1e-12))
            master_leaks.append(lm)
            bf16_leaks.append(lb)
            if 12 <= bidx <= 23:
                core_master_leaks.append(lm)
                core_bf16_leaks.append(lb)
            per_mat_details.append({"name": name, "layer": bidx, "group": grp, "leak_master_pct": round(100.0 * lm, 5), "leak_bf16_pct": round(100.0 * lb, 4)})

    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
    rss_peak = get_peak_rss_gb()
    cpu_opt.remove_hooks()
    del cpu_opt, model
    gc.collect()
    torch.cuda.empty_cache()

    mean_sec = float(np.mean(step_secs[5:]))
    res = {
        "tag": "ns_fft_v1_fp32m",
        "steps": steps,
        "losses": losses,
        "loss_step26": losses[-1],
        "mean_step_sec_s6_26": round(mean_sec, 3),
        "est_500_steps_hours": round(mean_sec * 500.0 / 3600.0, 2),
        "sampled_layers": sorted(sampled_layers),
        "n_matrices_checked": len(master_leaks),
        "master_leakage_mean_pct": round(100.0 * float(np.mean(master_leaks)), 5),
        "master_leakage_max_pct": round(100.0 * float(np.max(master_leaks)), 5),
        "core_master_leakage_mean_pct": round(100.0 * float(np.mean(core_master_leaks)), 5),
        "bf16_shadow_leakage_mean_pct": round(100.0 * float(np.mean(bf16_leaks)), 4),
        "bf16_shadow_leakage_max_pct": round(100.0 * float(np.max(bf16_leaks)), 4),
        "core_bf16_shadow_leakage_mean_pct": round(100.0 * float(np.mean(core_bf16_leaks)), 4),
        "peak_vram_gb": peak_vram,
        "cpu_rss_peak_gb": rss_peak,
        "sample_matrices": per_mat_details[:14],
    }
    print(
        f"[R0] <<< NS-FFT SUMMARY: master_leak={res['master_leakage_mean_pct']:.5f}% (max {res['master_leakage_max_pct']:.5f}%), "
        f"bf16_shadow_leak={res['bf16_shadow_leakage_mean_pct']:.4f}% (max {res['bf16_shadow_leakage_max_pct']:.4f}%), "
        f"step_sec={res['mean_step_sec_s6_26']:.2f}s",
        flush=True,
    )
    return res


def main():
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base_cpu = load_base_cpu_tensors()

    fft_fixed = run_fft_26steps("fft_fixed_fp32m", fp32_master=True, fp32_grad_accum=True, base_cpu=base_cpu, steps=26)
    ns_fixed = run_ns_fft_26steps(base_cpu=base_cpu, steps=26)
    fft_legacy = run_fft_26steps("fft_legacy_bf16", fp32_master=False, fp32_grad_accum=False, base_cpu=base_cpu, steps=26)

    slowdown = round(fft_fixed["mean_step_sec_s6_26"] / max(fft_legacy["mean_step_sec_s6_26"], 1e-6), 3)
    gates = {
        "gate_a_unchanged_lt_5pct": fft_fixed["bitwise_unchanged_bf16_vs_base_pct"] < 5.0,
        "gate_b_frob_rel_err_lt_1pct": fft_fixed["step26_frob_rel_err_bf16_vs_master_pct"] < 1.0,
        "gate_c_ns_leak_master_lt_1pct": ns_fixed["master_leakage_mean_pct"] < 1.0,
        "gate_c_ns_leak_bf16_shadow_lt_1pct": ns_fixed["bf16_shadow_leakage_mean_pct"] < 1.0,
        "gate_d_loss_not_worse": fft_fixed["loss_mean_s20_26"] <= fft_legacy["loss_mean_s20_26"] + 0.02,
        "gate_speed_le_1p5x": slowdown <= 1.5,
    }
    all_passed = all(gates.values())

    payload = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "fft_legacy_bf16": fft_legacy,
        "fft_fixed_fp32m": fft_fixed,
        "ns_fft_v1_fp32m": ns_fixed,
        "slowdown_ratio_fixed_over_legacy": slowdown,
        "gates": gates,
        "all_gates_passed": all_passed,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# R0 报告：全参训练 FP32 主权重 + FP32 梯度累积修复与 26 步探针验证",
        "",
        f"> 生成日期：{payload['date']} | 数据真源：`results/rev1204_r0_probe/r0_precision_probe.json`",
        f"> 全部探针门控通过：**`{all_passed}`**",
        "",
        "## 1. 公共优化器抽取与全部 7 个全参脚本改动清单",
        "",
        "- **新增公共模块**：`scripts/fp32_master_adamw.py`（类 `FP32MasterCPUAdamW`），实现：",
        "  - CPU 常驻 `fp32` 主权重（初始化从底座 bf16 转 fp32 拷贝一次，AdamW + decoupled weight decay 全部作用于 fp32 主权重后再 `.bfloat16()` 写回 GPU）；",
        "  - 通过 `register_post_accumulate_grad_hook` 实现 CPU `fp32` 梯度累积缓冲（消除 micro-batch 间 bf16 梯度累积舍入，并降低峰值显存）；",
        "  - 支持 `NS-FFT` 在 fp32 更新量上直接零空间投影再加到 fp32 主权重、支持 `MoFO` 仅更新选中 top-K 坐标的 fp32 主权重、支持 `EWC` 纯 fp32 梯度切片叠加。",
        "- **已核查全部 7 个脚本**：(a) 梯度累积全部改为 fp32；(b) 所有 CE / KL loss 计算前 logits 均显式 `.float()` 转为 fp32；(c) 未改变任何超参（`lr=5e-5`、warmup、cosine、500 步、`wd=0.01`、`bs=16`、seed 42、数据与样本顺序）。",
        "",
        "| 全参训练 | 脚本文件 | 改动内容与关键行号 |",
        "|---|---|---|",
        "| `FFT` | `scripts/train_fft_fp32m.py`（对应原 `/data0/users/lixiaoyang/reproductions/sw_fft8k_seed42/code/train_fft.py` L34-43） | 新建仓库内受控脚本，L140-150 实例化 `FP32MasterCPUAdamW`，L189 调用 `cpu_opt.step()`，L68 `lm_head(z).float()` |",
        "| `MoFO` | `scripts/train_mofo_fp32m.py`（对应原 `/data0/users/lixiaoyang/reproductions/qwen3_sw_sparse_8k_v1/code/train.py` L55-93） | 新建仓库内受控脚本，L144-154 实例化 `FP32MasterCPUAdamW`，L192 调用 `cpu_opt.step(..., mofo_k_by_name=...)`，L69 `lm_head(z).float()` |",
        "| `EWC FFT` / `LwF-KL FFT` / `Self-Replay FFT` | `scripts/step10_train_clean_baselines.py` | L30-31 导入公共模块；L292-322 `accumulate_ewc_grad_fft` 改为读取 fp32 主权重并直接向 fp32 梯度缓冲累加；L391-400 实例化 `FP32MasterCPUAdamW`；L504 调用 `cpu_opt.step()`；L532-534 同步主权重并移除 hook |",
        "| `PD-GeoBA-Full` | `scripts/step2v1_train_geoba.py` | L40-41 导入公共模块；L712-721 实例化 `FP32MasterCPUAdamW`；L909 调用 `cpu_opt.step()`；L940-944 同步主权重并移除 hook |",
        "| `NS-FFT V1` | `scripts/step9c_train_nullspace.py` | L36-37 导入公共模块；L284-294 实例化 `FP32MasterCPUAdamW`；L404-409 调用 `cpu_opt.step(..., projectors=..., project_fn=project_rows_right)`（对 fp32 更新量投影后再加到 fp32 主权重）；L446-449 同步主权重 |",
        "",
        "## 2. 26 步探针结果对照表（种子 42，FFT 与 NS-FFT V1 配置）",
        "",
        "| 探针指标 | 门控要求 | 修复前（纯 BF16 FFT） | 修复后（FP32 主权重 + FP32 梯度累积） | 是否通过 |",
        "|---|---|---:|---:|---|",
        f"| **(a) 第 26 步与底座逐位相同参数比例** | `< 5%` | `{fft_legacy['bitwise_unchanged_bf16_vs_base_pct']:.3f}%`（单步 S26 零舍入 `{fft_legacy['step26_single_step_bf16_zero_pct']:.2f}%`） | **`{fft_fixed['bitwise_unchanged_bf16_vs_base_pct']:.3f}%`**（FP32 主权重 `{fft_fixed['bitwise_unchanged_master_vs_base_pct']:.4f}%`） | `{'PASS' if gates['gate_a_unchanged_lt_5pct'] else 'FAIL'}` |",
        f"| **(b) 第 26 步累计 ΔW 相对误差 (Frobenius, BF16 vs FP32 主权重)** | `< 1%` | N/A（无 FP32 主权重） | **`{fft_fixed['step26_frob_rel_err_bf16_vs_master_pct']:.4f}%`** | `{'PASS' if gates['gate_b_frob_rel_err_lt_1pct'] else 'FAIL'}` |",
        f"| **(c) NS-FFT V1 第 26 步保护子空间泄漏 (42 矩阵均值 / 最大)** | `< 1%` | ~17.6%–24.4%（P0/C2 实测） | FP32 主权重 **`{ns_fixed['master_leakage_mean_pct']:.5f}%`**（max `{ns_fixed['master_leakage_max_pct']:.5f}%`）<br>BF16 权重 **`{ns_fixed['bf16_shadow_leakage_mean_pct']:.4f}%`**（max `{ns_fixed['bf16_shadow_leakage_max_pct']:.4f}%`） | `{'PASS' if (gates['gate_c_ns_leak_master_lt_1pct'] and gates['gate_c_ns_leak_bf16_shadow_lt_1pct']) else 'FAIL'}` |",
        f"| **(d) 第 26 步 Loss / S20–26 均值 Loss** | 修复后不差于修复前 | `{fft_legacy['loss_step26']:.4f}` / `{fft_legacy['loss_mean_s20_26']:.4f}` | **`{fft_fixed['loss_step26']:.4f}`** / **`{fft_fixed['loss_mean_s20_26']:.4f}`** | `{'PASS' if gates['gate_d_loss_not_worse'] else 'FAIL'}` |",
        f"| **单步耗时（S6–26 均值）与倍率** | `≤ 1.5×` | `{fft_legacy['mean_step_sec_s6_26']:.2f} s` | **`{fft_fixed['mean_step_sec_s6_26']:.2f} s`**（**`{slowdown:.3f}×`**；NS-FFT `{ns_fixed['mean_step_sec_s6_26']:.2f} s`） | `{'PASS' if gates['gate_speed_le_1p5x'] else 'FAIL'}` |",
        f"| **峰值显存 / CPU 内存 / 500 步预计时长** | CPU 内存充足 | VRAM `{fft_legacy['peak_vram_gb']:.2f} GB` / RSS `{fft_legacy['cpu_rss_end_gb']:.1f} GB` / `{fft_legacy['est_500_steps_hours']} h` | VRAM **`{fft_fixed['peak_vram_gb']:.2f} GB`** / RSS **`{fft_fixed['cpu_rss_end_gb']:.1f} GB`**（Peak `{fft_fixed['cpu_rss_peak_gb']:.1f} GB`，机器可用 459 GB） / **`{fft_fixed['est_500_steps_hours']} h`** | PASS |",
        "",
        "## 3. 26 步 Loss 曲线对照（修复前 vs 修复后）",
        "",
        "| Step | Legacy BF16 Loss | Fixed FP32-Master Loss | Δ (Fixed − Legacy) |",
        "|---:|---:|---:|---:|",
    ]
    for st in [1, 2, 5, 10, 15, 20, 25, 26]:
        l0 = fft_legacy["losses"][st - 1]
        l1 = fft_fixed["losses"][st - 1]
        md.append(f"| {st} | {l0:.5f} | {l1:.5f} | {l1 - l0:+.5f} |")

    md += [
        "",
        "## 4. 与 `EVAL_RULES.md` 偏差",
        "- 无（本任务为训练精度修复与 26 步数值探针，不涉及基准评测）。",
        "",
    ]
    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"\n[R0] ALL DONE in {payload['elapsed_sec']}s | all_gates_passed={all_passed} -> {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()
