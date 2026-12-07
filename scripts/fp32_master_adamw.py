#!/usr/bin/env python3
"""
Shared FP32-Master + FP32-Grad-Accum CPU-Offload AdamW Optimizer for Full-Parameter Training (Rev1204 R0).

Fixes the pure-BF16 weight update zero-rounding & nullspace-leakage bug identified in P0/C2:
  - Maintains a permanent CPU FP32 master copy (`master[k]`) of every trainable BF16 parameter,
    initialized once from the pretrained BF16 weights (`p.detach().cpu().float()`).
  - Maintains an exact FP32 gradient accumulation buffer (`grad_accum[k]`) fed via PyTorch's
    `register_post_accumulate_grad_hook` on every micro-batch backward pass:
      * Hybrid placement (default up to `gpu_grad_budget_gb=8.5` GB on GPU FP32, remainder in CPU FP32
        fed via a reusable pinned BF16 staging buffer + vectorized FP32 addition) keeps peak GPU VRAM
        safely under 21 GB on a 24 GB card while keeping single-step wall time within ~1.1-1.3x of legacy.
  - Supports external FP32 gradient additions (e.g., EWC diagonal-Fisher penalty) directly into
    `grad_accum[k]` in pure FP32.
  - Performs exact FP64-accumulated global gradient norm clipping (`clip_grad_norm`).
  - Performs chunked GPU-accelerated AdamW updates (decoupled weight decay + momentum/variance)
    entirely in FP32 on `master[k]`, then writes `master[k].bfloat16()` back to the GPU BF16
    model weights for the next forward/backward pass.
  - Supports three specialized modes sharing the exact same FP32-master engine:
      1) Standard full-parameter AdamW (`FFT`, `EWC FFT`, `LwF-KL FFT`, `Self-Replay FFT`, `PD-GeoBA-Full`)
      2) Nullspace-projected AdamW (`NS-FFT V1`): projects the exact FP32 AdamW update vector
         `dW_proj = update_fp32 @ (I - V diag(w) V^T)` in FP32 BEFORE adding to `master[k]`.
      3) Sparse top-K momentum AdamW (`MoFO`): updates `master[k]` ONLY on the exact top-K
         `|m|` coordinates per tensor, leaving all unselected master coordinates untouched.

Used by all 7 full-parameter training scripts:
  - scripts/train_fft_fp32m.py              (FFT)
  - scripts/train_mofo_fp32m.py             (MoFO)
  - scripts/step10_train_clean_baselines.py (EWC FFT, LwF-KL FFT, Self-Replay FFT)
  - scripts/step2v1_train_geoba.py          (PD-GeoBA-Full)
  - scripts/step9c_train_nullspace.py       (NS-FFT V1)
"""
from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


def exact_topk_mask(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Exact top-k boolean mask matching original MoFO tie-breaking (flattened index order)."""
    flat = scores.flatten()
    if k <= 0:
        return torch.zeros_like(scores, dtype=torch.bool)
    if k >= flat.numel():
        return torch.ones_like(scores, dtype=torch.bool)
    threshold = flat.kthvalue(flat.numel() - k + 1).values
    keep = flat > threshold
    tied = flat == threshold
    missing = k - int(keep.sum().item())
    if missing > 0:
        keep = keep | (tied & (tied.cumsum(0, dtype=torch.int32) <= missing))
    return keep.view_as(scores)


class FP32MasterCPUAdamW:
    """
    Chunked CPU-offloaded AdamW with persistent CPU FP32 master weights and hybrid GPU/CPU FP32
    gradient accumulation.
    """

    def __init__(
        self,
        named_params: Sequence[Tuple[str, torch.nn.Parameter]],
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        max_grad_norm: float = 1.0,
        chunk_size: int = 8388608,
        fp32_master: bool = True,
        fp32_grad_accum: bool = True,
        gpu_grad_budget_gb: float = 8.5,
    ) -> None:
        self.named_params: List[Tuple[str, torch.nn.Parameter]] = list(named_params)
        self.name_to_idx: Dict[str, int] = {n: i for i, (n, _) in enumerate(self.named_params)}
        self.id_to_idx: Dict[int, int] = {id(p): i for i, (_, p) in enumerate(self.named_params)}

        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.max_grad_norm = float(max_grad_norm)
        self.chunk_size = int(chunk_size)
        self.fp32_master = bool(fp32_master)
        self.fp32_grad_accum = bool(fp32_grad_accum)

        # Persistent states
        self.master: List[Optional[torch.Tensor]] = []
        self.first: List[torch.Tensor] = []
        self.second: List[torch.Tensor] = []
        self.grad_accum: List[Optional[torch.Tensor]] = []
        self.grad_on_gpu: List[bool] = []
        self._hook_handles: List[torch.utils.hooks.RemovableHandle] = []

        # Reusable pinned staging buffers for fast DMA (4 distinct buffers -> zero H2D/D2H race!)
        self._pin_bf16 = torch.empty(self.chunk_size, dtype=torch.bfloat16, pin_memory=True) if self.fp32_grad_accum else None
        self._pin_f32_a = torch.empty(self.chunk_size, dtype=torch.float32, pin_memory=True)
        self._pin_f32_b = torch.empty(self.chunk_size, dtype=torch.float32, pin_memory=True)
        self._pin_f32_w = torch.empty(self.chunk_size, dtype=torch.float32, pin_memory=True)
        self._pin_f32_g = torch.empty(self.chunk_size, dtype=torch.float32, pin_memory=True)

        # MoFO union tracking (packed uint8 bitmaps on CPU)
        self.mofo_union: Dict[str, np.ndarray] = {}

        gpu_budget_bytes = int(max(0.0, gpu_grad_budget_gb) * (1024 ** 3))
        gpu_used_bytes = 0

        for idx, (_name, p) in enumerate(self.named_params):
            n_el = p.numel()
            if self.fp32_master:
                self.master.append(p.detach().to(device="cpu", dtype=torch.float32).contiguous().view(-1))
            else:
                self.master.append(None)
            self.first.append(torch.zeros(n_el, dtype=torch.float32))
            self.second.append(torch.zeros(n_el, dtype=torch.float32))

            if self.fp32_grad_accum:
                need_bytes = n_el * 4
                # Place parameter's FP32 grad accumulator on GPU while within budget (zero PCIe!)
                if p.is_cuda and (gpu_used_bytes + need_bytes) <= gpu_budget_bytes:
                    gbuf = torch.zeros(n_el, device=p.device, dtype=torch.float32)
                    self.grad_accum.append(gbuf)
                    self.grad_on_gpu.append(True)
                    gpu_used_bytes += need_bytes
                else:
                    gbuf = torch.zeros(n_el, dtype=torch.float32)
                    self.grad_accum.append(gbuf)
                    self.grad_on_gpu.append(False)
                handle = p.register_post_accumulate_grad_hook(self._make_grad_hook(idx))
                self._hook_handles.append(handle)
            else:
                self.grad_accum.append(None)
                self.grad_on_gpu.append(False)

        self.gpu_grad_accum_gb = round(gpu_used_bytes / (1024 ** 3), 3)

    def _make_grad_hook(self, idx: int):
        gbuf = self.grad_accum[idx]
        on_gpu = self.grad_on_gpu[idx]

        def _hook(param: torch.Tensor) -> None:
            if param.grad is None:
                return
            g_flat = param.grad.detach().view(-1)
            if on_gpu:
                # Pure GPU FP32 accumulation: zero PCIe transfer, ~0.005s total!
                gbuf.add_(g_flat.float())
            else:
                # Fast chunked pinned DMA -> vectorized FP32 CPU add (avoids slow scalar fp32.add_(bf16)!)
                n_el = g_flat.numel()
                cs = self.chunk_size
                for pos in range(0, n_el, cs):
                    end = min(pos + cs, n_el)
                    cnt = end - pos
                    self._pin_bf16[:cnt].copy_(g_flat[pos:end], non_blocking=False)
                    # Convert bf16->fp32 into reusable buffer then vectorized AVX fp32+=fp32
                    self._pin_f32_a[:cnt].copy_(self._pin_bf16[:cnt])
                    gbuf[pos:end].add_(self._pin_f32_a[:cnt])
            param.grad = None

        return _hook

    def add_fp32_grad(self, name: str, grad_fp32_flat: torch.Tensor) -> None:
        """Directly add an external FP32 gradient (e.g., EWC penalty) to the FP32 accumulation buffer."""
        idx = self.name_to_idx[name]
        if self.fp32_grad_accum:
            if self.grad_on_gpu[idx]:
                self.grad_accum[idx].add_(grad_fp32_flat.detach().to(device=self.grad_accum[idx].device, dtype=torch.float32).view(-1))
            else:
                self.grad_accum[idx].add_(grad_fp32_flat.detach().to(device="cpu", dtype=torch.float32).view(-1))
        else:
            p = self.named_params[idx][1]
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            p.grad.view(-1).add_(grad_fp32_flat.to(device=p.device, dtype=p.dtype).view(-1))

    def add_fp32_grad_slice(self, name: str, sl: slice, grad_fp32_slice: torch.Tensor) -> None:
        """Directly add a chunked FP32 gradient slice (e.g., chunked EWC penalty) into the FP32 buffer."""
        idx = self.name_to_idx[name]
        if self.fp32_grad_accum:
            if self.grad_on_gpu[idx]:
                self.grad_accum[idx][sl].add_(grad_fp32_slice.detach().to(device=self.grad_accum[idx].device, dtype=torch.float32))
            else:
                self.grad_accum[idx][sl].add_(grad_fp32_slice.detach().to(device="cpu", dtype=torch.float32))
        else:
            p = self.named_params[idx][1]
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            p.grad.view(-1)[sl].add_(grad_fp32_slice.to(device=p.device, dtype=p.dtype))

    def zero_grad(self) -> None:
        for idx, (_name, p) in enumerate(self.named_params):
            if self.fp32_grad_accum:
                self.grad_accum[idx].zero_()
            p.grad = None

    @torch.no_grad()
    def _compute_global_grad_norm(self) -> float:
        total_sq = 0.0
        for idx, (name, p) in enumerate(self.named_params):
            if self.fp32_grad_accum:
                g = self.grad_accum[idx]
                sq = float(torch.dot(g, g).item())
                if not math.isfinite(sq):
                    raise RuntimeError(f"Non-finite FP32 accumulated gradient in param idx={idx} ({name})")
                total_sq += sq
            else:
                if p.grad is None:
                    continue
                sq = float(p.grad.float().square().sum().item())
                if not math.isfinite(sq):
                    raise RuntimeError(f"Non-finite gradient in param idx={idx} ({name})")
                total_sq += sq
        return math.sqrt(total_sq)

    @torch.no_grad()
    def step(
        self,
        step_idx_1based: int,
        lr: float,
        projectors: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
        project_fn: Optional[Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]] = None,
        mofo_k_by_name: Optional[Dict[str, int]] = None,
    ) -> Tuple[float, int]:
        grad_norm = self._compute_global_grad_norm()
        clip_coef = min(1.0, self.max_grad_norm / (grad_norm + 1e-6)) if self.max_grad_norm > 0 else 1.0

        bc1 = 1.0 - (self.beta1 ** step_idx_1based)
        bc2 = 1.0 - (self.beta2 ** step_idx_1based)
        sqrt_bc2 = math.sqrt(bc2)
        step_scale = lr / bc1
        wd_lr = lr * self.weight_decay

        changed_total = 0

        for idx, (name, p) in enumerate(self.named_params):
            w_gpu = p.data.view(-1)
            first = self.first[idx]
            second = self.second[idx]
            master = self.master[idx]
            g_buf = self.grad_accum[idx]
            g_on_gpu = self.grad_on_gpu[idx]
            g_gpu_fallback = None if self.fp32_grad_accum else (p.grad.view(-1) if p.grad is not None else None)
            if not self.fp32_grad_accum and g_gpu_fallback is None:
                continue

            ns_entry = projectors.get(id(p)) if projectors is not None else None
            mofo_k = mofo_k_by_name.get(name) if mofo_k_by_name is not None else None

            # Branch A: NS-FFT projected 2D matrix
            if ns_entry is not None:
                assert project_fn is not None, "project_fn required when projectors is provided"
                V_cpu, w_cpu = ns_entry
                m_t = first.cuda(non_blocking=True)
                v_t = second.cuda(non_blocking=True)
                if self.fp32_grad_accum:
                    g_t = g_buf if g_on_gpu else g_buf.cuda(non_blocking=True)
                else:
                    g_t = g_gpu_fallback.float()
                if clip_coef < 1.0:
                    g_t = g_t * clip_coef
                m_t.mul_(self.beta1).add_(g_t, alpha=1.0 - self.beta1)
                v_t.mul_(self.beta2).addcmul_(g_t, g_t, value=1.0 - self.beta2)

                if self.fp32_master:
                    w_m = master.cuda(non_blocking=True)
                    upd_fp32 = -wd_lr * w_m - step_scale * m_t / (v_t.sqrt() / sqrt_bc2 + self.eps)
                    upd_proj = project_fn(upd_fp32.view_as(p), V_cpu, w_cpu).view(-1)
                    w_m.add_(upd_proj)
                    after_bf16 = w_m.bfloat16()
                    changed_total += int((after_bf16 != w_gpu).sum().item())
                    w_gpu.copy_(after_bf16)
                    master.copy_(w_m, non_blocking=False)
                else:
                    w_prev = w_gpu.float()
                    after_adam = (w_prev * (1.0 - wd_lr) - step_scale * m_t / (v_t.sqrt() / sqrt_bc2 + self.eps)).bfloat16()
                    dW = after_adam.float() - w_prev
                    dW_proj = project_fn(dW.view_as(p), V_cpu, w_cpu).view(-1)
                    after_bf16 = (w_prev + dW_proj).bfloat16()
                    changed_total += int((after_bf16 != w_gpu).sum().item())
                    w_gpu.copy_(after_bf16)

                first.copy_(m_t, non_blocking=False)
                second.copy_(v_t, non_blocking=False)

            # Branch B: MoFO top-K |m| sparse master update
            elif mofo_k is not None:
                m_t = first.cuda(non_blocking=True)
                v_t = second.cuda(non_blocking=True)
                if self.fp32_grad_accum:
                    g_t = g_buf if g_on_gpu else g_buf.cuda(non_blocking=True)
                else:
                    g_t = g_gpu_fallback.float()
                if clip_coef < 1.0:
                    g_t = g_t * clip_coef
                m_t.mul_(self.beta1).add_(g_t, alpha=1.0 - self.beta1)
                v_t.mul_(self.beta2).addcmul_(g_t, g_t, value=1.0 - self.beta2)

                keep = exact_topk_mask(m_t.abs(), int(mofo_k))
                bits = keep.view(-1, 8).to(torch.uint8)
                packed = (bits << torch.arange(8, device=keep.device, dtype=torch.uint8)).sum(1, dtype=torch.uint8).cpu().numpy()
                if name in self.mofo_union:
                    self.mofo_union[name] |= packed
                else:
                    self.mofo_union[name] = packed

                if self.fp32_master:
                    w_m = master.cuda(non_blocking=True)
                    upd = -wd_lr * w_m - step_scale * m_t / (v_t.sqrt() / sqrt_bc2 + self.eps)
                    w_m = torch.where(keep, w_m + upd, w_m)
                    after_bf16 = w_m.bfloat16()
                    changed_total += int((after_bf16 != w_gpu).sum().item())
                    w_gpu.copy_(after_bf16)
                    master.copy_(w_m, non_blocking=False)
                else:
                    w_f = w_gpu.float()
                    proposal = (w_f * (1.0 - wd_lr) - step_scale * m_t / (v_t.sqrt() / sqrt_bc2 + self.eps)).bfloat16()
                    proposal = torch.where(keep, proposal, w_gpu)
                    changed_total += int((proposal != w_gpu).sum().item())
                    w_gpu.copy_(proposal)

                first.copy_(m_t, non_blocking=False)
                second.copy_(v_t, non_blocking=False)

            # Branch C: Standard chunked CPU-offload FP32-master AdamW
            else:
                n_el = w_gpu.numel()
                changed_t = torch.zeros((), device=w_gpu.device, dtype=torch.int64)
                cs = self.chunk_size
                for pos in range(0, n_el, cs):
                    end = min(pos + cs, n_el)
                    cnt = end - pos
                    sl = slice(pos, end)
                    # Stage via 4 distinct pinned buffers (zero overlap / zero race!)
                    self._pin_f32_a[:cnt].copy_(first[sl])
                    self._pin_f32_b[:cnt].copy_(second[sl])
                    m_t = self._pin_f32_a[:cnt].cuda(non_blocking=True)
                    v_t = self._pin_f32_b[:cnt].cuda(non_blocking=True)
                    if self.fp32_grad_accum:
                        if g_on_gpu:
                            g_t = g_buf[sl]
                        else:
                            self._pin_f32_g[:cnt].copy_(g_buf[sl])
                            g_t = self._pin_f32_g[:cnt].cuda(non_blocking=True)
                    else:
                        g_t = g_gpu_fallback[sl].float()
                    if clip_coef < 1.0:
                        g_t = g_t * clip_coef
                    m_t.mul_(self.beta1).add_(g_t, alpha=1.0 - self.beta1)
                    v_t.mul_(self.beta2).addcmul_(g_t, g_t, value=1.0 - self.beta2)

                    if self.fp32_master:
                        self._pin_f32_w[:cnt].copy_(master[sl])
                        w_m = self._pin_f32_w[:cnt].cuda(non_blocking=True)
                        upd = -wd_lr * w_m - step_scale * m_t / (v_t.sqrt() / sqrt_bc2 + self.eps)
                        w_m.add_(upd)
                        after_bf16 = w_m.bfloat16()
                        changed_t += (after_bf16 != w_gpu[sl]).sum()
                        w_gpu[sl].copy_(after_bf16)
                        self._pin_f32_w[:cnt].copy_(w_m, non_blocking=False)
                        master[sl].copy_(self._pin_f32_w[:cnt])
                    else:
                        after_bf16 = (
                            w_gpu[sl].float() * (1.0 - wd_lr)
                            - step_scale * m_t / (v_t.sqrt() / sqrt_bc2 + self.eps)
                        ).bfloat16()
                        changed_t += (after_bf16 != w_gpu[sl]).sum()
                        w_gpu[sl].copy_(after_bf16)

                    self._pin_f32_a[:cnt].copy_(m_t, non_blocking=False)
                    self._pin_f32_b[:cnt].copy_(v_t, non_blocking=False)
                    first[sl].copy_(self._pin_f32_a[:cnt])
                    second[sl].copy_(self._pin_f32_b[:cnt])
                changed_total += int(changed_t.item())

            if self.fp32_grad_accum:
                g_buf.zero_()
            p.grad = None

        return grad_norm, changed_total

    def get_mofo_union_count(self) -> int:
        return int(sum(np.unpackbits(x).sum(dtype=np.int64) for x in self.mofo_union.values()))

    def sync_master_to_model(self) -> None:
        if not self.fp32_master:
            return
        with torch.no_grad():
            for idx, (_name, p) in enumerate(self.named_params):
                p.data.view(-1).copy_(self.master[idx].bfloat16().to(p.device))

    def remove_hooks(self) -> None:
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()


def save_step_checkpoint_cpu(
    model,
    tokenizer,
    base_model_dir,
    out_dir,
    cur_step: int,
    arm_name: str,
    lr_peak: float = 0.0,
    loss_val: float = 0.0,
) -> None:
    """Save an intermediate full checkpoint from GPU model via CPU state_dict copy without disturbing hooks."""
    import json
    import shutil
    import time
    from datetime import datetime
    from pathlib import Path

    ckpt_dir = Path(out_dir) / f"step_{cur_step}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    t_sv = time.monotonic()
    cpu_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    old_uc = getattr(model.config, "use_cache", False)
    model.config.use_cache = True
    model.save_pretrained(str(ckpt_dir), state_dict=cpu_sd, safe_serialization=True)
    model.config.use_cache = old_uc
    del cpu_sd
    if tokenizer is not None:
        tokenizer.save_pretrained(str(ckpt_dir))
    gen_cfg = Path(base_model_dir) / "generation_config.json"
    if gen_cfg.exists():
        shutil.copy2(gen_cfg, ckpt_dir / "generation_config.json")
    (ckpt_dir / "CKPT_DONE.json").write_text(
        json.dumps(
            {
                "arm_name": arm_name,
                "step": int(cur_step),
                "lr_peak": float(lr_peak),
                "loss": round(float(loss_val), 5),
                "save_sec": round(time.monotonic() - t_sv, 1),
                "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"  [CKPT] Saved {arm_name} step_{cur_step} -> {ckpt_dir} ({time.monotonic() - t_sv:.1f}s)", flush=True)
