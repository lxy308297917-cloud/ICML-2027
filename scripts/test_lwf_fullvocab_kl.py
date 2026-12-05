#!/usr/bin/env python3
"""CPU unit test for full-vocabulary student log_softmax LwF-KL fix."""
import torch
import torch.nn.functional as F


def main():
    torch.manual_seed(42)
    B, V, K, T = 16, 4096, 128, 1.5
    t_logits = torch.randn(B, V) / T
    s_logits_base = t_logits.clone()
    # Perturb student heavily OUTSIDE teacher top-K (simulating probability leakage)
    top_vals, top_idx = torch.topk(t_logits, k=K, dim=-1)
    p_t = F.softmax(top_vals, dim=-1)  # supported on top-K, sum=1, 0 outside top-K

    mask_top = torch.zeros(B, V, dtype=torch.bool)
    mask_top.scatter_(1, top_idx, True)
    s_logits = s_logits_base.clone()
    s_logits[~mask_top] += 4.0  # huge leakage outside teacher top-K
    s_logits.requires_grad_(True)

    # 1. Fixed implementation: full-vocab log_softmax, gather at teacher top-K
    log_p_s_full = F.log_softmax(s_logits, dim=-1)
    log_p_s_top = torch.gather(log_p_s_full, dim=-1, index=top_idx)
    log_p_t = torch.log(p_t.clamp_min(1e-12))
    kl_fixed = (T * T) * (p_t * (log_p_t - log_p_s_top)).sum(dim=-1).mean()
    kl_fixed.backward()
    grad_fixed = s_logits.grad.detach().clone()

    # 2. Naive dense full-vocab reference KL(p_t_dense || p_s_full)
    p_t_dense = torch.zeros(B, V)
    p_t_dense.scatter_(1, top_idx, p_t)
    kl_dense = (T * T) * (p_t_dense * (torch.log(p_t_dense.clamp_min(1e-12)) - log_p_s_full.detach())).sum(dim=-1).mean()

    # 3. Old buggy implementation: truncated log_softmax inside top-K only
    s_logits_old = s_logits.detach().clone().requires_grad_(True)
    s_top_old = torch.gather(s_logits_old, dim=-1, index=top_idx)
    kl_old = (T * T) * (p_t * (log_p_t - F.log_softmax(s_top_old, dim=-1))).sum(dim=-1).mean()
    kl_old.backward()
    grad_old = s_logits_old.grad.detach().clone()

    err_vs_dense = float((kl_fixed.detach() - kl_dense).abs().item())
    out_grad_norm_fixed = float(grad_fixed[~mask_top].norm().item())
    out_grad_norm_old = float(grad_old[~mask_top].norm().item())

    out_grad_l1_fixed = float(grad_fixed[~mask_top].abs().sum().item())
    out_grad_l1_old = float(grad_old[~mask_top].abs().sum().item())

    assert err_vs_dense < 1e-5, f"Dense mismatch: {err_vs_dense}"
    assert float(kl_fixed.item()) > 0.0, "KL must be strictly positive under leakage"
    assert out_grad_l1_fixed > 1.0, f"Expected substantial out-of-top-K L1 grad, got {out_grad_l1_fixed}"
    assert out_grad_l1_old == 0.0, f"Expected 0 out-of-top-K grad in old formula, got {out_grad_l1_old}"

    print(
        f"PASS | kl_fixed={kl_fixed.item():.6f} | kl_dense={kl_dense.item():.6f} | "
        f"err_vs_dense={err_vs_dense:.2e} | kl_old(blind)={kl_old.item():.6f} | "
        f"out_topk_L1_fixed={out_grad_l1_fixed:.4f} | out_topk_L1_old={out_grad_l1_old:.4f}"
    )


if __name__ == "__main__":
    main()
