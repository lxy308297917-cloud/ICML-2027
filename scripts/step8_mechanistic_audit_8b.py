#!/usr/bin/env python3
"""
Step 8 Generalized Mechanistic Analysis Suite for Large Models (Qwen3-8B & Llama-3.1-8B-Instruct):
  1. Auto-Core Diagnosis (EN-SW FLORES parallel + strictly disjoint non-parallel split-half)
  2. Proposition 1 Empirical Perturbation Gain L_C^{emp} (isotropic & top-16 semantic subspace)
  3. Held-Out Belebele-EN (N=64) Prefix Audit:
       - Full-Prefix vs Non-BOS Prefix (tokens 1..T-2) vs Answer-Slot Drift
       - Norm-Scale Core Amplification Ratio (Frozen vs Unfrozen checkpoints)
       - Final RMSNorm Empirical Local Gain L_norm
       - Logit Choice Margin & Accuracy
  4. Post-SFT Geometric Closure across ALL checkpoints of the model:
       - Layerwise O_32(SW_ft -> Base-EN), Raw Cosine, Centered Cosine, Unbiased Linear CKA
"""

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
FLORES_DIR = Path("/data1/lixiaoyang/datasets/flores200-meta-20261031/flores200_dataset/dev")
BELEBELE_EN = Path("/data0/users/lixiaoyang/reproductions/s3_functional_space_20261116/inputs/belebele/eng_Latn.jsonl")
EN_RAW_JSONL = Path("/data0/users/lixiaoyang/reproductions/en_sw_paired_lora8k/inputs/en_train.jsonl")


def _top_k_right_sv(xc: np.ndarray, k_eff: int) -> np.ndarray:
    n, d = xc.shape
    if n <= d:
        evals, evecs = np.linalg.eigh(xc @ xc.T)
        order = np.argsort(evals)[::-1][:k_eff]
        return (evecs[:, order].T @ xc) / np.sqrt(np.maximum(evals[order], 1e-24))[:, None]
    return np.linalg.svd(xc, full_matrices=False)[2][:k_eff]


def compute_subspace_overlap(x: np.ndarray, y: np.ndarray, k: int = 32) -> float:
    xc = x.astype(np.float64) - x.mean(axis=0, keepdims=True)
    yc = y.astype(np.float64) - y.mean(axis=0, keepdims=True)
    k_eff = min(k, xc.shape[0] - 1, yc.shape[0] - 1, xc.shape[1])
    vt_x = _top_k_right_sv(xc, k_eff)
    vt_y = _top_k_right_sv(yc, k_eff)
    proj = vt_x @ vt_y.T
    return float(np.sum(proj * proj) / k_eff)


def compute_layer_metrics(h_en: np.ndarray, h_tgt: np.ndarray, k: int = 32) -> Dict[str, float]:
    x = h_en.astype(np.float64)
    y = h_tgt.astype(np.float64)
    xn = np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-12)
    yn = np.linalg.norm(y, axis=1, keepdims=True).clip(min=1e-12)
    raw_cos = float(np.mean(np.sum((x / xn) * (y / yn), axis=1)))

    xc = x - x.mean(axis=0, keepdims=True)
    yc = y - y.mean(axis=0, keepdims=True)
    xcn = np.linalg.norm(xc, axis=1, keepdims=True).clip(min=1e-12)
    ycn = np.linalg.norm(yc, axis=1, keepdims=True).clip(min=1e-12)
    centered_cos = float(np.mean(np.sum((xc / xcn) * (yc / ycn), axis=1)))

    gx = xc @ xc.T
    gy = yc @ yc.T
    n = gx.shape[0]
    np.fill_diagonal(gx, 0.0)
    np.fill_diagonal(gy, 0.0)
    ones = np.ones((n, 1), dtype=np.float64)
    hx = gx.sum(axis=1, keepdims=True)
    hy = gy.sum(axis=1, keepdims=True)
    sx, sy = float(hx.sum()), float(hy.sum())

    def _hsic(a, b, ha, hb, sa, sb):
        t1 = float(np.sum(a * b))
        t2 = (sa * sb) / ((n - 1) * (n - 2))
        t3 = 2.0 * float((ha.T @ hb).item()) / (n - 2)
        return (t1 + t2 - t3) / (n * (n - 3))

    hsic_xy = _hsic(gx, gy, hx, hy, sx, sy)
    hsic_xx = _hsic(gx, gx, hx, hx, sx, sx)
    hsic_yy = _hsic(gy, gy, hy, hy, sy, sy)
    cka = float(hsic_xy / max(math.sqrt(max(hsic_xx, 0.0) * max(hsic_yy, 0.0)), 1e-12))

    ov32 = compute_subspace_overlap(x, y, k=k)
    return {
        "raw_cos": round(raw_cos, 5),
        "centered_cos": round(centered_cos, 5),
        "linear_cka": round(cka, 5),
        "ov32": round(ov32, 5),
    }


def detect_core(curve: List[float], tau: float = 0.85) -> dict:
    L = len(curve)
    lo, hi = 2, L - 3
    peak_b = max(range(lo, hi + 1), key=lambda b: curve[b])
    peak_v = curve[peak_b]
    thresh = tau * peak_v
    best_s, best_e = peak_b, peak_b
    cur_s = None
    for b in range(lo, hi + 1):
        if curve[b] >= thresh:
            if cur_s is None:
                cur_s = b
            if (b - cur_s) > (best_e - best_s):
                best_s, best_e = cur_s, b
        else:
            cur_s = None
    return {
        "peak_block": int(peak_b),
        "peak_val": round(float(peak_v), 5),
        "core_start": int(best_s),
        "core_end": int(best_e),
        "core_len": int(best_e - best_s + 1),
        "b_in": int(best_s - 1),
        "b_out": int(L - 1),
    }


def format_chat(tokenizer, text: str) -> str:
    if getattr(tokenizer, "chat_template", None) is None:
        return text
    try:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False, add_generation_prompt=True,
        )


@torch.no_grad()
def extract_flores_states(model, tokenizer, texts: List[str], batch_size: int = 8) -> np.ndarray:
    inner = model.base_model.model.model if hasattr(model, "peft_config") else model.model
    L = inner.config.num_hidden_layers
    D = inner.config.hidden_size
    out = np.zeros((L, len(texts), D), dtype=np.float32)
    for s in range(0, len(texts), batch_size):
        batch = texts[s : s + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=192).to("cuda")
        mask = enc["attention_mask"].unsqueeze(-1).float()
        denom = mask.sum(dim=1).clamp(min=1.0)
        res = inner(**enc, output_hidden_states=True, use_cache=False)
        for b in range(L):
            hs = res.hidden_states[b + 1].float()
            out[b, s : s + len(batch)] = ((hs * mask).sum(dim=1) / denom).cpu().numpy()
        del enc, res
    return out


@torch.no_grad()
def run_perturbation_probe(model, tokenizer, core_info: dict, n_rows: int = 48) -> dict:
    inner = model.model
    b_in = core_info["b_in"]
    core_layers = list(range(core_info["core_start"], core_info["core_end"] + 1))
    watch = [b_in] + core_layers

    raw_en = [json.loads(l) for l in EN_RAW_JSONL.open("r", encoding="utf-8")][:n_rows]
    tok_rows = []
    for r in raw_en:
        inst = (r.get("instruction") or "").strip()
        inp = (r.get("input") or "").strip()
        msg = f"{inst}\n\n{inp}" if inp else inst
        prompt = format_chat(tokenizer, msg)
        ids = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=384)["input_ids"]
        tok_rows.append(ids)

    base_states = []
    b_in_vecs = []
    for ids in tok_rows:
        ids_c = ids.cuda()
        saved = {}
        hooks = []
        for li in watch:
            def _mk(idx):
                def _h(_m, _inp, out):
                    t = out[0] if isinstance(out, tuple) else out
                    saved[idx] = t[0, -1:, :].float().cpu()
                return _h
            hooks.append(inner.layers[li].register_forward_hook(_mk(li)))
        try:
            inner(input_ids=ids_c, attention_mask=torch.ones_like(ids_c), use_cache=False)
        finally:
            for h in hooks:
                h.remove()
        base_states.append(saved)
        b_in_vecs.append(saved[b_in])

    H_in = torch.cat(b_in_vecs, dim=0)
    H_in_c = H_in - H_in.mean(dim=0, keepdim=True)
    _, _, Vt = torch.linalg.svd(H_in_c.float(), full_matrices=False)
    V_top16 = Vt[:16].cuda()

    eps_grid = [0.005, 0.015, 0.05, 0.15]
    out_modes = {}
    gen = torch.Generator(device="cuda").manual_seed(42)
    for mode in ("isotropic", "top16_subspace"):
        out_modes[mode] = {}
        for eps in eps_grid:
            rel_scale = math.sqrt(eps)
            ratios = {li: [] for li in core_layers}
            for r_idx, ids in enumerate(tok_rows):
                ids_c = ids.cuda()
                saved_p = {}

                def _inj(_m, _inp, out):
                    is_tup = isinstance(out, tuple)
                    t = out[0] if is_tup else out
                    hf = t.float()
                    if mode == "isotropic":
                        noise = torch.randn(hf.shape, generator=gen, device=hf.device, dtype=torch.float32)
                    else:
                        coeff = torch.randn((hf.shape[0], hf.shape[1], 16), generator=gen, device=hf.device, dtype=torch.float32)
                        noise = coeff @ V_top16
                    hn = hf.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    nn = noise.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    t_mod = (hf + noise * (rel_scale * hn / nn)).to(t.dtype)
                    saved_p[b_in] = t_mod[0, -1:, :].float().cpu()
                    return (t_mod,) + out[1:] if is_tup else t_mod

                hooks = [inner.layers[b_in].register_forward_hook(_inj)]
                for li in core_layers:
                    def _mk2(idx):
                        def _h2(_m, _inp, out):
                            t = out[0] if isinstance(out, tuple) else out
                            saved_p[idx] = t[0, -1:, :].float().cpu()
                        return _h2
                    hooks.append(inner.layers[li].register_forward_hook(_mk2(li)))
                try:
                    inner(input_ids=ids_c, attention_mask=torch.ones_like(ids_c), use_cache=False)
                finally:
                    for h in hooks:
                        h.remove()

                ref = base_states[r_idx]
                d_in = float(((saved_p[b_in] - ref[b_in]).square().sum() / ref[b_in].square().sum().clamp_min(1e-12)).item())
                for li in core_layers:
                    d_l = float(((saved_p[li] - ref[li]).square().sum() / ref[li].square().sum().clamp_min(1e-12)).item())
                    ratios[li].append(d_l / max(d_in, 1e-12))

            mean_g = {str(li): round(float(np.mean(ratios[li])), 4) for li in core_layers}
            max_g = max(mean_g.values())
            out_modes[mode][f"eps_{eps}"] = {
                "max_mean_gain_G": round(max_g, 4),
                "empirical_lipschitz_L": round(math.sqrt(max_g), 4),
                "per_layer_G": mean_g,
            }
            print(f"[Prop1] {mode} eps={eps}: L_C={math.sqrt(max_g):.4f}x (G={max_g:.4f}x)", flush=True)
    return {"b_in": b_in, "core_layers": core_layers, "modes": out_modes}


@torch.no_grad()
def extract_prefix_and_rmsnorm(model, tokenizer, items: List[dict], core_info: dict, use_chat: bool = True):
    inner = model.base_model.model.model if hasattr(model, "peft_config") else model.model
    lm_head = model.base_model.model.lm_head if hasattr(model, "peft_config") else model.lm_head
    L = inner.config.num_hidden_layers
    b_in = core_info["b_in"]
    core_layers = list(range(core_info["core_start"], core_info["core_end"] + 1))
    b_out = L - 1
    watch = sorted(set([b_in] + core_layers + [b_out]))
    opt_ids = [tokenizer.encode(c, add_special_tokens=False)[-1] for c in ("A", "B", "C", "D")]

    prefix_all, prefix_nonbos, last_states, post_norm_last = [], [], {li: [] for li in watch}, []
    margins, correct = [], 0
    for it in items:
        txt = (
            f"{it['flores_passage']}\n\nQuestion: {it['question']}\n"
            f"A: {it['mc_answer1']}\nB: {it['mc_answer2']}\n"
            f"C: {it['mc_answer3']}\nD: {it['mc_answer4']}\nAnswer:"
        )
        p = format_chat(tokenizer, txt) if use_chat else txt
        ids = tokenizer(p, return_tensors="pt", truncation=True, max_length=512)["input_ids"].cuda()
        saved = {}
        hooks = []
        for li in watch:
            def _mk(idx):
                def _h(_m, _inp, out):
                    t = out[0] if isinstance(out, tuple) else out
                    saved[idx] = t[0].float().cpu()
                return _h
            hooks.append(inner.layers[li].register_forward_hook(_mk(li)))
        try:
            out = inner(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
            post_norm = out.last_hidden_state[0, -1].float().cpu()
            logits = lm_head(out.last_hidden_state[:, -1:, :])[0, 0, opt_ids].float().cpu().numpy()
        finally:
            for h in hooks:
                h.remove()

        prefix_all.append(saved[b_in])
        prefix_nonbos.append(saved[b_in][1:-1] if saved[b_in].size(0) > 2 else saved[b_in])
        for li in watch:
            last_states[li].append(saved[li][-1])
        post_norm_last.append(post_norm)
        gold = int(it["correct_answer_num"]) - 1
        other = max(logits[j] for j in range(4) if j != gold)
        margins.append(float(logits[gold] - other))
        if int(np.argmax(logits)) == gold:
            correct += 1

    return {
        "prefix_all": prefix_all,
        "prefix_nonbos": prefix_nonbos,
        "last_states": {li: torch.stack(v, dim=0) for li, v in last_states.items()},
        "post_norm_last": torch.stack(post_norm_last, dim=0),
        "acc": round(100.0 * correct / len(items), 2),
        "mean_margin": round(float(np.mean(margins)), 4),
    }


def norm_rel_drift(a_list, b_list) -> float:
    num = sum(float((a - b).square().sum().item()) for a, b in zip(a_list, b_list))
    den = sum(float(b.square().sum().item()) for b in b_list) + 1e-12
    return math.sqrt(num / den)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--checkpoints-json", required=True, help="JSON list of [name, kind(lora/full), path, core_frozen]")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    tok = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    en_fl = [l.strip() for l in (FLORES_DIR / "eng_Latn.dev").read_text().splitlines() if l.strip()][:256]
    sw_fl = [l.strip() for l in (FLORES_DIR / "swh_Latn.dev").read_text().splitlines() if l.strip()][:256]
    items = [json.loads(l) for l in BELEBELE_EN.open("r", encoding="utf-8")][250:314]

    print(f"[Audit8B] Loading Base {args.base_model} ...", flush=True)
    base_m = AutoModelForCausalLM.from_pretrained(
        args.base_model, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).cuda()
    base_m.eval()

    # 1. Base FLORES states & Auto-Core detection
    base_en_fl = extract_flores_states(base_m, tok, en_fl)
    base_sw_fl = extract_flores_states(base_m, tok, sw_fl)
    L = base_en_fl.shape[0]
    par_curve = [compute_subspace_overlap(base_en_fl[b], base_sw_fl[b], k=32) for b in range(L)]
    nonpar_curve = [compute_subspace_overlap(base_en_fl[b, :128], base_sw_fl[b, 128:256], k=32) for b in range(L)]
    core_info = detect_core(par_curve, tau=0.85)
    core_nonpar = detect_core(nonpar_curve, tau=0.85)
    print(f"[Audit8B] Auto-Core EN-SW: parallel={core_info}, nonpar={core_nonpar}", flush=True)

    # 2. Prop. 1 Perturbation Probe
    prop1_pert = run_perturbation_probe(base_m, tok, core_info, n_rows=48)

    # 3. Base Prefix & Plain-text reference
    base_pref_chat = extract_prefix_and_rmsnorm(base_m, tok, items, core_info, use_chat=True)
    base_pref_plain = extract_prefix_and_rmsnorm(base_m, tok, items, core_info, use_chat=False)

    # 4. Base Post-SFT baseline metrics
    base_sw_metrics = [compute_layer_metrics(base_en_fl[b], base_sw_fl[b], k=32) for b in range(L)]
    del base_m
    torch.cuda.empty_cache()
    gc.collect()

    specs = json.loads(Path(args.checkpoints_json).read_text())
    prefix_audit_chat, prefix_audit_plain, post_sft_o32 = [], [], []
    b_in = core_info["b_in"]
    core_layers = list(range(core_info["core_start"], core_info["core_end"] + 1))
    b_out = L - 1

    # Add Base entries
    post_sft_o32.append({
        "model": "Base", "core_frozen": True,
        "ov32_peak": round(max(m["ov32"] for m in base_sw_metrics), 5),
        "ov32_peak_layer": int(np.argmax([m["ov32"] for m in base_sw_metrics])),
        "ov32_b_in": base_sw_metrics[b_in]["ov32"],
        "ov32_core_mean": round(float(np.mean([base_sw_metrics[b]["ov32"] for b in core_layers])), 5),
        "raw_cos_peak": round(max(m["raw_cos"] for m in base_sw_metrics), 5),
        "centered_cos_peak": round(max(m["centered_cos"] for m in base_sw_metrics), 5),
        "cka_peak": round(max(m["linear_cka"] for m in base_sw_metrics), 5),
        "layers": base_sw_metrics,
    })

    for name, kind, ckpt_path, frozen in specs:
        if not Path(ckpt_path).exists():
            print(f"[Audit8B] Skip missing {name}: {ckpt_path}", flush=True)
            continue
        print(f"[Audit8B] Auditing {name} ({kind}, frozen={frozen}) ...", flush=True)
        bm = None
        if kind == "lora":
            bm = AutoModelForCausalLM.from_pretrained(
                args.base_model, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
            ).cuda()
            m = PeftModel.from_pretrained(bm, ckpt_path)
        else:
            m = AutoModelForCausalLM.from_pretrained(
                ckpt_path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
            ).cuda()
        m.eval()

        # Prefix audits (both chat template AND plain-text small-perturbation regime!)
        for tag, use_chat, ref, dest in [
            ("chat", True, base_pref_chat, prefix_audit_chat),
            ("plain", False, base_pref_plain, prefix_audit_plain),
        ]:
            cur = extract_prefix_and_rmsnorm(m, tok, items, core_info, use_chat=use_chat)
            pfx_all = norm_rel_drift(cur["prefix_all"], ref["prefix_all"])
            pfx_nonbos = norm_rel_drift(cur["prefix_nonbos"], ref["prefix_nonbos"])
            slot_in = float(((cur["last_states"][b_in] - ref["last_states"][b_in]).square().sum() / ref["last_states"][b_in].square().sum().clamp_min(1e-12)).sqrt().item())
            core_drifts = [
                float(((cur["last_states"][li] - ref["last_states"][li]).square().sum() / ref["last_states"][li].square().sum().clamp_min(1e-12)).sqrt().item())
                for li in core_layers
            ]
            core_max = max(core_drifts)
            exit_d = float(((cur["last_states"][b_out] - ref["last_states"][b_out]).square().sum() / ref["last_states"][b_out].square().sum().clamp_min(1e-12)).sqrt().item())
            post_norm_d = float(((cur["post_norm_last"] - ref["post_norm_last"]).square().sum() / ref["post_norm_last"].square().sum().clamp_min(1e-12)).sqrt().item())
            dest.append({
                "model": name, "core_frozen": bool(frozen),
                "norm_prefix_all": round(pfx_all, 5),
                "norm_prefix_nonbos": round(pfx_nonbos, 5),
                "norm_slot_in": round(slot_in, 5),
                "norm_core_max": round(core_max, 5),
                "norm_ratio_core_over_in": round(core_max / max(slot_in, 1e-8), 3),
                "sq_ratio_core_over_in": round((core_max / max(slot_in, 1e-8)) ** 2, 3),
                "norm_exit_pre_rmsnorm": round(exit_d, 5),
                "norm_exit_post_rmsnorm": round(post_norm_d, 5),
                "rmsnorm_gain_L": round(post_norm_d / max(exit_d, 1e-8), 3),
                "bel_en_acc": cur["acc"],
                "mean_margin": cur["mean_margin"],
            })

        # Post-SFT O_32 closure (SW_ft -> Base-EN)
        cur_sw = extract_flores_states(m, tok, sw_fl)
        l_metrics = [compute_layer_metrics(base_en_fl[b], cur_sw[b], k=32) for b in range(L)]
        ov_curve = [x["ov32"] for x in l_metrics]
        post_sft_o32.append({
            "model": name, "core_frozen": bool(frozen),
            "ov32_peak": round(max(ov_curve), 5),
            "ov32_peak_layer": int(np.argmax(ov_curve)),
            "ov32_b_in": l_metrics[b_in]["ov32"],
            "ov32_core_mean": round(float(np.mean([ov_curve[b] for b in core_layers])), 5),
            "raw_cos_peak": round(max(x["raw_cos"] for x in l_metrics), 5),
            "centered_cos_peak": round(max(x["centered_cos"] for x in l_metrics), 5),
            "cka_peak": round(max(x["linear_cka"] for x in l_metrics), 5),
            "layers": l_metrics,
        })

        del m
        if bm is not None:
            del bm
        gc.collect()
        torch.cuda.empty_cache()

    out = {
        "model_name": args.model_name,
        "base_model": args.base_model,
        "num_layers": L,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "auto_core_parallel": core_info,
        "auto_core_nonparallel": core_nonpar,
        "prop1_perturbation": prop1_pert,
        "prefix_audit_chat": prefix_audit_chat,
        "prefix_audit_plain": prefix_audit_plain,
        "post_sft_o32": post_sft_o32,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"[Audit8B] ALL DONE in {out['elapsed_sec']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
