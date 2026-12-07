#!/usr/bin/env python3
"""
Rev1206 W2-1: Multi-Family Ch3 Validation under Unified Protocol v2 (Zero-Clipping).

Supports:
  - mistral7b_v01 : /data1/lixiaoyang/models/Mistral-7B-v0.1 (32L, 3rd model family)
  - qwen25_1p5b   : /data0/users/lixiaoyang/models/Qwen2.5-1.5B-Instruct (28L, 4th model / scale)

Matches scripts/rev1204_llama31_8b_ch3_v2.py 100% identically:
  1. Runs eval_unified_v2.py (max_length=8192, clip=0, cyclic 3-shift on XNLI; auto-retries
     any individual task with --max-length-override 12288 ONLY if zero-clipping fails at 8192)
     across:
       - Belebele: 20 langs (en + 19 target, n=900 each)
       - Global-MMLU: 9 langs (en + 8 canonical, full n=14,042 each)
       - SIB-200: 8 langs (en + 7, n=204 each)
       - XNLI: 15 langs (en + 14, full n=5,010 x 3 cyclic shifts each)
  2. Extracts full L-layer residual states on 256 FLORES-200 parallel sentences (en + 19 langs)
     and computes Raw Cosine, Centered Cosine, Linear CKA, SVCCA (99%), PWCCA (99%),
     -Bures-Wasserstein Cov Dist, MEXA (orig & centered), O_32 (max, drop0, core, all-mean),
     and -Fertility control.
  3. Outputs summary JSON, correlations CSV, and Markdown report under results/rev1206_w2_ch3/<tag>/.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "16")
os.environ.setdefault("MKL_NUM_THREADS", "16")

WORKTREE_ROOT = Path(__file__).resolve().parents[1]
PY_TRAIN = "/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python"

MODEL_SPECS = {
    "mistral7b_v01": {
        "display_name": "Mistral-7B-v0.1",
        "model_path": "/data1/lixiaoyang/models/Mistral-7B-v0.1",
        "core_slice": (12, 22),  # B12-21 from autocore_multimodel.json (tau=0.85, 32L)
        "core_label": "B12-21",
    },
    "qwen25_1p5b": {
        "display_name": "Qwen2.5-1.5B-Instruct",
        "model_path": "/data0/users/lixiaoyang/models/Qwen2.5-1.5B-Instruct",
        "core_slice": (9, 18),   # B9-17 (middle core, 28L)
        "core_label": "B9-17",
    },
}

BELEBELE_20 = ["en", "es", "fr", "de", "id", "vi", "tr", "ru", "zh", "el", "bg", "ar", "th", "hi", "ur", "bn", "te", "sw", "ha", "yo"]
GMMLU_9 = ["en", "ar", "bn", "es", "fr", "ha", "id", "sw", "te"]
SIB_8 = ["en", "ar", "bn", "es", "fr", "ru", "sw", "th"]
XNLI_15 = ["en", "ar", "bg", "de", "el", "es", "fr", "hi", "ru", "sw", "th", "tr", "ur", "vi", "zh"]


def run_eval_v2_subset(model_path: str, arm_id: str, out_dir: Path, tasks: List[str], cyclic: str, gpu_uuid: str, max_len_override: int | None = None):
    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    env["HF_HUB_OFFLINE"] = "1"
    cmd = [
        PY_TRAIN, "-u", str(WORKTREE_ROOT / "scripts" / "eval_unified_v2.py"),
        "--config", str(WORKTREE_ROOT / "configs" / "eval_protocol_v2.yaml"),
        "--out-dir", str(out_dir),
        "--arm-id", arm_id,
        "--base-model", model_path,
        "--kind", "base",
        "--tasks", ",".join(tasks),
    ]
    if cyclic:
        cmd += ["--cyclic-tasks", cyclic]
    if max_len_override is not None:
        cmd += ["--max-length-override", str(max_len_override)]
    print(f"[W2-Ch3] Running eval_unified_v2 ({len(tasks)} tasks, max_len={max_len_override or 8192}) ...", flush=True)
    res = subprocess.run(cmd, env=env, cwd=str(WORKTREE_ROOT))
    return res.returncode


def ensure_v2_scores(tag: str, model_path: str, out_root: Path, gpu_uuid: str) -> tuple[Dict[str, Dict[str, float]], List[str]]:
    v2_dir = out_root / "v2_eval"
    arm_id = f"{tag}_base_diag"
    deviations: List[str] = []

    # 1. Belebele (20) + SIB (8) + XNLI (15 cyclic)
    batch1 = [f"belebele:{l}" for l in BELEBELE_20] + [f"sib:{l}" for l in SIB_8] + [f"xnli:{l}" for l in XNLI_15]
    rc1 = run_eval_v2_subset(model_path, arm_id, v2_dir, batch1, cyclic="xnli", gpu_uuid=gpu_uuid)
    if rc1 != 0:
        raise RuntimeError(f"V2 batch1 (belebele/sib/xnli) failed with rc={rc1}")

    # 2. G-MMLU (9 full 14,042 each) — run per-lang so if any single script (like te/bn) exceeds 8192 tokens,
    #    we cleanly bump ONLY that task to 12288/16384 to preserve strict n_clipped == 0!
    for l in GMMLU_9:
        t = f"gmmlu:{l}"
        rc = run_eval_v2_subset(model_path, arm_id, v2_dir, [t], cyclic="", gpu_uuid=gpu_uuid)
        if rc != 0:
            print(f"[W2-Ch3] {t} exceeded 8192 (rc={rc}), retrying with max_length=12288 ...", flush=True)
            rc2 = run_eval_v2_subset(model_path, arm_id, v2_dir, [t], cyclic="", gpu_uuid=gpu_uuid, max_len_override=12288)
            if rc2 != 0:
                print(f"[W2-Ch3] {t} exceeded 12288 (rc={rc2}), retrying with max_length=16384 ...", flush=True)
                rc3 = run_eval_v2_subset(model_path, arm_id, v2_dir, [t], cyclic="", gpu_uuid=gpu_uuid, max_len_override=16384)
                if rc3 != 0:
                    raise RuntimeError(f"{t} failed even at max_length=16384")
                deviations.append(f"`{t}` used `--max-length-override 16384` to enforce strict `n_clipped = 0`.")
            else:
                deviations.append(f"`{t}` used `--max-length-override 12288` to enforce strict `n_clipped = 0`.")

    summary_path = v2_dir / "runs" / arm_id / "summary.json"
    d = json.loads(summary_path.read_text(encoding="utf-8"))
    assert d.get("protocol_version") == "v2"
    assert int(d.get("total_n_clipped", -1)) == 0, f"Non-zero clipped in {summary_path}"

    scores: Dict[str, Dict[str, float]] = {"belebele": {}, "gmmlu": {}, "sib200": {}, "xnli": {}}
    for k, v in d.get("results", {}).items():
        assert int(v["n_clipped"]) == 0, f"Clipped > 0 in {k}"
        t, lang = k.split(":")[0], k.split(":")[1]
        if t == "belebele":
            assert int(v["n_samples"]) == 900
            scores["belebele"][lang] = float(v["acc"])
        elif t == "gmmlu":
            assert int(v["n_samples"]) == 14042
            scores["gmmlu"][lang] = float(v["acc"])
        elif t == "sib":
            assert int(v["n_samples"]) == 204
            scores["sib200"][lang] = float(v["acc"])
    for k, v in d.get("cyclic", {}).items():
        if k.startswith("xnli:"):
            lang = k.split(":", 1)[1]
            assert int(v["n_samples"]) == 5010 and int(v["n_clipped"]) == 0
            scores["xnli"][lang] = float(v["mean_acc"])

    return scores, deviations


def mexa_score(X, Y, center: bool = False) -> float:
    import numpy as np
    A = X.astype(np.float64)
    B = Y.astype(np.float64)
    if center:
        A = A - A.mean(axis=0, keepdims=True)
        B = B - B.mean(axis=0, keepdims=True)
    A = A / np.linalg.norm(A, axis=1, keepdims=True).clip(min=1e-12)
    B = B / np.linalg.norm(B, axis=1, keepdims=True).clip(min=1e-12)
    S = A @ B.T
    diag = np.diag(S)
    S_off = S.copy()
    np.fill_diagonal(S_off, -1e9)
    m_xy = np.mean(diag - np.max(S_off, axis=1))
    m_yx = np.mean(diag - np.max(S_off, axis=0))
    return float(0.5 * (m_xy + m_yx))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-tag", choices=list(MODEL_SPECS.keys()), required=True)
    ap.add_argument("--gpu-uuid", type=str, required=True)
    args = ap.parse_args()

    # Set CUDA_VISIBLE_DEVICES BEFORE importing torch!
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid
    os.environ["HF_HUB_OFFLINE"] = "1"

    spec = MODEL_SPECS[args.model_tag]
    out_root = WORKTREE_ROOT / "results" / "rev1206_w2_ch3" / args.model_tag
    out_root.mkdir(parents=True, exist_ok=True)
    summary_json = out_root / "ch3_v2_summary.json"
    corr_csv = out_root / "ch3_v2_correlations.csv"
    report_md = WORKTREE_ROOT / "docs" / f"REV1206_W2_CH3_{args.model_tag.upper()}_REPORT.md"

    t0 = time.time()
    v2_scores, deviations = ensure_v2_scores(args.model_tag, spec["model_path"], out_root, args.gpu_uuid)

    import numpy as np
    import torch
    from scipy import stats
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(WORKTREE_ROOT / "scripts"))
    import rev1203_p1_ch3_tables_and_figs as p1base
    import rev1204_p1_finalize_metrics as p1fin
    import stats_rev1203 as st

    flores = p1base.load_flores(256)
    print(f"[W2-Ch3] Extracting 256-FLORES residual geometry for {spec['display_name']} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(spec["model_path"], local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        spec["model_path"], dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
    )
    model.eval()
    L = model.config.num_hidden_layers
    D = model.config.hidden_size

    @torch.no_grad()
    def extract(texts: List[str], batch_size: int = 16, max_length: int = 192):
        device = next(model.parameters()).device
        N = len(texts)
        mean_all = np.zeros((L, N, D), dtype=np.float32)
        mean_d0 = np.zeros((L, N, D), dtype=np.float32)
        pos_w = np.zeros((L, N, D), dtype=np.float32)
        tok_lens = []
        for s in range(0, N, batch_size):
            batch = texts[s : s + batch_size]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(device)
            attn = enc["attention_mask"]
            B, T = attn.shape
            tok_lens.extend(attn.sum(dim=1).cpu().tolist())
            m_all = attn.float()
            m_d0 = attn.clone().float()
            m_d0[:, 0] = 0.0
            for bi in range(B):
                if m_d0[bi].sum().item() < 1.0:
                    m_d0[bi, 0] = 1.0
            pos_idx = torch.arange(1, T + 1, device=device, dtype=torch.float32).unsqueeze(0)
            wp = pos_idx * m_all
            den_all = m_all.sum(dim=1, keepdim=True).clamp(min=1.0)
            den_d0 = m_d0.sum(dim=1, keepdim=True).clamp(min=1.0)
            den_wp = wp.sum(dim=1, keepdim=True).clamp(min=1.0)
            res = model.model(**enc, output_hidden_states=True, use_cache=False)
            for b in range(L):
                hs = res.hidden_states[b + 1].float()
                mean_all[b, s : s + B] = ((hs * m_all.unsqueeze(-1)).sum(dim=1) / den_all).cpu().numpy()
                mean_d0[b, s : s + B] = ((hs * m_d0.unsqueeze(-1)).sum(dim=1) / den_d0).cpu().numpy()
                pos_w[b, s : s + B] = ((hs * wp.unsqueeze(-1)).sum(dim=1) / den_wp).cpu().numpy()
            del enc, res
        return mean_all, mean_d0, pos_w, float(np.mean(tok_lens))

    en_all, en_d0, en_pw, en_len = extract(flores["en"])
    en_svds_all = [p1base.svd_decomp(en_all[b]) for b in range(L)]
    en_svds_d0 = [p1base.svd_decomp(en_d0[b]) for b in range(L)]

    curves = {}
    fert_map = {}
    c_lo, c_hi = spec["core_slice"]
    for lang in p1base.TARGET_LANGS:
        tl = time.time()
        l_all, l_d0, l_pw, l_len = extract(flores[lang])
        fert_map[lang] = round(l_len / en_len, 4)
        c = {k: [] for k in (
            "raw_cosine", "centered_cosine", "linear_cka", "o32", "o32_drop0",
            "svcca_99", "pwcca_99", "neg_bures_cov_norm", "mexa_orig", "mexa_cen"
        )}
        for b in range(L):
            X, Y = l_all[b], en_all[b]
            Ux, Sx, Vtx = p1base.svd_decomp(X)
            Uy, Sy, Vty = en_svds_all[b]
            _, _, Vtx0 = p1base.svd_decomp(l_d0[b])
            _, _, Vty0 = en_svds_d0[b]
            c["raw_cosine"].append(round(p1base.row_cosine_mean(X, Y, center=False), 6))
            c["centered_cosine"].append(round(p1base.row_cosine_mean(X, Y, center=True), 6))
            c["linear_cka"].append(round(p1base.unbiased_linear_cka(X, Y), 6))
            c["o32"].append(round(p1base.o32_from_svd(Vtx, Vty, k=32), 6))
            c["o32_drop0"].append(round(p1base.o32_from_svd(Vtx0, Vty0, k=32), 6))
            v99, _, _ = p1base.svcca_from_svd(Ux, Sx, Uy, Sy, var_thresh=0.99)
            c["svcca_99"].append(round(v99, 6))
            c["pwcca_99"].append(round(p1fin.pwcca_symmetric(X, Ux, Sx, Y, Uy, Sy, var_thresh=0.99), 6))
            cm = p1fin.covariance_subspace_metrics(X, Sx, Vtx, Y, Sy, Vty, k_geo=32)
            c["neg_bures_cov_norm"].append(round(cm["neg_bures_cov_norm"], 6))
            c["mexa_orig"].append(round(mexa_score(l_pw[b], en_pw[b], center=False), 6))
            c["mexa_cen"].append(round(mexa_score(l_pw[b], en_pw[b], center=True), 6))
        curves[lang] = c
        print(
            f"  [{lang}] {time.time()-tl:.1f}s | fert={fert_map[lang]:.2f} | O32(max/core)={max(c['o32']):.3f}/{np.mean(c['o32'][c_lo:c_hi]):.3f} | "
            f"MEXA(mean/max)={np.mean(c['mexa_orig']):.3f}/{max(c['mexa_orig']):.3f} | CKA={max(c['linear_cka']):.3f}",
            flush=True,
        )
        del l_all, l_d0, l_pw

    del model
    gc.collect()
    torch.cuda.empty_cache()

    scalars: Dict[str, Dict[str, float]] = {}
    for lang in p1base.TARGET_LANGS:
        lc = curves[lang]
        scalars[lang] = {
            "raw_cosine_max": max(lc["raw_cosine"]),
            "centered_cosine_max": max(lc["centered_cosine"]),
            "linear_cka_max": max(lc["linear_cka"]),
            "svcca_99_max": max(lc["svcca_99"]),
            "svcca_99_mean": float(np.mean(lc["svcca_99"])),
            "pwcca_99_max": max(lc["pwcca_99"]),
            "pwcca_99_mean": float(np.mean(lc["pwcca_99"])),
            "neg_bures_cov_norm_max": max(lc["neg_bures_cov_norm"]),
            "neg_bures_cov_norm_mean": float(np.mean(lc["neg_bures_cov_norm"])),
            "mexa_orig_mean": float(np.mean(lc["mexa_orig"])),
            "mexa_orig_max": max(lc["mexa_orig"]),
            "mexa_cen_mean": float(np.mean(lc["mexa_cen"])),
            "mexa_cen_max": max(lc["mexa_cen"]),
            "o32_max": max(lc["o32"]),
            "o32_mean_all": float(np.mean(lc["o32"])),
            "o32_mean_core": float(np.mean(lc["o32"][c_lo:c_hi])),
            "o32_drop0_max": max(lc["o32_drop0"]),
            "neg_fertility": -fert_map[lang],
            "fertility": fert_map[lang],
        }

    SPECS = [
        ("raw_cosine_max", "Raw Cosine", f"Layer Max (all {L})"),
        ("centered_cosine_max", "Centered Cosine", f"Layer Max (all {L})"),
        ("linear_cka_max", "Linear CKA", f"Layer Max (all {L})"),
        ("svcca_99_max", "SVCCA (99% var)", f"Layer Max (all {L})"),
        ("svcca_99_mean", "SVCCA (99% var)", f"Layer Mean (all {L})"),
        ("pwcca_99_max", "PWCCA (99% var)", f"Layer Max (all {L})"),
        ("pwcca_99_mean", "PWCCA (99% var)", f"Layer Mean (all {L})"),
        ("neg_bures_cov_norm_max", "Cov Dist: -Bures-Wasserstein", f"Layer Max (all {L})"),
        ("neg_bures_cov_norm_mean", "Cov Dist: -Bures-Wasserstein", f"Layer Mean (all {L})"),
        ("mexa_orig_mean", "MEXA (pos-weighted, orig)", f"Layer Mean (all {L})"),
        ("mexa_orig_max", "MEXA (pos-weighted, orig)", f"Layer Max (all {L})"),
        ("mexa_cen_mean", "MEXA (pos-weighted, centered)", f"Layer Mean (all {L})"),
        ("o32_max", "O_32 (Ours)", f"Layer Max (all {L}, primary)"),
        ("o32_drop0_max", "O_32 (Ours, drop tok 0)", f"Layer Max (all {L})"),
        ("o32_mean_core", f"O_32 (Ours, core {spec['core_label']} mean)", f"Core {spec['core_label']} Mean"),
        ("o32_mean_all", "O_32 (Ours, all-layer mean)", f"Layer Mean (all {L})"),
        ("neg_fertility", "Simple Control: -Fertility", "Tokenizer scalar"),
    ]

    v2_benches = {
        "belebele": [l for l in p1base.TARGET_LANGS if l in v2_scores["belebele"]],
        "gmmlu": list(p1base.CANON_GMMLU_8),
        "sib200": [l for l in p1base.TARGET_LANGS if l in v2_scores["sib200"]],
        "xnli": [l for l in p1base.TARGET_LANGS if l in v2_scores["xnli"]],
    }

    csv_rows = []
    corr_table = {}
    for mkey, mname, lagg in SPECS:
        corr_table[mkey] = {}
        for bkey, blangs in v2_benches.items():
            x = np.array([scalars[l][mkey] for l in blangs], dtype=np.float64)
            y = np.array([v2_scores[bkey][l] for l in blangs], dtype=np.float64)
            f = np.array([scalars[l]["fertility"] for l in blangs], dtype=np.float64)
            o = np.array([scalars[l]["o32_max"] for l in blangs], dtype=np.float64)
            pr, _ = stats.pearsonr(x, y)
            sr, _ = stats.spearmanr(x, y)
            ci_lo, ci_hi = st.fisher_z_ci(float(pr), len(blangs))
            par_r = float("nan") if mkey == "neg_fertility" else p1base.partial_r(x, y, f)[0]
            if mkey == "o32_max":
                st_p = float("nan")
            else:
                st_z = float(st.steiger_dependent_corr_test(o, x, y)["steiger_z"])
                st_p = float(2.0 * stats.norm.sf(abs(st_z)))
            rec = {
                "metric_key": mkey, "metric_name": mname, "layer_agg": lagg, "benchmark": bkey, "n": len(blangs),
                "pearson_r": round(float(pr), 4), "ci95_lo": round(float(ci_lo), 4), "ci95_hi": round(float(ci_hi), 4),
                "spearman_rho": round(float(sr), 4),
                "partial_r_ctrl_fert": "" if math.isnan(par_r) else round(float(par_r), 4),
                "steiger_p_vs_o32": "" if math.isnan(st_p) else f"{st_p:.3e}",
            }
            corr_table[mkey][bkey] = rec
            csv_rows.append(rec)

        for mac_name, mac_keys in [("macro_3bench_main", ("belebele", "gmmlu", "sib200")), ("macro_4bench_all", ("belebele", "gmmlu", "sib200", "xnli"))]:
            mr = float(np.mean([corr_table[mkey][b]["pearson_r"] for b in mac_keys]))
            mrho = float(np.mean([corr_table[mkey][b]["spearman_rho"] for b in mac_keys]))
            pars = [corr_table[mkey][b]["partial_r_ctrl_fert"] for b in mac_keys if corr_table[mkey][b]["partial_r_ctrl_fert"] != ""]
            rec_m = {
                "metric_key": mkey, "metric_name": mname, "layer_agg": lagg, "benchmark": mac_name, "n": len(mac_keys),
                "pearson_r": round(mr, 4), "ci95_lo": "", "ci95_hi": "", "spearman_rho": round(mrho, 4),
                "partial_r_ctrl_fert": round(float(np.mean(pars)), 4) if pars else "", "steiger_p_vs_o32": "",
            }
            corr_table[mkey][mac_name] = rec_m
            csv_rows.append(rec_m)

    with corr_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    payload = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
        "elapsed_sec": round(time.time() - t0, 1),
        "model_tag": args.model_tag,
        "display_name": spec["display_name"],
        "model_path": spec["model_path"],
        "num_layers": L,
        "hidden_size": D,
        "protocol_version": "v2",
        "deviations": deviations,
        "v2_scores": v2_scores,
        "fertility": fert_map,
        "correlations": corr_table,
        "curves": curves,
    }
    summary_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def _f(v):
        return "—" if (v == "" or v is None) else f"{float(v):+.3f}"

    def _p(v):
        if v == "" or v is None:
            return "—"
        val = float(v)
        return "<1e-4" if val < 1e-4 else f"{val:.3f}"

    md = [
        f"# 多家族第 3 章复现报告：{spec['display_name']}（19 语 V2 协议全量零截断）",
        "",
        f"- 日期：{payload['date']} | 总耗时：{payload['elapsed_sec']}s",
        f"- 模型：`{spec['model_path']}`（{L} 层, D={D}）",
        "- 评测协议：`EVAL_RULES.md` V2（`eval_unified_v2.py`，Belebele 20 语 900 题 / G-MMLU 9 语全量 14,042 题 / SIB 8 语 204 题 / XNLI 15 语 5,010×3 循环均值；全部 `clip = 0`）。",
        f"- 几何语料：FLORES-200 dev 20 语 × 256 平行句，全 {L} 层。",
        "",
        f"## 1. 相关性汇总表（{spec['display_name']}，V2 全量零截断）",
        "",
        "| 度量 | 层汇总 | Belebele (N=19) r / ρ / par / p_St | G-MMLU (N=8) r / ρ / par / p_St | SIB-200 (N=7) r / ρ / par / p_St | XNLI (N=14) r / ρ / par / p_St | 3-Bench 宏均 r / ρ / par | 4-Bench 宏均 r / ρ / par |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for mkey, mname, lagg in SPECS:
        cells = []
        for bk in ("belebele", "gmmlu", "sib200", "xnli"):
            r = corr_table[mkey][bk]
            cells.append(f"{_f(r['pearson_r'])} / {_f(r['spearman_rho'])} / {_f(r['partial_r_ctrl_fert'])} / {_p(r['steiger_p_vs_o32'])}")
        m3 = corr_table[mkey]["macro_3bench_main"]
        m4 = corr_table[mkey]["macro_4bench_all"]
        md.append(
            f"| {mname} | {lagg} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | "
            f"{_f(m3['pearson_r'])} / {_f(m3['spearman_rho'])} / {_f(m3['partial_r_ctrl_fert'])} | "
            f"{_f(m4['pearson_r'])} / {_f(m4['spearman_rho'])} / {_f(m4['partial_r_ctrl_fert'])} |"
        )
    md += ["", "## 2. 协议偏差声明"]
    if deviations:
        for dv in deviations:
            md.append(f"- {dv}")
    else:
        md.append("- 全部 52 项任务均在默认 `max_length = 8192` 下严格满足 `n_clipped = 0`，无偏差。")
    report_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[W2-Ch3] DONE {spec['display_name']} -> {report_md}", flush=True)


if __name__ == "__main__":
    main()
