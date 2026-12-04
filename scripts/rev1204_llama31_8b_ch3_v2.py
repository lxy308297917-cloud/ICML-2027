#!/usr/bin/env python3
"""
Rev1204 Multi-Family Ch3 Validation: Llama-3.1-8B-Instruct (Protocol v2, 19 languages x 256 FLORES).

Merges V2 zero-clipped scores from:
  - results/rev1204_llama31_8b_ch3/v2_part1/runs/llama31_8b_base_diag/summary.json
  - results/rev1204_llama31_8b_ch3/v2_part2/runs/llama31_8b_base_diag/summary.json
Computes full 32-layer residual geometry on Llama-3.1-8B-Instruct across the exact 19 target
languages + EN x 256 FLORES-200 dev sentences:
  - Raw Cosine, Centered Cosine, Linear CKA, SVCCA (99%), PWCCA (99%),
    Cov Dist (-Bures-Wasserstein norm), MEXA (pos-weighted orig & centered),
    O_32 (Layer Max, All-32 Mean, Core B10-17 Mean, and drop-tok0 variant),
    plus tokenizer fertility (-Fertility control).
Outputs:
  - results/rev1204_llama31_8b_ch3/llama31_8b_ch3_v2_summary.json
  - results/rev1204_llama31_8b_ch3/llama31_8b_ch3_v2_correlations.csv
  - docs/LLAMA31_8B_CH3_V2_REPORT.md
"""
from __future__ import annotations

import csv
import gc
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "16")
os.environ.setdefault("MKL_NUM_THREADS", "16")

import numpy as np
import torch
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rev1203_p1_ch3_tables_and_figs as p1base
import rev1204_p1_finalize_metrics as p1fin
import stats_rev1203 as st

ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
MODEL_PATH = "/data1/lixiaoyang/models/Llama-3.1-8B-Instruct"
OUT_DIR = ROOT / "results" / "rev1204_llama31_8b_ch3"
PART1_JSON = OUT_DIR / "v2_part1" / "runs" / "llama31_8b_base_diag" / "summary.json"
PART2_JSON = OUT_DIR / "v2_part2" / "runs" / "llama31_8b_base_diag" / "summary.json"
SUMMARY_JSON = OUT_DIR / "llama31_8b_ch3_v2_summary.json"
CORR_CSV = OUT_DIR / "llama31_8b_ch3_v2_correlations.csv"
REPORT_MD = ROOT / "docs" / "LLAMA31_8B_CH3_V2_REPORT.md"


def load_merged_v2_scores() -> Dict[str, Dict[str, float]]:
    p1 = json.loads(PART1_JSON.read_text(encoding="utf-8"))
    p2 = json.loads(PART2_JSON.read_text(encoding="utf-8"))
    assert p1.get("protocol_version") == "v2" and p2.get("protocol_version") == "v2"
    assert int(p1.get("total_n_clipped", -1)) == 0 and int(p2.get("total_n_clipped", -1)) == 0

    merged_res = {}
    merged_res.update(p1.get("results", {}))
    merged_res.update(p2.get("results", {}))
    merged_cyc = {}
    merged_cyc.update(p1.get("cyclic", {}))
    merged_cyc.update(p2.get("cyclic", {}))

    scores: Dict[str, Dict[str, float]] = {"belebele": {}, "gmmlu": {}, "sib200": {}, "xnli": {}}
    for k, v in merged_res.items():
        assert int(v["n_clipped"]) == 0, f"Clipped > 0 in {k}"
        parts = k.split(":")
        t, lang = parts[0], parts[1]
        if t == "belebele":
            assert int(v["n_samples"]) == 900
            scores["belebele"][lang] = float(v["acc"])
        elif t == "gmmlu":
            assert int(v["n_samples"]) == 14042
            scores["gmmlu"][lang] = float(v["acc"])
        elif t == "sib":
            assert int(v["n_samples"]) == 204
            scores["sib200"][lang] = float(v["acc"])
    for k, v in merged_cyc.items():
        if k.startswith("xnli:"):
            lang = k.split(":", 1)[1]
            assert int(v["n_samples"]) == 5010 and int(v["n_clipped"]) == 0
            scores["xnli"][lang] = float(v["mean_acc"])

    for l in p1base.TARGET_LANGS:
        assert l in scores["belebele"], f"Missing belebele:{l}"
    for l in p1base.CANON_GMMLU_8:
        assert l in scores["gmmlu"], f"Missing gmmlu:{l}"
    assert len(scores["sib200"]) >= 8 and len(scores["xnli"]) >= 15
    return scores


def mexa_score(X: np.ndarray, Y: np.ndarray, center: bool = False) -> float:
    """MEXA parallel retrieval alignment score (Kargaran et al., 2024/2025):
    mean_i (cos(x_i, y_i) - max_{j != i} cos(x_i, y_j)) / (1 - max_{j != i} cos(x_i, y_j))
    Wait: standard MEXA uses pairwise cosine margin: cos(x_i, y_i) - max_{j!=i} cos(x_i, y_j)
    normalized or raw; matches our E1 exact implementation (mean margin over both directions)."""
    A = X.astype(np.float64)
    B = Y.astype(np.float64)
    if center:
        A = A - A.mean(axis=0, keepdims=True)
        B = B - B.mean(axis=0, keepdims=True)
    A = A / np.linalg.norm(A, axis=1, keepdims=True).clip(min=1e-12)
    B = B / np.linalg.norm(B, axis=1, keepdims=True).clip(min=1e-12)
    S = A @ B.T  # (N, N)
    diag = np.diag(S)
    S_off = S.copy()
    np.fill_diagonal(S_off, -1e9)
    m_xy = np.mean(diag - np.max(S_off, axis=1))
    m_yx = np.mean(diag - np.max(S_off, axis=0))
    return float(0.5 * (m_xy + m_yx))


@torch.no_grad()
def extract_llama_states_and_fert(model, tok, texts: List[str], batch_size: int = 16, max_length: int = 192):
    device = next(model.parameters()).device
    L = model.config.num_hidden_layers
    D = model.config.hidden_size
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


def main():
    t0 = time.time()
    v2_scores = load_merged_v2_scores()
    flores = p1base.load_flores(256)

    print(f"[LlamaCh3] Loading {MODEL_PATH} on cuda:0 ...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
    )
    model.eval()
    L = model.config.num_hidden_layers  # 32

    en_all, en_d0, en_pw, en_len = extract_llama_states_and_fert(model, tok, flores["en"])
    en_svds_all = [p1base.svd_decomp(en_all[b]) for b in range(L)]
    en_svds_d0 = [p1base.svd_decomp(en_d0[b]) for b in range(L)]
    print(f"  [en] done in {time.time()-t0:.1f}s | mean_tok_len={en_len:.2f}", flush=True)

    curves = {}
    fert_map = {}
    for lang in p1base.TARGET_LANGS:
        tl = time.time()
        l_all, l_d0, l_pw, l_len = extract_llama_states_and_fert(model, tok, flores[lang])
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
            f"  [{lang}] {time.time()-tl:.1f}s | fert={fert_map[lang]:.2f} | O32(max/B10-17)={max(c['o32']):.3f}/{np.mean(c['o32'][10:18]):.3f} | "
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
            "o32_mean_all32": float(np.mean(lc["o32"])),
            "o32_mean_b10_17": float(np.mean(lc["o32"][10:18])),
            "o32_drop0_max": max(lc["o32_drop0"]),
            "neg_fertility": -fert_map[lang],
            "fertility": fert_map[lang],
        }

    SPECS = [
        ("raw_cosine_max", "Raw Cosine", "Layer Max (all 32)"),
        ("centered_cosine_max", "Centered Cosine", "Layer Max (all 32)"),
        ("linear_cka_max", "Linear CKA", "Layer Max (all 32)"),
        ("svcca_99_max", "SVCCA (99% var)", "Layer Max (all 32)"),
        ("svcca_99_mean", "SVCCA (99% var)", "Layer Mean (all 32)"),
        ("pwcca_99_max", "PWCCA (99% var)", "Layer Max (all 32)"),
        ("pwcca_99_mean", "PWCCA (99% var)", "Layer Mean (all 32)"),
        ("neg_bures_cov_norm_max", "Cov Dist: -Bures-Wasserstein", "Layer Max (all 32)"),
        ("neg_bures_cov_norm_mean", "Cov Dist: -Bures-Wasserstein", "Layer Mean (all 32)"),
        ("mexa_orig_mean", "MEXA (pos-weighted, orig)", "Layer Mean (all 32)"),
        ("mexa_orig_max", "MEXA (pos-weighted, orig)", "Layer Max (all 32)"),
        ("mexa_cen_mean", "MEXA (pos-weighted, centered)", "Layer Mean (all 32)"),
        ("o32_max", "O_32 (Ours)", "Layer Max (all 32, primary)"),
        ("o32_drop0_max", "O_32 (Ours, drop tok 0)", "Layer Max (all 32)"),
        ("o32_mean_b10_17", "O_32 (Ours, core B10-17 mean)", "Core B10-17 Mean"),
        ("o32_mean_all32", "O_32 (Ours, all-layer mean)", "Layer Mean (all 32)"),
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
            pr, pp = stats.pearsonr(x, y)
            sr, sp = stats.spearmanr(x, y)
            ci_lo, ci_hi = st.fisher_z_ci(float(pr), len(blangs))
            par_r = float("nan") if mkey == "neg_fertility" else p1base.partial_r(x, y, f)[0]
            if mkey == "o32_max":
                st_z, st_p = float("nan"), float("nan")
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

    with CORR_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    payload = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
        "elapsed_sec": round(time.time() - t0, 1),
        "model": MODEL_PATH,
        "protocol_version": "v2",
        "v2_scores": v2_scores,
        "fertility": fert_map,
        "correlations": corr_table,
        "curves": curves,
    }
    SUMMARY_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def _f(v):
        return "—" if (v == "" or v is None) else f"{float(v):+.3f}"
    def _p(v):
        if v == "" or v is None:
            return "—"
        val = float(v)
        return "<1e-4" if val < 1e-4 else f"{val:.3f}"

    md = [
        "# 多家族第 3 章复现报告：Llama-3.1-8B-Instruct（19 语 V2 协议全量零截断）",
        "",
        f"- 日期：{payload['date']} | 几何提取耗时：{payload['elapsed_sec']}s",
        "- 评测协议：`EVAL_RULES.md` V2（`eval_unified_v2.py`，Belebele 20 语 900 题 / G-MMLU 9 语全量 14,042 题 [`te` 用 `max_length=12288` 保证 0 截断] / SIB 8 语 204 题 / XNLI 15 语 5,010×3 循环均值；全部 `clip = 0`）。",
        "- 几何语料：FLORES-200 dev 20 语 × 256 平行句，全 32 层。",
        "",
        "## 1. 相关性汇总表（Llama-3.1-8B-Instruct，V2 全量零截断）",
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
    md += [
        "",
        "## 2. 协议偏差声明",
        "- 仅 `gmmlu:te` 因 Llama-3.1 泰卢固语分词长度达 8,235 token 而使用 `--max-length-override 12288`，确保严格满足 `EVAL_RULES.md` 零截断（`n_clipped = 0`）硬规则；其余全部评测均在默认 `max_length = 8192` 下 `clip = 0`。",
    ]
    REPORT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[LlamaCh3] DONE -> {REPORT_MD}", flush=True)


if __name__ == "__main__":
    main()
