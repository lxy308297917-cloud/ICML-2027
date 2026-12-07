#!/usr/bin/env python3
"""
Rev1206 Statistical Significance Engine (10,000-Resample Paired Bootstrap & Exact McNemar).

Computes exact paired comparisons of GeoNS-FFT V2 (k=0..192, outer-open, s500) against ALL 12
other lr=1e-5 FP32-master full-parameter models on:
  - Per-benchmark binary item vectors:
      * Belebele-SW (n=900)
      * Global-MMLU-SW (n=14,042)
      * XNLI-SW (n=5,010 x 3 cyclic shifts = 15,030, clustered by item id)
      * SIB-200-SW (n=204)
      * GSM8K (n=1,319, flexible-extract)
      * IFEval (n=541, prompt_level_strict_acc)
      * HumanEval+ (n=164, plus_pass)
  - Composite paired block bootstrap (10,000 resamples, seed=2027):
      * SW-3 = (Belebele + G-MMLU + XNLI_3cyc) / 3
      * EN3  = (GSM8K + IFEval + HumanEval+) / 3
"""
from __future__ import annotations

import glob
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats

WORKTREE = Path(__file__).resolve().parents[1]
RAW_WT = Path("/data1/lixiaoyang/worktrees/icml27_rev1206")
REPO = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
OUT_DIR = WORKTREE / "results" / "rev1206_stats"
REPORT_MD = WORKTREE / "docs" / "REV1206_WEEK1_SIGNIFICANCE_REPORT.md"

N_BOOT = 10000
SEED = 2027

# Exact mapping of all 13 lr=1e-5 FP32-master step_500 arms (v2_mc_dir, gen_eval_dir)
ARMS = [
    ("geons_fft_v2_k0_192", "GeoNS-FFT V2 (`k=0..192`, 主推)",
     RAW_WT / "results/rev1206_week1/v2_mc/runs/geons_fft_v2_k0_192_s500",
     RAW_WT / "results/rev1206_week1/gen_eval/geons_fft_v2_k0_192_s500"),
    ("geons_fft_v2_k32_192", "GeoNS-FFT V2 (`k=32..192`)",
     RAW_WT / "results/rev1206_week1/v2_mc/runs/geons_fft_v2_k32_192_s500",
     RAW_WT / "results/rev1206_week1/gen_eval/geons_fft_v2_k32_192_s500"),
    ("uniform_ns_gpm_fft", "Uniform-NS / GPM (等秩)",
     RAW_WT / "results/rev1206_week1/v2_mc/runs/uniform_ns_gpm_fft_s500",
     RAW_WT / "results/rev1206_week1/gen_eval/uniform_ns_gpm_fft_s500"),
    ("uniform_ridge_fft", "Uniform-Ridge (AlphaEdit)",
     RAW_WT / "results/rev1206_week1/v2_mc/runs/uniform_ridge_fft_s500",
     RAW_WT / "results/rev1206_week1/gen_eval/uniform_ridge_fft_s500"),
    ("ns_fft_v1_s500", "NS-FFT V1 (`s500`, 0-code)",
     RAW_WT / "results/rev1206_w1_3/v2_mc/runs/ns_fft_v1_lr1e5_s500",
     RAW_WT / "results/rev1206_w1_3/gen_eval/ns_fft_v1_lr1e5_s500"),
    ("pd_geoba_full_s500", "PD-GeoBA-Full (`s500`)",
     RAW_WT / "results/rev1206_w1_3/v2_mc/runs/pd_geoba_full_lr1e5_s500",
     RAW_WT / "results/rev1206_w1_3/gen_eval/pd_geoba_full_lr1e5_s500"),
    ("self_replay_s400", "Self-Replay (`max768, s400`)",
     RAW_WT / "results/rev1206_week1/v2_mc/runs/self_replay_fft_lr1e5_max768_s400",
     RAW_WT / "results/rev1206_week1/gen_eval/self_replay_fft_lr1e5_max768_s400"),
    ("self_replay_s500", "Self-Replay (`max768, s500`)",
     RAW_WT / "results/rev1206_week1/v2_mc/runs/self_replay_fft_lr1e5_max768_s500",
     RAW_WT / "results/rev1206_week1/gen_eval/self_replay_fft_lr1e5_max768_s500"),
    ("geofreeze_m1_fft", "GeoFreeze / M1-FFT (`B12–23`)",
     REPO / "results/rev1204_m1_fft/v2_mc/runs/m1_fft_lr1e5_s500",
     REPO / "results/rev1204_m1_fft/gen_eval/m1_fft_lr1e5_s500"),
    ("ewc_fft", "EWC FFT (`λ=100`)",
     REPO / "results/rev1204_lr1e5_methods/v2_mc/runs/ewc_fft_lr1e5_s500",
     REPO / "results/rev1204_lr1e5_methods/gen_eval/ewc_fft_lr1e5_s500"),
    ("lwf_kl_w0p05", "LwF-KL FullVocab (`λ=0.05`)",
     RAW_WT / "results/rev1206_week1/v2_mc/runs/lwf_kl_fullvocab_fft_lr1e5_w0p05_s500",
     RAW_WT / "results/rev1206_week1/gen_eval/lwf_kl_fullvocab_fft_lr1e5_w0p05_s500"),
    ("lwf_kl_w0p20", "LwF-KL FullVocab (`λ=0.20`)",
     RAW_WT / "results/rev1206_week1/v2_mc/runs/lwf_kl_fullvocab_fft_lr1e5_w0p20_s500",
     RAW_WT / "results/rev1206_week1/gen_eval/lwf_kl_fullvocab_fft_lr1e5_w0p20_s500"),
    ("mofo_fft", "MoFO (`1e-5`)",
     REPO / "results/rev1204_lr1e5_methods/v2_mc/runs/mofo_fft_lr1e5_s500",
     REPO / "results/rev1204_lr1e5_methods/gen_eval/mofo_fft_lr1e5_s500"),
    ("fft_lr1e5", "FFT (`1e-5`)",
     REPO / "results/rev1204_fft_lr_sweep/v2_mc/runs/sw_fft_lr1e5_s500",
     REPO / "results/rev1204_fft_lr_sweep/gen_eval/sw_fft_lr1e5_s500"),
]


def load_mc_vec(path: Path) -> np.ndarray:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows.sort(key=lambda r: int(r["idx"]))
    return np.array([int(r["correct"]) for r in rows], dtype=np.float64)


def load_xnli_item_mean(mc_dir: Path) -> np.ndarray:
    v0 = load_mc_vec(mc_dir / "items_xnli_sw.jsonl")
    v1 = load_mc_vec(mc_dir / "items_xnli_sw_shift1.jsonl")
    v2 = load_mc_vec(mc_dir / "items_xnli_sw_shift2.jsonl")
    assert len(v0) == len(v1) == len(v2) == 5010
    return (v0 + v1 + v2) / 3.0


def load_gsm8k_vec(gen_dir: Path) -> np.ndarray:
    files = sorted(glob.glob(str(gen_dir / "core/results/*/samples_*gsm8k*.jsonl")))
    assert files, f"Missing GSM8K samples in {gen_dir}"
    by_doc = {}
    for line in Path(files[-1]).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("filter") == "flexible-extract":
            by_doc[int(r["doc_id"])] = float(r["exact_match"])
    assert len(by_doc) == 1319, f"Expected 1319 GSM8K docs, got {len(by_doc)} in {files[-1]}"
    return np.array([by_doc[i] for i in range(1319)], dtype=np.float64)


def load_ifeval_vec(gen_dir: Path) -> np.ndarray:
    files = sorted(glob.glob(str(gen_dir / "core/results/*/samples_*ifeval*.jsonl")))
    assert files, f"Missing IFEval samples in {gen_dir}"
    by_doc = {}
    for line in Path(files[-1]).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        by_doc[int(r["doc_id"])] = 1.0 if r["prompt_level_strict_acc"] else 0.0
    assert len(by_doc) == 541, f"Expected 541 IFEval docs, got {len(by_doc)}"
    return np.array([by_doc[i] for i in range(541)], dtype=np.float64)


def load_he_plus_vec(gen_dir: Path) -> np.ndarray:
    vec = []
    for i in range(164):
        p = gen_dir / "humaneval" / "execution" / "samples" / str(i) / "result.json"
        r = json.loads(p.read_text(encoding="utf-8"))
        vec.append(1.0 if r.get("plus_pass") else 0.0)
    return np.array(vec, dtype=np.float64)


def load_arm_vectors(mc_dir: Path, gen_dir: Path) -> Dict[str, np.ndarray]:
    return {
        "belebele": load_mc_vec(mc_dir / "items_belebele_sw.jsonl"),
        "gmmlu": load_mc_vec(mc_dir / "items_gmmlu_sw.jsonl"),
        "xnli": load_xnli_item_mean(mc_dir),
        "sib": load_mc_vec(mc_dir / "items_sib_sw.jsonl"),
        "gsm8k": load_gsm8k_vec(gen_dir),
        "ifeval": load_ifeval_vec(gen_dir),
        "he_plus": load_he_plus_vec(gen_dir),
    }


def paired_bootstrap_diff(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT) -> dict:
    diff = (a - b) * 100.0
    obs = float(diff.mean())
    n = len(diff)
    # Vectorized in chunks of 2000 for speed & low memory
    boots = np.empty(n_boot, dtype=np.float64)
    for s in range(0, n_boot, 2000):
        k = min(2000, n_boot - s)
        idx = rng.integers(0, n, size=(k, n))
        boots[s : s + k] = diff[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    # Two-sided bootstrap p-value (percentile sign test + normal check)
    p_lo = float((boots <= 0.0).mean())
    p_hi = float((boots >= 0.0).mean())
    p_boot = min(1.0, 2.0 * min(p_lo, p_hi))
    # Exact McNemar when binary
    p_mcn = None
    if np.all((a == 0) | (a == 1)) and np.all((b == 0) | (b == 1)):
        n10 = int(((a == 1) & (b == 0)).sum())
        n01 = int(((a == 0) & (b == 1)).sum())
        if n10 + n01 > 0:
            p_mcn = float(stats.binomtest(n10, n10 + n01, 0.5).pvalue)
        else:
            p_mcn = 1.0
    return {
        "mean_a": round(float(a.mean() * 100.0), 2),
        "mean_b": round(float(b.mean() * 100.0), 2),
        "delta_pp": round(obs, 2),
        "ci95_lo": round(ci_lo, 2),
        "ci95_hi": round(ci_hi, 2),
        "p_boot": round(p_boot, 5),
        "p_mcnemar": None if p_mcn is None else round(p_mcn, 5),
    }


def composite_bootstrap_diff(
    va: Dict[str, np.ndarray], vb: Dict[str, np.ndarray], keys: Tuple[str, ...], rng: np.random.Generator, n_boot: int = N_BOOT
) -> dict:
    obs = float(np.mean([(va[k] - vb[k]).mean() * 100.0 for k in keys]))
    boots = np.zeros(n_boot, dtype=np.float64)
    for k in keys:
        diff = (va[k] - vb[k]) * 100.0
        n = len(diff)
        for s in range(0, n_boot, 2000):
            m = min(2000, n_boot - s)
            idx = rng.integers(0, n, size=(m, n))
            boots[s : s + m] += diff[idx].mean(axis=1) / float(len(keys))
    ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    p_boot = min(1.0, 2.0 * min(float((boots <= 0.0).mean()), float((boots >= 0.0).mean())))
    return {
        "mean_a": round(float(np.mean([va[k].mean() * 100.0 for k in keys])), 2),
        "mean_b": round(float(np.mean([vb[k].mean() * 100.0 for k in keys])), 2),
        "delta_pp": round(obs, 2),
        "ci95_lo": round(ci_lo, 2),
        "ci95_hi": round(ci_hi, 2),
        "p_boot": round(p_boot, 5),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    vecs = {}
    for aid, label, mc_d, gen_d in ARMS:
        vecs[aid] = load_arm_vectors(mc_d, gen_d)
        sw3 = np.mean([vecs[aid][k].mean() * 100.0 for k in ("belebele", "gmmlu", "xnli")])
        en3 = np.mean([vecs[aid][k].mean() * 100.0 for k in ("gsm8k", "ifeval", "he_plus")])
        print(f"[Stats] Loaded {aid:24s} | SW3={sw3:.2f} | EN3={en3:.2f}", flush=True)

    ref_id = "geons_fft_v2_k0_192"
    ref_v = vecs[ref_id]
    rng = np.random.default_rng(SEED)

    comparisons = {}
    for aid, label, _, _ in ARMS:
        if aid == ref_id:
            continue
        bv = vecs[aid]
        res = {
            "label": label,
            "sw_bgs": composite_bootstrap_diff(ref_v, bv, ("belebele", "gmmlu", "sib"), rng),
            "sw3": composite_bootstrap_diff(ref_v, bv, ("belebele", "gmmlu", "xnli"), rng),
            "en3": composite_bootstrap_diff(ref_v, bv, ("gsm8k", "ifeval", "he_plus"), rng),
        }
        for k in ("belebele", "gmmlu", "xnli", "sib", "gsm8k", "ifeval", "he_plus"):
            res[k] = paired_bootstrap_diff(ref_v[k], bv[k], rng)
        comparisons[aid] = res
        print(
            f"[Stats] GeoNS-k0 vs {aid:22s} | dSW3={res['sw3']['delta_pp']:+.2f} [{res['sw3']['ci95_lo']:+.2f},{res['sw3']['ci95_hi']:+.2f}] p={res['sw3']['p_boot']:.4f} | "
            f"dEN3={res['en3']['delta_pp']:+.2f} [{res['en3']['ci95_lo']:+.2f},{res['en3']['ci95_hi']:+.2f}] p={res['en3']['p_boot']:.4f}",
            flush=True,
        )

    payload = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
        "n_boot": N_BOOT,
        "seed": SEED,
        "reference_arm": ref_id,
        "comparisons": comparisons,
    }
    (OUT_DIR / "week1_paired_bootstrap_10k.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def _p(v: float) -> str:
        return "<0.0001" if v < 1e-4 else f"{v:.4f}"

    md = [
        "# Rev1206 Week 1 全参主表配对 Bootstrap 显著性检验报告（10,000 次重采样）",
        "",
        f"- 日期：{payload['date']} | 基准主方法：`GeoNS-FFT V2 (k=0..192, outer-open, s500)` (`SW-3 = 49.94`, `EN3 = 80.83`)",
        "- 统计方法：对每个基准的逐题 0/1 预测向量做 10,000 次配对 Bootstrap（`seed=2027`），`SW-3` 与 `EN3` 为三基准联合块配对 Bootstrap；单基准同步计算精确双侧 McNemar 检验。",
        "",
        "## 1. 主方法 `GeoNS-FFT V2 (k=0..192)` vs 全部全参对照（主目标语均值 `Bel+GML+SIB`、含 XNLI `SW-3` 与 `EN3`）",
        "",
        "| 对照方法 (`s500`) | **Δ(Bel+GML+SIB) [95% CI]** | **p_boot (BGS)** | ΔSW-3(含XNLI) [95% CI] | p_boot (SW-3) | **ΔEN3 [95% CI]** | **p_boot (EN3)** | ΔGSM8K (p_McN) | ΔIFEval (p_McN) | ΔHE+ (p_McN) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for aid, label, _, _ in ARMS:
        if aid == ref_id:
            continue
        c = comparisons[aid]
        bgs, s, e = c["sw_bgs"], c["sw3"], c["en3"]
        g, i, h = c["gsm8k"], c["ifeval"], c["he_plus"]
        md.append(
            f"| {label} | **{bgs['delta_pp']:+.2f} [{bgs['ci95_lo']:+.2f}, {bgs['ci95_hi']:+.2f}]** | **{_p(bgs['p_boot'])}** | "
            f"{s['delta_pp']:+.2f} [{s['ci95_lo']:+.2f}, {s['ci95_hi']:+.2f}] | {_p(s['p_boot'])} | "
            f"**{e['delta_pp']:+.2f} [{e['ci95_lo']:+.2f}, {e['ci95_hi']:+.2f}]** | **{_p(e['p_boot'])}** | "
            f"{g['delta_pp']:+.2f} ({_p(g['p_mcnemar'])}) | {i['delta_pp']:+.2f} ({_p(i['p_mcnemar'])}) | {h['delta_pp']:+.2f} ({_p(h['p_mcnemar'])}) |"
        )
    md.append("")
    REPORT_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"[Stats] DONE -> {REPORT_MD}", flush=True)


if __name__ == "__main__":
    main()
