#!/usr/bin/env python3
"""
Rev1203 T0.3: Statistical Verification Toolkit (Zero-Fabrication Rigor).

Implements four core statistical tests required by docs/REVISION_PLAN_FOR_AGENT_20261203.md:
  1. Paired Bootstrap (10,000 resamples, deterministic seed) from per-item evaluation outputs:
     - Supports lm-eval --log_samples JSONLs (GSM8K flexible-extract, IFEval prompt_level_strict_acc,
       Belebele, XNLI, SIB, Global-MMLU)
     - Supports EvalPlus HumanEval+ per-task execution JSONs (model_evaluation-results.json)
     - Supports Unified Protocol v2 per-item JSONLs (results/rev1203_unified_eval/runs/*/items_*.jsonl)
     - Computes per-task AND composite (e.g. EN3 = mean(GSM8K, IFEval, HumanEval+)) delta + 95% CI + p-value.
  2. Fisher-z 95% Confidence Interval for Pearson correlation r.
  3. Steiger's / Williams' Z-test (two-sided) for comparing two dependent correlations sharing a common
     variable: r(X1, Y) vs r(X2, Y) on the same N languages (exact Steiger 1980 Eq. 14 / Williams t-test).
  4. Language-level Bootstrap (10,000 resamples over languages) for 95% CI of correlation differences
     (Delta Pearson r, Delta Spearman rho, Delta partial Pearson r controlling for fertility).

Strictly read-only on historical results/ and eval_runs*/.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

PROJECT_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")


# ---------------------------------------------------------------------------
# 1. Per-Item Score Loaders (lm-eval, HumanEval+, Unified v2)
# ---------------------------------------------------------------------------
def load_lmeval_gsm8k(eval_run_dir: Path) -> Dict[int, float]:
    files = sorted(eval_run_dir.glob("core/**/samples_sft_v1_gsm8k*.jsonl"))
    assert files, f"No GSM8K samples jsonl in {eval_run_dir}"
    out: Dict[int, float] = {}
    for line in files[-1].open("r", encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("filter") == "flexible-extract":
            out[int(r["doc_id"])] = float(r["exact_match"])
    return out


def load_lmeval_ifeval(eval_run_dir: Path) -> Dict[int, float]:
    files = sorted(eval_run_dir.glob("core/**/samples_sft_v1_ifeval*.jsonl"))
    assert files, f"No IFEval samples jsonl in {eval_run_dir}"
    out: Dict[int, float] = {}
    for line in files[-1].open("r", encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("filter", "none") == "none":
            out[int(r["doc_id"])] = 1.0 if bool(r["prompt_level_strict_acc"]) else 0.0
    return out


def load_humaneval_plus(eval_run_dir: Path) -> Dict[str, float]:
    p = eval_run_dir / "humaneval" / "execution" / "model_evaluation-results.json"
    assert p.exists(), f"No HumanEval+ model_evaluation-results.json in {eval_run_dir}"
    rows = json.loads(p.read_text(encoding="utf-8"))
    assert isinstance(rows, list)
    return {str(r["task_id"]): (1.0 if bool(r["plus_pass"]) else 0.0) for r in rows}


def load_unified_v2_items(items_jsonl: Path) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for line in items_jsonl.open("r", encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        key = str(r.get("id", r.get("idx")))
        out[key] = float(r["correct"])
    return out


# ---------------------------------------------------------------------------
# 2. Paired Bootstrap (Single Task & Multi-Task Composite like EN3)
# ---------------------------------------------------------------------------
def paired_bootstrap_single(
    scores_a: Dict,
    scores_b: Dict,
    n_boot: int = 10000,
    seed: int = 42,
    scale: float = 100.0,
) -> dict:
    common_keys = sorted(set(scores_a.keys()) & set(scores_b.keys()))
    assert len(common_keys) > 0, "No overlapping item keys for paired bootstrap"
    a = np.array([scores_a[k] for k in common_keys], dtype=np.float64) * scale
    b = np.array([scores_b[k] for k in common_keys], dtype=np.float64) * scale
    diff = a - b
    obs_a = float(np.mean(a))
    obs_b = float(np.mean(b))
    obs_diff = float(np.mean(diff))

    rng = np.random.default_rng(seed)
    n = len(common_keys)
    # Vectorized chunked bootstrap to keep memory bounded for large N (e.g., 14k GMMLU)
    boot_diffs = np.empty(n_boot, dtype=np.float64)
    chunk = 1000 if n <= 6000 else 250
    for s in range(0, n_boot, chunk):
        m = min(chunk, n_boot - s)
        idx = rng.integers(0, n, size=(m, n))
        boot_diffs[s : s + m] = diff[idx].mean(axis=1)

    ci_lo, ci_hi = np.percentile(boot_diffs, [2.5, 97.5])
    # Two-sided bootstrap p-value testing H0: diff == 0
    p_two = float(2.0 * min(np.mean(boot_diffs <= 0.0), np.mean(boot_diffs >= 0.0)))
    p_two = min(1.0, p_two)
    n_a_only = int(np.sum((a > b)))
    n_b_only = int(np.sum((b > a)))
    return {
        "n_items": n,
        "mean_a": round(obs_a, 2),
        "mean_b": round(obs_b, 2),
        "diff_a_minus_b": round(obs_diff, 2),
        "ci95_lo": round(float(ci_lo), 2),
        "ci95_hi": round(float(ci_hi), 2),
        "p_two_sided": round(p_two, 4),
        "discordant_a_wins": n_a_only,
        "discordant_b_wins": n_b_only,
        "n_boot": n_boot,
    }


def paired_bootstrap_composite(
    task_pairs: Dict[str, Tuple[Dict, Dict]],
    n_boot: int = 10000,
    seed: int = 42,
    scale: float = 100.0,
) -> dict:
    """
    Stratified paired bootstrap across multiple benchmarks (e.g., EN3 = equal-weight mean of
    GSM8K, IFEval, HumanEval+): resamples within each benchmark independently on every draw,
    then averages the equal-weight composite score.
    """
    per_task = {}
    rng = np.random.default_rng(seed)
    boot_comp_a = np.zeros(n_boot, dtype=np.float64)
    boot_comp_b = np.zeros(n_boot, dtype=np.float64)
    obs_a_list, obs_b_list = [], []

    for i, (tname, (sa, sb)) in enumerate(task_pairs.items()):
        per_task[tname] = paired_bootstrap_single(sa, sb, n_boot=n_boot, seed=seed + i + 1, scale=scale)
        common_keys = sorted(set(sa.keys()) & set(sb.keys()))
        a = np.array([sa[k] for k in common_keys], dtype=np.float64) * scale
        b = np.array([sb[k] for k in common_keys], dtype=np.float64) * scale
        obs_a_list.append(float(np.mean(a)))
        obs_b_list.append(float(np.mean(b)))
        n = len(common_keys)
        chunk = 1000 if n <= 6000 else 250
        ba = np.empty(n_boot, dtype=np.float64)
        bb = np.empty(n_boot, dtype=np.float64)
        for s in range(0, n_boot, chunk):
            m = min(chunk, n_boot - s)
            idx = rng.integers(0, n, size=(m, n))
            ba[s : s + m] = a[idx].mean(axis=1)
            bb[s : s + m] = b[idx].mean(axis=1)
        boot_comp_a += ba / len(task_pairs)
        boot_comp_b += bb / len(task_pairs)

    boot_diff = boot_comp_a - boot_comp_b
    obs_a = float(np.mean(obs_a_list))
    obs_b = float(np.mean(obs_b_list))
    obs_diff = obs_a - obs_b
    ci_lo, ci_hi = np.percentile(boot_diff, [2.5, 97.5])
    p_two = float(min(1.0, 2.0 * min(np.mean(boot_diff <= 0.0), np.mean(boot_diff >= 0.0))))
    return {
        "composite_tasks": list(task_pairs.keys()),
        "mean_a": round(obs_a, 2),
        "mean_b": round(obs_b, 2),
        "diff_a_minus_b": round(obs_diff, 2),
        "ci95_lo": round(float(ci_lo), 2),
        "ci95_hi": round(float(ci_hi), 2),
        "p_two_sided": round(p_two, 4),
        "n_boot": n_boot,
        "per_task": per_task,
    }


# ---------------------------------------------------------------------------
# 3. Fisher-z CI, Steiger's Dependent Correlation Test, Language Bootstrap
# ---------------------------------------------------------------------------
def fisher_z_ci(r: float, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """95% Fisher-z confidence interval for Pearson r (requires n >= 4)."""
    if n < 4 or not math.isfinite(r):
        return (float("nan"), float("nan"))
    r_clip = max(-0.999999, min(0.999999, float(r)))
    z = 0.5 * math.log((1.0 + r_clip) / (1.0 - r_clip))
    se = 1.0 / math.sqrt(n - 3)
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    return (round(math.tanh(z - z_crit * se), 4), round(math.tanh(z + z_crit * se), 4))


def steiger_dependent_corr_test(x1: np.ndarray, x2: np.ndarray, y: np.ndarray) -> dict:
    """
    Tests H0: r(x1, y) == r(x2, y) for two dependent correlations sharing common variable y.
    Reports BOTH Steiger's Z (1980, Eq. 14) and Williams' exact t-statistic (df = n - 3).
    """
    x1 = np.asarray(x1, dtype=np.float64)
    x2 = np.asarray(x2, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    r13 = float(stats.pearsonr(x1, y)[0])  # r(x1, y)
    r23 = float(stats.pearsonr(x2, y)[0])  # r(x2, y)
    r12 = float(stats.pearsonr(x1, x2)[0]) # r(x1, x2)

    if n < 4:
        return {
            "n": n, "r1": round(r13, 4), "r2": round(r23, 4), "r12": round(r12, 4),
            "diff": round(r13 - r23, 4), "steiger_z": None, "steiger_p": None,
            "williams_t": None, "williams_p": None,
        }

    # Steiger's Z (1980) using Fisher-z transformed correlations
    z13 = np.arctanh(np.clip(r13, -0.999999, 0.999999))
    z23 = np.arctanh(np.clip(r23, -0.999999, 0.999999))
    r_bar2 = 0.5 * (r13 ** 2 + r23 ** 2)
    f_val = (1.0 - r12) / (2.0 * max(1.0 - r_bar2, 1e-12))
    f_val = min(f_val, 1.0 / max(1.0 - r_bar2, 1e-12))  # guard numerical edge
    h_val = (1.0 - f_val * r_bar2) / max(1.0 - r_bar2, 1e-12)
    denom_z = math.sqrt(max(2.0 * (1.0 - r12) * h_val, 1e-12) / (n - 3))
    steiger_z = float((z13 - z23) / denom_z)
    steiger_p = float(2.0 * stats.norm.sf(abs(steiger_z)))

    # Williams' (1959) t-test (exact small-sample dependent correlation test, df = n - 3)
    det_r = max(1.0 - r13 ** 2 - r23 ** 2 - r12 ** 2 + 2.0 * r13 * r23 * r12, 1e-12)
    r_bar = 0.5 * (r13 + r23)
    denom_t = math.sqrt(
        (2.0 * (n - 1) / (n - 3)) * det_r + (r_bar ** 2) * ((1.0 - r12) ** 3)
    )
    williams_t = float((r13 - r23) * math.sqrt((n - 1) * (1.0 + r12)) / max(denom_t, 1e-12))
    williams_p = float(2.0 * stats.t.sf(abs(williams_t), df=n - 3))

    return {
        "n": n,
        "r1": round(r13, 4),
        "r1_fisher_ci95": list(fisher_z_ci(r13, n)),
        "r2": round(r23, 4),
        "r2_fisher_ci95": list(fisher_z_ci(r23, n)),
        "r12": round(r12, 4),
        "diff_r1_minus_r2": round(r13 - r23, 4),
        "steiger_z": round(steiger_z, 4),
        "steiger_p": round(steiger_p, 6),
        "williams_t": round(williams_t, 4),
        "williams_p": round(williams_p, 6),
    }


def _partial_r(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    if np.std(z) < 1e-12 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    rx = x - np.polyval(np.polyfit(z, x, 1), z)
    ry = y - np.polyval(np.polyfit(z, y, 1), z)
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return float("nan")
    return float(stats.pearsonr(rx, ry)[0])


def _vec_pearson(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vectorized row-wise Pearson r for arrays of shape (B, N)."""
    ac = a - a.mean(axis=1, keepdims=True)
    bc = b - b.mean(axis=1, keepdims=True)
    num = np.sum(ac * bc, axis=1)
    den = np.sqrt(np.sum(ac * ac, axis=1) * np.sum(bc * bc, axis=1))
    out = np.full(a.shape[0], np.nan, dtype=np.float64)
    valid = den > 1e-12
    out[valid] = num[valid] / den[valid]
    return out


def _vec_spearman(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vectorized row-wise Spearman rho via native scipy rankdata(axis=1)."""
    ra = stats.rankdata(a, axis=1)
    rb = stats.rankdata(b, axis=1)
    return _vec_pearson(ra, rb)


def _vec_partial_pearson(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Vectorized row-wise partial Pearson r(x, y | z) for shape (B, N)."""
    zc = z - z.mean(axis=1, keepdims=True)
    xc = x - x.mean(axis=1, keepdims=True)
    yc = y - y.mean(axis=1, keepdims=True)
    zz = np.sum(zc * zc, axis=1, keepdims=True)
    valid_z = (zz[:, 0] > 1e-12)
    zz_safe = np.where(zz > 1e-12, zz, 1.0)
    rx = xc - (np.sum(xc * zc, axis=1, keepdims=True) / zz_safe) * zc
    ry = yc - (np.sum(yc * zc, axis=1, keepdims=True) / zz_safe) * zc
    r = _vec_pearson(rx, ry)
    r[~valid_z] = np.nan
    return r


def language_bootstrap_corr_diff(
    x1: np.ndarray,
    x2: np.ndarray,
    y: np.ndarray,
    cov: Optional[np.ndarray] = None,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict:
    """
    Vectorized nonparametric bootstrap over languages (N resampled with replacement) for 95% CI
    of Delta Pearson r, Delta Spearman rho, and (if cov given) Delta partial Pearson r.
    """
    x1 = np.asarray(x1, dtype=np.float64)
    x2 = np.asarray(x2, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    cov = np.asarray(cov, dtype=np.float64) if cov is not None else None
    n = len(y)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))

    x1b, x2b, yb = x1[idx], x2[idx], y[idx]
    d_pearson = _vec_pearson(x1b, yb) - _vec_pearson(x2b, yb)
    d_pearson = d_pearson[np.isfinite(d_pearson)]

    d_spearman = _vec_spearman(x1b, yb) - _vec_spearman(x2b, yb)
    d_spearman = d_spearman[np.isfinite(d_spearman)]

    def _summarize(a: np.ndarray, obs: float) -> dict:
        if a.size == 0:
            return {"obs_diff": round(obs, 4), "ci95": [None, None], "p_two_sided": None, "n_valid": 0}
        lo, hi = np.percentile(a, [2.5, 97.5])
        p_two = float(min(1.0, 2.0 * min(np.mean(a <= 0.0), np.mean(a >= 0.0))))
        return {
            "obs_diff": round(obs, 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "p_two_sided": round(p_two, 4),
            "n_valid": int(a.size),
        }

    obs_r = float(stats.pearsonr(x1, y)[0] - stats.pearsonr(x2, y)[0])
    obs_s = float(stats.spearmanr(x1, y)[0] - stats.spearmanr(x2, y)[0])
    out = {
        "n_langs": n,
        "n_boot": n_boot,
        "delta_pearson": _summarize(d_pearson, obs_r),
        "delta_spearman": _summarize(d_spearman, obs_s),
    }
    if cov is not None:
        covb = cov[idx]
        d_partial = _vec_partial_pearson(x1b, yb, covb) - _vec_partial_pearson(x2b, yb, covb)
        d_partial = d_partial[np.isfinite(d_partial)]
        obs_p = _partial_r(x1, y, cov) - _partial_r(x2, y, cov)
        out["delta_partial_ctrl_fert"] = _summarize(d_partial, obs_p)
    return out


# ---------------------------------------------------------------------------
# 4. Built-in CLI Verification (Acceptance Criteria of T0.3)
# ---------------------------------------------------------------------------
def compare_en3_arms(arm_a_dir: Path, arm_b_dir: Path, n_boot: int = 10000, seed: int = 42) -> dict:
    pairs = {
        "gsm8k": (load_lmeval_gsm8k(arm_a_dir), load_lmeval_gsm8k(arm_b_dir)),
        "ifeval": (load_lmeval_ifeval(arm_a_dir), load_lmeval_ifeval(arm_b_dir)),
        "humaneval_plus": (load_humaneval_plus(arm_a_dir), load_humaneval_plus(arm_b_dir)),
    }
    return paired_bootstrap_composite(pairs, n_boot=n_boot, seed=seed)


def audit_metric_correlations_json(
    corr_json_path: Path,
    metric_a: str = "ov32_parallel_peak",
    metric_b: str = "centered_cosine_peak",
    n_boot: int = 10000,
    seed: int = 42,
) -> dict:
    data = json.loads(corr_json_path.read_text(encoding="utf-8"))
    geo = data["geometry"]
    scores = data["scores"]
    out = {
        "source_json": str(corr_json_path),
        "metric_a": metric_a,
        "metric_b": metric_b,
        "benchmarks": {},
    }
    for bkey, bscores in scores.items():
        langs = [l for l in bscores.keys() if l != "en" and l in geo]
        y = np.array([bscores[l] for l in langs], dtype=np.float64)
        x1 = np.array([geo[l][metric_a] for l in langs], dtype=np.float64)
        x2 = np.array([geo[l][metric_b] for l in langs], dtype=np.float64)
        fert = np.array([geo[l]["fertility"] for l in langs], dtype=np.float64)
        # Also test Steiger on fertility-residualized partial correlations!
        rx1 = x1 - np.polyval(np.polyfit(fert, x1, 1), fert)
        rx2 = x2 - np.polyval(np.polyfit(fert, x2, 1), fert)
        ry = y - np.polyval(np.polyfit(fert, y, 1), fert)
        out["benchmarks"][bkey] = {
            "langs": langs,
            "n_langs": len(langs),
            "raw_steiger": steiger_dependent_corr_test(x1, x2, y),
            "partial_ctrl_fert_steiger": steiger_dependent_corr_test(rx1, rx2, ry),
            "lang_bootstrap": language_bootstrap_corr_diff(x1, x2, y, cov=fert, n_boot=n_boot, seed=seed),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description="Rev1203 T0.3 Statistical Verification Toolkit")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_en3 = sub.add_parser("en3", help="Paired bootstrap EN3 comparison between two eval_runs directories")
    p_en3.add_argument("--arm-a", required=True)
    p_en3.add_argument("--arm-b", required=True)
    p_en3.add_argument("--n-boot", type=int, default=10000)
    p_en3.add_argument("--out-json", type=str, default=None)

    p_mc = sub.add_parser("mc", help="Paired bootstrap on two eval_unified_v2 items_*.jsonl files")
    p_mc.add_argument("--items-a", required=True)
    p_mc.add_argument("--items-b", required=True)
    p_mc.add_argument("--n-boot", type=int, default=10000)
    p_mc.add_argument("--out-json", type=str, default=None)

    p_corr = sub.add_parser("corr", help="Steiger test + Fisher-z CI + language bootstrap on correlation JSON")
    p_corr.add_argument("--json", required=True)
    p_corr.add_argument("--metric-a", default="ov32_parallel_peak")
    p_corr.add_argument("--metric-b", default="centered_cosine_peak")
    p_corr.add_argument("--n-boot", type=int, default=10000)
    p_corr.add_argument("--out-json", type=str, default=None)

    p_acc = sub.add_parser("verify_t03", help="Run full T0.3 acceptance suite and save JSON")
    p_acc.add_argument("--n-boot", type=int, default=10000)
    p_acc.add_argument("--out-json", default=str(PROJECT_ROOT / "results" / "rev1203_stats" / "t03_stats_verification.json"))

    args = ap.parse_args()

    if args.cmd == "en3":
        res = compare_en3_arms(Path(args.arm_a), Path(args.arm_b), n_boot=args.n_boot)
    elif args.cmd == "mc":
        res = paired_bootstrap_single(load_unified_v2_items(Path(args.items_a)), load_unified_v2_items(Path(args.items_b)), n_boot=args.n_boot)
    elif args.cmd == "corr":
        res = audit_metric_correlations_json(Path(args.json), args.metric_a, args.metric_b, n_boot=args.n_boot)
    elif args.cmd == "verify_t03":
        res = {
            "en3_pd_geoba_vs_fix_lwf_kl_lora": compare_en3_arms(
                PROJECT_ROOT / "eval_runs" / "pd_geoba_lora",
                PROJECT_ROOT / "eval_runs" / "fix_lwf_kl_lora",
                n_boot=args.n_boot,
            ),
            "en3_pd_geoba_vs_lora_all36": compare_en3_arms(
                PROJECT_ROOT / "eval_runs" / "pd_geoba_lora",
                PROJECT_ROOT / "eval_runs" / "baseline_lora_r64_all36",
                n_boot=args.n_boot,
            ),
            "en3_pd_geoba_vs_clean_self_replay_lora": compare_en3_arms(
                PROJECT_ROOT / "eval_runs" / "pd_geoba_lora",
                PROJECT_ROOT / "eval_runs" / "clean_self_replay_lora",
                n_boot=args.n_boot,
            ),
            "en3_pd_geoba_vs_clean_ewc_lora": compare_en3_arms(
                PROJECT_ROOT / "eval_runs" / "pd_geoba_lora",
                PROJECT_ROOT / "eval_runs" / "clean_ewc_lora",
                n_boot=args.n_boot,
            ),
            "corr_unclipped_o32_vs_centered_cosine": audit_metric_correlations_json(
                PROJECT_ROOT / "results" / "step6b_multibench_correlation_unclipped.json",
                "ov32_parallel_peak",
                "centered_cosine_peak",
                n_boot=args.n_boot,
            ),
            "corr_unclipped_o32_vs_raw_cosine": audit_metric_correlations_json(
                PROJECT_ROOT / "results" / "step6b_multibench_correlation_unclipped.json",
                "ov32_parallel_peak",
                "raw_cosine_peak",
                n_boot=args.n_boot,
            ),
            "corr_unclipped_o32_vs_linear_cka": audit_metric_correlations_json(
                PROJECT_ROOT / "results" / "step6b_multibench_correlation_unclipped.json",
                "ov32_parallel_peak",
                "linear_cka_peak",
                n_boot=args.n_boot,
            ),
        }
    else:
        raise ValueError(args.cmd)

    if getattr(args, "out_json", None):
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[stats_rev1203] Saved -> {out_p}")
    print(json.dumps(res, indent=2, ensure_ascii=False)[:4000])


if __name__ == "__main__":
    main()
