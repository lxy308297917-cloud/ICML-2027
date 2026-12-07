#!/usr/bin/env python3
"""
Rev1206 W2-2: Zero-Training V2 MC Revival of Existing Tier-2 LoRA Checkpoints
(Qwen3-8B, Llama-3.1-8B-Instruct, AR/BN/Seq3 LoRA).

All selected checkpoints are PEFT LoRA adapters (trained in FP32, unaffected by pure-BF16 FFT
AdamW rounding) whose locked Suite-A EN3 generation scores (GSM8K, IFEval, HumanEval+, TyDiQA)
already exist under eval_runs*/. This runner evaluates their full V2 zero-clipping MC suites
(Belebele 900, G-MMLU 14,042, SIB 204, XNLI 5,010x3 cyclic) via eval_unified_v2.py and builds
clean V2 tables.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

WORKTREE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
MANIFEST_PATH = REPO_ROOT / "results" / "rev1203_unified_eval" / "eval_manifest_tiered.json"
PY_TRAIN = "/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python"

GROUPS = {
    "q3_8b": [
        "q3_8b_base",
        "q3_8b_linguamap_late4",
        "q3_8b_lora_all36",
        "q3_8b_lora_r44_all36",
        "q3_8b_lwf_kl_lora",
        "q3_8b_geo_b13_23_noanchor",
        "q3_8b_pd_geoba_lora",
    ],
    "llama31_8b": [
        "llama31_8b_base",
        "llama31_8b_linguamap_late4",
        "llama31_8b_lora_all32",
        "llama31_8b_lora_matched_all32",
        "llama31_8b_lwf_kl_lora",
        "llama31_8b_geo_noanchor",
        "llama31_8b_pd_geoba_lora",
    ],
    "ar_bn_seq3": [
        "ar_lora_g00",
        "s6_ar_geo_b11_25_noanchor",
        "ar_pd_geoba_lora",
        "bn_lora_all36",
        "bn_pd_geoba_lora",
        "seq3_lora_all36_sw_ar_bn",
        "seq3_pd_geoba_sw_ar_bn_lora",
        "rev3_pd_geoba_bn_ar_sw_lora",
    ],
}

EN3_NAME_ALIAS = {
    "seq3_lora_all36_sw_ar_bn": "seq_seq3_lora_all36_sw_ar_bn",
    "seq3_pd_geoba_sw_ar_bn_lora": "seq_seq3_pd_geoba_sw_ar_bn_lora",
    "rev3_pd_geoba_bn_ar_sw_lora": "seq_rev3_pd_geoba_bn_ar_sw_lora",
}


def find_en3_scores(arm_id: str) -> Dict[str, float | None]:
    alias = EN3_NAME_ALIAS.get(arm_id, arm_id)
    hits = sorted(glob.glob(f"/data0/users/lixiaoyang/multilingual-cl-icml27/eval_runs*/{alias}/parsed_scores.json"))
    if not hits:
        return {"gsm8k": None, "ifeval": None, "humaneval_plus": None, "en3": None}
    d = json.loads(Path(hits[0]).read_text(encoding="utf-8"))
    gsm = None
    ife = None
    he = None
    if "core:sft_v1_gsm8k" in d:
        gsm = round(float(d["core:sft_v1_gsm8k"]["exact_match,flexible-extract"]) * 100.0, 2)
    if "core:sft_v1_ifeval" in d:
        ife = round(float(d["core:sft_v1_ifeval"]["prompt_level_strict_acc,none"]) * 100.0, 2)
    if "humaneval" in d and "plus_pass_at_1" in d["humaneval"]:
        he = round(float(d["humaneval"]["plus_pass_at_1"]), 2)
    en3 = round((gsm + ife + he) / 3.0, 2) if (gsm is not None and ife is not None and he is not None) else None
    return {"gsm8k": gsm, "ifeval": ife, "humaneval_plus": he, "en3": en3, "source": hits[0]}


def extract_v2_lang_metrics(summary_path: Path, lang: str) -> Dict[str, float | None]:
    d = json.loads(summary_path.read_text(encoding="utf-8"))
    assert d.get("protocol_version") == "v2" and int(d.get("total_n_clipped", -1)) == 0
    res = d.get("results", {})
    cyc = d.get("cyclic", {})
    bel = round(float(res[f"belebele:{lang}"]["acc"]), 2) if f"belebele:{lang}" in res else None
    gml = round(float(res[f"gmmlu:{lang}"]["acc"]), 2) if f"gmmlu:{lang}" in res else None
    sib = round(float(res[f"sib:{lang}"]["acc"]), 2) if f"sib:{lang}" in res else None
    xnl = round(float(cyc[f"xnli:{lang}"]["mean_acc"]), 2) if f"xnli:{lang}" in cyc else None
    lg = [x for x in (bel, gml, xnl) if x is not None]
    avg = round(sum(lg) / len(lg), 2) if lg else None
    return {"belebele": bel, "gmmlu": gml, "xnli": xnl, "sib": sib, "large_mean": avg}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", type=str, default="q3_8b,llama31_8b,ar_bn_seq3")
    ap.add_argument("--gpu-uuid", type=str, required=True)
    args = ap.parse_args()

    out_dir = WORKTREE_ROOT / "results" / "rev1206_w2_lora_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {a["arm_id"]: a for a in json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))}

    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid
    env["HF_HUB_OFFLINE"] = "1"

    selected_groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    for grp in selected_groups:
        arms = GROUPS[grp]
        print(f"[W2-LoRA] === Group {grp} ({len(arms)} arms) on {args.gpu_uuid} ===", flush=True)
        for aid in arms:
            entry = manifest[aid]
            run_sum = out_dir / "runs" / aid / "summary.json"
            if run_sum.exists():
                d_chk = json.loads(run_sum.read_text(encoding="utf-8"))
                have = set(d_chk.get("results", {}).keys()) | set(d_chk.get("cyclic", {}).keys())
                if all(t in have for t in entry["tasks"]):
                    print(f"[W2-LoRA] SKIP {aid} (all {len(entry['tasks'])} tasks cached)", flush=True)
                    continue
            cmd = [
                PY_TRAIN, "-u", str(WORKTREE_ROOT / "scripts" / "eval_unified_v2.py"),
                "--config", str(WORKTREE_ROOT / "configs" / "eval_protocol_v2.yaml"),
                "--out-dir", str(out_dir),
                "--arm-id", aid,
                "--base-model", entry["base_model"],
                "--kind", entry["kind"],
                "--tasks", ",".join(entry["tasks"]),
                "--cyclic-tasks", "xnli",
            ]
            if entry.get("checkpoint"):
                cmd += ["--checkpoint", entry["checkpoint"]]
            t0 = time.time()
            print(f"[W2-LoRA] >>> Eval {aid} ({len(entry['tasks'])} tasks) ...", flush=True)
            subprocess.run(cmd, env=env, cwd=str(WORKTREE_ROOT), check=True)
            print(f"[W2-LoRA] <<< Done {aid} in {time.time()-t0:.1f}s", flush=True)

        # Build group summary JSON
        rows = []
        for aid in arms:
            run_sum = out_dir / "runs" / aid / "summary.json"
            en3 = find_en3_scores(aid)
            if grp in ("q3_8b", "llama31_8b"):
                mc = extract_v2_lang_metrics(run_sum, "sw")
                rows.append({"arm_id": aid, "mc_sw": mc, "en3": en3})
            else:
                mc_by_lang = {}
                for l in ("sw", "ar", "bn"):
                    m = extract_v2_lang_metrics(run_sum, l)
                    if any(v is not None for v in m.values()):
                        mc_by_lang[l] = m
                rows.append({"arm_id": aid, "mc": mc_by_lang, "en3": en3})
        (out_dir / f"summary_{grp}.json").write_text(
            json.dumps({"group": grp, "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"), "rows": rows}, indent=2),
            encoding="utf-8",
        )

    # Render combined markdown report across all completed groups
    md = [
        "# Rev1206 W2-2: 零训练 V2 协议复测报告（8B LoRA + AR/BN/Seq3 LoRA）",
        "",
        f"- 更新时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S CST')}",
        "- 口径：MC 任务全部由 `eval_unified_v2.py` 在 `max_length=8192, clip=0, XNLI 3-shift cyclic` 下全新重测；生成任务 EN3（GSM8K / IFEval / HumanEval+）沿用未变动的锁定 Suite-A 口径。",
        "",
    ]

    def _f(x):
        return "—" if x is None else f"{x:.2f}"

    for grp, title in [("q3_8b", "Qwen3-8B (SW 8k LoRA)"), ("llama31_8b", "Llama-3.1-8B-Instruct (SW 8k LoRA)")]:
        p = out_dir / f"summary_{grp}.json"
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        md += [
            f"## {title}",
            "",
            "| Arm | Bel-SW | G-MMLU-SW | XNLI-SW (cyc) | **SW-3** | SIB-SW | GSM8K | IFEval | HE+ | **EN3** |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in data["rows"]:
            m, e = r["mc_sw"], r["en3"]
            md.append(
                f"| `{r['arm_id']}` | {_f(m['belebele'])} | {_f(m['gmmlu'])} | {_f(m['xnli'])} | **{_f(m['large_mean'])}** | "
                f"{_f(m['sib'])} | {_f(e['gsm8k'])} | {_f(e['ifeval'])} | {_f(e['humaneval_plus'])} | **{_f(e['en3'])}** |"
            )
        md.append("")

    p_ab = out_dir / "summary_ar_bn_seq3.json"
    if p_ab.exists():
        data = json.loads(p_ab.read_text(encoding="utf-8"))
        md += [
            "## Qwen3-4B Cross-Language (AR / BN) & 3-Stage Sequential CL LoRA",
            "",
            "| Arm | Lang | Bel | G-MMLU | XNLI (cyc) | **Large Mean** | SIB | GSM8K | IFEval | HE+ | **EN3** |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in data["rows"]:
            e = r["en3"]
            for l, m in r["mc"].items():
                md.append(
                    f"| `{r['arm_id']}` | {l} | {_f(m['belebele'])} | {_f(m['gmmlu'])} | {_f(m['xnli'])} | **{_f(m['large_mean'])}** | "
                    f"{_f(m['sib'])} | {_f(e['gsm8k'])} | {_f(e['ifeval'])} | {_f(e['humaneval_plus'])} | **{_f(e['en3'])}** |"
                )
        md.append("")

    report_path = WORKTREE_ROOT / "docs" / "REV1206_W2_LORA_V2_REPORT.md"
    report_path.write_text("\n".join(md), encoding="utf-8")
    print(f"[W2-LoRA] Wrote report -> {report_path}", flush=True)


if __name__ == "__main__":
    main()
