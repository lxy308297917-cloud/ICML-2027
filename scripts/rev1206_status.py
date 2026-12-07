#!/usr/bin/env python3
"""Quick status probe for Rev1206 Week 1 / Week 2 training checkpoints and GPU availability."""
import glob
import json
import os
import subprocess

print("=== WEEK 1 ARMS ===")
arms = [
    "geons_fft_v2_k32_192",
    "geons_fft_v2_k0_192",
    "self_replay_fft_lr1e5_max768",
    "uniform_ns_gpm_fft",
    "uniform_ridge_fft",
    "lwf_kl_fullvocab_fft_lr1e5_w0p05",
    "lwf_kl_fullvocab_fft_lr1e5_w0p20",
]
for arm in arms:
    done_json = f"/data1/lixiaoyang/worktrees/icml27_rev1206/results/rev1206_week1/arms/{arm}.json"
    if os.path.exists(done_json):
        d = json.loads(open(done_json).read())
        sel = d.get("selected", {})
        s5 = d.get("step_500", {})
        print(f"  DONE  {arm:34s} | sel({d.get('selected_step')}) SW3={sel.get('sw3')} EN3={sel.get('en3')} | s500 SW3={s5.get('sw3')} EN3={s5.get('en3')}")
        continue
    d = f"/data1/lixiaoyang/checkpoints/rev1206_week1/{arm}"
    ckpts = sorted(os.path.basename(c) for c in glob.glob(f"{d}/step_*"))
    trace = f"{d}/train_trace.jsonl"
    last = "no-trace"
    if os.path.exists(trace):
        lines = [l for l in open(trace).read().splitlines() if l.strip()]
        if lines:
            r = json.loads(lines[-1])
            last = f"step={r.get('step')}/500 loss={r.get('loss')} sec={r.get('step_sec')}"
    done_tr = os.path.exists(f"{d}/DONE.json")
    print(f"  RUN   {arm:34s} | ckpts={ckpts} | done_tr={done_tr} | {last}")

print("\n=== GPUs ===")
out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv,noheader"],
    text=True,
)
print(out.strip())
