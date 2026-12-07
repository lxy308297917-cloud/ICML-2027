#!/usr/bin/env python3
"""
rev1205 core null-space pilot (LoRA, 200 steps, Qwen3-4B, SW 8k) -- method direction "backup 1":
locate the core by O_32 (B12-23, same interval as E4 rollback) and project core-layer LoRA updates
onto the null space of the English *input* subspace (calibration = 64 math + 64 instruction + 64 code).

Arms (identical data / order / hparams to rev1204 MA pilot: r=64, alpha=128, dropout=0.05,
lr=1e-4, warmup 10, 200 steps, bs=16, micro_bs=2, wd=0, seed 42):
  c_m0            all 36 layers LoRA, no constraint (re-run so RNG use is identical across arms)
  c_m1_freeze     LoRA only on B0-11 + B24-35 (core frozen)
  c_ns_k32        all 36 layers LoRA; in B12-23 LoRA-A rows kept in null space of top-32 EN input dirs
  c_ns_k128       same with top-128
With A rows orthogonal to span(V), Delta W x = B A x = 0 exactly for any x in span(V).

Logged per step: fraction of core LoRA-A update energy removed by the projection
(near 1.0 => projection degenerates into freezing, cf. C1 audit).

Evaluation reuses rev1204_ma_align_pilot (V2 Belebele/G-MMLU/SIB-SW + EN3 + O_32 probe) with
its output roots redirected. Writes only new paths:
  results/rev1205_core_ns/ , /data1/lixiaoyang/checkpoints/rev1205_core_ns/
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_from_disk
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
sys.path.insert(0, str(ROOT / "scripts"))
import step9c_train_nullspace as s9c  # read-only import
import rev1204_ma_align_pilot as ma  # read-only import (eval + collate)

BASE_MODEL = ma.BASE_MODEL
OUT_ROOT = ROOT / "results" / "rev1205_core_ns"
CKPT_ROOT = Path("/data1/lixiaoyang/checkpoints/rev1205_core_ns")
SUBSPACE_CACHE = CKPT_ROOT / "en_input_subspaces_core_b12_23_192calib.pt"
MA_SUMMARY = ROOT / "results" / "rev1204_ma" / "ma_align_pilot_summary.json"

# redirect MA eval helpers to our own output roots
ma.OUT_ROOT = OUT_ROOT
ma.CKPT_ROOT = CKPT_ROOT

CORE = list(range(12, 24))
N_LAYERS = 36
TARGET_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
PROJ_TO_INPUT = s9c.PROJ_TO_INPUT
LORA_A_RE = s9c.LORA_A_RE
GROUPS = ("qkv_in", "o_in", "mlp_in", "down_in")
MAX_RANK = 256

ARMS = [
    {"name": "M0", "arm_id": "c_m0", "lora_layers": list(range(N_LAYERS)), "ns_k": 0},
    {"name": "M1-freeze", "arm_id": "c_m1_freeze",
     "lora_layers": [b for b in range(N_LAYERS) if b not in CORE], "ns_k": 0},
    {"name": "NS-k32", "arm_id": "c_ns_k32", "lora_layers": list(range(N_LAYERS)), "ns_k": 32},
    {"name": "NS-k128", "arm_id": "c_ns_k128", "lora_layers": list(range(N_LAYERS)), "ns_k": 128},
]


def calib_ids(tok) -> list:
    s3_rows = [json.loads(l) for l in ma.SPACE_V3_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    math_ids = [r["input_ids"][:512] for r in s3_rows if r.get("capability") == "math"][:64]
    inst_ids = [r["input_ids"][:512] for r in s3_rows if r.get("capability") == "instruction"][:64]
    mbpp = [json.loads(l) for l in ma.MBPP_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()][:64]
    code_ids = [tok.encode(tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True,
                                                   enable_thinking=False), add_special_tokens=False)[:512]
                for r in mbpp]
    assert len(math_ids) == 64 and len(inst_ids) == 64 and len(code_ids) == 64
    return math_ids + inst_ids + code_ids


@torch.no_grad()
def build_subspaces() -> dict:
    """Uncentered token-level input second-moment X^T X per (core layer, group); top-MAX_RANK eigvecs."""
    if SUBSPACE_CACHE.exists():
        return torch.load(str(SUBSPACE_CACHE))
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    ids_all = calib_ids(tok)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 local_files_only=True).cuda().eval()
    acc, cnt, hooks = {}, {}, []
    for b in CORE:
        blk = model.model.layers[b]
        for g, mod in (("qkv_in", blk.self_attn.q_proj), ("o_in", blk.self_attn.o_proj),
                       ("mlp_in", blk.mlp.gate_proj), ("down_in", blk.mlp.down_proj)):
            def mk(key):
                def h(_m, inp):
                    x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    if key not in acc:  # accumulate on GPU (~6 GB for 12 core layers)
                        acc[key] = torch.zeros((x.shape[1], x.shape[1]), dtype=torch.float32, device=x.device)
                        cnt[key] = 0
                    acc[key].addmm_(x.T, x)
                    cnt[key] += x.shape[0]
                return h
            hooks.append(mod.register_forward_pre_hook(mk((b, g))))
    for ids in ids_all:  # batch size 1 -> no padding tokens enter the statistics
        t = torch.tensor([ids], device="cuda")
        model(input_ids=t, attention_mask=torch.ones_like(t), use_cache=False)
    for h in hooks:
        h.remove()
    del model
    torch.cuda.empty_cache()
    bases, energy = {}, {}
    for key, C in acc.items():
        ev, V = torch.linalg.eigh(C / cnt[key])
        ev, V = ev.flip(0).clamp(min=0), V.flip(1)
        bases[key] = V[:, :MAX_RANK].half().cpu()
        cum = (ev.cumsum(0) / ev.sum()).cpu()
        energy[f"{key[0]}:{key[1]}"] = {str(k): round(float(cum[k - 1]), 5) for k in (8, 32, 64, 128, 256)}
        del V, ev
    out = {"bases": bases, "energy_captured": energy, "core": CORE, "n_calib": len(ids_all),
           "calib": "64 math (space-v3) + 64 instruction (space-v3) + 64 code (MBPP+ v2)",
           "stat": "uncentered token-level X^T X, all tokens, bs=1", "elapsed_sec": round(time.time() - t0, 1)}
    CKPT_ROOT.mkdir(parents=True, exist_ok=True)
    torch.save(out, str(SUBSPACE_CACHE))
    print(f"[CNS] subspaces saved ({out['elapsed_sec']}s)", flush=True)
    return out


def proj_right(mat: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """mat @ (I - V V^T), fp32."""
    return mat - (mat @ V) @ V.T


def train_one_arm(arm: dict, total_steps: int = 200) -> Path:
    out_dir = CKPT_ROOT / arm["arm_id"]
    if (out_dir / "DONE.json").exists() and total_steps == 200:
        print(f"[CNS:train] SKIP {arm['arm_id']}", flush=True)
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    sub = build_subspaces()["bases"] if arm["ns_k"] > 0 else None  # before loading the training model
    torch.manual_seed(42); np.random.seed(42); torch.cuda.manual_seed_all(42)

    tok = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 151643
    order = json.loads(s9c.ORDER_JSON.read_text(encoding="utf-8"))
    ds = load_from_disk(str(s9c.TOKENIZED_DATA_DIR))
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 local_files_only=True).cuda()
    model = get_peft_model(model, LoraConfig(r=64, lora_alpha=128, lora_dropout=0.05,
                                             target_modules=list(TARGET_PROJS),
                                             layers_to_transform=arm["lora_layers"], bias="none",
                                             task_type="CAUSAL_LM"))
    model.enable_input_require_grads(); model.train(); model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainable = [p for p in model.parameters() if p.requires_grad]

    ns_params = []  # (param, V_gpu_fp32)
    if arm["ns_k"] > 0:
        with torch.no_grad():
            for name, p in model.named_parameters():
                m = LORA_A_RE.search(name)
                if p.requires_grad and m and int(m.group(1)) in CORE:
                    assert p.dtype == torch.float32, f"LoRA-A not fp32: {name} {p.dtype}"
                    V = sub[(int(m.group(1)), PROJ_TO_INPUT[m.group(3)])][:, :arm["ns_k"]].float().cuda()
                    p.data.copy_(proj_right(p.data, V))  # projected init
                    ns_params.append((p, V))
        assert len(ns_params) == len(CORE) * len(TARGET_PROJS), len(ns_params)

    peak_lr, warmup, bs, micro_bs = 1e-4, 10, 16, 2
    opt = torch.optim.AdamW(trainable, lr=peak_lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    cfg = dict(arm, base_model=BASE_MODEL, core=CORE, trainable_params=sum(p.numel() for p in trainable),
               peak_lr=peak_lr, warmup_steps=warmup, total_steps=total_steps, batch_size=bs, micro_batch_size=micro_bs,
               weight_decay=0.0, seed=42, lora_r=64, lora_alpha=128, lora_dropout=0.05,
               subspace_cache=str(SUBSPACE_CACHE) if arm["ns_k"] else None,
               started_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"))
    (out_dir / "run_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"[CNS:train] {arm['name']} params={cfg['trainable_params']:,} ns_mats={len(ns_params)}", flush=True)
    inner, lm_head = s9c._get_inner_transformer(model)

    rec = {}
    with (out_dir / "train_trace.jsonl").open("w", encoding="utf-8") as tf:
        for step in range(total_steps):
            t_s = time.monotonic()
            batch = [ds[i] for i in order[step * bs:(step + 1) * bs]]
            den = sum(sum(t != -100 for t in row["labels"][1:]) for row in batch)
            ce_sum = 0.0
            for mi in range(0, bs, micro_bs):
                tokens_g, labels_g, mask_g = ma._collate_micro(batch[mi:mi + micro_bs], pad_id)
                states = inner(input_ids=tokens_g, attention_mask=mask_g, use_cache=False).last_hidden_state[:, :-1]
                y = labels_g[:, 1:]
                act = y.ne(-100)
                x, yt = states[act], y[act]

                def chunk_fn(z, t):
                    return F.cross_entropy(lm_head(z).float(), t, reduction="sum")

                ce = sum(checkpoint(chunk_fn, h, t, use_reentrant=False)
                         for h, t in zip(x.split(128), yt.split(128))) / float(den)
                ce.backward()
                ce_sum += float(ce.detach())
                del states, tokens_g, mask_g, labels_g
            lr = s9c.cosine_warmup_lr(step, peak_lr, warmup, total_steps)
            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True))
            for pg in opt.param_groups:
                pg["lr"] = lr
            prev = [p.data.clone() for p, _ in ns_params]
            opt.step(); opt.zero_grad(set_to_none=True)
            removed, total = 0.0, 0.0
            with torch.no_grad():
                for (p, V), a0 in zip(ns_params, prev):
                    dA = p.data - a0
                    dAp = proj_right(dA, V)
                    total += float(dA.square().sum()); removed += float((dA - dAp).square().sum())
                    p.data.copy_(a0 + dAp)
            del prev
            rec = {"step": step + 1, "ce_loss": round(ce_sum, 5), "lr": lr, "grad_norm": round(gnorm, 4),
                   "core_update_removed_frac": round(removed / total, 5) if total > 0 else None,
                   "step_sec": round(time.monotonic() - t_s, 3),
                   "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}
            tf.write(json.dumps(rec) + "\n"); tf.flush()
            if (step + 1) in (1, 5, 10, 20, 50, 100, 150, 200):
                print(f"  [{arm['name']} {step+1}/{total_steps}] ce={ce_sum:.4f} gnorm={gnorm:.3f} "
                      f"removed={rec['core_update_removed_frac']} sec={rec['step_sec']} vram={rec['peak_vram_gb']}G",
                      flush=True)
    # exactness check: core LoRA-A must stay orthogonal to V
    if ns_params:
        leak = max(float((p.data @ V).norm() / p.data.norm()) for p, V in ns_params)
        print(f"[CNS:train] max rel. leakage |A V|/|A| = {leak:.2e}", flush=True)
    else:
        leak = None
    if total_steps != 200:  # smoke test: do not save
        print(f"[CNS:smoke] OK {arm['arm_id']} {time.monotonic()-t0:.0f}s", flush=True)
        return out_dir
    model.save_pretrained(str(out_dir), safe_serialization=True); tok.save_pretrained(str(out_dir))
    (out_dir / "DONE.json").write_text(json.dumps({
        "name": arm["name"], "arm_id": arm["arm_id"], "steps": total_steps,
        "wall_seconds": round(time.monotonic() - t0, 1), "final_ce": rec["ce_loss"],
        "max_rel_leakage": leak, "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST")}, indent=2))
    del model, opt; gc.collect(); torch.cuda.empty_cache()
    return out_dir


def removed_stats(arm_id: str) -> dict:
    vals = [json.loads(l)["core_update_removed_frac"] for l in
            (CKPT_ROOT / arm_id / "train_trace.jsonl").read_text().splitlines()]
    vals = [v for v in vals if v is not None]
    return {"mean": round(float(np.mean(vals)), 4), "last20": round(float(np.mean(vals[-20:])), 4)} if vals else {}


def report(rows: list) -> None:
    base = json.loads(MA_SUMMARY.read_text())["base"]
    sub = torch.load(str(SUBSPACE_CACHE)) if SUBSPACE_CACHE.exists() else None
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "core_ns_pilot_summary.json").write_text(json.dumps(
        {"date": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"), "protocol_version": "v2", "base": base,
         "arms": rows, "subspace_energy": sub["energy_captured"] if sub else None}, indent=1, ensure_ascii=False))
    L = ["# 核心零空间投影最小实验（LoRA 200 步，Qwen3-4B，SW 8k）", "",
         f"- 日期：{datetime.now().strftime('%Y-%m-%d %H:%M')} CST | 数据真源：`results/rev1205_core_ns/core_ns_pilot_summary.json`",
         "- 超参与 rev1204 MA 完全相同；核心 B12–23；英语输入子空间由 192 条校准样本（数学 / 指令 / 代码各 64）估计。",
         "- 选择题 V2 协议（Belebele-SW 900、G-MMLU-SW 14,042、SIB-SW 204，零截断）；EN3 为锁定生成协议。", "",
         "| 组 | Belebele-SW | G-MMLU-SW | SIB-SW | GSM8K | IFEval | HE+ | EN3 | 核心更新被投影掉的能量比例（均值 / 末 20 步） |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
         f"| Base | {base['belebele']:.2f} | {base['gmmlu']:.2f} | {base['sib']:.2f} | {base['gsm8k']:.2f} | "
         f"{base['ifeval']:.2f} | {base['humaneval_plus']:.2f} | {base['en3']:.2f} | — |"]
    for r in rows:
        v, e, rm = r["v2"], r["en3"], r["removed"]
        L.append(f"| {r['name']} | {v['belebele']:.2f} | {v['gmmlu']:.2f} | {v['sib']:.2f} | {e['gsm8k']:.2f} | "
                 f"{e['ifeval']:.2f} | {e['humaneval_plus']:.2f} | {e['en3']:.2f} | "
                 f"{(str(rm.get('mean')) + ' / ' + str(rm.get('last20'))) if rm else '—'} |")
    (OUT_ROOT / "CORE_NS_PILOT_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-uuid", default="")
    ap.add_argument("--worker-train", default="")
    ap.add_argument("--worker-probe", default="")
    ap.add_argument("--smoke", default="", help="arm_id: run 3 steps, no save")
    ap.add_argument("--arms", default=",".join(a["arm_id"] for a in ARMS))
    a = ap.parse_args()
    by_id = {x["arm_id"]: x for x in ARMS}
    if a.smoke:
        train_one_arm(by_id[a.smoke], total_steps=3); return
    if a.worker_train:
        train_one_arm(by_id[a.worker_train]); return
    if a.worker_probe:
        ma.eval_o32_and_sw_langid(by_id[a.worker_probe], adapter_dir=CKPT_ROOT / a.worker_probe); return

    # Parent orchestrator must never create a CUDA context on the eval GPU (peft loads adapters to cuda
    # when visible; HumanEval+ preflight then rejects the GPU). Children get the GPU via env / ma helpers.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    assert not torch.cuda.is_initialized()

    def pick() -> str:
        """Re-pick an idle GPU (AGENTS.md rules) before every GPU stage; wait if none."""
        for _ in range(48):
            r = subprocess.run([sys.executable, str(ROOT / "scripts" / "pick_idle_gpu.py")],
                               capture_output=True, text=True)
            print(r.stderr.strip(), flush=True)
            if r.returncode == 0:
                return r.stdout.strip()
            time.sleep(300)
        raise RuntimeError("no idle GPU for 4 h")

    def stage(fn):
        """Run a GPU stage on a freshly picked idle GPU; if a preflight finds the GPU taken, wait and re-pick."""
        for attempt in range(12):
            uuid = pick()
            try:
                return fn(uuid)
            except (RuntimeError, subprocess.CalledProcessError) as e:
                if "preflight rejected" not in str(e) and "out of memory" not in str(e).lower():
                    raise
                print(f"[CNS] GPU {uuid} taken by another process during stage (attempt {attempt}); "
                      f"waiting 5 min and re-picking", flush=True)
                time.sleep(300)
        raise RuntimeError("stage failed 12 times on GPU contention")

    def sub_env(uuid):
        e = os.environ.copy(); e["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"; e["CUDA_VISIBLE_DEVICES"] = uuid
        return e

    rows = []
    for aid in a.arms.split(","):
        arm = by_id[aid]
        if not (CKPT_ROOT / aid / "DONE.json").exists():
            stage(lambda u: subprocess.run([sys.executable, __file__, "--worker-train", aid], env=sub_env(u), check=True))
        if not (OUT_ROOT / "eval" / aid / "o32_and_langid.json").exists():
            stage(lambda u: subprocess.run([sys.executable, __file__, "--worker-probe", aid], env=sub_env(u), check=True))
        v2, en3 = stage(lambda u: ma.eval_v2_and_en3(arm, CKPT_ROOT / aid, gpu_uuid=u))
        rows.append({"name": arm["name"], "arm_id": aid, "ns_k": arm["ns_k"], "lora_layers": arm["lora_layers"],
                     "v2": {"belebele": float(v2["belebele:sw"]["acc"]), "gmmlu": float(v2["gmmlu:sw"]["acc"]),
                            "sib": float(v2["sib:sw"]["acc"])},
                     "en3": en3, "removed": removed_stats(aid),
                     "train_done": json.loads((CKPT_ROOT / aid / "DONE.json").read_text()),
                     "probe": json.loads((OUT_ROOT / "eval" / aid / "o32_and_langid.json").read_text())})
        report(rows)
    print("[CNS] ALL DONE", flush=True)


if __name__ == "__main__":
    main()
