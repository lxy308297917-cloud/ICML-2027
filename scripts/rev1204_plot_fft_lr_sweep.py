#!/usr/bin/env python3
"""
Generate Appendix Figure for Task 1 (rev1204/fft-lr-sweep):
  Target-Language Gain (SW-3 Large Mean & Belebele-SW) vs English Retention (EN3)
  across all 4 learning rates {5e-6, 1e-5, 2e-5, 5e-5} x 5 steps {100, 200, 300, 400, 500}.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
SUMMARY_JSON = ROOT / "results" / "rev1204_fft_lr_sweep" / "fft_lr_sweep_summary.json"
OUT_PNG = ROOT / "results" / "rev1204_fft_lr_sweep" / "fig_fft_lr_sweep_sw_vs_en3.png"
OUT_PDF = ROOT / "results" / "rev1204_fft_lr_sweep" / "fig_fft_lr_sweep_sw_vs_en3.pdf"

BASE_SW3 = (44.67 + 32.19 + 36.84) / 3.0
BASE_BEL = 44.67
BASE_EN3 = 79.80


def main():
    d = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    sel_id = d.get("selected_by_dev_rule")
    by_lr = {}
    for r in d["rows"]:
        by_lr.setdefault(r["lr"], []).append(r)

    colors = {"5e-6": "#2b8cbe", "1e-5": "#238b45", "2e-5": "#fe9929", "5e-5": "#d7301f"}
    markers = {"5e-6": "o", "1e-5": "s", "2e-5": "^", "5e-5": "D"}

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=200)

    for ax, (metric_key, title_y, base_y) in zip(
        axes,
        [
            ("sw3", "SW-3 Large Mean Gain vs Base (pp)", BASE_SW3),
            ("belebele", "Belebele-SW Gain vs Base (pp)", BASE_BEL),
        ],
    ):
        ax.axhline(0.0, color="#aaaaaa", ls="--", lw=0.8)
        ax.axvline(BASE_EN3, color="#aaaaaa", ls="--", lw=0.8)
        ax.scatter([BASE_EN3], [0.0], color="black", marker="*", s=130, zorder=6, label="Base Qwen3-4B")

        for lr in ("5e-6", "1e-5", "2e-5", "5e-5"):
            pts = sorted(by_lr.get(lr, []), key=lambda x: x["step"])
            xs, ys, steps, ids = [], [], [], []
            for p in pts:
                t = p["test"]
                if not isinstance(t.get("en3"), (int, float)):
                    continue
                if metric_key == "sw3":
                    if not all(isinstance(t.get(k), (int, float)) for k in ("belebele", "gmmlu", "xnli")):
                        continue
                    y_val = (t["belebele"] + t["gmmlu"] + t["xnli"]) / 3.0 - base_y
                else:
                    if not isinstance(t.get("belebele"), (int, float)):
                        continue
                    y_val = t["belebele"] - base_y
                xs.append(t["en3"])
                ys.append(y_val)
                steps.append(p["step"])
                ids.append(p["arm_id"])

            if not xs:
                continue
            ax.plot(xs, ys, color=colors[lr], marker=markers[lr], lw=1.8, ms=6, alpha=0.9, label=f"lr={lr}")
            for x, y, st, aid in zip(xs, ys, steps, ids):
                if aid == sel_id:
                    ax.scatter([x], [y], facecolors="none", edgecolors="#111111", s=190, lw=2.0, zorder=7)
                    ax.annotate(f"★ s{st}", (x, y), xytext=(5, 5), textcoords="offset points", fontsize=8, fontweight="bold")
                elif st in (100, 500):
                    ax.annotate(f"s{st}", (x, y), xytext=(4, -9 if lr == "5e-5" else 4), textcoords="offset points", fontsize=7.5, color=colors[lr])

        ax.set_xlabel("English Retention: EN3 Mean (%) — Appendix Only", fontsize=10)
        ax.set_ylabel(title_y, fontsize=10)
        ax.grid(True, ls=":", alpha=0.45)
        ax.legend(loc="lower left", fontsize=8.5, framealpha=0.9)

    fig.suptitle(
        "FP32-Master FFT Learning Rate x Step Trajectory (★ = Selected Strictly by Target-Lang Dev: lr=1e-5, step=500)",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=200)
    fig.savefig(OUT_PDF)
    print(f"[Plot] Saved {OUT_PNG} and {OUT_PDF}", flush=True)


if __name__ == "__main__":
    main()
