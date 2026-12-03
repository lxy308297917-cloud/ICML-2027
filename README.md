# PD-GeoBA: Boundary-Anchored Frozen-Core Adaptation for Multilingual Continual Learning (ICML 2027)

> **所有评测必须遵守 [EVAL_RULES.md](EVAL_RULES.md)。**

> **Geometry-Diagnosed Primal–Dual Continual Learning for Multilingual LLMs**  
> Complete research codebase, locked evaluation summaries, mechanistic reports, camera-ready English figures (PDF + PNG), and ICML 2027 LaTeX draft.

---

## Quick Start for Reviewing & Discussing Improvements (Start Here!)

> **🔥 Latest Strategic Pivot & Experiments (2026-12-01 – 2026-12-03 — READ THIS FIRST!)**
> - **[docs/STEP10_CLEAN_BASELINES_20261203.md](docs/STEP10_CLEAN_BASELINES_20261203.md)** — **Completed Clean Classic CL Baseline Suite (`Qwen3-4B SW 8k`, LoRA & FFT)**: On-Policy `Self-Replay` (10%), exact full-weight Diagonal-Fisher `EWC`, stabilized `LwF-KL (EN-Distill)`, and strict Data-Free `LwF-KL (SW-only)` — all 6 regularized baselines healthy and above vanilla `LoRA/FFT`.
> - **[docs/STEP9_PIVOT_AND_SPECTRAL_AUDIT_20261201.md](docs/STEP9_PIVOT_AND_SPECTRAL_AUDIT_20261201.md)** — **Most up-to-date strategic memo**: Literature collision audit (**LayRA** arXiv 2025.09 & **LinguaMap** ICLR 2026), 5-model $k$-sensitivity & **Rank-1 Massive Activation / Attention Sink spike** discovery (exact on/off layers + why `Raw Cosine` & `Linear CKA` collapse while $O_{32}$ stays invariant), real post-`RMSNorm` token-level input spectrum, **Step 9C 4-arm non-hard-freezing prototype shootout** ($O_{32}$-guided whitened input null-space on both `LoRA` & `FFT`, 0 frozen layers, 0 training-time EN passes), and open Method V2 questions.
> - **[docs/HANDOFF_ATTENTION_SINK_AND_SPECTRAL_SPIKE.md](docs/HANDOFF_ATTENTION_SINK_AND_SPECTRAL_SPIKE.md)** — Concise mechanistic brief & empirical table on the Attention Sink / Massive Activation spike across 5 models (4 families).

If you want to review the earlier (v1 frozen-core `PD-GeoBA`) manuscript or feed the full project to an AI collaborator (GPT / Claude / Gemini) for critique and next-step brainstorming, read these files in order:

1. **[docs/icml27_complete_paper_draft.md](docs/icml27_complete_paper_draft.md)** — **Single unified master deliverable**: complete thesis, section-by-section writing strategy & reviewer defense playbook, all 6 camera-ready figures, and all 5 verified result tables.
2. **[paper/main.tex](paper/main.tex)** (+ [paper/appendix.tex](paper/appendix.tex), [paper/references.bib](paper/references.bib)) — Full ICML 2027 English LaTeX draft with `\input{tables/*.tex}` and vector PDF figures in `paper/figures/`.
3. **[RESEARCH_PLAN.md](RESEARCH_PLAN.md)** & **[EXPERIMENTS_INDEX.md](EXPERIMENTS_INDEX.md)** — Complete experimental ledger (`v2.0`), including failed/discarded hypotheses and lessons learned.
4. **Chronological Mechanistic & Experimental Reports (`docs/`)**:
   - [docs/step1a_visual_report.md](docs/step1a_visual_report.md) — 8-language zero-training geometry (raw cosine anisotropy `r=0.416` → centered Top-32 subspace overlap `r=0.965`).
   - [docs/step1b_visual_report.md](docs/step1b_visual_report.md) — 10-model 36-layer drift anatomy (`Mid EN_drift r=-0.927`, `SW→Base-EN r=+0.937`, rollback double dissociation).
   - [docs/step2v1_visual_report.md](docs/step2v1_visual_report.md) — Elastic Core Width Law (5 models / 3 families), Tiny-Data Recovery Probe (refuting spurious forgetting), zero-tuning `PD-GeoBA`, 4× sample efficiency (`1k→2k→8k`).
   - [docs/step3_multilingual_crossfamily_report.md](docs/step3_multilingual_crossfamily_report.md) — Cross-script triad (`SW / AR / BN`) & `Qwen2.5-1.5B-Instruct`.
   - [docs/icml27_master_audit_and_blueprint.md](docs/icml27_master_audit_and_blueprint.md) — Step 4 red-team audit (full-rank `b_in`/`b_out` dissociation, 64 generic EN zero-leakage anchors, multi-seed error bars, `Qwen3-8B` `+2.75 pp > Base`, Replay-128, flat `(\tau,\epsilon)` plateau).
   - [docs/step5_icml27_spotlight_package_report.md](docs/step5_icml27_spotlight_package_report.md) — Step 5 Spotlight/Oral deepening (Theorem 1 empirical Lipschitz bound `L_C=1.80x` with 17/17 100% separation, classic CL head-to-head `LwF-KL / L2-SP / Replay-800`, 5-chain 3-stage sequential CL `SW→AR→BN` & reverse `BN→AR→SW`, non-Qwen `Mistral-7B-v0.1`).

---

## Repository Structure

```text
multilingual-cl-icml27/
├── README.md
├── RESEARCH_PLAN.md              # Living research plan & discarded-attempt ledger (v2.0)
├── EXPERIMENTS_INDEX.md          # Complete run ledger (Step 0 -> Step 5)
├── docs/                         # All visual Markdown reports + inline PNG figures (GitHub-rendered)
│   ├── icml27_complete_paper_draft.md
│   ├── step5_icml27_spotlight_package_report.md
│   ├── icml27_master_audit_and_blueprint.md
│   ├── step1a..step3 reports
│   └── figures/
├── paper/                        # Overleaf-ready ICML 2027 LaTeX package
│   ├── main.tex
│   ├── appendix.tex
│   ├── references.bib
│   ├── figures/                  # 6 camera-ready English figures (vector PDF + 300 DPI PNG)
│   ├── tables/                   # Auto-generated verified LaTeX booktabs tables + generator scripts
│   └── scripts/                  # Figure plotting scripts
├── results/                      # Compact verified JSON summaries (no raw logs / no model weights)
│   ├── autocore_multimodel.json
│   ├── theorem1_empirical_verification.json
│   └── all_locked_eval_scores.json
└── scripts/                      # Core training, diagnostic, evaluation & plotting scripts
    ├── step1a_three_phase_probe.py
    ├── step1b_post_sft_geometry_probe.py
    ├── step2v1_auto_core_multimodel.py
    ├── step2v1_tiny_recovery_probe.py
    ├── step2v1_train_geoba.py    # Core PD-GeoBA trainer
    ├── step5_train_cl_ext.py     # Extended trainer (LwF-KL, L2-SP, Replay-800, Sequential CL, Mistral)
    ├── step5_verify_theorem1_bounds.py
    └── step*_eval_runner.py      # Locked evaluation runners (SW, AR, BN, Qwen2.5, Qwen3-8B, Mistral-7B, Seq CL)
```

---

## Headline Results at a Glance

- **Theorem 1 Empirical Verification (`Qwen3-4B`)**: Measured frozen-core Lipschitz bound $L_{\mathcal{C}} = 1.80\times$; **10/10** frozen-core models satisfy $\max_{\ell\in\mathcal{C}} d_\ell / d_{b_{\mathrm{in}}} \le 1.40\times$, while **7/7** unfrozen-core models (including 5-layer soft-anchored All-Layer PD at $2.89\times$) violate it ($2.69\times$–$8.73\times$).
- **Classic CL Head-to-Head (`Qwen3-4B SW 8k`)**: `PD-GeoBA-LoRA` (`EN3 80.00 ± 0.29`, `SW4 149.69 ± 0.37`) and `PD-GeoBA-Full` (`EN3 78.45 ± 0.07`, `SW4 162.42 ± 0.89`) strictly Pareto-dominate `FFT (71.33)`, `MoFO (70.54)`, `LoRA-All36 (71.14)`, `Replay-128 (62.90/71.11)`, `Replay-800 (72.58)`, `L2-SP (73.58)`, and `LwF-KL (LoRA 75.11, Full w=0.1 56.93)`.
- **3-Stage Sequential Multilingual CL (24,000 Non-English Instructions)**:
  - `Seq-PD-GeoBA (Rev: BN→AR→SW)`: **11-Task 4-Lang Mean = `69.51`**, **`EN3 = 79.84` (`+0.04 > Base`)**
  - `Seq-PD-GeoBA (Fwd: SW→AR→BN)`: **11-Task 4-Lang Mean = `68.08`**, **`EN3 = 78.82`** (11/11 clean sweep!)
  - `Seq-LoRA-All36`: `60.84` (`EN3 = 68.98`) · `Seq-FFT`: `53.00` (`EN3 = 64.96`)
- **Cross-Family & Scaling**: `Qwen2.5-1.5B` (`+1.04 / +1.71 pp > Base`), `Qwen3-4B` (`+0.20 pp`), `Qwen3-8B` (**`+2.75 pp > Base`**, `SW3 +26.6` vs LoRA), and non-Qwen `Mistral-7B-v0.1` (`SW Bel 39.22 #1, +1.66` & `EN GSM8K +2.58` vs `LoRA-All32`, using only 64 generic EN rows).
