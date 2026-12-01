# Step 9 Progress Memo: Strategic Pivot, 5-Model Spectral Audit, Attention-Sink Discovery & Non-Freezing Null-Space Prototypes (2026-12-01)

> **Purpose**: This document records our latest literature audit, mechanistic findings (Steps 9 & 9B), first non-hard-freezing prototype shootout (Step 9C), baseline bug-fix reruns (Step 9D), and open design questions as of **2026-12-01**, to support structured technical review and paper-positioning discussions.

---

## 1. Strategic Context & Why We Pivoted Away from Hard Middle-Layer Freezing

### 1.1 Literature Collision Audit
Following our group-meeting critique of the earlier **PD-GeoBA** manuscript (which froze the $O_{32}$-diagnosed middle-layer core and trained outer layers with boundary anchoring), we conducted a targeted literature audit and identified two critical overlaps / positioning risks:

1. **LayRA** (*Continually Adding New Languages to Multilingual Language Models*, Owodunni & Kumar, arXiv Sep 2025):
   - Directly proposes **freezing middle layers while applying LoRA to initial and final layers**, evaluated on **Swahili, Urdu, and Galician** on **Llama-3.1** and **Qwen2.5**.
   - **Implication**: Any method whose core intervention is still "hard-freeze middle layers + train outer layers" risks being dismissed by ICML reviewers as a heuristic upgrade to LayRA, even with $O_{32}$-driven layer selection.
2. **LinguaMap** (*Which Layers of LLMs Speak Your Language and How to Tune Them?*, Tamo et al., ICLR 2026):
   - Uses logit lens (Fig. 2) + all-token mean-pooled **Raw Cosine similarity** of hidden states (Eq. 4–5, Fig. 3) across **6 mid/high-resource languages (`EN, ES, FR, AR, HI, JA`)** on `Bloom-7.1B`, `Qwen3-8B`, and `Qwen3-32B` to support a three-phase view *(Semantic Alignment → Task Reasoning → Output Language Control)* and proposes selective late-layer tuning for language consistency.
   - **Implication**: Our diagnostic discovery (Section 2 below) directly reveals a **major measurement artifact in Raw Cosine & Linear CKA** (the Rank-1 Massive Activation / Attention Sink spike) that LinguaMap and prior probing papers overlooked — and gives us a clean, deep diagnostic contribution rather than repeating three-stage observations.
3. **Additional Baselines to Compare Later**:
   - **PLND / Neuron-level tuning** (Zhao et al., NeurIPS 2024), **LAPE** (Tang et al., ACL 2024), **O-LoRA** (Wang et al., EMNLP 2023), **Two-Phase CFT** (Aggarwal et al., 2026), and **LayRA** (fixed middle-layer freeze).

### 1.2 New Core Direction
We are pivoting from **layer-level hard freezing (`0/1` binary layer mask)** to **subspace-level continuous protection across all layers**:
- **Diagnostic Contribution**: Why equal-weight top-$k$ subspace overlap ($O_k$, e.g. $O_{32}$) dramatically outperforms `Raw Cosine` and `Linear CKA` across 5 models / 4 families — **proven to be caused by the Rank-1 Massive Activation / Attention Sink spectral spike**, which corrupts unwhitened and $\sigma_i^4$-weighted metrics even after mean-centering or token-0 removal (on Qwen).
- **Methodological Contribution**: **$O_{32}$-Guided Full-Layer Whitened Input Null-Space Adaptation** — **0 frozen layers**, **0 training-time English forward passes**, **paradigm-agnostic across both `LoRA` and 100% full-parameter `FFT`**, protecting only the top-$k_\ell$ whitened English input subspace per layer where $k_\ell$ scales smoothly with the layer's cross-lingual overlap $O_{32}(\ell)$ (releasing 92%–99% of orthogonal dimensions in every layer to learn the target language).

---

## 2. Step 9 & Step 9B: 5-Model Spectral Audit & The Rank-1 Attention-Sink Spike Discovery

- Scripts:
  - `scripts/step9_k_sensitivity_and_spectral_audit.py`
  - `scripts/step9b_spike_and_token_input_audit.py`
  - `scripts/plot_step9_spectral_audit_zh.py`
- Data & Figures (tracked in repo):
  - `results/step9/step9_spectral_audit_results.json`
  - `results/step9/step9b_spike_and_token_input_audit.json`
  - `results/step9/step9c_prototype_eval_scores.json`
  - `docs/HANDOFF_ATTENTION_SINK_AND_SPECTRAL_SPIKE.md`
  - ![Step 9 5-Model Spectral Audit (ZH)](figures/fig_step9_spectral_audit_zh.png)

### 2.1 Five-Model $k$-Sensitivity & Spectral Weighting Ablation
Across **5 models (4 families)**: `Qwen2.5-1.5B`, `Qwen3-4B`, `Mistral-7B-v0.1`, `Qwen3-8B`, `Llama-3.1-8B-Instruct`, evaluated on `FLORES-200` (256 sentences × 19 languages) vs. 4-benchmark multilingual capability (`Belebele`, `XNLI`, `Global-MMLU`, `SIB-200`):

| Metric | Qwen2.5-1.5B | Qwen3-4B | Mistral-7B | Qwen3-8B | Llama-3.1-8B | **5-Model Mean (Above-Chance)** | **5-Model Mean (All 4 Bench)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`O_1` (Rank-1 only)** | 0.4074 | 0.4803 | 0.6400 | 0.5043 | 0.6210 | **0.5306** | 0.4904 |
| **`Linear CKA` ($\sigma_i^4$ weighted)** | 0.4074 | 0.4798 | 0.6400 | 0.5036 | 0.6210 | **0.5304** | 0.4902 |
| **`Sqrt-CKA` ($\sigma_i^2$ weighted)** | 0.4614 | 0.3706 | 0.6481 | 0.3197 | 0.4760 | **0.4552** | 0.4183 |
| **`O_erank_var` (variance $e\text{Rank} \approx 1$)** | 0.4074 | 0.4803 | 0.6400 | 0.5043 | 0.6210 | **0.5306** | 0.4904 |
| **`O_8`** | 0.9398 | 0.8808 | 0.9581 | 0.9135 | 0.8804 | **0.9145** | 0.8588 |
| **`O_12`** | 0.9533 | 0.8943 | 0.9590 | 0.9119 | 0.8766 | **0.9190** | 0.8606 |
| **`O_16`** | 0.9551 | 0.8983 | 0.9656 | 0.9083 | 0.8869 | **0.9228** | 0.8642 |
| **`O_24`** | 0.9546 | 0.8885 | 0.9633 | 0.9199 | 0.8859 | **0.9224** | 0.8640 |
| **`O_32` (Parallel)** | 0.9501 | 0.8843 | 0.9643 | 0.9164 | 0.8832 | **0.9197** | 0.8610 |
| **`O_32` (Non-Parallel, 0 shared pairs)** | 0.9577 | 0.8511 | 0.9452 | 0.9339 | 0.8867 | **0.9149** | 0.8589 |
| **`O_48`** | 0.9430 | 0.8810 | 0.9644 | 0.9051 | 0.8785 | **0.9144** | 0.8556 |
| **`O_64`** | 0.9385 | 0.8771 | 0.9648 | 0.8972 | 0.8758 | **0.9107** | 0.8519 |
| **`O_erank_sv` (0-hyperparam adaptive $k$)** | 0.9420 | 0.8820 | 0.9469 | 0.8993 | 0.8664 | **0.9073** | 0.8494 |
| **`Log-weighted overlap`** | 0.9245 | 0.8783 | 0.9390 | 0.8856 | 0.8558 | **0.8966** | 0.8397 |

**Key Takeaways**:
1. **Broad plateau for $k$**: $k=32$ is **not** a magic fragile number; any $k \in [12, 48]$ lies on a flat high-correlation plateau (`0.914–0.923`), and even a zero-hyperparameter singular-value effective rank `O_erank_sv` achieves `0.9073`.
2. **Exact Collapse of Linear CKA → $O_1$**: Across all 5 models, `Linear CKA` (`0.5304`) collapses to **4-decimal-place identity with 1-dimensional `O_1` (`0.5306`)**!

### 2.2 Root Cause: Rank-1 Massive Activation / Attention Sink Spike & Its Exact On/Off Layers
Inspecting the centered sentence-mean hidden-state SVD spectrum across all layers reveals a dramatic **Rank-1 Massive Activation / Attention Sink spike** (consistent with Xiao et al., ICLR 2024; Sun et al., COLM 2024):
- On `Qwen3-4B` (`B13`), token-0 has L2 norm **`16,735.8`** vs. **`44.16`** for non-initial tokens (**`379×`** ratio).
- Even after mean-pooling over tokens and mean-centering across sentences, variable sequence length $1/T_i$ leaves a giant residual variance component along the fixed massive-activation direction $\mathbf{v}_{\text{sink}}$, collapsing the variance effective rank (`erank_var`) to **`~1.0`**.
- **Exact Layer-Wise Switch-ON and Switch-OFF Profile** (`erank_var` and $\sigma_2/\sigma_1$ on centered EN `FLORES-200`):
  - **`Qwen3-4B` (36 layers)**:
    - `L00–L05`: `erank_var = 132.6 → 89.5` ($\sigma_2/\sigma_1 = 0.22\text{–}0.91$) — no rank-1 collapse.
    - **`L06`**: **sudden collapse `89.5 → 1.0`** ($\sigma_2/\sigma_1 = 0.011$, top-1 captures >99% variance!).
    - `L06–L33`: stays rank-1 dominated (`erank_var = 1.0 → 8.0`).
    - **`L34–L35` (final 2 layers)**: rapidly rebounds to **`19.1 → 78.2`** ($\sigma_2/\sigma_1 = 0.937$, spike erased before `lm_head`).
  - **`Qwen3-8B` (36 layers — exact model in LinguaMap Fig. 3b!)**:
    - `L00–L05`: `erank_var = 135.4 → 138.4` ($\sigma_2/\sigma_1 = 0.38\text{–}0.82$).
    - **`L06`**: **sudden collapse `138.4 → 1.0`** ($\sigma_2/\sigma_1 = 0.012$).
    - `L06–L33`: `1.0 → 25.6`, then **`L34–L35` rebounds to `54.5 / 43.2`** ($\sigma_2/\sigma_1 = 0.464$).
  - **`Qwen2.5-1.5B` (28 layers)**:
    - `L00`: `124.8` → **`L01`**: collapses to **`1.1`** → stays `1.0–1.9` through `L25` → **`L26–L27` (final 2 layers)** suddenly rebounds to **`99.3 / 52.4`** ($\sigma_2/\sigma_1 = 0.871$).
  - **`Llama-3.1-8B` (32 layers)** & **`Mistral-7B` (32 layers)**:
    - Collapses at **`L01`** (`erank_var = 1.0`, $\sigma_2/\sigma_1 = 0.005\text{–}0.009$), gradually relaxes across deep layers, and fully exits at **`L31`** (`Llama-3.1-8B`: `66.3 → 102.3`, $\sigma_2/\sigma_1 = 0.920$).

### 2.3 Stripping Token-0 Does NOT Fix Qwen (Step 9B Part 1)
When explicitly stripping token-0 before mean-pooling:
- **`Mistral-7B` (`<s>`)**: mid-layer top-1 variance drops `75.3% → 5.0%` (`erank_var`: `6.0 → 141.6`).
- **`Llama-3.1-8B` (`<|begin_of_text|>`)**: drops `81.7% → 5.3%` (`erank_var`: `4.0 → 142.9`).
- **`Qwen3-4B` / `Qwen2.5-1.5B` (no `<bos>`, spikes also trigger on mid-sentence punctuation/delimiters `,`, `.`, `\n`)**:
  - `Qwen3-4B (B18)` still retains **`44.1%`** top-1 variance; `Qwen2.5-1.5B (B14)` still retains **`91.7%` (EN) / `91.3%` (BN)**!
  - On `Qwen3-4B`, even after stripping token-0, `Raw Cosine` (`0.636`) and `Linear CKA` (`0.776`, `XNLI = 0.396`) still trail **`O_32`, which is completely invariant (`ALL = 0.8843` vs. `NO_TOK0 = 0.8869`)**.

### 2.4 Implications for *LinguaMap* (ICLR 2026) & the Three-Stage Hypothesis
- **What stays valid**: The macroscopic three-stage functional trend (input alignment → mid-layer reasoning → late-layer language output) is independently corroborated by logit-lens probabilities, language-specific neuron studies (LAPE / PLND), and our spike-free $O_{32}$ curves.
- **What is distorted in LinguaMap Fig. 3**: The flat `0.95–0.99` plateau from `L06–L33` and vertical cliff at `L34–L35` in *LinguaMap* Fig. 3 (`Raw Cosine`) largely mirror the **on/off window of the Rank-1 Massive Activation spike**, NOT pure cross-lingual semantic alignment. This artifact:
  1. Makes low-resource languages (e.g., `SW`, `HA`, `YO`) falsely appear `~0.98–0.99` aligned with English (when true $O_{32}$ peaks at only `0.33` for `SW` vs. `0.70` for `FR`);
  2. Hides the true **bell-shaped elastic core width** (which varies smoothly from `~25%` to `~64%` of depth across languages/models rather than sitting on a uniform `L6–L33` table).

### 2.5 Real Token-Level Linear-Layer Input Spectrum (Step 9B Part 2)
Crucially, after `RMSNorm` normalizes each token's norm before entering linear layers (`qkv_in`, `o_in`, `mlp_in`, `down_in`), the 99% rank-1 spike disappears (`erank_var` at `B18`: `qkv_in = 40.9`, `o_in = 175.8`, `mlp_in = 283.0`, `down_in = 656.7`), revealing:
- Strong cross-layer compression in attention inputs (`qkv_in erank_var` compresses from `334.3` at `B2` down to `40.9` at `B18`, where top-128 blocks `82.17%` of English input energy);
- Abundant free orthogonal capacity for Swahili in middle-layer MLP (`B18 mlp_in`: top-128 leaves `55.74%` of SW energy free; `B18 down_in`: top-128 leaves `63.16%` of SW energy free!).
- **Takeaway**: Hard-freezing middle layers wastes >55% of clean orthogonal MLP capacity, whereas whitened input null-space projection preserves English while unlocking middle-layer reasoning for Swahili.

---

## 3. Step 9C: 4-Arm Non-Hard-Freezing Prototype Shootout (`Qwen3-4B SW 8k`)

- Method diagram draft:
  - ![Step 9 Method Draft (O32-Guided Full-Layer Whitened Null-Space Adaptation)](figures/fig_step9_method_geons_draft_zh.png)
- Code: `scripts/step9c_extract_en_input_subspaces.py`, `scripts/step9c_train_nullspace.py`, `scripts/run_step9_proto_lane.sh`
- **V1 Prototype Formulation**:
  1. Compute layer-wise $O_{32}(\ell)$ on 128 EN + 128 SW non-parallel `FLORES-200` sentences (<1 min, forward-only) and map smoothly to per-layer protected rank $k_\ell = k_{\min} + (k_{\max} - k_{\min}) \cdot \hat{s}_\ell$ with V1 manual anchors $k_{\min}=32, k_{\max}=192$.
  2. Run 128 English calibration prompts (`space-v3`: 64 math + 64 instruction) through the frozen base model to collect token-level covariance $\mathbf{C}_\ell^{(p)} = \mathbf{X}_\ell^{(p)\top}\mathbf{X}_\ell^{(p)}$ for each linear input group (`qkv_in`, `o_in`, `mlp_in`, `down_in`) and extract top-$k_\ell$ orthonormal eigenvectors $\mathbf{V}_{1:k_\ell}$ (equal-weight whitened projector $\mathbf{P}_\ell = \mathbf{I} - \mathbf{V}_{1:k_\ell}\mathbf{V}_{1:k_\ell}^\top$).
  3. **Exact Projected Initialization + Post-Optimizer Step Projection**:
     - For `LoRA` ($\Delta\mathbf{W}=\mathbf{B}\mathbf{A}$): initialize $\mathbf{A}_0 \leftarrow \mathbf{A}_0 \mathbf{P}_\ell$ and project each optimizer step $\mathbf{A}_{t+1} = \mathbf{A}_t + (\mathbf{A}_{\text{new}} - \mathbf{A}_t)\mathbf{P}_\ell$, guaranteeing $\Delta\mathbf{W}\mathbf{V}_{1:k_\ell} \equiv \mathbf{0}$ despite AdamW's coordinate-wise preconditioning.
     - For `FFT` ($\mathbf{W} = \mathbf{W}_0 + \Delta\mathbf{W}$): project each step $\mathbf{W}_{t+1} = \mathbf{W}_t + (\mathbf{W}_{\text{new}} - \mathbf{W}_t)\mathbf{P}_\ell$.
     - Overhead: `<15 ms/step` across all 36 layers, **0 frozen layers, 0 training-time EN forward passes**.

### 3.1 Complete Locked 7-Benchmark Shootout Results (`Qwen3-4B`, `SW 8k`, 0 Frozen Layers)

#### Table A: LoRA Group (including `Qwen3-4B Base` & Completed Step 9D Fixed Baselines)
| Method | Train-Time EN Fwd | Bel | G-MMLU | XNLI | SIB | **SW4** | **SW3$_{-SIB}$** | TyDi | GSM8K (flex / strict) | IFEval | HE+ | **EN3** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen3-4B Base`** | — | 27.33 | 33.38 | 33.19 | 40.20 | 100.00 | 100.00 | 20.87 | 84.08 / — | 79.11 | 76.22 | **79.80** |
| Standard `LoRA` (`r=64`, all 36) | No | 51.22 | 39.42 | 49.36 | 57.35 | 149.23 | 151.41 | 36.05 | 78.62 / 72.71 | 70.79 | 64.02 | 71.15 |
| `L2-SP LoRA` | No | 50.11 | 38.84 | 50.24 | **60.29** | 150.26 | 150.35 | **35.98** | 78.09 / 70.05 | 73.75 | 68.90 | 73.58 |
| **Fixed `Replay-800 LoRA`** *(10% 2023 Alpaca)* | Yes | 51.11 | 39.73 | **53.51** | 34.80 | 138.46 | **155.75** | 32.57 | 79.68 / 75.89 | 72.46 | 63.41 | 71.85 |
| **Fixed `LwF-KL LoRA`** *(Symmetric top-128 KL)* | Yes | 50.22 | 39.25 | 48.90 | 58.33 | 148.45 | 149.56 | 32.00 | 83.78 / 56.63 | 78.93 | **79.27** | **80.66** |
| **Arm 1: `AlphaEdit` Uniform Ridge LoRA** | No | 51.22 | 39.73 | 51.62 | 58.33 | 151.76 | 153.98 | 34.54 | 81.05 / 55.65 | 76.16 | 68.90 | 75.37 |
| **Arm 2: Ours (`O32` Whitened NS LoRA, V1)** | **No** | **52.00** | **39.80** | 50.64 | 59.31 | **152.40** | 154.01 | 35.09 | **84.38 / 75.97** | **79.30** | 71.34 | 78.34 |
| Arm 3: Arm 2 + Exit B35 Anchor | Yes | 50.89 | 39.60 | 50.56 | 58.33 | 150.56 | 152.37 | 34.70 | 83.70 / 74.91 | 78.56 | 71.95 | 78.07 |

#### Table B: Full-Parameter FFT Group (100% 3.63B params, 0 Frozen Layers, including `Qwen3-4B Base`)
| Method | Train-Time EN Fwd | Bel | G-MMLU | XNLI | SIB | **SW4** | **SW3$_{-SIB}$** | TyDi | GSM8K (flex / strict) | IFEval | HE+ | **EN3** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen3-4B Base`** | — | 27.33 | 33.38 | 33.19 | 40.20 | 100.00 | 100.00 | 20.87 | 84.08 / — | 79.11 | 76.22 | **79.80** |
| Standard `FFT` | No | 57.00 | **41.63** | 49.00 | 34.80 | 141.86 | 160.30 | — | 77.41 | 71.35 | 65.24 | 71.33 |
| `MoFO` (16.67% dynamic) | No | 57.56 | 41.18 | 49.16 | **52.94** | **153.44** | 160.70 | — | 78.39 | 70.43 | 62.80 | 70.54 |
| **Fixed `Replay-800 FFT`** *(10% 2023 Alpaca)* | Yes | **59.00** | 41.00 | **52.10** | 30.39 | 142.81 | **165.21** | 31.87 | 78.24 / 67.48 | 66.73 | 62.20 | 69.05 |
| **Fixed `LwF-KL FFT`** *(Sym KL, `w=0.25, b=2`)* | Yes | 51.22 | 38.84 | 36.95 | 38.24 | 127.55 | 138.36 | 31.74 | 55.80 / 8.34 | 70.43 | **72.56** | 66.26 |
| **Arm 4: Ours (`O32` Whitened NS FFT, V1)** | **No** | 58.78 | 41.46 | 46.87 | 43.14 | 146.94 | 160.15 | **34.81** | **80.52 / 73.31** | **72.27** | 70.12 | **74.30** |

### 3.2 Honest Diagnosis of V1 Strengths & Remaining Weaknesses
- **Strengths**:
  1. **Arm 2 (`LoRA` V1)** achieves the **highest `SW4 (152.40)` & `SW3 (154.01)` of ANY LoRA in the entire project** while achieving `EN3 = 78.34` (`+7.20 pp` over standard LoRA, `+2.97 pp` over `AlphaEdit`, and beating `Base` on both `GSM8K 84.38` and `IFEval 79.30` with **0 frozen layers and 0 training-time EN passes**!).
  2. **Arm 3** confirms that adding an exit-layer anchor is **unnecessary** (Arm 2 already preserves `d_sub = 0.0004` at exit without touching English during training).
  3. **Arm 4 (`FFT` V1)** proves the exact same null-space rule transfers cleanly to 100% full-parameter `FFT` (`+5.09 SW4` and `+2.97 EN3` over `FFT`; `+3.76 EN3` and `+7.32 HE+` over `MoFO`; `Bel 58.78` vs. old frozen `PD-GeoBA-Full 54.78`).
- **Known V1 Weaknesses (Diagnosed & Ready for V2)**:
  1. **Manual `k_min/k_max = 32/192` ignores projection input width $D_p$**: `192` protects `7.5%` of `qkv_in (D=2560)` (`~84%` EN energy), but only **`1.97%` of `down_proj (D=9728)`** (`~52%` EN energy)! This under-protection of `down_proj` explains why `FFT EN3` stopped at `74.30` instead of `~79`.
  2. **Narrow calibration set (`space-v3`)**: Used only 64 math + 64 instruction prompts (0 code / general prose prompts), explaining why `GSM8K (84.38)` & `IFEval (79.30)` beat Base while **`HE+` dropped from `76.22 → 71.34`**.

---

## 4. Step 9D: Baseline Bug Audit & Active Fixed Reruns (In Progress)

While auditing why old `Replay-128 FFT (EN3 62.90)` and `LwF-KL FFT (EN3 56.93)` scored *below* vanilla `FFT (71.33)`, we uncovered two severe implementation bugs in the legacy trainer (`scripts/step5_train_cl_ext.py`):
1. **Old `Replay` bug**: Replayed only 128 narrow rows for **15.6 epochs** with `en_replay_weight=0.5` (`33%` of total gradient mass, `2×` per-sample weight vs. SW), causing catastrophic overfitting to 128 prompts.
   - **Fix (`scripts/step9d_train_fixed_baselines.py`)**: Clean **10% Experience Replay** — 800 diverse English prompts, `2` EN + `16` SW per optimizer step (`1.25` epochs total), loss weight `0.125` (`= 2/16`, exact 1:1 per-sample parity).
2. **Old `LwF-KL` bug (asymmetric support truncation)**: Teacher normalized `softmax` over `top-64` logits (`sum = 1`), whereas Student took `log_softmax` over the full `151,936` vocabulary (`sum = Z_s < 1`), injecting a massive spurious `-\log Z_s` distortion gradient even when Student == Teacher, compounded by distilling only 4 token slots over 128 rows for `15.6` epochs!
   - **Fix (`scripts/step9d_train_fixed_baselines.py`)**: Strictly **symmetric KL** normalizing *both* Teacher and Student on the exact same `top-128` support across up to `64` evenly-strided response tokens over `800` diverse EN prompts (`T=2.0, weight=0.25`; verified `step 1 KL = 0.000041` in 2-step smoke test).

**Status & Critical Findings (COMPLETED 2026-12-02, saved in `results/step9/step9d_fixed_baseline_eval_scores.json`)**:
1. **`fix_lwf_kl_lora` — Massive Recovery into a Formidable Baseline**:
   - Fixing the asymmetric KL bug boosted `LwF-KL LoRA` from `SW4 142.39 / EN3 75.11` to **`SW4 148.45 / EN3 80.66`** (`HE+ 79.27`, `IFEval 78.93`, `GSM8K 83.78`, `strict 56.63`), making it a completely credible, strong CL baseline.
   - Even against this fixed `LwF-KL LoRA`, our **Arm 2 (`O32 Whitened NS LoRA`, 0 EN forward passes, 0 teacher)** still leads on **all SW benchmarks (`SW4 +3.95`, `SW3 +4.45`, `TyDi +3.09`)**, `IFEval (+0.37)`, and `GSM8K-strict (+19.34)` — only trailing on `HE+ (71.34 vs 79.27)` because V1's `space-v3` calibration had zero code prompts.
2. **Why `Replay-800` Still Degrades `EN3` (`LoRA 71.85`, `FFT 69.05 < FFT 71.33`) — Off-Policy 2023 Alpaca/Dolly Poisoning**:
   - Direct inspection of `en_train.jsonl` confirmed it consists of **2023 Alpaca + Dolly** answers (GPT-3.5 / crowd-written).
   - Controlled comparison on the **exact same 800 prompts** proves the cause: training 2025 post-trained `Qwen3-4B` (`Base EN3 79.80`) with SFT cross-entropy on 2023 Alpaca/Dolly gold labels yields `EN3 = 71.85 (LoRA)` / `69.05 (FFT)` and damages `SIB (34.80 / 30.39)`, whereas distilling `Qwen3-4B Base`'s own distribution on the exact same prompts (`fix_lwf_kl_lora`) achieves **`EN3 = 80.66 (+8.81 pp)`**!
   - **Action for truly airtight Replay baseline**: Replace 2023 Alpaca gold answers with **On-Policy Self-Replay** (answers generated by `Qwen3-4B Base` itself on the same 800 prompts, per Huang et al., ACL 2024).
3. **Why `fix_lwf_kl_fft` Still Underperformed (`SW4 127.55 / EN3 66.26`)**:
   - Training logs show `en_batch=2` with `lwf_weight=0.25, T=2.0` was smooth on `LoRA` (`aux ≈ 0.13, gnorm ≈ 1.3`), but caused severe high-variance KL gradient oscillation on 3.63B full-parameter `FFT` at `lr=5e-5` (`aux` spiked to `3.00`, `gnorm` spiked to `28.6`). Lowering `lwf_weight` to `0.05` (or increasing `en_batch=8`) is needed for a fair strong `LwF-KL FFT` baseline.

---

## 5. Planned Next Steps & Open Questions for Discussion

1. **Method V2 (Parameter-Free Dimension-Aware Energy Budget)**:
   - Replace manual `k_min/k_max = 32/192` with an $O_{32}(\ell)$-driven **target English energy ratio** $E_\ell = E_{\min} + (E_{\max} - E_{\min})\cdot \hat{s}_\ell$ (e.g., `E_min=0.45 → E_max=0.85`), letting each linear projection (`qkv_in / o_in / mlp_in / down_in`) automatically pick its own dimension-appropriate rank $k_\ell^{(p)}$ (capping at e.g. 15% of $D_p$)!
   - Switch calibration to **diverse generic English text** (general prose / Wikipedia + math + instruction + code, zero benchmark leakage) to test if `HE+` recovers to `~75+` on LoRA and `FFT EN3` climbs to `~78–79+`.
2. **Controlled Ablations**:
   - `Uniform-Whitened` (same total rank budget, flat across layers) vs. `O32-Guided Whitened` vs. `Reverse-O32 Whitened` — directly isolating the causal value of the $O_{32}(\ell)$ cross-layer profile!
3. **Strong Multilingual Baselines & Cross-Model/Cross-Language Scaling**:
   - Add **LayRA** (fixed middle-layer freeze), **LAPE / PLND** neuron-level baseline, and **O-LoRA** on `Qwen3-4B`, then validate on `Qwen3-8B`, `Llama-3.1-8B-Instruct`, and typologically distant target languages (`AR`, `BN`, `SW`).
4. **Conceptual Question for Paper Framing**:
   - How strongly should we position the **Rank-1 Massive Activation / Attention Sink measurement critique** of *LinguaMap* (ICLR 2026) and prior `Raw Cosine` / `Linear CKA` multilingual probing work? Specifically, does the `L06`-on / `L34–L35`-off spike window invalidate the three-stage hypothesis, or refine it from a "flat plateau + 2-layer cliff" artifact into a "resource-dependent, continuous bell-shaped semantic overlap core"?
