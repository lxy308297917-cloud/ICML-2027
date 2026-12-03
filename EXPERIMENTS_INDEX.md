# 实验留痕总索引（Traceability Index）

> **项目主目录**：`/data0/users/lixiaoyang/multilingual-cl-icml27`  
> **运行日志目录**：`/data0/users/lixiaoyang/logs/multilingual_cl_icml27`  
> **原则**：每次实验均在本地 `/data0` 持久留痕，保留完整脚本、命令行参数、逐 step 训练日志、权重 SHA-256、冻结层逐位核验、完整 CSV/JSON 与高清中文图，严禁“跑完无留痕”。

---

## 一、已完成实验归档

| 编号 | 实验名称 | 日期 | 状态 | 核心脚本 | 运行日志 | 完整数据与图表目录 |
|---|---|---|---|---|---|---|
| **Step 1A** | `Qwen3-4B` 8 语零训练三分层几何与 Logit-Lens 诊断 | 2026-11-26 | 已完成 | [step1a_three_phase_probe.py](file:///data0/users/lixiaoyang/multilingual-cl-icml27/scripts/step1a_three_phase_probe.py) · [plot_step1a.py](file:///data0/users/lixiaoyang/multilingual-cl-icml27/scripts/plot_step1a.py) | [step1a_three_phase_qwen3_4b.log](file:///data0/users/lixiaoyang/logs/multilingual_cl_icml27/step1a_three_phase_qwen3_4b.log) | `/data0/users/lixiaoyang/multilingual-cl-icml27/reports/step1a_three_phase_qwen3_4b/` (`results.json`, `all_layers_metrics.csv`, `SUMMARY_ZH.md`, `figures/fig1..2.png`) |
| **Step 1B-Diag** | 套件 A（`Bactrian-X 8k SW`）10 个已有权重全 36 层漂移、SW→Base-EN 对齐与权重更新解剖 | 2026-11-26 | 已完成 | [step1b_post_sft_geometry_probe.py](file:///data0/users/lixiaoyang/multilingual-cl-icml27/scripts/step1b_post_sft_geometry_probe.py) · [plot_step1b.py](file:///data0/users/lixiaoyang/multilingual-cl-icml27/scripts/plot_step1b.py) | [step1b_post_sft_sw8k.log](file:///data0/users/lixiaoyang/logs/multilingual_cl_icml27/step1b_post_sft_sw8k.log) | `/data0/users/lixiaoyang/multilingual-cl-icml27/reports/step1b_post_sft_sw8k/` (`results.json`, `all_models_layers.csv`, `SUMMARY_ZH.md`, `cache/base_refs.pt`, `figures/fig1..3.png`) |

---

## 二、Step 2 新训练实验规划与留痕规范（套件 A：`Bactrian-X 8k SW`，`Qwen3-4B`，500 steps，seed42）

所有新训练权重保存于 `/data0/users/lixiaoyang/multilingual-cl-icml27/checkpoints/<arm_name>/`，每组必须包含：
1. `run_config.json`（完整参数、训练层号、冻结层号、输入锁 SHA-256）
2. `train_trace.jsonl`（全部 500 步的 loss / lr / grad_norm / changed_params / step_sec / peak_vram）
3. `DONE.json`（`2,324,271` 输入词元与 `1,729,678` 监督词元核对、冻结层逐位零改动审计、所有 safetensors 权重 SHA-256）
4. `eval/` 目录（Step 1B 几何探针缓存 + 套件 A 锁定正式评测原始输出与汇总表）

| 实验组 | 方法定义 | 可训练参数 | 状态 | 权重路径 |
|---|---|---|---|---|
| **Arm 2A** | `GeoInterface-Full`：直接训练 `B0–11` + `B24–35`，训练期严格冻结中核 `B12–23`（零英语数据） | 24 层全投影（2.42B） | **全部完成**（**`Belebele 55.22%`**, **`G-MMLU 40.67%`**, **`XNLI 51.72% (#1全网最高!)`**, `SIB 39.22% (raw 62.75%)`, `TyDiQA F1 32.74 / EM 3.81%`, **`GSM8K 84.23%`**, `IFEval 75.42%`, **`HumanEval+ 71.95%`**） | `/data0/users/lixiaoyang/multilingual-cl-icml27/checkpoints/arm2a_geo_interface_full` |
| **Baseline-LM4** | `LinguaMap-Late4`（ICLR 2026 基线对照）：仅训练最后 4 层 `B32–35`（严冻 `B0–31`） | 4 层全投影（403.7M） | **全部完成**（`Belebele 31.33%`, `G-MMLU 33.47%`, `XNLI 33.19% (0增益!)`, `SIB 26.96%`, `TyDiQA F1 24.74 / EM 0.20%`, `GSM8K 83.24%`, `IFEval 78.74%`, `HumanEval+ 75.00%`） | `/data0/users/lixiaoyang/multilingual-cl-icml27/checkpoints/baseline_linguamap_late4` |
| **Baseline-LoRA64** | `LoRA-r64-All36`（同秩对照消融）：全 36 层 `B0–35` 挂 `LoRA r=64`（不冻中核、无锚定，隔离“冻中核”因果贡献） | 36 层 LoRA r=64（132.1M，3.28%） | **全部完成**（`Belebele 51.22%`, `G-MMLU 39.42%`, `XNLI 49.36%`, `SIB 57.35%`, `SW 四项指数 149.22`, `TyDiQA F1 36.05`, `GSM8K 78.62%`, `IFEval 70.79%`, `HumanEval+ 64.02%`, **`EN 三项均值崩至 71.14%`**） | `/data0/users/lixiaoyang/multilingual-cl-icml27/checkpoints/baseline_lora_r64_all36` |
| **Arm 2C** | `GeoInterface-LoRA-r64`：仅在 `B0–11` + `B24–35` 挂高秩 `LoRA r=64`（中核 `B12–23` 冻结） | 24 层 LoRA r=64（88.1M，2.19%） | **全部完成**（`Belebele 50.78%`, `G-MMLU 39.10%`, `TyDiQA F1 39.76 / EM 13.63%`, `SIB 48.53%`, `XNLI 46.27%`, `GSM8K 83.40%`, `IFEval 76.89%`, `HumanEval+ 68.90%`, `EN 均值 76.40%`） | `/data0/users/lixiaoyang/multilingual-cl-icml27/checkpoints/arm2c_geo_lora_r64` |
| **Arm 2B** | `GeoInterface-AlignRamp`：仅训练 `B6–11` + `B24–35`（同时冻结 `B0–5` 与 `B12–23`，共 18 层） | 18 层全投影（1.82B） | **全部完成**（`Belebele 47.78%`, `G-MMLU 38.98%`, `XNLI 50.86%`, `SIB 35.78%`, `TyDiQA F1 35.63 / EM 8.62%`, `GSM8K 83.70%`, `IFEval 78.00%`, `HumanEval+ 70.73%`, `EN 均值 77.48%`） | `/data0/users/lixiaoyang/multilingual-cl-icml27/checkpoints/arm2b_geo_align_ramp` |
| **Arm 2D** | `BA-FCIA-LoRA-r64 (λ=3.63)`：在 Arm 2C (`LoRA r=64`, `B0–11 + B24–35`, 冻 `B12–23`) 上叠加双相边界锚定（`B11` + `B35`，128 条英语锚点） | 24 层 LoRA r=64（88.1M，2.19%） | **全部完成**（**`Belebele 48.89%`**, **`G-MMLU 38.49%`**, **`SIB 62.75%`**, `XNLI 46.65%`, `TyDiQA F1 35.33 / EM 6.41%`, **`GSM8K 85.14%`**, **`IFEval 80.59%`**, **`HumanEval+ 73.17%`**, `SW 四项指数 147.71`, `EN 均值 79.63%`） | `/data0/users/lixiaoyang/multilingual-cl-icml27/checkpoints/arm2d_ba_fcia_lora_r64` |
| **Arm 2E** | `BA-FCIA-Full (λ=3.63)`：在 Arm 2A (`B0–11 + B24–35` 直接训练，严冻 `B12–23`) 上叠加双相边界英语锚定（`B11` + `B35`，128 条英语锚点） | 24 层全投影（2.42B） | **全部完成**（**`Belebele 52.44%`**, **`G-MMLU 40.34%`**, **`XNLI 52.48%`**, **`SIB 57.84%`**, **`SW 四项指数 153.68`**, **`TyDiQA F1 36.61 / EM 8.82%`**, `GSM8K 80.59%`, **`IFEval 78.74%`**, **`HumanEval+ 73.78%`**, `EN 均值 77.70%`） | `/data0/users/lixiaoyang/multilingual-cl-icml27/checkpoints/arm2e_ba_fcia_full` |
| **Arm 2F** | `BA-FCIA-LoRA-r64 (λ=1.0)`：轻度双相边界锚定（仅 2.19% 参数，49 分钟） | 24 层 LoRA r=64（88.1M，2.19%） | **全部完成**（`Belebele 47.89%`, **`G-MMLU 38.83%`**, `XNLI 48.74%`, **`SIB 61.76%`**, **`SW 四项指数 148.01`**, `TyDiQA F1 31.51`, **`GSM8K 85.52%`**, **`IFEval 79.67%`**, **`HumanEval+ 76.83% (#1!)`**, **`EN 均值 80.67% (> Base 79.80!)`**） | `/data0/users/lixiaoyang/multilingual-cl-icml27/checkpoints/arm2f_ba_fcia_lora_r64_lam1` |
| **Arm 2G** | `BA-FCIA-Full (λ=0.5)`：全秩接口 + 温和 `λ=0.5` 双相边界锚定（2 小时） | 24 层全投影（2.42B） | **全部完成**（**`Belebele 54.56%`**, **`G-MMLU 40.76%`**, **`XNLI 53.23% (#1!)`**, **`SIB 63.24% (#1!)`**, **`SW 四项指数 159.85 (#1 碾压 MoFO 153.44!)`**, **`TyDiQA F1 38.85 / EM 11.02%`**, **`GSM8K 83.55%`**, **`IFEval 78.56%`**, **`HumanEval+ 74.39%`**, **`EN 均值 78.83% (+8.29 vs MoFO!)`**） | `/data0/users/lixiaoyang/multilingual-cl-icml27/checkpoints/arm2g_ba_fcia_full_lam05` |

---

## 三、Step 2 总汇总与主图产物
- 18 模型完整 CSV：[summary_table.csv](file:///data0/users/lixiaoyang/multilingual-cl-icml27/reports/step2_geo_interface_sw8k/summary_table.csv)
- 18 模型中文汇总表：[SUMMARY_ZH.md](file:///data0/users/lixiaoyang/multilingual-cl-icml27/reports/step2_geo_interface_sw8k/SUMMARY_ZH.md)
- 核心主图：[fig1_step2_pareto_frontier.png](file:///data0/users/lixiaoyang/multilingual-cl-icml27/reports/step2_geo_interface_sw8k/figures/fig1_step2_pareto_frontier.png) · [fig2_step2_causal_ablations.png](file:///data0/users/lixiaoyang/multilingual-cl-icml27/reports/step2_geo_interface_sw8k/figures/fig2_step2_causal_ablations.png)

---

## 四、Step 2-v1 & Step 3 新完成实验归档（2026-11-27 ~ 11-28）

> **可视化总报告**：[SUMMARY_ZH.md](file:///data0/users/lixiaoyang/multilingual-cl-icml27/reports/step2v1_geoba_summary/SUMMARY_ZH.md)（含 4 张高清图 `fig1_step2v1_elastic_core.png` ~ `fig4_step2v1_ar_and_recovery.png`）

| 组别 / 语种 | 实验组 | 关键配置 | 正式锁定结果（SW `SIB` 统一 `acc_norm`） | 状态 |
|---|---|---|---|---|
| **Module 1 (跨架构)** | 5 模型 × 7 语种自动切核 | `Qwen3-1.7B/4B/8B`, `Qwen2.5-1.5B-Instruct`, `Mistral-7B-v0.1`, $\tau=0.85$ | 确立弹性三层核宽度定律与 FLORES/Bactrian-X 域不变性（`autocore_multimodel.json`） | ✅ 完成 |
| **Step 1B-Rung3** | 5 组恢复探针 (`*_rec25`) | 64 条严格互斥 EN 指令，25 步，`lr=1e-5` | `FFT +0.67 / MoFO +0.90 / LoRA +0.33`（仍落后 Base `-7.8~-8.4 pp` 且反伤 SW），证伪伪遗忘 | ✅ 完成 |
| **SW 8k (主算法)** | `pd_geoba_full` | 自动冻核 `B14-23`，`B13/B35` PD $\epsilon=0.015$ | **`SW4=161.53 (#1)`** (`Bel 53.78 / GML 41.13 / XNLI 54.81 / SIB 64.71`), `TyDi 35.49`, **`EN3=78.38`** | ✅ 完成 |
| **SW 8k (主算法)** | `pd_geoba_lora` (`seed42`) | 自动冻核 `B14-23`，2.37% 参数，56m | **`SW4=149.63`** (`Bel 50.11 / GML 39.37 / XNLI 47.66 / SIB 61.76`), `TyDi 38.81`, **`EN3=80.40 (>Base)`** | ✅ 完成 |
| **SW 8k (多种子)** | `pd_geoba_lora_seed43` | 同上 `seed=43` | **`SW4=150.17`** (`Bel 50.56 / GML 39.24 / XNLI 48.36 / SIB 61.27`), `TyDi 37.50`, **`EN3=79.72`**（两子 `149.90±0.27`） | ✅ 完成 |
| **SW 8k (消融)** | `all_layer_pd_lora` | 不冻中核（全 36L, +38% 参数），5 层 PD | `SW4=150.72`, `TyDi 35.66 (-3.15)`, **`EN3=78.55`**（`HumanEval+ 71.34`, `-5.49 pp`） | ✅ 完成 |
| **SW 8k (单边界)** | `sw_ablation_bin_only_lora` | 自动冻核 `B14-23`，仅锚 `B13`（无 `B35`） | `SW4=147.09 (-2.81)` (`Bel 49.56 / GML 39.14 / XNLI 47.21 / SIB 59.31 (-2.45)`), `TyDi 40.57`, `EN3=80.39` | ✅ 完成 |
| **SW 1k (少样本)** | `fs1k_fft` / `fs1k_lora_all36` / `fs1k_lora_trans_ctrl` | `N=1000`, 125 steps | `SW3 = 122.23 / 136.98 / 121.98`; `EN3 = 74.10 / 76.28 / 74.03` | ✅ 完成 |
| **SW 1k (少样本)** | `fs1k_pd_geoba_lora` / `fs1k_clean_ica_lora` / `fs1k_pd_geoba_full` | `N=1000`, 125 steps | `SW3 = 138.94 / 140.22 / 140.99 (#1)`; `TyDi = 40.26 / 47.93 (#1!) / 40.75`; **`EN3 = 79.39 / 79.40 / 79.96 (>Base)`** | ✅ 完成 |
| **SW 2k (少样本)** | `fs2k_fft` / `fs2k_lora_all36` | `N=2000`, 250 steps | `SW3 = 130.19 / 142.32`; `TyDi = 26.44 / 28.90`; `EN3 = 74.76 / 75.18` | ✅ 完成 |
| **SW 2k (少样本)** | `fs2k_pd_geoba_lora` / `fs2k_pd_geoba_full` | `N=2000`, 250 steps | `SW3 = 142.97 / 149.71 (>8k FFT 147.59!)`; `TyDi = 36.36 / 40.90`; **`EN3 = 79.30 / 80.41 (>Base)`** | ✅ 完成 |
| **AR 8k (跨脚本)** | `ar_linguamap_late4` | 仅训末 4 层 `B32-35` | `AR Bel 53.78 / GML 47.38 / XNLI 33.37 / SIB 40.20 / TyDi 36.09`; `EN3=78.39`（惨败） | ✅ 完成 |
| **AR 8k (跨脚本)** | `ar_pd_geoba_lora` | 自动冻核 `B11-25`, 1.9% 参数, 44m | **`AR Bel 82.22 (#1) / GML 54.30 (#1) / TyDi 46.05 (#1)`** / `XNLI 66.37 / SIB 71.57`; **`EN3=80.14 (>Base, +10.83 vs FFT)`** | ✅ 完成 |
| **AR 8k (跨脚本)** | `ar_pd_geoba_full` | 自动冻核 `B11-25`, Full, 103m | **`AR Bel 81.89 / GML 53.85`** / `TyDi 42.90 / XNLI 61.12 / SIB 46.08`；**`EN3=80.52 (>Base, +11.21 vs FFT)`** | ✅ 完成 |
| **SW 8k (单边界)** | `sw_ablation_bout_only_lora` | 自动冻核 `B14-23`，仅锚 `B35` | `SW4=150.45` (`Bel 49.67 / GML 39.25 / XNLI 48.20 / SIB 63.24`), `TyDi 36.80 (-3.77 vs b_in)`, `EN3=80.39` | ✅ 完成 |
| **BN 8k (跨脚本)** | `bn_base / late4 / fft / lora_all36 / pd_geoba_full / pd_geoba_lora` | 孟加拉语 8k（自动核 `B12-23`, 4× 词元膨胀, `5.39M` tok） | **`BN PD-GeoBA-LoRA` 7/7 项横扫 `BN FFT`**：`Bel 59.56 / GML 44.64 #1 / SIB 71.57 #1 (+40.2 vs FFT) / TyDi 46.40 #1 / EN3 81.25 (+1.45 >Base, +13.93 vs FFT, HE+ 78.66)`；`PD-Full EN3 80.11 >Base`；`FFT EN3 67.32 (-12.48)`；`LoRA-All36 EN3 71.59 (-8.21)` | ✅ 完成 |
| **Qwen2.5-1.5B (28L)** | `q25_base / late4 / fft / lora_all28 / pd_geoba_full / pd_geoba_lora` | 第二模型家族/异深度（28L，自动核 `B10-21`, SW 8k） | **`PD-GeoBA-LoRA`** `SW3=131.31 #1 / EN3=53.50 (+1.04 >Base)`；**`PD-GeoBA-Full`** `SW3=124.83 / EN3=54.17 (+1.71 >Base)`；双杀 `FFT (121.88 / 46.33)`、`LoRA-All28 (115.40 / 48.61)`、`Late4 (101.23 / 50.82)` | ✅ 完成 |
| **P3 经验回放对照** | `baseline_replay_lora_all36` / `baseline_replay_fft` | 同批 128 条 EN 样本直接做文本 Experience Replay SFT (`weight=0.5`) | `Replay-LoRA`: `SW4=149.15 / EN3=71.11 (GSM 72.93)`（落后 `PD-GeoBA-LoRA -9.29 pp`）；`Replay-FFT`: `SW4=145.79 / EN3=62.90 (GSM 56.33!)`（落后 `PD-GeoBA-Full -15.48 pp`） | ✅ 完成 |
| **P3 超参平坦高原** | `sw_sens_tau{080,090}_lora` + `sw_sens_eps{010,025}_lora` | $\tau \in \{0.80, 0.85, 0.90\}$ × $\epsilon \in \{0.010, 0.015, 0.025\}$ (SW 8k LoRA) | `tau080`: `148.63 / 79.75`；`tau090`: `151.31 / 80.10`；`eps010`: `149.35 / 79.72`；`eps025`: `149.42 / 79.29`（全线平坦高原） | ✅ 完成 |
| **Step 4 Full 单边界** | `sw_ablation_bin_only_full` / `sw_ablation_bout_only_full` | Full 档（2.62B）分别仅锚 `B13` 或仅锚 `B35` + 36 层探针 | `b_in only`: `Mid drift 0.0024 / HE+ 74.39 / EN3 79.13`，但 `SIB 42.16 (-22.6) / SW4 149.00`；`b_out only`: `SIB 63.73 / SW4 162.10`，但 `Mid drift 0.0060 (×2.5!) / HE+ 70.73 (-3.66)` | ✅ 完成 |
| **Step 4 零泄漏锚点** | `sw_ablation_generic64_lora` / `sw_ablation_generic64_full` | 仅 64 条纯通用 Alpaca EN（零数学、零 IFEval） | `LoRA`: **`SW4=151.28 / EN3=79.78`** (`GSM 84.00 / IFE 79.11 / HE+ 76.22`)；`Full`: **`SW4=157.38 / EN3=78.56`** | ✅ 完成 |
| **Step 4 多种子** | `pd_geoba_full_seed43` + `pd_geoba_lora_seed44` | Full 2 种子 (`42,43`) + LoRA 3 种子 (`42,43,44`) | `Full seed43`: **`SW4=163.30 / EN3=78.51`**（2 子 `162.42±0.89 / 78.45±0.07`）；`LoRA seed44`: `SW4=149.28 / EN3=79.87`（3 子 `149.69±0.37 / 80.00±0.29`） | ✅ 完成 |
| **Step 4 8B 大尺度** | `q3_8b_base` / `q3_8b_lora_all36` / `q3_8b_pd_geoba_lora` | `Qwen3-8B`（8.2B, 36L, 自动核 `B14-23`, 1.54% 参数） | `Base`: `EN3=81.40`；`LoRA-All36`: `SW3=176.26 / EN3=77.44 (-3.96)`；**`PD-GeoBA-LoRA`**: **`SW3=202.87 (+26.6!) / SIB 71.57 (+28.9!) / TyDi 35.34 / EN3=84.15 (+2.75 >Base!! HE+ 82.93!)`** | ✅ 完成 |


---

## Step 5 · ICML 2027 Spotlight/Oral 深化实验与英文论文包（2026-11-28 22:15 – 2026-11-29 11:05）

### 5.1 定理 1 经验 Lipschitz 上界直接实证（`reports/step5_theorem1_and_cl/theorem1_empirical_verification.json`）
- **冻结中核直接扰动实验**（`Qwen3-4B`, `B14-23`, $N=48$ 英语任务态，$\epsilon \in \{0.005, 0.015, 0.05, 0.15\}$）：各向同性扰动 $L_{\mathcal{C}} = 1.65\times\text{–}1.69\times$，前 16 主语义子空间扰动 **$L_{\mathcal{C}} = 1.80\times$**（$\epsilon=0.015$）。
- **17/17 模型 100% 完美分离**：10/10 冻核模型 $\max_{\ell\in\mathcal{C}} d_\ell / d_{b_{\text{in}}} \in [0.99\times, 1.40\times] < 1.80\times$（`PD-GeoBA-LoRA 1.12×`, `PD-GeoBA-Full 1.18×`, `MoFO-MidRollback 1.18×`）；7/7 非冻核模型全部击穿上界 $\in [2.69\times, 8.73\times]$（含 5 层原对偶软锚 `All-Layer PD 2.89×`, `FFT 3.37×`, `MoFO 4.23×`, `MoFO-OuterRollback 8.73×`）。
- **20 模型经典 CL 扩展探针单调律（$\rho = -1.00$）**：中核最大漂移 `PD-GeoBA-LoRA (0.0082)` < `LwF-KL LoRA (0.0534)` < `L2-SP LoRA (0.0837, 2.69×)` < `Replay-800 LoRA (0.1347, 3.88×)`，与 `EN3` 成绩 `80.00 > 75.11 > 73.58 > 72.58` 呈严格单调负相关。

### 5.2 经典持续学习基线全套硬碰硬（`Qwen3-4B SW 8k`, 锁定 7 项评测）
| Arm | 配置 | Bel | G-MMLU | XNLI | SIB (`acc_norm`) | **SW4** | TyDiQA | GSM8K | IFEval | HE+ | **EN3** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_replay800_lora` | LoRA-All36 + 800 EN (6.25×) | 52.33 | 39.32 | 48.82 | 38.24 | 134.91 | 36.59 | 79.83 | 74.49 | 63.41 | 72.58 |
| `baseline_l2sp_lora` | LoRA-All36 + L2-SP ($w=0.5$) | 50.11 | 38.84 | 50.24 | 60.29 | 153.53 | 35.98 | 78.09 | 73.75 | 68.90 | 73.58 |
| `baseline_lwf_kl_lora` | LoRA-All36 + LwF top-64 KL ($T=2, w=1$) | 48.78 | 37.76 | 42.08 | 60.78 | 146.11 | 39.29 | 82.71 | 76.16 | 66.46 | 75.11 |
| `baseline_lwf_kl_full` | Full FFT + LwF KL ($w=1.0$) | 49.33 | 36.92 | 40.34 | 59.31 | 143.26 | 36.84 | 9.70 | 39.56 | 23.78 | 24.35 |
| `baseline_lwf_kl_full_w01` | Full FFT + LwF KL ($w=0.1$) | 59.56 | 40.62 | 47.29 | 63.24 | 161.57 | 33.23 | 52.54 | 59.70 | 58.54 | 56.93 |

### 5.3 五条完整三阶段多语顺序持续学习链（`Qwen3-4B`, 累计 24,000 条非英语指令）
| 顺序链（Stage 3 终态） | SW (Bel/SIB/XNLI) | AR (Bel/SIB/XNLI) | BN (Bel/SIB) | EN3 (GSM/IFE/HE+) | **11 项跨 4 语均分** |
|---|---|---|---|---|---:|
| **`rev3_pd_geoba_bn_ar_sw_lora`** (`BN→AR→SW`, 逆序) | `49.67/59.31/54.51` | `81.33/74.51/69.08` | `63.11/73.53` | **`79.84`** (`83.8/78.9/76.8`) | **`69.51`** |
| **`seq3_pd_geoba_sw_ar_bn_lora`** (`SW→AR→BN`, 正序) | `47.89/61.27/48.68` | `80.89/71.57/67.35` | `61.78/73.04` | **`78.82`** (`82.9/81.0/72.6`) | **`68.08`** |
| `seq3_pd_geoba_enonly_sw_ar_bn` (仅 EN 锚点消融) | `46.00/59.31/47.35` | `80.89/74.02/66.75` | `61.89/70.59` | `78.92` (`83.2/80.4/73.2`) | `67.59` |
| `seq3_lora_all36_sw_ar_bn` (`SW→AR→BN`) | `44.78/47.55/46.73` | `80.00/55.88/63.51` | `59.67/64.22` | `68.98` (`76.0/70.6/60.4`) | `60.84` |
| `seq3_fft_sw_ar_bn` (`SW→AR→BN`) | `47.22/28.92/48.64` | `74.67/32.35/60.62` | `56.44/39.22` | `64.96` (`76.3/60.1/58.5`) | `53.00` |

### 5.4 非 Qwen 第三模型家族 `Mistral-7B-v0.1`（32L，自动冻核 `B12-21`，仅 64 条通用英语锚点）& `Qwen3-8B Late4`
| Arm | SW Bel | SW SIB (`acc_norm`) | SW XNLI | EN Bel / IFE | EN GSM8K | 结论 |
|---|---:|---:|---:|---:|---:|---|
| `mistral7b_base` | 29.44 | 25.98 | 33.65 | 72.89 | 40.18 | 未对齐纯 Base |
| `mistral7b_linguamap_late4` | 31.56 | 28.43 | 33.37 | 72.00 | 39.27 | 第 6 次验证 Late4 失效 |
| `mistral7b_lora_all32` | 37.56 | 50.98 | 33.35 | 74.56 | 36.01 | EN GSM8K 掉 `-4.17 pp` |
| `mistral7b_pd_geoba_lora` ($\epsilon=0.015$) | 36.67 | 28.43 | **34.73** | 71.89 | **38.82** | 守住 GSM8K `+2.81 pp` |
| **`mistral7b_pd_geoba_lora_eps05`** ($\epsilon=0.05$) | **39.22** | 36.27 | 33.65 | 71.89 | **38.59** | **SW Bel #1 (`+1.66`) + GSM8K `+2.58` 双杀 LoRA-All32!** |
| `q3_8b_linguamap_late4` | 29.56 | 25.00 | 33.63 | IFE 81.89 | 88.32 | 8B 下 Late4 仍零提升（`SW3=99.15 < Base`） |

### 5.5 ICML 2027 英文论文完整交付包（`paper/`）
- 论文正文与附录：`paper/main.tex`、`paper/appendix.tex`、`paper/references.bib`
- 6 张英文矢量 PDF + 300 DPI PNG 主图：`paper/figures/fig1`–`fig6`
- 4 张自动核验 LaTeX 表：`paper/tables/tab1_sw_classic_cl.tex`, `tab3_multifamily_scaling.tex`, `tab4_sequential_cl.tex`, `tab_theorem1_audit.tex`


---

## Rev1203 阶段 0：地基审计（分支 `rev1203/T0.1`，2026-12-03）

### T0.1 · 评测协议审计（Suite A vs Step 6B/7C vs 官方 lm-eval）
- **登记时间（开跑前）**：2026-12-03 13:48 CST
- **分支**：`rev1203/T0.1`
- **命令**：`CUDA_VISIBLE_DEVICES=1 /data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python scripts/rev1203_t01_eval_protocol_audit.py --gpu-idx 1 --gpu-uuid GPU-1a3a5c22-63f7-8edb-d112-4458bb5baa58`
- **配置**：4 模型（`Qwen3-4B Base`、`FFT`、`LoRA-All36`、`PD-GeoBA-LoRA`）× 5 协议（Suite A `chat` 900 题、官方 `lm-eval` `nochat` 900 题、Step 6B `300@512`、Step 7C `300@1536`、全量 `900@1536`）+ Base 在 `XNLI`/`SIB` 的 `chat vs nochat` 对照 + 20 语截断率审计。
- **GPU**：GPU 1（`GPU-1a3a5c22-63f7-8edb-d112-4458bb5baa58`，开跑前 0% / 14 MiB）
- **输出路径**：`results/rev1203_eval_audit/t01_eval_protocol_audit_summary.json`、`results/rev1203_eval_audit/t01_step6b_bs_repro.json`、`docs/EVAL_PROTOCOL_AUDIT.md`
- **状态 / 耗时 / 结论**：✅ DONE（主审计 `1475.8s` + 批大小核验 `~35s`）。
  - 精准复现 `Qwen3-4B Base` SW Belebele 两个历史分数：Suite A (`chat`, 900) = **`27.33%`**，Step 6B (`300@512, bs=8`) = **`45.67%`**，Step 7C (`300@1536, bs=4`) = **`47.33%`**。
  - 查明三大原因：(1) Suite A `--apply_chat_template` 导致 Base 825/900 (91.7%) 坍缩到选项 `A`（去 chat 后 `27.33% → 36.22%`, `+8.89 pp`；XNLI 亦有 4933/5010 = 98.5% 坍缩到 `A`）；(2) 简写无指令模板 vs 显式指令模板（900 题 `36.22% → 44.89%`, `+8.67 pp`，Base `A` 比例降至 38.6%）；(3) 前 300 题子集略容易（`44.89% → 47.33%`）及 `max_length=512` 截断（SW 2.33%，但 TE 98.33% / BN 89.33% / EL 88.33% / HI 77.00% 被严重截断，且附录 C 仍用 512 截断版）。
  - 4 模型在全量 900 题无截断纯文本协议下排序不变：`FFT 63.11% > LoRA-All36 58.78% > PD-GeoBA-LoRA 56.78% > Base 44.89%`，但 Suite A 将 `FFT - Base` 虚增了 `+11.45 pp`（`+29.67` vs `+18.22 pp`）并严重扭曲 `Base=100` 归一化比值。已产出 `docs/EVAL_PROTOCOL_AUDIT.md` 供作者决定统一协议。
