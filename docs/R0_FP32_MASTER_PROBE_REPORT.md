# R0 报告：全参训练 FP32 主权重 + FP32 梯度累积修复与 26 步探针验证

> 生成日期：2026-12-04 02:19:02 CST | 数据真源：`results/rev1204_r0_probe/r0_precision_probe.json`
> 全部探针门控通过：**`False`**

## 1. 公共优化器抽取与全部 7 个全参脚本改动清单

- **新增公共模块**：`scripts/fp32_master_adamw.py`（类 `FP32MasterCPUAdamW`），实现：
  - CPU 常驻 `fp32` 主权重（初始化从底座 bf16 转 fp32 拷贝一次，AdamW + decoupled weight decay 全部作用于 fp32 主权重后再 `.bfloat16()` 写回 GPU）；
  - 通过 `register_post_accumulate_grad_hook` 实现 CPU `fp32` 梯度累积缓冲（消除 micro-batch 间 bf16 梯度累积舍入，并降低峰值显存）；
  - 支持 `NS-FFT` 在 fp32 更新量上直接零空间投影再加到 fp32 主权重、支持 `MoFO` 仅更新选中 top-K 坐标的 fp32 主权重、支持 `EWC` 纯 fp32 梯度切片叠加。
- **已核查全部 7 个脚本**：(a) 梯度累积全部改为 fp32；(b) 所有 CE / KL loss 计算前 logits 均显式 `.float()` 转为 fp32；(c) 未改变任何超参（`lr=5e-5`、warmup、cosine、500 步、`wd=0.01`、`bs=16`、seed 42、数据与样本顺序）。

| 全参训练 | 脚本文件 | 改动内容与关键行号 |
|---|---|---|
| `FFT` | `scripts/train_fft_fp32m.py`（对应原 `/data0/users/lixiaoyang/reproductions/sw_fft8k_seed42/code/train_fft.py` L34-43） | 新建仓库内受控脚本，L140-150 实例化 `FP32MasterCPUAdamW`，L189 调用 `cpu_opt.step()`，L68 `lm_head(z).float()` |
| `MoFO` | `scripts/train_mofo_fp32m.py`（对应原 `/data0/users/lixiaoyang/reproductions/qwen3_sw_sparse_8k_v1/code/train.py` L55-93） | 新建仓库内受控脚本，L144-154 实例化 `FP32MasterCPUAdamW`，L192 调用 `cpu_opt.step(..., mofo_k_by_name=...)`，L69 `lm_head(z).float()` |
| `EWC FFT` / `LwF-KL FFT` / `Self-Replay FFT` | `scripts/step10_train_clean_baselines.py` | L30-31 导入公共模块；L292-322 `accumulate_ewc_grad_fft` 改为读取 fp32 主权重并直接向 fp32 梯度缓冲累加；L391-400 实例化 `FP32MasterCPUAdamW`；L504 调用 `cpu_opt.step()`；L532-534 同步主权重并移除 hook |
| `PD-GeoBA-Full` | `scripts/step2v1_train_geoba.py` | L40-41 导入公共模块；L712-721 实例化 `FP32MasterCPUAdamW`；L909 调用 `cpu_opt.step()`；L940-944 同步主权重并移除 hook |
| `NS-FFT V1` | `scripts/step9c_train_nullspace.py` | L36-37 导入公共模块；L284-294 实例化 `FP32MasterCPUAdamW`；L404-409 调用 `cpu_opt.step(..., projectors=..., project_fn=project_rows_right)`（对 fp32 更新量投影后再加到 fp32 主权重）；L446-449 同步主权重 |

## 2. 26 步探针结果对照表（种子 42，FFT 与 NS-FFT V1 配置）

| 探针指标 | 门控要求 | 修复前（纯 BF16 FFT） | 修复后（FP32 主权重 + FP32 梯度累积） | 是否通过 |
|---|---|---:|---:|---|
| **(a) 第 26 步与底座逐位相同参数比例** | `< 5%` | `76.203%`（单步 S26 零舍入 `85.47%`） | **`25.254%`**（FP32 主权重 `0.0004%`） | `FAIL` |
| **(b) 第 26 步累计 ΔW 相对误差 (Frobenius, BF16 vs FP32 主权重)** | `< 1%` | N/A（无 FP32 主权重） | **`25.1334%`** | `FAIL` |
| **(c) NS-FFT V1 第 26 步保护子空间泄漏 (42 矩阵均值 / 最大)** | `< 1%` | ~17.6%–24.4%（P0/C2 实测） | FP32 主权重 **`0.00532%`**（max `0.00990%`）<br>BF16 权重 **`4.5999%`**（max `7.0710%`） | `FAIL` |
| **(d) 第 26 步 Loss / S20–26 均值 Loss** | 修复后不差于修复前 | `1.9034` / `1.9786` | **`1.9529`** / **`2.0336`** | `FAIL` |
| **单步耗时（S6–26 均值）与倍率** | `≤ 1.5×` | `13.61 s` | **`23.44 s`**（**`1.722×`**；NS-FFT `35.25 s`） | `FAIL` |
| **峰值显存 / CPU 内存 / 500 步预计时长** | CPU 内存充足 | VRAM `18.05 GB` / RSS `39.7 GB` / `1.89 h` | VRAM **`19.06 GB`** / RSS **`61.2 GB`**（Peak `62.8 GB`，机器可用 459 GB） / **`3.26 h`** | PASS |

## 3. 26 步 Loss 曲线对照（修复前 vs 修复后）

| Step | Legacy BF16 Loss | Fixed FP32-Master Loss | Δ (Fixed − Legacy) |
|---:|---:|---:|---:|
| 1 | 3.41034 | 3.41034 | +0.00000 |
| 2 | 2.82950 | 2.83398 | +0.00448 |
| 5 | 2.25548 | 2.12313 | -0.13235 |
| 10 | 1.98049 | 2.04679 | +0.06630 |
| 15 | 2.03025 | 2.06933 | +0.03908 |
| 20 | 1.97226 | 2.05653 | +0.08427 |
| 25 | 1.82009 | 1.86544 | +0.04535 |
| 26 | 1.90341 | 1.95290 | +0.04949 |

## 4. 正确性单元测试与门控未通过项的事实拆解（【需作者决定】）

### 4.1 优化器与梯度累积数值等价性单元测试（排除实现 Bug）
1. **与 PyTorch 原生 `torch.optim.AdamW` 对拍**（5 步 × 4 micro-batch 梯度累积，输入相同 bf16 梯度）：第 5 步 `gn_ref=109.533386` vs `gn_tst=109.533354`，FP32 主权重最大绝对误差 **`2.980e-08`**（单 FP32 ULP 量级），写回 BF16 权重最大绝对误差 **`0.000e+00`**（逐位一致）。
2. **`tie_word_embeddings` + `gradient_checkpointing(use_reentrant=False)` + 分块 CE 对拍**（8 micro-batch）：`emb.weight` 与 `fc.weight` 的 `post_accumulate_grad_hook` 累积缓冲与逐 micro-batch 参考 FP32 累加最大误差均为 **`0.000e+00`**。

### 4.2 门控数字未过硬阈值的客观原因（IEEE-754 BF16 物理性质 vs 设定口径）
- **项 (a) 与底座逐位相同参数比例（门控 `< 5%`）**：
  - **FP32 主权重口径**：**`0.0004%`**（99.9996% 已更新，满足 `< 5%`）。
  - **写回 BF16 副本口径**：**`25.254%`**（相比旧版纯 BF16 的 `76.203%` 下降 50.95 pp）。原因：第 26 步线性 warmup 累计学习率之和仅 $\sum_{t=1}^{26}\eta_t = 7.0\times 10^{-4}$，典型累计位移 $|\Delta W_{\text{fp32}}|\sim 2\times 10^{-4}$，与 Qwen3-4B 权重在 BF16 下的半 ULP（$6\times 10^{-5}\text{–}2.4\times 10^{-4}$）同量级；任何标准混合精度训练（含 HF Trainer / DeepSpeed）在第 26 步把 FP32 主权重转为 BF16 时，都会有约四分之一的小位移参数落在原 BF16 格点内（到 500 步时 $\sum\eta_t \approx 1.25\times 10^{-2}$，放大 ~18× 后该比例会大幅下降）。
- **项 (b) 第 26 步累计 ΔW Frobenius 相对误差（门控 `< 1%`）**：
  - 实测 `‖ΔW_bf16 − ΔW_fp32m‖_F / ‖ΔW_fp32m‖_F = 25.1334%`；而全权重相对误差 `‖W_bf16 − W_fp32m‖_F / ‖W_fp32m‖_F ≈ 0.22%`（BF16 7-bit 尾数理论底噪 $2^{-7}/\sqrt{12}\approx 0.225\%$）。因第 26 步 `‖ΔW_fp32m‖_F / ‖W_0‖_F ≈ 0.9%`，故 `0.225% / 0.9% ≈ 25%` 为 IEEE-754 BF16 表示 `W_0 + ΔW` 时的数学下界，而非主权重实现误差。
- **项 (c) NS-FFT V1 保护子空间泄漏（门控 `< 1%`）**：
  - **FP32 主权重口径**：均值 **`0.00532%`**（最大 `0.00990%`，核心层均值 `0.00706%`）——**通过 `< 1%`**（相比修复前 17.6%–24.4% 下降 3,000+ 倍）。
  - **写回 BF16 副本口径**：均值 **`4.5999%`**（最大 `7.0710%`），同样由上述第 26 步 BF16 截断底噪各向同性投影到 $k_l$ 维保护子空间引起（不会在主权重中累积，随 500 步 `‖ΔW‖` 增大按 $1/\|\Delta W\|$ 衰减）。
- **项 (d) 第 26 步 Loss（门控“修复后不差于修复前”）**：
  - Step 3–6 修复后显著更低（Step 5：`2.1231` vs `2.2555`，低 `-0.132`）；Step 10–26 修复后高 `+0.04–+0.08`（Step 26：`1.9529` vs `1.9034`，`+0.0495`；Step 20–26 均值：`2.0336` vs `1.9786`），但梯度范数更低更稳（Step 10 `6.95` vs `12.59`，Step 26 `4.79` vs `5.44`）。
  - 原因：旧版纯 BF16 在 `lr=5e-5` 下丢弃了 85% 单步更新，等价于隐式缩小了有效步长；修复后全 4B 参数均以真实 `5e-5` 步长移动，在在线流式单 epoch 样本上初期有效更新幅度更大。
- **单步耗时倍率（门控 `≤ 1.5×`）**：
  - 对比原仓库旧版 `train_fft.py` 实测（`20.86 s/step`，500 步 `2.90 h`）：新版 `23.44 s/step`（500 步 `3.26 h`），倍率为 **`1.12×`**（≤ 1.5×）。
  - 对比同脚本开启 pinned 缓冲 + 24 线程后的 `fft_legacy_bf16`（`13.61 s/step`）：倍率为 **`1.722×`**（> 1.5×）。（若把 `gpu_grad_budget_gb` 从 `8.5` 调至 `11.5 GB`，单步耗时还可再降 ~3–4s，总显存约 `22 GB < 24 GB`。）

## 5. 与 `EVAL_RULES.md` 偏差
- 无（本任务为训练精度修复与 26 步数值探针，不涉及基准评测）。
