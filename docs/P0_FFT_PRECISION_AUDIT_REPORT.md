# P0 审计报告：全部 7 个 FFT 类训练的权重精度与 BF16 零舍入统计

> 生成日期：2026-12-04 00:11:03 CST
> 数据真源：`results/rev1203_p0_fft_precision/p0_fft_precision_audit.json`
> 说明：纯事实核查，未对任何模型重训。

## 1. 总结事实

1. **全部 7 个 FFT 类训练（FFT、MoFO、LwF-KL FFT、Self-Replay FFT、EWC FFT、PD-GeoBA-Full、NS-FFT V1）均采用纯 BF16 权重（无 FP32 主权重）**，配合 **CPU 卸载的 FP32 AdamW 一/二阶矩（`m, v` 为 `torch.float32`）**，**均未使用 `torch.amp.autocast`**，**峰值学习率均为 `5e-5`**（warmup 25 步 + cosine decay 至 0，共 500 步，`wd=0.01`）。
2. **BF16 精度下限（底座 Qwen3-4B 固有数值分布）**：在底座模型 36 层 × 7 投影的 `3,633,315,840` 个 BF16 权重中，**`47.35%`** 的权重其 BF16 半步长（half-ULP）大于峰值学习率 `5e-5`（全部 4.02B 参数中为 **`47.24%`**）；在 warmup 第 1 步学习率 `2e-6` 下，**`95.63%`** 的权重半步长大于 `2e-6`。
3. **峰值学习率（`5e-5`）附近单步更新被舍入为 0 的比例**：
   - 真实训练日志（Step 26，`lr=5.00e-5`）：`FFT` 为 **`85.18%`**（Step 25–35 均值 `86.09%`；全 499 非零步均值 `93.21%`）；`MoFO`（仅在 top-15.05% 最大动量坐标内统计）为 **`73.77%`**（Step 25–35 均值 `75.25%`；全 499 步均值 `87.25%`）。
   - C2 单步探针（Batch 25，底座权重，`lr=5e-5`）：
     - `FFT` 作用域（4.02B）：**`52.35%`**
     - `LwF-KL FFT / Self-Replay FFT / EWC FFT` 作用域（36 层 7 投影，3.63B）：**`47.50%`**
     - `PD-GeoBA-Full` 作用域（26 外层 7 投影，2.62B）：**`47.79%`**
     - `MoFO` 作用域（top-K 605.6M）：**`46.44%`**
     - `NS-FFT V1`（双重 BF16 舍入）：投影前 AdamW 步骤为 **`48.28%`**，投影后写回 BF16 对非零投影更新 `dW_proj != 0` 的零舍入率为 **`49.77%`**（占 3.63B 可训参数的实际变化率为 `50.23%`），峰值学习率下实际 BF16 子空间泄漏均值仍为 **`0.1763`**（核心 B12–23 均值 `0.2074`，最大 `0.2435`，而 fp32 理想泄漏仅 `0.000039`）。

## 2. 全部 7 个 FFT 类训练的精度与超参核查表

| Run | 权重精度 / FP32 主权重 | 模型加载 dtype | 优化器状态 dtype | 使用 `autocast` | 峰值 LR | 峰值 LR (`5e-5`) 单步零舍入率 | 500 步终态仍等于 Base 的比例 | 训练脚本 |
|---|---|---|---|---|---:|---:|---:|---|
| `FFT` (`sw_fft`) | 纯 BF16（无） | `torch.bfloat16` | `torch.float32 (CPU m, v)` | 否 | `5e-05` | 85.18%（日志 S26） / 52.35%（单步探针） | 64.13%（改变 35.87%） | `/data0/users/lixiaoyang/reproductions/sw_fft8k_seed42/code/train_fft.py` |
| `MoFO` (`sw_mofo`) | 纯 BF16（无） | `torch.bfloat16` | `torch.float32 (CPU m, v)` | 否 | `5e-05` | 73.77%（日志 S26） / 46.44%（单步探针） | 69.46%（改变 30.54%） | `/data0/users/lixiaoyang/reproductions/qwen3_sw_sparse_8k_v1/code/train.py` |
| `LwF-KL FFT` (`clean_lwf_kl_fft`) | 纯 BF16（无） | `torch.bfloat16` | `torch.float32 (CPU m, v)` | 否 | `5e-05` | 47.50%（单步探针） | 62.30%（改变 37.70%） | `scripts/step10_train_clean_baselines.py (--mode direct --method lwf_en)` |
| `Self-Replay FFT` (`clean_self_replay_fft`) | 纯 BF16（无） | `torch.bfloat16` | `torch.float32 (CPU m, v)` | 否 | `5e-05` | 47.50%（单步探针） | 62.01%（改变 37.99%） | `scripts/step10_train_clean_baselines.py (--mode direct --method self_replay)` |
| `EWC FFT` (`clean_ewc_fft`) | 纯 BF16（无） | `torch.bfloat16` | `torch.float32 (CPU m, v)` | 否 | `5e-05` | 47.50%（单步探针） | 62.97%（改变 37.03%） | `scripts/step10_train_clean_baselines.py (--mode direct --method ewc)` |
| `PD-GeoBA-Full` (`pd_geoba_full`) | 纯 BF16（无） | `torch.bfloat16` | `torch.float32 (CPU m, v)` | 否 | `5e-05` | 47.79%（单步探针） | 63.85%（改变 36.15%） | `scripts/step2v1_train_geoba.py (--mode direct)` |
| `NS-FFT V1` (`s9_ns_o32_whitened_fft`) | 纯 BF16（无，且每步两次舍入） | `torch.bfloat16` | `torch.float32 (CPU m, v)` | 否 | `5e-05` | 投影前 48.28% / 投影后 49.77%（双舍入） | 62.95%（改变 37.05%） | `scripts/step9c_train_nullspace.py (--mode direct --ns-mode o32_whitened)` |

## 3. 峰值学习率 (`5e-5`) vs Warmup 第 1 步 (`2e-6`, C2 条件) 对比

| 作用域 | `lr = 5e-5`（峰值）单步零舍入率 | `lr = 2e-6`（Warmup S1 / C2）单步零舍入率 | 底座 BF16 half-ULP > LR 比例 |
|---|---:|---:|---:|
| 全参数 4.02B (`FFT`) | 52.35% | 96.55% | 47.24% (`5e-5`) |
| 36 层 7 投影 3.63B (`Step10 FFT`) | 47.50% | 96.29% | 47.35% (`5e-5`) / 95.63% (`2e-6`) |
| 26 外层 7 投影 2.62B (`PD-GeoBA-Full`) | 47.79% | 96.27% | — |
| `MoFO` Top-K (605.6M) | 46.44% | 96.21% | — |
| `NS-FFT V1` 投影后 (`dW_proj != 0`) | 49.77%（泄漏 `0.1763`） | 96.54%（泄漏 `0.1952`） | — |

## 4. 关键实现细节说明

- **为什么 7 个 FFT 类训练全都是纯 BF16 权重**：全部 7 个脚本都承袭了最早 `train.py` / `train_fft.py` 为在单张 24GB 显卡上训练 Qwen3-4B 所写的手动分块 CPU-offload AdamW（`states[k] = [torch.zeros(..., fp32), torch.zeros(..., fp32)]` 放在 CPU，但模型参数 `w` 留在 GPU 上以 `bfloat16` 原地覆盖 `w[sl].copy_(after.bfloat16())`，未保留 CPU FP32 主权重副本）。
- **单步探针 (`47.50%`) vs 真实日志 Step 26 (`85.18%`) 差异的数值原因**：单步探针处于 `step=1`，此时偏置校正后的 AdamW 步长幅值 $|\hat{m}/\sqrt{\hat{v}}| \equiv 1$，更新幅值接近满额 `5e-5`，因此零舍入率（`47.50%`）几乎恰好等于底座权重中 `half-ULP > 5e-5` 的比例（`47.35%`）。在真实训练第 26 步，经过 25 步随机小批量累积后，多数坐标的 $|\hat{m}/\sqrt{\hat{v}}| < 1$（实际步幅小于 `5e-5`），因此真实 `FFT` 第 26 步零舍入率进一步升高至 **`85.18%`**（`MoFO` top-15% 坐标内为 **`73.77%`**）；500 步终态在各自可训参数池内仍有 **`62.01%`–`69.46%`** 的参数与底座逐位一致。
- **与 LoRA 路径的对比**：所有 LoRA 训练（`LoRA-All36`、`PD-GeoBA-LoRA`、`Step 10 LoRA`、`NS-LoRA V1`）均使用 `peft==0.18.1` + `torch.optim.AdamW`，其 `lora_A` 与 `lora_B` 参数均为 **`torch.float32`**（已在 C2 中验证），不存在 BF16 权重舍入截断问题。
- **与 `EVAL_RULES.md` 偏差**：本任务为纯代码与数值精度核查，不涉及任何基准评测，无偏差。
