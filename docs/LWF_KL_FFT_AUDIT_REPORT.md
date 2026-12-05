# LwF-KL FFT（`clean_lwf_kl_fft_fp32m`）专项排查报告（仅查不跑）

- 日期：2026-12-04 15:16:57 CST | 数据真源：`results/rev1204_lwf_audit/lwf_kl_fft_audit.json`
- 排查对象：`clean_lwf_kl_fft_fp32m`（EN3=`53.21`，GSM8K=`63.91` / IFEval=`40.85` / HE+=`54.88`）对照旧版 `clean_lwf_kl_fft`（EN3=`71.62`）与新版 `sw_fft_fp32m`（EN3=`58.05`，GSM8K=`63.91`）。

## (a) 教师独立性与张量 `data_ptr` 核查
- **实现机制**：`scripts/step10_train_clean_baselines.py`（L128–153, L365–371）在 `method=lwf_en` 下**不加载第二个实时教师模型**，而是在第 1 步训练开始前、底座 `Qwen3-4B` 尚未发生任何权重改动时，于 `model.eval()` + `@torch.no_grad()` 下一次性预计算 788 条英文样本的 top-128 教师分布缓存 `lwf_refs`（新分配 CPU 张量：`top_idx: int32`、`p_t: float16`）。
- **参数张量共享检查**：学生模型与预计算教师概率缓存为完全独立的内存分配（`shared_data_ptr = False`），且整个 500 步训练中 `lwf_refs` 为只读（无任何原地写入，教师分布严格固定为冻结底座）。
- **关键数学特征（排查发现的结构性缺陷）**：在 L185–189 中，学生分布 `log_p_s = F.log_softmax(s_top, dim=-1)` **只在被 gather 出的 128 个英文 top-k 词元内部重新归一化，而非在全 151,936 词表上做 `log_softmax`**。这意味着一旦模型把概率质量泄漏到 top-128 之外的词元（例如斯瓦希里语词元、格式破坏词元），只要 top-128 内部的相对排序比例不变，截断 KL 就完全看不见外部质量泄漏！

## (b) 蒸馏英文 Batch 读取与超参一致性核查
- **英文数据源**：`/data1/lixiaoyang/checkpoints/icml27_step10_cache/qwen3_4b_self_replay_800.jsonl`（原始 `800` 行，经长度过滤保留 `788` 条有效样本），训练日志第 1–3 行确认实际加载并完成了 788 条预计算：`[Step10] Loaded 788 On-Policy Self-Replay EN rows ...` / `[Step10] Precomputed symmetric LwF cache in ...s`。
- **训练循环实际读取**：L485–491 每步读取 `en_batch = 4` 条英文样本与对应 `lwf_refs` 执行前向/反向；第 1 步至第 500 步 `train_trace.jsonl` 的 `aux`（KL）全程非零且单调演进，确认英文 batch 被实际读取并参与反传。
- **新旧超参逐项比对（`run_config.json`）**：

| 超参项 | 旧版 `clean_lwf_kl_fft` | 新版 `clean_lwf_kl_fft_fp32m` | 是否一致 |
|---|---:|---:|---|
| `method` | `lwf_en` | `lwf_en` | YES |
| `mode` | `direct` | `direct` | YES |
| `en_n` | `788` | `788` | YES |
| `en_batch` | `4` | `4` | YES |
| `lwf_weight` | `0.05` | `0.05` | YES |
| `lwf_temp` | `1.5` | `1.5` | YES |
| `trainable_params` | `3633315840` | `3633315840` | YES |
| `lr` | `5e-05` | `5e-05` | YES |
| `seed` | `42` | `42` | YES |
| `total_steps` | `500` | `500` | YES |

## (c) 训练日志逐步曲线对比（CE `loss` / KL `aux` / `grad_norm`）

- **全局统计**：旧版 KL 均值 **`0.36933`**（峰值 `1.46898` @ step 303，末 50 步均值 `0.28735`，乘以 `λ=0.05` 后仅 **`0.01437`**）；
  新版 KL 均值 **`0.70672`**（峰值 `1.92715` @ step 200，末 50 步均值 **`0.33330`**，是旧版的 **1.16×**；但乘以 `λ=0.05` 后仍仅 **`0.01667`**，而同期 SW CE loss 为 **`1.1977`**——加权 KL 仅占主损失的 **1.39%**！）。

| Step | 旧 LwF `CE / KL / gnorm` | 新 LwF `_fp32m` `CE / KL / gnorm` | 新 FFT `_fp32m` `CE / gnorm` |
|---:|---|---|---|
| 1 | `3.4103 / 0.00001 / 57.000` | `3.4103 / 0.00001 / 56.944` | `3.4103 / 58.578` |
| 2 | `2.8301 / 0.00134 / 53.750` | `2.8295 / 0.00121 / 53.688` | `2.8307 / 54.876` |
| 5 | `2.2031 / 0.06655 / 10.875` | `2.1223 / 0.17221 / 8.600` | `2.1212 / 8.958` |
| 10 | `1.9751 / 0.26128 / 6.688` | `2.1344 / 0.87887 / 9.851` | `2.0454 / 6.913` |
| 20 | `2.0019 / 0.18637 / 5.188` | `2.0682 / 0.45014 / 4.096` | `2.0520 / 4.932` |
| 25 | `1.8340 / 0.17514 / 4.688` | `1.8938 / 0.36916 / 4.038` | `1.8705 / 4.862` |
| 50 | `1.6454 / 0.37533 / 4.531` | `1.6448 / 0.72834 / 3.299` | `1.6299 / 3.372` |
| 100 | `1.7284 / 0.30490 / 3.547` | `1.7340 / 0.87439 / 2.722` | `1.7020 / 2.940` |
| 150 | `1.4474 / 0.42514 / 3.359` | `1.4620 / 1.04453 / 2.468` | `1.4814 / 2.709` |
| 200 | `1.4651 / 1.13496 / 4.312` | `1.4320 / 1.92715 / 2.807` | `1.4018 / 2.505` |
| 250 | `1.6210 / 0.70490 / 3.734` | `1.5504 / 1.20233 / 2.869` | `1.5626 / 3.204` |
| 300 | `1.4800 / 0.51074 / 3.688` | `1.4310 / 0.52895 / 2.558` | `1.3970 / 2.631` |
| 350 | `1.3947 / 0.39188 / 3.781` | `1.2311 / 0.80129 / 2.387` | `1.2200 / 2.555` |
| 400 | `1.5307 / 0.16667 / 3.078` | `1.3711 / 0.41838 / 2.119` | `1.3766 / 2.276` |
| 450 | `1.2126 / 0.22495 / 2.844` | `1.0517 / 0.19805 / 1.900` | `1.0329 / 1.967` |
| 500 | `1.5137 / 0.88632 / 3.438` | `1.3081 / 0.53565 / 2.147` | `1.3072 / 2.280` |

## (d) 与 `sw_fft_fp32m` 的 GSM8K 逐题预测比对 & Checkpoint 路径与 SHA256 核查
- **评测实际加载的 Checkpoint 路径（来自 `results_*.json`）**：
  - `sw_fft_fp32m`：`{'pretrained': '/data1/lixiaoyang/checkpoints/rev1204_r1_fp32m/sw_fft_fp32m', 'tokenizer': '/data0/users/lixiaoyang/models/Qwen3-4B', 'dtype': 'bfloat16', 'max_model_len': 8192, 'gpu_memory_utilization': 0.82, 'max_num_seqs': 32, 'max_num_batched_tokens': 8192, 'enable_prefix_caching': True, 'seed': 42, 'enforce_eager': True, 'enable_thinking': False}`
  - `clean_lwf_kl_fft_fp32m`：`{'pretrained': '/data1/lixiaoyang/checkpoints/rev1204_r1_fp32m/clean_lwf_kl_fft_fp32m', 'tokenizer': '/data0/users/lixiaoyang/models/Qwen3-4B', 'dtype': 'bfloat16', 'max_model_len': 8192, 'gpu_memory_utilization': 0.82, 'max_num_seqs': 32, 'max_num_batched_tokens': 8192, 'enable_prefix_caching': True, 'seed': 42, 'enforce_eager': True, 'enable_thinking': False}`
- **权重文件 SHA256 校验（完全不同，无加载错模型）**：
  - `sw_fft_fp32m`：`{'model-00001-of-00002.safetensors': '6fd22d4e431ebbf1', 'model-00002-of-00002.safetensors': 'c75e49a986339d84'}`
  - `clean_lwf_kl_fft_fp32m`：`{'model-00001-of-00002.safetensors': '397dd1774575e644', 'model-00002-of-00002.safetensors': '22e64d371d4f089f'}`
  - 旧 `clean_lwf_kl_fft`：`{'model-00001-of-00002.safetensors': 'dcf2aec3c1d73ca3', 'model-00002-of-00002.safetensors': '5ae1c2f3b086350c'}`
  - 两者权重是否相同：**`False`**
- **GSM8K 1,319 题逐题比对（两者巧合同为 `843/1319 = 63.91%`，但并非同一批预测！）**：
  - 逐题输出文本完全一致：**`0/1319`（`0.0%`）**
  - 抽取答案完全一致：**`622/1319`（`47.16%`）**
  - 2×2 正确性列联表：双对 **`660`**、仅 FFT 对 **`183`**、仅 LwF 对 **`183`**、双错 **`293`**（`strict-match` 亦不同：FFT `52.92%` vs LwF `29.34%`）。
  - IFEval 541 题逐题完全一致：**`13/541`**。
- **IFEval 暴跌（`69.69 → 40.85`）的响应形态检查**：
  - 英文输出中出现斯瓦希里语词泄漏比例：IFEval 上 `sw_fft_fp32m` = `56/541` (`10.35%`)，`clean_lwf_kl_fft_fp32m` = `13/541` (`2.4%`)；GSM8K 上 `sw_fft_fp32m` = `0.0%`，`clean_lwf_kl_fft_fp32m` = `0.0%`。

## (e) 新旧脚本中 LwF 相关代码 Diff（`git diff origin/main -- scripts/step10_train_clean_baselines.py`）
- **LwF 相关代码（L127–252 缓存预计算、前向/反向 KL 计算，以及 L485–496 训练循环调用）修改行数：`0 行`（完全一致，一字未改）**。
- 本次 R0 仅替换了 `mode=direct` 下的优化器循环为公共 `FP32MasterCPUAdamW`（+ `accumulate_ewc_grad_fft` 改用 FP32 主权重与梯度缓冲 + `torch.set_num_threads(4->16)`）。完整 diff 保存在 JSON 字段 `e_git_diff_full`。

## 结论与归因分析（【需作者确认后再决定是否修复/重跑】）
1. **已排除的假设**：不是加载错 checkpoint（SHA256 完全不同，GSM8K 逐题完全相同文本为 `0/1319 (0.0%)`，2×2 列联表双对 `660` / 仅 FFT 对 `183` / 仅 LwF 对 `183` / 双错 `293`，`strict-match` 亦差 23.58 pp：`52.92%` vs `29.34%`，同为 `843/1319 = 63.91%` 属巧合）；不是教师与学生共享权重（教师为训练前冻结底座预计算 CPU 缓存，`shared_data_ptr=False`）；不是英文 batch 未读取或超参改动（788 条英文均已读取，超参逐项一致，LwF 相关代码 0 行改动）。
2. **真实原因（三重实证机制叠加）**：
   - **主因 1（`lr=5e-5` 过强 + `lwf_weight=0.05` 过弱）**：旧版纯 BF16 有 `62.30%` 参数被舍入冻结、模型漂移被意外压制；修复为真实 FP32 主权重后，`93.96%` 参数在 `lr=5e-5` 下大幅移动（`rel_dW=2.8949%`），新版 KL 均值飙升至旧版的 **`1.91×`**（`0.7067` vs `0.3693`，峰值 `1.9272` @ step 200），但乘以 `λ=0.05` 后末 50 步加权 KL 仅 **`0.01667`**（仅占主 CE 损失 `1.1977` 的 **`1.39%`**），完全拉不住全参漂移。
   - **主因 2（Top-128 截断重归一化 KL 存在支持集盲区）**：`log_p_s = F.log_softmax(s_top, dim=-1)` 仅在教师 top-128 词元内部归一化，**无法惩罚学生把概率质量泄漏到 top-128 之外的词元**（标准做法应在全词表 logits 上做 `log_softmax` 再 gather top-128，或加 `other` 残余桶）。
   - **主因 3（蒸馏分布拉偏为冗长对话体，反而压垮严格格式指标）**：对比 `sw_fft_fp32m`，`clean_lwf_kl_fft_fp32m` 确实把 IFEval 中的斯瓦希里语词泄漏压低了（`10.35% → 2.40%`），但 788 条通用英文自生成轨迹在 `lr=5e-5` 下把输出风格拉向冗长对话体（GSM8K 平均输出长度翻倍：`275.5 → 538.0` 字符），导致严格格式匹配崩盘（GSM8K `strict-match` `52.92% → 29.34%`，IFEval `52.31% → 40.85%`）。
   - （注：按要求本次仅排查汇报，**未做任何代码修改或重跑**，修复与重跑等作者确认。）
