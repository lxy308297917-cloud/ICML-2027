# LwF-KL 全词表 `log_softmax` 修复说明（`rev1204/lwf-kl-fullvocab-fix`）

- 修改文件：`scripts/step10_train_clean_baselines.py`（`precompute_symmetric_lwf_cache`、`compute_and_backward_symmetric_lwf_en`、`compute_and_backward_sw_only_lwf_lora`）
- 状态：**仅完成代码修复与 CPU 单测验证，尚未启动任何 LwF 训练**（`λ` 暂保持默认 `0.05`，待作者审阅 `docs/SELF_REPLAY_DATA_AUDIT.md` 后决定是否调整数据与 `λ` 再启动）。

## 1. 做法说明

1. **教师分布 $p_t$（top-128 之外按 0 处理）**：
   - 在 `precompute_symmetric_lwf_cache` 中，对冻结教师的 temperature-scaled logits 仅保留 `top-128` token 索引，在 `top-128` 支撑集上做 `softmax` 归一化（$\sum_{j \in \text{top-}128} p_t(j)=1$，其余 $151{,}808$ 个词表位置概率严格为 $0$）。
   - 同时记录并打印教师原始全词表在 `top-128` 内的概率质量覆盖率（`Teacher raw full-vocab top-128 mass coverage`），兼顾低内存缓存（约 `18 MB`，而非全词表 `15.3 GB`）与合法概率分布（保证 Gibbs 不等式 $\mathrm{KL}(p_t \| p_s^{\text{full}}) \ge 0$ 严格成立）。
2. **学生分布 $\log p_s^{\text{full}}$（全词表 `log_softmax`）**：
   - 修复前：`s_top = torch.gather(logits_full, -1, top_idx)` 后仅在 `top-128` 内做 `F.log_softmax(s_top, dim=-1)`，对 `top-128` 之外全部 $151{,}808$ 个 token 梯度恒为 `0`。
   - 修复后：直接在全词表 $V=151{,}936$ 上计算 `log_p_s_full = F.log_softmax(logits_full, dim=-1)`，再按 `top_idx` gather 对应项计算
     $$\mathrm{KL}(p_t \| p_s^{\text{full}}) = T^2 \sum_{j \in \text{top-}128} p_t(j)\big(\log p_t(j) - \log p_s^{\text{full}}(j)\big).$$
   - 由于 `log_p_s_full` 的分母包含全词表 $\log\sum_{v=1}^{V} e^{z_v/T}$，任何泄漏到教师 `top-128` 之外的概率质量都会拉低 $\log p_s^{\text{full}}(j)$ 并产生直接反向梯度惩罚。
3. **超参保持**：`--lwf-weight` 默认值仍为 `0.05`（未改动）。

## 2. CPU 数值单测（`scripts/test_lwf_fullvocab_kl.py`）

- 构造教师 top-128 之外 logit 偏移 `+4.0` 的泄漏场景（`B=16, V=4096, K=128, T=1.5`），实测输出：
  - `kl_fixed = 13.577430` vs 稠密全词表参考 `kl_dense = 13.577430`（绝对误差 `0.00e+00`）
  - 旧截断公式：`kl_old = 0.000000`，top-K 之外 token 梯度 L1 范数 `0.0000`（完全盲区）
  - 修复后公式：top-K 之外 token 梯度 L1 范数 `2.2446`（直接惩罚概率外泄）
