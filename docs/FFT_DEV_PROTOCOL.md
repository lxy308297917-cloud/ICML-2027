# FFT 学习率与 Checkpoint 探索验证集协议（`FFT_DEV_PROTOCOL.md`）

> 版本：v1（2026-12-04） | 分支：`rev1204/fft-lr-sweep`
> 用途：在启动 `lr ∈ {5e-6, 1e-5, 2e-5}`（及后续补存 `5e-5`）全参训练之前，**预先锁定**验证集来源、零泄漏核验、评测协议与超参选择规则。

---

## 1. 训练配置与 Checkpoint 保存网格

- **基座与精度**：`Qwen3-4B`，全参 `4,022,468,096` 参数，统一使用公共模块 `scripts/fp32_master_adamw.py`（CPU FP32 主权重 + FP32 梯度累积 + `lm_head(z).float()`）。
- **固定超参（与 `sw_fft_fp32m` 完全相同）**：`warmup_steps = 25`，`total_steps = 500`，cosine 衰减，`batch_size = 16`，`weight_decay = 0.01`，`betas = (0.9, 0.999)`，`eps = 1e-8`，`max_grad_norm = 1.0`，`seed = 42`，数据顺序 `order.json[:8000]`。
- **唯一自变量**：峰值学习率 `lr ∈ {5e-6, 1e-5, 2e-5}`（先跑三档），`lr = 5e-5` 补存相同 5 个 checkpoint 排在三档之后。
- **Checkpoint 网格**：每个 `lr` 在第 **`100, 200, 300, 400, 500`** 步各保存一次完整 BF16 权重 checkpoint（共 `4 × 5 = 20` 个 checkpoint），保存于 `/data1/lixiaoyang/checkpoints/rev1204_fft_lr_sweep/sw_fft_lr<tag>/step_<S>`。

---

## 2. 验证集构成与零测试集泄漏核验

所有验证集在开跑前已全部落盘于 `/data1/lixiaoyang/datasets/rev1204_fft_dev/`，并与全部正式测试集完成逐条精确去重检查：

### 2.1 目标语言（Swahili）验证集（用于唯一选择）

1. **SIB-200 SW `dev` 划分（主选择指标）**：
   - 来源：HuggingFace `Davlan/sib200` → `data/swh_Latn/dev.tsv`
   - 本地路径：`/data1/lixiaoyang/datasets/rev1204_fft_dev/sib200/data/swh_Latn/dev.tsv`
   - 样本量：**`99` 条**（7 类主题：`science/technology`, `travel`, `politics`, `sports`, `health`, `entertainment`, `geography`）
   - 泄漏核验：与 SIB-200 SW 正式测试集（`sw.jsonl`，204 条）文本重叠 **`0` 条**；与 Bactrian-X SW 训练集无重叠。
   - 评测协议：严格遵循 `EVAL_RULES.md` V2 字母协议（与 `configs/eval_protocol_v2.yaml` 中 `sib` 完全相同的纯文本模板、A–G 单 token 对数概率、`max_length = 8192`、`clip = 0`、`bs = 1`、`bf16`、`seed = 42`）。

2. **Bactrian-X SW 留出 `order[7800:8000]` SFT Loss（并列裁决指标）**：
   - 来源：`/data0/users/lixiaoyang/reproductions/s3_functional_space_20261116/inputs/sft8k-v1/sw_train_tokenized/train` 按 `order.json[7800:8000]` 切片。
   - 样本量：**`200` 条**。
   - 计算方式：按 token 加权平均交叉熵损失（`lm_head(z).float()`，与训练 CE 口径一致，仅统计 `labels != -100` 的回复 token），`model.eval()`、`@torch.no_grad()`。
   - **透明度说明**：因完整 500 步训练遍历 `order[0:8000]`，该 200 条切片对 `step ∈ {100, 200, 300, 400}` 属于 **100% 严格未见样本**（训练集分别仅用到 `order[0:1600/3200/4800/6400]`）；仅在 `step = 500` 的最后 12.5 步（step 488–500）被训练集遍历。若 `step = 500` 与更早步数在 `SIB-dev` 上出现并列，报告中将显式标明这一重叠事实。

### 2.2 英语验证集（仅用于 dev 监控记录，**绝不参与 `(lr, step)` 选择**）

3. **GSM8K `train` 随机 200 题（`seed = 42`）**：
   - 来源：`/data1/lixiaoyang/datasets/benchmarks-20261031/gsm8k/.../main/train-00000-of-00001.parquet`（7,473 条）按 `random.Random(42).sample(..., 200)` 抽取并固化。
   - 本地路径：`/data1/lixiaoyang/datasets/rev1204_fft_dev/gsm8k_train_dev200_seed42.jsonl`
   - 泄漏核验：与 GSM8K 正式测试集（1,319 条）题目文本重叠 **`0` 条**。
   - 评测协议：与 `sft_v1_gsm8k` 同口径贪心生成（`enable_thinking=False`，`temperature=0.0`，`flexible-extract` 精确匹配）。

4. **MBPP（非 MBPP+ 测试部分）随机 100 题（`seed = 42`）**：
   - 来源：HuggingFace `google-research-datasets/mbpp` (`full`) 的 `train + validation + prompt` 划分，剔除全部 378 个 `MbppPlus-v0.2.0` `task_id` 后剩余 **320 条候选**，按 `random.Random(42).sample(..., 100)` 抽取并固化。
   - 本地路径：`/data1/lixiaoyang/datasets/rev1204_fft_dev/mbpp_nonplus_dev100_seed42.jsonl`
   - 泄漏核验：与 MBPP+（378 题）及 MBPP test（500 题）重叠 **`0` 条**，与 HumanEval+（164 题）重叠 **`0` 条**。
   - 评测协议：贪心生成（`enable_thinking=False`，`temperature=0.0`），隔离沙箱执行 `test_setup_code + test_list` 断言计算 pass@1。

---

## 3. `(lr, step)` 唯一选择规则（事前锁定）

1. **只看目标语言验证集**：按 **SIB-200 SW `dev`（99 题）准确率**从高到低排序，取最高者作为选定 `(lr, step)`；
2. **并列裁决**：若多个 `(lr, step)` 的 SIB-200 SW `dev` 准确率完全相同（即答对题数相同），则取 **Bactrian-X SW `order[7800:8000]` SFT Loss 最低者**；
3. **严格隔离**：选择过程**完全不参考英语验证集（GSM8K-dev / MBPP-dev）**，也**完全不参考任何正式测试集（Belebele / G-MMLU / SIB-test / XNLI / TyDiQA / GSM8K-test / IFEval / HumanEval+）**。

---

## 4. 完整测试集评测范围（仅用于附录曲线，绝不用于选择）

对全部 `(lr, step)` checkpoint 额外跑完：
- V2 全套选择题（Belebele 900、G-MMLU 14,042、SIB-test 204、XNLI 5,010×3 循环均值，全部 `clip = 0`）；
- 锁定生成评测（TyDiQA-GoldP SW、GSM8K test、IFEval、HumanEval+ → EN3）；
- 输出完整 `(lr, step)` dev + test 对照表及附录“目标语言提升 vs EN3”轨迹曲线。
