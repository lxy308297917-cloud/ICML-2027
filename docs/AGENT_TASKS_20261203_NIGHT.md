# 给执行 agent 的任务（2026-12-03 夜）

> 开始前：`git pull` 最新 `main`，先读 `docs/00_START_HERE.md`，再读 `docs/PAPER_NARRATIVE_CH1-4_20261203.md` 与 `docs/DECISION_LOG.md`。
> 评测一律遵守 `EVAL_RULES.md`（V2）。文档之间如有矛盾，以 `EVAL_RULES.md` 为准，并在报告中指出。

## 0. 总规则

1. **当前正在跑的任务不要中断**：第 1 档 Shard 0/2（GPU 1）、Shard 1/2（GPU 3）、19 语言全量诊断（GPU 2）继续跑完。GPU 0 常被他人占用，不要抢。
2. **每个任务单独一个分支**，从最新 `main` 拉出，命名见各任务。推送后给出 PR 创建链接，**不要合并，不要直接提交到 `main`**。本地的 `rev1203/T0.1b` 推送前先 rebase 到最新 `main`。
3. **不要修改已有训练脚本**（尤其 `scripts/step9c_train_nullspace.py`），需要时新写脚本并 import 其中函数。
4. 结果 JSON 按 `EVAL_RULES.md` 写全元数据（`protocol_version`、`config_sha256`、`n_samples`、`n_clipped` 等）。
5. **报告只给数字和事实**：不要使用“碾压”“#1!”“全网最高”之类的措辞；没有达到预期的结果照实写。每个报告包含：做了什么、完整配置、结果表、与 `EVAL_RULES.md` 的任何偏差、文件路径、PR 链接。
6. **本轮做完 MA 后停下**，等作者决定。M1–M3、SDFT、sign(G) 检验本轮都不做。

## 1. 执行顺序

| 顺序 | 任务 | 资源 | 分支 |
|---|---|---|---|
| 1 | E2 句长检验 + 加权表重算 | CPU | `rev1203/E2-length-weighting` |
| 2 | E1 MEXA / NeuronXA 复现 + 简单对照指标 + 统一数字表 | 前向 + CPU | `rev1203/E1-mexa-neuronxa` |
| 3 | C1、C2 零空间 V1 审计 | 前向 + 一步训练 | `rev1203/C1C2-ns-audit` |
| 4 | E3 17 模型 V2 重算（第 1 档重测完成后） | CPU + 少量补评 | `rev1203/E3-postsft-o32-v2` |
| 5 | E4 中层 / 外层回滚 | 只改权重 + 评测 | `rev1203/E4-rollback-v2` |
| 6 | MA 只对齐小试跑（有空卡即可开始，可与 E4 并行；E4 优先） | 3 次 LoRA 训练 + 评测 | `rev1203/MA-align-pilot` |

## 2. E1–E4（原任务，加了几项便宜的补充）

### E1：复现 MEXA 与 NeuronXA
- 在与 O32 相同的 19 种语言、相同 FLORES 平行句上，复现 MEXA 与 NeuronXA：(a) 语言层面与 Belebele / G-MMLU / SIB 的相关；(b) 逐层曲线。原版与去均值版都做。NeuronXA 的定义请对照原论文实现，并在报告中写出公式和出处。
- **补充 1：两个简单对照指标**，与其他指标并列放进相关表：
  - 分词膨胀率（fertility）本身；
  - 底座模型在目标语言 FLORES 文本上的平均每 token 对数概率（以及每字符对数概率，避免分词差异的影响）。
- **补充 2：统计量**：每个指标 × 每个基准都报告 N、Pearson r 及 95% 置信区间（Fisher z）、Spearman ρ、控制 fertility 的偏相关、与 O32 比较的 Steiger p 值。
- **补充 3：统一数字表**：生成 `results/paper_numbers_v2/ch3_metric_correlations.csv`（及同名 .md），包含第 3 章所有会用到的相关系数（原始余弦、去均值余弦、CKA、O32 平行 / 非平行、MEXA、NeuronXA、两个简单对照），全部来自 V2 全量结果。论文以后只从这张表取数。请在报告中说明以下已有数字各来自哪次运行、哪一个是 V2 全量的最终值：
  - 原始余弦相关：0.412 / 0.444（Belebele / G-MMLU）与 0.386（三基准平均）、0.427（T0.1）；
  - O32 vs 去均值余弦的 Steiger p：9e-6 与 5e-6。
- **补充 4**：4 个模型（Base、FFT、LoRA-All36、PD-GeoBA-LoRA）的 Belebele-SW，按 `EVAL_RULES.md` 报告 shift=0 的准确率（此前决策记录中写的是 4 次轮换平均，需要更正）。

### E2：句长检验 + 加权表重算
- 原始余弦峰值 vs 各语言分词膨胀率 / 平均句长：跨语言层面（19 种语言）和句内层面（同一语言内不同长度的句子）两个层面。
- 加权方式对比表（O1、CKA、√CKA、对数加权、O_k）用 V2 能力分数重算。

### E3：17 个微调模型的“微调后重合度 vs 目标语言提升”按 V2 重算
- 目标语言分全部改用 V2 结果；报告 O32、原始余弦、CKA、去均值余弦的相关与置信区间（17 个模型上做 bootstrap）。
- **补充：控制改动幅度**。对每个模型计算相对权重改动 ‖θ_ft − θ_base‖ / ‖θ_base‖（全部层、核心 B12–23、外层分别算；LoRA 模型先合并再算）。报告：
  - 目标语言提升与改动幅度本身的相关；
  - 控制改动幅度后，微调后 O32 与目标语言提升的偏相关。
  目的：排除“改得多，所以重合度和分数一起涨”的解释。

### E4：回滚后的目标语言评测
- 对 FFT、LoRA-All36、MoFO 三个 checkpoint，分别做：(a) 原样；(b) 中层回滚（核心 B12–23 恢复为底座权重）；(c) 外层回滚（B0–11 与 B24–35 恢复为底座权重）。
- 评测：V2 的 Belebele-SW（shift=0）、SIB-SW、G-MMLU-SW（全量），以及 EN3（GSM8K、IFEval、HumanEval+）。
- 结果表需列出每个 checkpoint 相对底座的 Δ，以及回滚后保留了多少比例的目标语言提升。

## 3. C1、C2：零空间 V1 审计（新增，便宜）

背景：`step9c_train_nullspace.py` 在 AdamW 更新之后对权重改动做投影，实现方式正确。需要检验它为什么没有超过 LwF。

### C1：斯瓦希里语梯度被投影删掉的比例
- 使用 NS-LoRA V1 / NS-FFT V1 实际训练时的投影基（`qwen3_4b_en_subspaces.pt`）和每层的 k_l（从这两个 run 的 `run_config.json` 里的 `ns_meta.per_layer` 读取）。
- 对每层、每个输入组（qkv_in、o_in、mlp_in、down_in），计算以下输入落在被保护子空间里的能量比例 ‖X V_k‖²_F / ‖X‖²_F（**不去均值**，与投影器一致）：
  - SW 训练数据（与训练相同顺序的前 128 条，全部 token）；
  - 英语锚点 128 条（`space_v3/rows.jsonl`，作为对照，应当很高）；
  - GSM8K、IFEval、HumanEval+ 的提示各 128 条（检查代码类输入是否被保护覆盖）。
- 另选 3 个代表层（前段、核心、后段各 1 个），计算 SW 实际梯度中被投影删掉的比例 ‖G V‖²_F / ‖G‖²_F。
- 输出逐层曲线图和表格。判定：若核心层 SW 比例普遍 > 90%，说明投影 ≈ 冻结。

### C2：NS-FFT 路径的 bf16 精度泄漏
- 从底座出发，按 NS-FFT V1 的配置跑 1–3 步（新脚本，复用 step9c 的函数）。对每个被投影的矩阵报告：
  - 理想泄漏：fp32 下投影后的 dW 在保护子空间内的比例 ‖dW_proj V‖_F / ‖dW_proj‖_F（应约为 0）；
  - 实际泄漏：写回 bf16 后，实际权重改动 ΔW_applied = W_after − W_before（转 fp32 计算）在保护子空间内的比例 ‖ΔW_applied V‖_F / ‖ΔW_applied‖_F；
  - 被 bf16 舍掉的更新比例：dW_proj ≠ 0 但 ΔW_applied = 0 的元素比例。
- 同时报告 NS-LoRA V1 中 LoRA-A 参数的实际 dtype 和 PEFT 版本。

### 另外确认
- `space_v3/rows.jsonl` 这 128 条英语样本的来源、capability 标签分布、是否包含代码类样本。

## 4. MA：只对齐小试跑（新增，最重要的新实验）

**目的**：检验“拉高斯瓦希里语与英语的重合度，是否会提升斯瓦希里语能力，以及是否会加重英语遗忘”。这是方法设计的第一步，本轮只做这一项训练实验。

**训练设置**（3 次）：
- 与 LoRA-All36 相同：Qwen3-4B，LoRA r=64、alpha=128、全 36 层 7 个投影，lr 1e-4，bs=16，seed 42，Bactrian-X SW 8k 同一样本顺序；**统一训练 200 步**。
- M0：λ=0（普通 LoRA 200 步，作基准）；MA-0.1：λ=0.1；MA-1：λ=1。
- 总损失 = SFT 交叉熵 + λ · L_align。

**对齐损失 L_align 的定义**：
- 作用位置：核心入口，即第 11 层的输出（`hidden_states[12]`，进入第 12 层的残差流）。核心区间沿用 B12–23；如果 V2 诊断的 O32 曲线显示的高重合区间明显不同，请在报告里说明，但本轮仍用 B12。
- 英语基 V_E（固定，训练前离线算好）：底座模型在 FLORES 英语 dev 全部句子上、该位置的 token 级表示（去掉每句第一个 token 和所有特殊 token），减去其均值后做 PCA，取前 32 个主方向。
- 训练时：取当前 batch 斯瓦希里语样本在同一位置的 token 级表示 Y（同样去掉第一个 token 和特殊 token，只用 attention mask 内的 token），减去 batch 内均值得到 Y_c，计算
  E_32 = ‖Y_c V_E‖²_F / ‖Y_c‖²_F，L_align = 1 − E_32。
- 说明：减均值是为了不让 sink / 均值方向主导（第 3 章的结论），请不要省略。
- 每步记录 CE、L_align、E_32。

**评测**（每个模型）：
- V2：Belebele-SW（900 题，shift=0）、SIB-SW、G-MMLU-SW（全量）。XNLI 本轮不测，在报告中注明。
- EN3：GSM8K、IFEval、HumanEval+（按 `EVAL_RULES.md` 的生成题协议）。
- 表示：微调后 SW 表示 vs 底座英语表示的逐层 O32 曲线（用与论文相同的 O32 计算方式，即 `scripts/step8_gradient_interference_probe.py` 中的 `compute_ov32_curve`），以及 B12 处的值。
- **输出语言检查**：在 200 条留出的 SW 指令上贪心生成，报告回答为斯瓦希里语的比例（有 fastText lid.176 就用它；没有的话用斯瓦希里语高频词比例做近似，并写明方法）。

**报告要点**：一张表，列出 M0、MA-0.1、MA-1 的 Belebele-SW、SIB-SW、G-MMLU-SW、EN3 及三项分项、B12 处 O32、E_32 训练曲线终值、斯瓦希里语回答比例；以及与底座的 Δ。

## 5. 完成后
每完成一个任务就推送分支并汇报（不必等全部完成）。MA 完成后停下等待指示。
