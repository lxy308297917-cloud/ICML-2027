> **所有评测必须遵守 [EVAL_RULES.md](../EVAL_RULES.md)。**

# ICML 2027 论文修改思路与执行计划（交接给执行智能体）

> 作者：Claude（Opus 5.5），2026-12-03。基于对 `paper_overleaf_zh`（11-30 版 main.tex）、本仓库 Step 1–9D 全部记录的审阅，以及和论文作者的两轮讨论。
> 读者：执行智能体（Antigravity + Gemini）和论文作者。
> 用法：先通读第 0–3 节，理解为什么要改；然后严格按第 5 节的任务顺序执行。凡是标了 **【需作者决定】** 的地方，必须停下来交给作者，不要自行决定。

---

## 0. 执行智能体必须遵守的硬性规则

1. **不篡改已锁定的结果。** `results/`、`eval_runs*/` 和已有的 `parsed_scores.json` 一律只读。新的输出写到新目录，命名为 `results/rev1203_<任务名>/`，或者带日期后缀。
2. **不手写数字进论文。** 论文里的每个数字都必须能从某个 JSON 文件追溯出来，表格由脚本生成（参照 `paper/tables/build_unified_icml_tables.py`）。不能编造、估计或“合理推测”任何结果。实验没跑完就写 `TBD`。
3. **每个实验都要登记。** 开跑前和跑完后，都在 `EXPERIMENTS_INDEX.md` 和 `docs/REVISION_TRACKER.md` 追加记录：命令、配置、GPU、耗时、输出路径、结论。
4. **先审计，后实验。** 第 5 节阶段 0 的结果出来之前，不启动任何新方法的训练。
5. **在分支上工作。** 不直接推到 `main`。每个阶段完成后开 PR，交给作者审阅。
6. **服务器环境。** 工作目录是 `/data0/users/lixiaoyang/multilingual-cl-icml27`，Python 环境是 `/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python`。启动 GPU 任务前先检查空闲卡，不要抢占别人的任务。
7. **遇到和本文档矛盾的实验结果**，如实记录，并报告给作者，不要为了“符合预期”去调整设置。

---

## 1. 现状一页纸

- **课题**：在已经做过后训练的 LLM 上做低资源语言（SW / AR / BN）指令微调，同时保持英语能力（EN3 = GSM8K / IFEval / HumanEval+）。
- **当前稿件（PD-GeoBA）**：用 O_32 诊断出中层“语义核”并硬冻结，只训练首尾两段，并在入口和出口两个边界上做原对偶隐状态锚定。
- **Step 9（12-01）已经开始转向**：所有层都不冻结，改用 O_32 引导的白化输入零空间适配（NS-LoRA / NS-FFT）；同时发现 attention sink 会让 Raw Cosine 和 Linear CKA 失效。
- **Step 9D 修复了基线 bug**：修复后的 LwF-KL LoRA 是 SW4 148.45 / EN3 80.66，PD-GeoBA-LoRA 是 149.69 / 80.00。**PD-GeoBA 已经不再帕累托支配所有基线。**

---

## 2. 为什么要改：按审稿人视角列出的核心问题

模拟审稿结论：**Weak Reject（1–5 分制里给 2），置信度 4。** 主要扣分点如下。

### 2.1 新颖性
“冻中层、训两端”已有多篇先例，而且按 ICML 规则都算 prior work（截稿前 2 个月内公开的才算并发工作，规则不区分是不是 arXiv）：
- LayRA（arXiv 2509.11414）：在首尾层加 LoRA、冻结中间层，实验语言是 SW / UR / GL，模型是 Llama-3.1 和 Qwen2.5。
- Ahuja & Blevins（arXiv 2606.00284）：冻中层，以及训完后把中层回滚的 Train-then-Revert。他们的结论是中层漂移导致了 Belebele 的大部分退化。
- Bandarkar & Peng（MRL 2025，arXiv 2505.18356）：实验语言是 BN / SW / TE；**训完后回滚比一开始就冻结效果更好**，这和我们“硬冻结”的立论直接冲突。
- Layer Swapping（Bandarkar et al., ICLR 2025）。

另外：答案位隐状态锚定本质上是特征蒸馏；Proposition 1 只是 Lipschitz 复合，属于平凡结论；“17/17 零重叠分离”几乎是构造出来的，因为核心冻结后，核内放大率只由底座决定。

**我们自己的数据也有一个致命对比**：MoFO-MidRollback 是 EN3 79.43 / Bel 54.56，PD-GeoBA-Full 是 78.44 / 54.78，几乎持平。“训完再回滚中层”这种零成本做法就能达到同样效果。

### 2.2 基线
- 稿件里的 LwF-KL 和 Replay 都是有 bug 的版本；Replay 用的还是 off-policy 的 2023 年数据。
- 缺少的基线：LayRA 式固定层 LoRA、FFT-MidRollback、CorDA / LoRA-Null、on-policy self-replay。

### 2.3 评测可信度（其中一条最致命）
- **【致命】同一个 Qwen3-4B Base 在两处分数不一致**：表 2A（套件 A）里 SW 的 Belebele / G-MMLU / XNLI / SIB 是 27.33 / 33.38 / 33.19 / 40.20；附录 C（Step 6B）里是 45.67 / 31.80 / 35.00 / 31.37。套件 A 的 Belebele 接近 4 选 1 的随机水平，说明 SFT 带来的 +23 pp 里，可能有一部分只是“学会了答题格式”。
- SW4 以 Base=100 做归一化，当 Base 接近随机水平时，指数会被放大。
- PD-GeoBA-Full 的 SW4 领先主要来自 SIB（只有 204 题）。去掉 SIB 后的 SW3，只领先 FFT / MoFO 约 2 分。
- EN3 的统计噪声：HE+ 只有 164 题，单项标准误约 ±3.6 pp；EN3 均值约 ±1.4 pp。而很多结论只差 0.5 pp，基线还都是单 seed。
- 没有评测目标语言的生成能力和语言一致性。

### 2.4 数据混杂
Bactrian-X 的指令是 Google 翻译的，回答是 2023 年 gpt-3.5-turbo 生成的；英文部分用的是原始的 Alpaca / Dolly 回答。Step 9D 已经证明，off-policy 回答本身就会让 EN3 掉约 8 pp。所以“多语言微调特有的遗忘”这个前提需要对照实验来证明。

### 2.5 诊断和方法耦合得弱
Step 6 里 Fixed-Center + PD 的 EN3 有 80.06，和 Geo + PD 相当。所以“用 O_32 选核心”对方法的贡献很小。

### 2.6 写作与事实错误
- **表 1A 把 Raw / Centered Cosine 标成“不需要平行句”是错的**：`scripts/step6b_multibench_metric_correlation.py` 的 `compute_layer_metrics` 是按第 i 句英文对第 i 句目标语逐对计算的。
- 表 1C 没有 caption，里面混进了 `<br>`；表 2A 的 L2-SP 那一行错列；图 2C 标题被截断。
- 措辞夸张（碾压、铁证、无懈可击、彻底）；摘要太长；内容远超 8 页；中文稿和英文稿不同步。

---

## 3. 改进思路：调换主线，测量为主、方法为辅

### 3.1 核心判断
项目里的三块东西质量差别很大：

| 部分 | 判断 | 处理 |
|---|---|---|
| 测量与诊断（O_32、attention-sink 机制、遗忘定位） | 最强，也最有新意 | **升为主线** |
| PD-GeoBA 方法 | 新颖性和基线优势都站不住 | **降级** |
| 评测与数据底座 | 有可能污染所有结论的问题 | **最先修** |

### 3.2 新主线（推荐方案 A，最终由作者确认）

1. **机制：attention sink 怎样扭曲分层多语言相似度。**
   句向量 h_i ≈ (m/T_i)·v + r_i：sink token 的巨大激活 m 沿一个固定方向 v，除以句长 T_i 后仍然主导整个句向量。
   - Raw Cosine 因此被压到 0.95–0.99，实际测的是分词长度（也就是 fertility）。佐证：19 种语言的 Raw Cosine 峰值全部在 B6，而 Step 9 测到 Qwen3-4B 的尖峰正好在 L06 出现。
   - 去均值之后，v 方向上仍留有 m²·Var(1/T) 的方差，所以第一主成分仍然是 sink 方向（σ₂/σ₁ ≈ 0.011）。
   - Linear CKA 对每个方向的加权约为 σ⁴，sink 方向主导时 CKA ≈ (u₁ᵀw₁)²，相当于测“平行句对的分词长度是否同步变化”。
   - O_k 对 k 个方向等权（σ⁰），sink 方向最多贡献 1/k，而且对所有语言是同一个常数偏移。
   - **核心图**：在 5 个模型上，对大奇异值的加权越重，指标越差：σ⁴（CKA 0.53）→ σ²（Sqrt-CKA 0.46）→ log（0.90）→ σ⁰（O_k 0.91–0.92）。
2. **度量：O_k 作为不依赖平行语料、对 sink 稳健的语言能力指标。**
   证据包括 19 语言 × 4 基准、不需要平行语料的切半实验，以及微调后 17 模型的追踪。微调后追踪是在同一种语言内部比较，资源量被控制住，这是 O_32 测的是“能力”而不只是“资源多少”的最强证据，要放在显著位置。
3. **应用：用 O_k 和答案位漂移定位遗忘。**
   包括答案位漂移 r=−0.927、中层 / 外层回滚双分离（必须引用 Ahuja & Blevins 和 Bandarkar & Peng 作为先例）、等预算稀疏基线。
4. **方法：Step 9 V2（O_k 引导的零空间适配）。**
   只有当它打赢第 5 节 T2.1 里的全部强基线时，才作为方法贡献；否则如实定位为“由诊断导出的简单方法”。

### 3.3 保留、降级、重做

| 保留并强化 | 降级到附录或删除 | 需要重做 |
|---|---|---|
| 19 语言 × 4 基准 O_32 验证（补置信区间、显著性检验、新对照指标、资源量代理） | Proposition 1 和“17/17 零重叠”（作为定理删掉，至多作为观察放附录） | 所有基线（修复版、统一评测协议、≥2 个 seed） |
| 非平行切半实验 | “弹性核心宽度定律”（改称观察，因为它依赖 τ） | 目标语言生成评测、英文评测扩展 |
| Step 9/9B 的 5 模型 sink 审计 | “零手调”、4× 样本效率、顺序持续学习、Mistral | 用统一协议重新评测所有已有 checkpoint |
| 微调后 17 模型追踪 | 64 条样本的恢复探针（用它反驳 spurious forgetting，证据太弱） | 英文稿（直接按 ICML 模板用英文写） |
| 答案位漂移 r=−0.927 | PD-GeoBA 作为主方法 | |
| 等预算稀疏基线、Step 6 消融（重新解读：锚定比冻结更重要）、回滚实验 | | |

### 3.4 范围收缩
- 主实验：Qwen3-4B，SW + BN（BN 代表高 fertility）。
- 补一个家族：Llama-3.1-8B 或 Qwen3-8B。
- 其他模型和语言放附录，前提是评测协议和主实验一致。

---

## 4. 时间表（距截稿约 8 周；具体截稿日以 ICML 2027 官网为准）

| 周 | 阶段 | 关键产出 |
|---|---|---|
| W1 | 阶段 0：地基审计 | 评测协议审计报告、英文对照结果、统计脚本 |
| W2 | 阶段 1：定叙事；统一协议重新评测 | `docs/NARRATIVE_DECISION.md`（作者签字确认） |
| W3–5 | 阶段 2：重跑基线、跑 V2 | 新主表 |
| W6 | 阶段 3：补强测量 | sink 加权谱主图、资源量代理分析 |
| W7–8 | 阶段 4：英文写作 | ICML 模板初稿 |

---

## 5. 任务清单

### 阶段 0：地基审计（W1，优先级最高）

#### T0.1 评测协议审计 【最高优先级】
- **目的**：解释为什么同一个 Base 在套件 A 和 Step 6B 里分数不同（Belebele 27.33 vs 45.67），并定下唯一的评测协议。
- **已知线索**（Claude 读代码得到）：
  - 套件 A：`scripts/step2_eval_runner.py` 的 `run_stage()` 会读取服务器上 `OLD_PLANS/screen8k-v1/<SEED_RUN>/<task>/PLAN.json` 里的命令。TyDiQA 那一支明确使用了 `lm_eval --apply_chat_template`、`enable_thinking=False`、0-shot。阅读理解类任务的命令要从 PLAN.json 里核实。
  - Step 6B：`scripts/step6b_multibench_metric_correlation.py` 的 `eval_single_token_mc()` 用的是纯文本 prompt，没有 chat template，只比较 " A/B/C/D" 这几个 token 的 logprob，取前 300 道公共题，并且 `max_length=512` 做了截断。
  - **截断风险**：`truncation=True` 默认从右侧截断，高 fertility 语言（BN / TE / HI 等）的长段落可能把末尾的问题、选项和 "Answer:" 截掉。仓库里有 `step7c_unclipped_belebele_qwen3_4b.py`，需要确认附录 C 用的是截断版还是不截断版的数字。
- **做法**：
  1. 把两套协议在以下维度上逐项对比，做成表：prompt、chat template、thinking 开关、loglik 还是生成、答案抽取方式、题目子集和题数、截断长度、few-shot 设置。
  2. 在两套协议下分别重测 Qwen3-4B Base，以及 2–3 个代表性 checkpoint（FFT、LoRA-All36、PD-GeoBA-LoRA）。
  3. 额外加一个参照：lm-eval 官方 belebele 任务，loglikelihood 打分，全部 900 题，带和不带 chat template 各跑一次。
- **产出**：`docs/EVAL_PROTOCOL_AUDIT.md`，以及 `results/rev1203_eval_audit/*.json`。
- **验收标准**：能复现 27.33 和 45.67 这两个数；能说清楚差异的原因；给出推荐的统一协议和理由。
- **决策分支** 【需作者决定】：如果套件 A 的协议压低了 Base 分数（比如格式问题），就要用统一协议**重新评测所有已有 checkpoint**。这只需要推理，不用重训。SW4 的归一化方式也要随之调整：建议改报原始分数，或者“相对随机水平的提升”。

#### T0.2 英文 Bactrian-X 对照
- **目的**：判断遗忘是多语言微调特有的，还是 off-policy SFT 本身带来的。
- **做法**：
  - 从 Bactrian-X 的 `en` 部分抽 8k 条，尽量和 SW 8k 子集用同一批指令 id。
  - 用和 SW 主实验完全相同的超参（500 步，seed42）分别训练 FFT 和 LoRA-All36（r=64）。
  - 评测 EN3 和 Belebele-EN。
  - 注意：Bactrian-X 的英文部分配的是原始的 Alpaca / Dolly 回答，不是 gpt-3.5 生成的，要在报告里写明这个差异。
- **产出**：`results/rev1203_en_control/`，并在 `EXPERIMENTS_INDEX.md` 登记。
- **结果解读**：
  - 如果英文 SFT 的 EN3 也掉 ≥5 pp：遗忘主要来自 off-policy SFT，论文要改写“多语言特有遗忘”的叙事 【需作者决定】。
  - 如果英文 SFT 的 EN3 几乎不掉（≤2 pp）：这就是多语言微调特有遗忘的强证据，写进引言。

#### T0.3 统计工具
- **做法**：新建 `scripts/stats_rev1203.py`，实现以下功能：
  1. 读取 lm-eval 的 `--log_samples` 逐题结果，对任意两个模型的 EN3 和各单项做 **paired bootstrap**（10k 次），给出差值的 95% 置信区间。
  2. 对相关系数做 Fisher-z 置信区间。
  3. 对两个共享同一变量的相关系数做 **Steiger 检验**（例如 O_32 vs Centered Cosine，同一组语言上，各自和基准分数的相关）。
  4. 对语言做 bootstrap，给出相关系数差值的置信区间。
- **验收标准**：用已有数据跑出 PD-GeoBA-LoRA vs 修复后 LwF-KL LoRA 的 EN3 差值置信区间，以及 O_32 vs Centered Cosine 的 Steiger p 值。

#### T0.4 修正事实与格式错误（只改 tex，不跑实验）
- 表 1A 的“需平行句”列：Raw Cosine 和 Centered Cosine 都改成“是”。
- 表 1C 加 `\caption`，删掉 `<br>`；修正表 2A 的 L2-SP 那一行；修好图 2C 被截断的标题。
- 表 2A / 2B 里的 LwF-KL 和 Replay，标注为“旧实现，待替换”。

### 阶段 1：定叙事（W2）
- 汇总 T0.1 和 T0.2 的结果，写 `docs/NARRATIVE_DECISION.md`，列出方案 A（测量为主线）和方案 B（方法为主线）各自的证据和风险。**【需作者决定】**，没有作者确认不进入阶段 4。

### 阶段 2：基线与方法（W3–5）

#### T2.1 强基线（统一协议，关键基线 ≥2 个 seed）
设置：Qwen3-4B，SW 8k（如果时间允许再做 BN），LoRA 和 FFT 两种形态。

| 基线 | 说明 |
|---|---|
| 修复后的 LwF-KL（LoRA / FFT） | 用 `scripts/step9d_train_fixed_baselines.py`；FFT 版本要先调好权重 |
| on-policy self-replay | 用 Base 自己对英文指令生成回答，作为回放数据 |
| **FFT-MidRollback / LoRA-MidRollback** | 用已有的 FFT / LoRA checkpoint，把 B14–23 回滚到 Base，然后跑完整评测。不需要训练，**优先做** |
| LayRA 式固定层 LoRA | 只在首尾各若干层挂 LoRA；层数按 LayRA 原文设置，另做一个和我们开放层数对齐的版本 |
| CorDA（knowledge-preserved 模式） | HF peft 有官方实现（`peft/examples/corda_finetuning`），协方差用英文校准集计算 |
| LoRA-Null | 官方代码：github.com/HungerPWAY/LoRA-Null |
| 已有：FFT、LoRA-All36（r64 和 r46）、PD-GeoBA-LoRA / Full | 用统一协议重新评测 |

#### T2.2 Step 9 V2
- 按 `docs/STEP9_PIVOT_AND_SPECTRAL_AUDIT_20261201.md` 里的下一步执行：
  - 用按维度自适应的能量预算，替代手调的 k_min / k_max；
  - 校准集加入代码和通用文本，以恢复 HE+；
  - 做 Uniform vs O32-guided vs Reverse-O32 的白化消融。
- **验收标准**：在统一协议下，和 T2.1 的全部基线比较，用 T0.3 的 bootstrap 报告置信区间。打不赢修复后的 LwF-KL 和 FFT-MidRollback，就如实报告。

#### T2.3 目标语言生成评测（低成本）
- FLORES-200 devtest，EN→SW 和 SW→EN 各 200 句，报 chrF++（用 sacrebleu）。
- 语言一致性：对 100 条 SW 开放式指令（留出集）做生成，用 GlotLID 或 fastText lid.176 判断回答语言，报告“回答是斯瓦希里语”的比例。

#### T2.4 英文评测扩展
- 加 MMLU（英文，5-shot）或 Belebele-EN，用来检查 EN3 之外的通用能力。

### 阶段 3：补强测量主线（W6）

#### T3.1 新的对照指标
在 `step6b_multibench_metric_correlation.py` 里新增以下指标，在 19 种语言上重算：
- Timkey 逐维标准化余弦：用英文和目标语合并后的统计量对每个维度做 z-score，再算余弦；
- 去掉 top-1 主成分后的 CKA 和 Centered Cosine；
- 不同 k 下的 O_k（已有扫描结果的话直接复用）。

#### T3.2 资源量代理基线
- 代理指标：fertility（已有）、FLORES 上的 per-byte NLL（用 Base 模型计算）、语言在预训练语料中的占比（可以用 CommonCrawl 语言分布作为近似；数据来源必须写明）。
- 回归：基准分数 ~ 代理指标 + O_32。报告 O_32 带来的增量 R²，以及控制代理指标后的偏相关。
- **验收标准**：回答“O_32 在资源量之外是否有额外的预测力”。结果如果是否定的，也要如实报告。

#### T3.3 留一语言预测
对每个基准做 leave-one-language-out 线性预测，报告 MAE，比较 O_32、Centered Cosine、CKA、Raw Cosine 和各代理指标。

#### T3.4 sink 加权谱主图
在 5 个模型上，画出对奇异值按 σ^p 加权（p ∈ {4, 2, 1, 0}，再加 log）的相似度指标，与基准分数的相关系数随 p 变化的曲线。数据来源：Step 9 / 9B 的结果，加上补算的结果。这是论文的 Figure 1 候选。

#### T3.5 微调后追踪重新定位
把 17 个模型的追踪结果改写为“同一语言内部、控制住资源量”的证据，加上置信区间。

### 阶段 4：英文写作（W7–8，需要作者已确认叙事）
- 直接用 ICML 官方 LaTeX 模板写英文，正文 8 页，其余放附录。
- 建议结构：Intro → Background → Why similarity metrics mislead（sink 机制）→ O_k：a sink-robust metric → Localizing forgetting → Method → Experiments → Related work → Limitations。
- **禁用词**：不出现 crush、iron-clad、flawless、completely solve、law（不配“定律”的地方）这类说法；同理，中文稿也不出现“碾压、铁证、无懈可击、彻底”。
- 每个数字都由脚本从 JSON 生成；每个比较都附置信区间，或者注明 seed 数。
- 相关工作必须讨论第 6 节列出的全部文献。

---

## 6. 必须引用和讨论的文献

**冻层、回滚与模块化**
- LayRA：Owodunni & Kumar, *Continually Adding New Languages to Multilingual Language Models*, arXiv 2509.11414
- Ahuja & Blevins, *Parameter Alignment Mitigates Catastrophic Forgetting in Multilingual Expert Language Models*, arXiv 2606.00284
- Bandarkar & Peng, *The Unreasonable Effectiveness of Model Merging for Cross-Lingual Transfer in LLMs*, MRL 2025（arXiv 2505.18356）
- Bandarkar et al., *Layer Swapping for Zero-Shot Cross-Lingual Transfer in LLMs*, ICLR 2025
- Zheng et al., *Spurious Forgetting in Continual Learning of Language Models*, ICLR 2025（arXiv 2501.13453）

**表示相似度与失真**
- Sun et al., *Massive Activations in Large Language Models*, arXiv 2402.17762
- Timkey & van Schijndel, *All Bark and No Bite: Rogue Dimensions in Transformer Language Models Obscure Representational Quality*, EMNLP 2021
- Davari et al., *Reliability of CKA as a Similarity Measure in Deep Learning*, ICLR 2023
- Kornblith et al., *Similarity of Neural Network Representations Revisited*（CKA）, ICML 2019

**跨语言子空间**
- Chi et al., *Finding Universal Grammatical Relations in Multilingual BERT*, ACL 2020（arXiv 2005.04511）：主夹角和迁移效果的 Spearman 相关为 0.78 / 0.82
- Chang, Tu & Bergen, *The Geometry of Multilingual Language Model Representations*, EMNLP 2022（arXiv 2205.10964）
- Lens（arXiv 2410.04407）
- Wilie et al., *High-Dimensional Interlingual Representations of LLMs*（ILO 分数）, arXiv 2503.11280
- LinguaMap（ICLR 2026）

**零空间 / 协方差引导的防遗忘**
- CorDA（arXiv 2406.05223）
- LoRA-Null（arXiv 2503.02659，AAAI 2026）
- AlphaEdit（ICLR 2025，arXiv 2410.02355）
- OPLoRA（arXiv 2510.13003）
- O-LoRA、InfLoRA

**数据**
- Bactrian-X（arXiv 2305.15011）
- Aya Dataset（ACL 2024，arXiv 2402.06619）：可作为人工撰写数据的复现备选；使用前先确认斯瓦希里语有多少条

---

## 7. 需要作者亲自决定的事项（智能体不能代替）

1. T0.1 之后：是否用统一协议重新评测全部 checkpoint，SW4 的报告方式怎么改。
2. T0.2 之后：论文是否继续以“多语言特有遗忘”为前提。
3. 阶段 1：选方案 A 还是方案 B。
4. V2 打不赢强基线时，论文的方法部分怎么定位。
5. 是否要在第二个数据集（人工撰写）上做复现。

## 8. 项目内的相关文档
- 模拟审稿意见：claude.ai 项目 “ICML-2027” → `claude/mock_review_2026-12-02.md`
- 路线图摘要：同一项目 → `claude/revision_plan_2026-12-03.md`
- 仓库内：`docs/STEP9_PIVOT_AND_SPECTRAL_AUDIT_20261201.md`、`docs/HANDOFF_ATTENTION_SINK_AND_SPECTRAL_SPIKE.md`、`RESEARCH_PLAN.md`、`EXPERIMENTS_INDEX.md`
