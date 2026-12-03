# T0.1 评测协议审计报告（Suite A vs Step 6B/7C vs 官方 lm-eval）

> **任务编号**：Rev1203 `T0.1`（分支 `rev1203/T0.1`）  
> **审计日期**：2026-12-03  
> **硬件与环境**：GPU 1（`GPU-1a3a5c22-63f7-8edb-d112-4458bb5baa58`），`/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python`  
> **数据真源**：
> - 本次审计主结果：`results/rev1203_eval_audit/t01_eval_protocol_audit_summary.json`（总耗时 `1475.8s`）
> - 批大小复现核验：`results/rev1203_eval_audit/t01_step6b_bs_repro.json`
> - 历史 Step 6B / 7C 结果（只读引用）：`results/step6b_multibench_correlation.json`、`results/step6b_multibench_correlation_unclipped.json`
> - 历史 Suite A 锁定命令（只读引用）：`/data0/users/lixiaoyang/logs/s3_task_sensitive_keep_v1/screen8k-v1/PCA32-screen8k-seed42-v1/{reading,xnli}/PLAN.json`

---

## 1. 核心结论速览

1. **精准复现两个看似矛盾的分数**：
   - 在 **Suite A** 协议（`lm_eval --apply_chat_template`, `enable_thinking=False`, 900 题）下，`Qwen3-4B Base` 的 Swahili Belebele 准确率为 **`27.33%`**（与论文历史主表 `27.33%` 完全一致）。
   - 在 **Step 6B / 7C** 协议（纯文本显式指令 prompt，无 chat template，前 300 道跨语公共题，比较 `" A"/" B"/" C"/" D"` 单 token logprob）下，同一模型在 `max_length=512, bs=8`（Step 6B 默认配置）复现为 **`45.67%`**（与 `results/step6b_multibench_correlation.json` 的 `45.67%` 误差 `0.00 pp`），在 `max_length=1536, bs=4`（Step 7C 默认配置）复现为 **`47.33%`**（与 `results/step6b_multibench_correlation_unclipped.json` 的 `47.33%` 误差 `0.00 pp`）。
2. **差异由三个可独立量化的因素叠加造成**（`27.33% → 36.22% → 44.89% → 47.33%`）：
   - **因素一（`+8.89 pp`：`27.33% → 36.22%`）— Suite A 强加 `--apply_chat_template` 导致 Base 严重坍缩到选项 `A`**：在 `<|im_start|>assistant\n<think>\n\n</think>\n\n` 后直接对裸单字母 `"A"/"B"/"C"/"D"` 计算 logprob，后训练 Base 模型倾向输出自然对话而非单字母，四选项平均 logprob 跌至 `[-5.16, -8.69, -8.30, -9.60]`，而 `"A"` 作为常见英文句首词天然占据约 `+3.5 nat` 优势，致使 Base 在 **`825/900`（91.7%）** 题上预测 `A`（同理，Base 在 Suite A `XNLI` 上 **`4933/5010`（98.5%）** 题坍缩到 `A`，`0` 题选 `C`）。
   - **因素二（`+8.67 pp`：`36.22% → 44.89%`，均在全量 900 题上）— 无指令简写模板 vs 显式任务指令模板**：官方 `lm-eval` 的默认模板仅用 `P: ... Q: ... A: ... Answer:`，不含任务说明；即使去掉 chat template，Base 仍有 **`633/900`（70.3%）** 题偏向 `A`。改用 Step 6B/7C 的显式指令 prompt 后，Base 的 `A` 预测比例降至 **`347/900`（38.6%）**，全量 900 题准确率提升至 **`44.89%`**，同时所有微调模型同步提升 `+6.1` 至 `+9.1 pp`。
   - **因素三（`+2.44 pp` 子集偏差 + `max_length=512` 右截断风险）**：前 300 题公共子集在 SW 上略高于全量 900 题（`47.33%` vs `44.89%`）；`max_length=512` 右截断在 SW 上仅截断 `7/300`（`2.33%`），但对高 fertility 非拉丁文字（`TE 98.33%`、`BN 89.33%`、`EL 88.33%`、`HI 77.00%`、`UR 35.00%`）会把末尾问题与 `Answer:` 截掉，导致分数被压低 **`13.0` 至 `48.7 pp`**。
3. **对论文主结论的实际影响（正面与负面如实汇报）**：
   - **确认的失真**：Suite A 的 `--apply_chat_template` 坍缩主要打击 Base（`91.7%` 选 `A`），而微调模型（`FFT / LoRA-All36 / PD-GeoBA-LoRA`）在 SFT 后大幅打破了这一格式坍缩（选 `A` 比例降至 `31.8%–43.9%`）。因此，Suite A **将 SFT 相对 Base 的 Belebele 净增益虚增了约 `+11.5 pp`**（`FFT - Base`：Suite A 为 `+29.67 pp`，而 Step 7C 全量 900 题为 `+18.22 pp`，官方 `lm-eval nochat` 为 `+20.78 pp`），并严重扭曲了以 `Base=100` 为分母的 `SW4` 相对比值（例如 FFT 的 Belebele 相对 Base 比值在 Suite A 为 `208.6`，在全量 900 题纯文本协议下仅为 `140.6`）。
   - **保持稳健的事实**：在消除 chat-template 坍缩并改用全量 900 题无截断纯文本协议后，**四个代表性模型的排序完全不变**（`FFT 63.11% > LoRA-All36 58.78% > PD-GeoBA-LoRA 56.78% > Base 44.89%`），且微调带来的真实阅读理解增益依然显著（`+11.89` 至 `+18.22 pp`），并非单纯的格式修正红利。
   - **附录 C 口径不一致确认**：核查 `paper/main_zh.tex`（L765–773）与 `paper_overleaf_zh/main.tex`（L703–711）确认，附录 C 的 19 语明细表**目前仍引用了 `max_length=512` 截断版的数字**（`SW 45.67, BN 33.00, EL 31.67, HI 37.67, TE 21.67`），而 5 模型总图已切换为 `Step 7C` 的 `max_length=1536` 无截断结果。此外，在 `max_length=1536` 下 `TE` 仍有 `13/300`（最大 `2016 tok`）、`BN` 仍有 `1/300`（最大 `1543 tok`）被截断，**统一协议必须将 `max_length` 设为 `≥2048` 才能实现 20 语零截断**。

---

## 2. 两套评测协议（及官方 `lm-eval` 对照）逐项对比表

> 核实来源：Suite A 的 Belebele 配置为 `/data0/users/lixiaoyang/reproductions/s3_task_sensitive_keep_v1/configs/belebele/_belebele_locked_base.yaml`（已逐行核对与 `lm_eval/tasks/belebele/_default_template_yaml` 的 `doc_to_text`、`doc_to_choice`、`doc_to_target` 完全一致，唯一区别是用本地 SHA 锁定的 Meta 官方 JSONL 替代在线 `facebook/belebele`）；Step 6B/7C 代码位于 `scripts/step6b_multibench_metric_correlation.py` 与 `scripts/step7c_unclipped_belebele_qwen3_4b.py`。

| 对比维度 | **Suite A（原主表评测）** | **官方 `lm-eval` 纯文本（新增对照）** | **Step 6B（原 19 语诊断）** | **Step 7C（无截断诊断 / 900 题扩展）** |
|---|---|---|---|---|
| **执行框架** | `lm_eval` (`--model hf`) | `lm_eval` (`--model hf`) | 自定义 `eval_single_token_mc()` | 自定义 `eval_single_token_mc()` |
| **Prompt 模板** | 简写无指令：`P: {passage}\nQ: {q}\nA: {a1}\nB: {a2}\nC: {a3}\nD: {a4}\nAnswer:` | 同 Suite A（与 `lm_eval` 官方 `_default_template_yaml` 完全一致） | 显式指令：`Read the passage and question, and choose the correct option (A, B, C, or D).\n\nPassage:\n{passage}\n\nQuestion:\n{q}\n\nOptions:\nA. {a1}\nB. {a2}\nC. {a3}\nD. {a4}\n\nAnswer:` | 同 Step 6B |
| **Chat Template** | **开启**（`--apply_chat_template`），末尾拼接 `<\|im_end\|>\n<\|im_start\|>assistant\n<think>\n\n</think>\n\n` | **关闭**（纯文本直输） | **关闭**（纯文本直输） | **关闭**（纯文本直输） |
| **Thinking 开关** | `enable_thinking=False`（插入空 `<think>\n\n</think>\n\n`） | `enable_thinking=False`（未套用 chat template 时不生效） | 不适用（无 chat template） | 不适用（无 chat template） |
| **打分方式** | `output_type: multiple_choice`（loglikelihood） | `output_type: multiple_choice`（loglikelihood） | 前向一次取末位 token 的 `log_softmax`（等价于单 token loglikelihood） | 同 Step 6B |
| **候选答案与抽取** | `doc_to_choice: ["A","B","C","D"]`；套用 chat template 后 `arg_1` 为**无前导空格** `"A"/"B"/"C"/"D"`，取 `argmax` | `doc_to_choice: ["A","B","C","D"]`；无 chat template 时 `lm_eval` 自动加前导空格，`arg_1` 为 `" A"/" B"/" C"/" D"`，取 `argmax` | 显式编码 `" A"/" B"/" C"/" D"` 的末 token ID，比较 4 个 token 的 logprob 取 `argmax` | 同 Step 6B |
| **题目子集与题数** | `swh_Latn.jsonl` **全量 900 题** | `swh_Latn.jsonl` **全量 900 题** | 20 语对齐的**前 300 道公共题**（按 EN 顺序） | `300` 道公共题（原 Step 7C）与**全量 900 题**（本次新增） |
| **截断长度与方向** | `lm_eval` 默认模型最大长度（Qwen3-4B 为 `40960`，SW 最长约 `722 tok`，**0% 截断**） | 同左（**0% 截断**） | `truncation=True, max_length=512`，**右侧截断**（`padding_side="left"`，超长时截去末尾问题与 `Answer:`） | `max_length=1536`（SW 0% 截断；但 TE 仍有 13/300、BN 仍有 1/300 被截断） |
| **Few-shot 设置** | `0-shot` | `0-shot` | `0-shot` | `0-shot` |
| **Batch Size / 精度** | `auto:4`（本次锁定 `4`），`bfloat16` | `4`，`bfloat16` | 原脚本 `batch_size=8`，`bfloat16`，`sdpa` | 原脚本 `batch_size=4`，`bfloat16`，`sdpa` |

---

## 3. 复现与跨协议评测结果

### 3.1 四模型 × 五协议 Swahili Belebele 完整对比表

> 数据来源：`results/rev1203_eval_audit/t01_eval_protocol_audit_summary.json`。  
> 全量 900 题真实标签分布：`A=206 (22.9%), B=251 (27.9%), C=246 (27.3%), D=197 (21.9%)`；前 300 题真实标签分布：`A=79 (26.3%), B=79 (26.3%), C=79 (26.3%), D=63 (21.0%)`。

| 模型 | **Suite A (`chat`, 900)** | **官方 `lm-eval` (`nochat`, 900)** | **Step 6B (`300@512`, `bs=4`)** | **Step 7C (`300@1536`, `bs=4`)** | **Step 7C (`900@1536`, `bs=4`)** | 相对 Base 增益（Suite A vs 900@1536） |
|---|---:|---:|---:|---:|---:|---|
| **`Qwen3-4B Base`** | **27.33%** | **36.22%** | **46.67%** *(原 `bs=8`: 45.67%)* | **47.33%** *(原 Step 7C: 47.33%)* | **44.89%** | 基准（Ratio = 100.0） |
| **`FFT` (SW 8k)** | **57.00%** | **57.00%** | **63.67%** | **63.67%** | **63.11%** | **`+29.67 pp`** (`208.6`) vs **`+18.22 pp`** (`140.6`) |
| **`LoRA-All36` ($r=64$)** | **51.44%** | **50.89%** | **60.00%** | **60.33%** | **58.78%** | **`+24.11 pp`** (`188.2`) vs **`+13.89 pp`** (`130.9`) |
| **`PD-GeoBA-LoRA`** | **49.89%** | **47.67%** | **56.33%** | **56.67%** | **56.78%** | **`+22.56 pp`** (`182.5`) vs **`+11.89 pp`** (`126.5`) |

### 3.2 选项预测分布与平均 Logprob 诊断（揭示“选项 A 坍缩”机制）

| 模型 | 协议（全量 900 题） | 准确率 | 预测分布 `A / B / C / D` | 选 `A` 比例 | 平均选项 logprob `[A, B, C, D]` |
|---|---|---:|---|---:|---|
| **`Qwen3-4B Base`** | Suite A (`chat`) | 27.33% | `825 / 32 / 28 / 15` | **91.7%** | `[-5.16, -8.69, -8.30, -9.60]` |
| **`Qwen3-4B Base`** | 官方 `lm-eval` (`nochat`) | 36.22% | `633 / 70 / 96 / 101` | **70.3%** | `[-0.97, -4.90, -4.32, -4.28]` |
| **`Qwen3-4B Base`** | Step 7C (`900@1536`) | 44.89% | `347 / 206 / 179 / 168` | **38.6%** | `[-2.28, -3.79, -3.97, -4.14]` |
| **`FFT`** | Suite A (`chat`) | 57.00% | `286 / 206 / 205 / 203` | 31.8% | `[-5.96, -6.94, -7.24, -6.80]` |
| **`FFT`** | 官方 `lm-eval` (`nochat`) | 57.00% | `278 / 243 / 199 / 180` | 30.9% | `[-1.82, -2.58, -3.14, -2.78]` |
| **`FFT`** | Step 7C (`900@1536`) | 63.11% | `234 / 242 / 218 / 206` | **26.0%** | `[-2.39, -2.84, -3.29, -2.98]` |
| **`LoRA-All36`** | Suite A (`chat`) | 51.44% | `362 / 188 / 174 / 176` | 40.2% | `[-2.88, -4.11, -4.53, -4.24]` |
| **`LoRA-All36`** | Step 7C (`900@1536`) | 58.78% | `262 / 238 / 212 / 188` | **29.1%** | `[-2.19, -2.83, -3.12, -3.12]` |
| **`PD-GeoBA-LoRA`** | Suite A (`chat`) | 49.89% | `395 / 184 / 147 / 174` | 43.9% | `[-1.63, -3.27, -4.11, -3.64]` |
| **`PD-GeoBA-LoRA`** | Step 7C (`900@1536`) | 56.78% | `296 / 236 / 209 / 159` | **32.9%** | `[-2.32, -3.32, -3.59, -3.79]` |

**机制解读**：
- 在 Suite A 下，`Qwen3-4B Base` 看到的上下文以 `Answer:<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n` 结尾，后训练对话模型期望在此位置生成完整英文/斯瓦希里语句子（如 `"The correct answer is..."` 或 `"Based on the passage..."`），因此 4 个裸字母的概率极低（平均 logprob 低至 `-5.16` 到 `-9.60`）。其中 `"A"` 是英文冠词/句首词，先验概率比 `"B"/"C"/"D"` 高出约 $e^{3.5} \approx 33\times$，直接淹没了语义区分信号，造成 91.7% 坍缩到 `A`。
- 在官方 `lm-eval` 去掉 chat template 后，虽然 `" A"` 的绝对 logprob 恢复到 `-0.97`，但因为模板仅有简写 `P: / Q: / A: / Answer:` 且没有显式指令，Base 依然有 `70.3%` 偏向 `A`。
- 加入显式任务指令（Step 7C `900@1536`）后，Base 的预测分布大幅均衡（`38.6%` 选 `A`），FFT / LoRA / PD-GeoBA-LoRA 的预测分布更接近金标分布（`26.0%–32.9%` vs 金标 `22.9%`）。

### 3.3 对 Step 6B `45.67%` vs `46.67%` 细微差异的核验（Batch Size & 左填充 `bf16` 扰动）

- 本次主脚本在 `step7c_300_len1536`（`batch_size=4`）上精准复现了历史 `step7c` 的 **`47.33%`**（偏差 `0.00 pp`），而在 `step6b_300_len512`（`batch_size=4`）上测得 **`46.67%`**，比原 `results/step6b_multibench_correlation.json`（默认 `batch_size=8`）中的 **`45.67%`** 高出 `1.00 pp`（即 `3/300` 题）。
- 同样的现象也存在于零截断语言 `EN` 的历史数据中：`step6b`（`bs=8`）得 `92.33%`，`step7c`（`bs=4`）得 `91.67%`（差 `2/300` 题）。
- 原因已通过对比 `batch_size ∈ {1, 4, 8}` 独立核验（`results/rev1203_eval_audit/t01_step6b_bs_repro.json`）：
  - `max_length=512, bs=8`（Step 6B 原默认）：**`45.67%`**（精准复现原 `45.67%`，预测分布 `A:128 / B:75 / C:45 / D:52`）；
  - `max_length=512, bs=4`：**`46.67%`**（预测分布 `127 / 74 / 45 / 54`）；
  - `max_length=512, bs=1`（无 padding 确定性基线）：**`46.33%`**（预测分布 `126 / 75 / 46 / 53`）；
  - `max_length=1536, bs=4`（Step 7C 原默认）：**`47.33%`**（精准复现原 `47.33%`）；`max_length=1536, bs=1`：**`47.00%`**（预测分布 `123 / 75 / 48 / 54`）。
- 结论：左填充 `bfloat16` SDPA 前向在不同 `batch_size` 下会改变同批次最长序列的 padding 长度，引起 `1–3/300` 道边界样本的翻转（`±0.33–1.00 pp` 抖动）。**统一评测协议应固定 `batch_size=1`（无 padding）或在框架内锁死完全一致的批大小，以消除此类数值抖动。**

### 3.4 Suite A 同源故障核查：`XNLI` 与 `SIB`（`Qwen3-4B Base`）

| 任务（`Qwen3-4B Base`） | 题数 | 协议 | `acc` | `acc_norm` | 预测分布 | 平均选项 logprob |
|---|---:|---|---:|---:|---|---|
| **`s3fs_xnli_sw`** | 5010 | Suite A (`chat`) | **33.19%** | 33.19% | `A:4933 (98.5%) / B:77 / C:0` | `[-17.47, -19.45, -22.01]` |
| **`s3fs_xnli_sw`** | 5010 | `nochat` | **35.81%** | 35.81% | `A:4758 (95.0%) / B:214 / C:38` | `[-0.22, -3.02, -5.19]` |
| **`s3fs_sib_sw`** | 204 | Suite A (`chat`) | 42.16% | **40.20%** | 7 类较分散（最大类 89/204） | `[-9.75 .. -5.79]` |
| **`s3fs_sib_sw`** | 204 | `nochat` | 37.75% | **36.27%** | 7 类较分散（最大类 92/204） | `[-6.70 .. -4.55]` |

- **`XNLI` 存在比 Belebele 更极端的选项 `A` 坍缩**：Suite A `chat` 下 4933/5010（98.5%）全选 `A`，`C` 类预测数为 `0`，平均 logprob 低至 `-17.47` 到 `-22.01`（近乎随机猜测 `33.33%`）。即便仅去掉 chat template 而不改 prompt，`s3fs_xnli_sw` 仍有 95.0% 选 `A`，说明 `XNLI` 的 `A. Entailment / B. Neutral / C. Contradiction` 模板对 Base 同样存在强 `A` 偏置。
- **`SIB-200` 未出现单字母 `A` 坍缩**，因为其候选答案是 7 个完整英文主题词（如 `science/technology`），但样本量仅 `204` 题，单题权重接近 `0.5 pp`，噪声远高于 `Belebele (900)` 和 `XNLI (5010)`。

---

## 4. 20 语截断率审计与附录 C 核查

> 数据来源：`results/rev1203_eval_audit/t01_eval_protocol_audit_summary.json`（token 长度与截断统计）、`results/step6b_multibench_correlation.json`（`max_length=512` 分数）、`results/step6b_multibench_correlation_unclipped.json`（`max_length=1536` 分数）。

| 语言 | 300 题最大 token | 平均 token | `512` 截断数（比例） | `1536` 截断数 | `acc@512` (Step 6B) | `acc@1536` (Step 7C) | 差值 (`Δ pp`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`te`** (泰卢固语) | **2016** | 1014.1 | **295 (98.33%)** | **13** | 21.67 | 62.00 | **+40.33** |
| **`bn`** (孟加拉语) | **1543** | 742.3 | **268 (89.33%)** | **1** | 33.00 | 67.00 | **+34.00** |
| **`el`** (希腊语) | 1383 | 731.5 | **265 (88.33%)** | 0 | 31.67 | 80.33 | **+48.66** |
| **`hi`** (印地语) | 1242 | 652.9 | **231 (77.00%)** | 0 | 37.67 | 75.33 | **+37.66** |
| **`ur`** (乌尔都语) | 908 | 474.7 | **105 (35.00%)** | 0 | 57.67 | 70.67 | **+13.00** |
| **`yo`** (约鲁巴语) | 797 | 393.4 | 38 (12.67%) | 0 | 29.33 | 28.00 | -1.33 |
| **`th`** (泰语) | 710 | 383.6 | 25 (8.33%) | 0 | 78.33 | 82.00 | +3.67 |
| **`bg`** (保加利亚语) | 620 | 346.0 | 11 (3.67%) | 0 | 79.00 | 81.67 | +2.67 |
| **`ha`** (豪萨语) | 584 | 311.8 | 9 (3.00%) | 0 | 30.67 | 30.67 | +0.00 |
| **`sw`** (斯瓦希里语) | 536 | 309.4 | 7 (2.33%) | 0 | 45.67 | 47.33 | +1.66 |
| **`ru`** (俄语) | 517 | 282.9 | 1 (0.33%) | 0 | 84.67 | 85.00 | +0.33 |
| 其余 9 语 (`en,es,fr,de,id,vi,tr,zh,ar`) | 295–483 | 178.8–263.3 | **0 (0.00%)** | 0 | 78.33–92.33 | 78.00–91.67 | -0.67 ~ +0.66 |

**对相关性结论与论文附录 C 的核查结果**：
1. **解除 `max_length=512` 截断后，不同指标的表现发生明显分化**（19 语 Belebele，`results/step6b_multibench_correlation.json` vs `results/step6b_multibench_correlation_unclipped.json`）：
   - `Raw Cosine (peak)` 的 Pearson $r$ 从 **`0.8053` 暴跌至 `0.4271` ($p=0.068$，不再显著)**——原 `512` 截断人为压低高 fertility 语种分数，恰好与 `Raw Cosine` 的 fertility/脚本偏置同向，制造了虚假高相关。
   - `Centered Cosine (peak)`：Pearson $r$ `0.8370 → 0.7828`，控 fertility 偏相关 `0.7499 → 0.8224`。
   - `Linear CKA (peak)`：Pearson $r$ `0.7337 → 0.7259`，偏相关 `0.6306 → 0.7262`。
   - **`O_32 (parallel, peak)`**：Pearson $r$ 从 **`0.8168` 跃升至 `0.9771`**，控 fertility 偏相关从 **`0.9418` 升至 `0.9821`**。
2. **附录 C 核查**：`paper/main_zh.tex`（L765–773）与 `paper_overleaf_zh/main.tex`（L703–711）中的附录 C 19 语表仍为 `max_length=512` 截断版数字（`EL 31.67, HI 37.67, BN 33.00, TE 21.67, SW 45.67`），须在后续统一协议与表格重建时全部替换为零截断（`max_length ≥ 2048`）结果。

---

## 5. 推荐的统一评测协议与决策选项【需作者决定】

### 候选方案对比

- **方案 1（推荐）：纯文本显式指令单 token loglikelihood + 全量样本 + `max_length=2048`（`batch_size=1` 或固定 `padding=False` 逐题 / `lm_eval` 自定义任务）**
  - **优点**：
    1. 显著缓解 `Qwen3-4B Base` 的单字母 `A` 坍缩（Belebele 选 `A` 从 `91.7%` 降至 `38.6%`，准确率从 `27.33%` 恢复至 `44.89%`）；
    2. 全量 900 题 + `max_length=2048` 覆盖 20 语最长样本（TE 2016 tok），完全消除截断与 300 题抽样偏差；
    3. **使主实验评测与跨语诊断实验（Step 6B/7C/Stage 3）完全使用同一套协议**，Base 在全论文任意表格中的数字严格一致；
    4. 同时记录逐题预测 JSONL，直接支持 `T0.3` 的 paired bootstrap 显著性检验。
  - **注意点**：因为改动了 Belebele（以及若一并统一 `XNLI`）的 prompt 模板，需要在论文中明确写清模板并公开脚本，审稿人可能会问“为何不用 lm-eval 默认模板”——本文的 `T0.1` 审计数据（Base 91.7% / 70.3% 坍缩至 `A`）本身就是极具说服力的方法论解释。

- **方案 2（备选）：官方 `lm-eval` 标准任务，关闭 `--apply_chat_template`（纯文本 `nochat`），全量样本，`max_length=2048` 截断禁用**
  - **优点**：100% 沿用 `lm-eval-harness` 官方默认模板，无需自定义 prompt，复现门槛最低。
  - **缺点**：即使关闭 chat template，官方简写模板（`P:/Q:/A:/Answer:`）在 `Qwen3-4B Base` 上仍有较强 `A` 偏置（Belebele `70.3%` 选 `A`，`36.22%`；`XNLI` `95.0%` 选 `A`，`35.81%`），且需同步将 19 语跨语诊断（Step 6B/7C）也切换到官方 `lm-eval nochat` 才能实现全论文口径唯一。

### 关于 `SW4` 综合指标的替代方案

原 `SW4` 将 4 项任务按 `Base=100` 归一化后等权平均，存在两大缺陷：(1) `Base` 越低（如 `27.33%`）相对比值被放得越大；(2) 仅 `204` 题的 `SIB` 与 `5010` 题的 `XNLI`、`900` 题的 `Belebele` 等权导致高方差。建议二选一：
- **指标 A（推荐）**：直接报告各任务**原始准确率**及其宏观均值（如 `Bel(900) / GML / XNLI(5010)` 三项大基准原始均值，`SIB(204)` 单独列报或注明低样本量），放弃 `Base=100` 归一化。
- **指标 B**：报告原始准确率的同时，附“相对随机水平提升” $\text{Lift} = (\text{acc} - \text{chance}) / (100 - \text{chance})$（4 选 1 为 25%，3 选 1 为 33.33%）。

---

### 【需作者决定】请确认以下三项决策

1. **统一评测协议选择**：采用 **方案 1（推荐：纯文本显式指令 + 全量样本 + `max_length=2048`，主实验与跨语诊断统一）**，还是 **方案 2（官方 `lm-eval` `nochat` + 全量样本）**？
2. **存量 Checkpoint 重测范围**：确定统一协议后，是否用该协议对现有核心 checkpoint（`Base / FFT / LoRA-All36 / PD-GeoBA-LoRA / Step 10 干净基线 / MidRollback` 等，纯推理无需重训，约 `2 min/ckpt`）统一重测？
3. **`SW4` 汇总口径**：改报 **指标 A（各基准原始准确率 + 大基准原始均值，`SIB` 单独标出）** 还是 **指标 B（原始准确率 + 相对随机提升）**？
