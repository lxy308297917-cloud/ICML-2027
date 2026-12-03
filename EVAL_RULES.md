# EVAL_RULES.md — ICML 2027 项目永久评测协议规则（唯一真源）

> **生效日期**：2026-12-03（永久生效，以后所有评测必须严格遵守，不得违反）  
> **配套配置与脚本**：`configs/eval_protocol_v2.yaml`、`scripts/eval_unified_v2.py`、`scripts/build_tables_v2.py`

---

## 一、唯一协议

1. **选择题唯一入口**：所有选择题基准（**Belebele、XNLI、Global-MMLU、SIB-200**）一律使用 `scripts/eval_unified_v2.py` + `configs/eval_protocol_v2.yaml`（纯文本显式指令 prompt + 选项字母单 token logprob；SIB-200 统一采用字母选项 `A–G` 并报告原始 `acc`）。**主表、消融、跨模型、跨语言、19 语言诊断全部共用同一脚本与同一配置**。严禁再用 `lm-eval` 的 chat 模板、旧 Step 6B/7C 脚本或任何其他脚本给选择题打分。
2. **全量题量（不取子集）**：每个基准一律使用全部可用测试题目，禁止抽取子集：
   - **Belebele**：全部 **900** 题 / 语种
   - **XNLI**：全部 **5,010** 题 / 语种
   - **Global-MMLU**：全部 **14,042** 题 / 语种（本地含完整 parquet 的语种：`en, sw, fr, de, zh, ar, bn`；对于本地仅存 1,000 题多语对齐文件的诊断语种 `es, id, te, ha`，必须跑满全部 1,000 题并在结果与报告中如实注明本地全量题数）
   - **SIB-200**：全部 **204** 题 / 语种
3. **零截断原则**：必须 **0 截断**。将 `max_length` 提高到足以容纳最长样本的值（在 `configs/eval_protocol_v2.yaml` 中锁定为 **`max_length: 8192`**，已逐库核验涵盖最长样本 `gmmlu:bn` 5,050 tok、`gmmlu_1k:te` 3,923 tok、`belebele:te` 2,524 tok、`gmmlu:sw` 2,098 tok，全部实现 **0 截断**）。每次运行必须在结果 JSON 中记录 `n_clipped` 与 `max_raw_tokens`；**`n_clipped > 0` 视为运行失败**（脚本直接报错）。
4. **打分与选项排列**：
   - **Belebele、Global-MMLU、SIB-200**：主指标为原始选项顺序（`shift=0`）下的原始准确率 `acc`；
   - **XNLI**：主指标为 **3 次循环换位（`shift = 0, 1, 2`）的平均准确率**；
   - **所有选择题**均须在结果 JSON 中记录各模型的预测选项分布（各字母的题数 `pred_dist_slot` 与占比 `pred_dist_slot_pct`），并保存逐题预测 JSONL 供 `scripts/stats_rev1203.py` 做 paired bootstrap。
5. **生成题协议**：**GSM8K、IFEval、HumanEval+、TyDiQA** 保持现有锁定设置不变（chat template、`enable_thinking=False`、贪心解码，其余参数照旧），全部写入 `configs/eval_protocol_v2.yaml` 的 `generation_protocol` 节，统一由同一份配置驱动。
6. **确定性推理**：选择题固定 **`batch_size=1`（无 padding）**、**`bfloat16`**，记录随机种子（`seed=42`）。

---

## 二、防错机制

1. **强制元数据字段**：每个结果 JSON 必须写入：
   - `protocol_version: "v2"`
   - `config_sha256`（`configs/eval_protocol_v2.yaml` 的 SHA-256 哈希）
   - `n_samples`（题目数）
   - `n_clipped`（截断题数）
   - `model_path`（模型 / checkpoint 绝对路径）
   - `seed`（随机种子）
   - `date`（评测日期与时间戳）
   - `pred_dist_slot` 与 `pred_dist_slot_pct`（各选项字母预测分布与占比）
2. **表格脚本硬校验**：`scripts/build_tables_v2.py` 在读取任何选择题结果时执行强制断言：凡 `protocol_version != "v2"`、题量不等于该基准全量题数、或 `n_clipped > 0` 的结果，**一律报错拒绝入表**。
3. **跨表一致性硬校验**：同一个模型（尤其是 `Qwen3-4B Base`）在论文所有表格中，同一基准、同一语种的分数必须完全一致；表格生成脚本自动执行跨表比对，发现任何不一致立即报错。
4. **旧结果隔离**：旧的套件 A、Step 6B / 7C 选择题结果只保留作历史记录，归档至 `results/legacy/` 并在文件名上标注 `legacy_`，不得再被任何新表格生成脚本读取。

---

## 三、汇总口径（指标 A）

- 报告各基准原始准确率 + 大基准（`Belebele / Global-MMLU / XNLI`）原始均值，`SIB-200`（204 题）单独列报，另报相对同家族 Base 的 `Δpp`；**不再使用以 `Base=100` 为分母的 `SW4` 比值**。
