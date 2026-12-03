# 从这里开始：当前有效文档（2026-12-03 夜更新）

仓库里的文档较多，部分已过时。**新对话或执行 agent 请只以下列“当前有效”文档为准。**

## 当前有效（按阅读顺序）

| 文档 | 内容 |
|---|---|
| `EVAL_RULES.md` | 唯一评测协议 V2，所有评测必须遵守 |
| `docs/PAPER_NARRATIVE_CH1-4_20261203.md` | 论文第 1–4 章叙事定稿、结果分档、待补实验 E1–E4、方法现状 |
| `docs/DECISION_LOG.md` | 历次决定（按时间） |
| `docs/HANDOFF_STATUS_AND_METHOD_20261203.md` | 实验台账、关卡 1 结论、方法候选与当前方向 |
| `docs/AGENT_TASKS_20261203_NIGHT.md` | 当前交给执行 agent 的任务 |
| `docs/THEORY_AND_GATE1_SPEC_20261203.md` | 一阶命题推导与关卡 1 规格（理论部分仍有效） |
| `docs/EVAL_PROTOCOL_AUDIT.md`、`docs/GATE1_REPORT.md`、`docs/T02_EN_CONTROL_REPORT.md` | T0.1 审计、关卡 1、T0.2 英文对照的报告（PR #6、#8、#9 合并后出现） |

## 历史文档（只作记录，不要据此行动或引用其中数字）

| 文档 | 状态 |
|---|---|
| `docs/PAPER_PLAN_AND_OUTLINE_20261203.md` | 第 1–4 章安排已被叙事定稿取代 |
| `docs/REVISION_PLAN_FOR_AGENT_20261203.md` | 早期修订计划，部分已完成，以上表为准 |
| `docs/REVISION_TRACKER.md` | 最后更新于 11-30，其中选择题数字为旧协议 |
| `EXPERIMENTS_INDEX.md` | 运行留痕索引；其中套件 A 等旧协议的选择题分数作废，论文不得引用 |
| `docs/icml27_full_manuscript_draft.{md,html}`、`paper/` | 旧版草稿；最新草稿为 v2.2（中文，不在仓库中），将按新叙事改为 v2.3 |
| `docs/STEP9_*`、`docs/STEP10_*`、`docs/step6_*`、`docs/HANDOFF_ATTENTION_SINK_*`、组会材料 | 历史记录 |

## 关键约定
- 选择题数字只能来自 V2（`eval_unified_v2.py` + `eval_protocol_v2.yaml`）。
- 第 3 章的相关系数以后只从 `results/paper_numbers_v2/ch3_metric_correlations.csv` 取（由 E1 生成）。
- 执行 agent 每个任务单独开分支并推送，不直接改 `main`，不合并 PR。
