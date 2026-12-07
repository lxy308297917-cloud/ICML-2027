# 从这里开始：当前有效文档（2026-12-04 更新）

仓库里的文档较多，部分已过时。**新对话或执行 agent 请只以下列“当前有效”文档为准。**

## 当前有效（按阅读顺序）

| 文档 | 内容 |
|---|---|
| `EVAL_RULES.md` | 唯一评测协议 V2，所有评测必须遵守 |
| `docs/DECISION_LOG.md` | 历次决定（按时间）；最新一条：全参训练精度问题、全参为主设置 |
| `paper_zh/main.tex`（预览 `paper_zh/main_preview.pdf`） | **最新中文论文草稿 v2.3**；改动说明见 `paper_zh/修改说明.md` |
| `docs/METHOD_DESIGN_AND_SCHEDULE_20261204.md` | 方法设计草案（对齐入口 + 保护核心）、检验顺序、关口、排期、精度修复要求 |
| `docs/AGENT_TASKS_20261204.md` | **当前交给执行 agent 的任务**（R0 精度修复 → MA → R1 全参重跑 → M1–M3 → R2 复测；P1 第 3 章补全） |
| `docs/related_work_alignment_metrics.md` | 与 Chang 2022、Shah 2024、SVCCA 等的异同与写作定位 |
| `docs/PAPER_NARRATIVE_CH1-4_20261203.md` | 第 1–4 章叙事与结果分档（第 4 章结构已在 v2.3 中更新为“收益—代价—成因—矛盾”） |
| `docs/THEORY_AND_GATE1_SPEC_20261203.md` | 一阶命题推导与关卡 1 规格（理论部分仍有效） |
| `docs/EVAL_PROTOCOL_AUDIT.md`、`docs/GATE1_REPORT.md`、`docs/T02_EN_CONTROL_REPORT.md` | T0.1 审计、关卡 1、T0.2 英文对照的报告（PR #6、#8、#9 合并后出现） |

## 注意：全参训练结果暂不可用
7 个全参训练（FFT、MoFO、LwF-KL FFT、Self-Replay FFT、EWC FFT、PD-GeoBA-Full、NS-FFT V1）为纯 bf16 权重、无 fp32 主权重，现有结果作废，待 R1 重跑。依赖它们的分析（FFT/MoFO 回滚、关卡 1 的 FFT 部分、T0.2 的 EN-FFT）在重跑后复核。LoRA 组结果不受影响。

## 历史文档（只作记录，不要据此行动或引用其中数字）

| 文档 | 状态 |
|---|---|
| `docs/AGENT_TASKS_20261203_NIGHT.md` | 上一轮任务单；其中 MA 规格仍被新任务单引用 |
| `docs/HANDOFF_STATUS_AND_METHOD_20261203.md` | 12-03 的实验台账与方法候选，已被方法设计文档取代 |
| `docs/PAPER_PLAN_AND_OUTLINE_20261203.md` | 第 1–4 章安排已被叙事定稿取代 |
| `docs/REVISION_PLAN_FOR_AGENT_20261203.md` | 早期修订计划 |
| `docs/REVISION_TRACKER.md` | 最后更新于 11-30，其中选择题数字为旧协议 |
| `EXPERIMENTS_INDEX.md` | 运行留痕索引；其中套件 A 等旧协议的选择题分数作废，论文不得引用 |
| `docs/icml27_full_manuscript_draft.{md,html}`、`paper/` | 旧版草稿（已被 `paper_zh/` 取代） |
| `docs/STEP9_*`、`docs/STEP10_*`、`docs/step6_*`、`docs/HANDOFF_ATTENTION_SINK_*`、组会材料 | 历史记录 |

## 关键约定
- 选择题数字只能来自 V2（`eval_unified_v2.py` + `eval_protocol_v2.yaml`）。
- 第 3 章的相关系数只从 `results/paper_numbers_v2/ch3_metric_correlations.csv` 取（由 E1 生成）。
- 全参训练必须使用 fp32 主权重（见方法设计文档第 6 节）。
- 执行 agent 每个任务单独开分支并推送，不直接改 `main`，不合并 PR。
