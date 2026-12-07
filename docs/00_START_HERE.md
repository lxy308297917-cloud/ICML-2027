# 从这里开始：当前有效文档（2026-12-07 更新）

仓库里的文档较多，大部分已过时。**新对话或执行 agent 只以下列“当前有效”文档为准。** 真源规则见根目录 `SHARED_DRAFT_POINTER.md`。

## 1. 规则与决策

| 文档 | 内容 |
|---|---|
| `EVAL_RULES.md` + `configs/eval_protocol_v2.yaml` | 唯一评测协议 V2（全部题目、0 截断、bs=1） |
| `docs/FFT_DEV_PROTOCOL.md` | 全参选步规则：只看目标语言 dev（SIB-dev 为主，SW 留出 loss 并列裁决） |
| `docs/REVIEW_20261207.md` | 12/07 全局审查：必须先处理的 6 条问题、可靠结论、待作者决定事项 |
| `docs/DECISION_LOG.md` | 历次决定。最新：12/05 主线定为“测量 + 机制为主”；全参主设置 lr=1e-5、500 步、fp32 主权重；方法为 O_32 定位核心 + 核心内英语输入子空间零空间投影 |

## 2. 论文稿（已统一唯一活跃稿：2026-12-07 拍板）

| 文件 | 状态 |
|---|---|
| **`paper_zh/main.tex`**（预览 `paper_zh/main_preview.pdf`，改动说明 `paper_zh/修改说明.md`） | **唯一活跃论文稿**（中文 v2.3，按 12/05+12/07“测量 + 机制为主”主线更新第 4–6 章 V2 数字；定稿后再一次性转英文 `paper/main.tex`） |
| `paper/tables_v2/`、`paper/figures_v2/` | V2 图表资产（待随 `Bel+GML+SIB` 主指标与最终 W2/W3 结果统一刷新） |
| `docs/archive/20261207_old_drafts/` | 已归档的旧草稿与分叉蓝图（含 `PAPER_V2_REWRITE_BLUEPRINT.md`、`PAPER_BLUEPRINT_20261207.md`、`PAPER_DRAFT_V3_20261207.md`） |
| `paper/main.tex`、`paper/main_zh.tex`、`docs/icml27_full_manuscript_draft.{md,html}` | **12/01 旧稿，数字全部作废**，冻结不再修改 |

## 3. 当前结果（按论文章节）

| 章节 | 报告 | 汇总 JSON / 表 |
|---|---|---|
| 第 3 章 测量（sink、O_32、多模型族） | `docs/GATE1_REPORT.md`（sink 因果）、`docs/E1_MEXA_NEURONXA_REPORT.md`、`docs/E2_LENGTH_AND_WEIGHTING_REPORT.md`、`docs/O32_POOLING_AND_TOKEN_LEVEL_STUDY.md`、`docs/P1_CH3_FINALIZE_REPORT.md`、`docs/LLAMA31_8B_CH3_V2_REPORT.md`、`docs/REV1206_W2_CH3_MISTRAL7B_V01_REPORT.md` | `results/paper_numbers_v2/ch3_metric_correlations.csv`、`results/rev1206_w2_ch3/` |
| 第 4 章 机制（收益在外层、代价在核心） | `docs/E4_ROLLBACK_V2_REPORT.md`（LoRA）、`docs/E4_SELECTED_FFT_ROLLBACK_REPORT.md`、`docs/REV1206_W1_3_CLOSURES_REPORT.md`（FFT/MoFO lr=1e-5 回滚、E3 Post-SFT O_32）、**`docs/REV1207_LAYERWISE_UPDATE_CONFLICT_REPORT.md`**（全 36 层更新冲突 vs $O_{32}$，`r=+0.866`） | `results/rev1203_e4_rollback/`、`results/rev1204_e4_selected_fft/`、`results/rev1206_w1_3/`、`results/rev1207_conflict/` |
| 第 4/5 章 全参主表（lr=1e-5, fp32 主权重） | `docs/REV1206_WEEK1_FULL_PARAM_REPORT.md`、`docs/REV1206_WEEK1_SIGNIFICANCE_REPORT.md` | `results/rev1206_week1/week1_full_param_summary.json`、`results/rev1206_stats/` |
| 方法 LoRA 最小实验 | `results/rev1205_core_ns/CORE_NS_PILOT_REPORT.md` | `results/rev1205_core_ns/core_ns_pilot_summary.json` |
| 泛化（8B、AR/BN、顺序 CL，LoRA V2） | `docs/REV1206_W2_LORA_V2_REPORT.md` | `results/rev1206_w2_lora_v2/` |
| 英文对照（off-policy SFT 漂移） | `docs/T02_EN_CONTROL_REPORT.md`、`docs/REV1206_W2_T02_EN_FFT_LR1E5_REPORT.md` | `results/rev1203_en_control/`、`results/rev1206_w2_t02/` |
| 学习率 / 精度审计 | `docs/P0_FFT_PRECISION_AUDIT_REPORT.md`、`docs/R0_FP32_MASTER_PROBE_REPORT.md`、`docs/FFT_LR_SWEEP_REPORT.md`、`docs/R1_FFT_RERUN_REPORT.md`（lr=5e-5，仅作敏感性） | `results/rev1204_*` |
| 基线修复审计 | `docs/LWF_KL_FFT_AUDIT_REPORT.md`、`docs/LWF_FULLVOCAB_FIX.md`、`docs/SELF_REPLAY_DATA_AUDIT.md`、`docs/REV1206_DATA_PREP_REPORT.md` | — |

## 4. 作废或历史（不要据此行动或引用其中数字）

- **lr=5e-5 或纯 bf16 的全参结果**：12/04 之前的全部全参数字（含 `docs/STEP9_*`、`docs/STEP10_*`、`docs/R1_FFT_RERUN_REPORT.md` 的主结论）。
- **旧评测协议（套件 A、截断 512/1536）的选择题分数**：`EXPERIMENTS_INDEX.md`、`docs/REVISION_TRACKER.md`、`docs/step6_*`、`results/legacy/`。
- 已被取代的计划与任务单：`docs/REVISION_PLAN_FOR_AGENT_20261203.md`、`docs/AGENT_TASKS_20261203_NIGHT.md`、`docs/AGENT_TASKS_20261204.md`、`docs/HANDOFF_STATUS_AND_METHOD_20261203.md`、`docs/PAPER_PLAN_AND_OUTLINE_20261203.md`、`docs/METHOD_DESIGN_AND_SCHEDULE_20261204.md`（对齐入口已否决，见 MA 报告）。
- 仍有参考价值但需注意适用范围：`docs/PAPER_NARRATIVE_CH1-4_20261203.md`（叙事）、`docs/THEORY_AND_GATE1_SPEC_20261203.md`（一阶命题推导，只作直观解释）、`docs/related_work_alignment_metrics.md`。
- `docs/archive/`、组会材料：历史记录。

## 5. 关键约定

- 选择题数字只能来自 V2（`eval_unified_v2.py` + `eval_protocol_v2.yaml`）；EN3 = GSM8K、IFEval、HE+ 均值（Base 79.80）。
- 第 3 章相关系数只从 `results/paper_numbers_v2/ch3_metric_correlations.csv` 取。
- 全参训练必须用 fp32 主权重，主设置 lr=1e-5、500 步；checkpoint 按 `FFT_DEV_PROTOCOL.md` 选，不看测试集。
- 每个任务单独开分支，经 PR 合入 `main`。
