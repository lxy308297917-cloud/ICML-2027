# CLAUDE.md — 项目唯一真源与工作铁律（所有会话必读）

本仓库为 ICML 2027 论文项目（`main` 分支为唯一真源）。**任何新对话或执行代理在行动前必须遵守以下规则：**

1. **唯一必读入口（不要自己翻历史文件）**：
   - `docs/00_START_HERE.md`（当前有效报告、JSON 真源、唯一活跃稿）
   - `docs/DECISION_LOG.md`（作者历次拍板，**严禁提出与已定决策冲突的建议**）
   - `EVAL_RULES.md` + `configs/eval_protocol_v2.yaml`（V2 零截断评测硬规程）
2. **严格禁止读取与引用**：
   - `results/legacy/`、`docs/archive/`、旧纯 BF16 / `lr=5e-5` 全参数字、套件 A / 截断 MC 分数；
   - 不要在旧目录 `/data0/users/lixiaoyang/multilingual-cl-icml27` 上写新草稿或做决策（请使用 `main` 分支工作树）。
3. **当前已锁定的核心研究口径（2026-12-07 拍板）**：
   - **论文主线**：测量（第 3 章：sink 因果 + 去均值等权子空间类度量，不宣称 $O_{32}$ 最优、不提非平行版）+ 机制（第 4 章：回滚双分离 + 36 层更新冲突）为主；方法（外层开放 `k=0..192` 的核心零空间投影）为机制导出的简洁验证，不夸大未达统计显著性的差距。
   - **正文目标语汇总指标**：主表分项列全，主汇总均值统一为 **`Belebele + G-MMLU + SIB`**（XNLI 列分项/附录）。
   - **唯一活跃论文稿**：仅维护 **`paper_zh/main.tex`**，不再并行修改英文 `paper/main.tex` 或新建 `CURRENT_STATE.md` / `PAPER_DRAFT_V3`。
   - **已明确排除的方向**：不再讨论 T0.2 延伸（含 `EN-FFT + NS`）、格式漂移专项、新遗忘追踪指标、`MA` 对齐线、事后回滚作方法基线。
4. **文档维护规则**：任何新决策只追加到 `docs/DECISION_LOG.md` 并同步更新 `docs/00_START_HERE.md`，禁止另起炉灶新建状态文档。
