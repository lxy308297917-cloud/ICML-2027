# CLAUDE.md — 项目唯一真源与工作铁律（所有会话必读）

本仓库为 ICML 2027 论文项目（`main` 分支为唯一真源；当前干净 `main` 工作树为 `/data1/lixiaoyang/worktrees/icml27_integrate`）。**任何新对话或执行代理在行动前必须遵守以下规则：**

1. **唯一必读入口（不要自己翻历史文件）**：
   - `docs/00_START_HERE.md`（当前有效报告、JSON 真源、唯一活跃稿）
   - `docs/DECISION_LOG.md`（作者历次拍板；**可以提出异议或新方案，但必须标明与哪一条既有决定冲突，最终由作者决定**）
   - `EVAL_RULES.md` + `configs/eval_protocol_v2.yaml`（V2 零截断评测硬规程）
2. **历史文件与原始数据保护**：
   - `results/legacy/`、`docs/archive/`、旧纯 BF16 / `lr=5e-5` 全参数字、套件 A / 截断 MC 分数**仅可追溯历史，不得作为正文数字或当前决策依据**；
   - **`/data0/users/lixiaoyang/multilingual-cl-icml27` 存有约 3.7 万个仅此一份的逐题未跟踪评测文件（10k Bootstrap 依赖），严禁在 `/data0` 执行 `git clean`、`git reset --hard` 或强制切换分支**；写作与审查请直接在 `/data1/lixiaoyang/worktrees/icml27_integrate`（`main`）进行。
3. **当前已锁定的核心研究口径（2026-12-07 拍板）**：
   - **论文主线**：测量（第 3 章：sink 因果 + 去均值等权子空间类度量，不宣称 $O_{32}$ 最优、不提非平行版）+ 机制（第 4 章：回滚双分离 + 36 层更新冲突）为主；方法（外层开放 `k=0..192` 的核心零空间投影）为机制导出的简洁验证。
   - **变体选择诚实披露**：`k=0..192` 在 SW `seed=42` 上确定并已锁定为主变体（`k=32..192` 并列汇报），以未参与选择的 BN 8k 与 SW `seed=43/44` 作为前瞻验证。
   - **正文目标语汇总指标**：主表分项列全（含 XNLI，正文需客观提及 NS 在 XNLI 上低于 FFT），主汇总均值统一为 **`Belebele + G-MMLU + SIB`**。
   - **唯一活跃论文稿**：仅维护 **`paper_zh/main.tex`**，不再并行修改英文 `paper/main.tex` 或新建 `CURRENT_STATE.md` / `PAPER_DRAFT_V3`。
   - **已明确排除的方向**：正文与 Limitations 均不再提及 T0.2 及其延伸、格式漂移专项、新遗忘追踪指标、`MA` 对齐线、事后回滚作方法基线。
4. **严谨写作与汇报规范**：
   - 报告、摘要与讨论**只写实测数字、95% 置信区间与 $p$ 值**，严禁使用“碾压、全面支配、100% 定位清楚、审稿人挑不出毛病”等夸大形容词；未达统计显著性（$p \ge 0.05$）的差异必须如实标明。
   - 任何新决策只追加到 `docs/DECISION_LOG.md` 并同步更新 `docs/00_START_HERE.md`，禁止另起炉灶新建状态文档。
