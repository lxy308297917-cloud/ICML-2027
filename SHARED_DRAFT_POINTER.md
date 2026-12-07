# 真源指引（2026-12-07 重写）

**唯一真源 = GitHub `main` 分支。** 本机任何 checkout、worktree、Claude / Gemini 对话中的文档都只是副本或草稿；没进 `main` 的东西不算数。

- 当前有效文档、论文稿、结果表：见 [`docs/00_START_HERE.md`](docs/00_START_HERE.md)
- 不在 git 里的资产（原始逐题评测输出、checkpoint、日志）放在哪：见 [`docs/ASSET_MANIFEST.md`](docs/ASSET_MANIFEST.md)
- 评测协议：[`EVAL_RULES.md`](EVAL_RULES.md)（V2，唯一协议）
- 决策记录：[`docs/DECISION_LOG.md`](docs/DECISION_LOG.md)

## 协作约定（所有对话 / agent 通用）

1. 每个任务单独开分支（如 `rev1206/xxx`），推送分支后开 PR 合入 `main`；不在 `main` 上直接提交。
2. 开工前 `git fetch` 并从最新 `origin/main` 建分支；不要在长期不更新的旧 checkout 上跑实验（旧脚本可能缺 bug 修复）。
3. 只 `git add` 自己改动的文件，不 `git add -A`。
4. 进 git 的结果只放汇总（`*_summary.json`、报告 `.md`、图、表）；逐题输出、checkpoint、日志留在本机，并在 `docs/ASSET_MANIFEST.md` 登记路径。
5. 报告和论文里的每个数字都要能追到 `main` 上的某个汇总 JSON。

> 旧版指引（12/01）把 `docs/icml27_full_manuscript_draft.md`、`paper/main.tex`、`results/all_locked_eval_scores.json` 列为真源，这些均已过时或已删除，见 git 历史。
