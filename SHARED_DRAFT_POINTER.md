# ICML 2027 Shared Manuscript Workspace Pointer（多对话共享真源指南）

> **2026-12-04 更新**：最新中文论文草稿为 `paper_zh/main.tex`（v2.3，预览 `paper_zh/main_preview.pdf`）；当前有效文档清单见 `docs/00_START_HERE.md`。下文列出的 `docs/icml27_full_manuscript_draft.md` 与 `paper/main.tex` 为旧版，不再维护。

> **目的**：防止多个 Antigravity 对话或本地编辑器之间认错草稿、覆盖彼此修改。所有对话均以本仓库 `/data0/users/lixiaoyang/multilingual-cl-icml27/` 为**唯一真源（Single Source of Truth）**，切勿以各自对话隔离的 `.gemini/antigravity/brain/<conversation-id>/` Artifact 作为主稿真源。

---

## 唯一维护中的主文件（Active Files Only）

1. **中文完整论文主草稿（唯一活跃中文稿）**：
   - `docs/icml27_full_manuscript_draft.md`
   - 配套浏览器阅读版：`docs/icml27_full_manuscript_draft.html`
2. **英文 ICML 2027 投稿 LaTeX 主稿**：
   - `paper/main.tex`（附录：`paper/appendix.tex`，参考文献：`paper/references.bib`）
3. **零硬编码自动建表与全部主图**：
   - 建表脚本：`paper/tables/build_unified_icml_tables.py`
   - 自动表格：`paper/tables/tab1_sw_classic_cl.tex`、`tab2_crosslang_triad.tex`、`tab5_step6_controlled.tex`、`tab6_prefix_vs_slot.tex`、`tab_theorem1_audit.tex`
   - 高清主图：`paper/figures/` 与 `docs/figures/`（同步保留 PDF + PNG）
4. **锁定原始实验数据真源**：
   - `results/all_locked_eval_scores.json`
   - `results/step6_prefix_and_margin_audit.json`
   - `results/step6b_multibench_correlation.json`
   - `results/theorem1_empirical_verification.json`
5. **最新阶段可视化交付报告与持续维护问题追踪清单**：
   - `docs/step6_controlled_ablations_final_report.md`
   - `docs/REVISION_TRACKER.md`（多对话共享的 P0/P1/P2 问题追踪与闭环清单）

> **历史归档目录**：`docs/archive/` 仅存放过时的 Step 1–5 阶段报告与旧版提纲（含 `icml27_complete_paper_draft.md`），仅供查阅历史，**请勿再编辑**。

---

## 多对话防冲突协作约定

1. **改前先读盘**：每次编辑 `docs/icml27_full_manuscript_draft.md` 或 `paper/main.tex` 前，先直接读取磁盘最新版本，确认 `git status`。
2. **只暂存自己改动的文件**：使用 `git add <具体文件>`，切勿盲目 `git add -A`，避免把另一对话正在进行中的半成品脚本误提交。
3. **免弹窗统一推送命令**：
   ```bash
   git -C /data0/users/lixiaoyang/multilingual-cl-icml27 push origin main
   ```
   （该前缀已加入 Antigravity 终端命令白名单，可直接静默推送。）
