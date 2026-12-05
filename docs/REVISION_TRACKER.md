# ICML 2027 论文持续维护清单（共享真源问题追踪与改进路线图）

> **维护说明**：本清单存放于共享 Git 仓库 `docs/REVISION_TRACKER.md`，供多个对话与本地编辑共同维护；汇总全部原始批注、实验与审稿防杠改进点及对应闭环状态。  
> **最后更新时间**：2026-11-30 22:15 CST ｜ **当前状态**：全部 P0（`P0-1`–`P0-4`）及 `D-10` 稀疏微调 16.67% 严格同比例基线补全均已闭环并同步至 `.md` / `.html` / `.tex` / GitHub `main`！

---

## 一、已彻底闭环的问题（✅ 全部 14 项已入稿并推送 GitHub）

| 编号 | 来源 | 问题描述 | 最终闭环方案与证据 | 状态 |
| :---: | :--- | :--- | :--- | :---: |
| **D-1** | 批注 #1 | 3.1 节提到 Raw Cosine 有缺陷但缺直观图与表 | 跑完 `Step 6B`（19 语 × 4 基准），正文补入 **表 1A + Figure 1A**（`fig_multibench_combined_summary`），附录 C 补入 **`3×4` 分基准详图**（含 CKA） | ✅ 已闭环 |
| **D-2** | 批注 #2 | 3.1 节声称“无需平行句”不直觉，怕招质疑 | 叙事改为“标准诊断用 FLORES 平行句 + 非平行单语为实用加分项”；19 语严格零句对重合切半（`r=0.958`、峰位差 `0.895L`）+ 5 模型跨语域 Bactrian-X 坐实 | ✅ 已闭环 |
| **D-3** | 批注 #3 | 相关性仅测 Belebele 单基准、7 语种 | 扩至 **19 语 × 11 文字 × 4 基准（48 评测点）**，补全 `r / ρ / 控 Fertility 偏相关` 三指标 `O_32` 三冠王；完成 **Post-SFT 17 模型闭环 + `Centered Cosine` 消融**（`RawCos +0.080`、`CenCos +0.258` 均失效，`O_32` 达 **`+0.980`**） | ✅ 已闭环 |
| **D-4** | 批注 #4 | 3.2 节“答案预测位任务态漂移”不够直白且缺对照 | 解释为“Prompt 末尾、紧邻答案生成前的预测 token 位”，补入 **表 1B** 直观展示 FLORES 句均漂移把 `Edge-6L` 与 `FFT/MoFO` 判反 | ✅ 已闭环 |
| **D-5** | 批注 #5 + 隐藏漏洞 #2 | 3.2 节三条因果铁证缺表，且 `MoFO-MidRollback` 增幅错写为 `+6.7 pp` | 补入 **表 1C**，修正为锁定真实值 **`EN3 = 79.43 (+8.89 pp)`**，如实区分 `Bel(200)` 与 `Bel(900)` | ✅ 已闭环*(待补 OuterRollback 正式 EN3，见 P1-3)* |
| **D-6** | 批注 #6 & #7 | 4.1 节 Proposition 1 难懂；4.2 节范数 vs. 平方尺度不清 | 新增**三段式流水线物理直觉速读框**、解释开根号/平方单位对齐关系，并在 Proposition 1(2) 补入 `RMSNorm` 局部 Lipschitz 因子 $L_{\text{norm}}$ | ✅ 已闭环 |
| **D-7** | 隐藏漏洞 #1 | 4.2 节 `FFT = 1.84×` 与 4.3 节表 1 `FFT = 1.02×` 表面矛盾 | 查明模板口径差异（4.2 无聊天模板小扰动 vs. 4.3 `apply_chat_template` 入口已饱和至 `0.67–0.73`），写清同邻域对照 `PD-GeoBA-LoRA 1.11× vs. All-Layer-PD 2.02×` | ✅ 已闭环 |
| **D-8** | 批注 #8 | 7.1 节表 2 混排全参微调与 LoRA，缺参数量对比 | 拆分为 **表 2A（PEFT / LoRA，含参数量列）** 与 **表 2B（Full-Rank & 稀疏家族）**，同步至 `.md` 与 `paper/tables/tab1_sw_classic_cl.tex` | ✅ 已闭环 |
| **D-9** | Step 6 收尾 | Step 6 受控消融（12 组）补全 | 12/12 组全部跑完入表（`9f74415`），补齐 `Shifted-Early/Late`、`Same-Core Replay-128` 与 `Same-Core LwF-KL` | ✅ 已闭环 |
| **D-10** | 稀疏基线补全 | 补全严格控制更新参数比例的稀疏微调基线（HFT / SSU / Spread / Edge / MoFO） | 从锁定复现 `qwen3_sw_sparse_8k_v1` 完整纳入 **5 组严格等单步预算（`K = 605.55M = 16.67%` 块投影参数）** 基线：`Edge-6L`、`Spread-6L`、`HFT`、`SSU`、`MoFO` 入 **表 2B** 与 `tab1_sw_classic_cl.tex` | ✅ 已闭环 |
| **P0-1** | 高危必改 | 英文正式投稿 LaTeX（`main.tex` & `appendix.tex` & `tab1`）单位混用与旧数字 | 彻底重构 `paper/main.tex`、`paper/appendix.tex`、`paper/tables/tab1_sw_classic_cl.tex`：统一范数尺度（`0.99×–1.18×` vs. `1.64×–2.95×` 对标 `1.80×`）、改 `Proposition 1` + `RMSNorm` 项、接入 Step 6B + Post-SFT `O_32` + 拆分表 2A/2B + 顺序 CL 置入 Appendix E | ✅ 已闭环 |
| **P0-2** | 高危必改 | `Figure 2B` 只画 `SIB` 和 `HE+` 两单项，易被质疑 cherry-picking | 重绘为 3 联板高清图 `fig2_theorem1_verification.{png,pdf}`：`(A)` 范数放大率 + `(B)` Full-Rank 综合指标 `SW4 / EN3 / HE+` + `(C)` 留出集机制双分离（`Core_max` vs. `Exit_35` & `Choice Margin`），同步双端图目录 | ✅ 已闭环 |
| **P0-3** | 高危必改 | 清理 `Qwen3-8B` 未经验证的“正向迁移 / 格式红利”推测措辞 | 彻底删去 `.md`、`.tex` 与 `Figure 4B` 标题中的“正向迁移 / positive transfer”宣称，统一改为客观零退化表述（`EN3 = 84.15`，领先 `LoRA-All36` `+6.71 pp`） | ✅ 已闭环 |
| **P0-4** | 高危必改 | 精排 HTML 阅读版落后于 `9f74415` 与本轮修复 | 重生 `docs/icml27_full_manuscript_draft.html`，同步 Step 6 `12/12`、`Figure 5`、新版 3 联 `Figure 2`、新版 `Figure 4` 与含 `HFT/SSU/Spread` 的表 2B，`.md / .html / .tex` 三端 100% 一致 | ✅ 已闭环 |
| **D-11** | 精读批注 #9–13 | 引言批评三共识过尖锐且缺定位、CL 分类不全、缺 Token Fertility 解释、表 1A 过于拥挤 | 引言改为三项客观实践张力并补全章节/表指引、弱化 Spurious Forgetting 喧宾夺主；2.2 节对齐 CL 综述四大范式（回放/正则/架构与参数隔离/优化与表征）；3.1 节补入 Token Fertility 定义与 OLS 残差偏相关说明；表 1A 精简为 5 行无斜杠清晰汇总表，分基准详表移至附录 C | ✅ 已闭环 |

---

## 二、后续可推进的改进清单（按优先级分级）

### 🟠 P1 · 重要实验补强（脚本均已备齐，需等有 100% 空卡且经用户批准后运行）

- [ ] **P1-1 · Non-BOS 前缀漂移 & `RMSNorm` 局部增益审计**（~3 min，`scripts/step7a_nonbos_prefix_and_rmsnorm_audit.py`）
- [ ] **P1-2 · `Qwen3-4B` 19 语 Belebele 无截断复测（`max_length=1536`）**（~5 min，`scripts/step7c_unclipped_belebele_qwen3_4b.py`）
- [ ] **P1-3 · 补齐表 1C / 表 2B / 表 4 少量空白格**（`MoFO-OuterRollback` 正式 `EN3 + Bel(900)`；`AR Base/FFT` 的 `s3fs_sib_ar`；可选补跑 `HFT/SSU` 的 `TyDiQA-SW`）
- [ ] **P1-4 · 将 Post-SFT $O_{32}$ vs. `Centered Cosine` 闭环从 SW 扩展到 AR（8 模型）与 BN（6 模型）**（~6 min，`scripts/step7b_post_sft_ar_bn_o32.py`）
- [ ] **P1-5 · 将 19 语 × 4 基准 `O_32` 相关性验证扩展到异构家族（`Mistral-7B-v0.1` + `Qwen2.5-1.5B-Instruct`）**（~12–25 min，`scripts/run_step7_wave1_lane.sh`）

---

### 🟡 P2 · 纯 CPU 深度分析、工程同步与运维

- [ ] **P2-1 · 解释表 4 中 `AR / BN` 上 `PD-GeoBA-Full` 的 `SIB-200` 低于 `LoRA` 的现象**（纯 CPU 抽查预测分布）
- [ ] **P2-2 · 同步 `paper/tables/build_unified_icml_tables.py`（写入 `Spread/HFT/SSU` 与 Panel A/B 结构）并检查 `references.bib` & `\ref{}` 交叉引用**（纯 CPU）
- [ ] **P2-3 · 高压跨脚本语言（`BN 8k` 或 `AR 8k` Full-Rank）双边界消融**（GPU ~1.5–2h，可选，checkpoint 写 `/data1`）
- [ ] **P2-4 · `/data0` 磁盘余量预警清理**（`/data0` 当前剩余 `137 GiB / 10%`，低于 `200 GiB / 15%` 警戒线；`/data1` 剩余 `2.8 TiB`）


---

## 2026-12-01 01:35–08:00 Overnight Autonomous Sprint Closure (100% Complete)

All overnight P1 audits, fourth-family 8B controlled suites, motivation experiments, and paper/PPTX refreshes completed cleanly on 100% empty GPUs (≤ 4 GPUs, all checkpoints on `/data1`):

- **5-Model × 4-Family × 19-Language × 4-Benchmark Audit (240 Locked Evaluations, Unclipped `max_len=1536`)**:
  - `Qwen2.5-1.5B-Instruct`, `Qwen3-4B` (`Step 7C` unclipped Belebele `r=0.9771 / partial 0.9821`), `Qwen3-8B` (Belebele nonpar `0.9886`, G-MMLU `ρ=1.000`), `Mistral-7B-v0.1` (`3/3` above-chance sweep), and `Meta Llama-3.1-8B-Instruct` (`4/4` sweep) → **$O_{32}$ achieves 19/19 clean sweep**; parallel vs. non-parallel `r ∈ [0.958, 0.978]`. New figure: `paper/figures/fig_5model_multibench_summary.{pdf,png}`.
- **First-Principles Motivation Experiment M2 (3 Models, 2 Families)**:
  - Zero-training forward-pass $O_{32}(\ell)$ directly predicts second-order SW–EN empirical Fisher Bhattacharyya overlap (`Qwen3-4B r=+0.662`, `Qwen3-8B r=+0.491`, `Llama-3.1-8B-Instruct r=+0.804`; core EN Fisher trace `3.1×–6.8×` late layers). New figure: `paper/figures/fig_m2_fisher_interference.{pdf,png}`.
- **Complete 8B Cross-Family Controlled Suites (14/14 Arms Locked + Both 8B Mechanistic Audits)**:
  - **`Qwen3-8B` (`120M` matched, `B13–23`)**: `LoRA-All36 r=44 (SW4 48.48 / EN3 77.50)` → `Geo-NoAnchor (49.73 / 78.99)` → **`PD-GeoBA-LoRA (53.79 / 84.15, +6.65 pp over matched, +3.49 pp over 2×-VRAM LwF-KL 80.66)`**. Post-SFT $O_{32}$ jumps `+17.5%` (`0.359 → 0.422`) while RawCos and CKA both move backwards.
  - **`Meta Llama-3.1-8B-Instruct` (4th Family, `121M` matched, `B9–17`, zero tuning)**: `LoRA-All32 r=46 (SW4 51.33 / EN3 69.60)` → `Geo-NoAnchor (53.62 / 72.38)` → **`PD-GeoBA-LoRA (53.01 / 75.02, TyDi 59.54, +5.42 pp over matched, +10.42 pp over LwF-KL 64.60, zero EN degradation)`**. Prop. 1 replicated with **100% zero-overlap separation** (`L_C^emp=1.14×`, frozen `0.92–0.99×` vs. unfrozen `1.15–1.30×`), `4.5×` lower post-RMSNorm exit drift (`0.142 vs. 0.638`). New figure: `paper/figures/fig_8b_llama_qwen_comparison.{pdf,png}`.
- **Step 7A / 7B / 7C / Lane 3 Audits 100% Closed**:
  - `Step 7A`: Quantified `379×` BOS attention sink (`16,735.8 vs. 44.16`) & proved `RMSNorm L_norm < 1.0` (`0.335×–0.984×`) across all 10 Qwen3-4B models.
  - `Step 7B`: Established honest Post-SFT $O_{32}$ regime boundary on AR (8 models) & BN (6 models).
  - `Lane 3`: Completed **`MoFO-OuterRollback`** (`Bel(900) 57.56 → 46.11 [-11.45 pp], EN3 70.54 → 70.60 [+0.06 pp]` vs. `MoFO-MidRollback +8.89 pp`) and filled `AR Base/FFT SIB_norm` (`66.18 / 29.41`).
- **Deliverables Synced**: Updated `docs/icml27_full_manuscript_draft.{md,html}`, `paper/main.tex`, `paper/main_zh.tex`, `paper/tables/tab2_crosslang_triad.tex`, `docs/group_meeting_4slides.pptx`, and Overleaf zips.


---

## Rev1203 阶段 0 追踪记录（2026-12-03，遵循 `docs/REVISION_PLAN_FOR_AGENT_20261203.md`）

| 任务 | 分支 | 状态 | GPU / 命令 | 输出路径 | 结论摘要 |
|---|---|---|---|---|---|
| **T0.1** 评测协议审计 | `rev1203/T0.1` | ✅ DONE (14:21 CST, `1475.8s`) | GPU 1 (`GPU-1a3a5c22-...`), `scripts/rev1203_t01_eval_protocol_audit.py` | `results/rev1203_eval_audit/t01_eval_protocol_audit_summary.json`, `results/rev1203_eval_audit/t01_step6b_bs_repro.json`, `docs/EVAL_PROTOCOL_AUDIT.md` | 精准复现 `27.33%` (Suite A) 与 `45.67%` (Step 6B `bs=8`) / `47.33%` (Step 7C)；定位三大原因（chat-template 致 Base 91.7% 坍缩 A `+8.89 pp`、显式指令 prompt `+8.67 pp`、300 题子集+512 截断）；确认 4 模型全量 900 题排序不变（`FFT 63.11 > LoRA 58.78 > PD-GeoBA 56.78 > Base 44.89`）但 Suite A 虚增增益 `+11.5 pp`；确认附录 C 仍用 512 截断数；待作者决定统一协议 |
