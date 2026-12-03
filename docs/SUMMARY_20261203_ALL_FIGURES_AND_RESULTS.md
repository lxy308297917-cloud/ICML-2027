# 2026-12-03 全天实验结果、图表与文档总索引

- **汇总时间**：2026-12-03 23:03 CST
- **唯一评测准则**：`EVAL_RULES.md`（Protocol v2：选择题纯文本显式指令、单 token 选项 logprob、`max_length=8192`、严格 `n_clipped=0`、`bs=1`、`bf16`、`seed=42`、全部题目，XNLI 为全量 5,010×3 循环换位均值；生成题保持 chat template、`enable_thinking=False`、贪心解码）。
- **第 3 章唯一相关系数真源**：`results/paper_numbers_v2/ch3_metric_correlations.csv`（4 基准均已 100% 全量零截断，含 Global-MMLU `es/id/te/ha` 从 HuggingFace `CohereForAI/Global-MMLU` 补齐的全量 14,042 题）。

---

## 1. 全天已推送分支与待建/待合并 PR 总表

| 分支 | 内容 | 关键 MD 报告 | 关键 PNG 图表 | JSON / CSV 真源 | GitHub PR 状态 / 链接 |
|---|---|---|---|---|---|
| `rev1203/T0.3` | 10k 统计检验工具（paired bootstrap / Fisher-z / Steiger） | — | — | `results/rev1203_stats/t03_stats_verification.json` | 已合并（PR #4） |
| `rev1203/eval-rules-v2` | 永久 `EVAL_RULES.md`、v2 评测器与防错表格脚本 | `EVAL_RULES.md` | — | `configs/eval_protocol_v2.yaml` | 已合并（PR #5） |
| `rev1203/T0.1` | 评测协议三口径审计（Suite A / 6B / 7C / lm-eval） | `docs/EVAL_PROTOCOL_AUDIT.md` | — | `results/rev1203_eval_audit/t01_eval_protocol_audit_summary.json` | 待合并（PR #6） |
| `rev1203/gate1-f` | Attention Sink 因果消融（5 模型 × 19 语） | — | `results/gate1/fig_sink_ablation_rawcos.png` | `results/gate1/sink_ablation_rawcos.json` | 待合并（PR #7） |
| `rev1203/gate1-ae` | 关卡 1 A–E（Qwen3-4B + SW 一阶干扰漂移 vs M1–M5/B1–B3） | `docs/GATE1_REPORT.md` | `results/gate1/fig_gate1_qwen3_4b_sw.png` | `results/gate1/gate1_qwen3_4b_sw.json` | 待合并（PR #8） |
| `rev1203/T0.2` | 英文 Bactrian-X 8k 对照（EN-FFT & EN-LoRA EN3 + Belebele-EN） | `docs/T02_EN_CONTROL_REPORT.md` | — | `results/rev1203_en_control/t02_en_control_summary.json` | 待合并（PR #9） |
| `claude/docs-sync-20261203` | 第 1–4 章叙事定稿、决策记录、交接文档与夜间任务规格 | `docs/00_START_HERE.md`, `docs/PAPER_NARRATIVE_CH1-4_20261203.md`, `docs/DECISION_LOG.md`, `docs/HANDOFF_STATUS_AND_METHOD_20261203.md`, `docs/AGENT_TASKS_20261203_NIGHT.md` | — | — | 待合并（PR #10） |
| `rev1203/C1C2-ns-audit` | 零空间 V1 审计（C1 SW 梯度删除率与代码覆盖 + C2 bf16 泄漏） | `docs/C1C2_NULLSPACE_AUDIT_REPORT.md` | `results/rev1203_c1c2/fig_c1c2_nullspace_audit.png` | `results/rev1203_c1c2/c1c2_nullspace_audit.json` | [创建 PR](https://github.com/lxy308297917-cloud/ICML-2027/pull/new/rev1203/C1C2-ns-audit) |
| `rev1203/E2-length-weighting` | E2 跨语言/句内句长检验 + V2 全量 14,042 加权表 | `docs/E2_LENGTH_AND_WEIGHTING_REPORT.md` | `results/rev1203_e2/fig_e2_length_and_weighting.png` | `results/rev1203_e2/e2_length_and_weighting.json` | [创建 PR](https://github.com/lxy308297917-cloud/ICML-2027/pull/new/rev1203/E2-length-weighting) |
| `rev1203/E1-mexa-neuronxa` | E1 MEXA/NeuronXA/简单对照 + 第 3 章统一真源表 + 全套 V2 图 | `docs/E1_MEXA_NEURONXA_REPORT.md`, `docs/DIAG_19LANG_UNIFIED_V2_20261203.md`, `results/paper_numbers_v2/ch3_metric_correlations.md` | `results/rev1203_e1/fig_e1_layerwise_curves.png`, `results/rev1203_unified_eval/diag_19lang/fig_v2_multibench_{3x4,4x4,4panel_avg,bar,combined_summary}.png` | `results/paper_numbers_v2/ch3_metric_correlations.csv`, `results/rev1203_e1/e1_mexa_neuronxa_results.json`, `results/rev1203_unified_eval/diag_19lang/table1a_old_vs_new_comparison.json` | [创建 PR](https://github.com/lxy308297917-cloud/ICML-2027/pull/new/rev1203/E1-mexa-neuronxa) |
| `rev1203/summary-figs-docs-20261203` | 本次补齐未提交 PNG 与总结 MD（清单、看板图、v2 2×4 图、总索引） | `docs/SUMMARY_20261203_ALL_FIGURES_AND_RESULTS.md`, `docs/TIERED_CHECKPOINT_MANIFEST_20261203.md` | `results/rev1203_unified_eval/diag_19lang/fig1a_multibench_v2.png`, `results/rev1203_unified_eval/fig_today_20261203_dashboard.png` | `results/rev1203_unified_eval/t01b_regression_and_cyclic_summary.json` | [创建 PR](https://github.com/lxy308297917-cloud/ICML-2027/pull/new/rev1203/summary-figs-docs-20261203) |

---

## 2. 已完成核心数字一览（全部可追溯至上述 JSON/CSV）

1. **Attention Sink 因果消融（Gate1-F，5 模型 × 19 语）**：原始 Raw Cosine 峰值 `≥0.95` 占 `94/95`；减去 1D sink 投影后降至 **`0/95`**，仅去 top-3 坐标轴在 Qwen2.5-1.5B (`14/19`)、Mistral-7B (`7/19`)、Llama-3.1-8B (`5/19`) 仍残留平台。
2. **E2 句长检验（Qwen3-4B，19 语 × 256 句）**：
   - 跨语言 `Raw Cosine 峰值 vs fertility`：`r = -0.9002`（`ρ = -0.9193`），对照 `O_32 vs fertility` 为 `r = -0.3383`（$p=0.157$）。
   - 句内 B6 `r(Raw Cosine, T)` 在 **19/19 语显著负相关**（均 `-0.7525`，范围 `[-0.947, -0.505]`），减去 1D sink 后在 **19/19 语反转为正**（均 `+0.4706`，负显著 `0/19`）。
   - 加权对比表（V2 全量 4 基准 `r / ρ / par`）：`O_1 0.365 / 0.475 / 0.326`、`CKA(σ⁴) 0.365 / 0.476 / 0.333`、`√CKA(σ²) 0.255 / 0.485 / 0.059`、`Log 0.938 / 0.908 / 0.967`、**`O_32 0.958 / 0.917 / 0.974`**。
3. **E1 第 3 章统一相关表（V2 全量零截断，含 Global-MMLU 8 语全量 14,042 题）**：
   - 4 基准均值 `r / ρ / partial r`：`Raw Cosine 0.4140 / 0.7004 / 0.5586`、`Linear CKA 0.7195 / 0.7227 / 0.7084`、`Centered Cosine 0.8257 / 0.7705 / 0.8499`、**`O_32 parallel 0.9581 / 0.9171 / 0.9735`**（3 主基准 `0.9598 / 0.9349 / 0.9829`；Belebele `0.9755`、G-MMLU 14k `0.9894`、SIB `0.9144`、XNLI `0.9530`）。
   - MEXA 原版（peak `0.8455` / mean `0.7952`）、去均值（`0.9475 / 0.9570`）；NeuronXA-NASCA 原版（mean `0.8954` / peak `0.9585`）、去均值（`0.9666 / 0.9168`，B6–B30 高中资源饱和于 `0.98–1.00`）；NeuronXA-NAVCA 原版（`0.8235 / 0.9330`）、去均值（`0.9695 / 0.9158`）。
   - 简单对照：`-Fertility 0.2562`、`Base logprob/tok 0.4268`、`Base logprob/char 0.7552`。
4. **T0.2 英文对照**：`EN-FFT 8k` 得 `EN3 67.30 (-12.50 pp)`，`EN-LoRA 8k` 得 `EN3 68.20 (-11.60 pp)`（低于 SW 的 `71.33 / 71.14`），Belebele-EN 升至 `90.67% / 90.44%`（vs Base `89.67%`）。
5. **Gate1-AE（Qwen3-4B + SW）**：`step0_grad_pred` vs `FFT-SGD 50` 达 `mean7 = +0.8096`；`M5_E32` 在 `FFT-SGD 50 (+0.618)` 与 `LoRA 50 (+0.644)` 达标；但 `FFT-AdamW 200` 上 7 模块最高 `M2_k64 = +0.543`（注意力 4 投影 `M2_k16 = +0.715`，MLP 仅 `+0.292`），`LoRA-AdamW 200` 全部 `<0.44`。
6. **C1 / C2 零空间 V1 审计**：
   - `space-v3/rows.jsonl` 为 64 math + 64 instruction，**0 条显式代码样本**；核心区段 HumanEval+ 代码保护覆盖率仅 `0.437`（比 GSM8K `0.598` / IFEval `0.594` 低 ~16 pp）。
   - 核心 B19（`k=192`）SW 实际梯度在 `q/k/v` 被删 **`91.3% / 92.7% / 94.6%`**（7 投影均值 `79.0%`）。
   - NS-FFT V1 理想 fp32 泄漏 `0.00003`，写回 bf16 后实际泄漏升至 **`19.6%–22.3%`**（max `31.2%`），且 **`93.7%–96.4%`** 的投影更新被 bf16 舍为 0；NS-LoRA V1（`peft 0.18.1`）全部 252 个 `lora_A/B` 均为 `float32`。

---

## 3. 进行中任务（完成后将分别推送至各自独立分支）
- `rev1203/T0.1b`：第 1 档 23 模型 V2 重测（GPU 3 最后 1 组 `s9_ns_uniform_ae_lora` 收尾中）。
- `rev1203/E4-rollback-v2`：FFT / LoRA-All36 / MoFO 中层（B12–23）与外层（B0–11, B24–35）回滚 V2 + EN3（GPU 1 & GPU 2 并行中；`fft_mid_b12_23` 已锁定：`Bel 62.67%`, `G-MMLU 37.72%`, `SIB 77.94%`, `EN3 80.27`）。
- 随后按顺序推进 `rev1203/E3-postsft-o32-v2` 与 `rev1203/MA-align-pilot`（做完 MA 停下等待指示）。
