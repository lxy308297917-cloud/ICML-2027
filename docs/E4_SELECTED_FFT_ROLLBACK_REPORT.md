# E4 核心层 vs 外层块回滚实验报告（选定 FP32-Master FFT：`sw_fft_lr1e5_s500`）

- 更新时间：2026-12-05 01:02:17 CST | 数据真源：`results/rev1204_e4_selected_fft/e4_selected_fft_rollback_summary.json`
- 基准 FFT checkpoint：`/data1/lixiaoyang/checkpoints/rev1204_fft_lr_sweep/sw_fft_lr1e5/step_500`（由 Task 3 事前锁定目标语言 dev 规则选定）
- 评测协议：`EVAL_RULES.md` V2（`eval_unified_v2.py`，`clip=0`，Belebele-SW 900 / G-MMLU-SW 14,042 / SIB-SW 204）+ 锁定 EN3（GSM8K 1,319 / IFEval 541 / HumanEval+ 164）。

## 1. 回滚对照总表

| 配置 | 回滚块 | Belebele-SW | G-MMLU-SW | SIB-SW | GSM8K | IFEval | HE+ | **EN3** | clip |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Base (`Qwen3-4B`)** | 全部 | 44.67 | 32.19 | 66.18 | 84.08 | 79.11 | 76.22 | **79.80** | 0 |
| **选定 FFT (`sw_fft_lr1e5_s500`)** | 无 | 63.56 | 39.01 | 77.45 | 79.15 | 71.16 | 67.68 | **72.66** | 0 |
| **核心回滚（Rollback B12–23）** | B12–23 (12层) | **60.89** | **38.05** | **77.45** | 84.99 | 79.67 | 70.12 | **78.26** | 0 |
| ↳ Δ (核心回滚 − 选定 FFT) | — | -2.67 | -0.96 | +0.00 | +5.84 | +8.51 | +2.44 | **+5.60** | — |
| **外层回滚（Rollback B0–11+B24–35）** | B0–11, B24–35 (24层) | **47.11** | **34.13** | **62.25** | 77.56 | 73.75 | 66.46 | **72.59** | 0 |
| ↳ Δ (外层回滚 − 选定 FFT) | — | -16.45 | -4.88 | -15.20 | -1.59 | +2.59 | -1.22 | **-0.07** | — |
