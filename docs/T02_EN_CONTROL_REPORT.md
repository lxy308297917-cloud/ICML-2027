# T0.2 英文 Bactrian-X 对照实验报告

- **日期**：2026-12-03
- **依据规格**：`docs/REVISION_PLAN_FOR_AGENT_20261203.md`（阶段 0 · T0.2）
- **脚本**：`scripts/rev1203_t02_en_control.py`
- **主汇总 JSON**：`results/rev1203_en_control/t02_en_control_summary.json`
- **逐任务评测 JSON**：
  - `results/rev1203_en_control/eval/en_fft_8k/parsed_scores.json`
  - `results/rev1203_en_control/eval/en_lora_r64_all36_8k/parsed_scores.json`
  - `results/rev1203_en_control/belebele_en/runs/qwen3_4b_base/summary.json`、`en_fft_8k/summary.json`、`en_lora_r64_all36_8k/summary.json`（Protocol v2，`max_length=8192`，`clip=0`）
- **Checkpoint 路径**：`/data1/lixiaoyang/checkpoints/rev1203_en_control/{en_fft_8k, en_lora_r64_all36_8k}`

---

## 1. 实验设计与关键数据说明

- **数据严格对齐**：从 Bactrian-X `en` 部分按完全相同的指令 ID 与 `order.json` 顺序抽取 8,000 条样本（6,250 条 Alpaca + 1,750 条 Dolly），与 SW 8k 主实验逐条配对。
- **超参严格一致**：`Qwen3-4B`、500 步、seed 42；`en_fft_8k`（`lr=5e-5`, `wd=0.01`, 训练耗时 `4350.91s`）、`en_lora_r64_all36_8k`（`r=64`, All-36 全部 7 线性投影, `lr=1e-4`, `wd=0.0`, 训练耗时 `2397.92s`）；总监督 token 数 `1,029,699`（总输入 `1,413,657`）。
- **评测口径严格一致**：
  - 生成题 EN3（GSM8K / IFEval / HumanEval+）：与主实验完全相同的评测脚本与解码配置（chat template、`enable_thinking=False`、贪心解码）。
  - 选择题 Belebele-EN：遵守永久规则 `EVAL_RULES.md`，调用 `scripts/eval_unified_v2.py` + `configs/eval_protocol_v2.yaml`（全量 `n=900`、`max_length=8192`、`clip=0`、`bs=1`、`bf16`）。
- **必须明示的数据混杂因素（Caveat）**：
  - Bactrian-X 的英文子集使用的是**原始 Alpaca / Dolly 回答**（人类或早期 text-davinci-003 风格，篇幅短、指令遵循格式与 Qwen3-4B 后训练风格差异大），而 SW 8k 使用的是 **`gpt-3.5-turbo` 生成的回答**。因此 EN 与 SW 之间不仅存在语言差异，还存在回答来源/风格与 Qwen3-4B 分布距离的差异。

---

## 2. 实验结果汇总

所有数字均直接来自 `results/rev1203_en_control/t02_en_control_summary.json`：

| 模型 / 实验组 | GSM8K | IFEval | HumanEval+ | **EN3 均值** | **ΔEN3 vs Base** | Belebele-EN (v2, `n=900, clip=0`) |
|---|---:|---:|---:|---:|---:|---:|
| **Qwen3-4B Base**（参考） | 84.08 | 79.11 | 76.22 | **79.80** | 0.00 pp | **89.67%** (`slotA 25.4%`) |
| **SW-FFT 8k**（参考） | 77.41 | 71.35 | 65.24 | **71.33** | **-8.47 pp** | TBD（第 1 档另评 SW） |
| **SW-LoRA All36 8k**（参考） | 78.62 | 70.79 | 64.02 | **71.14** | **-8.66 pp** | TBD |
| **EN-FFT 8k（本对照）** | **77.79** (-6.29) | **61.92** (-17.19) | **62.20** (-14.02) | **67.30** | **-12.50 pp** | **90.67%** (+1.00 pp, `slotA 25.4%`) |
| **EN-LoRA All36 8k（本对照）** | **77.26** (-6.82) | **62.11** (-17.00) | **65.24** (-10.98) | **68.20** | **-11.60 pp** | **90.44%** (+0.77 pp, `slotA 25.7%`) |

---

## 3. 核心解读与对论文叙事的影响

1. **触发现行修改计划的硬决策线（`EN3 降幅 ≥ 5 pp`）**：
   - `EN-FFT 8k` 的 EN3 下降 **`-12.50 pp`**，`EN-LoRA All36 8k` 下降 **`-11.60 pp`**，两者不仅远超 `5 pp` 阈值，甚至**比对应的 SW 微调（`-8.47 pp / -8.66 pp`）掉得更多**。
2. **拆解三个子基准的来源**：
   - **IFEval 是 EN 对照多掉 ~9 pp 的主要来源**：`EN-FFT (-17.19 pp)` / `EN-LoRA (-17.00 pp)` 远大于 `SW-FFT (-7.76 pp)` / `SW-LoRA (-8.32 pp)`，高度吻合“原始 Alpaca/Dolly 回答比 gpt-3.5 回答更偏离现代指令遵循格式”的混杂因素。
   - **但排除 IFEval，仅看数学与代码（GSM8K + HumanEval+）**：EN 对照仍大幅遗忘（`EN-FFT: -6.29 / -14.02`，均值 `-10.16 pp`；`EN-LoRA: -6.82 / -10.98`，均值 `-8.90 pp`），与 SW 微调（`SW-FFT: -6.67 / -10.98`，均值 `-8.83 pp`；`SW-LoRA: -5.46 / -12.20`，均值 `-8.83 pp`）**量级完全相当**。
   - **Belebele-EN（英文阅读理解选择题）反升不降**：`EN-FFT` 提升至 `90.67% (+1.00 pp)`，`EN-LoRA` 提升至 `90.44% (+0.77 pp)`，说明英文 SFT 并未破坏基础英文阅读理解，受损的集中在**生成式推理、代码与格式遵循能力（EN3）**。
3. **对论文叙事的直接影响**：
   - **不能再将 SW 8k 上的 EN3 遗忘描述为“多语言微调独有的跨语言遗忘”**；其中相当大一部分（至少与 SW 同量级）来自 **off-policy SFT 本身的分布漂移**。
   - 值得注意的是，从几何视角看，英文对英文的子空间重合度本身就是 $O_k = 1.0$（最大重合），因此 off-policy 英文 SFT 会直接覆盖英语推理/代码/格式子空间；但这同时要求论文如实区分“off-policy SFT 分布漂移”与“跨语言迁移/干扰”，不能将 EN3 遗忘归因于纯跨语言效应。

---

## 4. 【需作者决定】叙事定性

按 `docs/REVISION_PLAN_FOR_AGENT_20261203.md` T0.2 决策分支，当前结果已明确落入 `EN3 降幅 ≥ 5 pp` 分支，需作者拍板：
- **选项 1（推荐，诚实收窄叙事）**：在论文中明确承认 EN3 遗忘包含显著的 off-policy SFT 分布漂移（引用 T0.2 对照及 Alpaca/Dolly 回答差异说明），把核心主张收窄为“**低资源多语言适配中，残差流/子空间几何如何刻画跨语言能力（$O_{32}$ + Attention Sink）与追踪英文能力漂移（答案位漂移 $d_\ell$）**”，不再宣称遗忘是“多语言特有”。
- **选项 2（补做更干净的英文同源对照）**：若希望彻底剥离“Alpaca/Dolly vs gpt-3.5-turbo”回答风格差异，可额外用 `gpt-3.5` 或 `Qwen3-4B` 自生成回答构造 8k 英文对照（需新增训练与评测预算，约 2–3 小时）。
