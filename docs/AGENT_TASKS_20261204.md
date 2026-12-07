# Agent 任务单（2026-12-04）

> 背景文档：`docs/DECISION_LOG.md`（2026-12-04 01:30 条）、`docs/METHOD_DESIGN_AND_SCHEDULE_20261204.md`。
> 通用规则不变：`results/` 与 `eval_runs*/` 只读（新结果写入新目录）；不编造数字，未完成写 TBD；每个任务在自己的分支上做、开 PR，不合并；遇到【需作者决定】即停；报告只写数字与事实。所有选择题评测只用 V2 协议（`EVAL_RULES.md`）。

## 优先级与 GPU 安排

只有一张卡时按此顺序：**R0 → MA → R1 → M1–M3 → R2 → 其余**。MA 与 M1–M3 都是 LoRA 200 步，可插在 R1 各个训练之间。CPU 任务（P1）随时可做。

---

## R0：全参训练精度修复与探针（最高优先，分支 `rev1204/R0-fp32-master`）

1. 修改全参训练路径，使其为 bf16 计算 + fp32 主权重：权重更新在 fp32 上完成，再拷回 bf16。**做法：在现有的手动分块 CPU-offload AdamW 里，为每个分块增加一份 CPU 上的 fp32 主权重**（初始化时从底座 bf16 权重转为 fp32 拷贝一次；常驻 CPU 内存，约 16 GB）。每步：
   ```python
   # 现在（错误）：after = w[sl].float() + update ;  w[sl].copy_(after.bfloat16())
   # 改为：
   master[k] += update                      # 在 fp32 主权重上累积（含 weight decay）
   w[sl].copy_(master[k].bfloat16())        # 只把结果转成 bf16 给前向/反向用
   ```
   - 梯度仍由 bf16 前向/反向得到，转成 fp32 后再进 Adam，这部分不用改。
   - NS-FFT：零空间投影作用在 fp32 的 update 上，再加到 master 上，不要在 bf16 权重上做差。
   - MoFO：只更新被选中坐标的 master，其余 master 不变。
   - EWC / L2 / LwF 的正则项梯度照常加入梯度，不用改。
   - 7 个训练共用这一段优化器代码时，抽成一个公共函数，各脚本调用同一份实现。
   - 不用 DeepSpeed 重写训练循环，也不用 Kahan / 随机舍入；若实测每步慢 1.5 倍以上，停下报告【需作者决定】。
2. 涉及的 7 个训练：FFT、MoFO、LwF-KL FFT、Self-Replay FFT、EWC FFT、PD-GeoBA-Full、NS-FFT V1。确认它们共用的训练代码路径，逐个列出需要改的位置。
3. 探针（FFT 配置，26 步，种子 42），三条都通过才能进入 R1：
   - (a) 与底座逐位相同的可训练参数比例 < 5%（修复前为 85.18%）；
   - (b) fp32 主权重的 ΔW 与 bf16 写回后的 ΔW 的相对误差 < 1%；
   - (c) NS-FFT 的保护子空间泄漏 < 1%（修复前约 20%）。
4. 报告：改动的文件与行号、探针三项数字、单步耗时（修复前 vs 修复后）、一个 500 步训练的预计时间、峰值显存与 CPU 内存。

## MA：只对齐的小实验（分支 `rev1204/MA-align-pilot`，可与 R0 并行）

规格见 `docs/AGENT_TASKS_20261203_NIGHT.md` 中 MA 一节，补充：
- 英语基 V_E：第 12 层输入（`hidden_states[12]`），句子平均、去均值，k=32；校准文本为英语数学 64 + 指令 64 + **代码 64** 条；训练中固定。
- 对齐量 E_32 = tr(P_E Σ̃_T)/tr(Σ̃_T)，Σ̃_T 由当前 batch 中 SW 样本的入口表示去均值得到；L = L_SFT + λ(1 − E_32)。
- 设置：全层 LoRA（r=64，与 `baseline_lora_r64_all36` 相同的超参），200 步，λ ∈ {0, 0.1, 1}；λ=0 即 M0。
- 记录：每 20 步的 L_SFT、E_32（训练 batch）；训练后在 FLORES SW 上的逐层 O32 曲线（与底座对比）；V2 评测 Belebele-SW、SIB-SW、G-MMLU-SW、EN3。
- 关口 A：报告 MA 相对 M0 的 Belebele-SW / SIB-SW 变化与 EN3 变化，不做判断，由作者决定是否进入 M1–M3。

## R1：7 个全参训练用正确精度重跑（分支 `rev1204/R1-fft-rerun`，R0 通过后）

- 超参与原训练完全相同（数据、步数、lr、调度、种子），唯一变量是精度。运行 ID 加后缀 `_fp32m`，旧结果不删、不覆盖。
- 顺序：FFT → MoFO → EWC FFT → LwF-KL FFT → Self-Replay FFT → NS-FFT V1 → PD-GeoBA-Full。
- 每个训练完成后跑 V2 全套评测（Belebele、G-MMLU、SIB、XNLI×3、TyDiQA、GSM8K、IFEval、HE+），追加到第 1 档总表（新行，不改旧行）。
- 报告：新旧两行对照（EN3 与 SW 各指标），以及 500 步后与底座逐位相同的参数比例。

## M1–M3：保护与对齐的 2×2（分支 `rev1204/M-protect-align`，关口 A 通过后）

- M1：冻结 B12–23，其余层 LoRA；M2：M1 + E_32 对齐（λ 取 MA 中较好的值）；M3：M1 + 余弦对齐（第 12 层输入的 SW 句子表示与英语均值方向的余弦，不去均值）。
- 均为 LoRA 200 步，评测同 MA。报告四者（M0、M1、M2、M3）对照表。

## R2：依赖全参的分析复测（分支 `rev1204/R2-fft-recheck`，R1 完成后）

1. E4 回滚：FFT 与 MoFO 的核心回滚、外层回滚（含之前未完成的 `mofo_outer`）。
2. T0.2：EN-FFT 用正确精度重跑并评测。
3. 关卡 1 的 FFT-AdamW 200 步部分重测（脚本 `scripts/gate1_interference_vs_overlap.py`）。
4. 核对第 1 档总表 `*_mid_rollback` 行与 E4 回滚结果的差异（Belebele 差 0.5–1 pp）：二者是否同一批 checkpoint、同一回滚区间。

## P1：第 3 章数字补全（CPU，分支 `rev1204/P1-ch3-finalize`）

1. MEXA“各层最大”按原论文在**全部层**上重算（当前脚本 `interior_peak` 排除首尾各 2 层）。
2. O32 在 B12–23 上的平均：四个基准分别的 r、ρ、偏相关，写入 `results/paper_numbers_v2/ch3_metric_correlations.csv` 的新行。
3. SVCCA、PWCCA 与协方差子空间距离（Chang et al. 2022 / Shah et al. 2024 的做法）在同一 19 种语言上的相关。

## 之后（GPU 空闲时）

- E3：17 个微调模型（全参组用 `_fp32m` 版本）微调前后各层 O32 变化 vs 目标语言提升，控制权重变化幅度。
- 子空间基线实现：GPM / Adam-NSCL（全参 + LoRA）、LoRA-Null、CorDA（peft 0.18.1 原生）。先只写代码与 20 步冒烟测试，等方法定型后统一跑。
- 多家族：Llama-3.1-8B-Instruct 按 V2 跑第 3 章（19 语诊断 + 相关表）。
