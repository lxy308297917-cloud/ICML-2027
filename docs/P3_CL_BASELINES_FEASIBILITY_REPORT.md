# P3 可行性调研报告：子空间 / 正交类持续学习方法基线（只调研，不训练）

> 日期：2026-12-04
> 目标设置：`Qwen3-4B`（36 层 × 7 线性投影 `q/k/v/o/gate/up/down`）、Bactrian-X SW 8k（500 步，`bs=16`，`lr=1e-4`，`seed=42`，与 `LoRA-All36 r=64, alpha=128` 相同超参）、单卡 24GB 显存（RTX 3090/4090 级）；评测按 `EVAL_RULES.md`（V2 `Belebele-SW` / `G-MMLU-SW` / `SIB-SW` + `EN3`）。
> 已有经典 CL 基线（同协议 V2 已就绪）：`L2-SP LoRA`、`EWC (Diagonal Fisher) LoRA`、`LwF-KL LoRA`、`Self-Replay LoRA`（及对应 FFT 变体）。

## 1. 四个候选子空间 / 正交类 CL 基线总览

| 方法（出处） | 官方代码 | 所需英语 / 校准数据 | 预计单卡 24GB 时长（校准 + 500 步训 + V2/EN3 评） | 与我们设置的匹配度与关键不匹配点 | 推荐度 |
|---|---|---|---|---|---|
| **GPM / Adam-NSCL**（Saha et al., ICLR 2021 / Wang et al., CVPR 2021） | `sahagobinda/GPM`、`ShipengWang/Adam-NSCL`（原生为 CNN/MLP 视觉任务，需移植到 LLM LoRA） | 英文校准前向激活 $X_{\text{EN}}$（如 128–512 条英文指令/代码/数学样本，构造各层输入协方差 $X X^\top$ 与主子空间基 $V_k$；**本地已有同类脚本 `step9c_extract_en_input_subspaces.py`**） | 校准 ~10 min（若扩展为含代码样本的平衡集）+ LoRA 训练 ~35–45 min + V2/EN3 评测 ~35 min ≈ **1.4–1.5 小时** | **高度匹配单次适应（Base→SW）**。差异与注意：① 原论文对全权重梯度投影，在 LoRA 上需明确等价形式：对 $A$ 的梯度/更新右乘 $(I - V_k V_k^\top)$（保证 $\Delta W X_{\text{EN}} = B (\Delta A X_{\text{EN}}) = 0$，且需在 AdamW 之后投影，避免 AdamW 逐坐标缩放破坏正交性——我们已有 `step9c_train_nullspace.py` 的现成验证）；② **校准集覆盖必须含代码类样本**（C1 已证实仅 math+inst 的 `space_v3` 对 HumanEval+ 覆盖率仅 43.7%）；③ GPM 用固定能量阈值 $\epsilon_{\text{th}}$（如 0.95/0.97），在 Qwen3-4B 高维（$d=2560, d_{\text{ff}}=9728$）下易选出极大 $k_l$，导致 SW 梯度删除 >90%（与 C1 发现相同），需要报告阈值/秩的敏感性。 | **高（首选；且与 V1 零空间对照最直接）** |
| **LoRA-Null**（Tang et al., AAAI 2025 / arXiv:2410.02116） | `HungerPWAY/LoRA-Null`（官方 LLM 代码，基于 PyTorch / HuggingFace / PEFT） | 少量英语校准样本（原论文用 256 条通用英文/QA 样本收集各层输入激活 $X$ 并做 SVD，将 $W_0$ 投影到 $X$ 的零空间后再 SVD 初始化 $A, B$） | 激活收集 + 252 矩阵 SVD 校准 ~15–25 min（$d_{\text{ff}}=9728$ 的 `down_proj` 需 FP32 SVD，可逐层释放显存）+ LoRA 训练 ~25–30 min（仅训 $B$ 时更快）+ V2/EN3 评测 ~35 min ≈ **1.3–1.5 小时** | **高度匹配单次 Base→SW 适应**。差异与注意：① **与 `LoRA-All36` 超参差异**：LoRA-Null 冻结初始化在激活零空间内的 $A$（仅训练 $B$），可训参数量减半（约 `LoRA-All36` 的 50%），且初始 $B A \ne 0$ 需从 $W_0$ 扣除残差 $W_{\text{res}} = W_0 - B_0 A_0$ 以保证 $t=0$ 输出严格等价底座；② 同样高度依赖英文校准集是否覆盖 math + inst + code，且需决定零空间截断秩（或最小奇异值阈值）——若秩设错会导致 $A$ 落在噪声维或覆盖不足。 | **高（首选；LLM 原生、实现清晰、零训练期投影开销）** |
| **CorDA (KPM)**（Yang et al., NeurIPS 2024） | `iboing/CorDA`；**且已原生集成进本机环境 `peft==0.18.1`**（`peft.tuners.lora.config.CordaConfig` + `preprocess_corda`，已验证可导入） | 英文校准数据（KPM 知识保留模式：原论文用 256 条 TriviaQA / NQ 等问答样本收集输入协方差 $C = X X^\top$，做上下文导向 SVD 分解 $W_0 C = U \Sigma V^\top$，将**最小 $r$ 个奇异分量**作为可训 LoRA $A,B$，其余主分量冻结在残差权重 $W_{\text{res}}$ 中） | 协方差收集 + 252 矩阵 SVD 校准 ~15–25 min（`preprocess_corda` 支持缓存 `covariance_file`/`cache_file`）+ LoRA 训练 ~30 min + V2/EN3 评测 ~35 min ≈ **1.3–1.5 小时** | **高度匹配单次 Base→SW 适应，且工程零风险**。差异与注意：① KPM 模式下 $A, B$ 均参与标准 AdamW 训练，**完全复用 `LoRA-All36` 超参（$r=64, \alpha=128, \text{lr}=1\text{e-}4$）**；② 因为训练过程中不强制冻结 $A$，理论上更新可能缓慢漂出最小奇异子空间（保护力弱于硬投影 GPM / 冻结 $A$ 的 LoRA-Null，但可塑性通常更强）；③ 同上，校准数据建议用与其余方法一致的均衡英文集（如 256 条 math + inst + code，或额外对照原论文标准 QA 校准集）。 | **最高（本机 PEFT 原生支持，1.5h 内可落盘）** |
| **InfLoRA**（Liang & Li, CVPR 2024） | `liangyanshuo/InfLoRA`（官方代码基于 ViT + `timm` 的多任务图像分类，**无官方 LLM / HuggingFace 适配**） | 原方法**不需要外部英文数据**，但需要**旧任务的输入激活 / 双梯度空间**（在任务 $t=1,2,\dots$ 序列训练时，从任务 $1\dots t-1$ 的训练数据构建累计干扰子空间，再为新任务 $t$ 在正交补空间里用 SVD 构造并冻结新任务的 $B_t$，只训 $A_t$） | 若改写适配到 Qwen3-4B（把“底座英文能力”视作伪任务 0，用英文校准集构建初始双梯度空间）：代码移植 ~0.5 天 + 校准 ~15 min + 训练 ~30 min + 评测 ~35 min ≈ **1.3 小时 GPU + 移植风险** | **与我们的单次 Base→SW 场景存在根本设置不匹配（类似 O-LoRA）**：① InfLoRA 原生面向多任务顺序 CL（任务 $1\to 2\to \dots \to T$，依赖前序任务训练数据与任务 ID 序列）；在我们的主设定（预训练底座 $\to$ 单一目标语言 SW 8k）中**不存在“任务 0 训练集”**；② 若强行用英文校准样本替代“任务 0”构造冻结 $B_t$，在单任务退化下其数学结构与 **LoRA-Null** 几乎重叠（均为用校准激活 SVD 构造并冻结一侧低秩矩阵，仅训练另一侧），且缺乏官方 LLM 实现，审稿人可能质疑魔改忠实度；③ 仅在论文的**多语言顺序 CL 扩展实验（如 SW $\to$ AR $\to$ BN 序列）**中，InfLoRA / O-LoRA 才具有原生适用性。 | **低（单语言主表不建议；仅在多语言顺序 CL 场景适用）** |

## 2. 不适用方法简注（供正文/附录说明）
- **O-LoRA**（Wang et al., EMNLP 2023）：通过正交正则 $\sum_{i<t} \|A_i^\top A_t\|_F^2$ 约束新任务 LoRA 与旧任务 LoRA 正交，前提是旧能力由 LoRA 参数承载。我们的主设定中英语能力位于预训练底座权重 $W_0$ 内，不存在“英语旧任务 LoRA”，因此不适用于单次 Base→SW 主表（仅适用于多语言顺序微调扩展）。
- **InfLoRA** 同理：在单次 Base→SW 设定中无旧任务训练集，强行改用校准集后会退化为 LoRA-Null 的近似变体。

## 3. 统一公平对比建议（待作者决定）

若要在方法主表中补齐“子空间 / 正交类 CL”基线，建议优先实现以下 **3 个与单次 Base→SW 设定天然匹配的方法**，并严格统一英文校准集（避免不同基线因校准集是否含代码而产生不公平偏差）：

1. **CorDA (KPM)**：直接调用本机 `peft==0.18.1` 的 `CordaConfig(corda_method="kpm")`；最省时、零魔改争议。
2. **LoRA-Null**：按官方 `HungerPWAY/LoRA-Null` 逻辑实现，冻结激活零空间初始化的 $A$、仅训练 $B$，残差扣除 $W_{\text{res}} = W_0 - B_0 A_0$。
3. **GPM / Adam-NSCL（LoRA 适配版，或均匀秩版）**：基于统一校准集计算各层输入主子空间，在 AdamW 后对 $A$ 的更新做正交投影（可同时作为与我们层级自适应方法的直接消融对照）。

- **总 GPU 预算估算**：3 个基线 × 1.4 小时 ≈ **4.2 GPU 小时**（双卡并行约 **2.1 小时**即可全部训练并完成 V2 + EN3 评测）。
- **【需作者决定】**：
  1. 是否批准只实现 **CorDA (KPM)、LoRA-Null、GPM/Adam-NSCL** 三者，跳过 **InfLoRA / O-LoRA**（并在论文中注明不适用原因）？
  2. 英文校准集是否统一采用 **256 条均衡英文样本（含 math + instruction + code，例如 GSM8K / IFEval 风格指令 / 代码提示，而非仅 `space_v3` 的 math+inst）**？
  3. 是否等到 MA 对齐小试跑结果出来、方法路线定稿后再统一启动这些基线训练？
