# Multilingual Fine-Tuning + Continual Learning（ICML 2027 活文档）

> **版本**：`v2.0`（2026-11-29 11:05 CST：**Step 5 ICML 2027 Spotlight/Oral 级终极深化与英文论文投稿包 100% 收官！** 新增：① 定理 1 经验 Lipschitz 上界直接实证（$L_{\mathcal{C}}=1.80\times$，17/17 冻核/非冻核 100% 分离 + 20 模型经典 CL 单调律 $\rho=-1.00$）；② 经典 CL 基线全套硬碰硬（`Replay-800` / `L2-SP` / `LwF-KL LoRA` / `LwF-KL Full w=1.0 & w=0.1` 全线帕累托碾压）；③ 5 条完整三阶段多语顺序持续学习链（2.4 万条非英语指令：正序 `SW→AR→BN` 11/11 横扫 `68.08`、逆序 `BN→AR→SW` 达 `69.51` 且 `EN3=79.84 > Base`、完胜 `Seq-LoRA 60.84` 与 `Seq-FFT 53.00`）；④ 非 Qwen 第三家族 `Mistral-7B-v0.1` 32L 完整 5 组实证（`PD-GeoBA eps=0.05` 双杀 `LoRA-All32`）与 `Qwen3-8B` 完整 4 模型表；⑤ `paper/` 完整 ICML 2027 英文双栏论文（`main.tex` + `appendix.tex` + `references.bib` + 6 张矢量 PDF/PNG 英文主图 + 4 张自动核验 LaTeX 表）。全部 GPU 已归零释放！）  
> **工作目录**：`/data0/users/lixiaoyang/multilingual-cl-icml27`  
> **主实验套件**：**套件 A（`Bactrian-X 8k` / `Qwen3-4B`，同序 8,000 条、500 步、seed42）**——已有 18 组锁定模型权重与完整 7–11 项正式评测，且本地已备好 `SW / BN / AR / FR` 锁定轨道。  
> **目标会议**：ICML 2027（预计 2027 年 1 月底截稿）  
> **研究原则**：遵循 `AGENTS.md` —— 先机制诊断后算法推导；未验证想法显式标注 `[待验证假设]`；正式下游 benchmark 分数为硬判据，表示指标作机制辅助；保留完整试错与废弃方案记录；先小范围单语单模型验透，再扩多语/多模型/多种子。

---

## 1. 论文整体叙事路线（从引入问题到实验闭环）

### 1.1 一句话主旨（Thesis）
在已有通用指令能力的后训练 LLM 上做**单语言低资源/跨脚本微调**时，真正决定 **可塑性（目标语理解与推理增益）** 与 **稳定性（英语数学/指令/代码不遗忘）** 的，不是“微调多少参数”，而是**能否在冻结中段跨语共享语义核心的同时，将高容量适配集中在完整的输入/输出双接口，并在两个相变边界上精确平衡“拉近目标语”与“锚定英语任务态”**。

### 1.2 论文结构蓝图（拟定 Section 1–5）
1. **Section 1 · 问题引入：低资源单语言微调的 Plasticity–Stability 撕裂与三大共识失灵**
   - **现实痛点**：全参 FFT / 高秩 LoRA 虽能提升目标语，但导致英语推理/指令/代码大跌（`-8.5 ~ -9.3 pp`）；现有启发式保护法（只调末层 / 首尾 6 层 / 均匀低秩锚定）则卡死在低资源学习天花板；复杂动态稀疏（MoFO）耗时 7h 仍掉英语 `-9.3 pp`。
   - **三重文献冲突（我们的立论靶子）**：
     1. *LinguaMap*（ICLR 2026）：主张“中层语言无关，只需微调末 1–3 层” $\to$ **实证拆解**：仅适用于高资源已对齐语种；在低资源/跨脚本（`SW / AR`）存在严重输入迁移瓶颈，末 4 层微调完全失效（`SW 4-Idx = 95.49`，反低于 Base `100`）。
     2. *Two-Phase Multilingual CFT*（ACL 2026 Findings）：用句均协方差漂移与二进制启发式冻层 $\to$ **实证拆解**：句均漂移与真实英语遗忘失真，启发式冻层跨模型极不稳定。
     3. *Spurious Forgetting*（ICLR 2025，单语 CL 共识）：主张“冻结底层可消除伪遗忘、不伤学习” $\to$ **实证拆解**：在低资源多语言适配中底层（`B0–5`）承担词法/脚本预处理，冻结 `B0–5` 导致 `Belebele SW` 直降 **`-7.44 pp`**，单语 CL 法则不能直接照搬。

2. **Section 2 · 机制诊断：用三把新标尺重塑“三分层共识”**
   - **标尺 1（静态几何）**：拆穿原始余弦各向异性假象（`SW 0.991 > HI 0.979 > BN 0.972`），提出 **Top-32 主子空间重叠钟形曲线**（与 8 语 Belebele 准确率 `r = 0.965`），识别三类语言（高资源拉丁 / 跨脚本词元膨胀 / 低资源语义孤岛）的弹性相边界与晚层涌现层分化。
   - **标尺 2（微调动力学）**：拆穿 FLORES 句均表征漂移假象，提出 **推理任务态末词元漂移**（与英语三项均值 `r = -0.927`, `ρ = -0.850`）与 **`Target→冻结 Base-EN` 核对齐度**（与正式 `Belebele SW` `r = +0.937`），定位真正跨语对齐爬坡区在 `B6–11`。
   - **标尺 3（因果双分离 + 伪/真遗忘解耦）**：`MoFO-MidRollback` vs `MoFO-OuterRollback` 因果双分离证明中层主导英语稳定性、两端主导目标语可塑性；*待补*：**Tiny-Data Recovery Probe**（32–64 条英语样本微调 25 步），实证区分“中层漂移 = 真能力擦除”与“晚层漂移 = 伪遗忘/输出路由偏移”。

3. **Section 3 · 原则性算法推导（`BA-FCIA v1` / 暂定名 `GeoBA`）**
   - 从三段复合函数性质 $f_\theta = f_{\mathcal{O}} \circ f_{\mathcal{C}} \circ f_{\mathcal{E}}$ 严格导出：只要 $\Delta\theta_{\mathcal{C}} = 0$，控制入口 $b_{\text{in}}$ 即自动锁定整个核心 $\mathcal{C}$，再配合出口 $b_{\text{out}}$ 即可端到端闭合全网稳定性。
   - 彻底消除 Pilot 原型的启发式手调：
     - **模块 1**：零训练自动几何相边界检测（去手工切层）；
     - **模块 2**：双相边界原对偶漂移预算约束（去手工调 $\lambda$）；
     - **模块 3** `[待验证假设]`：入口边界跨语语义拉近（面向少样本/低资源极限可塑性）。

4. **Section 4 · 单语言微调主实验矩阵（SOTA + 数据高效双轨）**
   - **主战场 1（常规 8k SOTA 帕累托前沿）**：`Qwen3-4B` × 3 类代表语种（低资源拉丁 `SW`、低资源跨脚本 `BN`、中资源跨脚本 `AR`）对比 10+ 强基线，证明 Full 档全面刷新 SOTA + 提速 3.5×，LoRA 档以 ~2% 参数实现零遗忘甚至正迁移。
   - **主战场 2（数据高效 / 少样本学习曲线：`500 / 1k / 2k / 8k`）**：验证在极少监督指令下，借助几何核心保护 + 入口语义拉近，能否以 1/4–1/8 的数据追平常规全量基线并守住英语能力。
   - **主战场 3（跨模型家族复现）**：在第二个开源后训练底座上验证自动切核与原对偶预算免调参同样成立。
   - **可选延伸（Appendix / 加分项）**：若主战场完胜且时间充裕，可补一条 2–3 语顺序微调验证 CL 延伸性。

5. **Section 5 · 深度消融与机制闭环**
   - 硬冻中核 vs 全层原对偶软约束、冻 `B0–5` 消融、单边界（仅 $b_{\text{in}}$ / 仅 $b_{\text{out}}$）vs 双边界、静态 $\lambda$ vs 原对偶 $\epsilon$、锚点来源与规模（64/128/256）、$\lambda_b(t)$ 动态轨迹与训练后子空间几何可视化、多种子与显存/算力账单。

---

## 2. 算法设计演进与数学公式

### 2.1 当前原型版（`BA-FCIA v0`，Step 2-Pilot 已验证）
- **结构划分（手工）**：输入接口 $\mathcal{E} = \{0,\dots,11\}$、语义核 $\mathcal{C} = \{12,\dots,23\}$（严格冻结 $\Delta\theta_{\mathcal{C}} = 0$）、输出接口 $\mathcal{O} = \{24,\dots,35\}$；仅更新接口参数 $\theta_{\mathcal{I}} = \theta_{\mathcal{E} \cup \mathcal{O}}$（Full Direct 或 LoRA $r=64$）。
- **训练目标**：
  $$\mathcal{L}_{\text{v0}}(\theta_{\mathcal{I}}) = \mathcal{L}_{\text{SFT}}(\mathcal{D}_{\text{tgt}};\,\theta_{\mathcal{I}}) + \frac{\lambda}{2}\Big(d_{11}(\mathcal{D}_{\text{en}};\,\theta_{\mathcal{I}}) + d_{35}(\mathcal{D}_{\text{en}};\,\theta_{\mathcal{I}})\Big)$$
  其中单层英语任务态相对漂移定义为（仅在预缓存的答案预测位 $S(x)$ 上计算，无需双模型显存）：
  $$d_\ell(x;\,\theta) = \frac{\big\| h_\ell(x;\,\theta)_{S(x)} - h_\ell(x;\,\theta_0)_{S(x)} \big\|_F^2}{\big\| h_\ell(x;\,\theta_0)_{S(x)} \big\|_F^2}$$
- **数学原理（双边界闭合定理 / 复合函数性质）**：
  将 Transformer 写作 $f_\theta = f_{\mathcal{O}} \circ f_{\mathcal{C}} \circ f_{\mathcal{E}}$。由于训练期严格强制 $f_{\mathcal{C}} \equiv f_{\mathcal{C}}^0$：
  1. 若入口边界满足 $h_{b_{\text{in}}}(x_{\text{en}};\theta) \approx h_{b_{\text{in}}}(x_{\text{en}};\theta_0)$，则由固定映射的确定性，$f_{\mathcal{C}}$ 内部全部中间层状态自动被锁定：$h_\ell(x_{\text{en}};\theta) \approx h_\ell(x_{\text{en}};\theta_0),\ \forall \ell \in \mathcal{C}$；
  2. 随后只需在出口边界 $b_{\text{out}} = L-1$ 施加第二道锚定，即可抑制输出接口 $f_{\mathcal{O}}$ 的英语推理偏移，以仅 2 个边界节点实现全 $L$ 层端到端保护。
- **Pilot 暴露的 3 个待升级短板**：
  1. $\mathcal{C}$ 与 $(b_{\text{in}}, b_{\text{out}})$ 是手工指定，换架构/换语言不自动；
  2. 静态标量 $\lambda$ 跨参数规模敏感（`Arm 2E` Full $\lambda=3.6$ 梯度尖峰过冲导致 GSM8K 跌至 `80.59`，调到 $\lambda=0.5$ 的 `Arm 2G` 才登顶）；
  3. 仅靠 $\mathcal{L}_{\text{SFT}}$ 被动拉动目标语可塑性，少样本下仍有提升空间。

### 2.2 升级版原则性算法（`BA-FCIA v1` / 暂定名 `GeoBA`，下一阶段核心验证）

由 3 个紧密耦合的模块构成：

#### 模块 1：免训练自动几何相边界诊断（消除手工切层）
给定任意后训练底座 $M$（共 $L$ 层）与目标语 $L_{\text{tgt}}$，使用极小通用平行探针集 $\mathcal{P}_{\text{probe}}$（如 128 对平行句，免训练前向 <30 秒）：
1. 对每层 $\ell \in \{0,\dots,L-1\}$，收集去均值后的句表征矩阵 $\tilde{H}_\ell^{\text{en}}, \tilde{H}_\ell^{\text{tgt}} \in \mathbb{R}^{N \times d}$，SVD 取前 $k=32$ 个右奇异向量 $V_\ell^{\text{en}}, V_\ell^{\text{tgt}} \in \mathbb{R}^{d \times k}$；
2. 计算逐层 **Top-$k$ 主子空间重叠度**：
   $$O_k(\ell) = \frac{1}{k}\left\| (V_\ell^{\text{en}})^\top V_\ell^{\text{tgt}} \right\|_F^2 \in [0, 1]$$
3. 以统一相对平台阈值 $\tau$（如 $\tau = 0.85$）取最大连续高重叠区间作为自动诊断语义核：
   $$\mathcal{C}(M, L_{\text{tgt}}) = [c_{\text{start}},\, c_{\text{end}}] = \operatorname{LongestContiguous}\!\Big(\big\{\ell \mid O_k(\ell) \ge \tau \cdot \max_j O_k(j)\big\}\Big)$$
   从而**零人工干预**地确定三段与双边界：
   $$\mathcal{E} = \{0,\dots,c_{\text{start}}-1\},\quad \mathcal{C} = \{c_{\text{start}},\dots,c_{\text{end}}\},\quad \mathcal{O} = \{c_{\text{end}}+1,\dots,L-1\},\quad b_{\text{in}} = c_{\text{start}}-1,\quad b_{\text{out}} = L-1$$

#### 模块 2：双相边界原对偶漂移预算约束（消除手调 $\lambda$ 与梯度过冲）
将稳定性从“猜权重 $\lambda$”改写为具有明确物理意义的**受约束优化问题**：
$$\min_{\theta_{\mathcal{I}}}\; \mathcal{L}_{\text{plasticity}}(\theta_{\mathcal{I}}) \quad \text{s.t.} \quad d_{b_{\text{in}}}(\mathcal{D}_{\text{en}};\,\theta_{\mathcal{I}}) \le \epsilon_{\text{in}}, \quad d_{b_{\text{out}}}(\mathcal{D}_{\text{en}};\,\theta_{\mathcal{I}}) \le \epsilon_{\text{out}}$$
其拉格朗日函数为：
$$\mathcal{L}_{\text{Lag}}(\theta_{\mathcal{I}}, \lambda_{\text{in}}, \lambda_{\text{out}}) = \mathcal{L}_{\text{plasticity}}(\theta_{\mathcal{I}}) + \sum_{b \in \{\text{in}, \text{out}\}} \lambda_b \big(d_b(\mathcal{D}_{\text{en}};\,\theta_{\mathcal{I}}) - \epsilon_b\big)$$
每步 $t$ 做一次极轻量的 **Primal–Dual 交替更新**：
- **防单样本过冲稳定化**：用微批锚点（例如每步 2–4 条英语样本平均，或对单步锚定项做 Huber/软裁剪）抑制单样本梯度尖峰，并用 EMA 记录边界漂移 $\bar{d}_b^{(t)} = (1-\beta)\bar{d}_b^{(t-1)} + \beta\, d_b^{(t)}$；
- **Dual 乘子自适应更新**：
  $$\lambda_b^{(t+1)} = \operatorname{clip}\!\left(\lambda_b^{(t)} + \eta_\lambda \cdot \frac{\bar{d}_b^{(t)} - \epsilon_b}{\epsilon_b},\; 0,\; \lambda_{\max}\right)$$
  （或等价的乘性更新 $\lambda_b^{(t+1)} = \operatorname{clip}\!\big(\lambda_b^{(t)} \exp(\eta_\lambda \frac{\bar{d}_b^{(t)} - \epsilon_b}{\epsilon_b}),\; \lambda_{\min},\; \lambda_{\max}\big)$，保证尺度自适应）。
- **物理含义**：当漂移低于预算 $\epsilon_b$ 时，$\lambda_b$ 自动回落，最大化目标语可塑性；一旦逼近或突破预算，$\lambda_b$ 自动抬升压回红线——无论 Full（2.42B）还是 LoRA（88M），统一使用同一物理漂移预算（如 $\epsilon = 0.01$）。
- **必做关键对照**：同步实现一个“**不硬冻中核、全层原对偶软约束（All-Layer PD）**”作为强对照，用实验检验“硬冻核心 + 双边界 PD”是否真的严格优于“全层软约束”。

#### 模块 3：`[待验证假设]` 入口边界跨语语义拉近（Interface-to-Core Alignment, ICA — 专攻少样本可塑性）
- **动机**：Step 1B 证明 `B12–23` 中核里的 `Target→Base-EN` 子空间对齐与下游理解强相关（`r = +0.937`）。在 500–2k 少样本指令微调下，仅靠 $\mathcal{L}_{\text{SFT}}$ 反向传播很难把低资源输入快速推入英语共享核。
- **对称几何设计**：在**同一个入口边界 $b_{\text{in}}$** 上，一边用模块 2 **锁住英语不动**（Stability），一边用极少量无任务标签的通用平行句对 $\mathcal{P}_{\text{align}} = \{(x_i^{\text{tgt}}, x_i^{\text{en}})\}$（预先缓存 Base 在 $b_{\text{in}}$ 的去均值英语表示 $\tilde{h}_{b_{\text{in}}}^0(x_i^{\text{en}})$）把目标语主动推向冻结核心期待的语义坐标（Plasticity）：
  $$\mathcal{L}_{\text{plasticity}}(\theta_{\mathcal{I}}) = \mathcal{L}_{\text{SFT}}(\mathcal{D}_{\text{tgt}};\,\theta_{\mathcal{I}}) + \gamma\, \mathcal{L}_{\text{ICA}}(\theta_{\mathcal{E}})$$
  其中 $\mathcal{L}_{\text{ICA}}$ 采用**批内去均值余弦对齐或对称 InfoNCE**（直接规避 Step 1A 发现的各向异性坍缩！）：
  $$\mathcal{L}_{\text{ICA}}(\theta_{\mathcal{E}}) = -\frac{1}{B}\sum_{i=1}^B \log \frac{\exp\!\big(\operatorname{sim}(\tilde{h}_{b_{\text{in}}}(x_i^{\text{tgt}};\,\theta_{\mathcal{E}}),\,\tilde{h}_{b_{\text{in}}}^0(x_i^{\text{en}})) / T\big)}{\sum_{j=1}^B \exp\!\big(\operatorname{sim}(\tilde{h}_{b_{\text{in}}}(x_i^{\text{tgt}};\,\theta_{\mathcal{E}}),\,\tilde{h}_{b_{\text{in}}}^0(x_j^{\text{en}})) / T\big)}$$
- **严格公平对照要求**：验证模块 3 时，必须加入一个强对照——**把同一批平行句做成标准翻译 SFT 数据混入基线训练**，确保可塑性收益来自“入口边界几何拉近”，而非额外平行语料本身！

---

## 3. 实验进度看板（截至 2026-11-27）

| 阶段 | 状态 | 核心交付物与核心结论 |
|---|---|---|
| **Step 0 · 环境与目录初始化** | ✅ 已完成 | 建立 `/data0/users/lixiaoyang/multilingual-cl-icml27`，锁定套件 A 与 `EXPERIMENTS_INDEX.md` 留痕机制。 |
| **Step 1A · 8 语零训练三层几何诊断** | ✅ 已完成 | 报告 `reports/step1a_three_phase_qwen3_4b/`。拆穿原始余弦假象，确立 Top-32 主子空间钟形曲线（`r = 0.965`）与三类语言瓶颈分化。 |
| **Step 1B-Diag · 10 历史模型全层漂移解剖** | ✅ 已完成 | 报告 `reports/step1b_post_sft_sw8k/`。确立推理任务态漂移（`r = -0.927`）、`SW→Base-EN` 核对齐（`r = +0.937`）、中/外层因果双分离。 |
| **Step 2-Pilot · 9 组新训练概念原型与消融** | ✅ 已完成 | 报告 `reports/step2_geo_interface_sw8k/`。`Arm 2G (Full λ=0.5)` 刷新 `SW4=159.85 / EN=78.83`；`Arm 2F (LoRA λ=1.0, 2.19%)` 达成 `SW4=148.01 / EN=80.67 (>Base)`；闭合 3 条审稿人消融。 |
| **Step 1B-Rung3 · 伪/真遗忘恢复探针 + 跨模型免训练几何** | ✅ 已完成 | (1) 64 条严格互斥 EN 指令 25 步恢复探针证实 `FFT / MoFO / LoRA-All36` 仅回弹 `+0.33 ~ +0.90 pp`（仍落后 Base `-7.8 ~ -8.4 pp`）且反伤 SW 阅读 `-1.9 ~ -3.5 pp`，彻底证伪伪遗忘；(2) 跨 **5 模型 / 3 家族**（`Qwen3-1.7B/4B/8B`, `Qwen2.5-1.5B-Instruct`, `Mistral-7B-v0.1`）× 7 语种确立「弹性三层核宽度定律」与 FLORES/Bactrian-X 域不变性。 |
| **Step 2-v1 · 零手调 `PD-GeoBA` + 方向 Y 数据效率（SW）** | ✅ 核心完成 | (1) 统一 $(\tau=0.85, \epsilon=0.015)$ 下 `PD-GeoBA-Full` 创 **`SW4=161.53 (#1) / EN3=78.38`**，`PD-GeoBA-LoRA` 达 **`SW4=149.63 / EN3=80.40 (>Base)`**，`seed43` 复现 **`SW4=150.17 / EN3=79.72`**（两子 `149.90±0.27`）；(2) `All-Layer PD` 消融在 `HumanEval+` 暴跌 `-5.49 pp` 坐实硬冻核优势；`b_in only` 消融 `SW4` 跌至 `147.09`（`SIB -2.45 pp`）；(3) **`1k→2k→8k` 完整曲线**：仅 1/4 数据 `fs2k_pd_geoba_full`（`SW3=149.71 / TyDi=40.90 / EN3=80.41`）全面反超全量 8k `FFT`（`147.59 / 35.30 / 71.33`）；修复版 `1k Clean-ICA` 拉出 **`TyDiQA F1=47.93 (#1)`**。 |
| **Step 3 · 跨脚本多语种（`AR 8k` + `BN 8k`）+ 第二模型家族** | ✅ 已完成 | 报告 `step3_multilingual_crossfamily_report.md`。(1) **`AR 8k`**：`AR PD-GeoBA-LoRA`（`Bel 82.22 #1 / GML 54.30 #1 / TyDi 46.05 #1 / EN3 80.14 >Base`）与 `AR PD-GeoBA-Full`（`EN3 80.52 >Base`）全面大胜，`Late4` 惨败；(2) **`BN 8k`（4×词元膨胀）**：`BN PD-GeoBA-LoRA` 7/7 项横扫 `BN FFT`（`BN4=142.68 #1 / EN3=81.25 (+13.93 vs FFT, HE+ 78.66 历史最高)`），`BN PD-GeoBA-Full` `EN3=80.11 >Base`；(3) **`Qwen2.5-1.5B-Instruct`（28L 异构）**：`PD-GeoBA-LoRA`（`SW3=131.31 #1 / EN3=53.50 >Base`）与 `PD-GeoBA-Full`（`SW3=124.83 / EN3=54.17 >Base`）双杀 `FFT (46.33)` 与 `LoRA-All28 (48.61)`，`Late4` 再度失效。 |
| **Step 4 · 审稿人 4 大攻击面封口与终极审计** | ✅ 100% 收官 | 终极总报告 `icml27_master_audit_and_blueprint.md`：(1) **Full 档定理 1 单边界充要证明**：撤 `b_out` 令 `SIB -22.6 pp / SW4 -12.5`，撤 `b_in` 令中核漂移 `×2.5 (0.0060)` 且 `HumanEval+ -3.66 pp`；(2) **零泄漏纯通用 64 条锚点**：`generic64_lora` (`SW4=151.28 / EN3=79.78`) & `generic64_full` (`SW4=157.38 / EN3=78.56`) 彻底排除分布泄漏；(3) **多种子误差棒**：`PD-GeoBA-LoRA` 3 种子 `149.69±0.37 / 80.00±0.29`，`PD-GeoBA-Full` 2 种子 `162.42±0.89 / 78.45±0.07`；(4) **`Qwen3-8B` 2× 大尺度缩放**：`q3_8b_pd_geoba_lora`（1.54% 参数）达 `SW3=202.87 (+26.6 vs LoRA)`、`EN3=84.15 (+2.75 >Base, HE+ 82.93)`；(5) 同 128 样本 Replay SFT 崩至 `71.11 / 62.90`；(6) $(\tau,\epsilon)$ 5 点稳居平坦高原。 |
| **Step 5 · ICML Spotlight/Oral 深化与英文投稿包** | ✅ 100% 收官 | 报告 `step5_icml27_spotlight_package_report.md`：(1) **定理 1 经验 Lipschitz 上界直接实证**：冻结中核实测 $L_{\mathcal{C}}=1.80\times$，17/17 冻核（`0.99×–1.40×`）vs 非冻核（`2.69×–8.73×`）100% 完美分离；(2) **经典 CL 基线全套压制**：`Replay-800 (SW4 134.91 / EN3 72.58)`、`L2-SP (153.53 / 73.58)`、`LwF-KL LoRA (146.12 / 75.11)`、`LwF-KL Full w=1.0 (EN3 24.35)` & `w=0.1 (EN3 56.93)` 全部严格被 `PD-GeoBA` 帕累托碾压（中核漂移与 EN3 呈 $\rho=-1.00$）；(3) **5 条三阶段多语顺序持续学习链（24k 非英语指令）**：`Seq-PD-GeoBA` 正序 `SW→AR→BN`（11-Avg `68.08 / EN3 78.82`）与逆序 `BN→AR→SW`（**`69.51 / EN3 79.84 >Base!`**）11/11 横扫 `Seq-LoRA (60.84 / 68.98)` 与 `Seq-FFT (53.00 / 64.96)`，且证伪语序敏感；(4) **非 Qwen 第三家族 `Mistral-7B-v0.1` (32L)**：`PD-GeoBA (eps=0.05)` 仅用 64 条通用英语以 `SW Bel 39.22 (#1) / GSM8K 38.59` 双杀 `LoRA-All32 (37.56 / 36.01)`；`Qwen3-8B Late4` 第 6 次验证 `Late4` 失效；(5) **完整 `paper/` 英文投稿包**：`main.tex`、`appendix.tex`、`references.bib`、6 张矢量 PDF/PNG 英文双栏主图与 4 张自动核验 LaTeX 表。 |

---

## 4. 试过的废弃 / 暴露缺陷方案与教训登记表（完整留痕）

| 日期 | 试过的方法 / 指标 | 观测到的失败或缺陷现象 | 结论与留下的关键教训 |
|---|---|---|---|
| 11-26 | **LinguaMap 原始余弦相似度** | 各向异性严重失真：`SW (0.991)` 反高于 `HI (0.979)`、`BN (0.972)`，与下游 Belebele 相关仅 `r = 0.416`。 | **弃用原始余弦作诊断标尺**，改用去均值 **Top-32 主子空间重叠度**（`r = 0.965`）。 |
| 11-26 | **FLORES-200 句均表征漂移** | 把零遗忘 `Edge (EN 79.46)` 的漂移排在重度遗忘 `MoFO/FFT (EN ~71)` 之上（`0.0061 vs 0.0016`）。 | **弃用泛读句均漂移**，改用 **Belebele-EN 推理末词元任务态漂移**（`r = -0.927`）。 |
| 11-26 | **套件 B（Aya 8k，无基线）优先路线** | 盘点发现套件 A（Bactrian-X 8k）已有 17+ 冻结基线与 11 项完整正式评测，且本地自带 SW/BN/AR/FR 轨道。 | **放弃从零重跑套件 B**，锁定套件 A 作为主战基准，省下数周重复算力。 |
| 11-26 | **`LinguaMap-Late4`（仅训末 4 层 `B32–35`）** | 在低资源 SW 上完全无效：`SW 4-Idx = 95.49`（低于 Base `100`），`XNLI 33.19` / `G-MMLU 33.47` 零增益。 | **作为论文强反面基线保留**：实证证明低资源不能只训输出层。 |
| 11-26 | **`Arm 2B`（冻结底层 `B0–5` + 中核 `B12–23`）** | 相比 `Arm 2A`，`Belebele SW` 直降 `-7.44 pp`（`47.78 vs 55.22`），`SW 4-Idx` 跌 `-10.85`。 | **放弃冻结 `B0–5`（保留为关键消融）**：推翻单语 CL“冻底层无损”共识，输入接口必须保留完整 `B0–11`。 |
| 11-27 | **`LoRA-r64-All36`（全 36 层高秩 LoRA，不冻中核）** | `EN 3-Mean` 从 `79.80` 暴跌至 `71.14`（`HumanEval+ 64.02`），中后层任务态漂移 `0.1375`。 | **保留为强基线**：证明不保护中核的高秩 LoRA 与 FFT 一样灾难性遗忘。 |
| 11-27 | **`Arm 2E`（Full 2.42B + 静态 $\lambda = 3.6268$）** | 单样本锚定梯度尖峰飙到 `23.6`，引发过拟合锚点与 OOD 任务态漂移反升（`0.0841`），`GSM8K` 跌至 `80.59`。 | **弃用固定大 $\lambda$**，直接催生升级版 **模块 2（微批稳定化 + 双边界原对偶漂移预算 $\epsilon$）**。 |
| 11-27 | **vLLM 原生 LoRA 评测 `r=64`** | 本地 `generate_code.py` 硬编码 `max_lora_rank=16` 会拒载 `r=64`。 | **改用 CPU 合并 `merge_lora_for_eval.py` + `--kind full` 评测**，数学等价且更快。 |
| 11-27 | **旧版静态原型（手切 `12–23` + 手调 $\lambda$）直接铺多语** | 审稿易被批启发式、跨模型/跨语言需人工重新切层与调 $\lambda$。 | **暂停盲目横向铺开**，先在 SW 单语小范围完成 `BA-FCIA v1` 原则性升级与少样本验证后再扩展。 |

---

## 5. 本地可用模型与数据盘点（供后续 Step 3 参考）

- **本地 `/data0/users/lixiaoyang/models/` 已见底座**：`Qwen3-4B`（当前主模型）、`Qwen3-1.7B`、`Qwen3-8B`、`Qwen3-14B`、`Qwen3-4B-Instruct-2507`、`Qwen2.5-1.5B-Instruct`、`Mistral-7B-v0.1`（注：跨模型家族若需指令微调版非 Qwen 架构，如 `Llama-3.1-8B-Instruct` 或 `Mistral-7B-Instruct-v0.3`，后续再核查 `/data1` 或补充）。
- **本地已锁定单语言 8k 轨道（套件 A）**：
  - `SW`（斯瓦希里语，低资源拉丁）：已完备（18 模型）。
  - `AR`（阿拉伯语，中资源跨脚本）：`/data0/users/lixiaoyang/reproductions/qwen3_ar_mofo_8k_v1/`。
  - `BN`（孟加拉语，低资源跨脚本）：`/data0/users/lixiaoyang/reproductions/sw_bn_p_8k_v1/`。
  - `FR`（法语，高资源拉丁）：`/data0/users/lixiaoyang/reproductions/qwen3_fr_sparse_8k_v1/`。

---

## 6. 修订日志
- **2026-11-26 (`v0.1`)**：初版建立，精读 LinguaMap (ICLR 2026) & Two-Phase CFT (ACL 2026 Findings)。
- **2026-11-26 (`v0.2`)**：Step 1A 8 语免训练几何完成，发现各向异性假象与 Top-32 主子空间钟形曲线。
- **2026-11-26 (`v0.3`)**：Step 1B-Diag 10 模型漂移解剖完成，确立任务态漂移与 `SW→Base-EN` 核对齐双规律。
- **2026-11-27 (`v0.4`)**：Step 2-Pilot 9 组新训练 + 完整 7 项正式评测收官，`Arm 2G/2F` 全面突破帕累托前沿。
- **2026-11-27 (`v0.5`)**：战略聚焦 **单语言微调（SOTA + 数据高效）**；正式固化论文 5 节叙事路线、升级版三模块数学公式（自动几何切核 + 边界原对偶预算 + 少样本入口拉近）、进度看板与完整废弃方案留痕表。
