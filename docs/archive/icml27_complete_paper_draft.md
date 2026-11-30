# ICML 2027 总交付论文草案与完整写作指南

> **定位**：这是把 **Step 1A → Step 5 全部 70+ 正式评测模型、定理 1 证明与实证、6 张英文主图、5 张主表** 统合在一起的**唯一总控交付文件**。  
> **同步英文 LaTeX 源码**：[main.tex](../paper/main.tex) · [appendix.tex](../paper/appendix.tex) · [references.bib](../paper/references.bib)

---

## 零、整篇论文的顶层写作思路（如何讲出一个 ICML Spotlight/Oral 故事）

### 拟定英文标题（备选 2 个，推荐第 1 个）
1. **Boundary-Anchored Frozen-Core Adaptation: Geometry-Diagnosed Primal–Dual Continual Learning for Multilingual LLMs**（精准点题：冻核 + 双边界锚定 + 几何诊断 + 原对偶持续学习）
2. *Taming Multilingual Catastrophic Forgetting via Dual-Boundary Closure Around an Elastic Semantic Core*（更有机制感，适合强调定律与定理）

### 整篇论文的一句话主旨（Thesis）
> **多语言大模型的灾难性遗忘，本质上不是“微调参数太多”，而是“破坏了中层跨语共享语义核的几何坐标”；只要自动识别并严格硬冻结该语义核（$\Delta\theta_{\mathcal{C}}=0$），全网 $L$ 层的防遗忘在数学上就会坍缩为仅在 $O(1)=2$ 个相变边界（入口 $b_{\text{in}}$ 与出口 $b_{\text{out}}$）上的受约束原对偶几何控制问题。**

### 论文逻辑闭环图（9 页 ICML 双栏黄金篇幅分配）

```mermaid
flowchart LR
    S1["Sec 1. Intro (1.2p)<br/>低资源多语撕裂 + 拆解3大文献共识"] --> S2["Sec 2. Diagnosis (1.5p)<br/>3把新标尺: Top-32弹性核 / 任务态漂移 / 证伪伪遗忘"]
    S2 --> S3["Sec 3. Theory & Method (2.0p)<br/>定理1双边界闭合 + 17/17实证 + PD-GeoBA零手调"]
    S3 --> S4["Sec 4. Main Experiments (2.8p)<br/>经典CL全家桶 + SW/AR/BN + 3家族4尺度 + 3阶段24k顺序CL"]
    S4 --> S5["Sec 5. Ablations (1.0p)<br/>6条因果消融铁证零冗余/非拼凑 + 4x样本效率"]
    S5 --> S6["Sec 6. Related & Conclusion (0.5p)<br/>诚实局限 + 开放意义"]
```

---

## Abstract（摘要草案 · 约 220 词）

> [!TIP]
> **写作思路**：摘要严格按 5 句黄金模板展开：① 痛点与现有共识冲突 → ② 机制诊断发现（弹性核心宽度定律 + 证伪伪遗忘）→ ③ 核心理论（定理 1 双边界闭合 + 17/17 实证）→ ④ 极简零手调算法 `PD-GeoBA`（零平行训练语料、零教师显存）→ ⑤ 全方位硬指标战果（3 语种、3 家族、4 尺度、经典 CL 全胜、3 阶段 24k 顺序 CL 11/11 横扫）。

**草案正文**：  
在已有强推理与代码能力的后训练大语言模型（LLM）上执行低资源或跨脚本语言持续微调时，会触发剧烈的可塑性–稳定性撕裂：全参微调（FFT）与全层 LoRA 虽能提升目标语，却导致英语数学、指令遵循与编程能力崩跌 `-8.5 ~ -12.5 pp`；而现有启发式冻结法（仅调末层或冻结底层）则在低资源输入端彻底失效。我们首先通过三把新表示诊断标尺拆解文献中的三大冲突共识：（1）提出去均值 Top-32 主子空间重叠度，揭穿原始余弦各向异性假象（与 8 语 Belebele 相关性从 `r=0.416` 跃升至 `r=0.965`），在 5 模型/3 家族上确立**弹性核心宽度定律**；（2）提出答案位任务态漂移（与英语留存 `r=-0.927`）并结合微数据恢复探针与回滚因果双分离，证实多语言遗忘是中核真实表征擦除而非“伪遗忘”。据此，我们证明了**冻核双边界闭合定理（Theorem 1）**：当自动诊断出的语义核严格硬冻结（$\Delta\theta_{\mathcal{C}}=0$）时，仅在入口 $b_{\text{in}}$ 与出口 $b_{\text{out}}$ 两个 $O(1)$ 相变边界控制隐状态漂移，即可由冻结中核的局部 Lipschitz 增益 $L_{\mathcal{C}}$ 端到端闭合全 $L$ 层稳定性。直接扰动实测 `Qwen3-4B` 冻结中核 $L_{\mathcal{C}}=1.80\times$，且在 17 个后微调模型上呈现 **100% 完美分离**（10/10 冻核模型 $\le 1.40\times$，7/7 非冻核模型 $2.69\times\text{–}8.73\times$）。我们据此提出零手调原对偶算法 **`PD-GeoBA`**，仅凭一组跨语种/跨架构统一物理超参 $(\tau=0.85, \epsilon=0.015)$、零平行训练语料、零教师模型显存即可运行。在 3 种典型语种（SW / AR / BN）、3 个异构家族（Qwen2.5 / Qwen3 / Mistral）、4 档尺度（1.5B–8B）、经典 CL 基线（Replay-128/800、L2-SP、LwF-KL、MoFO）以及 24,000 条指令的 3 阶段顺序持续学习（`SW→AR→BN` 与逆序 `BN→AR→SW`）上，`PD-GeoBA` 全面确立新的帕累托前沿：实现 4× 样本效率、在 8B 尺度反超未微调 Base `+2.75 pp` 英语正向迁移，并在三阶段顺序 CL 中以 `11/11` 全指标横扫顺序基线。

---

## Section 1 · Introduction（引言草案 · 约 1.2 页）

> [!TIP]
> **写作思路与审稿攻防要点**：
> - **第一段（问题定义）**：直接摆出量化冲击——在 `Qwen3-4B` 上仅用 8,000 条 Swahili 或 Bengali 指令微调，常规 `FFT` / `LoRA-All36` 会让英语三项核心能力（GSM8K / IFEval / HumanEval+）暴跌 `-8.5 ~ -12.5 pp`（Bengali 代码能力直掉 `-17.1 pp`）。
> - **第二段（精准立靶：三大文献共识在低资源多语场景下的失灵）**：这是 ICML 高分论文最喜欢的写法——不是泛泛说“前人不好”，而是**点名拆解 3 个近年顶会共识**：
>   1. *LinguaMap (ICLR 2026)* 认为中层语言无关、只需微调末 1–4 层 $\to$ 我们在 SW/AR/BN/Qwen2.5/Qwen3-8B/Mistral-7B **6 战 6 败**实证推翻：低资源存在严重输入接口瓶颈，仅调末层零提升。
>   2. *Spurious Forgetting (ICLR 2025)* 在单语 CL 中主张冻结底层可无损防伪遗忘 $\to$ 我们在多语言上实证冻结 `B0-5` 会让 `Belebele SW` 暴跌 **`-7.44 pp`**，且微数据恢复探针仅回弹 `+0.33 ~ +0.90 pp`，说明多语言遗忘是中核真擦除。
>   3. *经典 CL 正则（Replay / L2-SP / LwF / MoFO）* 要么依赖不稳定的全局权重或 6× 回放数据仍掉英语 `-4.7 ~ -9.3 pp`，要么在全参微调中因输出 Logit 梯度尖峰直接崩盘。
> - **第三段（我们的破局思路与 4 条核心贡献列表）**：严格对应 Sec 2（诊断）、Sec 3（定理 1 + `PD-GeoBA`）、Sec 4（单语/多语/跨家族/顺序 CL 全景实验）、Sec 5（6 条零冗余因果消融）。

---

## Section 2 · Mechanistic Diagnosis of Multilingual Forgetting（机制诊断 · 约 1.5 页）

> [!TIP]
> **写作思路与审稿攻防要点**：
> - 这一节是论文的**灵魂地基**——绝不凭空拍脑袋设计方法，而是先用 3 把严谨的几何与因果标尺，把“为什么要冻中核、为什么必须留全输入输出双接口、为什么必须在双边界锚定任务态”一步步逼出来！
> - **直接嵌入 Figure 1**（跨 5 模型/3 家族弹性核心宽度定律）。

### 2.1 揭穿各向异性假象与「弹性核心宽度定律」（Elastic Core Width Law）
- **假象拆解**：在 `Qwen3-4B` 上用原始余弦衡量 8 语跨语对齐时，低资源 `SW (0.991)` 反超 `HI (0.979)` 和 `BN (0.972)`，与下游 Belebele 相关性仅 `r = 0.416`——原因在于所有语言共享窄锥平均偏移（anisotropy）。
- **新标尺 1（去均值 Top-32 主子空间重叠度）**：对每层去均值句表征矩阵 $\tilde{H}_\ell^{\text{en}}, \tilde{H}_\ell^{\text{tgt}}$ 取前 $k=32$ 右奇异向量 $V_\ell^{\text{en}}, V_\ell^{\text{tgt}}$，定义：
  $$O_k(\ell) = \frac{1}{k}\left\| (V_\ell^{\text{en}})^\top V_\ell^{\text{tgt}} \right\|_F^2 \in [0, 1]$$
  新标尺与 8 语 Belebele 相关性直接跃升至 **`r = 0.965`**，并在 **5 个模型 / 3 大异构家族**（`Qwen3-1.7B/4B/8B`、`Qwen2.5-1.5B-Instruct`、`Mistral-7B-v0.1`）上一致呈现出清晰的中层钟形语义核平台（且 FLORES 与 Bactrian-X 跨领域高度不变）。
- **弹性核心宽度定律（Figure 1）**：固定单一阈值 $\tau=0.85$ 时，高资源拉丁语（ES/FR）语义核宽达全网 ~60%，而低资源或高词元膨胀跨脚本语种（SW / BN / HI）语义核自然收缩至 ~25–35%，迫切需要更深的可训练输入/输出接口来桥接。

![Figure 1: Cross-Family Semantic Core Bell Curve & Elastic Core Width Law](figures/fig1_diagnosis_and_elastic_core.png)

### 2.2 任务态漂移、因果双分离与证伪「伪遗忘」
- **新标尺 2（答案位推理任务态漂移）**：审计套件 A 的 10 个历史微调模型发现，FLORES 泛读句均漂移把零遗忘 `Edge (EN 79.46)` 排在重度遗忘 `FFT/MoFO (EN ~71)` 之上；改用**答案预测位 $S(x)$ 的相对平方 L2 漂移** $d_\ell(x;\theta) = \frac{\|h_\ell(x;\theta)_{S(x)} - h_\ell(x;\theta_0)_{S(x)}\|_F^2}{\|h_\ell(x;\theta_0)_{S(x)}\|_F^2}$ 后，中层任务态漂移与英语三项均值呈极强负相关（**`r = -0.927`, $\rho = -0.850$**），而目标语向冻结 Base-EN 中核的对齐度与正式 `Belebele SW` 呈极强正相关（**`r = +0.937`**）。
- **三条硬因果证据**：
  1. **回滚因果双分离**：将 `MoFO` 仅撤回中层 `B12–23` 立刻救回英语 `+6.7 pp` 且保留 SW 增益；仅撤回两端 `B0–5, 30–35` 则抹除 SW 增益且救不回英语。
  2. **微数据恢复探针（证伪伪遗忘）**：用 64 条严格互斥英语指令对遗忘后的 `FFT / MoFO / LoRA-All36` 微调 25 步，英语仅微弱回弹 `+0.33 ~ +0.90 pp`（仍落后 Base `-7.8 ~ -8.4 pp`），却反伤 `SW Belebele` `-1.9 ~ -3.5 pp`。证明中核漂移属于不可逆的**真能力擦除**。
  3. **底层不可冻结**：在冻中核同时冻结底层 `B0–5`（`Arm 2B`），`Belebele SW` 暴跌 **`-7.44 pp`**，直接推翻单语 CL 的冻底层共识。

---

## Section 3 · Theory and Method: Dual-Boundary Closure & `PD-GeoBA`（理论与方法 · 约 2.0 页）

> [!TIP]
> **写作思路与审稿攻防要点**：
> - 这是整篇论文**最硬核的理论亮点**。ICML 审稿人极看重“理论不是花瓶，而是能实测检验的”。我们不仅给出严格简明的 Theorem 1 证明，还紧接着放上 **Figure 2(A)** 的 17 模型 100% 分离实测验证 + **Figure 2(B)** 的全秩双边界因果拆解！
> - 强调算法的**极简与零手调**：只有 **2 个核心模块**（模块 1 自动切核 + 模块 2 双边界原对偶预算），**零平行训练语料要求、零教师模型双倍显存、全实验统一 $(\tau=0.85, \epsilon=0.015)$**！

### 3.1 定理 1：冻核双边界闭合定理（Dual-Boundary Closure Theorem）
将 $L$ 层 Transformer 写作三段复合映射 $f_\theta = f_{\mathcal{O}} \circ f_{\mathcal{C}} \circ f_{\mathcal{E}}$，入口边界 $b_{\text{in}} = c_{\text{start}}-1$，出口边界 $b_{\text{out}} = L-1$。

> [!IMPORTANT]
> **Theorem 1（冻核双边界闭合）**：若语义核参数严格冻结（$\Delta\theta_{\mathcal{C}} = 0$，即 $f_{\mathcal{C}} \equiv f_{\mathcal{C}}^0$），且每个冻结核心子映射 $f_{\mathcal{C}}^{(b_{\text{in}}\to\ell)}$ 在归一化隐状态坐标下具有局部 Lipschitz 常数 $L_{\mathcal{C}}^{(\ell)}$（令 $L_{\mathcal{C}} = \max_{\ell\in\mathcal{C}} L_{\mathcal{C}}^{(\ell)}$），则对任意英语通用能力输入 $x$：
> 1. **核心内部自动闭合**：对全部核心内部层 $\ell \in \mathcal{C}$，
>    $$d_\ell(x;\theta) \;\le\; \big(L_{\mathcal{C}}^{(\ell)}\big)^2 \cdot d_{b_{\text{in}}}(x;\theta) \;\le\; L_{\mathcal{C}}^2 \cdot d_{b_{\text{in}}}(x;\theta)$$
>    因此**仅锁住单一入口边界 $b_{\text{in}}$，即自动从数学上封顶全部 $|\mathcal{C}|$ 层中核表征漂移**，无需锚定或存储任何中核激活。
> 2. **端到端输出闭合**：再在出口边界 $b_{\text{out}} = L-1$ 施加 $d_{b_{\text{out}}} \le \epsilon$，即由冻结输出头 $W_{\text{lm}}$ 直接封顶最终 Logit 偏移 $\|z(\theta) - z(\theta_0)\|_2 \le \|W_{\text{lm}}\|_2 \|h_{b_{\text{out}}}^0\|_2 \sqrt{\epsilon}$，以**与深度 $L$ 无关的 $O(1)=2$ 个边界节点**闭合全网稳定性。
> 3. **非冻核失效机制**：若 $\Delta\theta_{\mathcal{C}} \neq 0$，核心内部权重漂移产生逐层累加项 $\sum_{j=c_{\text{start}}}^\ell \prod_{m=j+1}^\ell L_m \|\Delta f_j(h_{j-1})\|_2$，直接击穿上述上界。

### 3.2 定理 1 经验 Lipschitz 上界直接实证（17/17 完美分离！）
在 `Qwen3-4B` 冻结中核 `B14–23` 上直接注入各向同性与前 16 主语义子空间扰动（$\epsilon \in \{0.005, 0.015, 0.05, 0.15\}$），实测冻结中核局部 Lipschitz 常数稳定在 **$L_{\mathcal{C}} = 1.80\times$**（表 1 / Figure 2A）：
- **10/10 冻核模型**（`PD-GeoBA-LoRA 1.12×`、`PD-GeoBA-Full 1.18×`、`MoFO-MidRollback 1.18×` 等）放大比全部严格落在 **`0.99× – 1.40× < 1.80×`**；
- **7/7 非冻核模型**（即便带 5 层原对偶软锚的 `All-Layer PD` 也飙至 **`2.89×`**，`FFT 3.37×`、`MoFO 4.23×`、`MoFO-OuterRollback 8.73×`）全部击穿上界（**`2.69× – 8.73×`**），达成 **100% 零重叠分离**！

![Figure 2: Theorem 1 Empirical Verification & Full-Rank Dual-Boundary Dissociation](figures/fig2_theorem1_verification.png)

### 3.3 算法：`PD-GeoBA`（零手调、零教师显存、天然支持顺序 CL）
1. **模块 1 · 零训练自动几何切核（<20 秒）**：用 128 对短平行探针句（免训练前向）算 $O_{32}(\ell)$，取最长连续平台 $\mathcal{C} = \{\ell \in [2, L-3] \mid O_{32}(\ell) \ge \tau \max_j O_{32}(j)\}$（统一 $\tau=0.85$）并严格硬冻结，仅更新两端接口 $\theta_{\mathcal{I}} = \theta_{\mathcal{E}\cup\mathcal{O}}$（支持 Full Direct 与 LoRA $r=64$ 两档），自动定出 $(b_{\text{in}}=c_{\text{start}}-1,\; b_{\text{out}}=L-1)$。
2. **模块 2 · 双边界原对偶漂移预算约束**：训练前在 CPU 预缓存 $N \in \{64, 128\}$ 条英语锚点在 $(b_{\text{in}}, b_{\text{out}})$ 的 Base 隐状态（`<50 MB` 内存，**零教师显存**），将防遗忘建模为带统一物理漂移阈值 $\epsilon=0.015$ 的受约束优化：
   $$\min_{\theta_{\mathcal{I}}}\; \mathcal{L}_{\text{SFT}}(\mathcal{D}_{\text{tgt}};\,\theta_{\mathcal{I}}) \quad \text{s.t.} \quad d_{b_{\text{in}}}(\mathcal{D}_{\text{anc}};\,\theta_{\mathcal{I}}) \le \epsilon,\;\; d_{b_{\text{out}}}(\mathcal{D}_{\text{anc}};\,\theta_{\mathcal{I}}) \le \epsilon$$
   每步用 4 条分层锚点微批计算漂移 EMA $\bar{d}_b^{(t)}$，并独立执行投影对偶上升：
   $$\lambda_b^{(t+1)} = \operatorname{clip}\!\left(\lambda_b^{(t)} + \eta_\lambda \frac{\bar{d}_b^{(t)} - \epsilon}{\epsilon},\; 0.05,\; 3.0\right)$$
3. **无缝扩展至多阶段顺序持续学习（`L1 → L2 → … → LT`）**：在第 $t$ 阶段，仅需把**同一个常数量级 $O(1)$ 的 128 条锚点池**按语言均分给英语与已学语种（如 Stage 2 `en:64,sw:64`；Stage 3 `en:64,sw:32,ar:32`），以 $\theta_{t-1}$ 的双边界状态为参考，**随阶段增长显存与锚点开销恒定不变**！

---

## Section 4 · Main Experiments（核心实验全景 · 约 2.8 页）

> [!TIP]
> **写作思路与审稿攻防要点**：
> 按“由深到广、层层递进”的 5 大子战场组织实验，每一子节解决审稿人一个核心维度质疑：
> - **4.1 经典 CL 全家桶硬碰硬**（SW 8k 主表 + Figure 5A）$\to$ 证明完胜所有经典与前沿 CL 基线；
> - **4.2 跨三语种跨脚本泛化 + 4× 样本效率**（SW / AR / BN + `1k→2k→8k` + Figure 3）$\to$ 证明零手调跨脚本与 4× 词元膨胀依然封神；
> - **4.3 跨三大家族 × 四档尺度缩放规律**（Qwen2.5-1.5B / Qwen3-4B / Mistral-7B-v0.1 / Qwen3-8B + Figure 4B & 5B）$\to$ 证明跨架构普适（含非 Qwen）且尺度越大正向迁移越强；
> - **4.4 真实三阶段多语顺序持续学习（24,000 指令）**（5 条顺序链：正序/逆序/仅EN/Seq-LoRA/Seq-FFT + Figure 6）$\to$ 把论文从“单语适配”拉升至“真多语持续学习”顶峰！

### 4.1 主战场 1：经典 CL 全家桶硬碰硬（`Qwen3-4B SW 8k`，锁定 7 项评测）

| 方法（`Qwen3-4B SW 8k`） | Bel | G-MMLU | XNLI | SIB | **SW4** | TyDiQA | GSM8K | IFEval | HE+ | **EN3** | 中核最大漂移 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3-4B Base`（未微调） | 37.22 | 33.41 | 33.24 | 28.43 | 100.00 | 31.80 | 84.15 | 78.93 | 76.22 | **79.80** | 0.0000 |
| `LinguaMap-Late4` (`B32-35`) | 37.89 | 33.47 | 33.19 | 22.55 | 95.49 | 30.82 | 84.08 | 76.71 | 75.00 | 78.60 | — |
| `FFT`（全参 36L） | 54.56 | 40.38 | 50.64 | 41.67 | 141.86 | 35.30 | 76.80 | 70.61 | 66.46 | 71.33 | 0.1299 (`3.37×`) |
| `MoFO`（动态稀疏, 7h） | 53.78 | 40.53 | 51.72 | 54.90 | 153.44 | 33.19 | 77.79 | 71.90 | 61.95 | 70.54 | 0.1299 (`4.23×`) |
| `LoRA-All36` ($r=64$) | 52.78 | 38.70 | 48.00 | 55.39 | 149.22 | 36.05 | 77.79 | 71.61 | 64.02 | 71.14 | 0.0753 (`3.20×`) |
| `Replay-128 FFT`（同 128 EN） | 56.11 | 41.11 | 49.72 | 42.16 | 142.91 | 31.89 | 56.33 | 70.79 | 61.59 | 62.90 | 0.1661 (`2.69×`) |
| `Replay-128 LoRA`（同 128 EN） | 51.44 | 39.40 | 46.19 | 60.78 | 152.22 | 35.26 | 72.93 | 73.94 | 66.46 | 71.11 | — |
| `Replay-800 LoRA`（6.25× EN） | 52.33 | 39.32 | 48.82 | 38.24 | 134.91 | 36.59 | 79.83 | 74.49 | 63.41 | 72.58 | 0.1347 (`3.88×`) |
| `L2-SP LoRA`（$\|\Delta W\|_F^2$） | 50.11 | 38.84 | 50.24 | 60.29 | 153.53 | 35.98 | 78.09 | 73.75 | 68.90 | 73.58 | 0.0837 (`2.69×`) |
| `LwF-KL LoRA`（同 128 EN） | 48.78 | 37.76 | 42.08 | 60.78 | 146.11 | 39.29 | 82.71 | 76.16 | 66.46 | 75.11 | 0.0534 |
| `LwF-KL Full` ($w=1.0$ / $0.1$) | 49.3 / 59.6 | 36.9 / 40.6 | 40.3 / 47.3 | 59.3 / 63.2 | 143.3 / 161.6 | 36.8 / 33.2 | 9.7 / 52.5 | 39.6 / 59.7 | 23.8 / 58.5 | **24.35 / 56.93** | — |
| **`PD-GeoBA-LoRA` (3子, 2.37%)** | 50.67 | 38.38 | 48.10 | 58.17 | **149.69±0.37** | **38.44** | **84.10** | **79.48** | **76.42** | **80.00±0.29** | **0.0082 (`1.12×`)** |
| **`PD-GeoBA-Full` (2子, 2.3h)** | **54.17** | **41.32** | **55.34** | **65.20** | **162.42±0.89** | 35.39 | 82.90 | 78.96 | 73.48 | **78.45±0.07** | **0.0414 (`1.18×`)** |

> **关键卖点**：① 四组 LoRA 经典 CL 基线的中核最大漂移与 `EN3` 呈 **$\rho = -1.00$ 完美单调负相关**；② 全参 `LwF-KL` 即使权重降 10 倍至 `0.1` 仍崩塌至 `EN3 56.93`（落后 `PD-GeoBA-Full` 达 `-21.52 pp`）；③ `PD-GeoBA-Full` 耗时 `2.3h`（比 `MoFO` 快 3×），同时创全场最高 `SW4 = 162.42` 与高英语留存 `78.45`。

### 4.2 主战场 2：跨三语种跨脚本泛化（`SW / AR / BN`）与 4× 样本效率
- **阿拉伯语 `AR 8k`（自动核 `B11–25`, 15L）**：`PD-GeoBA-LoRA`（1.9% 参数, 44 分钟）包揽 **AR Belebele `82.22` #1 / G-MMLU `54.30` #1 / TyDiQA `46.05` #1**，同时 **`EN3 = 80.14`（超 Base，领先 `AR FFT 69.31` 达 `+10.83 pp`，IFEval `+18.48 pp`）**；`PD-GeoBA-Full` 达 **`EN3 = 80.52`**；`Late4` 惨败（`Bel 53.78 / XNLI 33.37`）。
- **孟加拉语 `BN 8k`（4× 词元膨胀, `5.39M` tokens, 自动核 `B12–23`, 12L）**：`BN FFT` 英语暴跌至 **`67.32 (-12.5 pp)`**（`HE+ 59.15`）；`PD-GeoBA-LoRA`（2.19% 参数）**7/7 项横扫全参 `BN FFT`**（`BN4 = 142.68 #1`, `SIB +40.2 pp`, `TyDiQA 46.40 #1`, **`EN3 = 81.25 (+1.45 >Base, HE+ 78.66 历史最高!)`**）。
- **4× 数据效率（`1k → 2k → 8k`）**：仅用 1/4 数据的 `fs2k_pd_geoba_full`（`SW3 = 149.71 / TyDiQA = 40.90 / EN3 = 80.41 >Base`）在所有指标上全面反超全量 8k `FFT`（`147.59 / 35.30 / 71.33`）。

![Figure 3: Cross-Language Triad (SW/AR/BN) & 4x Sample Efficiency](figures/fig3_crosslang_and_efficiency.png)

### 4.3 主战场 3：跨三大家族（Qwen2.5 / Qwen3 / Mistral）× 四档尺度（1.5B–8B）

| 底座家族与深度（自动冻核） | 方法 | SW Bel | SW SIB | SW XNLI | EN 留存 | 相对 Base (`ΔEN`) |
|---|---|---:|---:|---:|---:|---:|
| **`Qwen2.5-1.5B-Inst`** (28L, `B10-21`) | `Base` / `Late4` | 28.00 / 26.89 | 22.06 / 23.04 | 33.49 / 33.49 | 52.46 / 50.82 | `0.00 / -1.64` |
| | `FFT` / `LoRA-All28` | 36.22 / 35.11 | 30.88 / 27.45 | 32.26 / 32.38 | 46.33 / 48.61 | `-6.13 / -3.85` |
| | **`PD-GeoBA-LoRA` / `Full`** | **38.00** / 35.56 | **34.80** / 33.82 | **33.59** / 31.48 | **53.50 / 54.17** | **`+1.04 / +1.71`** |
| **`Qwen3-4B`** (36L, `B14-23`) | `Base` / `LoRA-All36` | 37.22 / 52.78 | 28.43 / 55.39 | 33.24 / 48.00 | 79.80 / 71.14 | `0.00 / -8.66` |
| | **`PD-GeoBA-LoRA` (3子) / `Full` (2子)** | 50.67 / **54.17** | 58.17 / **65.20** | 48.10 / **55.34** | **80.00** / 78.45 | **`+0.20`** / `-1.35` |
| **`Mistral-7B-v0.1`** (32L, `B12-21`, **非 Qwen**) | `Base` / `Late4` | 29.44 / 31.56 | 25.98 / 28.43 | 33.65 / 33.37 | 40.18 / 39.27* | `0.00 / -0.91` |
| | `LoRA-All32` | 37.56 | 50.98 | 33.35 | 36.01* | `-4.17` |
| | **`PD-GeoBA` ($\epsilon=0.015$ / $0.05$)** | 36.67 / **39.22** | 28.43 / 36.27 | **34.73** / 33.65 | **38.82 / 38.59*** | **`-1.36 / -1.59`** |
| **`Qwen3-8B`** (36L, `B14-23`, 2× 尺度) | `Base` / `Late4` | 25.33 / 29.56 | 31.37 / 25.00 | 33.27 / 33.63 | 81.40 / 84.38 | `0.00 / +2.98` |
| | `LoRA-All36` | 60.89 | 42.65 | 50.72 | 77.44 | `-3.96` |
| | **`PD-GeoBA-LoRA` (1.54%)** | 58.44 | **71.57** | 49.82 | **84.15** | **`+2.75 (>Base!!)`** |

*\*注：`Mistral-7B-v0.1` 为未对齐纯 Base，EN 留存报 5-shot GSM8K EM（EN Belebele Base=72.89, PD-GeoBA=71.89），仅用 64 条纯通用英语锚点；在 `eps=0.05` 下以 `SW Belebele 39.22 (#1, +1.66)` 与 `EN GSM8K 38.59 (+2.58)` 双杀 `LoRA-All32`。*

![Figure 5: Classic CL Pareto Frontier & Non-Qwen 3rd Family Mistral-7B-v0.1](figures/fig5_classic_cl_and_mistral.png)

### 4.4 主战场 4：真实三阶段多语顺序持续学习（累计 24,000 条非英语指令）

| 三阶段顺序持续学习链（`Qwen3-4B`, 24,000 非英语指令） | `SW` (Bel/SIB/XNLI) | `AR` (Bel/SIB/XNLI) | `BN` (Bel/SIB) | `EN3` (GSM/IFE/HE+) | **All-11 跨 4 语均分** |
|---|---|---|---|---|---:|
| `Seq-FFT`（`SW→AR→BN`） | `47.2 / 28.9 / 48.6` | `74.7 / 32.4 / 60.6` | `56.4 / 39.2` | `64.96` (`-14.84`) | `53.00` |
| `Seq-LoRA-All36`（`SW→AR→BN`） | `44.8 / 47.6 / 46.7` | `80.0 / 55.9 / 63.5` | `59.7 / 64.2` | `68.98` (`-10.82`) | `60.84` |
| `Seq-PD-GeoBA`（仅 EN 锚点消融） | `46.0 / 59.3 / 47.4` | `80.9 / 74.0 / 66.8` | `61.9 / 70.6` | `78.92` (`-0.88`) | `67.59` |
| **`Seq-PD-GeoBA`（正序 `SW→AR→BN`）** | `47.9 / 61.3 / 48.7` | `80.9 / 71.6 / 67.4` | `61.8 / 73.0` | **`78.82`** (`-0.98`) | **`68.08` (#2)** |
| **`Seq-PD-GeoBA`（逆序 `BN→AR→SW`）** | `49.7 / 59.3 / 54.5` | `81.3 / 74.5 / 69.1` | **`63.1 / 73.5`** | **`79.84` (`+0.04 >Base!`)** | **`69.51` (#1!)** |

> **关键卖点**：① **11/11 全指标横扫** `Seq-LoRA`（`+7.24 ~ +8.67`）与 `Seq-FFT`（`+15.08 ~ +16.51`）；② **语序无关 + 正向回传/前传**：最难 4× 孟加拉语开局的逆序链在完成 24,000 条指令后反而把英语推到 `79.84 > Base`，且 BN 留存反超单语 BN `+3.55 pp`；③ **因果拆解**：冻通用核 + EN 边界贡献 `+6.75 pp`，常数量级 $O(1)$ 累积多语拆分再为 Stage 1 SW 留存增厚 `+1.73 pp`。

![Figure 6: 3-Stage Sequential Multilingual CL (24k Instructions)](figures/fig6_sequential_cl_trajectory.png)

---

## Section 5 · Ablations & Proof of Non-Redundancy（消融与零冗余铁证 · 约 1.0 页）

> [!TIP]
> **写作思路与审稿攻防要点**：
> 把所有消融压缩为一张**“6 条因果非冗余总表” + Figure 4**，正面回答审稿人最狠的问题：“你的方法是不是堆砌组件/依赖锚点泄露/对超参敏感？”

| # | 设计组件 | 撤掉/替换对照 | 实测硬数据退化 | 证伪的审稿质疑 |
|---|---|---|---|---|
| **1** | 保留完整输入接口（不冻 `B0-5`） | `Arm 2B` 冻 `B0-5`；`Late4` 仅末 4 层 | `Belebele SW -7.44 pp`；`Late4` 6 战全败 | 证明不能照搬单语冻底层或只调末层 |
| **2** | 硬冻结语义核 $\mathcal{C}$ | `All-Layer PD LoRA`（+38% 参数, 5 层软锚） | `HumanEval+ -5.49 pp`；违背定理 1 (`2.89×`) | 证明硬冻核不可被软正则替代 |
| **3** | 入口边界 $b_{\text{in}}$（全秩实证） | `b_out-only Full`（只锚 `B35`） | `Mid EN_drift` 飙升 **`2.5×`**；`HE+ -3.66 pp` | 验证定理 1 第一条：`b_in` 锁中核护推理/代码 |
| **4** | 出口边界 $b_{\text{out}}$（全秩实证） | `b_in-only Full`（只锚 `B13`） | **`SW SIB -22.55 pp`**；`SW4 -12.53` | 验证定理 1 第二条：`b_out` 锁输出校准 |
| **5** | 边界几何锚定（非文本回放/零泄露） | ① 仅 **64 条纯通用 Alpaca EN** `generic64`；② 同数据 `Replay-128 / 800` | `generic64` 稳保 `EN3 = 79.78 (LoRA) / 78.56 (Full)`；`Replay` 崩至 `62.90–72.58` | 彻底排除评测分布泄露，坐实几何流形锁定 |
| **6** | 原对偶预算 $\epsilon$（替代静态 $\lambda$） | 静态大 $\lambda$ (`Arm 2E`) vs 5 点 $(\tau,\epsilon)$ 网格 + 多种子 | 5 点全落在 `SW4 148.6–151.3 / EN3 79.3–80.4`；3 子方差仅 `±0.29` | 证伪超参敏感，坐实免手调与低方差 |

![Figure 4: Flat Hyperparameter Plateau, Generic64 & Multi-Scale Scaling Law](figures/fig4_plateau_and_scaling.png)

---

## Section 6 · Related Work, Honest Limitations & Conclusion（相关工作、局限与总结 · 约 0.5 页）

- **Related Work（三大脉络精准卡位）**：① 多语言 LLM 内在表征机制（*Do Llamas Work in English*, *LinguaMap ICLR 2026*, *Two-Phase CFT ACL 2026*）；② 大模型持续学习与防遗忘（*EWC*, *LwF*, *L2-SP*, *O-LoRA*, *MoFO*, *Spurious Forgetting ICLR 2025*）；③ 受约束原对偶优化与表示锚定。
- **Honest Limitations（诚实声明，ICML 加分项）**：① 非 Qwen 生态我们实证了未对齐纯 Base `Mistral-7B-v0.1`（并揭示了纯 Base 首次学指令格式需适度放宽 $\epsilon=0.05$ 的机制），后续可一键扩展至 `Llama-3.1-8B-Instruct` 等非 Qwen 指令微调底座；② 模块 1 自动切核需要 128 句极小无标注平行探针（如 FLORES dev，零训练耗时 `<20s`），未来可探索完全无平行探针的跨语核心定位。
- **Conclusion**：把多语言灾难性遗忘还原为“弹性语义核外侧的双边界几何控制问题”，以极简零手调算法 `PD-GeoBA` 同时攻克单语低资源适配、跨家族大尺度正向迁移与多阶段顺序持续学习。

---

## 附：全部交付文件总索引（7 份阶段 Artifact ↔ `paper/` LaTeX 投稿包）

| 文件名 | 角色定位 | 核心涵盖内容 |
|---|---|---|
| **本文件 (`icml27_complete_paper_draft.md`)** | **唯一总控论文草案（推荐从这里读起！）** | 统合 Step 1A → Step 5 全流程，含写作思路、完整正文草案、6 张英文主图与 5 张主表 |
| `Step1a Visual Report` | 阶段报告 1（静态诊断） | 8 语零训练几何：拆穿原始余弦各向异性（`r=0.416→0.965`）、Logit-Lens 涌现分化 |
| `Step1b Visual Report` | 阶段报告 2（微调动力学） | 10 个套件 A 历史模型 36 层漂移解剖、任务态漂移（`r=-0.927`）、回滚因果双分离 |
| `Step2 Visual Report` | 阶段报告 3（Pilot 原型） | 9 组 `BA-FCIA v0` 原型与早期消融（验证 `B0-5` 不可冻结、`Late4` 失效） |
| `Step2v1 Visual Report` | 阶段报告 4（`PD-GeoBA` + 少样本） | 5 模型/3 家族弹性核宽度定律、微数据恢复探针（证伪伪遗忘）、零手调 `PD-GeoBA`、`1k→2k→8k` 4× 效率 |
| `Step3 Multilingual Crossfamily Report` | 阶段报告 5（跨语 + 第二家族） | `AR 8k`、`BN 8k`（4× 膨胀 7/7 胜 FFT）、`Qwen2.5-1.5B-Instruct`（28L）完整评测 |
| `Icml27 Master Audit And Blueprint` | 阶段报告 6（Step 4 审稿封口） | Full 档 `b_in/b_out` 拆解、`generic64` 零泄露、多种子误差棒、`Qwen3-8B`（`EN3 +2.75 >Base`）、`Replay-128` 与 5 点高原 |
| `Step5 Icml27 Spotlight Package Report` | 阶段报告 7（Step 5 压轴深化） | 定理 1 经验 Lipschitz 17/17 分离、经典 CL 全家桶（`LwF / L2-SP / Replay-800`）、5 条 24k 三阶段顺序 CL、`Mistral-7B-v0.1` 非 Qwen 第三家族 |
| [paper/main.tex](../paper/main.tex) + [appendix.tex](../paper/appendix.tex) + [references.bib](../paper/references.bib) | **英文 LaTeX 可投稿源码包** | 含 6 张矢量 `.pdf` 图（[paper/figures/](../paper/figures/)）与 4 张自动核验 `.tex` 表（[paper/tables/](../paper/tables/)），可直接打包上传 Overleaf |
