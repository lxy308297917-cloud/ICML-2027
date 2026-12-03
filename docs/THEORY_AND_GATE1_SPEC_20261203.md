# 一阶干扰推导与关卡 1 实验设计（Claude，2026-12-03）

> 用途：(1) 论文中“为什么特征空间重合决定遗忘”一节的推导草稿；(2) 交给执行智能体的关卡 1 实验规格。
> 状态：推导部分供作者审阅；实验部分在 T0.1b（统一评测）完成后执行。

---

## 第一部分：推导

### 1. 设定
取模型中任意一个线性模块，如 `q_proj`、`k_proj`、`v_proj`、`o_proj`、`gate_proj`、`up_proj`、`down_proj`，写成
$$y = W x,\qquad W\in\mathbb R^{d_{out}\times d_{in}}.$$
这里 $x$ 是**这个模块的输入**：对 qkv 和 gate/up，它是经过 RMSNorm 之后的逐 token 向量；对 o_proj 和 down_proj，它是注意力或 MLP 的中间输出。

- 目标语言（如 SW）的训练数据中，进入该模块的 token 输入记为 $x_1,\dots,x_n$，拼成矩阵 $X_T\in\mathbb R^{d_{in}\times n}$。
- 输出端的误差信号 $\delta_i=\partial\mathcal L_T/\partial y_i$ 拼成 $D\in\mathbb R^{d_{out}\times n}$。
- 英语 token 的输入记为 $x_e$，其二阶矩（不去均值）为 $\Sigma_E=\mathbb E_e[x_e x_e^\top]$；目标语言的二阶矩为 $\Sigma_T=\tfrac1n X_TX_T^\top$。

### 2. 一步更新对英语的影响

#### 2.1 为什么线性层的梯度是“误差 × 输入”的外积
先看一个 token。$y=Wx$ 写成分量形式是
$$y_k=\sum_j W_{kj}\,x_j ,$$
也就是说，权重 $W_{kj}$ 只通过一条路径影响损失：它把输入的第 $j$ 维 $x_j$ 乘上自己，加到输出的第 $k$ 维 $y_k$ 上。由链式法则，
$$\frac{\partial\mathcal L}{\partial W_{kj}}=\frac{\partial\mathcal L}{\partial y_k}\cdot\frac{\partial y_k}{\partial W_{kj}}=\delta_k\cdot x_j ,\qquad \delta_k:=\frac{\partial\mathcal L}{\partial y_k}.$$
把所有 $(k,j)$ 排成矩阵，第 $k$ 行第 $j$ 列是 $\delta_k x_j$，这正是列向量 $\delta$ 与行向量 $x^\top$ 的外积：
$$\frac{\partial\mathcal L}{\partial W}=\delta\,x^\top .$$
其中 $\delta$ 是损失对这一层输出的梯度，由后面各层反向传播得到。它具体是多少不影响下面的论证，我们只用到“梯度 = $\delta$ 与 $x^\top$ 的外积”这一结构。

同一个 $W$ 会作用在一批数据里的每个 token 上，总损失是各 token 损失之和，所以梯度也是各 token 外积之和：
$$\nabla_W\mathcal L_T=\sum_{i=1}^n \delta_i x_i^\top = D X_T^\top .$$

**数字例子。** 设输入只有 2 维。某个目标语言 token 的输入 $x=(1,0)^\top$，误差 $\delta=(0.5,-0.2)^\top$，则
$$\delta x^\top=\begin{pmatrix}0.5\\-0.2\end{pmatrix}(1\;\;0)=\begin{pmatrix}0.5&0\\-0.2&0\end{pmatrix}.$$
第二列全是 0：这个 token 只“按下”了输入的第 1 维，所以只有连接第 1 维的权重会被更新，连接第 2 维的权重完全不动。

#### 2.2 更新之后，英语的输出怎么变
用 SGD 走一步：$W_{\text{new}}=W-\eta\sum_i \delta_i x_i^\top$。把一个英语 token 的输入 $x_e$ 代进去：
$$W_{\text{new}}x_e=Wx_e-\eta\sum_i \delta_i\,(x_i^\top x_e).$$
这里用到了矩阵乘法的结合律：$(\delta_i x_i^\top)\,x_e=\delta_i\,(x_i^\top x_e)$，而 $x_i^\top x_e$ 只是一个数（两个向量的点积）。于是英语输出的变化为
$$\boxed{\;\Delta y_e=\Delta W x_e=-\eta\sum_{i=1}^n \delta_i\,(x_i^\top x_e)\;}$$

**接着上面的数字例子：**
- 英语输入 $x_e=(0,1)^\top$：$x^\top x_e=0$，所以 $\Delta y_e=0$。英语用的是第 2 维，没被训练动过。
- 英语输入 $x_e=(1,1)^\top$：$x^\top x_e=1$，所以 $\Delta y_e=-\eta\,(0.5,-0.2)^\top$。英语也用到了第 1 维，被顺带改动。

**解读。** 英语输出的变化，是目标语言误差信号 $\delta_i$ 的加权和，权重是**目标语言输入与英语输入的内积** $x_i^\top x_e$。
- 如果英语输入与所有目标语言输入都正交（$x_i^\top x_e=0$），那么无论目标语言的梯度多大，这一步都不会改变英语在该模块的输出。
- 只有当两种语言的输入落在同一组方向上时，学目标语言才会“顺带”改动英语。

所以：**两种语言在某个模块的输入是否共享方向，决定了学目标语言时会不会干扰英语，以及干扰有多大。**

### 3. 对所有英语 token 平均
$$\mathbb E_e\lVert\Delta y_e\rVert^2=\eta^2\,\mathrm{tr}\!\big(X_T^\top\Sigma_E X_T\,D^\top D\big)\;\le\;\eta^2\,\lVert D\rVert_{op}^2\; n\;\mathrm{tr}(\Sigma_E\Sigma_T).$$
不等式右边分成两个因子：
- $\lVert D\rVert_{op}^2$：目标语言自己的误差大小，与英语无关，只决定整体尺度；
- $\mathrm{tr}(\Sigma_E\Sigma_T)$：**两种语言输入分布的重合程度**，决定英语会被“波及”多少。

把两个二阶矩分别做特征分解，$\Sigma_E=\sum_i\lambda_i u_iu_i^\top$，$\Sigma_T=\sum_j\mu_j v_jv_j^\top$，则
$$\mathrm{tr}(\Sigma_E\Sigma_T)=\sum_{i,j}\lambda_i\,\mu_j\,(u_i^\top v_j)^2 .$$
也就是说，要看两种语言的每一对主方向之间夹角的余弦平方，再按两边方向上的能量 $\lambda_i\mu_j$ 加权求和。

### 4. 这个量和 O_k 是什么关系
同一个量可以有不同的加权方式：
| 版本 | 公式 | 各方向的权重 |
|---|---|---|
| 能量加权（理论上的原始量） | $\rho=\dfrac{\mathrm{tr}(\Sigma_E\Sigma_T)}{\lVert\Sigma_E\rVert_F\,\lVert\Sigma_T\rVert_F}$ | $\lambda_i\mu_j$ |
| 等权、只取前 k 个方向（即 O_k） | $O_k=\tfrac1k\mathrm{tr}(P_E^kP_T^k)$ | 前 k 个方向权重都是 1，其余为 0 |
| 非对称版本 | $E_k=\dfrac{\mathrm{tr}(P_E^k\Sigma_T)}{\mathrm{tr}(\Sigma_T)}$ | 目标语言方差中落在英语前 k 维的比例 |

这里 $P_E^k$、$P_T^k$ 分别是两种语言前 $k$ 个主方向张成的投影矩阵。

**O_k 是这个量“等权”的版本。** 在残差流上，attention sink 会让 $\lambda_1$ 极大，能量加权的版本因此被一个方向主导，这正是 CKA 失效的原因；等权的 O_k 对此稳健。但在**模块输入**上，RMSNorm 已经把每个 token 归一化，谱不会那么尖，能量加权的版本也可能表现良好。

**所以，哪个版本最好，需要用实验来决定**（见第二部分）。

### 5. 与方法的联系
如果把目标语言的更新投影到英语输入主子空间的正交补上，即 $\Delta W\leftarrow\Delta W\,(I-P_E^k)$，那么对落在英语前 k 维里的输入 $x_e$，有 $\Delta y_e\approx 0$。这就是 AlphaEdit、LoRA-Null 和 Step 9 零空间方法的原理。

重合度 $O_k(\ell)$ 越高的层，投影丢掉的目标语言更新就越多：保护英语的代价是牺牲目标语言的可塑性。因此逐层重合度可以用来**按层分配保护强度**，这正是方法的出发点。

### 6. 适用范围与局限（论文里需要如实写出）
1. **一阶、单步**：只描述了一步更新，多步之后影响会累积。
2. **单模块**：上游层改变后，下游的输入 $x_e$ 本身也会变；推导没有包含这种跨层传播。
3. **优化器**：推导假设 SGD。Adam 的逐元素预条件会破坏“梯度 = 外积”的结构，更新可能偏离目标语言的输入子空间。**需要实验检验 Adam 下结论是否仍然成立。**
4. **LoRA**：$\Delta W=BA$ 的更新路径不同，但在随机初始化的期望意义下，同样依赖输入内积；需要实验确认。
5. **去不去均值**：理论上用的是不去均值的二阶矩，均值方向上的更新也会影响英语。现在的 O_32 去了均值，是否应该保留均值，也交给实验决定。

---

## 第二部分：关卡 1 实验规格（交给执行智能体）

### 目的
用实际测得的逐层（逐模块）英语漂移作为“标准答案”，检验各候选指标能不能事先预测出：哪些层会被目标语言训练干扰。然后据此确定论文最终采用的指标。

### A. 标准答案：实测漂移
- 模型与数据：Qwen3-4B、SW 8k（统一评测协议完成后再跑）。
- 短程训练：FFT 和 LoRA（r=64）各一组，步数 50 和 200；优化器 AdamW。另外加一组 **SGD 50 步**，用来检验推导本身。
- 英语探针：FLORES-EN 256 句 + 128 条通用英文指令。
- 测量：
  - (a) 每个线性模块的相对输出漂移 $\mathbb E_e\lVert\Delta W x_e\rVert^2/\mathbb E_e\lVert W x_e\rVert^2$；
  - (b) 每层残差流在答案位的漂移 $d_\ell$。
- 再加一个零训练的版本：在第 0 步计算一次梯度，用第 2 节的公式得到“预测漂移”。

### B. 候选指标（逐层或逐模块计算，全部零训练）
| 编号 | 指标 | 在哪里算 | 计算单位 | 是否去均值 | 加权方式 |
|---|---|---|---|---|---|
| M1 | O_32（现版本） | 残差流 | 句均 | 是 | 等权，k=32 |
| M2 | O_k | 模块输入 | 逐 token | 是 | 等权 |
| M3 | O_k | 模块输入 | 逐 token | 否 | 等权 |
| M4 | ρ（能量加权） | 模块输入 | 逐 token | 否 | $\lambda\mu$ |
| M5 | E_k（非对称） | 模块输入 | 逐 token | 否 | 目标语言能量占比 |
| B1 | Raw Cosine | 残差流 | 句均 | 否 | — |
| B2 | Linear CKA | 残差流 | 句均 | 是 | — |
| B3 | MEXA（逐层，不做层间汇总） | 残差流 | 位置加权句均 | — | 检索 P@1 |

对 M2–M5，k 取 {16, 32, 64}，以及按 90% 能量阈值自适应选 k。

### C. 评估方式
- **主指标**：在 36 层上，计算候选指标与实测漂移的 Spearman 相关；按模块类型分别报告，并给出平均。
- **防止过拟合**：只在 **Qwen3-4B + SW** 上选出最佳指标，然后在 **BN、AR** 以及 **Qwen3-8B 或 Llama-3.1-8B** 上直接检验，不再调整。
- **额外检验**：
  1. SGD 与 AdamW 之间的差异；
  2. 第 0 步“预测漂移”与实测漂移的吻合程度；
  3. 各指标的逐层曲线能否把核心区间和两端区分开（对比 MEXA 是否在多层上接近满分）。

### D. 通过标准
- 留出语言和留出模型上，最佳指标的平均 Spearman ≥ 0.6，且明显高于 B1–B3：**关卡 1 通过**，该指标定为论文的最终指标。
- 所有指标都 < 0.5：**关卡 1 不通过**，论文转为以测量为主线，报告给作者。

### E. 产出
- 脚本：`scripts/gate1_interference_vs_overlap.py`
- 结果：`results/gate1/*.json`
- 报告：`docs/GATE1_REPORT.md`（含逐层曲线图）
- 预计耗时：短程训练 6–8 组，每组 10–20 分钟；指标计算都是一次前向，可以忽略。

### F. 附带小实验（组会前）：attention sink 的因果检验
在 5 个模型上，分别用以下三种方式处理后，重新计算 19 种语言的逐层 Raw Cosine：
(a) 去掉 token 0；(b) 去掉尖峰所在的 top-3 维；(c) 减去在 sink 方向上的投影。
检验 B6 处的平台和 0.95–0.99 的数值集中现象是否消失。产出 `results/gate1/sink_ablation_rawcos.json` 和一张对比图。
