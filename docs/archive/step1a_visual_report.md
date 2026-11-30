# Step 1A 可视化报告：Qwen3-4B 跨资源梯度「三分层几何」与语言控制

本报告展示 `Qwen3-4B`（36 层，BF16，non-thinking）在 8 门严格平行语言（`EN` 参照 + `FR / ES / RU / AR / HI / BN / SW`）上的**全 36 层完整折线图**。

- 完整 37 层逐层数值表（可直接用 Excel / pandas 打开）：[all_layers_metrics.csv](../reports/step1a_three_phase_qwen3_4b/all_layers_metrics.csv)
- 完整原始 JSON（含逐样本输出与 SHA-256）：[results.json](../reports/step1a_three_phase_qwen3_4b/results.json)
- 详细中文数据摘要：[SUMMARY_ZH.md](../reports/step1a_three_phase_qwen3_4b/SUMMARY_ZH.md)

---

## 图 1：FLORES-200 逐层表征几何对比（L1–L36，N=256 平行句，相对英语）

![Qwen3-4B FLORES-200 逐层表征几何对比](figures/fig1_three_phase_geometry.png)

> [!IMPORTANT]
> **怎么看这张四联图：**
> - **(a) LinguaMap 原始余弦**在 L7 之后全部挤在 `0.93–0.998`，低资源 `SW`（红线 `0.991`）反而画在 `HI / BN` 上方，各向异性均值偏移完全掩盖了真实对齐差距。
> - **(c) Top-32 主子空间重叠度**拉出了极其干净的「**早低—中高—晚低**」钟形曲线，且 7 门语言按资源梯度严格分层（`FR 0.703 > ES 0.663 > RU 0.656 > AR 0.586 > HI 0.518 > BN 0.462 > SW 0.334`）。
> - **(d) 256 选 1 平行句跨语检索**暴露了两类截然不同的低资源瓶颈：`HI / BN`（跨脚本）从 L1 的 `14%–18%` 一路爬升到 L12 的 `58%–64%`；而 `SW`（拉丁低资源）从 L1 的 `47.7%` 随深度一路下滑到 `20%–28%`，未能进入中层共享语义空间。

---

## 图 2：晚层 Logit-Lens 语言控制涌现轨迹 & 中层子空间重叠度 vs. 下游 Belebele

![Qwen3-4B 晚层 Logit-Lens 与中层子空间预测力](figures/fig2_logit_lens_and_downstream.png)

> [!NOTE]
> - **(a)(b) 晚层语言涌现层并不固定**：`RU / SW` 在 L25–L30 已明显涌现（且 `SW` 在混语 CS 提示下掉到 `0.69`、出现 `22.9%` 英语泄漏）；`ES / FR / HI / BN` 集中在 L33–L34 陡升；`AR` 一直压到最末层 L35–L36 才涌现。
> - **(c) 几何指标与下游阅读理解的相关性**：L18 的 **Top-32 主子空间重叠度** 与下游 Belebele Logprob ACC 的线性相关高达 **`r = 0.965`**，而 LinguaMap 原始余弦仅 **`r = 0.416`**。
