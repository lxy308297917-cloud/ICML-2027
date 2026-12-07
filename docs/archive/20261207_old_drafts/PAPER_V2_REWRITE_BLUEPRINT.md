# ICML 2027 论文 V2 全面改写蓝图（Single Source of Truth）

- 更新日期：2026-12-07
- 适用分支：`main` (`fe95368`, tag `v2-week1-complete-20261206`) + `rev1206/week2-sprint`
- 原则：全部数字严格来自 V2 零截断（`max_length=8192, clip=0`）与 FP32-master（`lr=1e-5`）真源 JSON；彻底剔除 `results/legacy/` 与旧纯 BF16 结论。

---

## 1. 必须立即删除/替换的旧版 `paper/main.tex` 过时主张

| 旧版 `paper/main.tex` 位置 | 过时内容（必须删除） | V2 真源替换内容 |
|---|---|---|
| Title / Abstract (`L15-24`) | 仅聚焦 `PD-GeoBA` + "Non-Parallel Core Partition" | 升级为统一框架 **Geometry-Guided Core Protection**：主方法 **`GeoNS-FFT V2 (k=0..192)`**（$O_{32}$-guided whitened null-space projection in FP32-master post-AdamW space, outer-open）+ 零数据极限 **`GeoFreeze` (`M1-FFT`)** + 表示锚点变体/LoRA 线 **`PD-GeoBA`** |
| Sec 2.1 (`L47-96`) | 提及"非平行单语版 $O_{32}$"；旧截断 MC 分数 | 严格使用平行 FLORES-200（`N=256`）版 $O_{32}$ + 诚实汇报 Gate 1（明确非平行代理不可替代平行校准）；引入 **3 独立模型家族 V2 零截断表**（`tab1_v2_ch3_multifamily.tex` + `fig1_v2_ch3_multifamily_bars.pdf`）：Qwen3-4B (`3-Bench r=+0.960`), Llama-3.1-8B (`+0.880`), Mistral-7B-v0.1 (`+0.926`), $O_{32}$ 全部排名 #1 |
| Sec 2.2 (`L97-119`) | 旧纯 BF16 17 模型 Post-SFT $O_{32}$ 与旧 MoFO 回滚 | 替换为 **FP32-master `lr=1e-5` 双重分离回滚（`FFT` + `MoFO`）**（`tab4_v2_causal_e4_e3.tex` + `fig3_v2_ch4_causal_e4_e3.pdf` Panel a）与 **14 模型 FP32-master Post-SFT $O_{32}$ 闭环**（`r=+0.9736, partial_r=+0.9201`，Panel b） |
| Sec 3 (`L121-179`) | 仅介绍 `PD-GeoBA` | 提出统一 **Geometry-Guided Core Protection** 算法族：Step 1 $O_{32}(\ell)$ 自动核心识别 → Step 2 全参主力 **`GeoNS-FFT V2`**（外层自由 `k_min=0` + 核心层等权白化零空间投影 `k_max=192`，平衡 math+inst+code 256 校准，零训练期英文前向）+ 零数据极限 **`GeoFreeze`** + LoRA/表示锚点变体 **`PD-GeoBA`** |
| Sec 4.2 (`L193-201`) | 旧纯 BF16 `lr=5e-5` 全参表（存在 AdamW 舍入伪影与未修复 Replay/LwF） | 替换为 **FP32-Master `lr=1e-5` 13-模型全参主表**（`tab2_v2_main_fullparam.tex` + `fig2_v2_ch4_fullparam_pareto.pdf`），同步报告 `FFT_DEV_PROTOCOL.md` 选定步与统一 `step_500` 对齐，附 10,000 次配对 Bootstrap 显著性（`REV1206_WEEK1_SIGNIFICANCE_REPORT.md`） |
| Sec 4.3 (`L202-274`) | 旧截断 8B / 跨语种 / 顺序 CL 数字 | 替换为 **V2 零截断 22-LoRA 复测表**（`tab3_v2_lora_generality.tex` + `fig4_v2_ch5_lora_generality.pdf`）+ 即将完成的 **Bengali BN 8k 全参 5-arm 对照**（`W2-4`） |
| Sec 5 Limitations (`L295`) | 遗漏 off-policy SFT 对照 | 明确引用 `T0.2 EN-FFT` 对照（含 `lr=1e-5` FP32-master 复测），诚实界定“遗忘包含显著 off-policy SFT 分布漂移，本文核心贡献在于几何定位核心层并消除全参更新冲突” |

---

## 2. 已就绪的 V2 论文图表真源清单

### Figures (`paper/figures_v2/`, 300 dpi PDF + PNG)
1. `fig1_v2_ch3_multifamily_bars.{pdf,png}` — 3 独立模型家族（Qwen3-4B / Llama-3.1-8B / Mistral-7B-v0.1）19 语 V2 相关性对比
2. `fig2_v2_ch4_fullparam_pareto.{pdf,png}` — 全参 `lr=1e-5` FP32-Master Pareto 前沿 + 两因子消融箭头（`Uniform-Ridge → Uniform-NS/GPM → GeoNS-FFT V2 k=0..192`）
3. `fig3_v2_ch4_causal_e4_e3.{pdf,png}` — (a) E4 `FFT` & `MoFO` 核层/外层双重分离因果回滚；(b) E3 14 模型 FP32-Master Post-SFT $O_{32}$ 闭环
4. `fig4_v2_ch5_lora_generality.{pdf,png}` — Qwen3-8B / Llama-3.1-8B / 3-Stage Sequential CL (`SW→AR→BN`) V2 零截断泛化性

### LaTeX Tables (`paper/tables_v2/`)
1. `tab1_v2_ch3_multifamily.tex` — 第 3 章 3 家族相关性主表
2. `tab2_v2_main_fullparam.tex` — 第 4 章全参主表（含 10k 配对 Bootstrap 显著性星标）
3. `tab3_v2_lora_generality.tex` — 第 5 章 8B / 跨语种 / 3 阶段顺序 CL V2 泛化表
4. `tab4_v2_causal_e4_e3.tex` — E4 双重分离回滚因果表

---

## 3. 待合入的最终实验补丁（空闲 GPU 就绪后自动补齐）
1. `W2-3` (`en_fft_8k_lr1e5_fp32m` EN3 尾项，~15 分钟) → 填入 Limitations / Control
2. `W2-4`（Bengali `BN 8k` 全参 5 arm，`lr=1e-5` FP32-master）→ 新增 `tab5_v2_bn_fullparam.tex`
3. `W3-1`（`sw_inverted_o32_k0_192` 反置层分配消融）→ 补齐三向层分配证据（`O_32` vs `Uniform` vs `Inverted`）
4. `W3-2`（`seed=43, 44` 多随机种子）→ 汇报 3-seed mean ± std
