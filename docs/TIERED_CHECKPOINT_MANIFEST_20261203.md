# T0.1b 全部 99 个 Checkpoint 分档重测清单（待作者确认）

> 总计 **99** 个有效 checkpoint（磁盘路径 100% 核验通过）：**第 1 档（立即测）：19 个** ｜ **第 2 档（定叙事后按需测）：70 个** ｜ **第 3 档（旧实现/已替换，不测）：10 个**。

---

## 第 1 档（Tier 1，共 19 个 — 主表核心、干净经典 CL 基线与中层回滚）

| # | `arm_id` | 类型 | 对应论文表 / 实验 | 说明 |
|---:|---|---|---|---|
| 1 | `qwen3_4b_base` | `base` | 表 2A / 2B / 1C（公共 Base） | Qwen3-4B 基座，所有 Δpp 基准 |
| 2 | `sw_fft` | `full` | 表 2B（主表 Full-Rank） | 全参微调上界（36L） |
| 3 | `sw_mofo` | `full` | 表 2B（主表稀疏代表） | 动态稀疏 MoFO（16.7% 预算） |
| 4 | `sw_edge` | `full` | 表 2B（主表稀疏代表） | 固定边缘层 Edge-6L（16.7% 预算） |
| 5 | `baseline_linguamap_late4` | `full` | 表 2B（主表末层对照） | LinguaMap-Late4（仅微调 B32–35） |
| 6 | `baseline_lora_r64_all36` | `lora` | 表 2A（主表 LoRA） | 标准全层 LoRA（r=64, 132M） |
| 7 | `s6_sw_lora_r46_all36` | `lora` | 表 2A（主表参数对齐 LoRA） | 参数量对齐全层 LoRA（r=46, 95M） |
| 8 | `pd_geoba_lora` | `lora` | 表 2A（本文主方法 LoRA） | PD-GeoBA-LoRA（seed42, 95M） |
| 9 | `pd_geoba_full` | `full` | 表 2B（本文主方法 Full） | PD-GeoBA-Full（seed42, 2.62B） |
| 10 | `fix_lwf_kl_lora` | `lora` | 表 2A（替换旧 LwF-KL LoRA） | Step 9D 修复后对称 LwF-KL LoRA（EN3=80.66） |
| 11 | `clean_self_replay_lora` | `lora` | 表 2A（替换旧 Replay LoRA） | Step 10 干净基线 on-policy Self-Replay LoRA |
| 12 | `clean_ewc_lora` | `lora` | 表 2A（新增经典正则基线） | Step 10 干净基线在线 Fisher EWC LoRA |
| 13 | `clean_self_replay_fft` | `full` | 表 2B（替换旧 Replay FFT） | Step 10 干净基线 on-policy Self-Replay FFT |
| 14 | `clean_ewc_fft` | `full` | 表 2B（新增经典正则基线） | Step 10 干净基线在线 Fisher EWC FFT |
| 15 | `clean_lwf_kl_fft` | `full` | 表 2B（替换旧 LwF-KL FFT） | Step 10 干净基线对称 LwF-KL FFT |
| 16 | `mofo_mid_rollback` | `full` | 表 1C（中层回滚因果检验） | MoFO-MidRollback（B14–23 回滚至 Base） |
| 17 | `fft_mid_rollback` | `full` | T2.1 优先强基线（零训练） | FFT-MidRollback（B14–23 回滚至 Base） |
| 18 | `lora_mid_rollback` | `lora` | T2.1 优先强基线（零训练） | LoRA-MidRollback（B14–23 回滚至 Base） |
| 19 | `s6_sw_geo_b14_23_noanchor` | `lora` | 表 2A / 表 5（核心冻核消融） | Geo-NoAnchor（仅冻 B14–23，无锚点） |

---

## 第 2 档（Tier 2，共 70 个 — 等阶段 1 叙事确定后再按需测）

| # | `arm_id` | 类型 | 对应论文表 / 实验 | 说明 |
|---:|---|---|---|---|
| 1 | `sw_spread` | `full` | 表 2B（其余等预算稀疏基线） | Spread-6L（均匀分散 6 层，16.7%） |
| 2 | `sw_hft` | `full` | 表 2B（其余等预算稀疏基线） | HFT（随机 42 矩阵，16.7%） |
| 3 | `sw_ssu` | `full` | 表 2B（其余等预算稀疏基线） | SSU（EN 校准列稀疏，16.7%） |
| 4 | `pd_geoba_lora_seed43` | `lora` | 表 2A（多 seed 方差） | PD-GeoBA-LoRA seed43 |
| 5 | `pd_geoba_lora_seed44` | `lora` | 表 2A（多 seed 方差） | PD-GeoBA-LoRA seed44 |
| 6 | `pd_geoba_full_seed43` | `full` | 表 2B（多 seed 方差） | PD-GeoBA-Full seed43 |
| 7 | `mofo_outer_rollback` | `full` | 表 1C（外层回滚对照） | MoFO-OuterRollback（非核层回滚） |
| 8 | `s6_sw_geo_b14_23_fixed_lam05` | `lora` | 表 5（Step 6 固定 λ 消融） | 同核 B14–23 + 固定 λ=0.5 |
| 9 | `s6_sw_geo_b14_23_fixed_lam10` | `lora` | 表 5（Step 6 固定 λ 消融） | 同核 B14–23 + 固定 λ=1.0 |
| 10 | `s6_sw_geo_b14_23_lwf` | `lora` | 表 5（Step 6 同核 LwF 消融） | 同核 B14–23 + LwF-KL |
| 11 | `s6_sw_geo_b14_23_replay128` | `lora` | 表 5（Step 6 同核 Replay 消融） | 同核 B14–23 + Replay-128 |
| 12 | `s6_sw_fixed_center_b13_22_noanchor` | `lora` | 表 5（Step 6 启发式冻中层） | Fixed-Center B13–22 无锚点 |
| 13 | `s6_sw_fixed_center_b13_22_pd` | `lora` | 表 5（Step 6 启发式冻中层） | Fixed-Center B13–22 + PD 锚点 |
| 14 | `s6_sw_fixed_early_b6_15_pd` | `lora` | 表 5（Step 6 偏移冻层消融） | Shifted-Early B6–15 + PD 锚点 |
| 15 | `s6_sw_fixed_late_b20_29_pd` | `lora` | 表 5（Step 6 偏移冻层消融） | Shifted-Late B20–29 + PD 锚点 |
| 16 | `all_layer_pd_lora` | `lora` | 表 1 / 表 5（不冻核仅 PD 锚点） | All-Layer-PD LoRA（全层开 + PD） |
| 17 | `sw_ablation_bin_only_lora` | `lora` | 附录消融（单边界 b_in） | 仅入口边界 b_in 锚点 LoRA |
| 18 | `sw_ablation_bout_only_lora` | `lora` | 附录消融（单边界 b_out） | 仅出口边界 b_out 锚点 LoRA |
| 19 | `sw_ablation_generic64_lora` | `lora` | 附录消融（通用 64 条锚点） | 64 条通用英文锚点 LoRA |
| 20 | `sw_ablation_bin_only_full` | `full` | 附录消融（单边界 b_in） | 仅入口边界 b_in 锚点 Full |
| 21 | `sw_ablation_bout_only_full` | `full` | 附录消融（单边界 b_out） | 仅出口边界 b_out 锚点 Full |
| 22 | `sw_ablation_generic64_full` | `full` | 附录消融（通用 64 条锚点） | 64 条通用英文锚点 Full |
| 23 | `sw_sens_eps010_lora` | `lora` | 附录敏感性（ε=0.010） | PD 漂移阈值 ε=0.010 消融 |
| 24 | `sw_sens_eps025_lora` | `lora` | 附录敏感性（ε=0.025） | PD 漂移阈值 ε=0.025 消融 |
| 25 | `sw_sens_tau080_lora` | `lora` | 附录敏感性（τ=0.80） | 自动核阈值 τ=0.80 消融 |
| 26 | `sw_sens_tau090_lora` | `lora` | 附录敏感性（τ=0.90） | 自动核阈值 τ=0.90 消融 |
| 27 | `ar_fft` | `full` | 表 4（跨语种 AR 8k） | AR 全参微调 FFT |
| 28 | `ar_mofo` | `full` | 表 4（跨语种 AR 8k） | AR MoFO |
| 29 | `ar_lora_g00` | `lora` | 表 4（跨语种 AR 8k） | AR 全层 LoRA (G00) |
| 30 | `ar_linguamap_late4` | `full` | 表 4（跨语种 AR 8k） | AR LinguaMap-Late4 |
| 31 | `ar_pd_geoba_lora` | `lora` | 表 4（跨语种 AR 8k） | AR PD-GeoBA-LoRA |
| 32 | `ar_pd_geoba_full` | `full` | 表 4（跨语种 AR 8k） | AR PD-GeoBA-Full |
| 33 | `s6_ar_geo_b11_25_noanchor` | `lora` | 表 5（Step 6 AR 消融） | AR 自动宽核 B11–25 无锚点 |
| 34 | `s6_ar_fixed_center_b13_22_noanchor` | `lora` | 表 5（Step 6 AR 消融） | AR 固定中层 B13–22 无锚点 |
| 35 | `s6_ar_fixed_center_b13_22_pd` | `lora` | 表 5（Step 6 AR 消融） | AR 固定中层 B13–22 + PD |
| 36 | `bn_fft` | `full` | 表 4（跨语种 BN 8k） | BN 全参微调 FFT |
| 37 | `bn_linguamap_late4` | `full` | 表 4（跨语种 BN 8k） | BN LinguaMap-Late4 |
| 38 | `bn_lora_all36` | `lora` | 表 4（跨语种 BN 8k） | BN 全层 LoRA |
| 39 | `bn_pd_geoba_lora` | `lora` | 表 4（跨语种 BN 8k） | BN PD-GeoBA-LoRA |
| 40 | `bn_pd_geoba_full` | `full` | 表 4（跨语种 BN 8k） | BN PD-GeoBA-Full |
| 41 | `seq3_fft_sw_ar_bn` | `full` | 附录 E（顺序 CL SW→AR→BN） | 三语顺序 FFT |
| 42 | `seq3_lora_all36_sw_ar_bn` | `lora` | 附录 E（顺序 CL SW→AR→BN） | 三语顺序 LoRA-All36 |
| 43 | `seq3_pd_geoba_sw_ar_bn_lora` | `lora` | 附录 E（顺序 CL SW→AR→BN） | 三语顺序 PD-GeoBA-LoRA |
| 44 | `seq3_pd_geoba_enonly_sw_ar_bn` | `lora` | 附录 E（顺序 CL 消融） | 三语顺序仅 EN 锚点消融 |
| 45 | `rev3_pd_geoba_bn_ar_sw_lora` | `lora` | 附录 E（顺序 CL 反序） | 反序 BN→AR→SW PD-GeoBA-LoRA |
| 46 | `q25_base` | `base` | 表 3（跨模型 Qwen2.5-1.5B） | Qwen2.5-1.5B-Instruct Base |
| 47 | `q25_fft` | `full` | 表 3（跨模型 Qwen2.5-1.5B） | Qwen2.5-1.5B FFT |
| 48 | `q25_linguamap_late4` | `full` | 表 3（跨模型 Qwen2.5-1.5B） | Qwen2.5-1.5B LinguaMap-Late4 |
| 49 | `q25_lora_all28` | `lora` | 表 3（跨模型 Qwen2.5-1.5B） | Qwen2.5-1.5B LoRA-All28 |
| 50 | `q25_pd_geoba_lora` | `lora` | 表 3（跨模型 Qwen2.5-1.5B） | Qwen2.5-1.5B PD-GeoBA-LoRA |
| 51 | `q25_pd_geoba_full` | `full` | 表 3（跨模型 Qwen2.5-1.5B） | Qwen2.5-1.5B PD-GeoBA-Full |
| 52 | `q3_8b_base` | `base` | 表 3（跨模型 Qwen3-8B） | Qwen3-8B Base |
| 53 | `q3_8b_linguamap_late4` | `lora` | 表 3（跨模型 Qwen3-8B） | Qwen3-8B LinguaMap-Late4 |
| 54 | `q3_8b_lora_all36` | `lora` | 表 3（跨模型 Qwen3-8B） | Qwen3-8B LoRA-All36 (r=64) |
| 55 | `q3_8b_lora_r44_all36` | `lora` | 表 3（跨模型 Qwen3-8B） | Qwen3-8B LoRA-All36 (r=44 matched) |
| 56 | `q3_8b_lwf_kl_lora` | `lora` | 表 3（跨模型 Qwen3-8B） | Qwen3-8B LwF-KL LoRA |
| 57 | `q3_8b_geo_b13_23_noanchor` | `lora` | 表 3（跨模型 Qwen3-8B） | Qwen3-8B Geo-NoAnchor (B13–23) |
| 58 | `q3_8b_pd_geoba_lora` | `lora` | 表 3（跨模型 Qwen3-8B） | Qwen3-8B PD-GeoBA-LoRA |
| 59 | `mistral7b_base` | `base` | 表 3（跨模型 Mistral-7B） | Mistral-7B-v0.1 Base |
| 60 | `mistral7b_linguamap_late4` | `lora` | 表 3（跨模型 Mistral-7B） | Mistral-7B LinguaMap-Late4 |
| 61 | `mistral7b_lora_all32` | `lora` | 表 3（跨模型 Mistral-7B） | Mistral-7B LoRA-All32 |
| 62 | `mistral7b_pd_geoba_lora` | `lora` | 表 3（跨模型 Mistral-7B） | Mistral-7B PD-GeoBA-LoRA (ε=0.015) |
| 63 | `mistral7b_pd_geoba_lora_eps05` | `lora` | 表 3（跨模型 Mistral-7B） | Mistral-7B PD-GeoBA-LoRA (ε=0.05) |
| 64 | `llama31_8b_base` | `base` | 表 3（跨模型 Llama-3.1-8B） | Llama-3.1-8B-Instruct Base |
| 65 | `llama31_8b_linguamap_late4` | `lora` | 表 3（跨模型 Llama-3.1-8B） | Llama-3.1-8B LinguaMap-Late4 |
| 66 | `llama31_8b_lora_all32` | `lora` | 表 3（跨模型 Llama-3.1-8B） | Llama-3.1-8B LoRA-All32 (r=64) |
| 67 | `llama31_8b_lora_matched_all32` | `lora` | 表 3（跨模型 Llama-3.1-8B） | Llama-3.1-8B LoRA-All32 (r=46 matched) |
| 68 | `llama31_8b_lwf_kl_lora` | `lora` | 表 3（跨模型 Llama-3.1-8B） | Llama-3.1-8B LwF-KL LoRA |
| 69 | `llama31_8b_geo_noanchor` | `lora` | 表 3（跨模型 Llama-3.1-8B） | Llama-3.1-8B Geo-NoAnchor (B9–17) |
| 70 | `llama31_8b_pd_geoba_lora` | `lora` | 表 3（跨模型 Llama-3.1-8B） | Llama-3.1-8B PD-GeoBA-LoRA |

---

## 第 3 档（Tier 3，共 10 个 — 旧实现/已替换/诊断过渡版，不测）

| # | `arm_id` | 类型 | 对应论文表 / 实验 | 不测原因 |
|---:|---|---|---|---|
| 1 | `baseline_replay_lora_all36` | `lora` | 旧表 2A（已废弃） | 旧 128 条高权重复过拟合 Replay LoRA，已被 clean_self_replay_lora 替换 |
| 2 | `baseline_replay800_lora` | `lora` | 旧表 2A（已废弃） | 旧 800 条弱答案毒化 Replay LoRA，已被 clean_self_replay_lora 替换 |
| 3 | `baseline_l2sp_lora` | `lora` | 旧表 2A（已废弃） | 旧 L2-SP LoRA（实现即普通 weight decay，已被 clean_ewc_lora 替换） |
| 4 | `baseline_lwf_kl_lora` | `lora` | 旧表 2A（已废弃） | 旧非对称 KL bug 版 LwF-KL LoRA，已被 fix_lwf_kl_lora 替换 |
| 5 | `baseline_replay_fft` | `full` | 旧表 2B（已废弃） | 旧 128 条过拟合 Replay FFT，已被 clean_self_replay_fft 替换 |
| 6 | `baseline_lwf_kl_full_w01` | `full` | 旧表 2B（已废弃） | 旧非对称 KL / 权重过大 LwF-KL FFT，已被 clean_lwf_kl_fft 替换 |
| 7 | `fix_lwf_kl_fft` | `full` | Step 9D 过渡版（已替换） | Step 9D w=0.5 过强振荡 LwF-KL FFT，已被 Step 10 w=0.05 clean_lwf_kl_fft 替换 |
| 8 | `fix_replay800_lora` | `lora` | Step 9D 过渡版（已替换） | Step 9D off-policy Replay800 LoRA（仍受弱答案毒化），已被 Step 10 on-policy 替换 |
| 9 | `fix_replay800_fft` | `full` | Step 9D 过渡版（已替换） | Step 9D off-policy Replay800 FFT，已被 Step 10 on-policy 替换 |
| 10 | `clean_lwf_sw_only_lora` | `lora` | Step 10 诊断对照（非主表） | 仅在 SW 数据上做 LwF 蒸馏的机制诊断对照（EN3 仅 72.20），不入主表 |
