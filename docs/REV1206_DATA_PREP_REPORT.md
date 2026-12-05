# Rev1206 Task W1-0 数据准备报告（无截断 Self-Replay 768 + 256 均衡英语校准集）

- 完成时间：2026-12-05 22:20:37 CST | 数据真源：`results/rev1206_data_prep/w1_0_data_prep_summary.json`

## 1. 无截断 Self-Replay 英文数据（`max_new_tokens=768`）
- 路径：`/data1/lixiaoyang/checkpoints/icml27_step10_cache/qwen3_4b_self_replay_800_max768.jsonl`（旧版 `qwen3_4b_self_replay_800.jsonl` 保持原样未覆盖）
- 样本数：`800`；平均 token：`344.84`（P50 `257.0` / P90 `768.0` / Max `770`）
- 触顶截断率：`>=760 tok` = **`19.5%`** (`156/800`)；`==768 tok` = **`18.12%`** (`145/800`)
- `<think>` 标记：`2/800`；`max_len=1024` 有效加载条数：**`794/800`**

## 2. 零泄漏 256 条均衡英文校准集与子空间缓存 V2
- 校准集：`/data1/lixiaoyang/datasets/rev1206_calib/en_calib_256_balanced.jsonl`（`math: 85, instruction: 85, code: 86`，与 GSM8K test/dev、HumanEval+、MBPP-dev 重叠均为 **`0`**）
- 子空间缓存：`/data1/lixiaoyang/checkpoints/icml27_step9_cache/qwen3_4b_en_subspaces_v2_256bal.pt`（rank=256，全 36 层 × 4 输入位点）

## 3. 核心区段（B12–23）保护子空间能量覆盖率对照（V1 `space-v3` vs V2 `256bal`）

| 探针集 | V1 (`space-v3`, 0 code) Core 4-Grp 均 | **V2 (`256bal`, 86 code) Core 4-Grp 均** | Δ (V2 − V1) |
|---|---:|---:|---:|
| `gsm8k_test_64` | 0.5992 | **0.5895** | -0.0097 |
| `humaneval_plus_64` | 0.4674 | **0.6041** | +0.1367 |
| `sw_train_64` | 0.4223 | **0.4536** | +0.0313 |
