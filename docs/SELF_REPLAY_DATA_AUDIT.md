# 自生成英文数据排查报告：`qwen3_4b_self_replay_800.jsonl`

- 排查时间：2026-12-04 23:53:24 CST（纯 CPU） | 数据真源：`results/rev1204_self_replay_audit/self_replay_data_audit.json`
- 目标文件：`/data1/lixiaoyang/checkpoints/icml27_step10_cache/qwen3_4b_self_replay_800.jsonl`（共 `800` 条；训练脚本 `load_self_replay_en(max_len=512)` 实际保留 `788` 条，过滤 `12` 条监督 token `< 8` 的超短样本）
- 生成脚本：`scripts/step10_build_self_replay_and_fisher.py`（L42–113）

## 1. 生成设置（事实核查）

| 配置项 | 实际值 | 代码依据 |
|---|---|---|
| 底座模型 | `/data0/users/lixiaoyang/models/Qwen3-4B` (`bfloat16`, `sdpa`) | `step10_build_self_replay_and_fisher.py` L32, L223–225 |
| 提示来源 | `/data0/users/lixiaoyang/reproductions/en_sw_paired_lora8k/inputs/en_train.jsonl`（总 `8000` 条，等步长采样 800 条） | L33, L50–52 |
| `enable_thinking` | **`False`**（显式关闭） | L71–76 (`apply_chat_template(..., enable_thinking=False)`) |
| 采样参数 | **`do_sample=False`**（贪婪解码；底座 `generation_config.json` 中 `temperature=0.6, top_p=0.95, top_k=20` 在贪婪模式下被忽略） | L82–88 |
| `max_new_tokens` | **`256`**（输入 prompt 亦截断至 `max_length=256`，`batch_size=32`, `padding_side='left'`） | L42, L79, L84, L215 |
| `skip_special_tokens` | **`True`** | L90 |
| 空输出回退 | 若生成去空白后为空则回退原 `en_train.jsonl` 输出（实测空输出 `0` 条；与原 `en_train.jsonl` 输出逐字一致 `10` 条） | L92–94 |

## 2. 回答长度分布（字符数与 Qwen3-4B Token 数）

| 统计对象 | N | Mean | Std | Min | P10 | P25 | P50 (中位数) | P75 | P90 | P95 | P99 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 自生成回答（全部 800，字符数） | 800 | **768.8** | 420.51 | 4 | 124.1 | 388.8 | 881.0 | 1123.2 | 1253.1 | 1314.2 | 1429.1 | 1596 |
| 自生成回答（全部 800，Token 数） | 800 | **178.41** | 92.16 | 2 | 28.0 | 91.5 | 254.0 | 256.0 | 256.0 | 256.0 | 256.0 | 257 |
| 训练实际加载（788 条，字符数） | 788 | 771.54 | 418.72 | 18 | 129.7 | 399.2 | 881.0 | 1126.0 | 1254.3 | 1316.6 | 1430.2 | 1596 |
| 训练实际加载（788 条，Token 数） | 788 | 178.84 | 91.51 | 6 | 29.0 | 92.0 | 254.0 | 256.0 | 256.0 | 256.0 | 256.0 | 257 |
| 对照：原 `en_train.jsonl` 同 800 题（字符数） | 800 | 643.85 | 770.51 | 3 | 43.0 | 103.0 | 381.5 | 989.2 | 1621.6 | 1901.9 | 2617.7 | 9796 |
| 对照：原 `en_train.jsonl` 同 800 题（Token 数） | 800 | 133.74 | 157.85 | 1 | 10.0 | 25.0 | 84.5 | 201.5 | 333.0 | 390.0 | 500.0 | 2068 |

## 3. 截断率与特殊标记核查（全部 800 条）

- **触顶 `max_new_tokens=256` 截断情况**：
  - Token 数 `>= 250`：**`406/800`（`50.75%`）**
  - Token 数 `>= 255`：**`398/800`（`49.75%`）**
  - Token 数 `== 256`：**`377/800`（`47.12%`）**；`> 256`：`3/800`
  - 末尾非句末标点（未正常收句）：**`418/800`（`52.25%`）**
  - 完整 chat 序列超过 `max_len=512` token：`21/800`
- **特殊标记与格式统计**：
  - `<think>`：**`0/800`**；`</think>`：**`0/800`**；`<thought>`/`</thought>`：`0/800`
  - `<|im_start|>`：`0/800`；`<|im_end|>`：`0/800`；`<|endoftext|>`：`0/800`
  - 含 Markdown 加粗/列表（`**`、`- `、`1. `）：**`642/800`（`80.25%`）**
  - 含代码块 `` ``` ``：`40/800`；含中文字符：`1/800`
  - 空输出：`0/800`；与原 `en_train.jsonl` 输出逐字一致：`10/800`
