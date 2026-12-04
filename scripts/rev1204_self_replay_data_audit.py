#!/usr/bin/env python3
"""
Rev1204 Item 4 (CPU Audit): Factual inspection of qwen3_4b_self_replay_800.jsonl.

Checks:
  1. Generation settings recorded in scripts/step10_build_self_replay_and_fisher.py and base generation_config.json.
  2. Answer length distribution (characters and Qwen3-4B tokens: mean, std, min, p10/p25/p50/p75/p90/p95/p99, max),
     both on all 800 rows and on the 788 rows kept by load_self_replay_en(max_len=512).
  3. Truncation rate near max_new_tokens=256 (e.g. tok_len >= 250, >= 255, == 256).
  4. Presence of <think>, </think>, chat template tags, empty/fallback rows, and style markers.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
from transformers import AutoTokenizer

ROOT = Path("/data0/users/lixiaoyang/multilingual-cl-icml27")
BASE_MODEL = Path("/data0/users/lixiaoyang/models/Qwen3-4B")
SELF_REPLAY_JSONL = Path("/data1/lixiaoyang/checkpoints/icml27_step10_cache/qwen3_4b_self_replay_800.jsonl")
EN_RAW_JSONL = Path("/data0/users/lixiaoyang/reproductions/en_sw_paired_lora8k/inputs/en_train.jsonl")
OUT_JSON = ROOT / "results" / "rev1204_self_replay_audit" / "self_replay_data_audit.json"
OUT_MD = ROOT / "docs" / "SELF_REPLAY_DATA_AUDIT.md"


def summarize_dist(arr: List[int]) -> Dict[str, float]:
    a = np.asarray(arr, dtype=np.float64)
    return {
        "n": int(len(a)),
        "mean": round(float(a.mean()), 2),
        "std": round(float(a.std()), 2),
        "min": int(a.min()),
        "p10": round(float(np.percentile(a, 10)), 1),
        "p25": round(float(np.percentile(a, 25)), 1),
        "p50": round(float(np.percentile(a, 50)), 1),
        "p75": round(float(np.percentile(a, 75)), 1),
        "p90": round(float(np.percentile(a, 90)), 1),
        "p95": round(float(np.percentile(a, 95)), 1),
        "p99": round(float(np.percentile(a, 99)), 1),
        "max": int(a.max()),
    }


def main():
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(BASE_MODEL), local_files_only=True)
    gen_cfg = json.loads((BASE_MODEL / "generation_config.json").read_text(encoding="utf-8"))

    rows = [json.loads(l) for l in SELF_REPLAY_JSONL.open("r", encoding="utf-8") if l.strip()]
    raw_all = [json.loads(l) for l in EN_RAW_JSONL.open("r", encoding="utf-8") if l.strip()] if EN_RAW_JSONL.exists() else []
    raw_by_id = {r.get("id"): r for r in raw_all if "id" in r}

    char_lens = []
    tok_lens = []
    prompt_char_lens = []
    prompt_tok_lens = []
    full_seq_lens = []

    kept_788_char = []
    kept_788_tok = []
    dropped_reasons = []

    tag_patterns = {
        "<think>": re.compile(r"<think>", re.IGNORECASE),
        "</think>": re.compile(r"</think>", re.IGNORECASE),
        "think_word_tag": re.compile(r"</?thought>", re.IGNORECASE),
        "<|im_start|>": re.compile(r"<\|im_start\|>"),
        "<|im_end|>": re.compile(r"<\|im_end\|>"),
        "<|endoftext|>": re.compile(r"<\|endoftext\|>"),
        "markdown_bold_or_list": re.compile(r"(^\s*[-*]\s+|\*\*|\n\d+\.\s+)", re.MULTILINE),
        "code_fence": re.compile(r"```"),
    }
    tag_counts = {k: 0 for k in tag_patterns}

    exact_fallback_matches = 0
    empty_outputs = 0
    tok_ge_250 = 0
    tok_ge_255 = 0
    tok_eq_256 = 0
    tok_gt_256 = 0
    ends_terminal_punct = 0
    ends_mid_word_or_incomplete = 0
    cjk_rows = 0

    for idx, r in enumerate(rows):
        inst = r.get("instruction", "")
        out = r.get("output", "")
        if not out.strip():
            empty_outputs += 1
        raw_match = raw_by_id.get(r.get("id"))
        if raw_match and raw_match.get("output", "").strip() == out.strip() and out.strip():
            exact_fallback_matches += 1

        c_len = len(out)
        t_ids = tok(out, add_special_tokens=False)["input_ids"]
        t_len = len(t_ids)
        char_lens.append(c_len)
        tok_lens.append(t_len)

        p_char = len(inst)
        p_tok = len(tok(inst, add_special_tokens=False)["input_ids"])
        prompt_char_lens.append(p_char)
        prompt_tok_lens.append(p_tok)

        if t_len >= 250:
            tok_ge_250 += 1
        if t_len >= 255:
            tok_ge_255 += 1
        if t_len == 256:
            tok_eq_256 += 1
        if t_len > 256:
            tok_gt_256 += 1

        stripped = out.rstrip()
        if stripped and stripped[-1] in ".!?\"'`)]}":
            ends_terminal_punct += 1
        else:
            ends_mid_word_or_incomplete += 1

        if re.search(r"[\u4e00-\u9fff]", out):
            cjk_rows += 1

        for k, pat in tag_patterns.items():
            if pat.search(out):
                tag_counts[k] += 1

        # Exact load_self_replay_en logic from step10_train_clean_baselines.py
        p_str = tok.apply_chat_template(
            [{"role": "user", "content": inst}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        f_str = tok.apply_chat_template(
            [{"role": "user", "content": inst}, {"role": "assistant", "content": out}],
            tokenize=False, add_generation_prompt=False, enable_thinking=False,
        )
        p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
        f_ids_raw = tok(f_str, add_special_tokens=False)["input_ids"]
        f_ids = f_ids_raw[:512]
        full_seq_lens.append(len(f_ids_raw))
        pl = min(len(p_ids), len(f_ids))
        labels = [-100] * pl + f_ids[pl:]
        n_sup = sum(t != -100 for t in labels[1:])
        if n_sup >= 8:
            kept_788_char.append(c_len)
            kept_788_tok.append(t_len)
        else:
            dropped_reasons.append({"idx": idx, "id": r.get("id"), "prompt_tok": len(p_ids), "ans_tok": t_len, "n_sup": n_sup})

    # Also inspect raw en_train.jsonl outputs on the same 800 strided indices
    raw_800_char = []
    raw_800_tok = []
    if raw_all:
        step_s = max(1, len(raw_all) // len(rows))
        sel_raw = [raw_all[(k * step_s) % len(raw_all)] for k in range(len(rows))]
        for rr in sel_raw:
            ro = rr.get("output", "")
            raw_800_char.append(len(ro))
            raw_800_tok.append(len(tok(ro, add_special_tokens=False)["input_ids"]))

    # Sample shortest, median, and truncated examples (first 160 chars)
    order_by_tok = np.argsort(tok_lens)
    sample_examples = {}
    for label, idx in [
        ("shortest", int(order_by_tok[0])),
        ("p50", int(order_by_tok[len(order_by_tok) // 2])),
        ("longest", int(order_by_tok[-1])),
    ]:
        sample_examples[label] = {
            "idx": idx,
            "id": rows[idx].get("id"),
            "char_len": char_lens[idx],
            "tok_len": tok_lens[idx],
            "instruction_head": rows[idx]["instruction"][:120],
            "output_head": rows[idx]["output"][:160],
            "output_tail": rows[idx]["output"][-120:],
        }

    payload = {
        "audited_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
        "dataset_path": str(SELF_REPLAY_JSONL),
        "generator_script": "scripts/step10_build_self_replay_and_fisher.py",
        "source_prompt_file": str(EN_RAW_JSONL),
        "source_prompt_total_rows": len(raw_all),
        "n_rows": len(rows),
        "n_kept_by_step10_loader": len(kept_788_tok),
        "n_dropped_by_step10_loader": len(dropped_reasons),
        "dropped_rows": dropped_reasons,
        "generation_settings": {
            "model": str(BASE_MODEL),
            "dtype": "bfloat16",
            "attn_implementation": "sdpa",
            "chat_template": True,
            "add_generation_prompt": True,
            "enable_thinking": False,
            "do_sample": False,
            "max_new_tokens": 256,
            "prompt_truncation_max_length": 256,
            "batch_size": 32,
            "padding_side": "left",
            "skip_special_tokens": True,
            "base_generation_config_json": gen_cfg,
            "sampling_note": "do_sample=False (greedy decoding); temperature/top_p/top_k in base generation_config.json are ignored by Transformers during greedy decoding.",
            "seed_explicitly_set_in_script": False,
            "seed_note": "Greedy decoding (do_sample=False) is deterministic; no torch.manual_seed() call in step10_build_self_replay_and_fisher.py.",
        },
        "answer_char_dist_all800": summarize_dist(char_lens),
        "answer_tok_dist_all800": summarize_dist(tok_lens),
        "answer_char_dist_kept788": summarize_dist(kept_788_char),
        "answer_tok_dist_kept788": summarize_dist(kept_788_tok),
        "prompt_char_dist_all800": summarize_dist(prompt_char_lens),
        "prompt_tok_dist_all800": summarize_dist(prompt_tok_lens),
        "full_chat_seq_tok_dist_all800": summarize_dist(full_seq_lens),
        "orig_en_train_800_char_dist": summarize_dist(raw_800_char) if raw_800_char else None,
        "orig_en_train_800_tok_dist": summarize_dist(raw_800_tok) if raw_800_tok else None,
        "truncation_and_format_stats": {
            "tok_ge_250": tok_ge_250,
            "tok_ge_250_pct": round(100.0 * tok_ge_250 / len(rows), 2),
            "tok_ge_255": tok_ge_255,
            "tok_ge_255_pct": round(100.0 * tok_ge_255 / len(rows), 2),
            "tok_eq_256": tok_eq_256,
            "tok_eq_256_pct": round(100.0 * tok_eq_256 / len(rows), 2),
            "tok_gt_256": tok_gt_256,
            "ends_with_terminal_punct": ends_terminal_punct,
            "ends_without_terminal_punct": ends_mid_word_or_incomplete,
            "ends_without_terminal_punct_pct": round(100.0 * ends_mid_word_or_incomplete / len(rows), 2),
            "empty_outputs": empty_outputs,
            "exact_match_with_raw_en_output": exact_fallback_matches,
            "rows_containing_cjk": cjk_rows,
            "full_seq_exceeds_512_toks": sum(x > 512 for x in full_seq_lens),
        },
        "tag_counts": tag_counts,
        "sample_examples": sample_examples,
    }

    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    ac = payload["answer_char_dist_all800"]
    at = payload["answer_tok_dist_all800"]
    kc = payload["answer_char_dist_kept788"]
    kt = payload["answer_tok_dist_kept788"]
    rc = payload["orig_en_train_800_char_dist"]
    rt = payload["orig_en_train_800_tok_dist"]
    tf = payload["truncation_and_format_stats"]

    md = [
        "# 自生成英文数据排查报告：`qwen3_4b_self_replay_800.jsonl`",
        "",
        f"- 排查时间：{payload['audited_at']}（纯 CPU） | 数据真源：`results/rev1204_self_replay_audit/self_replay_data_audit.json`",
        f"- 目标文件：`{SELF_REPLAY_JSONL}`（共 `{len(rows)}` 条；训练脚本 `load_self_replay_en(max_len=512)` 实际保留 `{len(kept_788_tok)}` 条，过滤 `{len(dropped_reasons)}` 条监督 token `< 8` 的超短样本）",
        "- 生成脚本：`scripts/step10_build_self_replay_and_fisher.py`（L42–113）",
        "",
        "## 1. 生成设置（事实核查）",
        "",
        "| 配置项 | 实际值 | 代码依据 |",
        "|---|---|---|",
        f"| 底座模型 | `{BASE_MODEL}` (`bfloat16`, `sdpa`) | `step10_build_self_replay_and_fisher.py` L32, L223–225 |",
        f"| 提示来源 | `{EN_RAW_JSONL}`（总 `{len(raw_all)}` 条，等步长采样 800 条） | L33, L50–52 |",
        "| `enable_thinking` | **`False`**（显式关闭） | L71–76 (`apply_chat_template(..., enable_thinking=False)`) |",
        "| 采样参数 | **`do_sample=False`**（贪婪解码；底座 `generation_config.json` 中 `temperature=0.6, top_p=0.95, top_k=20` 在贪婪模式下被忽略） | L82–88 |",
        "| `max_new_tokens` | **`256`**（输入 prompt 亦截断至 `max_length=256`，`batch_size=32`, `padding_side='left'`） | L42, L79, L84, L215 |",
        "| `skip_special_tokens` | **`True`** | L90 |",
        f"| 空输出回退 | 若生成去空白后为空则回退原 `en_train.jsonl` 输出（实测空输出 `{tf['empty_outputs']}` 条；与原 `en_train.jsonl` 输出逐字一致 `{tf['exact_match_with_raw_en_output']}` 条） | L92–94 |",
        "",
        "## 2. 回答长度分布（字符数与 Qwen3-4B Token 数）",
        "",
        "| 统计对象 | N | Mean | Std | Min | P10 | P25 | P50 (中位数) | P75 | P90 | P95 | P99 | Max |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| 自生成回答（全部 800，字符数） | {ac['n']} | **{ac['mean']}** | {ac['std']} | {ac['min']} | {ac['p10']} | {ac['p25']} | {ac['p50']} | {ac['p75']} | {ac['p90']} | {ac['p95']} | {ac['p99']} | {ac['max']} |",
        f"| 自生成回答（全部 800，Token 数） | {at['n']} | **{at['mean']}** | {at['std']} | {at['min']} | {at['p10']} | {at['p25']} | {at['p50']} | {at['p75']} | {at['p90']} | {at['p95']} | {at['p99']} | {at['max']} |",
        f"| 训练实际加载（788 条，字符数） | {kc['n']} | {kc['mean']} | {kc['std']} | {kc['min']} | {kc['p10']} | {kc['p25']} | {kc['p50']} | {kc['p75']} | {kc['p90']} | {kc['p95']} | {kc['p99']} | {kc['max']} |",
        f"| 训练实际加载（788 条，Token 数） | {kt['n']} | {kt['mean']} | {kt['std']} | {kt['min']} | {kt['p10']} | {kt['p25']} | {kt['p50']} | {kt['p75']} | {kt['p90']} | {kt['p95']} | {kt['p99']} | {kt['max']} |",
    ]
    if rc and rt:
        md.extend([
            f"| 对照：原 `en_train.jsonl` 同 800 题（字符数） | {rc['n']} | {rc['mean']} | {rc['std']} | {rc['min']} | {rc['p10']} | {rc['p25']} | {rc['p50']} | {rc['p75']} | {rc['p90']} | {rc['p95']} | {rc['p99']} | {rc['max']} |",
            f"| 对照：原 `en_train.jsonl` 同 800 题（Token 数） | {rt['n']} | {rt['mean']} | {rt['std']} | {rt['min']} | {rt['p10']} | {rt['p25']} | {rt['p50']} | {rt['p75']} | {rt['p90']} | {rt['p95']} | {rt['p99']} | {rt['max']} |",
        ])

    md.extend([
        "",
        "## 3. 截断率与特殊标记核查（全部 800 条）",
        "",
        f"- **触顶 `max_new_tokens=256` 截断情况**：",
        f"  - Token 数 `>= 250`：**`{tf['tok_ge_250']}/800`（`{tf['tok_ge_250_pct']}%`）**",
        f"  - Token 数 `>= 255`：**`{tf['tok_ge_255']}/800`（`{tf['tok_ge_255_pct']}%`）**",
        f"  - Token 数 `== 256`：**`{tf['tok_eq_256']}/800`（`{tf['tok_eq_256_pct']}%`）**；`> 256`：`{tf['tok_gt_256']}/800`",
        f"  - 末尾非句末标点（未正常收句）：**`{tf['ends_without_terminal_punct']}/800`（`{tf['ends_without_terminal_punct_pct']}%`）**",
        f"  - 完整 chat 序列超过 `max_len=512` token：`{tf['full_seq_exceeds_512_toks']}/800`",
        f"- **特殊标记与格式统计**：",
        f"  - `<think>`：**`{tag_counts['<think>']}/800`**；`</think>`：**`{tag_counts['</think>']}/800`**；`<thought>`/`</thought>`：`{tag_counts['think_word_tag']}/800`",
        f"  - `<|im_start|>`：`{tag_counts['<|im_start|>']}/800`；`<|im_end|>`：`{tag_counts['<|im_end|>']}/800`；`<|endoftext|>`：`{tag_counts['<|endoftext|>']}/800`",
        f"  - 含 Markdown 加粗/列表（`**`、`- `、`1. `）：**`{tag_counts['markdown_bold_or_list']}/800`（`{100.0*tag_counts['markdown_bold_or_list']/len(rows):.2f}%`）**",
        f"  - 含代码块 `` ``` ``：`{tag_counts['code_fence']}/800`；含中文字符：`{tf['rows_containing_cjk']}/800`",
        f"  - 空输出：`{tf['empty_outputs']}/800`；与原 `en_train.jsonl` 输出逐字一致：`{tf['exact_match_with_raw_en_output']}/800`",
    ])

    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[Audit] Wrote {OUT_JSON} and {OUT_MD}", flush=True)
    print(f"  All 800 char: {ac}", flush=True)
    print(f"  All 800 tok : {at}", flush=True)
    print(f"  Trunc/fmt   : {tf}", flush=True)
    print(f"  Tags        : {tag_counts}", flush=True)


if __name__ == "__main__":
    main()
