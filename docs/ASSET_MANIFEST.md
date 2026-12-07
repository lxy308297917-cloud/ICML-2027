# 资产清单：git 之外的东西放在哪（2026-12-07）

git（`main`）只存代码、报告、汇总 JSON、论文图表。下列资产**只在本机**（共享 GPU 服务器）上，没有异地备份；路径变动时请同步更新本文件。

## 1. 原始逐题评测输出（复核数字、做配对 bootstrap 需要）

| 内容 | 本机路径 | 规模 |
|---|---|---|
| rev1203–rev1205 各实验的 V2 选择题逐题 JSONL、EN3 生成样本 | `/data0/users/lixiaoyang/multilingual-cl-icml27/results/rev120*/`（`v2_mc/`、`eval/` 子目录，未跟踪） | 约 1 GB，约 3.7 万个文件 |
| rev1206 第 1–2 周的逐题输出 | `/data1/lixiaoyang/worktrees/icml27_rev1206/results/rev1206_*/` | 约 0.8 GB |
| Llama-3.1-8B LoRA 组评测 | `/data0/users/lixiaoyang/multilingual-cl-icml27/eval_runs_llama31_8b/` | 0.4 GB |
| 更早阶段（step1–10）评测轨迹 | 同仓库 `eval_runs*/`（`.gitignore` 排除） | 约 22 GB，大部分为旧协议，仅作历史 |

## 2. Checkpoint（`/data1/lixiaoyang/checkpoints/`，共约 3.4 TB）

| 目录 | 对应实验 | 规模 |
|---|---|---|
| `rev1206_week1/` | 全参主表（lr=1e-5, fp32 主权重）13 组 | 284 GB |
| `rev1206_e4_mofo_lr1e5/` | MoFO lr=1e-5 回滚 | 16 GB |
| `rev1206_w2_t02/`、`rev1206_w2_bn/`、`rev1206_w3/` | 英文对照、孟加拉语全参、消融与多种子 | 进行中 |
| `rev1205_core_ns/` | 核心零空间 LoRA 最小实验（含英语输入子空间缓存） | 2 GB |
| `rev1204_fft_lr_sweep/` | FFT 学习率扫描 | 162 GB |
| `rev1204_lr1e5_methods/` | lr=1e-5 全参方法初版 | 162 GB |
| `rev1204_r1_fp32m/` | lr=5e-5 fp32 重跑（仅敏感性） | 53 GB |
| `rev1204_m1_fft/`、`rev1204_e4_selected_fft/`、`rev1204_ma/` | 冻结核心 FFT、FFT 回滚、MA 对齐 | 59 GB |
| `rev1203_en_control/` | T0.2 英文对照 | 8 GB |
| `icml27_step8/`、`icml27_step9*/`、`icml27_step10*/`、`gate1_cache/` | 早期（含已作废的 bf16 全参） | — |
| 其余 `*_202611xx/` | 11 月探索阶段，与本文无关 | — |

## 3. 日志

- `/data0/users/lixiaoyang/logs/`（约 114 GB）：按实验名分子目录，如 `logs/rev1205_core_ns/full_run.log`。

## 4. 仓库外的文档与草稿

| 内容 | 位置 |
|---|---|
| 论文 Overleaf 导出包 | 本机 `multilingual-cl-icml27/paper_overleaf.zip`、`paper_overleaf_zh.zip`、`paper_overleaf_zh/`（未跟踪；以 `paper_zh/` 为准） |
| Claude Docs：项目全盘梳理（12/05） | https://claude.ai/artifact/BAN2XrtVuUXvqok9w9agbz （仅作阅读材料，结论以本仓库为准） |
| Gemini / Antigravity 对话产物 | `~/.gemini/antigravity/brain/<id>/`，不作真源 |

## 5. 环境

- Python 环境：`/data1/lixiaoyang/envs/qwen3-multilingual-20261031/`
- 底座模型：`/data0/users/lixiaoyang/models/`
- GPU 使用规则：`~/.codex/AGENTS.md`；空闲卡挑选：`scripts/pick_idle_gpu.py`；排队工具：`~/gpu-queue/`
