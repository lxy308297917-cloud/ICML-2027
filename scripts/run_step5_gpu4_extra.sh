#!/usr/bin/env bash
set -euo pipefail
PY=/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python
ROOT=/data0/users/lixiaoyang/multilingual-cl-icml27
LOGDIR=/data0/users/lixiaoyang/logs/multilingual_cl_icml27
mkdir -p "$LOGDIR"

GPU_IDX=4
GPU_UUID="GPU-ee1d45df-ce8d-a153-e27b-9b872b09041a"

# 1. Expand Theorem 1 Audit to 20/20 models: probe LwF-KL LoRA, L2-SP LoRA, Replay-800 LoRA (~4 min)
echo "[GPU4-Extra] >>> Running Step 1B geometry probe on LwF-KL / L2-SP / Replay-800 ..."
CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step1b_post_sft_geometry_probe.py" \
  --models "baseline_lwf_kl_lora,baseline_l2sp_lora,baseline_replay800_lora" \
  --custom-model "baseline_lwf_kl_lora:lora:$ROOT/checkpoints/baseline_lwf_kl_lora" \
  --custom-model "baseline_l2sp_lora:lora:$ROOT/checkpoints/baseline_l2sp_lora" \
  --custom-model "baseline_replay800_lora:lora:$ROOT/checkpoints/baseline_replay800_lora" \
  > "$LOGDIR/probe_classic_cl_3models.log" 2>&1
echo "[GPU4-Extra] <<< Geometry probe complete!"

# 2. Qwen3-8B LinguaMap-Late4 (completes 8B 4-row table!)
NAME="q3_8b_linguamap_late4"
CKPT="$ROOT/checkpoints/$NAME"
MERGED="$ROOT/checkpoints/${NAME}_merged_tmp"
if [ ! -f "$CKPT/DONE.json" ]; then
  rm -rf "$CKPT"
  echo "[GPU4-Extra] >>> Training $NAME (Qwen3-8B B32-35) ..."
  CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step2v1_train_geoba.py" \
    --arm-name "$NAME" --base-model "/data0/users/lixiaoyang/models/Qwen3-8B" \
    --lang sw --mode lora --trainable-blocks 32-35 --out-dir "$CKPT" \
    > "$LOGDIR/${NAME}_train.log" 2>&1
fi
echo "[GPU4-Extra] >>> Merging & Evaluating $NAME ..."
$PY "$ROOT/scripts/merge_lora_for_eval.py" --base-model "/data0/users/lixiaoyang/models/Qwen3-8B" --adapter "$CKPT" --out-dir "$MERGED" \
  > "$LOGDIR/${NAME}_merge.log" 2>&1
$PY "$ROOT/scripts/step3_q3_8b_eval_runner.py" \
  --arm-name "$NAME" --checkpoint "$MERGED" --gpu-uuid "$GPU_UUID" --max-user-gpus 4 \
  > "$LOGDIR/${NAME}_eval.log" 2>&1
rm -rf "$MERGED"
echo "[GPU4-Extra] <<< DONE $NAME"

# 3. Gentle-weight Full-Rank LwF-KL control (w=0.1 instead of 1.0)
NAME="baseline_lwf_kl_full_w01"
CKPT="$ROOT/checkpoints/$NAME"
if [ ! -f "$CKPT/DONE.json" ]; then
  rm -rf "$CKPT"
  echo "[GPU4-Extra] >>> Training $NAME (Full FFT + LwF-KL w=0.1) ..."
  CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step5_train_cl_ext.py" \
    --arm-name "$NAME" --lang sw --mode direct --trainable-blocks 0-35 \
    --lwf-kl-weight 0.1 --lwf-temp 2.0 --anchor-batch 4 --out-dir "$CKPT" \
    > "$LOGDIR/${NAME}_train.log" 2>&1
fi
echo "[GPU4-Extra] >>> Evaluating $NAME ..."
$PY "$ROOT/scripts/step2_eval_runner.py" \
  --arm-name "$NAME" --checkpoint "$CKPT" --kind full --gpu-uuid "$GPU_UUID" --max-user-gpus 4 \
  > "$LOGDIR/${NAME}_eval.log" 2>&1
echo "[GPU4-Extra] <<< DONE $NAME"
echo "[GPU4-Extra] ALL EXTRA CONTROLS COMPLETE!"
