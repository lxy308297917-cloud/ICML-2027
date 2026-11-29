#!/usr/bin/env bash
set -euo pipefail
PY=/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python
ROOT=/data0/users/lixiaoyang/multilingual-cl-icml27
LOGDIR=/data0/users/lixiaoyang/logs/multilingual_cl_icml27
mkdir -p "$LOGDIR"

GPU_IDX=4
GPU_UUID="GPU-ee1d45df-ce8d-a153-e27b-9b872b09041a"

# 1. Larger 10% Experience Replay (800 EN rows = 6.25x our 128 anchor pool, LoRA-All36)
NAME="baseline_replay800_lora"
CKPT="$ROOT/checkpoints/$NAME"
MERGED="$ROOT/checkpoints/${NAME}_merged_tmp"
if [ ! -f "$CKPT/DONE.json" ]; then
  rm -rf "$CKPT"
  echo "[GPU4] >>> Training $NAME ..."
  CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step5_train_cl_ext.py" \
    --arm-name "$NAME" --lang sw --mode lora --trainable-blocks 0-35 \
    --en-replay-weight 0.5 --en-replay-source generic_en --en-replay-n 800 --anchor-batch 4 \
    --out-dir "$CKPT" > "$LOGDIR/${NAME}_train.log" 2>&1
fi
echo "[GPU4] >>> Merging & Evaluating $NAME ..."
$PY "$ROOT/scripts/merge_lora_for_eval.py" --adapter "$CKPT" --out-dir "$MERGED" \
  > "$LOGDIR/${NAME}_merge.log" 2>&1
$PY "$ROOT/scripts/step2_eval_runner.py" \
  --arm-name "$NAME" --checkpoint "$MERGED" --kind full --gpu-uuid "$GPU_UUID" \
  --max-user-gpus 4 > "$LOGDIR/${NAME}_eval.log" 2>&1
rm -rf "$MERGED"
echo "[GPU4] <<< DONE $NAME"

# 2. Classic LwF Output-Logit KL Distillation on FULL FFT (exact same 128 EN rows, T=2.0, weight=1.0)
NAME="baseline_lwf_kl_full"
CKPT="$ROOT/checkpoints/$NAME"
if [ ! -f "$CKPT/DONE.json" ]; then
  rm -rf "$CKPT"
  echo "[GPU4] >>> Training $NAME ..."
  CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step5_train_cl_ext.py" \
    --arm-name "$NAME" --lang sw --mode direct --trainable-blocks 0-35 \
    --lwf-kl-weight 1.0 --lwf-temp 2.0 --anchor-batch 4 \
    --out-dir "$CKPT" > "$LOGDIR/${NAME}_train.log" 2>&1
fi
echo "[GPU4] >>> Evaluating $NAME ..."
$PY "$ROOT/scripts/step2_eval_runner.py" \
  --arm-name "$NAME" --checkpoint "$CKPT" --kind full --gpu-uuid "$GPU_UUID" \
  --max-user-gpus 4 > "$LOGDIR/${NAME}_eval.log" 2>&1
echo "[GPU4] <<< DONE $NAME"

echo "[GPU4] ALL REPLAY-800 & LWF-FULL BASELINES COMPLETE!"
