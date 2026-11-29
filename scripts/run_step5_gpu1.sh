#!/usr/bin/env bash
set -euo pipefail
PY=/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python
ROOT=/data0/users/lixiaoyang/multilingual-cl-icml27
LOGDIR=/data0/users/lixiaoyang/logs/multilingual_cl_icml27
mkdir -p "$LOGDIR"

GPU_IDX=1
GPU_UUID="GPU-1a3a5c22-63f7-8edb-d112-4458bb5baa58"

run_lora_and_eval() {
  local NAME=$1
  shift
  local CKPT="$ROOT/checkpoints/$NAME"
  local MERGED="$ROOT/checkpoints/${NAME}_merged_tmp"
  if [ ! -f "$CKPT/DONE.json" ]; then
    rm -rf "$CKPT"
    echo "[GPU1] >>> Training $NAME ..."
    CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step5_train_cl_ext.py" \
      --arm-name "$NAME" --lang sw --mode lora --out-dir "$CKPT" "$@" \
      > "$LOGDIR/${NAME}_train.log" 2>&1
  fi
  echo "[GPU1] >>> Merging & Evaluating $NAME ..."
  $PY "$ROOT/scripts/merge_lora_for_eval.py" --adapter "$CKPT" --out-dir "$MERGED" \
    > "$LOGDIR/${NAME}_merge.log" 2>&1
  $PY "$ROOT/scripts/step2_eval_runner.py" \
    --arm-name "$NAME" --checkpoint "$MERGED" --kind full --gpu-uuid "$GPU_UUID" \
    --max-user-gpus 4 > "$LOGDIR/${NAME}_eval.log" 2>&1
  rm -rf "$MERGED"
  echo "[GPU1] <<< DONE $NAME"
}

# 1. Classic LwF Output-Logit KL Distillation (exact same 128 EN rows, T=2.0, weight=1.0)
run_lora_and_eval "baseline_lwf_kl_lora" \
  --trainable-blocks 0-35 --lwf-kl-weight 1.0 --lwf-temp 2.0 --anchor-batch 4

# 2. Classic L2-SP Parameter-Space Regularization (exact ||Delta W||_F^2, weight=0.5)
run_lora_and_eval "baseline_l2sp_lora" \
  --trainable-blocks 0-35 --l2sp-weight 0.5

echo "[GPU1] ALL CLASSIC CL LORA BASELINES COMPLETE!"
