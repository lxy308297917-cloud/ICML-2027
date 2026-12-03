#!/usr/bin/env bash
# Step 10: Clean Classic Continual Learning Baselines (Self-Replay, Diagonal-Fisher EWC, Stable LwF-KL FFT, Data-Free SW-LwF LoRA)
# Usage: bash scripts/run_step10_clean_baselines.sh <GPU_IDX> <GPU_UUID> <LANE>
set -euo pipefail

GPU_IDX=${1:?Pass GPU index}
GPU_UUID=${2:?Pass GPU UUID}
LANE=${3:?Pass lane: self_replay_fft|lwf_fft|ewc_fft|lora_suite}

PY=/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python
ROOT=/data0/users/lixiaoyang/multilingual-cl-icml27
CKPT_ROOT=/data1/lixiaoyang/checkpoints/icml27_step10_clean_baselines
LOGDIR=/data0/users/lixiaoyang/logs/multilingual_cl_icml27
mkdir -p "$CKPT_ROOT" "$LOGDIR"

run_lora() {
  local NAME=$1
  shift
  local CKPT="$CKPT_ROOT/$NAME"
  local MERGED="$CKPT_ROOT/${NAME}_merged_tmp"
  if [ ! -f "$CKPT/DONE.json" ]; then
    rm -rf "$CKPT"
    echo "[Step10-GPU${GPU_IDX}] >>> Training LoRA $NAME ..."
    CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step10_train_clean_baselines.py" \
      --arm-name "$NAME" --mode lora --out-dir "$CKPT" "$@" \
      > "$LOGDIR/${NAME}_train.log" 2>&1
  fi
  if [ ! -f "$ROOT/eval_runs/$NAME/parsed_scores.json" ]; then
    echo "[Step10-GPU${GPU_IDX}] >>> Merging & Evaluating $NAME (7 locked SW+EN tasks) ..."
    CUDA_VISIBLE_DEVICES="" $PY "$ROOT/scripts/merge_lora_for_eval.py" --adapter "$CKPT" --out-dir "$MERGED" \
      > "$LOGDIR/${NAME}_merge.log" 2>&1
    $PY "$ROOT/scripts/step2_eval_runner.py" \
      --arm-name "$NAME" --checkpoint "$MERGED" --kind full --gpu-uuid "$GPU_UUID" \
      --max-user-gpus 4 > "$LOGDIR/${NAME}_eval.log" 2>&1
    rm -rf "$MERGED"
  fi
  echo "[Step10-GPU${GPU_IDX}] <<< COMPLETE $NAME"
}

run_fft() {
  local NAME=$1
  shift
  local CKPT="$CKPT_ROOT/$NAME"
  if [ ! -f "$CKPT/DONE.json" ]; then
    rm -rf "$CKPT"
    echo "[Step10-GPU${GPU_IDX}] >>> Training FFT $NAME ..."
    CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step10_train_clean_baselines.py" \
      --arm-name "$NAME" --mode direct --out-dir "$CKPT" "$@" \
      > "$LOGDIR/${NAME}_train.log" 2>&1
  fi
  if [ ! -f "$ROOT/eval_runs/$NAME/parsed_scores.json" ]; then
    echo "[Step10-GPU${GPU_IDX}] >>> Evaluating FFT $NAME (7 locked SW+EN tasks) ..."
    $PY "$ROOT/scripts/step2_eval_runner.py" \
      --arm-name "$NAME" --checkpoint "$CKPT" --kind full --gpu-uuid "$GPU_UUID" \
      --max-user-gpus 4 > "$LOGDIR/${NAME}_eval.log" 2>&1
  fi
  echo "[Step10-GPU${GPU_IDX}] <<< COMPLETE $NAME"
}

case "$LANE" in
  self_replay_fft)
    run_fft "clean_self_replay_fft" --method self_replay --en-n 800 --en-batch 2 --replay-weight 0.125
    ;;
  lwf_fft)
    run_fft "clean_lwf_kl_fft" --method lwf_en --en-n 800 --en-batch 4 --lwf-weight 0.05 --lwf-temp 1.5 --lwf-topk 128 --lwf-max-toks 64
    ;;
  ewc_fft)
    run_fft "clean_ewc_fft" --method ewc --ewc-weight 2.0
    ;;
  lora_suite)
    run_lora "clean_self_replay_lora" --method self_replay --en-n 800 --en-batch 2 --replay-weight 0.125
    run_lora "clean_ewc_lora" --method ewc --ewc-weight 2.0
    run_lora "clean_lwf_sw_only_lora" --method lwf_sw --lwf-weight 0.10 --lwf-temp 2.0 --lwf-topk 128
    ;;
  *)
    echo "Unknown lane: $LANE" >&2
    exit 1
    ;;
esac
