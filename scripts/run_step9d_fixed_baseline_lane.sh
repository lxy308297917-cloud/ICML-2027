#!/usr/bin/env bash
# Step 9D: Bug-Fixed Replay-800 (true 10% mix) & Symmetric Full-Response LwF-KL Baselines
# Usage: bash scripts/run_step9d_fixed_baseline_lane.sh <GPU_IDX> <GPU_UUID> [ARM_FILTER:all|lwf_fft|replay_fft|lwf_lora|replay_lora]
set -euo pipefail

GPU_IDX=${1:?Pass GPU index}
GPU_UUID=${2:?Pass GPU UUID}
FILTER=${3:-all}

PY=/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python
ROOT=/data0/users/lixiaoyang/multilingual-cl-icml27
CKPT_ROOT=/data1/lixiaoyang/checkpoints/icml27_step9d_fixed_baselines
LOGDIR=/data0/users/lixiaoyang/logs/multilingual_cl_icml27
mkdir -p "$CKPT_ROOT" "$LOGDIR"

run_lora() {
  local NAME=$1
  shift
  local CKPT="$CKPT_ROOT/$NAME"
  local MERGED="$CKPT_ROOT/${NAME}_merged_tmp"
  if [ ! -f "$CKPT/DONE.json" ]; then
    rm -rf "$CKPT"
    echo "[Step9D-GPU${GPU_IDX}] >>> Training LoRA $NAME ..."
    CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step9d_train_fixed_baselines.py" \
      --arm-name "$NAME" --mode lora --out-dir "$CKPT" "$@" \
      > "$LOGDIR/${NAME}_train.log" 2>&1
  fi
  if [ ! -f "$ROOT/eval_runs/$NAME/parsed_scores.json" ]; then
    echo "[Step9D-GPU${GPU_IDX}] >>> Merging & Evaluating $NAME (7 locked SW+EN tasks) ..."
    CUDA_VISIBLE_DEVICES="" $PY "$ROOT/scripts/merge_lora_for_eval.py" --adapter "$CKPT" --out-dir "$MERGED" \
      > "$LOGDIR/${NAME}_merge.log" 2>&1
    $PY "$ROOT/scripts/step2_eval_runner.py" \
      --arm-name "$NAME" --checkpoint "$MERGED" --kind full --gpu-uuid "$GPU_UUID" \
      --max-user-gpus 4 > "$LOGDIR/${NAME}_eval.log" 2>&1
    rm -rf "$MERGED"
  fi
  echo "[Step9D-GPU${GPU_IDX}] <<< COMPLETE $NAME"
}

run_fft() {
  local NAME=$1
  shift
  local CKPT="$CKPT_ROOT/$NAME"
  if [ ! -f "$CKPT/DONE.json" ]; then
    rm -rf "$CKPT"
    echo "[Step9D-GPU${GPU_IDX}] >>> Training FFT $NAME ..."
    CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step9d_train_fixed_baselines.py" \
      --arm-name "$NAME" --mode direct --out-dir "$CKPT" "$@" \
      > "$LOGDIR/${NAME}_train.log" 2>&1
  fi
  if [ ! -f "$ROOT/eval_runs/$NAME/parsed_scores.json" ]; then
    echo "[Step9D-GPU${GPU_IDX}] >>> Evaluating FFT $NAME (7 locked SW+EN tasks) ..."
    $PY "$ROOT/scripts/step2_eval_runner.py" \
      --arm-name "$NAME" --checkpoint "$CKPT" --kind full --gpu-uuid "$GPU_UUID" \
      --max-user-gpus 4 > "$LOGDIR/${NAME}_eval.log" 2>&1
  fi
  echo "[Step9D-GPU${GPU_IDX}] <<< COMPLETE $NAME"
}

if [ "$FILTER" == "all" ] || [ "$FILTER" == "lwf_both" ] || [ "$FILTER" == "lwf_fft" ]; then
  run_fft "fix_lwf_kl_fft" --method lwf_kl --en-n 800 --en-batch 2 --lwf-weight 0.25 --lwf-temp 2.0 --lwf-topk 128 --lwf-max-toks 64
fi
if [ "$FILTER" == "all" ] || [ "$FILTER" == "replay_both" ] || [ "$FILTER" == "replay_fft" ]; then
  run_fft "fix_replay800_fft" --method replay --en-n 800 --en-batch 2 --replay-weight 0.125
fi
if [ "$FILTER" == "all" ] || [ "$FILTER" == "lwf_both" ] || [ "$FILTER" == "lora_both" ] || [ "$FILTER" == "lwf_lora" ]; then
  run_lora "fix_lwf_kl_lora" --method lwf_kl --en-n 800 --en-batch 2 --lwf-weight 0.25 --lwf-temp 2.0 --lwf-topk 128 --lwf-max-toks 64
fi
if [ "$FILTER" == "all" ] || [ "$FILTER" == "replay_both" ] || [ "$FILTER" == "lora_both" ] || [ "$FILTER" == "replay_lora" ]; then
  run_lora "fix_replay800_lora" --method replay --en-n 800 --en-batch 2 --replay-weight 0.125
fi
