#!/usr/bin/env bash
# Step 9C Prototype Shootout (4 arms across 4 empty GPUs, all checkpoints strictly on /data1!)
# Usage: bash scripts/run_step9_proto_lane.sh <ARM_ID:1|2|3|4> <GPU_IDX> <GPU_UUID>
set -euo pipefail

ARM_ID=${1:?Pass arm id 1..4}
GPU_IDX=${2:?Pass GPU index}
GPU_UUID=${3:?Pass GPU UUID}

PY=/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python
ROOT=/data0/users/lixiaoyang/multilingual-cl-icml27
CKPT_ROOT=/data1/lixiaoyang/checkpoints/icml27_step9
LOGDIR=/data0/users/lixiaoyang/logs/multilingual_cl_icml27
CACHE=/data1/lixiaoyang/checkpoints/icml27_step9_cache/qwen3_4b_en_subspaces.pt
mkdir -p "$CKPT_ROOT" "$LOGDIR"

run_lora_arm() {
  local NAME=$1
  shift
  local CKPT="$CKPT_ROOT/$NAME"
  local MERGED="$CKPT_ROOT/${NAME}_merged_tmp"
  if [ ! -f "$CKPT/DONE.json" ]; then
    rm -rf "$CKPT"
    echo "[Step9-Arm${ARM_ID}] >>> Training LoRA $NAME on GPU $GPU_IDX ..."
    CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step9c_train_nullspace.py" \
      --arm-name "$NAME" --mode lora --out-dir "$CKPT" --ns-cache "$CACHE" "$@" \
      > "$LOGDIR/${NAME}_train.log" 2>&1
  fi
  if [ ! -f "$ROOT/eval_runs/$NAME/parsed_scores.json" ]; then
    echo "[Step9-Arm${ARM_ID}] >>> Merging & Evaluating $NAME (7 locked SW+EN tasks) ..."
    CUDA_VISIBLE_DEVICES="" $PY "$ROOT/scripts/merge_lora_for_eval.py" --adapter "$CKPT" --out-dir "$MERGED" \
      > "$LOGDIR/${NAME}_merge.log" 2>&1
    $PY "$ROOT/scripts/step2_eval_runner.py" \
      --arm-name "$NAME" --checkpoint "$MERGED" --kind full --gpu-uuid "$GPU_UUID" \
      --max-user-gpus 4 > "$LOGDIR/${NAME}_eval.log" 2>&1
    rm -rf "$MERGED"
  fi
  echo "[Step9-Arm${ARM_ID}] <<< COMPLETE $NAME"
}

run_fft_arm() {
  local NAME=$1
  shift
  local CKPT="$CKPT_ROOT/$NAME"
  if [ ! -f "$CKPT/DONE.json" ]; then
    rm -rf "$CKPT"
    echo "[Step9-Arm${ARM_ID}] >>> Training FFT $NAME on GPU $GPU_IDX ..."
    CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step9c_train_nullspace.py" \
      --arm-name "$NAME" --mode direct --out-dir "$CKPT" --ns-cache "$CACHE" "$@" \
      > "$LOGDIR/${NAME}_train.log" 2>&1
  fi
  if [ ! -f "$ROOT/eval_runs/$NAME/parsed_scores.json" ]; then
    echo "[Step9-Arm${ARM_ID}] >>> Evaluating FFT $NAME (7 locked SW+EN tasks) ..."
    $PY "$ROOT/scripts/step2_eval_runner.py" \
      --arm-name "$NAME" --checkpoint "$CKPT" --kind full --gpu-uuid "$GPU_UUID" \
      --max-user-gpus 4 > "$LOGDIR/${NAME}_eval.log" 2>&1
  fi
  echo "[Step9-Arm${ARM_ID}] <<< COMPLETE $NAME"
}

if [ "$ARM_ID" == "1" ]; then
  # Arm 1: Classic Uniform Ridge Null-Space (AlphaEdit baseline, all 36L LoRA, zero O32 guidance)
  run_lora_arm "s9_ns_uniform_ae_lora" --ns-mode uniform_ridge --ridge-beta 0.01 --ridge-rank 256
elif [ "$ARM_ID" == "2" ]; then
  # Arm 2: OUR Pure O32-Guided Whitened Orthogonal Null-Space (all 36L LoRA, ZERO frozen layers, ZERO EN fwd during training!)
  run_lora_arm "s9_ns_o32_whitened_lora" --ns-mode o32_whitened --k-min 32 --k-max 192 --ns-alpha 1.0
elif [ "$ARM_ID" == "3" ]; then
  # Arm 3: OUR O32-Guided Whitened Null-Space + Single Exit-Layer Top-32 Subspace Anchor (all 36L LoRA)
  run_lora_arm "s9_ns_o32_whitened_subanchor_lora" --ns-mode o32_whitened --k-min 32 --k-max 192 --ns-alpha 1.0 --subspace-anchor-exit --orth-ratio 0.1
elif [ "$ARM_ID" == "4" ]; then
  # Arm 4: OUR O32-Guided Whitened Null-Space directly on FULL FINE-TUNING (all 36L FFT = 100% params, ZERO frozen layers!)
  run_fft_arm "s9_ns_o32_whitened_fft" --ns-mode o32_whitened --k-min 32 --k-max 192 --ns-alpha 1.0
else
  echo "Unknown ARM_ID=$ARM_ID"
  exit 1
fi
