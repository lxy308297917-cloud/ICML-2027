#!/usr/bin/env bash
# Step 6 Single-Language Decisive Controlled Ablation Suite (12 runs across 4 GPU lanes)
# Usage: bash scripts/run_step6_lane.sh <LANE:1|2|3|4> <GPU_IDX> <GPU_UUID>
# Strictly <= 4 GPUs, auto-cleans temporary merged weights after each eval!
set -euo pipefail

LANE=${1:?Pass lane 1..4}
GPU_IDX=${2:?Pass GPU index}
GPU_UUID=${3:?Pass GPU UUID}

PY=/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python
ROOT=/data0/users/lixiaoyang/multilingual-cl-icml27
LOGDIR=/data0/users/lixiaoyang/logs/multilingual_cl_icml27
mkdir -p "$LOGDIR"

run_sw_lora() {
  local NAME=$1
  shift
  local CKPT="$ROOT/checkpoints/$NAME"
  local MERGED="$ROOT/checkpoints/${NAME}_merged_tmp"
  if [ ! -f "$CKPT/DONE.json" ]; then
    rm -rf "$CKPT"
    echo "[Step6-L${LANE}] >>> Training $NAME on GPU $GPU_IDX ..."
    CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step5_train_cl_ext.py" \
      --arm-name "$NAME" --lang sw --mode lora --out-dir "$CKPT" "$@" \
      > "$LOGDIR/${NAME}_train.log" 2>&1
  fi
  if [ ! -f "$ROOT/eval_runs/$NAME/parsed_scores.json" ]; then
    echo "[Step6-L${LANE}] >>> Merging & Evaluating $NAME (7 locked SW+EN tasks) ..."
    CUDA_VISIBLE_DEVICES="" $PY "$ROOT/scripts/merge_lora_for_eval.py" --adapter "$CKPT" --out-dir "$MERGED" \
      > "$LOGDIR/${NAME}_merge.log" 2>&1
    $PY "$ROOT/scripts/step2_eval_runner.py" \
      --arm-name "$NAME" --checkpoint "$MERGED" --kind full --gpu-uuid "$GPU_UUID" \
      --max-user-gpus 4 > "$LOGDIR/${NAME}_eval.log" 2>&1
    rm -rf "$MERGED"
  fi
  echo "[Step6-L${LANE}] <<< DONE $NAME"
}

run_ar_lora() {
  local NAME=$1
  shift
  local CKPT="$ROOT/checkpoints/$NAME"
  local MERGED="$ROOT/checkpoints/${NAME}_merged_tmp"
  if [ ! -f "$CKPT/DONE.json" ]; then
    rm -rf "$CKPT"
    echo "[Step6-L${LANE}] >>> Training $NAME (AR 8k) on GPU $GPU_IDX ..."
    CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step5_train_cl_ext.py" \
      --arm-name "$NAME" --lang ar --mode lora --out-dir "$CKPT" "$@" \
      > "$LOGDIR/${NAME}_train.log" 2>&1
  fi
  if [ ! -f "$ROOT/eval_runs_ar/$NAME/parsed_scores.json" ]; then
    echo "[Step6-L${LANE}] >>> Merging & Evaluating $NAME (7 locked AR+EN tasks) ..."
    CUDA_VISIBLE_DEVICES="" $PY "$ROOT/scripts/merge_lora_for_eval.py" --adapter "$CKPT" --out-dir "$MERGED" \
      > "$LOGDIR/${NAME}_merge.log" 2>&1
    $PY "$ROOT/scripts/step3_ar_eval_runner.py" \
      --arm-name "$NAME" --checkpoint "$MERGED" --gpu-uuid "$GPU_UUID" \
      --max-user-gpus 4 > "$LOGDIR/${NAME}_eval.log" 2>&1
    rm -rf "$MERGED"
  fi
  echo "[Step6-L${LANE}] <<< DONE $NAME"
}

if [ "$LANE" == "1" ]; then
  # LANE 1: Full-Prefix Audit (~3 min) + 2x2 Cell (Geo B14-23 NoAnchor) + Param-Matched All36 (r=46, 95M!)
  if [ ! -f "$ROOT/reports/step5_theorem1_and_cl/step6_prefix_and_margin_audit.json" ]; then
    echo "[Step6-L1] >>> Running Full-Prefix vs Answer-Slot Audit ..."
    CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step6_prefix_and_norm_audit.py" \
      > "$LOGDIR/step6_prefix_and_norm_audit.log" 2>&1
  fi
  run_sw_lora "s6_sw_geo_b14_23_noanchor" --trainable-blocks "0-13,24-35"
  run_sw_lora "s6_sw_lora_r46_all36" --trainable-blocks "0-35" --lora-r 46 --lora-alpha 92
  run_sw_lora "s6_sw_fixed_early_b6_15_pd" --trainable-blocks "0-5,16-35" --anchor-layers "5,35" --pd-anchor --pd-eps 0.015 --anchor-batch 4

elif [ "$LANE" == "2" ]; then
  # LANE 2: 2x2 Fixed-Center 10L (B13-22) {NoAnchor, PD} + Shifted Late 10L (B20-29) PD
  run_sw_lora "s6_sw_fixed_center_b13_22_noanchor" --trainable-blocks "0-12,23-35"
  run_sw_lora "s6_sw_fixed_center_b13_22_pd" --trainable-blocks "0-12,23-35" --anchor-layers "12,35" --pd-anchor --pd-eps 0.015 --anchor-batch 4
  run_sw_lora "s6_sw_fixed_late_b20_29_pd" --trainable-blocks "0-19,30-35" --anchor-layers "19,35" --pd-anchor --pd-eps 0.015 --anchor-batch 4

elif [ "$LANE" == "3" ]; then
  # LANE 3: Same-Core B14-23 Mechanism Head-to-Head (Fixed-lambda 0.5 & 1.0 + Same-Open-Layer Replay-128 & LwF-KL!)
  run_sw_lora "s6_sw_geo_b14_23_fixed_lam05" --trainable-blocks "0-13,24-35" --anchor-layers "13,35" --anchor-weight 0.5 --anchor-batch 4
  run_sw_lora "s6_sw_geo_b14_23_fixed_lam10" --trainable-blocks "0-13,24-35" --anchor-layers "13,35" --anchor-weight 1.0 --anchor-batch 4
  run_sw_lora "s6_sw_geo_b14_23_replay128" --trainable-blocks "0-13,24-35" --en-replay-weight 0.5 --en-replay-source space_v3 --anchor-batch 4
  run_sw_lora "s6_sw_geo_b14_23_lwf" --trainable-blocks "0-13,24-35" --lwf-kl-weight 1.0 --lwf-temp 2.0 --anchor-batch 4

elif [ "$LANE" == "4" ]; then
  # LANE 4: Arabic AR 8k Adaptive-Width Cross-Check (Geo 15L B11-25 NoAnchor vs Fixed-10L B13-22 PD vs Fixed-10L NoAnchor!)
  run_ar_lora "s6_ar_geo_b11_25_noanchor" --trainable-blocks "0-10,26-35"
  run_ar_lora "s6_ar_fixed_center_b13_22_pd" --trainable-blocks "0-12,23-35" --anchor-layers "12,35" --pd-anchor --pd-eps 0.015 --anchor-batch 4
  run_ar_lora "s6_ar_fixed_center_b13_22_noanchor" --trainable-blocks "0-12,23-35"
else
  echo "Unknown LANE: $LANE" >&2
  exit 1
fi

echo "[Step6-L${LANE}] ALL RUNS IN LANE ${LANE} COMPLETE!"
