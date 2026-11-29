#!/usr/bin/env bash
set -euo pipefail
PY=/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python
ROOT=/data0/users/lixiaoyang/multilingual-cl-icml27
LOGDIR=/data0/users/lixiaoyang/logs/multilingual_cl_icml27
mkdir -p "$LOGDIR"

GPU_IDX=5
GPU_UUID="GPU-4d65516e-eaa6-0d50-ff59-a1c8d4a75df8"
BN_S1_MERGED="$ROOT/checkpoints/rev_stage1_bn_pd_geoba_merged"

# Stage 1: Merge existing single-stage bn_pd_geoba_lora (EN3=81.25)
$PY "$ROOT/scripts/merge_lora_for_eval.py" \
  --adapter "$ROOT/checkpoints/bn_pd_geoba_lora" --out-dir "$BN_S1_MERGED" \
  > "$LOGDIR/rev_stage1_merge.log" 2>&1

# Stage 2: BN -> AR (cumulative anchor en:64,bn:64)
R2="rev2_pd_geoba_bn_ar_lora"
R2_CKPT="$ROOT/checkpoints/$R2"
R2_MERGED="$ROOT/checkpoints/${R2}_merged"
if [ ! -f "$R2_CKPT/DONE.json" ]; then
  rm -rf "$R2_CKPT"
  echo "[GPU5-Rev] >>> Training $R2 (Reverse Seq BN -> AR, anchor en:64,bn:64) ..."
  CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step5_train_cl_ext.py" \
    --arm-name "$R2" --base-model "$BN_S1_MERGED" --lang ar --mode lora \
    --auto-core-tau 0.85 --pd-anchor --pd-eps 0.015 --anchor-batch 4 \
    --multi-anchor-langs "en:64,bn:64" --out-dir "$R2_CKPT" \
    > "$LOGDIR/${R2}_train.log" 2>&1
fi
$PY "$ROOT/scripts/merge_lora_for_eval.py" --base-model "$BN_S1_MERGED" --adapter "$R2_CKPT" --out-dir "$R2_MERGED" \
  > "$LOGDIR/${R2}_merge.log" 2>&1
echo "[GPU5-Rev] >>> Evaluating $R2 on BN + AR + EN ..."
$PY "$ROOT/scripts/step5_eval_seq_runner.py" \
  --arm-name "$R2" --checkpoint "$R2_MERGED" --gpu-uuid "$GPU_UUID" --langs "sw,ar,bn" --max-user-gpus 4 \
  > "$LOGDIR/${R2}_eval.log" 2>&1

# Stage 3: BN -> AR -> SW (cumulative anchor en:64,bn:32,ar:32)
R3="rev3_pd_geoba_bn_ar_sw_lora"
R3_CKPT="$ROOT/checkpoints/$R3"
R3_MERGED="$ROOT/checkpoints/${R3}_merged"
if [ ! -f "$R3_CKPT/DONE.json" ]; then
  rm -rf "$R3_CKPT"
  echo "[GPU5-Rev] >>> Training $R3 (Reverse Seq BN -> AR -> SW, anchor en:64,bn:32,ar:32) ..."
  CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step5_train_cl_ext.py" \
    --arm-name "$R3" --base-model "$R2_MERGED" --lang sw --mode lora \
    --auto-core-tau 0.85 --pd-anchor --pd-eps 0.015 --anchor-batch 4 \
    --multi-anchor-langs "en:64,bn:32,ar:32" --out-dir "$R3_CKPT" \
    > "$LOGDIR/${R3}_train.log" 2>&1
fi
$PY "$ROOT/scripts/merge_lora_for_eval.py" --base-model "$R2_MERGED" --adapter "$R3_CKPT" --out-dir "$R3_MERGED" \
  > "$LOGDIR/${R3}_merge.log" 2>&1
echo "[GPU5-Rev] >>> Evaluating $R3 on SW + AR + BN + EN ..."
$PY "$ROOT/scripts/step5_eval_seq_runner.py" \
  --arm-name "$R3" --checkpoint "$R3_MERGED" --gpu-uuid "$GPU_UUID" --langs "sw,ar,bn" --max-user-gpus 4 \
  > "$LOGDIR/${R3}_eval.log" 2>&1

rm -rf "$BN_S1_MERGED" "$R2_MERGED" "$R3_MERGED"
echo "[GPU5-Rev] REVERSE-ORDER SEQUENTIAL CL (BN -> AR -> SW) COMPLETE!"
