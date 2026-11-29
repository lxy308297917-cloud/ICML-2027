#!/usr/bin/env bash
set -euo pipefail
PY=/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python
ROOT=/data0/users/lixiaoyang/multilingual-cl-icml27
LOGDIR=/data0/users/lixiaoyang/logs/multilingual_cl_icml27
mkdir -p "$LOGDIR"

GPU_IDX=5
GPU_UUID="GPU-4d65516e-eaa6-0d50-ff59-a1c8d4a75df8"
STAGE1_MERGED="$ROOT/checkpoints/seq_stage1_pd_geoba_lora_merged"

# =========================================================================
# CHAIN A: Seq-PD-GeoBA-LoRA (Cumulative O(1) 128-row Multilingual Boundary Anchor)
#   Stage 1: Base -> SW (already merged at STAGE1_MERGED)
#   Stage 2: SW -> AR (anchor: en:64,sw:64)
#   Stage 3: SW -> AR -> BN (anchor: en:64,sw:32,ar:32)
# =========================================================================
S2="seq2_pd_geoba_sw_ar_lora"
S2_CKPT="$ROOT/checkpoints/$S2"
S2_MERGED="$ROOT/checkpoints/${S2}_merged"
if [ ! -f "$S2_CKPT/DONE.json" ]; then
  rm -rf "$S2_CKPT"
  echo "[GPU5] >>> Training $S2 (SW -> AR, cumulative anchor en:64,sw:64) ..."
  CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step5_train_cl_ext.py" \
    --arm-name "$S2" --base-model "$STAGE1_MERGED" --lang ar --mode lora \
    --auto-core-tau 0.85 --pd-anchor --pd-eps 0.015 --anchor-batch 4 \
    --multi-anchor-langs "en:64,sw:64" --out-dir "$S2_CKPT" \
    > "$LOGDIR/${S2}_train.log" 2>&1
fi
$PY "$ROOT/scripts/merge_lora_for_eval.py" --base-model "$STAGE1_MERGED" --adapter "$S2_CKPT" --out-dir "$S2_MERGED" \
  > "$LOGDIR/${S2}_merge.log" 2>&1
echo "[GPU5] >>> Evaluating $S2 on SW + AR + EN ..."
$PY "$ROOT/scripts/step5_eval_seq_runner.py" \
  --arm-name "$S2" --checkpoint "$S2_MERGED" --gpu-uuid "$GPU_UUID" --langs "sw,ar" --max-user-gpus 4 \
  > "$LOGDIR/${S2}_eval.log" 2>&1

S3="seq3_pd_geoba_sw_ar_bn_lora"
S3_CKPT="$ROOT/checkpoints/$S3"
S3_MERGED="$ROOT/checkpoints/${S3}_merged"
if [ ! -f "$S3_CKPT/DONE.json" ]; then
  rm -rf "$S3_CKPT"
  echo "[GPU5] >>> Training $S3 (SW -> AR -> BN, cumulative anchor en:64,sw:32,ar:32) ..."
  CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step5_train_cl_ext.py" \
    --arm-name "$S3" --base-model "$S2_MERGED" --lang bn --mode lora \
    --auto-core-tau 0.85 --pd-anchor --pd-eps 0.015 --anchor-batch 4 \
    --multi-anchor-langs "en:64,sw:32,ar:32" --out-dir "$S3_CKPT" \
    > "$LOGDIR/${S3}_train.log" 2>&1
fi
$PY "$ROOT/scripts/merge_lora_for_eval.py" --base-model "$S2_MERGED" --adapter "$S3_CKPT" --out-dir "$S3_MERGED" \
  > "$LOGDIR/${S3}_merge.log" 2>&1
echo "[GPU5] >>> Evaluating $S3 on SW + AR + BN + EN ..."
$PY "$ROOT/scripts/step5_eval_seq_runner.py" \
  --arm-name "$S3" --checkpoint "$S3_MERGED" --gpu-uuid "$GPU_UUID" --langs "sw,ar,bn" --max-user-gpus 4 \
  > "$LOGDIR/${S3}_eval.log" 2>&1
rm -rf "$S2_MERGED" "$S3_MERGED"

# =========================================================================
# CHAIN B: Ablation Seq-PD-GeoBA-LoRA (EN-only anchor, NO SW/AR anchor rows!)
#   Isolates frozen universal core vs cumulative multilingual boundary anchoring.
# =========================================================================
E2="seq2_pd_geoba_enonly_sw_ar"
E2_CKPT="$ROOT/checkpoints/$E2"
E2_MERGED="$ROOT/checkpoints/${E2}_merged"
if [ ! -f "$E2_CKPT/DONE.json" ]; then
  rm -rf "$E2_CKPT"
  echo "[GPU5] >>> Training $E2 (EN-only anchor ablation, SW -> AR) ..."
  CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step5_train_cl_ext.py" \
    --arm-name "$E2" --base-model "$STAGE1_MERGED" --lang ar --mode lora \
    --auto-core-tau 0.85 --pd-anchor --pd-eps 0.015 --anchor-batch 4 \
    --anchor-source space_v3 --anchor-n 128 --out-dir "$E2_CKPT" \
    > "$LOGDIR/${E2}_train.log" 2>&1
fi
$PY "$ROOT/scripts/merge_lora_for_eval.py" --base-model "$STAGE1_MERGED" --adapter "$E2_CKPT" --out-dir "$E2_MERGED" \
  > "$LOGDIR/${E2}_merge.log" 2>&1
$PY "$ROOT/scripts/step5_eval_seq_runner.py" \
  --arm-name "$E2" --checkpoint "$E2_MERGED" --gpu-uuid "$GPU_UUID" --langs "sw,ar" --max-user-gpus 4 \
  > "$LOGDIR/${E2}_eval.log" 2>&1

E3="seq3_pd_geoba_enonly_sw_ar_bn"
E3_CKPT="$ROOT/checkpoints/$E3"
E3_MERGED="$ROOT/checkpoints/${E3}_merged"
if [ ! -f "$E3_CKPT/DONE.json" ]; then
  rm -rf "$E3_CKPT"
  echo "[GPU5] >>> Training $E3 (EN-only anchor ablation, SW -> AR -> BN) ..."
  CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step5_train_cl_ext.py" \
    --arm-name "$E3" --base-model "$E2_MERGED" --lang bn --mode lora \
    --auto-core-tau 0.85 --pd-anchor --pd-eps 0.015 --anchor-batch 4 \
    --anchor-source space_v3 --anchor-n 128 --out-dir "$E3_CKPT" \
    > "$LOGDIR/${E3}_train.log" 2>&1
fi
$PY "$ROOT/scripts/merge_lora_for_eval.py" --base-model "$E2_MERGED" --adapter "$E3_CKPT" --out-dir "$E3_MERGED" \
  > "$LOGDIR/${E3}_merge.log" 2>&1
$PY "$ROOT/scripts/step5_eval_seq_runner.py" \
  --arm-name "$E3" --checkpoint "$E3_MERGED" --gpu-uuid "$GPU_UUID" --langs "sw,ar,bn" --max-user-gpus 4 \
  > "$LOGDIR/${E3}_eval.log" 2>&1
rm -rf "$E2_MERGED" "$E3_MERGED" "$STAGE1_MERGED"

echo "[GPU5] ALL SEQ-PD-GEOBA CHAINS COMPLETE!"
