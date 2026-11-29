#!/usr/bin/env bash
set -euo pipefail
PY=/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python
ROOT=/data0/users/lixiaoyang/multilingual-cl-icml27
LOGDIR=/data0/users/lixiaoyang/logs/multilingual_cl_icml27
mkdir -p "$LOGDIR"

GPU_IDX=7
GPU_UUID="GPU-e32711ce-7a7a-6e69-e725-18742fa4cd86"
LORA_S1="$ROOT/checkpoints/seq_stage1_lora_all36_merged"
FFT_S1="/data0/users/lixiaoyang/models/checkpoint/sw_fft8k_seed42/FFT"

# =========================================================================
# CHAIN 1: Seq-LoRA-All36 (Base -> SW -> AR -> BN)
# =========================================================================
L2="seq2_lora_all36_sw_ar"
L2_CKPT="$ROOT/checkpoints/$L2"
L2_MERGED="$ROOT/checkpoints/${L2}_merged"
if [ ! -f "$L2_CKPT/DONE.json" ]; then
  rm -rf "$L2_CKPT"
  echo "[GPU7] >>> Training $L2 (Seq LoRA-All36, SW -> AR) ..."
  CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step5_train_cl_ext.py" \
    --arm-name "$L2" --base-model "$LORA_S1" --lang ar --mode lora \
    --trainable-blocks 0-35 --out-dir "$L2_CKPT" \
    > "$LOGDIR/${L2}_train.log" 2>&1
fi
$PY "$ROOT/scripts/merge_lora_for_eval.py" --base-model "$LORA_S1" --adapter "$L2_CKPT" --out-dir "$L2_MERGED" \
  > "$LOGDIR/${L2}_merge.log" 2>&1
$PY "$ROOT/scripts/step5_eval_seq_runner.py" \
  --arm-name "$L2" --checkpoint "$L2_MERGED" --gpu-uuid "$GPU_UUID" --langs "sw,ar" --max-user-gpus 4 \
  > "$LOGDIR/${L2}_eval.log" 2>&1

L3="seq3_lora_all36_sw_ar_bn"
L3_CKPT="$ROOT/checkpoints/$L3"
L3_MERGED="$ROOT/checkpoints/${L3}_merged"
if [ ! -f "$L3_CKPT/DONE.json" ]; then
  rm -rf "$L3_CKPT"
  echo "[GPU7] >>> Training $L3 (Seq LoRA-All36, SW -> AR -> BN) ..."
  CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step5_train_cl_ext.py" \
    --arm-name "$L3" --base-model "$L2_MERGED" --lang bn --mode lora \
    --trainable-blocks 0-35 --out-dir "$L3_CKPT" \
    > "$LOGDIR/${L3}_train.log" 2>&1
fi
$PY "$ROOT/scripts/merge_lora_for_eval.py" --base-model "$L2_MERGED" --adapter "$L3_CKPT" --out-dir "$L3_MERGED" \
  > "$LOGDIR/${L3}_merge.log" 2>&1
$PY "$ROOT/scripts/step5_eval_seq_runner.py" \
  --arm-name "$L3" --checkpoint "$L3_MERGED" --gpu-uuid "$GPU_UUID" --langs "sw,ar,bn" --max-user-gpus 4 \
  > "$LOGDIR/${L3}_eval.log" 2>&1
rm -rf "$L2_MERGED" "$L3_MERGED" "$LORA_S1"

# =========================================================================
# CHAIN 2: Seq-FFT (Base -> SW -> AR -> BN)
# =========================================================================
F2="seq2_fft_sw_ar"
F2_CKPT="$ROOT/checkpoints/$F2"
if [ ! -f "$F2_CKPT/DONE.json" ]; then
  rm -rf "$F2_CKPT"
  echo "[GPU7] >>> Training $F2 (Seq FFT, SW -> AR) ..."
  CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step5_train_cl_ext.py" \
    --arm-name "$F2" --base-model "$FFT_S1" --lang ar --mode direct \
    --trainable-blocks 0-35 --out-dir "$F2_CKPT" \
    > "$LOGDIR/${F2}_train.log" 2>&1
fi
$PY "$ROOT/scripts/step5_eval_seq_runner.py" \
  --arm-name "$F2" --checkpoint "$F2_CKPT" --gpu-uuid "$GPU_UUID" --langs "sw,ar" --max-user-gpus 4 \
  > "$LOGDIR/${F2}_eval.log" 2>&1

F3="seq3_fft_sw_ar_bn"
F3_CKPT="$ROOT/checkpoints/$F3"
if [ ! -f "$F3_CKPT/DONE.json" ]; then
  rm -rf "$F3_CKPT"
  echo "[GPU7] >>> Training $F3 (Seq FFT, SW -> AR -> BN) ..."
  CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step5_train_cl_ext.py" \
    --arm-name "$F3" --base-model "$F2_CKPT" --lang bn --mode direct \
    --trainable-blocks 0-35 --out-dir "$F3_CKPT" \
    > "$LOGDIR/${F3}_train.log" 2>&1
fi
$PY "$ROOT/scripts/step5_eval_seq_runner.py" \
  --arm-name "$F3" --checkpoint "$F3_CKPT" --gpu-uuid "$GPU_UUID" --langs "sw,ar,bn" --max-user-gpus 4 \
  > "$LOGDIR/${F3}_eval.log" 2>&1
# Keep F3, remove intermediate F2 BF16 weights only after F3 eval done to save 8 GB
rm -rf "$F2_CKPT"/*.safetensors

echo "[GPU7] ALL SEQ BASELINE CHAINS COMPLETE!"
