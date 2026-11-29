#!/usr/bin/env bash
set -euo pipefail
PY=/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python
ROOT=/data0/users/lixiaoyang/multilingual-cl-icml27
LOGDIR=/data0/users/lixiaoyang/logs/multilingual_cl_icml27
BASE=/data0/users/lixiaoyang/models/Mistral-7B-v0.1
mkdir -p "$LOGDIR"

GPU_IDX=${1:?Pass GPU index}
GPU_UUID=${2:?Pass GPU UUID}

# 0. Untouched Base Mistral-7B-v0.1
echo "[Mistral7B] >>> Evaluating Base ..."
$PY "$ROOT/scripts/step5_mistral_eval_runner.py" \
  --arm-name "mistral7b_base" --checkpoint "$BASE" --gpu-uuid "$GPU_UUID" \
  --stages "reading_sw,sib_sw,xnli_sw,reading_en,gsm8k_en" \
  > "$LOGDIR/mistral7b_base_eval.log" 2>&1

run_mistral_arm() {
  local NAME=$1
  shift
  local CKPT="$ROOT/checkpoints/$NAME"
  local MERGED="$ROOT/checkpoints/${NAME}_merged_tmp"
  if [ ! -f "$CKPT/DONE.json" ]; then
    rm -rf "$CKPT"
    echo "[Mistral7B] >>> Training $NAME ..."
    CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step5_train_cl_ext.py" \
      --arm-name "$NAME" --base-model "$BASE" --lang sw --mode lora --retokenize-raw \
      --out-dir "$CKPT" "$@" \
      > "$LOGDIR/${NAME}_train.log" 2>&1
  fi
  echo "[Mistral7B] >>> Merging & Evaluating $NAME ..."
  $PY "$ROOT/scripts/merge_lora_for_eval.py" --base-model "$BASE" --adapter "$CKPT" --out-dir "$MERGED" \
    > "$LOGDIR/${NAME}_merge.log" 2>&1
  $PY "$ROOT/scripts/step5_mistral_eval_runner.py" \
    --arm-name "$NAME" --checkpoint "$MERGED" --gpu-uuid "$GPU_UUID" \
    --stages "reading_sw,sib_sw,xnli_sw,reading_en,gsm8k_en" \
    > "$LOGDIR/${NAME}_eval.log" 2>&1
  rm -rf "$MERGED"
  echo "[Mistral7B] <<< DONE $NAME"
}

# 1. PD-GeoBA-LoRA (Zero-tuning tau=0.85, eps=0.015, generic EN anchor 64 rows!)
run_mistral_arm "mistral7b_pd_geoba_lora" \
  --auto-core-tau 0.85 --pd-anchor --pd-eps 0.015 --anchor-source generic_en --anchor-n 64 --anchor-batch 4

# 2. LoRA-All32 (Full 32-layer LoRA baseline)
run_mistral_arm "mistral7b_lora_all32" \
  --trainable-blocks 0-31

# 3. LinguaMap-Late4 (Only last 4 layers B28-31)
run_mistral_arm "mistral7b_linguamap_late4" \
  --trainable-blocks 28-31

echo "[Mistral7B] ALL NON-QWEN 3RD FAMILY EXPERIMENTS COMPLETE!"
