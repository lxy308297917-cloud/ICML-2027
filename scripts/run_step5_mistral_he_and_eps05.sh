#!/usr/bin/env bash
set -euo pipefail
PY=/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python
ROOT=/data0/users/lixiaoyang/multilingual-cl-icml27
LOGDIR=/data0/users/lixiaoyang/logs/multilingual_cl_icml27
BASE=/data0/users/lixiaoyang/models/Mistral-7B-v0.1
GPU_IDX=1
GPU_UUID="GPU-1a3a5c22-63f7-8edb-d112-4458bb5baa58"

# 1. Train Mistral-7B PD-GeoBA-LoRA with eps=0.05 (calibrated for unaligned base-to-instruct format shift)
NAME="mistral7b_pd_geoba_lora_eps05"
CKPT="$ROOT/checkpoints/$NAME"
MERGED="$ROOT/checkpoints/${NAME}_merged_tmp"
if [ ! -f "$CKPT/DONE.json" ]; then
  rm -rf "$CKPT"
  echo "[GPU1-Mistral+] >>> Training $NAME (eps=0.05) ..."
  CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step5_train_cl_ext.py" \
    --arm-name "$NAME" --base-model "$BASE" --lang sw --mode lora --retokenize-raw \
    --auto-core-tau 0.85 --pd-anchor --pd-eps 0.05 --anchor-source generic_en --anchor-n 64 --anchor-batch 4 \
    --out-dir "$CKPT" > "$LOGDIR/${NAME}_train.log" 2>&1
fi
$PY "$ROOT/scripts/merge_lora_for_eval.py" --base-model "$BASE" --adapter "$CKPT" --out-dir "$MERGED" \
  > "$LOGDIR/${NAME}_merge.log" 2>&1
$PY "$ROOT/scripts/step5_mistral_eval_runner.py" \
  --arm-name "$NAME" --checkpoint "$MERGED" --gpu-uuid "$GPU_UUID" \
  --stages "reading_sw,sib_sw,xnli_sw,reading_en,gsm8k_en,humaneval" \
  > "$LOGDIR/${NAME}_eval.log" 2>&1
rm -rf "$MERGED"

# 2. Add HumanEval+ coding retention to Base, LoRA-All32, PD-GeoBA (eps=0.015), Late4 (~4 min each)
$PY "$ROOT/scripts/step5_mistral_eval_runner.py" \
  --arm-name "mistral7b_base" --checkpoint "$BASE" --gpu-uuid "$GPU_UUID" --stages "humaneval" \
  >> "$LOGDIR/mistral7b_base_eval.log" 2>&1

for arm in mistral7b_pd_geoba_lora mistral7b_lora_all32 mistral7b_linguamap_late4; do
  M_TMP="$ROOT/checkpoints/${arm}_he_tmp"
  $PY "$ROOT/scripts/merge_lora_for_eval.py" --base-model "$BASE" --adapter "$ROOT/checkpoints/$arm" --out-dir "$M_TMP" \
    > "$LOGDIR/${arm}_he_merge.log" 2>&1
  $PY "$ROOT/scripts/step5_mistral_eval_runner.py" \
    --arm-name "$arm" --checkpoint "$M_TMP" --gpu-uuid "$GPU_UUID" --stages "humaneval" \
    >> "$LOGDIR/${arm}_eval.log" 2>&1
  rm -rf "$M_TMP"
done
echo "[GPU1-Mistral+] ALL MISTRAL-7B EXTENDED AUDITS COMPLETE!"
