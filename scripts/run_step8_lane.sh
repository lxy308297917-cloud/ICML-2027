#!/usr/bin/env bash
# Step 8 Autonomous Execution Suite: Qwen3-8B & Llama-3.1-8B-Instruct (Main + Controlled + Deep Analysis)
# All new checkpoints & temp merges go strictly to /data1/lixiaoyang/checkpoints/icml27_step8/ (2.8 TiB free).
# Usage: bash scripts/run_step8_lane.sh <TASK_ID> <GPU_IDX> <GPU_UUID>
set -euo pipefail
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4

TASK=${1:?Pass TASK_ID}
GPU_IDX=${2:?Pass GPU_IDX}
GPU_UUID=${3:?Pass GPU_UUID}

PY=/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python
ROOT=/data0/users/lixiaoyang/multilingual-cl-icml27
CKPT_D1=/data1/lixiaoyang/checkpoints/icml27_step8
LOGDIR=/data0/users/lixiaoyang/logs/multilingual_cl_icml27/step8
Q8B=/data0/users/lixiaoyang/models/Qwen3-8B
LLAMA=/data1/lixiaoyang/models/Llama-3.1-8B-Instruct
mkdir -p "$CKPT_D1" "$LOGDIR" "$ROOT/results/step8"

run_q8b_lora() {
  local NAME=$1; shift
  local CKPT="$CKPT_D1/$NAME"
  local MERGED="$CKPT_D1/${NAME}_merged_tmp"
  if [ ! -f "$CKPT/DONE.json" ]; then
    rm -rf "$CKPT"
    echo "[Step8-Q8B] >>> Training $NAME on GPU $GPU_IDX ..."
    CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step5_train_cl_ext.py" \
      --arm-name "$NAME" --base-model "$Q8B" --lang sw --mode lora --out-dir "$CKPT" "$@" \
      > "$LOGDIR/${NAME}_train.log" 2>&1
  fi
  if [ ! -f "$ROOT/eval_runs_q3_8b/$NAME/parsed_scores.json" ]; then
    echo "[Step8-Q8B] >>> Merging & Evaluating $NAME ..."
    CUDA_VISIBLE_DEVICES="" $PY "$ROOT/scripts/merge_lora_for_eval.py" \
      --base-model "$Q8B" --adapter "$CKPT" --out-dir "$MERGED" \
      > "$LOGDIR/${NAME}_merge.log" 2>&1
    $PY "$ROOT/scripts/step3_q3_8b_eval_runner.py" \
      --arm-name "$NAME" --checkpoint "$MERGED" --gpu-uuid "$GPU_UUID" --max-user-gpus 4 \
      > "$LOGDIR/${NAME}_eval.log" 2>&1
    rm -rf "$MERGED"
  fi
  echo "[Step8-Q8B] <<< DONE $NAME"
}

run_llama_lora() {
  local NAME=$1; shift
  local CKPT="$CKPT_D1/$NAME"
  local MERGED="$CKPT_D1/${NAME}_merged_tmp"
  if [ ! -f "$CKPT/DONE.json" ]; then
    rm -rf "$CKPT"
    echo "[Step8-Llama] >>> Training $NAME on GPU $GPU_IDX ..."
    CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step5_train_cl_ext.py" \
      --arm-name "$NAME" --base-model "$LLAMA" --lang sw --mode lora --retokenize-raw \
      --anchor-source generic_en --anchor-n 128 --out-dir "$CKPT" "$@" \
      > "$LOGDIR/${NAME}_train.log" 2>&1
  fi
  if [ ! -f "$ROOT/eval_runs_llama31_8b/$NAME/parsed_scores.json" ]; then
    echo "[Step8-Llama] >>> Merging & Evaluating $NAME ..."
    CUDA_VISIBLE_DEVICES="" $PY "$ROOT/scripts/merge_lora_for_eval.py" \
      --base-model "$LLAMA" --adapter "$CKPT" --out-dir "$MERGED" \
      > "$LOGDIR/${NAME}_merge.log" 2>&1
    $PY "$ROOT/scripts/step8_llama31_eval_runner.py" \
      --arm-name "$NAME" --checkpoint "$MERGED" --gpu-uuid "$GPU_UUID" --max-user-gpus 4 \
      > "$LOGDIR/${NAME}_eval.log" 2>&1
    rm -rf "$MERGED"
  fi
  echo "[Step8-Llama] <<< DONE $NAME"
}

case "$TASK" in
  # ===== Wave 1 Fast Audits (~3-12 min each) =====
  q4b_grad_and_step7a)
    if [ ! -f "$ROOT/results/step7a_nonbos_prefix_and_rmsnorm_audit.json" ]; then
      CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step7a_nonbos_prefix_and_rmsnorm_audit.py" \
        > "$LOGDIR/step7a_nonbos.log" 2>&1
    fi
    if [ ! -f "$ROOT/results/step7b_post_sft_ar_bn_o32.json" ]; then
      CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step7b_post_sft_ar_bn_o32.py" \
        > "$LOGDIR/step7b_ar_bn_o32.log" 2>&1
    fi
    if [ ! -f "$ROOT/results/step7c_unclipped_belebele_qwen3_4b.json" ]; then
      CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step7c_unclipped_belebele_qwen3_4b.py" \
        > "$LOGDIR/step7c_belebele_1536.log" 2>&1
    fi
    if [ ! -f "$ROOT/results/step8/grad_interference_qwen3_4b.json" ]; then
      CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step8_gradient_interference_probe.py" \
        --model-name Qwen3-4B --base-model /data0/users/lixiaoyang/models/Qwen3-4B \
        --out-json "$ROOT/results/step8/grad_interference_qwen3_4b.json" \
        > "$LOGDIR/grad_interf_q4b.log" 2>&1
    fi
    ;;

  q8b_analysis)
    CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step6b_multibench_metric_correlation.py" \
      --model "$Q8B" --out-dir "$ROOT/reports/step8_qwen3_8b_multibench" \
      --belebele-max-len 1536 --batch-size 4 \
      > "$LOGDIR/q8b_step6b_19lang.log" 2>&1
    CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step8_gradient_interference_probe.py" \
      --model-name Qwen3-8B --base-model "$Q8B" \
      --out-json "$ROOT/results/step8/grad_interference_qwen3_8b.json" \
      > "$LOGDIR/grad_interf_q8b.log" 2>&1
    ;;

  q8b_controlled_train)
    # 3 decisive controlled arms on Qwen3-8B SW 8k (core B13-23 => 25 open layers => r=44 matched!)
    run_q8b_lora "q3_8b_lora_r44_all36" --trainable-blocks "0-35" --lora-r 44 --lora-alpha 88
    run_q8b_lora "q3_8b_geo_b13_23_noanchor" --trainable-blocks "0-12,24-35"
    run_q8b_lora "q3_8b_lwf_kl_lora" --trainable-blocks "0-35" --lwf-kl-weight 1.0 --lwf-temp 2.0 --anchor-batch 4
    ;;

  q8b_mechanistic_audit)
    SPEC="$ROOT/results/step8/q8b_audit_specs.json"
    cat > "$SPEC" <<JSON
[
  ["Late4", "lora", "$ROOT/checkpoints/q3_8b_linguamap_late4", true],
  ["LoRA-All36", "lora", "$ROOT/checkpoints/q3_8b_lora_all36", false],
  ["LoRA-All36-r44", "lora", "$CKPT_D1/q3_8b_lora_r44_all36", false],
  ["Geo-NoAnchor", "lora", "$CKPT_D1/q3_8b_geo_b13_23_noanchor", true],
  ["LwF-KL-LoRA", "lora", "$CKPT_D1/q3_8b_lwf_kl_lora", false],
  ["PD-GeoBA-LoRA", "lora", "$ROOT/checkpoints/q3_8b_pd_geoba_lora", true]
]
JSON
    CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step8_mechanistic_audit_8b.py" \
      --model-name Qwen3-8B --base-model "$Q8B" \
      --checkpoints-json "$SPEC" \
      --out-json "$ROOT/results/step8/mechanistic_audit_qwen3_8b.json" \
      > "$LOGDIR/q8b_mechanistic_audit.log" 2>&1
    ;;

  llama_analysis_and_base)
    CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step6b_multibench_metric_correlation.py" \
      --model "$LLAMA" --out-dir "$ROOT/reports/step8_llama31_8b_multibench" \
      --belebele-max-len 1536 --batch-size 4 \
      > "$LOGDIR/llama_step6b_19lang.log" 2>&1
    CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step8_gradient_interference_probe.py" \
      --model-name Llama-3.1-8B-Instruct --base-model "$LLAMA" \
      --out-json "$ROOT/results/step8/grad_interference_llama31_8b.json" \
      > "$LOGDIR/grad_interf_llama.log" 2>&1
    if [ ! -f "$ROOT/eval_runs_llama31_8b/llama31_8b_base/parsed_scores.json" ]; then
      $PY "$ROOT/scripts/step8_llama31_eval_runner.py" \
        --arm-name "llama31_8b_base" --checkpoint "$LLAMA" --gpu-uuid "$GPU_UUID" --max-user-gpus 4 \
        > "$LOGDIR/llama31_8b_base_eval.log" 2>&1
    fi
    ;;

  llama_train_suite_a)
    # PD-GeoBA-LoRA (auto-core tau=0.85, eps=0.015) + Late4 + LoRA-All32
    run_llama_lora "llama31_8b_pd_geoba_lora" --auto-core-tau 0.85 --pd-anchor --pd-eps 0.015 --anchor-batch 4
    run_llama_lora "llama31_8b_linguamap_late4" --trainable-blocks "28-31"
    run_llama_lora "llama31_8b_lora_all32" --trainable-blocks "0-31"
    ;;

  llama_train_suite_b)
    # Wait until PD-GeoBA-LoRA DONE.json exists to extract exact core & matched rank!
    PD_DONE="$CKPT_D1/llama31_8b_pd_geoba_lora/DONE.json"
    if [ ! -f "$PD_DONE" ]; then
      echo "[Step8-Llama] Waiting for $PD_DONE ..." >&2
      exit 2
    fi
    READ_OUT=$($PY -c "
import json
d = json.load(open('$PD_DONE'))
tb = d['trainable_blocks']
r_m = max(8, round(64 * len(tb) / 32))
print(','.join(str(x) for x in tb), r_m)
")
    OPEN_BLOCKS=$(echo "$READ_OUT" | awk '{print $1}')
    R_MATCH=$(echo "$READ_OUT" | awk '{print $2}')
    A_MATCH=$((R_MATCH * 2))
    echo "[Step8-Llama] Auto-matched rank r=$R_MATCH (alpha=$A_MATCH) for open blocks=$OPEN_BLOCKS"
    run_llama_lora "llama31_8b_lora_matched_all32" --trainable-blocks "0-31" --lora-r "$R_MATCH" --lora-alpha "$A_MATCH"
    run_llama_lora "llama31_8b_geo_noanchor" --trainable-blocks "$OPEN_BLOCKS"
    run_llama_lora "llama31_8b_lwf_kl_lora" --trainable-blocks "0-31" --lwf-kl-weight 1.0 --lwf-temp 2.0 --anchor-batch 4
    ;;

  llama_lwf_kl_only)
    run_llama_lora "llama31_8b_lwf_kl_lora" --trainable-blocks "0-31" --lwf-kl-weight 1.0 --lwf-temp 2.0 --anchor-batch 4
    ;;

  llama_mechanistic_audit)
    SPEC="$ROOT/results/step8/llama_audit_specs.json"
    cat > "$SPEC" <<JSON
[
  ["Late4", "lora", "$CKPT_D1/llama31_8b_linguamap_late4", true],
  ["LoRA-All32", "lora", "$CKPT_D1/llama31_8b_lora_all32", false],
  ["LoRA-All32-Matched", "lora", "$CKPT_D1/llama31_8b_lora_matched_all32", false],
  ["Geo-NoAnchor", "lora", "$CKPT_D1/llama31_8b_geo_noanchor", true],
  ["LwF-KL-LoRA", "lora", "$CKPT_D1/llama31_8b_lwf_kl_lora", false],
  ["PD-GeoBA-LoRA", "lora", "$CKPT_D1/llama31_8b_pd_geoba_lora", true]
]
JSON
    CUDA_VISIBLE_DEVICES=$GPU_IDX $PY "$ROOT/scripts/step8_mechanistic_audit_8b.py" \
      --model-name Llama-3.1-8B-Instruct --base-model "$LLAMA" \
      --checkpoints-json "$SPEC" \
      --out-json "$ROOT/results/step8/mechanistic_audit_llama31_8b.json" \
      > "$LOGDIR/llama_mechanistic_audit.log" 2>&1
    ;;

  *)
    echo "Unknown TASK: $TASK" >&2
    exit 1
    ;;
esac
echo "[Step8] <<< TASK $TASK COMPLETE on GPU $GPU_IDX"
