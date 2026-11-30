#!/usr/bin/env bash
# Step 7 Wave 1: 4-GPU Parallel Mechanistic & Cross-Family Audit Suite (strictly GPUs 0-3, 100% empty!)
set -euo pipefail
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4

LANE=${1:?Pass lane 0|1|2|3}
GPU_IDX=${2:-$LANE}
GPU_UUID=${3:-GPU-6f39cd66-8deb-a8bb-1b2e-8b96432fa573}
PY=/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python
ROOT=/data0/users/lixiaoyang/multilingual-cl-icml27
LOGDIR=/data0/users/lixiaoyang/logs/multilingual_cl_icml27
mkdir -p "$LOGDIR"

if [ "$LANE" == "0" ]; then
  export CUDA_VISIBLE_DEVICES=$GPU_IDX
  echo "[Step7-L0] >>> Running Step7A (Non-BOS Prefix & RMSNorm Audit)..."
  $PY "$ROOT/scripts/step7a_nonbos_prefix_and_rmsnorm_audit.py" > "$LOGDIR/step7a_nonbos_prefix.log" 2>&1
  echo "[Step7-L0] >>> Running Step7B (Post-SFT AR & BN O_32 Closure)..."
  $PY "$ROOT/scripts/step7b_post_sft_ar_bn_o32.py" > "$LOGDIR/step7b_post_sft_ar_bn.log" 2>&1
  echo "[Step7-L0] >>> Running Step7C (Unclipped 19-Lang Belebele on Qwen3-4B)..."
  $PY "$ROOT/scripts/step7c_unclipped_belebele_qwen3_4b.py" > "$LOGDIR/step7c_unclipped_belebele.log" 2>&1
  echo "[Step7-L0] <<< ALL LANE 0 AUDITS COMPLETE!"

elif [ "$LANE" == "1" ]; then
  export CUDA_VISIBLE_DEVICES=$GPU_IDX
  echo "[Step7-L1] >>> Running Cross-Family 19-Lang x 4-Bench on Mistral-7B-v0.1..."
  $PY "$ROOT/scripts/step6b_multibench_metric_correlation.py" \
    --model /data0/users/lixiaoyang/models/Mistral-7B-v0.1 \
    --out-dir "$ROOT/reports/step6b_mistral7b" \
    --belebele-max-len 1536 --batch-size 4 \
    > "$LOGDIR/step7_mistral7b_multibench.log" 2>&1
  cp "$ROOT/reports/step6b_mistral7b/results.json" "$ROOT/results/step6b_mistral7b_multibench.json"
  echo "[Step7-L1] <<< MISTRAL-7B MULTIBENCH COMPLETE!"

elif [ "$LANE" == "2" ]; then
  export CUDA_VISIBLE_DEVICES=$GPU_IDX
  echo "[Step7-L2] >>> Running Cross-Family 19-Lang x 4-Bench on Qwen2.5-1.5B-Instruct..."
  $PY "$ROOT/scripts/step6b_multibench_metric_correlation.py" \
    --model /data0/users/lixiaoyang/models/Qwen2.5-1.5B-Instruct \
    --out-dir "$ROOT/reports/step6b_qwen25_1p5b" \
    --belebele-max-len 1536 --batch-size 8 \
    > "$LOGDIR/step7_qwen25_1p5b_multibench.log" 2>&1
  cp "$ROOT/reports/step6b_qwen25_1p5b/results.json" "$ROOT/results/step6b_qwen25_1p5b_multibench.json"
  echo "[Step7-L2] <<< QWEN2.5-1.5B MULTIBENCH COMPLETE!"

elif [ "$LANE" == "3" ]; then
  echo "[Step7-L3] >>> Evaluating MoFO-OuterRollback (reading,core,humaneval) on $GPU_UUID..."
  $PY "$ROOT/scripts/step2_eval_runner.py" \
    --arm-name "mofo_outer_rollback" \
    --checkpoint "/data1/lixiaoyang/checkpoints/mofo_sw_rollback8k/Outer" \
    --kind full --gpu-uuid "$GPU_UUID" --stages "reading,core,humaneval" --max-user-gpus 4 \
    > "$LOGDIR/step7_mofo_outer_rollback_eval.log" 2>&1
  echo "[Step7-L3] >>> Evaluating AR Base SIB-200..."
  $PY "$ROOT/scripts/step3_ar_eval_runner.py" \
    --arm-name "ar_base_sib_audit" \
    --checkpoint "/data0/users/lixiaoyang/models/Qwen3-4B" \
    --gpu-uuid "$GPU_UUID" --stages "sib" --max-user-gpus 4 \
    > "$LOGDIR/step7_ar_base_sib.log" 2>&1
  echo "[Step7-L3] >>> Evaluating AR FFT SIB-200..."
  $PY "$ROOT/scripts/step3_ar_eval_runner.py" \
    --arm-name "ar_fft_sib_audit" \
    --checkpoint "/data1/lixiaoyang/checkpoints/qwen3_ar_mofo_8k_v1/FFT" \
    --gpu-uuid "$GPU_UUID" --stages "sib" --max-user-gpus 4 \
    > "$LOGDIR/step7_ar_fft_sib.log" 2>&1
  echo "[Step7-L3] <<< ALL LANE 3 FORMAL CLOSURE EVALS COMPLETE!"
else
  echo "Unknown LANE: $LANE" >&2
  exit 1
fi
