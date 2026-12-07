#!/usr/bin/env bash
# rev1205 core null-space pilot: 4 LoRA arms (M0 / M1-freeze / NS-k32 / NS-k128) + V2 + EN3 eval, one GPU.
# Usage:  bash run_rev1205_core_ns_pilot.sh            # full run
#         bash run_rev1205_core_ns_pilot.sh --smoke c_ns_k32
# If CUDA_VISIBLE_DEVICES is unset, an idle GPU is picked by pick_idle_gpu.py (AGENTS.md rules); exits if none.
set -euo pipefail
cd /data0/users/lixiaoyang/multilingual-cl-icml27
PY=/data1/lixiaoyang/envs/qwen3-multilingual-20261031/bin/python
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  CUDA_VISIBLE_DEVICES=$($PY scripts/pick_idle_gpu.py) || { echo "[run] no idle GPU, abort"; exit 2; }
fi
export CUDA_VISIBLE_DEVICES CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "[run] $(date '+%F %T') GPU=${CUDA_VISIBLE_DEVICES} args=$*"
if [[ "${1:-}" == "--smoke" ]]; then
  $PY -u scripts/rev1205_core_ns_pilot.py --smoke "$2"
else
  $PY -u scripts/rev1205_core_ns_pilot.py --gpu-uuid "${CUDA_VISIBLE_DEVICES}"
fi
echo "[run] $(date '+%F %T') finished"
