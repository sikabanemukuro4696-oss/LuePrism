#!/usr/bin/env bash
# Multi-GPU (2x / 4x / 8x H100 or B200) seamless resume launcher for Hoshiakari-4B (星明かり-4B)
# Compatible with Vast.ai, RunPod, Lambda, Prime Intellect, or GCP multi-GPU nodes.
#
# Usage:
#   bash scripts/launch_multigpu_4b.sh /path/to/resume_ckpt /path/to/output_dir
#
# Effective global batch size is automatically held constant at 64 sequences (131,072 tok/step)
# so `step`, `tokens_seen`, and WSD LR schedule continue seamlessly from 1x H100 checkpoints!

set -euo pipefail

RESUME_DIR="${1:-/workspace/resume_4b_ckpt}"
OUT_DIR="${2:-/workspace/hoshiakari_fractal_seiritsu_4b}"
NGPU="${NGPU:-$(nvidia-smi -L | wc -l)}"

if [ "${NGPU}" -ge 8 ]; then
  MICRO_BS=8
  GRAD_ACCUM=1
elif [ "${NGPU}" -ge 4 ]; then
  MICRO_BS=8
  GRAD_ACCUM=2
elif [ "${NGPU}" -ge 2 ]; then
  MICRO_BS=8
  GRAD_ACCUM=4
else
  MICRO_BS=8
  GRAD_ACCUM=8
fi

echo "=== Launching Hoshiakari-4B DDP on ${NGPU} GPUs (micro_batch=${MICRO_BS}, grad_accum=${GRAD_ACCUM}, global_bs=$((NGPU * MICRO_BS * GRAD_ACCUM))) ==="
export PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
export PYTHONPATH="$(pwd)"

EXTRA_ARGS=()
if [ -f "${RESUME_DIR}/model.safetensors" ]; then
  echo "[Resume] Using checkpoint: ${RESUME_DIR}"
  EXTRA_ARGS+=(--resume-from "${RESUME_DIR}")
else
  echo "[WARN] No model.safetensors found in ${RESUME_DIR}; starting fresh unless --grow-from is added."
fi

torchrun --standalone --nproc_per_node="${NGPU}" \
  scripts/train_fractal_seiritsu_cloud.py \
  --preset fractal-seiritsu-4b \
  --vocab-dir models/hoshiakari_vocab_49k \
  --output-dir "${OUT_DIR}" \
  --use-hf-stream --min-doc-chars 1200 \
  --tsukiakari-data-dir data --tsukiakari-mix-ratio 0.18 \
  --kd-weight 0.0 \
  --jepa-weight 0.25 --jepa-end-weight 0.50 --rec-weight 0.10 \
  --parallel-l1-weight 0.25 --parallel-l1-every 4 \
  --epistemic-weight 0.10 --rho1-keep-ratio 0.65 \
  --depth-climb --salience-chunker --aux-every 4 --compile-model --hot-paging --bead-mech3 \
  --total-tokens 5000000000 --seq-len 2048 \
  --micro-batch "${MICRO_BS}" --grad-accum "${GRAD_ACCUM}" \
  --muon-lr 0.015 --adamw-lr 3e-4 --embed-lr 8e-4 \
  --log-every 20 --save-every 200 \
  "${EXTRA_ARGS[@]}"
