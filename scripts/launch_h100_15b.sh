#!/usr/bin/env bash
# ==============================================================================
# 星明かり-15B (Hoshiakari-15B-FractalSeiritsu) — One-Shot H100 $200 Launcher
# ==============================================================================
# Requirements on H100 80GB/94GB node:
#   - Repo cloned at /workspace/LuePrism
#   - `models/Hoshiakari-4B-Distill-v1` uploaded (model.safetensors, config, tokenizer)
# ==============================================================================
set -euo pipefail

REPO_DIR="${REPO_DIR:-/workspace/LuePrism}"
DATA_DIR="${DATA_DIR:-/workspace/data_15b}"
INIT_15B="${INIT_15B:-/workspace/Hoshiakari-15B-Init}"
OUT_STAGE12="${OUT_STAGE12:-/workspace/Hoshiakari-15B-Stage12}"
OUT_FINAL="${OUT_FINAL:-/workspace/Hoshiakari-15B-v1}"
TARGET_TOKENS="${TARGET_TOKENS:-6000000000}"   # 6B tokens = 12GB uint16 memmap

export PYTHONPATH="${REPO_DIR}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

echo "[1/5] Installing H100 high-speed kernels (liger-kernel, datasets, safetensors, tokenizers)..."
pip install -q --upgrade datasets safetensors tokenizers numpy liger-kernel || true

echo "[2/5] Expanding Hoshiakari-4B-Distill-v1 -> Hoshiakari-15B-Init (2x HyperCloning + 2M Engram)..."
if [ ! -f "${INIT_15B}/model.safetensors" ]; then
  python3 "${REPO_DIR}/scripts/expand_4b_to_15b_snowball.py" \
    --src-dir "${REPO_DIR}/models/Hoshiakari-4B-Distill-v1" \
    --dst-dir "${INIT_15B}" \
    --symmetry-eps 1e-4
fi

echo "[3/5] Streaming high-density 6B tokens (35% EN-Edu / 25% JP / 20% Code / 15% Math / 5% Curated) + 20K JP<->EN..."
if [ ! -f "${DATA_DIR}/manifest.json" ]; then
  python3 "${REPO_DIR}/scripts/prepare_15b_h100_dataset.py" \
    --tok-path "${INIT_15B}/tokenizer.json" \
    --out-dir "${DATA_DIR}" \
    --target-tokens "${TARGET_TOKENS}" \
    --interlingua-pairs 20000
fi

echo "[4/5] Stage 1+2 Pretraining (8-bit NorMuon + MuonClip + ProgDepth D2->D3 + WSD + L2 Interlingua)..."
# 65,536 tok/step * 90,000 steps ≈ 5.9B tokens (adjust --total-steps for exact budget)
python3 "${REPO_DIR}/scripts/train_hoshiakari_15b_h100.py" \
  --stage pretrain \
  --init-dir "${INIT_15B}" \
  --out-dir "${OUT_STAGE12}" \
  --data-dir "${DATA_DIR}" \
  --interlingua-jsonl "${DATA_DIR}/jp_en_parallel_pairs.jsonl" \
  --interlingua-weight 0.05 \
  --total-steps 90000 \
  --seq-len 2048 \
  --micro-bs 2 \
  --grad-accum 16 \
  --lr-muon 0.015 \
  --lr-adam 2e-4 \
  --normuon-8bit \
  --grad-checkpoint \
  --log-every 25 \
  --save-every 3000

echo "[5/5] Stage 3 Long-Context L4..L9 Awakening (10% budget, 2-Stage Rocket)..."
python3 "${REPO_DIR}/scripts/train_hoshiakari_15b_h100.py" \
  --stage l9-awaken \
  --init-dir "${OUT_STAGE12}" \
  --out-dir "${OUT_FINAL}" \
  --data-dir "${DATA_DIR}" \
  --total-steps 4000 \
  --seq-len 8192 \
  --micro-bs 1 \
  --grad-accum 8 \
  --lr-muon 0.005 \
  --lr-adam 1e-4 \
  --normuon-8bit \
  --grad-checkpoint \
  --log-every 20 \
  --save-every 1000

echo "ALL DONE! Final public-release candidate saved at: ${OUT_FINAL}"
