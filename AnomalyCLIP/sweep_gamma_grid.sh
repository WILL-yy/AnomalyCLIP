#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

GPU_ID="${GPU_ID:-1}"
MAX_JOBS="${MAX_JOBS:-2}"
PYTHON_BIN="${PYTHON_BIN:-python}"

DATASET="${DATASET:-mvtec}"
DATA_PATH="${DATA_PATH:-../../dataset/mvtec}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-./checkpoints/9_12_4_multiscale_multi/epoch_15.pth}"
CLIP_CACHE_PATH="${CLIP_CACHE_PATH:-../../cache}"
RESULT_ROOT="${RESULT_ROOT:-./results/sweeps_gamma_ctxfix_lite}"

FEATURES_LIST="${FEATURES_LIST:-24}"
IMAGE_SIZE="${IMAGE_SIZE:-518}"
DEPTH="${DEPTH:-9}"
N_CTX="${N_CTX:-12}"
T_N_CTX="${T_N_CTX:-4}"

CARPRT_LAMBDA_NORMAL="${CARPRT_LAMBDA_NORMAL:-0.3}"
CARPRT_LAMBDA_ABNORMAL="${CARPRT_LAMBDA_ABNORMAL:-0.5}"
CARPRT_TAU_NORMAL="${CARPRT_TAU_NORMAL:-1.0}"
CARPRT_TAU_ABNORMAL="${CARPRT_TAU_ABNORMAL:-2.0}"

# Keep the default sweep small enough for quick iteration:
# 3 normal-side values x 3 abnormal-side values = 9 runs.
# Exclude the already-tested gn=0 cases with ga=0 and ga=0.1.
GAMMA_NORMALS_CSV="${GAMMA_NORMALS_CSV:-0,0.3,0.7}"
GAMMA_ABNORMALS_CSV="${GAMMA_ABNORMALS_CSV:-0.5,0.7,1.0}"
PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"

export GPU_ID
export MAX_JOBS
export PYTHON_BIN
export DATASET
export DATA_PATH
export CHECKPOINT_PATH
export CLIP_CACHE_PATH
export RESULT_ROOT
export FEATURES_LIST
export IMAGE_SIZE
export DEPTH
export N_CTX
export T_N_CTX
export CARPRT_LAMBDA_NORMAL
export CARPRT_LAMBDA_ABNORMAL
export CARPRT_TAU_NORMAL
export CARPRT_TAU_ABNORMAL
export GAMMA_NORMALS_CSV
export GAMMA_ABNORMALS_CSV
export PYTORCH_ALLOC_CONF

echo "[config] checkpoint: ${CHECKPOINT_PATH}"
echo "[config] result_root: ${RESULT_ROOT}"
echo "[config] gamma_normals: ${GAMMA_NORMALS_CSV}"
echo "[config] gamma_abnormals: ${GAMMA_ABNORMALS_CSV}"
echo "[config] max_jobs: ${MAX_JOBS}"

bash "${SCRIPT_DIR}/sweep_carprt.sh" gamma
