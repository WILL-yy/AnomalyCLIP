#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

MODE="${1:-all}"

GPU_ID="${GPU_ID:-1}"
MAX_JOBS="${MAX_JOBS:-4}"
PYTHON_BIN="${PYTHON_BIN:-python}"

DATASET="${DATASET:-mvtec}"
DATA_PATH="${DATA_PATH:-../../dataset/mvtec}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-./checkpoints/9_12_4_multiscale_multi/epoch_15.pth}"
CLIP_CACHE_PATH="${CLIP_CACHE_PATH:-../../cache}"
RESULT_ROOT="${RESULT_ROOT:-./results/sweeps}"

FEATURES_LIST="${FEATURES_LIST:-24}"
IMAGE_SIZE="${IMAGE_SIZE:-518}"
DEPTH="${DEPTH:-9}"
N_CTX="${N_CTX:-12}"
T_N_CTX="${T_N_CTX:-4}"

CARPRT_LAMBDA_NORMAL="${CARPRT_LAMBDA_NORMAL:-0.3}"
CARPRT_LAMBDA_ABNORMAL="${CARPRT_LAMBDA_ABNORMAL:-0.5}"
CARPRT_TAU_NORMAL="${CARPRT_TAU_NORMAL:-1.0}"
CARPRT_TAU_ABNORMAL="${CARPRT_TAU_ABNORMAL:-2.0}"

BASE_GAMMA_NORMAL="${BASE_GAMMA_NORMAL:-0.3}"
BASE_GAMMA_ABNORMAL="${BASE_GAMMA_ABNORMAL:-0.7}"

GAMMA_NORMALS_CSV="${GAMMA_NORMALS_CSV:-0,0.1,0.3,0.5}"
GAMMA_ABNORMALS_CSV="${GAMMA_ABNORMALS_CSV:-0.5,0.7,0.9,1.0}"
PATCH_TOPKS=(0.005 0.01 0.02)
PSEUDO_RATIOS=(0.2 0.3 0.4)

mkdir -p "${RESULT_ROOT}"

parse_csv_array() {
    local csv="$1"
    local -n out_ref="$2"
    local item

    out_ref=()
    IFS=',' read -r -a out_ref <<< "${csv}"
    for item in "${out_ref[@]}"; do
        if [[ -z "${item}" ]]; then
            echo "Empty value found in CSV list: ${csv}" >&2
            exit 1
        fi
    done
}

parse_csv_array "${GAMMA_NORMALS_CSV}" GAMMA_NORMALS
parse_csv_array "${GAMMA_ABNORMALS_CSV}" GAMMA_ABNORMALS

array_contains() {
    local needle="$1"
    shift
    local item
    for item in "$@"; do
        if [[ "${item}" == "${needle}" ]]; then
            return 0
        fi
    done
    return 1
}

print_usage() {
    cat <<'EOF'
Usage:
  bash sweep_carprt.sh [gamma|calibration|all]

Environment variables:
  GPU_ID=1
  MAX_JOBS=4
  RESULT_ROOT=./results/sweeps
  GAMMA_NORMALS_CSV=0,0.1,0.3,0.5
  GAMMA_ABNORMALS_CSV=0.5,0.7,0.9,1.0
  BASE_GAMMA_NORMAL=0.3
  BASE_GAMMA_ABNORMAL=0.7
EOF
}

wait_for_slot() {
    while true; do
        local running_jobs
        running_jobs=$(jobs -pr | wc -l | tr -d ' ')
        if (( running_jobs < MAX_JOBS )); then
            break
        fi
        sleep 5
    done
}

launch_test() {
    local run_name="$1"
    shift

    local save_path="${RESULT_ROOT}/${run_name}"
    mkdir -p "${save_path}"

    if [[ -f "${save_path}/log.txt" ]]; then
        echo "[skip] ${run_name} (log.txt exists)"
        return
    fi

    local -a cmd=(
        "${PYTHON_BIN}" test.py
        --dataset "${DATASET}"
        --data_path "${DATA_PATH}"
        --save_path "${save_path}"
        --checkpoint_path "${CHECKPOINT_PATH}"
        --clip_cache_path "${CLIP_CACHE_PATH}"
        --features_list "${FEATURES_LIST}"
        --image_size "${IMAGE_SIZE}"
        --depth "${DEPTH}"
        --n_ctx "${N_CTX}"
        --t_n_ctx "${T_N_CTX}"
        --prompt_mode auto
        --metrics image-level
        --enable_carprt
        --carprt_lambda_normal "${CARPRT_LAMBDA_NORMAL}"
        --carprt_lambda_abnormal "${CARPRT_LAMBDA_ABNORMAL}"
        --carprt_tau_normal "${CARPRT_TAU_NORMAL}"
        --carprt_tau_abnormal "${CARPRT_TAU_ABNORMAL}"
    )
    cmd+=("$@")

    {
        printf 'CUDA_VISIBLE_DEVICES=%q ' "${GPU_ID}"
        printf '%q ' "${cmd[@]}"
        printf '\n'
    } > "${save_path}/command.sh"

    echo "[launch] ${run_name}"
    wait_for_slot
    CUDA_VISIBLE_DEVICES="${GPU_ID}" "${cmd[@]}" > "${save_path}/stdout.log" 2>&1 &
}

launch_gamma_sweep() {
    local gamma_normal
    local gamma_abnormal

    for gamma_normal in "${GAMMA_NORMALS[@]}"; do
        for gamma_abnormal in "${GAMMA_ABNORMALS[@]}"; do
            launch_test \
                "gamma_gn${gamma_normal}_ga${gamma_abnormal}" \
                --carprt_patch_topk 0.01 \
                --carprt_pseudo_normal_ratio 0.3 \
                --fusion_gamma_normal "${gamma_normal}" \
                --fusion_gamma_abnormal "${gamma_abnormal}"
        done
    done

    if ! array_contains "0" "${GAMMA_NORMALS[@]}" || ! array_contains "1.0" "${GAMMA_ABNORMALS[@]}"; then
        launch_test \
            "gamma_only_abnormal_gn0_ga1.0" \
            --carprt_patch_topk 0.01 \
            --carprt_pseudo_normal_ratio 0.3 \
            --fusion_gamma_normal 0.0 \
            --fusion_gamma_abnormal 1.0
    fi

    if ! array_contains "1.0" "${GAMMA_NORMALS[@]}" || ! array_contains "0" "${GAMMA_ABNORMALS[@]}"; then
        launch_test \
            "gamma_only_normal_gn1.0_ga0" \
            --carprt_patch_topk 0.01 \
            --carprt_pseudo_normal_ratio 0.3 \
            --fusion_gamma_normal 1.0 \
            --fusion_gamma_abnormal 0.0
    fi
}

launch_calibration_sweep() {
    local patch_topk
    local pseudo_ratio

    for patch_topk in "${PATCH_TOPKS[@]}"; do
        for pseudo_ratio in "${PSEUDO_RATIOS[@]}"; do
            launch_test \
                "calib_topk${patch_topk}_ratio${pseudo_ratio}_gn${BASE_GAMMA_NORMAL}_ga${BASE_GAMMA_ABNORMAL}" \
                --carprt_patch_topk "${patch_topk}" \
                --carprt_pseudo_normal_ratio "${pseudo_ratio}" \
                --fusion_gamma_normal "${BASE_GAMMA_NORMAL}" \
                --fusion_gamma_abnormal "${BASE_GAMMA_ABNORMAL}"
        done
    done
}

case "${MODE}" in
    gamma)
        launch_gamma_sweep
        ;;
    calibration)
        launch_calibration_sweep
        ;;
    all)
        launch_gamma_sweep
        launch_calibration_sweep
        ;;
    -h|--help|help)
        print_usage
        exit 0
        ;;
    *)
        echo "Unknown mode: ${MODE}" >&2
        print_usage >&2
        exit 1
        ;;
esac

wait
echo "[done] all jobs finished"
echo "[summary] ${PYTHON_BIN} summarize_sweep.py ${RESULT_ROOT}"
