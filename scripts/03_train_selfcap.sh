#!/usr/bin/env bash
# Train FreeTimeGsVanilla on SelfCap sequence(s) with the verified paper_selfcap
# recipe and export uncompressed per-frame PLYs in QUEEN-compatible layout:
#
#   ${SELFCAP_TRAIN_OUT_DIR}/<scene>/
#     ├── cameras_normalized.json
#     ├── ckpts/ckpt_29999.pt
#     ├── stats/val_step29999.json
#     └── frames/<frame:04d>/point_cloud/iteration_<max_steps>/point_cloud.ply
#
# Usage:
#   ./scripts/03_train_selfcap.sh corgi1
#   ./scripts/03_train_selfcap.sh --gpu 1 dance1
#   ./scripts/03_train_selfcap.sh --gpu 0 --all
#   ./scripts/03_train_selfcap.sh --export-only corgi1   # Re-export PLYs from ckpt_29999.pt

set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/selfcap_config.sh"

SCENES=()
GPU="${GPU:-0}"
PRESET="${PRESET:-paper_selfcap}"
MAX_STEPS=30000
LAMBDA_4D_REG_OVERRIDE=""
OPACITY_THRESHOLD="0.0039"
RESULT_SUFFIX=""
INIT_NPZ_OVERRIDE=""
EXPORT_ONLY=0
CKPT_PATH_OVERRIDE=""
DRY_RUN=0
EXTRA_ARGS=()

usage() {
    cat <<EOF
Usage: $0 [OPTIONS] [SCENE ...] [-- EXTRA_TRAINER_ARGS...]

Trains FreeTimeGsVanilla (${PRESET} preset) on prepared SelfCap scenes from:
  ${SELFCAP_PROCESSED_DIR}/<scene>/
and writes checkpoints + uncompressed per-frame PLYs to:
  ${SELFCAP_TRAIN_OUT_DIR}/<scene>/frames/<frame:04d>/point_cloud/iteration_<max_steps>/point_cloud.ply

Options:
  --all                     Train all 6 official SelfCap scenes (${ALL_SELFCAP_SCENES[*]})
  --gpu ID                  CUDA_VISIBLE_DEVICES id (default: ${GPU})
  --preset NAME             Trainer preset name (default: ${PRESET})
  --max-steps N             Training iterations (default: ${MAX_STEPS})
  --lambda-4d-reg VAL       Override 4D temporal regularization weight (default: 1e-2)
  --opacity-threshold VAL   Per-frame PLY visibility cutoff (default: ${OPACITY_THRESHOLD})
  --result-suffix STR       Optional suffix appended to output dir (<scene><STR>)
  --init-npz PATH           Explicit init NPZ path (default: <data_dir>/init_4d.npz)
  --export-only             Skip training; export PLYs + cameras from checkpoint
  --ckpt-path PATH          Checkpoint path for --export-only (default: <result_dir>/ckpts/ckpt_<max_steps-1>.pt)
  --dry-run                 Print commands without running
  -h, --help                Show this help message

Valid scenes: ${ALL_SELFCAP_SCENES[*]}
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --all)
            SCENES=("${ALL_SELFCAP_SCENES[@]}")
            shift
            ;;
        --gpu)
            GPU="$2"
            shift 2
            ;;
        --preset)
            PRESET="$2"
            shift 2
            ;;
        --max-steps)
            MAX_STEPS="$2"
            shift 2
            ;;
        --lambda-4d-reg)
            LAMBDA_4D_REG_OVERRIDE="$2"
            shift 2
            ;;
        --opacity-threshold)
            OPACITY_THRESHOLD="$2"
            shift 2
            ;;
        --result-suffix)
            RESULT_SUFFIX="$2"
            shift 2
            ;;
        --init-npz)
            INIT_NPZ_OVERRIDE="$2"
            shift 2
            ;;
        --export-only)
            EXPORT_ONLY=1
            shift
            ;;
        --ckpt-path)
            CKPT_PATH_OVERRIDE="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --)
            shift
            EXTRA_ARGS+=("$@")
            break
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        -*)
            echo "[Error] Unknown option: $1" >&2
            usage
            exit 1
            ;;
        *)
            SCENES+=("$1")
            shift
            ;;
    esac
done

if [[ ${#SCENES[@]} -eq 0 ]]; then
    echo "[Error] Specify at least one scene or pass --all." >&2
    usage
    exit 1
fi

PYTHON_BIN="$(resolve_python_bin)"
mkdir -p "${SELFCAP_TRAIN_OUT_DIR}"

export CUDA_VISIBLE_DEVICES="${GPU}"
export CUDA_HOME="${CUDA_HOME}"
export PATH="${CUDA_HOME}/bin:${PATH}"

for scene in "${SCENES[@]}"; do
    get_scene_config "${scene}"
    lambda_4d="${LAMBDA_4D_REG_OVERRIDE:-${SCENE_LAMBDA_4D_REG}}"
    data_dir="${SELFCAP_PROCESSED_DIR}/${scene}"
    init_npz="${INIT_NPZ_OVERRIDE:-${data_dir}/init_4d.npz}"
    result_dir="${SELFCAP_TRAIN_OUT_DIR}/${scene}${RESULT_SUFFIX}"

    if [[ "${DRY_RUN}" -eq 0 ]]; then
        if [[ ! -d "${data_dir}/sparse/0" || ! -f "${init_npz}" ]]; then
            echo "[Error] Prepared dataset not found at ${data_dir} (or init NPZ missing: ${init_npz})." >&2
            echo "        Run: ./scripts/02_prepare_selfcap.sh ${scene}" >&2
            exit 1
        fi
    fi

    # Build eval_steps cleanly every 10k up to MAX_STEPS
    eval_steps=()
    for ((s = 10000; s < MAX_STEPS; s += 10000)); do
        eval_steps+=("${s}")
    done
    eval_steps+=("${MAX_STEPS}")

    cmd=(
        "${PYTHON_BIN}" "${REPO_ROOT}/src/simple_trainer.py"
        "${PRESET}"
        --data-dir "${data_dir}"
        --init-npz-path "${init_npz}"
        --result-dir "${result_dir}"
        --start-frame 0
        --end-frame "${SCENE_N_FRAMES}"
        --test-cameras "${SCENE_TEST_CAM}"
        --lambda-4d-reg "${lambda_4d}"
        --max-steps "${MAX_STEPS}"
        --eval-steps "${eval_steps[@]}"
        --save-steps "${MAX_STEPS}"
        --export-ply
        --no-export-ply-compact
        --export-ply-format ply
        --export-ply-layout frames
        --export-ply-frame-step 1
        --export-ply-steps "${MAX_STEPS}"
        --export-ply-opacity-threshold "${OPACITY_THRESHOLD}"
    )

    if [[ "${EXPORT_ONLY}" -eq 1 ]]; then
        ckpt_step=$((MAX_STEPS - 1))
        ckpt_path="${CKPT_PATH_OVERRIDE:-${result_dir}/ckpts/ckpt_${ckpt_step}.pt}"
        cmd+=(--export-only --ckpt-path "${ckpt_path}")
    fi

    if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
        cmd+=("${EXTRA_ARGS[@]}")
    fi

    echo "======================================================================"
    echo "[Train] Scene: ${scene} | GPU: ${GPU} | Test cam: ${SCENE_TEST_CAM} | Steps: ${MAX_STEPS} | lambda_4d_reg: ${lambda_4d}"
    echo "  Data dir:   ${data_dir}"
    echo "  Result dir: ${result_dir}"
    echo "  PLY format: ${result_dir}/frames/<frame:04d>/point_cloud/iteration_${MAX_STEPS}/point_cloud.ply"
    echo "  Cmd:        CUDA_VISIBLE_DEVICES=${GPU} ${cmd[*]}"
    echo "======================================================================"

    if [[ "${DRY_RUN}" -eq 0 ]]; then
        "${cmd[@]}"
    fi
done
