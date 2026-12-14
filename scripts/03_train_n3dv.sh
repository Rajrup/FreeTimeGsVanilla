#!/usr/bin/env bash
# Train FreeTimeGsVanilla on Neural 3D Video (N3DV) sequence(s) with the paper_n3dv
# recipe and export 300 uncompressed per-frame PLYs in QUEEN-compatible layout:
#
#   ${N3DV_TRAIN_OUT_DIR}/<scene>/
#     ├── cameras_normalized.json
#     ├── ckpts/ckpt_29999.pt
#     ├── stats/val_step29999.json
#     └── frames/<frame:04d>/point_cloud/iteration_<max_steps>/point_cloud.ply
#
# Usage:
#   ./scripts/03_train_n3dv.sh --gpu 0 flame_salmon_1
#   ./scripts/03_train_n3dv.sh --gpu 0 --all
#   ./scripts/03_train_n3dv.sh --gpu 0 --export-only flame_salmon_1

set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/n3dv_config.sh"

SCENES=()
GPU="${GPU:-0}"
PRESET="${PRESET:-paper_n3dv}"
MAX_STEPS=35000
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

Trains FreeTimeGsVanilla (${PRESET} preset) on prepared N3DV scenes from:
  ${N3DV_PROCESSED_DIR}/<scene>/
and writes checkpoints + 300 uncompressed per-frame PLYs to:
  ${N3DV_TRAIN_OUT_DIR}/<scene>/frames/<frame:04d>/point_cloud/iteration_<max_steps>/point_cloud.ply

Options:
  --all                     Train all 6 N3DV scenes (${ALL_N3DV_SCENES[*]})
  --gpu ID                  CUDA_VISIBLE_DEVICES id (default: ${GPU})
  --preset NAME             Trainer preset name (default: ${PRESET})
  --max-steps N             Training iterations (default: ${MAX_STEPS})
  --lambda-4d-reg VAL       Override 4D temporal regularization weight (default: 1e-2)
  --opacity-threshold VAL   Per-frame PLY visibility cutoff (default: ${OPACITY_THRESHOLD})
  --result-suffix STR       Optional suffix appended to output dir (<scene><STR>)
  --init-npz PATH           Explicit init NPZ path (default: <data_dir>/init_4d.npz)
  --export-only             Skip training; export PLYs + cameras from checkpoint
  --ckpt-path PATH          Checkpoint path for --export-only
  --dry-run                 Print commands without running
  -h, --help                Show this help message

Valid scenes: ${ALL_N3DV_SCENES[*]}
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --all)
            SCENES=("${ALL_N3DV_SCENES[@]}")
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
mkdir -p "${N3DV_TRAIN_OUT_DIR}"

export CUDA_VISIBLE_DEVICES="${GPU}"
export CUDA_HOME="${CUDA_HOME}"
export PATH="${CUDA_HOME}/bin:${PATH}"

for scene in "${SCENES[@]}"; do
    get_n3dv_scene_config "${scene}"
    lambda_4d="${LAMBDA_4D_REG_OVERRIDE:-${SCENE_LAMBDA_4D_REG}}"
    data_dir="${N3DV_PROCESSED_DIR}/${scene}"
    init_npz="${INIT_NPZ_OVERRIDE:-${data_dir}/init_4d.npz}"
    result_dir="${N3DV_TRAIN_OUT_DIR}/${scene}${RESULT_SUFFIX}"

    if [[ "${DRY_RUN}" -eq 0 ]]; then
        if [[ ! -d "${data_dir}/sparse/0" || ! -f "${init_npz}" ]]; then
            echo "[Error] Prepared dataset not found at ${data_dir} (or init NPZ missing: ${init_npz})." >&2
            echo "        Run: ./scripts/02_prepare_n3dv.sh --gpu ${GPU} ${scene}" >&2
            exit 1
        fi
    fi

    eval_steps=()
    for ((s = 15000; s < MAX_STEPS; s += 15000)); do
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
    echo "[Train N3DV] Scene: ${scene} | GPU: ${GPU} | Test cam: ${SCENE_TEST_CAM} | Frames: ${SCENE_N_FRAMES} | Steps: ${MAX_STEPS}"
    echo "  Data dir:   ${data_dir}"
    echo "  Result dir: ${result_dir}"
    echo "  PLY format: ${result_dir}/frames/<frame:04d>/point_cloud/iteration_${MAX_STEPS}/point_cloud.ply"
    echo "  Cmd:        CUDA_VISIBLE_DEVICES=${GPU} ${cmd[*]}"
    echo "======================================================================"

    if [[ "${DRY_RUN}" -eq 0 ]]; then
        "${cmd[@]}"
    fi
done
