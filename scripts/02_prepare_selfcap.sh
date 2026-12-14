#!/usr/bin/env bash
# Prepare SelfCap sequence(s) into FreeTimeGsVanilla format (undistorted PNGs,
# PINHOLE COLMAP sparse/0/, and 4D initialization init_4d.npz).
#
# Output directory:
#   ${SELFCAP_PROCESSED_DIR}/<scene>/
#     ├── images/<cam>/000000.png ...
#     ├── sparse/0/{cameras,images,points3D}.bin
#     ├── init_4d.npz
#     └── selfcap_meta.json
#
# Usage:
#   ./scripts/02_prepare_selfcap.sh corgi1
#   ./scripts/02_prepare_selfcap.sh corgi1 corgi2
#   ./scripts/02_prepare_selfcap.sh --all
#   ./scripts/02_prepare_selfcap.sh --pcd-step 3 --workers 8 dance1

set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/selfcap_config.sh"

SCENES=()
GPU="${GPU:-0}"
INIT_MODE="roma"
PCD_STEP_OVERRIDE=""
MAX_DYNAMIC_PTS_OVERRIDE=""
ROMA_MODEL_DIR=""
ROMA_VELOCITY_MODE="keyframes"
OUTPUT_NPZ_OVERRIDE=""
WORKERS=8
OVERWRITE=0
SKIP_IMAGES=0
DRY_RUN=0

usage() {
    cat <<EOF
Usage: $0 [OPTIONS] [SCENE ...]

Prepares extracted SelfCap scenes from:
  ${SELFCAP_RAW_DIR}/<release>/
into:
  ${SELFCAP_PROCESSED_DIR}/<scene>/

Options:
  --all                Prepare all 6 official SelfCap scenes (${ALL_SELFCAP_SCENES[*]})
  --gpu ID             CUDA_VISIBLE_DEVICES for roma mode (default: ${GPU})
  --init-mode MODE     roma (default), dense_plus_dynamic, or all_pcds
  --pcd-step N         Override keyframe/PCD stride (default: 3 for roma/corgi*, 6 for dance*/bike*)
  --max-dynamic-pts N  Cap total dynamic points sampled across keyframes (default: 0 = unlimited / 250k for roma)
  --roma-model-dir P   Pretrained RoMa weights dir (default: ${REPO_ROOT}/model)
  --roma-velocity-mode M  keyframes (default) or consecutive velocity pairing in roma mode
  --output-npz PATH    Explicit init NPZ output path (single scene; leaves COLMAP/meta untouched if present)
  --workers N          Parallel camera workers for ffmpeg + undistortion (default: 8)
  --overwrite          Overwrite already-extracted images
  --skip-images        Only rebuild COLMAP sparse/0/ and init_4d.npz
  --dry-run            Print commands without running
  -h, --help           Show this help message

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
        --init-mode)
            INIT_MODE="$2"
            shift 2
            ;;
        --pcd-step)
            PCD_STEP_OVERRIDE="$2"
            shift 2
            ;;
        --max-dynamic-pts)
            MAX_DYNAMIC_PTS_OVERRIDE="$2"
            shift 2
            ;;
        --roma-model-dir)
            ROMA_MODEL_DIR="$2"
            shift 2
            ;;
        --roma-velocity-mode)
            ROMA_VELOCITY_MODE="$2"
            shift 2
            ;;
        --output-npz)
            OUTPUT_NPZ_OVERRIDE="$2"
            shift 2
            ;;
        --workers)
            WORKERS="$2"
            shift 2
            ;;
        --overwrite)
            OVERWRITE=1
            shift
            ;;
        --skip-images)
            SKIP_IMAGES=1
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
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
mkdir -p "${SELFCAP_PROCESSED_DIR}"

for scene in "${SCENES[@]}"; do
    get_scene_config "${scene}"
    if [[ -n "${PCD_STEP_OVERRIDE}" ]]; then
        pcd_step="${PCD_STEP_OVERRIDE}"
    elif [[ "${INIT_MODE}" == "roma" ]]; then
        pcd_step=3
    else
        pcd_step="${SCENE_PCD_STEP}"
    fi
    max_dyn="${MAX_DYNAMIC_PTS_OVERRIDE:-${SCENE_MAX_DYNAMIC_PTS}}"
    out_dir="${SELFCAP_PROCESSED_DIR}/${scene}"

    cmd=(
        "${PYTHON_BIN}" "${REPO_ROOT}/src/prepare_selfcap.py"
        --preset "${scene}"
        --selfcap-root "${SELFCAP_RAW_DIR}"
        --output-dir "${out_dir}"
        --init-mode "${INIT_MODE}"
        --pcd-step "${pcd_step}"
        --max-dynamic-pts "${max_dyn}"
        --workers "${WORKERS}"
    )
    [[ -n "${ROMA_MODEL_DIR}" ]] && cmd+=(--roma-model-dir "${ROMA_MODEL_DIR}")
    cmd+=(--roma-velocity-mode "${ROMA_VELOCITY_MODE}")
    [[ -n "${OUTPUT_NPZ_OVERRIDE}" ]] && cmd+=(--output-npz "${OUTPUT_NPZ_OVERRIDE}")
    [[ "${OVERWRITE}" -eq 1 ]] && cmd+=(--overwrite)
    [[ "${SKIP_IMAGES}" -eq 1 ]] && cmd+=(--skip-images)

    echo "======================================================================"
    echo "[Prepare] Scene: ${scene} (${SCENE_RELEASE}, mode=${INIT_MODE}, pcd_step=${pcd_step}, frames [${SCENE_SRC_START}, ${SCENE_SRC_END}), downsample=${SCENE_DOWNSAMPLE}, test=${SCENE_TEST_CAM})"
    echo "  Output: ${out_dir}"
    if [[ "${INIT_MODE}" == "roma" ]]; then
        echo "  Cmd:    CUDA_VISIBLE_DEVICES=${GPU} ${cmd[*]}"
    else
        echo "  Cmd:    ${cmd[*]}"
    fi
    echo "======================================================================"

    if [[ "${DRY_RUN}" -eq 0 ]]; then
        if [[ "${INIT_MODE}" == "roma" ]]; then
            CUDA_VISIBLE_DEVICES="${GPU}" "${cmd[@]}"
        else
            "${cmd[@]}"
        fi
    fi
done
