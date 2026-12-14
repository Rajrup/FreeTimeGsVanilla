#!/usr/bin/env bash
# Prepare Neural 3D Video (N3DV) scenes for FreeTimeGsVanilla without mutating
# the read-only QUEEN dataset directory:
#
#   ${N3DV_PROCESSED_DIR}/<scene>/
#     ├── images/<cam> -> ${N3DV_SOURCE_DIR}/<scene>/<cam>/images  (read-only symlinks)
#     ├── sparse/0/{cameras,images,points3D}.bin                   (remapped PINHOLE)
#     ├── init_4d.npz                                              (static + 4D keyframe init)
#     └── n3dv_meta.json
#
# Usage:
#   ./scripts/02_prepare_n3dv.sh --gpu 0 flame_salmon_1
#   ./scripts/02_prepare_n3dv.sh --gpu 0 --all

set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/n3dv_config.sh"

SCENES=()
GPU="${GPU:-0}"
KEYFRAME_STEP_OVERRIDE=""
INIT_MODE="roma"
MAX_FEATURES=16384
MAX_STATIC_PTS=150000
MAX_DYNAMIC_PTS=0
ROMA_MODEL_DIR=""
ROMA_VELOCITY_MODE="keyframes"
ROMA_FAR_BG_PTS=40000
OUTPUT_NPZ_OVERRIDE=""
CPU_MODE=0
OVERWRITE=0
DRY_RUN=0

usage() {
    cat <<EOF
Usage: $0 [OPTIONS] [SCENE ...]

Prepares Neural 3D Video scenes from read-only source:
  ${N3DV_SOURCE_DIR}/<scene>/
into:
  ${N3DV_PROCESSED_DIR}/<scene>/

Options:
  --all                   Prepare all 6 N3DV scenes (${ALL_N3DV_SCENES[*]})
  --gpu ID                CUDA_VISIBLE_DEVICES for COLMAP/RoMa GPU work (default: ${GPU})
  --keyframe-step N       Keyframe stride (default: 5 in roma mode, 10 in colmap_keyframes)
  --init-mode MODE        roma (default), colmap_keyframes, or sparse_only
  --max-features N        COLMAP SIFT max features per view (default: ${MAX_FEATURES})
  --max-static-pts N      Cap on static init points in roma mode (default: ${MAX_STATIC_PTS})
  --max-dynamic-pts N     Optional cap on dynamic init points (0 = 240k in roma, unlimited for SIFT)
  --roma-model-dir PATH   Pretrained RoMa weights dir (default: ${REPO_ROOT}/model)
  --roma-velocity-mode M  keyframes (default) or consecutive velocity pairing in roma mode
  --roma-far-bg-pts N     Far-field outdoor dome points in roma mode (default: ${ROMA_FAR_BG_PTS})
  --output-npz PATH       Override init NPZ output path (single-scene use; preserves sparse/0 if present)
  --cpu                   Disable GPU SIFT in COLMAP
  --overwrite             Overwrite existing symlinks/outputs
  --dry-run               Print commands without executing
  -h, --help              Show this help message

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
        --keyframe-step)
            KEYFRAME_STEP_OVERRIDE="$2"
            shift 2
            ;;
        --init-mode)
            INIT_MODE="$2"
            shift 2
            ;;
        --max-features)
            MAX_FEATURES="$2"
            shift 2
            ;;
        --max-static-pts)
            MAX_STATIC_PTS="$2"
            shift 2
            ;;
        --max-dynamic-pts)
            MAX_DYNAMIC_PTS="$2"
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
        --roma-far-bg-pts)
            ROMA_FAR_BG_PTS="$2"
            shift 2
            ;;
        --output-npz)
            OUTPUT_NPZ_OVERRIDE="$2"
            shift 2
            ;;
        --cpu)
            CPU_MODE=1
            shift
            ;;
        --overwrite)
            OVERWRITE=1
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
mkdir -p "${N3DV_PROCESSED_DIR}"

export CUDA_VISIBLE_DEVICES="${GPU}"
export QT_QPA_PLATFORM="offscreen"

for scene in "${SCENES[@]}"; do
    get_n3dv_scene_config "${scene}"
    if [[ -n "${KEYFRAME_STEP_OVERRIDE}" ]]; then
        kf_step="${KEYFRAME_STEP_OVERRIDE}"
    elif [[ "${INIT_MODE}" == "roma" ]]; then
        kf_step=5
    else
        kf_step="${SCENE_KEYFRAME_STEP}"
    fi
    out_dir="${N3DV_PROCESSED_DIR}/${scene}"

    cmd=(
        "${PYTHON_BIN}" "${REPO_ROOT}/src/prepare_n3dv.py"
        --scene "${scene}"
        --source-root "${N3DV_SOURCE_DIR}"
        --output-dir "${out_dir}"
        --test-cam "${SCENE_TEST_CAM}"
        --n-frames "${SCENE_N_FRAMES}"
        --init-mode "${INIT_MODE}"
        --keyframe-step "${kf_step}"
        --max-num-features "${MAX_FEATURES}"
        --max-static-pts "${MAX_STATIC_PTS}"
        --max-dynamic-pts "${MAX_DYNAMIC_PTS}"
        --roma-velocity-mode "${ROMA_VELOCITY_MODE}"
        --roma-far-bg-pts "${ROMA_FAR_BG_PTS}"
        --colmap-bin "${COLMAP_BIN}"
        --gpu-index 0
    )

    if [[ -n "${ROMA_MODEL_DIR}" ]]; then
        cmd+=(--roma-model-dir "${ROMA_MODEL_DIR}")
    fi

    if [[ -n "${OUTPUT_NPZ_OVERRIDE}" ]]; then
        cmd+=(--output-npz "${OUTPUT_NPZ_OVERRIDE}")
    fi
    if [[ "${CPU_MODE}" -eq 1 ]]; then
        cmd+=(--cpu)
    fi
    if [[ "${OVERWRITE}" -eq 1 ]]; then
        cmd+=(--overwrite)
    fi

    echo "======================================================================"
    echo "[Prepare N3DV] Scene: ${scene} | GPU: ${GPU} | Mode: ${INIT_MODE} | keyframe_step: ${kf_step}"
    echo "  Source (RO): ${N3DV_SOURCE_DIR}/${scene}"
    echo "  Output:      ${out_dir}"
    echo "  Cmd:         CUDA_VISIBLE_DEVICES=${GPU} ${cmd[*]}"
    echo "======================================================================"

    if [[ "${DRY_RUN}" -eq 0 ]]; then
        "${cmd[@]}"
    fi
done
