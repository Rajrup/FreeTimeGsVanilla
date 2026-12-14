#!/usr/bin/env bash
# Shared paths and official FreeTimeGS (CVPR 2025) Neural 3D Video (N3DV) sequence metadata.
# Sourced by scripts/02_prepare_n3dv.sh and scripts/03_train_n3dv.sh.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# ---- Storage layout (override via environment variables if needed) ----
# N3DV_SOURCE_DIR is strictly READ-ONLY; images are symlinked from here.
N3DV_SOURCE_DIR="${N3DV_SOURCE_DIR:-/synology/rajrup/Queen/Neural_3D_Video}"
N3DV_PROCESSED_DIR="${N3DV_PROCESSED_DIR:-/synology/rajrup/FreeTimeGsVanilla/Neural3DVideo_processed}"
N3DV_TRAIN_OUT_DIR="${N3DV_TRAIN_OUT_DIR:-/synology/rajrup/FreeTimeGsVanilla/train_output/Neural3DVideo}"

# ---- Runtime defaults ----
CONDA_ENV_NAME="${CONDA_ENV_NAME:-freetimegs}"
CUDA_HOME="${CUDA_HOME:-/home/rajrup/cuda-12.6}"
COLMAP_BIN="${COLMAP_BIN:-/home/rajrup/tools/colmap_install/bin/colmap}"

# All 6 official Neural 3D Video (DyNeRF) benchmark sequences
ALL_N3DV_SCENES=(coffee_martini cook_spinach cut_roasted_beef flame_salmon_1 flame_steak sear_steak)

resolve_python_bin() {
    if [[ -n "${PYTHON_BIN:-}" ]]; then
        echo "${PYTHON_BIN}"
        return 0
    fi
    if [[ "${CONDA_DEFAULT_ENV:-}" == "${CONDA_ENV_NAME}" ]]; then
        command -v python
        return 0
    fi
    if command -v conda >/dev/null 2>&1; then
        local conda_base
        conda_base="$(conda info --base 2>/dev/null || true)"
        if [[ -n "${conda_base}" && -x "${conda_base}/envs/${CONDA_ENV_NAME}/bin/python" ]]; then
            echo "${conda_base}/envs/${CONDA_ENV_NAME}/bin/python"
            return 0
        fi
    fi
    command -v python3 || command -v python
}

# Look up per-sequence parameters for Neural 3D Video (300 frames, 1352x1014, cam00 test).
# Sets: SCENE_TEST_CAM, SCENE_N_FRAMES, SCENE_KEYFRAME_STEP, SCENE_LAMBDA_4D_REG
get_n3dv_scene_config() {
    local scene="$1"
    SCENE_TEST_CAM="cam00"
    SCENE_N_FRAMES=300
    SCENE_KEYFRAME_STEP=10
    SCENE_LAMBDA_4D_REG="1e-2"

    case "${scene}" in
        coffee_martini|cook_spinach|cut_roasted_beef|flame_salmon_1|flame_steak|sear_steak)
            ;;
        *)
            echo "[Error] Unknown N3DV sequence '${scene}'. Valid: ${ALL_N3DV_SCENES[*]}" >&2
            return 1
            ;;
    esac
}
