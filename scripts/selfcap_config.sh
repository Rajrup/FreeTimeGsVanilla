#!/usr/bin/env bash
# Shared paths and official FreeTimeGS (CVPR 2025) SelfCap sequence metadata.
# Sourced by scripts/01_extract_selfcap.sh, 02_prepare_selfcap.sh, 03_train_selfcap.sh.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# ---- Storage layout (override via environment variables if needed) ----
SELFCAP_TAR_DIR="${SELFCAP_TAR_DIR:-/synology/rajrup/Datasets/SelfCap-Dataset/tar}"
SELFCAP_RAW_DIR="${SELFCAP_RAW_DIR:-/synology/rajrup/Datasets/SelfCap-Dataset}"
SELFCAP_PROCESSED_DIR="${SELFCAP_PROCESSED_DIR:-/synology/rajrup/FreeTimeGsVanilla/SelfCap_Dataset_processed}"
SELFCAP_TRAIN_OUT_DIR="${SELFCAP_TRAIN_OUT_DIR:-/synology/rajrup/FreeTimeGsVanilla/train_output/SelfCap}"

# ---- Runtime defaults ----
CONDA_ENV_NAME="${CONDA_ENV_NAME:-freetimegs}"
CUDA_HOME="${CUDA_HOME:-/home/rajrup/cuda-12.6}"

# Official CVPR 2025 FreeTimeGS SelfCap sequences (all 6 released on Hugging Face)
ALL_SELFCAP_SCENES=(corgi1 corgi2 dance1 dance2 bike1 bike2)

# Archives needed for the 6 official paper sequences vs. full HF release
PAPER_ARCHIVES=(corgi-release hair-release hair-calib bike-release)
ALL_ARCHIVES=(bar-release bike-release corgi-release dance-release hair-release hair-calib yoga-release yoga-calib)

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

# Look up per-sequence parameters from the official FreeTimeGS CVPR 2025 protocol.
# Sets: SCENE_RELEASE, SCENE_TEST_CAM, SCENE_SRC_START, SCENE_SRC_END,
#       SCENE_N_FRAMES, SCENE_DOWNSAMPLE, SCENE_PCD_STEP, SCENE_LAMBDA_4D_REG
get_scene_config() {
    local scene="$1"
    SCENE_N_FRAMES=60
    SCENE_PCD_STEP=3
    SCENE_MAX_DYNAMIC_PTS=0
    SCENE_LAMBDA_4D_REG="1e-2"

    case "${scene}" in
        corgi1)
            SCENE_RELEASE="corgi-release"
            SCENE_TEST_CAM="0007"
            SCENE_SRC_START=200
            SCENE_SRC_END=260
            SCENE_DOWNSAMPLE="0.5"
            ;;
        corgi2)
            SCENE_RELEASE="corgi-release"
            SCENE_TEST_CAM="0007"
            SCENE_SRC_START=2950
            SCENE_SRC_END=3010
            SCENE_DOWNSAMPLE="0.5"
            ;;
        dance1)
            SCENE_RELEASE="hair-release"
            SCENE_TEST_CAM="0015"
            SCENE_SRC_START=4120
            SCENE_SRC_END=4180
            SCENE_DOWNSAMPLE="0.5"
            SCENE_PCD_STEP=6
            ;;
        dance2)
            SCENE_RELEASE="hair-release"
            SCENE_TEST_CAM="0015"
            SCENE_SRC_START=5530
            SCENE_SRC_END=5590
            SCENE_DOWNSAMPLE="0.5"
            SCENE_PCD_STEP=6
            ;;
        bike1)
            SCENE_RELEASE="bike-release"
            SCENE_TEST_CAM="0009"
            SCENE_SRC_START=8900
            SCENE_SRC_END=8960
            SCENE_DOWNSAMPLE="1.0"
            SCENE_PCD_STEP=6
            ;;
        bike2)
            SCENE_RELEASE="bike-release"
            SCENE_TEST_CAM="0009"
            SCENE_SRC_START=30020
            SCENE_SRC_END=30080
            SCENE_DOWNSAMPLE="1.0"
            SCENE_PCD_STEP=6
            ;;
        *)
            echo "[Error] Unknown SelfCap sequence '${scene}'. Valid: ${ALL_SELFCAP_SCENES[*]}" >&2
            return 1
            ;;
    esac
}
