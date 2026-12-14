#!/usr/bin/env bash
# Extract SelfCap .tar.gz archives from $SELFCAP_TAR_DIR into $SELFCAP_RAW_DIR.
#
# Usage:
#   ./scripts/01_extract_selfcap.sh                     # Paper archives (corgi, hair+calib, bike)
#   ./scripts/01_extract_selfcap.sh --all               # All archives in tar/
#   ./scripts/01_extract_selfcap.sh corgi1              # Archive(s) needed for scene 'corgi1'
#   ./scripts/01_extract_selfcap.sh corgi-release       # Specific archive by name
#   ./scripts/01_extract_selfcap.sh --force corgi1      # Re-extract even if already extracted

set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/selfcap_config.sh"

FORCE=0
DRY_RUN=0
TARGETS=()

usage() {
    cat <<EOF
Usage: $0 [OPTIONS] [ARCHIVE_OR_SCENE ...]

Extracts SelfCap archives from:
  ${SELFCAP_TAR_DIR}
into:
  ${SELFCAP_RAW_DIR}

Options:
  --paper       Extract the 3 releases (+ hair-calib) used in CVPR 2025 FreeTimeGS (default if no args)
  --all         Extract all SelfCap archives in tar/
  --force       Re-extract even if target directory already exists
  --dry-run     Print actions without extracting
  -h, --help    Show this help message

Arguments may be archive names (e.g. corgi-release, hair-release, bike-release)
or sequence names (e.g. corgi1, corgi2, dance1, dance2, bike1, bike2).
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --paper)
            TARGETS+=("${PAPER_ARCHIVES[@]}")
            shift
            ;;
        --all)
            TARGETS+=("${ALL_ARCHIVES[@]}")
            shift
            ;;
        --force)
            FORCE=1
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
        corgi1|corgi2)
            TARGETS+=(corgi-release)
            shift
            ;;
        dance1|dance2)
            TARGETS+=(hair-release hair-calib)
            shift
            ;;
        bike1|bike2)
            TARGETS+=(bike-release)
            shift
            ;;
        *)
            TARGETS+=("${1%.tar.gz}")
            shift
            ;;
    esac
done

if [[ ${#TARGETS[@]} -eq 0 ]]; then
    TARGETS=("${PAPER_ARCHIVES[@]}")
fi

# Deduplicate while preserving order
UNIQUE_TARGETS=()
declare -A SEEN=()
for item in "${TARGETS[@]}"; do
    if [[ -z "${SEEN[$item]:-}" ]]; then
        SEEN["$item"]=1
        UNIQUE_TARGETS+=("$item")
    fi
done

mkdir -p "${SELFCAP_RAW_DIR}"

validate_extracted_dir() {
    local name="$1"
    local out_dir="${SELFCAP_RAW_DIR}/${name}"
    if [[ ! -d "${out_dir}" ]]; then
        return 1
    fi
    if [[ "${name}" == *-calib ]]; then
        [[ -f "${out_dir}/optimized/intri.yml" && -f "${out_dir}/optimized/extri.yml" ]]
        return $?
    fi
    # Release archive must have videos/ and pcds/
    local n_vids
    n_vids="$(find "${out_dir}/videos" -maxdepth 1 -name '*.mp4' 2>/dev/null | wc -l)"
    [[ "${n_vids}" -gt 0 && -d "${out_dir}/pcds" ]]
}

extract_one() {
    local name="$1"
    local archive="${SELFCAP_TAR_DIR}/${name}.tar.gz"
    local out_dir="${SELFCAP_RAW_DIR}/${name}"

    if [[ ! -f "${archive}" ]]; then
        echo "[Error] Archive not found: ${archive}" >&2
        return 1
    fi

    if [[ "${FORCE}" -eq 0 ]] && validate_extracted_dir "${name}"; then
        echo "[Skip] ${name} already extracted at ${out_dir}"
        return 0
    fi

    echo "[Extract] ${archive} -> ${SELFCAP_RAW_DIR}/"
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        echo "  (dry-run) tar -xzf \"${archive}\" -C \"${SELFCAP_RAW_DIR}\""
        return 0
    fi

    # Note: upstream corgi-release.tar.gz emits a trailing gzip CRC error after all
    # payload files extract cleanly. Capture tar's exit code and validate contents.
    local rc=0
    tar -xzf "${archive}" -C "${SELFCAP_RAW_DIR}" || rc=$?
    if [[ "${rc}" -ne 0 ]]; then
        if validate_extracted_dir "${name}"; then
            echo "[Warn] tar exited with code ${rc} on ${name}.tar.gz, but extracted payload passed validation (${out_dir})."
        else
            echo "[Error] Extraction failed (exit ${rc}) and payload is incomplete: ${out_dir}" >&2
            return "${rc}"
        fi
    fi
    echo "[OK] Extracted ${out_dir}"
}

sync_calib_into_release() {
    local prefix="$1"
    local calib_opt="${SELFCAP_RAW_DIR}/${prefix}-calib/optimized"
    local rel_dir="${SELFCAP_RAW_DIR}/${prefix}-release"
    local rel_opt="${rel_dir}/optimized"

    if [[ -d "${calib_opt}" && -d "${rel_dir}" && ! -f "${rel_opt}/intri.yml" ]]; then
        echo "[Calib] Copying ${calib_opt} -> ${rel_opt}"
        if [[ "${DRY_RUN}" -eq 0 ]]; then
            mkdir -p "${rel_opt}"
            cp -n "${calib_opt}/"* "${rel_opt}/"
        fi
    fi
}

echo "======================================================================"
echo "SelfCap Extraction"
echo "  Source tars: ${SELFCAP_TAR_DIR}"
echo "  Destination: ${SELFCAP_RAW_DIR}"
echo "  Targets:     ${UNIQUE_TARGETS[*]}"
echo "======================================================================"

for target in "${UNIQUE_TARGETS[@]}"; do
    extract_one "${target}"
done

# Ensure calibration overlays (hair-calib, yoga-calib) are available inside their release dirs
sync_calib_into_release "hair"
sync_calib_into_release "yoga"

echo "[Done] SelfCap extraction complete."
