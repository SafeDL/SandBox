#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
EXTERNAL_ROOT="${REPO_ROOT}/external"

SOURCE_LMX_ROOT="${MMRHP_SOURCE_LMX_ROOT:-$HOME/lmx}"
SOURCE_WORKSPACE_ROOT="${MMRHP_SOURCE_WORKSPACE_ROOT:-$HOME/Workspace}"
SOURCE_MMRHP_ROOT="${MMRHP_SOURCE_MMRHP_ROOT:-${SOURCE_LMX_ROOT}/MMRHP}"

mkdir -p "${EXTERNAL_ROOT}"

EXCLUDES=(
  --exclude='.git/'
  --exclude='__pycache__/'
  --exclude='*.pyc'
  --exclude='*.pyo'
  --exclude='*.log'
  --exclude='node_modules/'
  --exclude='venv*/'
  --exclude='.venv/'
  --exclude='logs/'
  --exclude='log/'
  --exclude='bags/'
  --exclude='bag/'
  --exclude='results/'
  --exclude='results_*/'
  --exclude='tracker_session_*/'
)

copy_dir() {
  local src="$1"
  local dst="$2"

  if [[ ! -e "${src}" ]]; then
    echo "[WARN] missing source: ${src}"
    return 0
  fi

  mkdir -p "$(dirname "${dst}")"

  if command -v rsync >/dev/null 2>&1; then
    rsync -a --delete "${EXCLUDES[@]}" "${src}/" "${dst}/"
  else
    rm -rf "${dst}"
    mkdir -p "${dst}"
    cp -a "${src}/." "${dst}/"
  fi

  echo "[OK] ${src} -> ${dst}"
}

copy_dir "${SOURCE_LMX_ROOT}/op_bridge" \
  "${EXTERNAL_ROOT}/op_bridge"
copy_dir "${SOURCE_LMX_ROOT}/packages/1_vive_tracker" \
  "${EXTERNAL_ROOT}/packages/1_vive_tracker"
copy_dir "${SOURCE_LMX_ROOT}/packages/7_autoware_comm" \
  "${EXTERNAL_ROOT}/packages/7_autoware_comm"
copy_dir "${SOURCE_LMX_ROOT}/source_code/tracker2carla" \
  "${EXTERNAL_ROOT}/source_code/tracker2carla"
copy_dir "${SOURCE_WORKSPACE_ROOT}/autoware/src/universe/autoware.universe/launch/tier4_localization_launch/launch/pose_twist_fusion_filter" \
  "${EXTERNAL_ROOT}/workspace_autoware/launch/tier4_localization_launch/launch/pose_twist_fusion_filter"

# GTS 标定结果目录保留在 experiment/_Sys 下，避免改动现有运行逻辑。
copy_dir "${SOURCE_MMRHP_ROOT}/experiment/_Sys/RANSAC_SVD_Deformation_results" \
  "${REPO_ROOT}/experiment/_Sys/RANSAC_SVD_Deformation_results"
copy_dir "${SOURCE_MMRHP_ROOT}/experiment/_Sys/RANSAC_SVD_Deformation_results_1208" \
  "${REPO_ROOT}/experiment/_Sys/RANSAC_SVD_Deformation_results_1208"
copy_dir "${SOURCE_MMRHP_ROOT}/experiment/_Sys/RANSAC_SVD_Deformation_results_260209" \
  "${REPO_ROOT}/experiment/_Sys/RANSAC_SVD_Deformation_results_260209"
copy_dir "${SOURCE_MMRHP_ROOT}/experiment/_Sys/RSR_results_1205" \
  "${REPO_ROOT}/experiment/_Sys/RSR_results_1205"

echo "External dependency sync complete: ${EXTERNAL_ROOT}"
