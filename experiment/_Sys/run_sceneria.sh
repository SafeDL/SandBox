#!/bin/bash

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 与 run_pub_coor.sh 保持一致：统一加载系统配置（含 CycloneDDS/RMW/ROS_DOMAIN_ID 等）
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/initial_config.bash"

EN_LAUNCHER="${SCRIPT_DIR}/../_integrated_scenario_test/scripts/enhanced_integrated_scenario_launcher.sh"
if [ ! -f "$EN_LAUNCHER" ]; then
  echo "[run_en.sh] ERROR: not found: $EN_LAUNCHER" >&2
  exit 1
fi

exec bash "$EN_LAUNCHER" "$@"
