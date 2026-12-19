#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MMRHP_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export MMRHP_ROOT
export OP_AGENT_ROOT="${OP_AGENT_ROOT:-${SCRIPT_DIR}}"

START_SCRIPT="${MMRHP_ROOT}/external/packages/7_autoware_comm/bash/start_ros2.sh"
if [ ! -f "$START_SCRIPT" ]; then
    echo "[op_agent/start_ros2.sh] ERROR: missing repository script: $START_SCRIPT" >&2
    exit 1
fi

exec bash "$START_SCRIPT" "$@"
