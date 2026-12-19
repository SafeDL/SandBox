#!/bin/bash

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 在脚本开始时，确保日志目录存在（固定到脚本目录，避免受当前cwd影响）
mkdir -p "${SCRIPT_DIR}/logs"

ts=$(date +%Y-%m-%d_%H-%M-%S)
log_file="${SCRIPT_DIR}/logs/log_pub_coor_${ts}.log"
exec > >(tee -a "$log_file") 2>&1

main_pid=""

# 定义清理函数，在脚本退出时终止 Python 及其子进程(进程组)
cleanup() {
    local status=$?
    trap - SIGINT SIGTERM EXIT

    echo "[run_pub_coor.sh] Terminating process group..."
    if [[ -n "${main_pid}" ]]; then
        kill -TERM -- "-${main_pid}" 2>/dev/null || true
        for _ in {1..50}; do
            sleep 0.1
            if ! kill -0 "${main_pid}" 2>/dev/null; then
                break
            fi
        done
        kill -KILL -- "-${main_pid}" 2>/dev/null || true
    fi
    echo "[run_pub_coor.sh] Cleanup complete."
    exit "$status"
}

# 捕获 SIGINT (Ctrl+C) / SIGTERM / 退出并调用 cleanup 函数
trap cleanup SIGINT SIGTERM EXIT

#############################
# Launch the Carla Ego-Vehicle
#############################

export SIMULATOR_LOCAL_HOST="localhost"
export SIMULATOR_PORT="2000"
export TRAFFIC_MANAGER_PORT="8000"

REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export MMRHP_ROOT="${REPO_ROOT}"
export MMRHP_PYTHON="${MMRHP_PYTHON:-$(command -v python3 2>/dev/null || printf '%s\n' /usr/bin/python3)}"

# 统一加载系统配置（含 CycloneDDS/RMW/ROS_DOMAIN_ID 等）
source "${SCRIPT_DIR}/initial_config.bash"

# 本脚本特定覆盖项
export TEAM_AGENT="${TEAM_AGENT:-${MMRHP_ROOT}/experiment/_Sys/car/test_ego_vehicle_initializer2.py}"
export AGENT_FRAME_RATE="30"
export AGENT_ROLE_NAME="pygame_adtruck" #############################################pygame-adtruck
export AGENT_MODEL_TYPE="vehicle.dodge.charger_police"



"${MMRHP_PYTHON:-python3}" "${MMRHP_ROOT}/experiment/_Sys/coordinate_publisher_with_rbf.py"
