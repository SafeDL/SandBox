#!/bin/bash

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 在脚本开始时，确保日志目录存在（默认固定到脚本目录）。
launch_log_dir="${MMRHP_V2R_LAUNCH_LOG_DIR:-${SCRIPT_DIR}/logs}"
mkdir -p "${launch_log_dir}"

ts=$(date +%Y-%m-%d_%H-%M-%S)
log_file="${launch_log_dir}/log_v2r_${ts}.log"
exec > >(tee -a "$log_file") 2>&1

main_pid=""

# Default to the migrated CAMEL V2 adapter. Use either
#   MMRHP_V2R_BACKEND=legacy ./experiment/_Sys/run_v2r.sh
# or
#   ./experiment/_Sys/run_v2r.sh legacy
# to run the previous vehicle protocol during rollback.
v2r_backend="${1:-${MMRHP_V2R_BACKEND:-camel_v2}}"

# 定义清理函数，在脚本退出时终止 Python 及其子进程(进程组)
cleanup() {
    local status=$?
    trap - SIGINT SIGTERM EXIT

    echo "[run_v2r.sh] Requesting graceful ROS 2 shutdown..."
    if [[ -n "${main_pid}" ]]; then
        # SIGINT lets rclpy run the node's finally block and transmit the
        # shutdown-neutral burst before the serial device is closed.
        kill -INT -- "-${main_pid}" 2>/dev/null || true
        for _ in {1..50}; do
            sleep 0.1
            # main_pid 是 setsid 后的新进程组 leader，kill -0 用于探测其存活
            if ! kill -0 "${main_pid}" 2>/dev/null; then
                break
            fi
        done
        kill -TERM -- "-${main_pid}" 2>/dev/null || true
        for _ in {1..20}; do
            sleep 0.1
            if ! kill -0 "${main_pid}" 2>/dev/null; then
                break
            fi
        done
        kill -KILL -- "-${main_pid}" 2>/dev/null || true
    fi
    echo "[run_v2r.sh] Cleanup complete."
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

# 统一加载系统配置（含 CycloneDDS/RMW/ROS_DOMAIN_ID 等）
source "${SCRIPT_DIR}/initial_config.bash"

# 本脚本特定覆盖项
export TEAM_AGENT="${TEAM_AGENT:-${MMRHP_ROOT}/experiment/_Sys/car/test_ego_vehicle_initializer2.py}"
export AGENT_FRAME_RATE="30"
export AGENT_ROLE_NAME="pygame_adtruck" #############################################pygame-adtruck
export AGENT_MODEL_TYPE="vehicle.dodge.charger_police"

case "${v2r_backend}" in
    camel_v2)
        v2r_entry="${MMRHP_ROOT}/experiment/_Sys/car/v2r/pc/camel_v2_control_publisher.py"
        ;;
    legacy)
        v2r_entry="${MMRHP_ROOT}/experiment/_Sys/car/v2r/pc/keyboard_auto_Timing.py"
        ;;
    *)
        echo "[run_v2r.sh] Unknown backend: ${v2r_backend}" >&2
        echo "Usage: $0 [camel_v2|legacy]" >&2
        exit 2
        ;;
esac

echo "[run_v2r.sh] Starting backend=${v2r_backend}: ${v2r_entry}"
setsid "${MMRHP_PYTHON:-python3}" "${v2r_entry}" &
main_pid=$!
wait "${main_pid}"
