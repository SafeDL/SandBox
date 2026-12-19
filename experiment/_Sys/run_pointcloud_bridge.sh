#!/bin/bash

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 日志目录固定到脚本目录，避免受当前 cwd 影响
mkdir -p "${SCRIPT_DIR}/logs"

ts=$(date +%Y-%m-%d_%H-%M-%S)
log_file="${SCRIPT_DIR}/logs/log_pointcloud_bridge_${ts}.log"
echo "[run_pointcloud_bridge.sh] Logging to ${log_file}"
exec >> "$log_file" 2>&1

main_pid=""

# 退出时终止 Python 及其子进程(进程组)
cleanup() {
    local status=$?
    trap - SIGINT SIGTERM EXIT
    echo "[run_pointcloud_bridge.sh] Terminating process group..."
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
    echo "[run_pointcloud_bridge.sh] Cleanup complete."
    exit "$status"
}

trap cleanup SIGINT SIGTERM EXIT

REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export MMRHP_ROOT="${REPO_ROOT}"

# 统一加载系统配置（含 CycloneDDS/RMW/ROS_DOMAIN_ID 等）
source "${SCRIPT_DIR}/initial_config.bash"

# 启动 CARLA PointXYZI -> Autoware PointXYZIRCAEDT 桥接节点
# 注意：本节点取代 external/op_agent/.../carla_simulator_fsm_lab.launch.xml 里的
#       carla_pointcloud_node（C++），需把那一行注释掉，避免两个发布者抢同一话题。
exec "${MMRHP_PYTHON:-python3}" \
    "${MMRHP_ROOT}/experiment/_Sys/tools/pointcloud_xyzircaedt_bridge.py"
