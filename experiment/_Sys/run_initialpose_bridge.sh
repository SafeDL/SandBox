#!/bin/bash

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

mkdir -p "${SCRIPT_DIR}/logs"

ts=$(date +%Y-%m-%d_%H-%M-%S)
log_file="${SCRIPT_DIR}/logs/log_initialpose_bridge_${ts}.log"
echo "[run_initialpose_bridge.sh] Logging to ${log_file}"
exec >> "$log_file" 2>&1

main_pid=""

cleanup() {
    local status=$?
    trap - SIGINT SIGTERM EXIT
    echo "[run_initialpose_bridge.sh] Terminating process group..."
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
    echo "[run_initialpose_bridge.sh] Cleanup complete."
    exit "$status"
}

trap cleanup SIGINT SIGTERM EXIT

REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export MMRHP_ROOT="${REPO_ROOT}"

source "${SCRIPT_DIR}/initial_config.bash"

# test_run_car.sh inherits an older Autoware underlay through setup.bash.  The
# running stack intentionally uses AUTOWARE_ROOT/install/local_setup.bash, so
# rebuild the bridge's ROS environment the same way.  Otherwise the old
# autoware_localization_msgs Python package shadows the service type exported
# by the actual autoware_pose_initializer process.
unset AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH PYTHONPATH LD_LIBRARY_PATH
source /opt/ros/humble/setup.bash
source "${AUTOWARE_ROOT}/install/local_setup.bash"

# 把外部第一帧 map 位姿提交给 Autoware /localization/initialize。
# pose_initializer 负责 NDT 对齐、发布 /initialpose3d 和激活 EKF/NDT。
# 需要点云桥(run_pointcloud_bridge.sh)和外部位姿源(run_pub_coor.sh / fixed_pose)已在运行；
# 服务拒绝时节点会自动重试，成功后停止初始化请求。
exec "${MMRHP_PYTHON:-python3}" \
    "${MMRHP_ROOT}/experiment/_Sys/tools/initialpose_bridge.py" "$@"
