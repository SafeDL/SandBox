#!/bin/bash

# 定义清理函数，在脚本退出时终止所有后台进程
function cleanup {
    echo "Terminating all background processes..."
    # 终止所有子进程组
    for pid in $(jobs -p); do
        if kill -0 $pid 2>/dev/null; then
            kill -TERM $pid
        fi
    done
    # 等待进程终止
    sleep 2
    # 强制终止仍在运行的进程
    for pid in $(jobs -p); do
        if kill -0 $pid 2>/dev/null; then
            kill -KILL $pid
        fi
    done
}

# 捕获 SIGINT (Ctrl+C) 信号并调用 cleanup 函数
trap cleanup SIGINT EXIT

#############################
# 严格同步架构环境变量配置
#############################

# 启用严格同步模式
export STRICT_SYNC=1
export SYNC_DEADLINE_FACTOR=1.5
export ENABLE_TICK_GOVERNOR=1

# 基础 CARLA 配置
export SIMULATOR_LOCAL_HOST="localhost"
export SIMULATOR_PORT="2000"
export TRAFFIC_MANAGER_PORT="8000"
export AGENT_FRAME_RATE="30"
export REMOTE_CONNECTION="False"

# 车辆配置
export AGENT_ROLE_NAME="pygame_adtruck"
export AGENT_MODEL_TYPE="vehicle.dodge.charger_police"

# 模式配置
export OP_BRIDGE_MODE="free"
export FREE_MAP_NAME="fsm_lab_sandbox_right_hand_driving_scene"
export FREE_AGENT_POSE="0"
export CONTROL_MODE="autoware"
export RUNNING_MODE="normal"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MMRHP_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export MMRHP_ROOT
export CARLA_ROOT="${CARLA_ROOT:-${CARLA_UE4_ROOT:-$([ -d "$HOME/Carla/carla" ] && printf '%s\n' "$HOME/Carla/carla" || true)}}"
if [ -n "${CARLA_ROOT:-}" ]; then
    export CARLA_UE4_ROOT="${CARLA_UE4_ROOT:-${CARLA_ROOT}}"
fi
export AUTOWARE_ROOT="${AUTOWARE_ROOT:-$([ -f "$HOME/autoware/install/setup.bash" ] && printf '%s\n' "$HOME/autoware" || true)}"
export OP_BRIDGE_ROOT="${OP_BRIDGE_ROOT:-${MMRHP_ROOT}/external/op_bridge}"
export SCENARIO_RUNNER_ROOT="${SCENARIO_RUNNER_ROOT:-$([ -d "${MMRHP_ROOT}/external/scenario_runner" ] && printf '%s\n' "${MMRHP_ROOT}/external/scenario_runner" || true)}"
export OP_ROS_PLUGINS_ROOT="${OP_ROS_PLUGINS_ROOT:-$(
    if [ -f "${MMRHP_ROOT}/external/op_ros_plugins/install/setup.bash" ]; then
        printf '%s\n' "${MMRHP_ROOT}/external/op_ros_plugins"
    elif [ -f "$HOME/Carla/carla-ros-bridge/install/setup.bash" ]; then
        printf '%s\n' "$HOME/Carla/carla-ros-bridge"
    fi
)}"
export OP_AGENT_ROOT="${OP_AGENT_ROOT:-${MMRHP_ROOT}/external/op_agent}"
export MMRHP_PYTHON="${MMRHP_PYTHON:-$(command -v python3 2>/dev/null || true)}"
export MMRHP_PYTHON="${MMRHP_PYTHON:-/usr/bin/python3}"
_MMRHP_CPYTHON_TAG="$("$MMRHP_PYTHON" -c 'import sys; print(f"cpython-{sys.version_info.major}{sys.version_info.minor}")' 2>/dev/null || true)"
_MMRHP_CARLA_API_PATH=""
_MMRHP_CARLA_INSTALLED="$("$MMRHP_PYTHON" -c 'import carla, sys; sys.exit(0 if hasattr(carla, "Client") else 1)' >/dev/null 2>&1 && printf '1' || true)"
if [ -n "${CARLA_ROOT:-}" ] && [ -z "$_MMRHP_CARLA_INSTALLED" ] && [ -n "$_MMRHP_CPYTHON_TAG" ]; then
    for candidate in "${CARLA_ROOT}"/PythonAPI/carla/build/lib.*-"${_MMRHP_CPYTHON_TAG}"; do
        if [ -d "$candidate" ]; then
            _MMRHP_CARLA_API_PATH="$candidate"
            break
        fi
    done
fi

# 测试组件路径
export TEAM_AGENT="${TEAM_AGENT:-${SCRIPT_DIR}/ego_vehicle_initializer.py}"
export TICK_GOVERNOR_SCRIPT="${TICK_GOVERNOR_SCRIPT:-${SCRIPT_DIR}/sync_bridge_controller.py}"

# Python路径设置
export PYTHONPATH="${_MMRHP_CARLA_API_PATH:+${_MMRHP_CARLA_API_PATH}:}${CARLA_ROOT}/PythonAPI/carla/":"${SCENARIO_RUNNER_ROOT}":"${OP_BRIDGE_ROOT}":${PYTHONPATH}

# ROS2环境
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=46

if [ ${CONTROL_MODE} = "autoware" ]; then
    source ${AUTOWARE_ROOT}/install/setup.bash
    if [[ ${FREE_MAP_NAME} == *fsm_lab* ]]; then
        if [ -n "${OP_ROS_PLUGINS_ROOT:-}" ] && [ -f "${OP_ROS_PLUGINS_ROOT}/install/setup.bash" ]; then
            source "${OP_ROS_PLUGINS_ROOT}/install/setup.bash"
        else
            echo "[run_car_test.sh] WARNING: OP_ROS_PLUGINS_ROOT is missing; FSM Lab ROS plugins may be unavailable." >&2
        fi
        echo "Apply the official map in FSM Lab."
    else
        echo "Apply the official map in Carla Simulator."
    fi
    
    echo "=== 严格同步架构启动序列 ==="
    
    # 步骤1: 启动世界（设置同步模式）
    echo "Step 1: Launching world with synchronous settings..."
    python3 "${SCRIPT_DIR}/world_launcher_test.py" &
    WORLD_PID=$!
    sleep 3
    
    # 步骤2: 启动车辆和桥接（发布/clock和传感器）
    echo "Step 2: Launching vehicle and bridge..."
    python3 "${SCRIPT_DIR}/vehicle_launcher_test.py" &
    VEHICLE_PID=$!
    sleep 5
    
    # 步骤3: 启动Autoware（use_sim_time=true）
    echo "Step 3: Launching Autoware with sim_time..."
    if [ -f "${OP_AGENT_ROOT}/rviz/carla_autoware.rviz" ]; then
        ros2 run rviz2 rviz2 -d "${OP_AGENT_ROOT}/rviz/carla_autoware.rviz" -s "${OP_AGENT_ROOT}/rviz/image/autoware.png" &
        RVIZ_PID=$!
        sleep 2
    else
        echo "[run_car_test.sh] WARNING: RViz config not found under OP_AGENT_ROOT; skipping RViz launch." >&2
    fi
    
    # 步骤4: 启动Tick Governor（唯一tick权限和门控）
    echo "Step 4: Launching Tick Governor (lock-step controller)..."
    if [ -f "$TICK_GOVERNOR_SCRIPT" ]; then
        "${MMRHP_PYTHON:-python3}" "$TICK_GOVERNOR_SCRIPT" &
        GOVERNOR_PID=$!
        echo "Tick Governor started with PID: $GOVERNOR_PID"
    else
        echo "Warning: Tick Governor script not found at $TICK_GOVERNOR_SCRIPT"
        echo "Continuing without strict synchronization..."
    fi
    
    echo "=== 所有组件已启动，进入严格同步模式 ==="
    echo "Architecture: World -> Bridge -> Autoware -> Governor"
    echo "Sync Mode: Lock-step with command pairing"
    
else
    # 非Autoware模式（保持原有逻辑）
    python3 ${OP_BRIDGE_ROOT}/op_bridge/fsm_lab_simulation/world_launcher.py
    python3 ${OP_BRIDGE_ROOT}/op_bridge/fsm_lab_simulation/vehicle_launcher.py
fi

# 等待所有后台进程完成
echo "Press Ctrl+C to terminate all processes..."
wait
