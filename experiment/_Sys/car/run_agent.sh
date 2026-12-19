#!/usr/bin/env bash
set -euo pipefail

# 1) 日志目录
mkdir -p ./logs
ts=$(date +%Y-%m-%d_%H-%M-%S)
log_file="./logs/log_${ts}.log"

# 2) 清理与信号处理
# 主Python进程将负责清理其子进程(Autoware, etc.)
# 这个trap主要用于确保主Python进程被优雅地终止
main_pid=""
cleanup() {
  echo "[run_agent.sh] Terminating main process..."
  if [[ -n "$main_pid" ]] && kill -0 "$main_pid" 2>/dev/null; then
    # 发送SIGTERM信号，让Python的finally块有机会执行清理
    kill -SIGTERM "$main_pid"
    wait "$main_pid" 2>/dev/null
  fi
  echo "[run_agent.sh] Cleanup complete."
}
trap cleanup INT TERM

# 3) 环境变量 (与您原版保持一致)
export SIMULATOR_LOCAL_HOST="localhost"
export SIMULATOR_PORT="2000"
export TRAFFIC_MANAGER_PORT="8000"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MMRHP_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
export MMRHP_ROOT

# 确保PROJECT_ROOT指向main.py所在的目录
export PROJECT_ROOT="${PROJECT_ROOT:-${SCRIPT_DIR}}"
# 将TEAM_AGENT指向重构后的ego_agent.py中的入口类
export TEAM_AGENT="${TEAM_AGENT:-${PROJECT_ROOT}/ego_agent.py}"
export PYTHONPATH="${PROJECT_ROOT}:${CARLA_ROOT}/PythonAPI/carla/:${SCENARIO_RUNNER_ROOT}:${OP_BRIDGE_ROOT}:${PYTHONPATH}"

export AGENT_FRAME_RATE="30"
export REMOTE_CONNECTION="False"
export AGENT_ROLE_NAME="pygame_adtruck"
export AGENT_MODEL_TYPE="vehicle.dodge.charger_police"

export OP_BRIDGE_MODE="free"
export FREE_MAP_NAME="fsm_lab_sandbox_right_hand_driving_scene"
export FREE_AGENT_POSE="0"  # ""为随机，或 "x,y,z,roll,pitch,yaw"

export CONTROL_MODE="autoware"   # ["autoware","pygame","follow","teleop"]
export RUNNING_MODE="normal"     # ["normal","record"]

# 4) ROS 环境
set +u
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=46
if [ "${CONTROL_MODE}" = "autoware" ]; then
  source "${AUTOWARE_ROOT}/install/setup.bash"
  if [[ "${FREE_MAP_NAME}" == *fsm_lab* ]]; then
    source "${OP_ROS_PLUGINS_ROOT}/install/setup.bash"
    echo "Apply the official map in FSM Lab."
  else
    echo "Apply the official map in Carla Simulator."
  fi
fi
set -u

# 5) 可选：启动 RViz (在后台)
if [ "${CONTROL_MODE}" = "autoware" ]; then
  # 注意：确保OP_AGENT_ROOT环境变量已设置
  ros2 run rviz2 rviz2 -d "${OP_AGENT_ROOT}/rviz/carla_autoware.rviz" -s "${OP_AGENT_ROOT}/rviz/image/autoware.png" &
fi

# 6) 主程序启动
# 通过命令行参数控制模式，而不是环境变量，这样更清晰
# --mode pygame 将会启动带UI的模式
# --mode ros 将会启动纯后台ROS桥接模式
echo "[run_agent.sh] Starting main application..."
python3 "${PROJECT_ROOT}/main.py" \
  --mode "ros" \
  --free-agent-pose "${FREE_AGENT_POSE}" \
  & # 将主程序放到后台，以便shell可以获取其PID

main_pid=$!
echo "[run_agent.sh] Main process started with PID: $main_pid"

# 等待主进程结束。trap会在这里中断它。
wait "$main_pid"
