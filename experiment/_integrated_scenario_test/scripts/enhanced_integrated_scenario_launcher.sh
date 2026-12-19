#!/bin/bash
# enhanced_integrated_scenario_launcher.sh - 启动增强版集成测试脚本的便捷工具
# 版本: v2.4-restored
# 作者: James LI
# 日期: 2025-08-08
# 说明:
# - 保留你原有的环境检查、依赖安装与交互确认流程
# - 仅负责启动 Python 主控（交互式菜单），不在此阶段拉起采集进程
# - 新增 Autoware 工作区自动探测（若 AUTOWARE_ROOT 未设置）

# ============================================================================
# 脚本配置和环境检查
# ============================================================================

# 设置颜色输出
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
PURPLE='\033[0;35m'
NC='\033[0m' # 无颜色

# 脚本信息
SCRIPT_VERSION="2.4-restored"
SCRIPT_NAME="Enhanced Integrated Scenario Test Launcher"
SCRIPT_AUTHOR="James LI"

# 显示欢迎信息
echo -e "${PURPLE}============================================================================${NC}"
echo -e "${CYAN}    ${SCRIPT_NAME} v${SCRIPT_VERSION}${NC}"
echo -e "${CYAN}    作者: ${SCRIPT_AUTHOR}${NC}"
echo -e "${CYAN}    启动时间: $(date '+%Y-%m-%d %H:%M:%S')${NC}"
echo -e "${PURPLE}============================================================================${NC}"

# 获取脚本所在目录
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"            # experiment/_integrated_scenario_test
EXPERIMENT_DIR="$(dirname "$PROJECT_ROOT")"        # experiment
REPO_ROOT="$(dirname "$EXPERIMENT_DIR")"           # repo root

# 统一加载系统配置（含 CycloneDDS/RMW/ROS_DOMAIN_ID 等），与 pub 脚本保持一致
if [ -f "${SCRIPT_DIR}/initial_config.bash" ]; then
    # shellcheck disable=SC1091
    source "${SCRIPT_DIR}/initial_config.bash"
else
    echo -e "${YELLOW}警告: 未找到 ${SCRIPT_DIR}/initial_config.bash（将继续执行，但可能缺少DDS/ROS配置）${NC}"
fi

# Validation 位于 experiment/Validation；若不存在，回退到根/Validation（兼容）
if [ -d "${EXPERIMENT_DIR}/Validation" ]; then
  VALIDATION_DIR="${EXPERIMENT_DIR}/Validation"
else
  VALIDATION_DIR="${REPO_ROOT}/Validation"
fi

# 检查Python和ROS2环境
echo -e "${BLUE}===== 环境检查 =====${NC}"

# 检查Python是否安装
MMRHP_PYTHON="${MMRHP_PYTHON:-/usr/bin/python3}"
if ! command -v "$MMRHP_PYTHON" &> /dev/null; then
	    echo -e "${RED}错误: 未找到Python3. 请安装Python3后再试.${NC}"
	    exit 1
fi

# 获取Python版本信息
PYTHON_VERSION=$("$MMRHP_PYTHON" --version)
echo -e "${GREEN}✓ Python环境: $PYTHON_VERSION${NC}"

# 检查ROS2环境
if [ -z "${ROS_DISTRO:-}" ]; then
    echo -e "${YELLOW}警告: 未检测到ROS2环境变量${NC}"
    if [ -f "/opt/ros/humble/setup.bash" ]; then
        echo -e "${YELLOW}尝试加载ROS2 Humble环境...${NC}"
        # shellcheck disable=SC1091
        source /opt/ros/humble/setup.bash
    else
        echo -e "${RED}错误: 未找到ROS2安装${NC}"
        exit 1
    fi
fi
echo -e "${GREEN}✓ ROS2环境: $ROS_DISTRO${NC}"

# ============================================================================
# Python依赖检查（保持你的原逻辑）
# ============================================================================
echo -e "${BLUE}===== Python依赖检查 =====${NC}"

"$MMRHP_PYTHON" -c "import pynput" 2>/dev/null
if [ $? -ne 0 ]; then
	    echo -e "${YELLOW}警告: Python pynput模块未安装. 正在尝试安装...${NC}"
	    "$MMRHP_PYTHON" -m pip install pynput --user
    if [ $? -ne 0 ]; then
        echo -e "${RED}错误: 无法安装pynput模块${NC}"
	    echo -e "${YELLOW}请手动执行: $MMRHP_PYTHON -m pip install pynput --user${NC}"
        exit 1
    fi
fi
echo -e "${GREEN}✓ pynput模块可用${NC}"

REQUIRED_MODULES=("numpy" "transforms3d" "setproctitle")
for module in "${REQUIRED_MODULES[@]}"; do
    "$MMRHP_PYTHON" -c "import $module" 2>/dev/null
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}✓ $module 模块可用${NC}"
    else
        echo -e "${YELLOW}警告: $module 模块未找到，尝试安装...${NC}"
        "$MMRHP_PYTHON" -m pip install "$module" --user
        if [ $? -ne 0 ]; then
            echo -e "${RED}错误: 无法安装 $module 模块${NC}"
        fi
    fi
done

"$MMRHP_PYTHON" -c "import rclpy" 2>/dev/null
if [ $? -eq 0 ]; then
    echo -e "${GREEN}✓ ROS2 Python模块可用${NC}"
else
    echo -e "${YELLOW}警告: ROS2 Python模块未找到${NC}"
fi

# ============================================================================
# 目录和日志设置（保持原逻辑）
# ============================================================================
echo -e "${BLUE}===== 目录设置 =====${NC}"
LOGS_DIR="$PROJECT_ROOT/logs"
CONFIG_DIR="$PROJECT_ROOT/config"
for dir in "$LOGS_DIR" "$CONFIG_DIR"; do
    if [ ! -d "$dir" ]; then
        echo -e "${YELLOW}创建目录: $dir${NC}"
        mkdir -p "$dir"
    else
        echo -e "${GREEN}✓ 目录存在: $dir${NC}"
    fi
done

# ============================================================================
# 环境变量与工作区探测（保留 + 增强）
# ============================================================================
echo -e "${BLUE}===== 环境变量配置 =====${NC}"

# CARLA相关环境变量
export SIMULATOR_LOCAL_HOST="${SIMULATOR_LOCAL_HOST:-localhost}"
export SIMULATOR_PORT="${SIMULATOR_PORT:-2000}"
export TRAFFIC_MANAGER_PORT="${TRAFFIC_MANAGER_PORT:-8000}"

# Autoware相关环境变量
export AGENT_FRAME_RATE="${AGENT_FRAME_RATE:-30}"
export REMOTE_CONNECTION="${REMOTE_CONNECTION:-False}"
export AGENT_ROLE_NAME="${AGENT_ROLE_NAME:-pygame_adtruck}"
export AGENT_MODEL_TYPE="${AGENT_MODEL_TYPE:-vehicle.dodge.charger_police}"

# OpenPlanner Bridge相关环境变量
export OP_BRIDGE_MODE="${OP_BRIDGE_MODE:-free}"
export FREE_MAP_NAME="${FREE_MAP_NAME:-fsm_lab_sandbox_right_hand_driving_scene}"
export FREE_AGENT_POSE="${FREE_AGENT_POSE:-0}"
export CONTROL_MODE="${CONTROL_MODE:-autoware}"
export RUNNING_MODE="${RUNNING_MODE:-normal}"

# ROS相关环境变量
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-46}"

# Python路径设置
if [ -n "${CARLA_ROOT:-}" ]; then
    export PYTHONPATH="${CARLA_ROOT}/PythonAPI/carla/:${PYTHONPATH:-}"
    echo -e "${GREEN}✓ CARLA Python路径已设置${NC}"
fi
if [ -n "${SCENARIO_RUNNER_ROOT:-}" ]; then
    export PYTHONPATH="${SCENARIO_RUNNER_ROOT}:${PYTHONPATH:-}"
    echo -e "${GREEN}✓ Scenario Runner Python路径已设置${NC}"
fi
if [ -n "${OP_BRIDGE_ROOT:-}" ]; then
    export PYTHONPATH="${OP_BRIDGE_ROOT}:${PYTHONPATH:-}"
    echo -e "${GREEN}✓ OpenPlanner Bridge Python路径已设置${NC}"
fi

# 载入 ROS2 基础环境（已上面加载）

# Autoware 工作区自动探测（若未定义 AUTOWARE_ROOT）
find_autoware_ws() {
  # 常见路径候选
  CANDIDATES=(
    "$AUTOWARE_ROOT"
    "$HOME/aw_ws"
    "$HOME/autoware"
    "$HOME/Autoware"
    "$HOME/autoware.universe"
    "$REPO_ROOT/autoware"
    "$EXPERIMENT_DIR/autoware"
    "$REPO_ROOT"
    "$EXPERIMENT_DIR"
  )
  for base in "${CANDIDATES[@]}"; do
    if [ -n "$base" ] && [ -f "$base/install/setup.bash" ]; then
      echo "$base"; return 0
    fi
    # 深度搜索一级目录
    if [ -d "$base" ]; then
      hit=$(find "$base" -maxdepth 2 -type f -path "*/install/setup.bash" 2>/dev/null | head -n 1)
      if [ -n "$hit" ]; then
        echo "$(dirname "$(dirname "$hit")")"; return 0
      fi
    fi
  done
  return 1
}

if [ -z "${AUTOWARE_ROOT:-}" ]; then
  CAND=$(find_autoware_ws || true)
  if [ -n "$CAND" ]; then
    export AUTOWARE_ROOT="$CAND"
    echo -e "${GREEN}✓ 自动检测到 Autoware 工作区: ${AUTOWARE_ROOT}${NC}"
  else
    echo -e "${YELLOW}! 未检测到 AUTOWARE_ROOT，若 Autoware 消息不可用，请设置并重试${NC}"
  fi
fi

if [ -n "${AUTOWARE_ROOT:-}" ] && [ -f "${AUTOWARE_ROOT}/install/setup.bash" ]; then
    # shellcheck disable=SC1090
    source "${AUTOWARE_ROOT}/install/setup.bash"
    echo -e "${GREEN}✓ Autoware环境已加载: ${AUTOWARE_ROOT}${NC}"
fi

if [ -n "${OP_ROS_PLUGINS_ROOT:-}" ] && [ -f "${OP_ROS_PLUGINS_ROOT}/install/setup.bash" ]; then
    # shellcheck disable=SC1090
    source "${OP_ROS_PLUGINS_ROOT}/install/setup.bash"
    echo -e "${GREEN}✓ OpenPlanner ROS插件环境已加载${NC}"
fi

# ============================================================================
# 参数配置（保持原逻辑）
# ============================================================================
echo -e "${BLUE}===== 参数配置 =====${NC}"

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="$LOGS_DIR/enhanced_scenario_run_$TIMESTAMP.log"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-2000}"
TM_PORT="${TM_PORT:-8100}"
ALT_TM_PORT="${ALT_TM_PORT:-8200}"

NUM_VEHICLES="${NUM_VEHICLES:-5}"
SEED="${SEED:-42}"
SAFE_MODE_FLAG="--safe-mode"
BATCH_SPAWN_FLAG="--batch-spawn"

WAIT_BEFORE_ENGAGE="${WAIT_BEFORE_ENGAGE:-2.0}"
WAIT_AT_WAYPOINT="${WAIT_AT_WAYPOINT:-5.0}"
POSITION_CHECK_INTERVAL="${POSITION_CHECK_INTERVAL:-0.5}"
MAX_POSITION_WAIT_TIME="${MAX_POSITION_WAIT_TIME:-30.0}"
GOAL_DISTANCE_THRESHOLD="${GOAL_DISTANCE_THRESHOLD:-8.0}"
START_POINT_THRESHOLD="${START_POINT_THRESHOLD:-10.0}"

CONFIG_FILE="$CONFIG_DIR/test_config.json"
if [ -f "$CONFIG_FILE" ]; then
    echo -e "${GREEN}✓ 找到配置文件: $CONFIG_FILE${NC}"
    CONFIG_ARG="--config $CONFIG_FILE"
else
    echo -e "${YELLOW}! 未找到配置文件，使用默认参数${NC}"
    CONFIG_ARG=""
fi

# ============================================================================
# 显示配置信息（保持原逻辑）
# ============================================================================
echo -e "${PURPLE}===== 配置信息总览 =====${NC}"
echo -e "${CYAN}CARLA连接配置:${NC}"
echo -e "  主机地址: ${HOST}"
echo -e "  端口: ${PORT}"
echo -e "  Traffic Manager端口: ${TM_PORT}"
echo -e "  备用TM端口: ${ALT_TM_PORT}"

echo -e "${CYAN}车辆配置:${NC}"
echo -e "  NPC车辆数量: ${NUM_VEHICLES}"
echo -e "  随机种子: ${SEED}"
echo -e "  安全模式: 启用"
echo -e "  批量生成: 启用"

echo -e "${CYAN}导航参数:${NC}"
echo -e "  engage前等待时间: ${WAIT_BEFORE_ENGAGE} 秒"
echo -e "  路点等待时间: ${WAIT_AT_WAYPOINT} 秒"
echo -e "  位置检查间隔: ${POSITION_CHECK_INTERVAL} 秒"
echo -e "  最大等待时间: ${MAX_POSITION_WAIT_TIME} 秒"
echo -e "  目标距离阈值: ${GOAL_DISTANCE_THRESHOLD} 米"
echo -e "  起点距离阈值: ${START_POINT_THRESHOLD} 米"

echo -e "${CYAN}日志配置:${NC}"
echo -e "  日志文件: ${LOG_FILE}"

# ============================================================================
# 键盘控制说明/功能说明（保持原逻辑）
# ============================================================================
echo -e "${PURPLE}===== 键盘控制说明 =====${NC}"
echo -e "${YELLOW}测试期间可用的键盘控制:${NC}"
echo -e "  ${GREEN}T键${NC}: 触发NPC碰撞恢复模式"
echo -e "  ${GREEN}R键${NC}: 重新启动NPC测试序列"
echo -e "  ${GREEN}P键${NC}: 暂停当前回环测试"
echo -e "  ${GREEN}S键${NC}: 停止/退出当前回环测试"
echo -e "  ${GREEN}Ctrl+C${NC}: 紧急停止整个程序"

echo -e "${PURPLE}===== 功能模块说明 =====${NC}"
echo -e "${YELLOW}主要测试模式:${NC}"
echo -e "  1. 到达任务起点"
echo -e "  2. NPC测试"
echo -e "  3. 回环测试"
echo -e "  4. NPC导航(无车)"
echo -e "  5. 点对点导航"
echo -e "  6. 3次回环"
echo -e "  7. N次回环"
echo -e "  8. 导航到回环起点"
echo -e "  9. 导航到NPC终点"

# ============================================================================
# 安全检查（保持原逻辑）
# ============================================================================
echo -e "${PURPLE}===== 安全检查 =====${NC}"
echo -e "${YELLOW}正在检查CARLA服务器连接...${NC}"
"$MMRHP_PYTHON" - <<PY
import carla, sys
try:
    client = carla.Client("$HOST", $PORT)
    client.set_timeout(5.0)
    world = client.get_world()
    print('✓ CARLA服务器连接成功')
    print(f'  地图: {world.get_map().name}')
    print(f'  同步模式: {world.get_settings().synchronous_mode}')
except Exception as e:
    print(f'✗ CARLA服务器连接失败: {e}')
    sys.exit(1)
PY
if [ $? -eq 0 ]; then
    echo -e "${GREEN}CARLA连接验证通过${NC}"
else
    echo -e "${RED}错误: 无法连接到CARLA服务器 ($HOST:$PORT)${NC}"
    echo -e "${YELLOW}请确保:${NC}"
    echo -e "  1. CARLA服务器已启动"
    echo -e "  2. 服务器地址和端口正确"
    echo -e "  3. 网络连接正常"
    read -p "是否忽略此错误并继续? (y/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo -e "${RED}用户取消执行${NC}"
        exit 1
    fi
fi

# 最终确认
echo -e "${PURPLE}===== 启动确认 =====${NC}"
echo -e "${YELLOW}即将启动增强版自动驾驶测试系统（交互式菜单）${NC}"
read -p "按回车键开始测试，或按Ctrl+C取消: " _

# ============================================================================
# 启动主程序（保持原参数透传）
# ============================================================================
echo -e "${PURPLE}============================================================================${NC}"
echo -e "${CYAN}    开始执行增强版集成测试${NC}"
echo -e "${CYAN}    测试脚本正在启动...${NC}"
echo -e "${PURPLE}============================================================================${NC}"

PYTHON_SCRIPT="$SCRIPT_DIR/enhanced_integrated_scenario_test.py"
if [ ! -f "$PYTHON_SCRIPT" ]; then
    echo -e "${RED}错误: 找不到Python脚本文件: $PYTHON_SCRIPT${NC}"
    exit 1
fi

"$MMRHP_PYTHON" "$PYTHON_SCRIPT" \
    --host "$HOST" \
    --port "$PORT" \
    --tm-port "$TM_PORT" \
    --alt-tm-port "$ALT_TM_PORT" \
    --num-vehicles "$NUM_VEHICLES" \
    --seed "$SEED" \
    $SAFE_MODE_FLAG \
    $BATCH_SPAWN_FLAG \
    --log-file "$LOG_FILE" \
    --wait-before-engage "$WAIT_BEFORE_ENGAGE" \
    --wait-at-waypoint "$WAIT_AT_WAYPOINT" \
    --position-check-interval "$POSITION_CHECK_INTERVAL" \
    --max-position-wait-time "$MAX_POSITION_WAIT_TIME" \
    --goal-distance-threshold "$GOAL_DISTANCE_THRESHOLD" \
    --start-point-threshold "$START_POINT_THRESHOLD" \
    $CONFIG_ARG

EXIT_STATUS=$?

# ============================================================================
# 结果报告（保持原逻辑）
# ============================================================================
echo -e "${PURPLE}============================================================================${NC}"
echo -e "${CYAN}    测试执行完成${NC}"
echo -e "${PURPLE}============================================================================${NC}"

if [ $EXIT_STATUS -eq 0 ]; then
    echo -e "${GREEN}✓ 测试脚本正常结束${NC}"
else
    echo -e "${RED}✗ 测试脚本异常结束（退出码: $EXIT_STATUS）${NC}"
fi

echo -e "${CYAN}执行信息:${NC}"
echo -e "  开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo -e "  结束时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo -e "  日志文件: ${LOG_FILE}"

if [ -f "$LOG_FILE" ]; then
    echo -e "${CYAN}日志摘要 (最后15行):${NC}"
    tail -n 15 "$LOG_FILE" | sed 's/^/  /'
fi

echo -e "${CYAN}后续建议:${NC}"
echo -e "  1. 查看完整日志: ${LOG_FILE}"
echo -e "  2. 如需重新测试，可直接重新运行此脚本"
echo -e "  3. 如遇问题，请检查CARLA和Autoware服务状态"

exit $EXIT_STATUS
