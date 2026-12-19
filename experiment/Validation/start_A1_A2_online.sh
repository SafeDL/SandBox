#!/bin/bash
# 一键同步启动 A1（时延）与 A2（在线录制）
# 放置位置：Validation/start_A1_A2_online.sh
# 说明：
#   - A1: 启动 A_1_sensor_latency/log_recorder_node.py（使用 A_1_sensor_latency/config.yaml）
#   - A2: 调用 A_2_visual_location_error/a2_bag_recorder_plus.sh（录 bag + 采集实际与在线 NDT 轨迹）
#   - 运行结束（Ctrl-C 或 bag 录制时长到期）后自动清理 A1 进程

set -euo pipefail

VALIDATION_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
A1_DIR="$VALIDATION_DIR/A_1_sensor_latency"
A2_DIR="$VALIDATION_DIR/A_2_visual_location_error"

A1_CONFIG="$A1_DIR/config.yaml"
A1_NODE="$A1_DIR/log_recorder_node.py"
A2_REC="$A2_DIR/a2_bag_recorder_plus.sh"

LOGS_DIR_A1="$A1_DIR/logs"
mkdir -p "$LOGS_DIR_A1"

if [ ! -f "$A1_NODE" ]; then
  echo "错误: 未找到 A1 节点: $A1_NODE"; exit 1
fi
if [ ! -f "$A1_CONFIG" ]; then
  echo "错误: 未找到 A1 配置: $A1_CONFIG"; exit 1
fi
if [ ! -f "$A2_REC" ]; then
  echo "错误: 未找到 A2 录制脚本: $A2_REC"; exit 1
fi

# A1：启动时延记录器
echo "启动 A1 时延记录器..."
( cd "$A1_DIR" && python3 "$A1_NODE" --config "$A1_CONFIG" > "$LOGS_DIR_A1/log_recorder_${USER}_$(date +%Y%m%d_%H%M%S).log" 2>&1 ) &
A1_PID=$!

# 捕获 Ctrl-C，优雅退出
cleanup() {
  echo "收到中断，停止 A1 进程..."
  kill $A1_PID 2>/dev/null || true
  wait $A1_PID 2>/dev/null || true
}
trap cleanup INT TERM

# A2：将所有剩余参数透传给 a2_bag_recorder_plus.sh
echo "启动 A2 在线录制（bag + GT/Online CSV）..."
( cd "$A2_DIR" && bash "$A2_REC" "$@" )

# A2 结束后，停止 A1
cleanup
echo "A1/A2 同步录制完成。"