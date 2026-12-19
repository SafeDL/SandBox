#!/bin/bash
# Validation/A_2_visual_location_error/a2_offline_analysis.sh
# A2 实验离线分析（仅采集 /current_pose: PoseStamped）
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ $# -ne 1 ]; then
  echo "用法: $(basename "$0") <bag_directory>"
  echo "例如: $(basename "$0") bags/a2_session_20250808_211306"
  exit 1
fi

BAG_DIR="$1"
[ -d "$BAG_DIR" ] || { echo "错误: Bag目录不存在: $BAG_DIR"; exit 1; }

# 1) 启动离线 NDT 记录器：订阅 /current_pose (PoseStamped)
T4_TOPIC="/current_pose"
T4_TYPE="PoseStamped"
echo "启动离线 NDT 记录器: T4_TOPIC=$T4_TOPIC, T4_TYPE=$T4_TYPE"

# 直接启动 python（不要用子壳），保证 $! 就是 python 进程
T4_TOPIC="$T4_TOPIC" T4_TYPE="$T4_TYPE" \
python3 "$SCRIPT_DIR/offline_ndt_recorder.py" &
REC_PID=$!

# 设置清理钩子（只执行一次）
cleaned=false
cleanup() {
  if $cleaned; then return; fi
  cleaned=true
  if ps -p "$REC_PID" > /dev/null 2>&1; then
    echo "发送 SIGINT 给离线记录器以便优雅收尾..."
    kill -SIGINT "$REC_PID" 2>/dev/null || true
    # 最多等 5 秒
    for i in {1..50}; do
      if ! ps -p "$REC_PID" > /dev/null 2>&1; then break; fi
      sleep 0.1
    done
    # 仍未退出则强制
    if ps -p "$REC_PID" > /dev/null 2>&1; then
      echo "记录器未在超时内退出，发送 SIGTERM..."
      kill -SIGTERM "$REC_PID" 2>/dev/null || true
    fi
    wait "$REC_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

# 2) 回放 bag（阻塞到结束）
# 注意：--loop 是开关，不要加 “false”。默认不循环。
echo "开始回放: $BAG_DIR"
ros2 bag play "$BAG_DIR" --rate 1.0

# 3) 回放自然结束后，清理 recorder（不再使用 sleep）
cleanup
trap - EXIT INT TERM
echo "离线回放完成"

# 4) 收集 CSV 并分析
GROUND_TRUTH_CSV=$(ls -t "$SCRIPT_DIR/data/ground_truth_poses_"*.csv 2>/dev/null | head -1 || true)
OFFLINE_NDT_CSV=$(ls -t "$SCRIPT_DIR/data/offline_ndt_poses_"*.csv 2>/dev/null | head -1 || true)
ONLINE_NDT_CSV=$(ls -t "$SCRIPT_DIR/data/online_ndt_poses_"*.csv 2>/dev/null | head -1 || true)

# 可选：快速检查是否采集到数据
if [[ -f "$OFFLINE_NDT_CSV" ]]; then
  LINES=$(wc -l < "$OFFLINE_NDT_CSV" || echo 0)
  echo "离线 NDT CSV: $OFFLINE_NDT_CSV (行数=$LINES)"
fi

if [[ -f "$GROUND_TRUTH_CSV" && -f "$OFFLINE_NDT_CSV" ]]; then
  echo "运行 A2 保真度分析..."
  if [[ -f "$ONLINE_NDT_CSV" ]]; then
    python3 "$SCRIPT_DIR/analyze_fidelity_data.py" "$GROUND_TRUTH_CSV" "$OFFLINE_NDT_CSV" \
      --online-ndt-csv "$ONLINE_NDT_CSV" --config "$SCRIPT_DIR/config.yaml"
  else
    python3 "$SCRIPT_DIR/analyze_fidelity_data.py" "$GROUND_TRUTH_CSV" "$OFFLINE_NDT_CSV" \
      --config "$SCRIPT_DIR/config.yaml"
  fi
  echo "A2 分析完成"
else
  echo "错误: 找不到 A2 分析所需的数据文件"
  echo "  真值数据: ${GROUND_TRUTH_CSV:-未找到}"
  echo "  离线NDT: ${OFFLINE_NDT_CSV:-未找到}"
  echo "排查建议：回放期间是否有 /current_pose 发布？可用 'ros2 topic echo -n 1 /current_pose' 验证。"
fi