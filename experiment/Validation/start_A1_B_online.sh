#!/bin/bash
# 同步启动 A1（时延记录）+ B（规划延迟、跟踪误差、控制链路由你单独启动）
# 可选：同时调用 A2 的在线录制脚本（a2_bag_recorder_plus.sh）录包+CSV
# 用法示例：
#   ./start_A1_B_online.sh
#   ./start_A1_B_online.sh --with-a2 --a2-args "--include-tf --duration 600 --extra-topics \"/clock\""
# 说明：
#   - 本脚本不会自动启动 IntegratedControlPublisher（V2R链路），请你单独起，以免串口/设备差异导致失败。
#   - 本脚本也不启动 A1 Updater（强制刷新 CARLA），请按你的既有流程启动。

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
A1_DIR="$ROOT/A_1_sensor_latency"
B_DIR="$ROOT/B_latency_baseline"
A2_DIR="$ROOT/A_2_visual_location_error"

WITH_A2=false
A2_ARGS=""

# 解析参数
while [[ $# -gt 0 ]]; do
  case "$1" in
    --with-a2) WITH_A2=true; shift ;;
    --a2-args) A2_ARGS="$2"; shift 2 ;;
    -h|--help)
      echo "用法: $0 [--with-a2] [--a2-args \"...\"]"
      echo "说明: 需要你另起两个进程：A1 Updater、IntegratedControlPublisher"
      exit 0 ;;
    *) echo "未知参数: $1"; exit 1 ;;
  esac
done

timestamp() { date +"%Y%m%d_%H%M%S"; }
TS="$(timestamp)"

# 校验关键脚本
[ -f "$A1_DIR/log_recorder_node.py" ] || { echo "缺少 $A1_DIR/log_recorder_node.py"; exit 1; }
[ -f "$A1_DIR/config.yaml" ] || { echo "缺少 $A1_DIR/config.yaml"; exit 1; }
[ -f "$B_DIR/planner_latency_analyzer.py" ] || { echo "缺少 $B_DIR/planner_latency_analyzer.py"; exit 1; }
[ -f "$B_DIR/intelligent_tracking_error_measurer.py" ] || { echo "缺少 $B_DIR/intelligent_tracking_error_measurer.py"; exit 1; }

# 可选 A2
if $WITH_A2; then
  [ -f "$A2_DIR/a2_bag_recorder_plus.sh" ] || { echo "缺少 $A2_DIR/a2_bag_recorder_plus.sh"; exit 1; }
fi

LOG_DIR="$ROOT/logs_sync_${TS}"
mkdir -p "$LOG_DIR"

pids=()

echo "=== 启动 A1 时延记录（Recorder）==="
( cd "$A1_DIR" && python3 log_recorder_node.py --config config.yaml > "$LOG_DIR/a1_recorder_${TS}.log" 2>&1 ) &
pids+=($!)
sleep 1

echo "=== 启动 B 规划器延迟分析器（黑盒）==="
( cd "$B_DIR" && python3 planner_latency_analyzer.py > "$LOG_DIR/b_planner_${TS}.log" 2>&1 ) &
pids+=($!)
sleep 1

echo "=== 启动 B 跟踪误差测量器（Frenet + 单调时钟）==="
( cd "$B_DIR" && python3 intelligent_tracking_error_measurer.py > "$LOG_DIR/b_tracking_${TS}.log" 2>&1 ) &
pids+=($!)
sleep 1

if $WITH_A2; then
  echo "=== 启动 A2 在线录制（可包含 LiDAR/TF/IMU 录包 + GT/NDT CSV）==="
  ( cd "$A2_DIR" && bash ./a2_bag_recorder_plus.sh ${A2_ARGS} > "$LOG_DIR/a2_recorder_${TS}.log" 2>&1 ) &
  pids+=($!)
  # 注：a2_bag_recorder_plus.sh 会阻塞到 bag 录制结束；结束后 A2 子进程先退出
fi

echo "=== 启动完成 ==="
echo "注意："
echo "  - 请确保已单独启动 A1 Updater（set_transform）"
echo "  - 请确保已单独启动 IntegratedControlPublisher（产生 logs/timing_log_*.csv）"
echo "日志目录：$LOG_DIR"
echo "按 Ctrl-C 结束本会话（会尝试清理子进程）"

cleanup() {
  echo "清理子进程..."
  for pid in "${pids[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
  for pid in "${pids[@]:-}"; do
    wait "$pid" 2>/dev/null || true
  done
  echo "已清理。"
}
trap cleanup INT TERM

# 等待所有后台任务（若包含 A2，将在 A2 录制完成后返回）
wait
cleanup
echo "A1+B 同步会话结束。"