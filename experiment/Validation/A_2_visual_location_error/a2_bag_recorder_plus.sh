#!/bin/bash
# Validation/A_2_visual_location_error/a2_bag_recorder_plus.sh
# License: MIT
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOGS_DIR="$SCRIPT_DIR/logs"; mkdir -p "$LOGS_DIR"
BAGS_DIR="$SCRIPT_DIR/bags"; mkdir -p "$BAGS_DIR"
DATA_DIR="$SCRIPT_DIR/data"; mkdir -p "$DATA_DIR"

LIDAR_TOPIC="/sensing/lidar/concatenated/pointcloud"
ODOM_TOPIC="/localization/kinematic_state"
IMU_TOPIC="/sensing/imu/imu"
INCLUDE_TF=true
INCLUDE_IMU=true
INCLUDE_CLOCK=true
NAME_PREFIX="a2_session"
DURATION=0
COMPRESSION_MODE="file"
COMPRESSION_FORMAT="zstd"

usage() {
  cat <<EOF
用法: $(basename "$0") [选项]
  --lidar-topic <t>    LiDAR 话题（默认 $LIDAR_TOPIC）
  --odom-topic <t>     在线 NDT Odom（默认 $ODOM_TOPIC）
  --imu-topic <t>      IMU 话题（默认 $IMU_TOPIC）
  --no-tf | --no-imu | --no-clock
  --name <prefix>      Bag 命名前缀（默认 $NAME_PREFIX）
  --duration <sec>     最大录制时长（默认 $DURATION，0=不限）
  --no-compress        关闭压缩
EOF
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --lidar-topic) LIDAR_TOPIC="$2"; shift 2;;
    --odom-topic)  ODOM_TOPIC="$2"; shift 2;;
    --imu-topic)   IMU_TOPIC="$2"; shift 2;;
    --no-tf)       INCLUDE_TF=false; shift;;
    --no-imu)      INCLUDE_IMU=false; shift;;
    --no-clock)    INCLUDE_CLOCK=false; shift;;
    --name)        NAME_PREFIX="$2"; shift 2;;
    --duration)    DURATION="$2"; shift 2;;
    --no-compress) COMPRESSION_MODE="none"; COMPRESSION_FORMAT=""; shift;;
    -h|--help)     usage;;
    *) echo "未知参数: $1"; usage;;
  esac
done

TS="$(date +%Y%m%d_%H%M%S)"
BAG_OUT="$BAGS_DIR/${NAME_PREFIX}_${TS}"
echo "A2 录包输出: $BAG_OUT"

# 启动 CSV 采集
GT_LOG="$LOGS_DIR/gt_${TS}.log"
ON_LOG="$LOGS_DIR/online_ndt_${TS}.log"
( cd "$SCRIPT_DIR" && python3 ground_truth_recorder.py > "$GT_LOG" 2>&1 ) & GT_PID=$!
( cd "$SCRIPT_DIR" && T4_TYPE=Odometry T4_TOPIC="$ODOM_TOPIC" python3 online_ndt_recorder.py > "$ON_LOG" 2>&1 ) & ON_PID=$!
sleep 1

TOPICS=("$LIDAR_TOPIC")
$INCLUDE_TF && TOPICS+=("/tf" "/tf_static")
$INCLUDE_IMU && TOPICS+=("$IMU_TOPIC")
$INCLUDE_CLOCK && TOPICS+=("/clock")

REC=(ros2 bag record -o "$BAG_OUT")
[ "$DURATION" != "0" ] && REC+=(--max-bag-duration "$DURATION")
[ "$COMPRESSION_MODE" != "none" ] && REC+=(--compression-mode "$COMPRESSION_MODE" --compression-format "$COMPRESSION_FORMAT")
REC+=("${TOPICS[@]}")
echo "录制命令: ${REC[*]}"
"${REC[@]}"

# 录制结束后清理 CSV 采集
kill $GT_PID $ON_PID 2>/dev/null || true
wait $GT_PID $ON_PID 2>/dev/null || true
echo "完成: $BAG_OUT"