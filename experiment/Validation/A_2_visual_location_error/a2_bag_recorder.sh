#!/bin/bash

# A2实验点云录制脚本
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
BAG_DIR="$SCRIPT_DIR/bags"
mkdir -p "$BAG_DIR"

echo "开始A2实验点云录制..."
echo "录制目录: $BAG_DIR"
echo "时间戳: $TIMESTAMP"

# 录制虚拟LiDAR点云
ros2 bag record \
    /sensing/lidar/concatenated/pointcloud \
    /real_world/follow_adtruck/transformed_with_covariance \
    -o "$BAG_DIR/a2_lidar_data_$TIMESTAMP" \
    --max-bag-duration 300 \
    --compression-mode file \
    --compression-format zstd

echo "A2点云录制完成: $BAG_DIR/a2_lidar_data_$TIMESTAMP"