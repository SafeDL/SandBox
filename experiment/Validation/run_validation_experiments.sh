#!/bin/bash

# FSM Sandbox 验证实验启动器 - 单调时钟版本
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

print_colored() {
    echo -e "${1}${2}${NC}"
}

print_header() {
    echo
    print_colored $BLUE "=========================================="
    print_colored $BLUE "$1"
    print_colored $BLUE "=========================================="
}

# 清理函数
cleanup() {
    print_colored $YELLOW "\n清理验证实验进程..."
    
    # 停止所有数据收集进程
    for pid in $A1_PID $A2_PID $B_ERROR_PID $PLANNER_PID $BAG_RECORD_PID; do
        if [ ! -z "$pid" ] && kill -0 $pid 2>/dev/null; then
            kill $pid 2>/dev/null || true
        fi
    done
    
    sleep 3
    
    # 停止特定节点
    pkill -f "log_recorder_node" 2>/dev/null || true
    pkill -f "ground_truth_recorder" 2>/dev/null || true
    pkill -f "intelligent_tracking_error_measurer" 2>/dev/null || true
    pkill -f "planner_latency_analyzer" 2>/dev/null || true
    pkill -f "ros2 bag record" 2>/dev/null || true
    
    print_colored $GREEN "实验清理完成"

    # 自动化分析
    print_header "自动化实验分析 (单调时钟版本)"

    # 1. V2R延迟分析
    PC_CONTROLLER_LOG_DIR="$SCRIPT_DIR/../_Sys/log"
    TIMING_LOG=$(ls -t "$PC_CONTROLLER_LOG_DIR/timing_log_"*.csv 2>/dev/null | head -1)

    if [ -z "$TIMING_LOG" ]; then
        print_colored $YELLOW "警告: 未找到PC控制器时序日志，跳过V2R分析"
        V2R_CSV=""
    else
        print_colored $GREEN "找到V2R时序日志: $TIMING_LOG"
        print_colored $BLUE "分析V2R延迟..."
        python3 "$SCRIPT_DIR/v2r_latency_analyzer.py" "$TIMING_LOG" --output-dir "$SCRIPT_DIR/data"
        V2R_CSV=$(ls -t "$SCRIPT_DIR/data/v2r_latency_"*.csv 2>/dev/null | head -1)
    fi

    # 2. 查找数据文件
    R2V_TIMING_CSV=$(ls -t "$SCRIPT_DIR/data/r2v_timing_data_"*.csv 2>/dev/null | head -1)
    TRACKING_ERROR_CSV=$(ls -t "$SCRIPT_DIR/data/tracking_error_"*.csv 2>/dev/null | head -1)
    PLANNER_TIMING_CSV=$(ls -t "$SCRIPT_DIR/data/planner_timing_"*.csv 2>/dev/null | head -1)

    print_colored $BLUE "数据文件检查:"
    print_colored $GREEN "  R2V延迟数据 (A1): ${R2V_TIMING_CSV:-未找到}"
    print_colored $GREEN "  V2R延迟数据: ${V2R_CSV:-未找到}"
    print_colored $GREEN "  Planner延迟数据: ${PLANNER_TIMING_CSV:-未找到}"
    print_colored $GREEN "  跟踪误差数据: ${TRACKING_ERROR_CSV:-未找到}"

    # 3. A1分析
    if [ -f "$R2V_TIMING_CSV" ]; then
        print_colored $BLUE "运行A1时效性分析..."
        python3 "$SCRIPT_DIR/analyze_timing_data.py" "$R2V_TIMING_CSV"
        print_colored $GREEN "A1分析完成"
    else
        print_colored $RED "错误: 未找到R2V延迟数据"
    fi

    # 4. A2分析指导
    GROUND_TRUTH_CSV=$(ls -t "$SCRIPT_DIR/data/ground_truth_poses_"*.csv 2>/dev/null | head -1)
    BAG_DIR=$(ls -td "$SCRIPT_DIR/bags/a2_lidar_data_"* 2>/dev/null | head -1)
    
    if [ -f "$GROUND_TRUTH_CSV" ] && [ -d "$BAG_DIR" ]; then
        print_colored $BLUE "A2数据已就绪，运行离线分析指南:"
        echo "  1. 运行离线分析: bash $SCRIPT_DIR/a2_offline_analysis.sh $BAG_DIR"
        echo "  2. 或手动处理bag文件进行NDT离线定位"
    fi

    # 5. B实验综合分析
    if [ -f "$R2V_TIMING_CSV" ] && [ -f "$TRACKING_ERROR_CSV" ]; then
        print_colored $BLUE "运行B实验综合分析..."
        
        # 构建分析器参数
        ANALYZER_ARGS="$R2V_TIMING_CSV $TRACKING_ERROR_CSV"
        
        # 添加可选的V2R和Planner数据
        if [ -f "$V2R_CSV" ]; then
            ANALYZER_ARGS="$ANALYZER_ARGS --v2r-csv $V2R_CSV"
        fi
        if [ -f "$PLANNER_TIMING_CSV" ]; then
            ANALYZER_ARGS="$ANALYZER_ARGS --planner-csv $PLANNER_TIMING_CSV"
        fi
        
        python3 "$SCRIPT_DIR/experiment_b_analyzer.py" $ANALYZER_ARGS
        
        ANALYSIS_DIR=$(ls -td "$SCRIPT_DIR/results/experiment_b_"* 2>/dev/null | head -1)
        print_colored $GREEN "B实验分析完成! 结果: $ANALYSIS_DIR"
        
    else
        print_colored $RED "B实验数据不完整"
        echo "  需要: R2V延迟数据 + 跟踪误差数据"
    fi

    print_colored $GREEN "\n单调时钟版验证实验完成！"
    print_colored $BLUE "特性: 统一时间基准、Frenet误差、完整延迟链分析"
}

trap cleanup EXIT INT TERM

print_header "FSM Sandbox 验证实验套件 (单调时钟版本)"

# 检查环境和配置
CONFIG_FILE="$SCRIPT_DIR/config.yaml"
if [ ! -f "$CONFIG_FILE" ]; then
    print_colored $RED "错误: 配置文件不存在 $CONFIG_FILE"
    exit 1
fi

source /opt/ros/humble/setup.bash 2>/dev/null || true

if ! command -v ros2 &> /dev/null; then
    print_colored $RED "错误: ROS2环境未找到"
    exit 1
fi

print_header "启动验证实验数据收集 (单调时钟基准)"
SESSION_TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
print_colored $GREEN "会话时间戳: $SESSION_TIMESTAMP"

# 启动A1实验 (时效性验证) - 单调时钟版本
print_colored $BLUE "启动A1实验 (时效性验证 - monotonic)..."
(cd "$SCRIPT_DIR" && python3 log_recorder_node.py --config "$CONFIG_FILE") &
A1_PID=$!
print_colored $GREEN "  A1数据收集器已启动 (PID: $A1_PID)"

# 启动A2实验 (保真度验证 + 自动录制)
print_colored $BLUE "启动A2实验 (保真度验证 + 点云录制)..."

# 启动真值记录器
(cd "$SCRIPT_DIR" && python3 ground_truth_recorder.py --config "$CONFIG_FILE") &
A2_PID=$!

# 完整点云录制 (包含所有必要话题)
BAG_DIR="$SCRIPT_DIR/bags"
mkdir -p "$BAG_DIR"

# 从配置文件获取话题
LIDAR_TOPIC=$(python3 -c "
try:
    import yaml
    with open('$CONFIG_FILE', 'r') as f:
        config = yaml.safe_load(f)
    print(config.get('topics', {}).get('virtual_lidar', '/sensing/lidar/concatenated/pointcloud'))
except:
    print('/sensing/lidar/concatenated/pointcloud')
")

# 录制完整话题集 (A2离线NDT需要的所有话题)
ros2 bag record \
    $LIDAR_TOPIC \
    /real_world/follow_adtruck/transformed_with_covariance \
    /clock \
    /tf \
    /tf_static \
    -o "$BAG_DIR/a2_lidar_data_$SESSION_TIMESTAMP" \
    --max-bag-duration 300 \
    --compression-mode file \
    --compression-format zstd &
BAG_RECORD_PID=$!

print_colored $GREEN "  A2数据收集器已启动 (PID: $A2_PID)"
print_colored $GREEN "  A2完整录制已启动 (含/clock+/tf) (PID: $BAG_RECORD_PID)"
# 启动Planner延迟测量
print_colored $BLUE "启动Planner延迟测量 (monotonic)..."
(cd "$SCRIPT_DIR" && python3 planner_latency_analyzer.py --config "$CONFIG_FILE") &
PLANNER_PID=$!
print_colored $GREEN "  Planner延迟分析器已启动 (PID: $PLANNER_PID)"

# 启动B实验 (智能跟踪误差测量) - 单调时钟 + Frenet版本
print_colored $BLUE "启动B实验 (智能Frenet误差测量)..."
(cd "$SCRIPT_DIR" && python3 intelligent_tracking_error_measurer.py --config "$CONFIG_FILE") &
B_ERROR_PID=$!
print_colored $GREEN "  B实验智能数据收集器已启动 (PID: $B_ERROR_PID)"

print_header "单调时钟版智能数据收集监控"
print_colored $GREEN "所有验证实验节点正在运行!"
print_colored $YELLOW "单调时钟版特性:"
echo "  ✓ 统一时间基准: 所有延迟测量使用 time.monotonic_ns()"
echo "  ✓ ROS时间解耦: 测量节点显式禁用 use_sim_time"
echo "  ✓ 完整延迟链: R2V + Planner + V2R 三段式测量"
echo "  ✓ Frenet纵向误差: 基于轨迹投影的精确误差计算"
echo "  ✓ 自动点云录制: A2保真度验证的完整数据链"
echo "  ✓ 智能基线检测: 自动识别直线恒速段进行基线分析"
echo ""
echo "  在此终端按Ctrl+C停止实验并触发自动分析"

print_colored $BLUE "\n监控实验进程... 按Ctrl+C停止"

# 监控所有进程
while true; do
    failed_pids=""
    for pid in $A1_PID $A2_PID $PLANNER_PID $B_ERROR_PID $BAG_RECORD_PID; do
        if [ ! -z "$pid" ] && ! kill -0 $pid 2>/dev/null; then
            failed_pids="$failed_pids $pid"
        fi
    done
    
    if [ ! -z "$failed_pids" ]; then
        print_colored $RED "实验进程意外停止 (PIDs:$failed_pids)"
        print_colored $YELLOW "继续监控其余进程..."
    fi
    
    sleep 5
done