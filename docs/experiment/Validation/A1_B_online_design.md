# A1 与 B 联合采集方案

本文保留早期录制方案和脚本草稿。现有[联合采集脚本](../../../experiment/Validation/start_A1_B_online.sh)和[场景主控](../_integrated_scenario_test/README.md)分别提供独立与交互式入口。

结论
- 可同步的范围（在线阶段）
  - A1 必需：T2/T3/T4 时延记录节点（Recorder）+ 你的 Updater（向 CARLA set_transform）
  - B 必需：IntegratedControlPublisher（控制链路，产出 timing_log.csv）、PlannerLatencyAnalyzer、IntelligentTrackingErrorMeasurer
  - 可选同时录包（给 A2 用）：LiDAR/TF/IMU 等，以及在线 GT/Online NDT CSV
- 需事后单独做的
  - A2 的离线回放（生成 Offline NDT CSV）
  - B 的 V2R 离线统计（v2r_latency_analyzer.py）
  - A1/A2/B 的离线分析与出图/出报告

最小同步录制清单（一次上线跑齐 A+B）
- 必需进程
  - A1 Recorder：log_recorder_node.py（订阅 TimeReference、PointCloud2、/localization/kinematic_state）
  - A1 Updater：你的强制刷新节点（产生 T2）
  - B 控制链路：IntegratedControlPublisher（你的现有实现，生成 logs/timing_log_*.csv）
  - B 规划器延迟：planner_latency_analyzer.py（Odometry→Trajectory）
  - B 跟踪误差：intelligent_tracking_error_measurer.py（Odometry+Trajectory，输出 tracking_error_*.csv）
- 可选进程（建议一起开，利于复盘）
  - A2 在线采集：ground_truth_recorder.py、online_ndt_recorder.py
  - ros2 bag record：LiDAR/TF/IMU 等（供 A2 离线回放与交叉验证）

同步运行的资源与相互影响
- 这些采集/分析节点都是只读订阅+写 CSV，CPU/I/O 占用很低，通常不会对 A1 的 T2/T3/T4 时延造成可见影响。
- 建议将 Python 日志级别调到 INFO 或 WARN，并将 CSV/Bag 写到 NVMe 磁盘，进一步降低干扰。

一键同步脚本（A1+B，含可选一键带上 A2 录制）
放置位置建议：Validation/start_A1_B_online.sh，赋权 chmod +x。

```bash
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
```

如何把一次“同步会话”产物用于 A/B 分析
- A1 分析（你已有）：读取 A1 的 timing CSV，得到 R2V 相关统计（r2v_total_latency_ms 等）。
- B 的 V2R 分析（会后离线跑）：
  - python3 Validation/B_latency_baseline/v2r_latency_analyzer.py logs/timing_log_*.csv --outdir Validation/B_latency_baseline/data
- B 的综合分析（ΔT_total 分解 + B4 基线）：
  - python3 Validation/B_latency_baseline/experiment_b_analyzer.py <A1_r2v.csv> Validation/B_latency_baseline/data/tracking_error_*.csv --v2r-csv Validation/B_latency_baseline/data/v2r_latency_*.csv --planner-csv Validation/B_latency_baseline/data/planner_timing_*.csv --show-plots
- 如需 A2：离线回放脚本（a2_offline_replay.sh）单独跑，随后用 analyze_fidelity_data.py 做三轨迹对比。

建议的最小“同时在线采集”配置
- 话题与类型统一（与新版 A 对齐）
  - 定位输出：/localization/kinematic_state（nav_msgs/Odometry）
  - 规划输出：/planning/scenario_planning/trajectory（Autoware Trajectory）
  - LiDAR：/sensing/lidar/concatenated/pointcloud（20 Hz）
- 参数建议
  - A1 Recorder 窗口：render_max_ns≈70–200ms、ndt_max_ns≈60–200ms（按现场调）
  - PlannerLatencyAnalyzer 关联窗口：correlation_window_ms≈200
  - TrackingError：target_velocity_ms≈0.5（与测试速度一致）
- 日志/IO
  - 将 logs 与 data 写 NVMe；Python 日志设 INFO/WARN；确保磁盘剩余空间充足

小结
- 实验 A 和 B 的在线阶段可高度同步：一次运行即可同时收集 A1 的 T2/T3/T4 时延链路数据、B 的 Planner/V2R/跟踪误差数据；可选还同时为 A2 录包。
- 离线工作（A2 回放、B 的 V2R 统计与综合分析）放到会后分别执行即可。这样最少只跑一遍场景，就能得到 A+B 所需的全部原始数据。