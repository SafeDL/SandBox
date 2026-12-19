以下为“实验 A2：视觉定位误差（虚拟 LiDAR 保真度）”的完整方案，参考你在 A1 中的组织与粒度，包含目标、指标定义、话题与频率、数据采集（在线/离线）、脚本与目录、配置、分析产物、验收标准与检查清单等。

一、实验目的与结论口径
- 目的
  - 度量虚拟 LiDAR 支撑的定位在空间上的保真度与自洽性。
  - 对比 actual path（真值）、在线 NDT path 与离线 NDT path 的差异，验证离线回放可重现性。
- 结论口径
  - 以 GT 为基准，分别计算 Online NDT 与 Offline NDT 的平移/航向误差统计，并输出顶视图路径对比图（actual vs online vs offline）。
  - 输出路径长度及与 GT 的差值，辅助判断漂移。
  - 给出 PASS/FAIL 评估（阈值可在 config.yaml 中配置）。

二、测量对象与指标定义
- 测量对象
  - T4 定位输出：/localization/kinematic_state（nav_msgs/Odometry，40 Hz）
  - GT 真值：/real_world/follow_adtruck/transformed_with_covariance（PoseWithCovarianceStamped，频率依系统）
  - LiDAR 点云：/sensing/lidar/concatenated/pointcloud（20 Hz，用于离线回放）
- 指标定义（均以 GT 为基准）
  - Translation Error（m）：sqrt((x_ndt−x_gt)^2 + (y_ndt−y_gt)^2 + (z_ndt−z_gt)^2)
  - Yaw Error（deg）：normalize(yaw_ndt−yaw_gt) 到 [−180°, 180°] 后取绝对值
  - Rotation Error（deg）：三轴角误差的欧氏范数
  - 路径长度（m）：轨迹相邻点的弧长累积
  - 对齐率（%）：asof 对齐后有效配对数 / 源条目数
- 典型频率假设
  - T3 点云：20 Hz（中值周期≈50 ms）
  - T4 Odom：40 Hz（中值周期≈25 ms）

三、系统与话题清单
- 必需话题（在线阶段）
  - /real_world/follow_adtruck/transformed_with_covariance（GT）
  - /localization/kinematic_state（nav_msgs/Odometry，在线 NDT）
  - /sensing/lidar/concatenated/pointcloud（LiDAR，用于离线回放）
- 建议附加（提升离线可重现性）
  - /tf、/tf_static
  - /sensing/imu/imu（若定位依赖 IMU）
  - 其他定位依赖（里程计/轮速等）
- 离线回放阶段
  - 回放至少包含 LiDAR；若定位节点依赖 IMU/TF，请同时回放。
  - 定位栈需 use_sim_time=true。

四、目录组织与产物命名
- 目录（与你现有一致）
  - Validation/A_2_visual_location_error/
    - data/ ground_truth_poses_*.csv, online_ndt_poses_*.csv, offline_ndt_poses_*.csv
    - bags/ a2_lidar_data_YYYYmmdd_HHMMSS/
    - logs/ 录制与回放日志
    - ground_truth_recorder.py, online_ndt_recorder.py, offline_ndt_recorder.py
    - a2_bag_recorder_plus.sh（在线录制扩展脚本）
    - a2_offline_replay.sh（离线回放与生成 offline NDT CSV）
    - analyze_fidelity_data.py（增强版：三轨迹对比）
    - config_manager.py, config.yaml（A2 配置）
- A1 保持不变（A_1_sensor_latency/）。
- 额外入口：Validation/start_A1_A2_online.sh（同步启动 A1+线上 A2 录制）。

五、配置文件（A2/config.yaml 示例）
把下列内容保存为 Validation/A_2_visual_location_error/config.yaml（供 analyze_fidelity_data.py 使用）。

```yaml
file_management:
  file_naming:
    timestamp_format: "%Y%m%d_%H%M%S"

directories:
  results: "results"

visualization:
  style: "default"
  color_palette: "husl"
  figure_size: [16, 12]
  font_size: 12
  enable_grid: true
  grid_alpha: 0.3
  dpi: 300

a2:
  parameters:
    alignment_tolerance_windows_ms: [10, 50, 100, 200]
    min_alignment_rate_percent: 50
    outlier_removal_enabled: true
    outlier_iqr_factor: 1.5

  quality_thresholds:
    # 根据你的期望精度调整：以下是“高保真仿真”的参考阈值
    translation_mean_mm: 5
    translation_p99_mm: 20
    translation_std_mm: 10
    yaw_mean_deg: 0.10
    yaw_p95_deg: 0.50
```

六、在线阶段流程（数据采集）
- 目标：同时获得
  - GT 轨迹 CSV（actual path）
  - 在线 NDT 轨迹 CSV（online ndt path）
  - 回放用 bag（LiDAR/TF/IMU 等）
- 启动方式（二选一）
  1) 单独跑 A2 在线录制
     - 进入 Validation/A_2_visual_location_error
     - 运行:
       - chmod +x a2_bag_recorder_plus.sh
       - ./a2_bag_recorder_plus.sh --include-tf --include-imu --imu-topic /sensing/imu/imu --extra-topics "/clock"
     - 输出：
       - bags/a2_lidar_data_YYYYmmdd_HHMMSS/
       - data/ground_truth_poses_*.csv
       - data/online_ndt_poses_*.csv
  2) 同步启动 A1 + A2（推荐）
     - 进入 Validation
     - 运行:
       - chmod +x start_A1_A2_online.sh
       - ./start_A1_A2_online.sh --include-tf --include-imu --imu-topic /sensing/imu/imu --extra-topics "/clock" --duration 600
     - 同时产生 A1 的时延 CSV 与 A2 的三类产物（少其中的 offline）。

七、离线阶段流程（回放并生成 offline NDT）
- 目标：用在线录到的 bag 驱动定位栈，记录“离线 NDT 轨迹 CSV”（offline ndt path）。
- 步骤
  - 确保定位栈运行，use_sim_time=true，能消费回放话题（PointCloud2/IMU/TF…）。
  - 在 A_2_visual_location_error 目录下运行：
    - 新增脚本 a2_offline_replay.sh（下面提供），它仅启动 offline_ndt_recorder 并回放 bag。
  - 得到 data/offline_ndt_poses_*.csv。

a) a2_offline_replay.sh 脚本
保存为 Validation/A_2_visual_location_error/a2_offline_replay.sh，并 chmod +x。

```bash
#!/bin/bash
# 离线回放：播放 bag 生成 offline NDT CSV；不再录真值
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
  echo "用法: $0 <bag_dir> [--t4-topic /localization/kinematic_state] [--rate 1.0]"
  exit 1
}

[ $# -lt 1 ] && usage
BAG_DIR="$1"; shift

T4_TOPIC="/localization/kinematic_state"
RATE="1.0"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --t4-topic) T4_TOPIC="$2"; shift 2 ;;
    --rate) RATE="$2"; shift 2 ;;
    *) echo "未知参数: $1"; usage ;;
  esac
done

[ ! -d "$BAG_DIR" ] && { echo "错误: Bag 目录不存在: $BAG_DIR"; exit 1; }

echo "启动离线 NDT 记录器 (topic=$T4_TOPIC, nav_msgs/Odometry)..."
( cd "$SCRIPT_DIR" && T4_TYPE=Odometry T4_TOPIC="$T4_TOPIC" python3 offline_ndt_recorder.py ) &
REC_PID=$!

sleep 2

echo "回放 Bag: $BAG_DIR"
ros2 bag play "$BAG_DIR" --rate "$RATE" --loop false

sleep 2
kill $REC_PID 2>/dev/null || true
wait $REC_PID 2>/dev/null || true

OFF_CSV=$(ls -t "$SCRIPT_DIR/data/offline_ndt_poses_"*.csv 2>/dev/null | head -1 || true)
[ -z "$OFF_CSV" ] && { echo "错误: 未生成 offline NDT CSV"; exit 1; }
echo "离线 NDT CSV: $OFF_CSV"
```

八、分析流程与产物
- 脚本：Validation/A_2_visual_location_error/analyze_fidelity_data.py（增强版，已支持三轨迹）
- 运行示例
  - cd Validation/A_2_visual_location_error
  - python3 analyze_fidelity_data.py data/ground_truth_poses_A.csv data/offline_ndt_poses_B.csv --online-ndt-csv data/online_ndt_poses_C.csv --config config.yaml
- 主要输出（results/fidelity_analysis_YYYYmmdd_HHMMSS/）
  - fidelity_statistics_*.json：误差统计（GT vs Online、GT vs Offline）+ 对齐率 + 路径长度
  - fidelity_error_analysis_*.png：误差随时间与分布、空间误差图等
  - path_comparison_*.png：actual、online ndt、offline ndt 的顶视图同图对比
  - fidelity_report_*.md：摘要报告（含质量评估 PASS/FAIL）

九、质量评估与阈值（可在 config.yaml 配置）
- 建议初值（高保真场景）
  - Translation mean < 5 mm
  - Translation P99 < 20 mm
  - Translation std < 10 mm
  - Yaw mean < 0.10 deg
  - Yaw P95 < 0.50 deg
- 说明
  - 若你的 GT 和 NDT 坐标严格一致（仿真域完美重合），上述阈值合理；
  - 若存在轻微坐标或噪声差异，可适当放宽（例如 mean < 20 mm、P99 < 50 mm）。

十、验收标准（建议）
- 对齐率（GT vs Online、GT vs Offline）≥ 80%
- GT vs Online：
  - Translation mean ≤ 阈值；P99 ≤ 阈值；Yaw mean、Yaw P95 满足阈值
- GT vs Offline：
  - 指标不劣于 Online 显著水平（例如 mean 增幅 < 30%，P99 增幅 < 30%）
- 路径对比图：
  - 三轨迹基本重合，无明显漂移、错位或闭环异常
- 路径长度 Δ：
  - |length(NDT) − length(GT)| / length(GT) ≤ 2%（可按需调整）

十一、同步启动 A1 与 A2（在线阶段）
- 在 Validation 目录下，使用 start_A1_A2_online.sh（前面已提供）
  - ./start_A1_A2_online.sh --include-tf --include-imu --imu-topic /sensing/imu/imu --extra-topics "/clock" --duration 600
- 确认 A1 配置（A_1_sensor_latency/config.yaml）
  - topics.ndt_msg_type: "Odometry"
  - topics.ndt_output: "/localization/kinematic_state"
  - topics.lidar_input: 20 Hz 点云
  - 窗口 render_max_ns≈70ms，ndt_max_ns≈60ms（20/40 模式）

十二、故障排查
- 离线无 /localization/kinematic_state 输出
  - 定位栈是否运行且 use_sim_time=true
  - bag 是否含必需输入（PointCloud2、TF/IMU 等）
  - 回放时钟是否在流动（ros2 bag play 会发 /clock）
- 对齐率低
  - 检查 CSV 时间戳域是否来自 header.stamp
  - 调大 alignment_tolerance_windows_ms（如添加 300ms）
  - 检查 GT、NDT 坐标是否为同一 frame（map）
- 路径图比例失真
  - 图已强制等比例显示；若仍异常，检查单位与坐标轴范围
- 误差异常大
  - 检查离线与在线使用的地图/初始位姿是否一致
  - 检查 IMU/TF 是否齐备；缺失易放大误差与抖动

十三、复现实验的最小命令集
- 在线采集（仅 A2）
  - cd Validation/A_2_visual_location_error
  - ./a2_bag_recorder_plus.sh --include-tf --include-imu --extra-topics "/clock" --duration 300
- 或在线采集（A1 + A2 同步）
  - cd Validation
  - ./start_A1_A2_online.sh --include-tf --include-imu --extra-topics "/clock" --duration 300
- 离线回放并生成 offline NDT
  - cd Validation/A_2_visual_location_error
  - ./a2_offline_replay.sh bags/a2_lidar_data_YYYYmmdd_HHMMSS
- 三轨迹对比分析
  - python3 analyze_fidelity_data.py data/ground_truth_poses_*.csv data/offline_ndt_poses_*.csv --online-ndt-csv data/online_ndt_poses_*.csv --config config.yaml

十四、依赖与环境
- ROS 2（与你线上一致的发行版）
- Python 3 包（在 A_2_visual_location_error/requirements.txt 中列出，例如 pandas, numpy, matplotlib, seaborn, transforms3d, scipy）
- 确保 online/offline 使用相同地图、参数与坐标系

备注
- /localization/kinematic_state 的消息类型为 nav_msgs/Odometry（已按此实现离线/在线 recorder）。
- 若前端同时发布 nav_msgs/Path，你可在录包时额外录入 /path，分析时叠加 Path 曲线作肉眼比对；当前方案已通过 CSV 轨迹生成对比图，等价且更通用。

以上方案与 A1 的结构一致：明确目标/指标→话题与频率→采集与回放→脚本与配置→分析产物→验收标准→检查清单。你可直接落地运行；若需要我把 a2_offline_replay.sh 也生成到你的仓库并联调配置，告诉我当前机子的依赖/路径即可。