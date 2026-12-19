# 沙盘验证实验设计

本文记录各实验的设计假设与预期输出。当前采集步骤见[场景测试指南](../_integrated_scenario_test/docs/README.md)。时钟对齐与无线回执口径见[时延分析](../Case/CE_2_latency_cte_analysis/guideline.md)。

- [A1 传感器时延](A_1_sensor_latency/desgin_valided.md)
- [A2 与 CE1 定位保真度](A_2_visual_location_error/design.md)
- [B 跟踪基线](B_latency_baseline/readme.md)与[A1、B 联合采集方案](A1_B_online_design.md)
- [F 执行器辨识](F_acator/readme.md)

一、总体概览

- 实验目标
  - 实验A：验证强制状态同步的时效性与保真度（A.1 延迟/吞吐、A.2 自洽性）。
  - 实验B：测量关键延迟分量与稳定性，并量化其对基线纵向跟踪误差的影响。
- 主流程脚本
  - run_validation_experiments.sh：总控/编排脚本（主流程）。启动采集节点，监控进程，Ctrl+C 后自动执行分析。
- 辅助流程脚本
  - a2_bag_recorder.sh：A2在线阶段的虚拟点云与相关话题录制。
  - a2_offline_analysis.sh：A2离线回放与分析（回放bag，录NDT输出，执行保真度分析）。
  - v2r_latency_analyzer.py：PC控制器时序日志的V2R延迟分析（RTT/2，改进匹配版）。
  - analyze_timing_data.py：A1延迟数据的统计与可视化分析。
  - experiment_b_analyzer.py：B实验综合分析（R2V复用A1、V2R来自V2R分析器、纵向误差来自智能测量器）。
- 可选增强脚本
  - latency_chain_analyzer.py：外部观测法测量ΔT_planner（规划器输入到输出的处理延迟），可加入主流程以替代估算。

二、时间基准与关键约定

- 延迟测量一律使用“PC单调时钟”time.monotonic_ns() 采样消息到达时间，确保不受 /clock（sim_time）、NTP 回拨和系统时区影响。
- ROS header.stamp 仅作为诊断字段（可写入CSV做调试对比，不参与延迟计算）。
- 仿真与算法模块可继续使用 use_sim_time；但测量节点（A1、智能跟踪误差、规划器延迟测量）应显式禁用 use_sim_time 或彻底避免调用 node.get_clock().now()。
- 所有topic、阈值、话题名建议统一从 config.yaml 读取，避免脚本内硬编码。

三、配置文件 config.yaml（要点）

- topics
  - ground_truth: 真值位姿话题
  - virtual_lidar: 虚拟LiDAR点云话题
  - ndt_output: NDT定位输出
  - carla_sync: T1/T2同步事件（TimeReference）
  - planning_output: 参考/规划输出轨迹（Frenet s/投影用）
- experiment_a1.parameters
  - correlation_window_ns：事件关联窗口
  - cleanup_threshold_ns：清理过期条目阈值
  - stats_report_interval_s：统计打印间隔
- experiment_b.intelligent_detection
  - 直线判定阈值、目标速度、容差等
- file_management
  - data/logs/results 目录等

四、主流程脚本 run_validation_experiments.sh

- 作用
  - 启动采集节点：A1（时效性）、A2（真值录制）、B（智能跟踪误差）。
  - 监控各PID健康；Ctrl+C 触发自动分析：V2R分析、A1分析、B综合分析。
- 启动关系（主→子进程）
  - run_validation_experiments.sh
    - python3 log_recorder_node.py（A1时效性）
    - python3 ground_truth_recorder.py（A2真值）
    - python3 intelligent_tracking_error_measurer.py（B跟踪误差）
    - 可选：python3 latency_chain_analyzer.py（增强版ΔT_planner）
- 数据流向（高层）
  - A1：T1/T2（TimeReference）→ log_recorder_node 记录；虚拟LiDAR（virtual_lidar）与NDT输出（ndt_output）→ log_recorder_node 记录；输出 data/r2v_timing_data_*.csv。
  - A2：真值位姿（ground_truth）→ ground_truth_recorder → data/ground_truth_poses_*.csv。
  - B：NDT输出（ndt_output）与规划轨迹（planning_output）→ intelligent_tracking_error_measurer → data/tracking_error_*.csv。
  - 结束后：
    - v2r_latency_analyzer：读取 ../_Sys/log/timing_log_*.csv → data/v2r_latency_*.csv。
    - analyze_timing_data：读取 data/r2v_timing_data_*.csv → results/analysis_*。
    - experiment_b_analyzer：读取 r2v/v2r/tracking_error → results/experiment_b_*。
- 运行步骤（在线）
  1) 确认 config.yaml 配置与话题一致，ROS 2 环境已source。
  2) bash run_validation_experiments.sh
  3) 正常进行VIL/导航任务若干分钟（系统自动采集）。
  4) Ctrl+C 停止采集，自动进行V2R分析、A1分析、B分析。
  5) 结果位置：
     - A1：results/analysis_YYYYMMDD_HHMMSS
     - B：results/experiment_b_YYYYMMDD_HHMMSS
     - V2R：data/v2r_latency_*.csv（统计打印在控制台）

五、实验A.1：时效性与吞吐量验证

- 脚本：log_recorder_node.py（LatencyLogRecorderNode）
- 方法（统一PC时间域）
  - T1/T2：订阅 carla_sync（TimeReference），以PC接收时间为T1_ns，并用消息内原始Δ（t2_original−t1_original）估算PC域的T2_ns。
  - T3：订阅虚拟LiDAR点云。以PC接收时间作为T3_ns（header.stamp仅做诊断）。
  - T4：订阅NDT输出。以PC接收时间作为T4_ns（header.stamp仅做诊断与T3关联补偿）。
  - 事件关联：在相关窗口（correlation_window_ns）内，以“最近邻 + header一致性惩罚”的策略匹配 T3→T1，再匹配 NDT输出→T3，确保T1<T2<T3<T4。
- 输出CSV（已与analyze_timing_data.py对齐）
  - data/r2v_timing_data_*.csv
  - 字段：T1_ns/T2_ns/T3_ns/T4_ns、Render_Latency_ms、NDT_Processing_Latency_ms、Total_Pipeline_Latency_ms、Sequence_Valid 等
- 分析：python3 analyze_timing_data.py data/r2v_timing_data_*.csv
  - 产出统计（均值、P95、P99、std）、直方图、CDF、对比图等
  - 关键判据（示例）：ΔT_render 均值显著小于真值系统周期；ΔT_pipeline P99 < 20 ms（按你平台目标）

六、实验A.2：保真度与自洽性验证

- 在线录制（建议，便于离线重放）
  - 脚本：a2_bag_recorder.sh
  - 建议录制话题：
    - /sensing/lidar/concatenated/pointcloud（虚拟LiDAR）
    - /real_world/follow_adtruck/transformed_with_covariance（真值）
    - /clock（若 online 使用sim_time）
    - /tf /tf_static（若NDT依赖TF链）
- 离线回放与NDT输出采集
  - 你将自行启动NDT（加载同一地图、同一frame），并播放bag。
  - 脚本：a2_offline_analysis.sh <bag_dir>
    - 启动 offline_ndt_recorder.py 订阅离线NDT输出（topic与类型建议在config中可配）
    - ros2 bag play <bag_dir>（必要时回放/clock）
    - 结束后得到 data/offline_ndt_poses_*.csv
- 保真度分析
  - 脚本：analyze_fidelity_data.py ground_truth_poses_*.csv offline_ndt_poses_*.csv
  - 指标：平移误差（mm级）、旋转误差（yaw均值<0.1°）
  - 输出：JSON统计、图像（时间序列/分布/空间热图）、报告（results/fidelity_analysis_*）

七、实验B：延迟特性与基线跟踪误差

- 第一部分：关键延迟分解与稳定性
  - R2V：复用A1（Total_Pipeline_Latency_ms）。
  - V2R：v2r_latency_analyzer.py 读取 ../_Sys/log/timing_log_*.csv
    - 自动识别时间单位，改进最近邻匹配，输出 data/v2r_latency_*.csv
  - Planner（两种模式）
    - 简化模式：先估算（如20 ms）或忽略（不推荐）
    - 增强模式（推荐）：latency_chain_analyzer.py
      - 规划输入（如 /localization/kinematic_state）到达PC时间 t_in_pc_ns
      - 规划输出（/planning/scenario_planning/trajectory）到达PC时间 t_out_pc_ns
      - ΔT_planner = (t_out − t_in)/1e6 ms（在相关窗口内配对）
      - 输出 data/latency_chain_*.csv（planner_delay_ms等）
    - 可将其引入B综合分析（若 experiment_b_analyzer 目前不接受planner_csv，可先单独统计均值替换估算）
  - 合成 ΔT_total = ΔT_R2V + ΔT_planner + ΔT_V2R 并做统计
  - 展示：延迟分析表、CDF、堆叠条形图（R2V/Planner/V2R占比）
- 第二部分：延迟对纵向误差的影响（基线）
  - 数据采集：intelligent_tracking_error_measurer.py
    - 输入：NDT输出（ndt_output）、参考轨迹（planning_output）
    - 直线检测（方向变化小、速度近似恒定）
    - Frenet纵向误差：将车辆当前位置投影到轨迹得到 s_vehicle_proj；计算参考 s_ref(t)（有time_from_start则插值，无则 v_target×elapsed_time）；longitudinal_error_m = s_vehicle_proj − s_ref(t)
    - 输出：data/tracking_error_*.csv（含 longitudinal_error_m、elapsed_time_s、test_active、target_velocity_ms）
  - 分析：experiment_b_analyzer.py r2v_timing_csv v2r_csv tracking_error_csv
    - 理论值：Error_long_theory = target_velocity_ms × mean(ΔT_total)
    - 实测均值：mean(Error_long_actual | test_active==True)
    - 贴合度：两者应高度一致（建议±20%以内）；抖动 std 也可用 v × std(ΔT_total) 预估做对比
    - 图：Error_long_actual 时间序列 vs 水平线 Error_long_theory；误差直方图
- 运行步骤（在线）
  1) 运行主脚本：bash run_validation_experiments.sh
  2) 进行正常导航；系统自动检测直线段并记录test_active
  3) Ctrl+C 后自动分析（A1、V2R、B）
  4) 可选：单独启动 latency_chain_analyzer.py 获取ΔT_planner实测，并纳入B分析
- 关键判据
  - V2R均值与抖动远低于控制周期
  - ΔT_total较小且稳定，分布无长尾
  - Error_long_actual_mean ≈ v × ΔT_total（直观贴合）

八、可选增强：ΔT_planner（latency_chain_analyzer）快速接入

- 启动（与主流程并行）
  - 在 run_validation_experiments.sh 中追加一行：
    - (cd "$SCRIPT_DIR" && python3 latency_chain_analyzer.py) & 记录 PID
- 前提
  - 规划输入：/localization/kinematic_state（或你规划器真正的输入）
  - 规划输出：/planning/scenario_planning/trajectory（与你使用的轨迹话题一致）
- 输出
  - data/latency_chain_*.csv：记录 r2v_delay_ms、planner_delay_ms、total_r2v_planner_ms 等
- 使用
  - 取 planner_delay_ms 的均值/P95/P99 替代估算值，参与 ΔT_total 计算；并在B报告中绘制堆叠条形图

九、文件与目录约定

- data/
  - r2v_timing_data_*.csv（A1）
  - ground_truth_poses_*.csv（A2）
  - offline_ndt_poses_*.csv（A2离线）
  - v2r_latency_*.csv（V2R）
  - tracking_error_*.csv（B纵向误差）
  - latency_chain_*.csv（可选ΔT_planner）
- results/
  - analysis_*（A1统计与图）
  - fidelity_analysis_*（A2统计/图/报告）
  - experiment_b_*（B统计/图/报告）
- logs/：运行日志
- bags/：A2录制bag

十、完整“Happy Path”操作手册

- A1+A2（在线）+B（在线）
  1) 确认 config.yaml 配置；确保测量节点用 PC单调时钟。
  2) 开启主流程：bash run_validation_experiments.sh
  3) 运行VIL/导航，观察终端统计（A1成功关联率、智能基线状态）。
  4) 结束：Ctrl+C，自动执行V2R、A1、B分析，记录结果路径。
- A2（离线重定位与保真度）
  1) 在线阶段：bash a2_bag_recorder.sh（录制点云、/clock、tf、真值）
  2) 离线阶段：启动NDT（加载一致map/frames），ros2 bag play <bag_dir>（带/clock），运行 offline_ndt_recorder.py。
  3) 结束后：python3 analyze_fidelity_data.py ground_truth_poses_*.csv offline_ndt_poses_*.csv，查看results/fidelity_analysis_*。
- B增强（ΔT_planner）
  1) 与主流程并行启动 latency_chain_analyzer.py
  2) 用其planner_delay_ms均值替代估算，更新 ΔT_total 与B报告（可在 experiment_b_analyzer 扩展或手动记入）。

十一、故障排查与自检

- A1分析报“缺列/0有效记录”
  - 检查 r2v_timing_data_*.csv 表头是否与 analyze_timing_data.py一致；
  - 检查时间基准：确保使用 time.monotonic_ns()，未受/clock影响；
  - 调大 correlation_window_ns（如从50ms到100ms），避免错过关联。
- V2R分析“无匹配/匹配率低”
  - 检查 ../_Sys/log/timing_log_*.csv 是否存在、列名 event_type/pc_time 是否正确；
  - 确认 pc_time 单位自动识别打印正确；适当扩大匹配窗口。
- A2离线“无NDT输出”
  - 确认离线时 /clock 与 /tf 有回放；
  - 确认NDT订阅了正确类型/话题，map与frame一致。
- B纵向误差“不贴近理论值”
  - 检查Frenet s：是否“投影+时间对齐”而非“累计里程差”；
  - 确认使用 ΔT_total 的“均值”（或窗口内均值）进行对比；
  - 确认 test_active 时段为直线+恒速。
- 结果门槛自检
  - A1：ΔT_pipeline P99 符合预期，渲染均值显著低于真值周期；
  - A2：平移误差均值毫米级、yaw均值<0.1°；
  - B：Error_long_actual_mean ≈ v × ΔT_total，V2R抖动远低于控制周期。

十二、扩展建议（可后续加入）

- 在所有分析CSV中附加“header_stamp_ns”作为诊断列（不参与计算）。
- 将 latency_chain_analyzer 的输出纳入 experiment_b_analyzer 的输入参数（planner_csv）实现“全自动堆叠图”。
- 直线检测用圆统计（resultant vector length R）替代“方向方差”，阈值更稳定。
- 在报告中加入自动“质量门控判定”（PASS/FAIL）与指标阈值可配化。

至此，你可以用本手册完成 A/B 两组实验的端到端复现：谁是主流程（run_validation_experiments.sh）、各采集/分析脚本如何串联、数据如何在各节点间流动、每一步如何启动与落盘、如何检查质量门槛与排障。只要遵循“测量节点统一PC单调时钟 + A2离线NDT可用 + Frenet纵向误差正确计算”三项关键约束，实验结论即可达到“可信、可复现、可审计”的发布标准。