# B 时延分段与误差基线设计

> 本方案的 RTT/2 是早期链路估算。当前 [CAMEL V2 回执](../../_Sys/car/v2r/readme.md)未测量车轮的物理响应。

一、实验目标

- 主目标
  - 量化系统端到端总时延 ΔT_total，并分解为三段：ΔT_total = ΔT_R2V + ΔT_planner + ΔT_V2R。
    - ΔT_R2V：真实→虚拟链路延迟（Information Age），复用实验A1的 R2V 结果。
    - ΔT_planner：ADS 内部规划器处理延迟（输入→输出）。
    - ΔT_V2R：虚拟→真实链路延迟（决策到执行），基于串口+nRF链路的 RTT/2。
- 次目标（误差基线）
  - 在直线恒速 v 的简单场景下，验证理论纵向误差 v·ΔT_total 与实测纵向跟踪误差的一致性，建立基线。

- 结论口径
  - 所有运行时延用单调时钟（monotonic）计算或用同一侧的相对时间戳（PC 侧日志），避免跨时域误差。
  - ΔT_R2V 直接取 A1 的统计；ΔT_V2R 用 IntegratedControlPublisher 生成的 timing_log.csv 中 CMD_SENT_BY_NRF 的 delay_ms/2；ΔT_planner 来自规划器黑盒测量（可选白盒）。
  - 报告总时延构成的堆叠条图、各分量统计（mean/median/std/p95/p99）及 B4 的理论–实测对比图。

二、实验原理

- 分段定义与信号
  - ΔT_R2V：地面真值 T2 到定位输出的上一阶段感知/融合可见性，已在 A1 中用因果配对（T2→T3→T4）测得 r2v_total_latency_ms。
  - ΔT_planner：规划输入（定位 Odom）到规划输出（Trajectory）之间的处理与调度开销。黑盒用“输入回调到输出回调发布”的单调时钟差；白盒可在规划器内部用 steady clock 打点。
  - ΔT_V2R：PC 发出控制命令到 Arduino 经 nRF 发出无线帧并在 PC 收到 ACK 的往返时间 RTT，取单向近似 RTT/2。你现有代码已在 PC 收到 CMD_SENT_BY_NRF 时记录 delay_ms（以 PC 相对毫秒计），可直接使用。

- 纵向误差基线（B4）
  - 在 v 近似恒定、路径近似直线的条件下，理论纵向误差 Error_long_theory ≈ v · ΔT_total。
  - 实测误差用 Frenet 投影得到车辆的 s_vehicle，与理论 s_ref=v·t 的差值 longitudinal_error_m 比对。

三、方法（仪器化方案）

- 数据源与话题
  - 规划输入（T_in）：/localization/kinematic_state（nav_msgs/Odometry，40 Hz）
  - 规划输出（T_out）：/planning/scenario_planning/trajectory（Autoware Trajectory）
  - 控制链路日志：IntegratedControlPublisher 生成的 logs/timing_log_*.csv
  - 参考轨迹：同上 Trajectory（用于 Frenet 投影）
  - 跟踪位姿：/localization/kinematic_state（Odometry），或兼容 PoseWithCovarianceStamped

- 节点与脚本
  - PlannerLatencyAnalyzer（ROS2 节点，黑盒）：订阅 Odom 与 Trajectory，用 time.monotonic_ns() 计算 ΔT_planner。
  - IntelligentTrackingErrorMeasurer（ROS2 节点）：订阅 Odom+Trajectory，单调时钟计时、Frenet 投影输出 tracking_error_*.csv。
  - V2RLatencyAnalyzer（离线脚本）：基于 timing_log.csv 的 CMD_SENT_BY_NRF 的 delay_ms/2 输出 v2r_latency_*.csv。
  - ExperimentBAnalyzer（离线脚本）：整合 A1 的 R2V、Planner（测得或估算）、V2R，计算 ΔT_total 与 B4，对外输出图表/报告/JSON。

- 统一时基与单位
  - 规划器延迟与跟踪误差时间轴使用系统单调时钟；V2R 使用 PC 相对毫秒日志 delay_ms，内部换算为 ms。
  - 所有延迟的统计以毫秒（ms）输出；误差以米（m）输出。

四、操作步骤（Runbook）

1) 环境准备

- 启动 CARLA/仿真或实车环境，确保定位与规划话题可用：
  - /localization/kinematic_state（Odometry）
  - /planning/scenario_planning/trajectory（Trajectory）
- 启动控制链路节点 IntegratedControlPublisher（你的既有实现），确保 logs/timing_log_*.csv 正在生成。

2) 采集（在线运行）

- 启动 PlannerLatencyAnalyzer：
  - 示例（默认使用 Odometry 作为输入）：
    - python3 Validation/B_latency_baseline/planner_latency_analyzer.py
  - 关键参数（可通过 ROS 参数覆盖）：
    - planning_input_topic=/localization/kinematic_state
    - planning_input_type=Odometry
    - planning_output_topic=/planning/scenario_planning/trajectory
    - correlation_window_ms=200
- 启动 IntelligentTrackingErrorMeasurer：
  - python3 Validation/B_latency_baseline/intelligent_tracking_error_measurer.py
  - 关键参数：
    - pose_topic=/localization/kinematic_state
    - pose_type=Odometry
    - trajectory_topic=/planning/scenario_planning/trajectory
    - target_velocity_ms=0.5（可改为你的测试速度）
- 正常运行场景 2—10 分钟，保证有直线恒速片段。

3) 离线分析

- 生成 V2R CSV：
  - python3 Validation/B_latency_baseline/v2r_latency_analyzer.py ../../_Sys/logs/timing_log_YYYYmmdd_HHMMSS.csv --outdir Validation/B_latency_baseline/data
- 运行综合分析（B3+B4）：
  - python3 Validation/B_latency_baseline/experiment_b_analyzer.py <A1_r2v.csv> Validation/B_latency_baseline/data/tracking_error_*.csv --v2r-csv Validation/B_latency_baseline/data/v2r_latency_*.csv --planner-csv Validation/B_latency_baseline/data/planner_timing_*.csv --show-plots
- 输出将生成在 Validation/B_latency_baseline/results/experiment_b_YYYYmmdd_HHMMSS/ 下：
  - stacked_latency.png（端到端延迟构成堆叠条）
  - error_timeseries.png（纵向误差时间序列与理论带宽）
  - results.json、report.md

五、代码解释（逻辑/流程/设计/使用）

- PlannerLatencyAnalyzer（黑盒）
  - 输入回调到输出回调的单调时钟差为 ΔT_planner；采用“上一条输入匹配下一条输出且 t_out≥t_in”的因果匹配，窗口默认 200 ms。
  - CSV 包含 in/out 的 header.stamp（诊断用）、monotonic_ns 与 delay_ms、valid 标识。
  - 可按需缩小关联窗口、提升精度；如需算法纯耗时，建议在规划器内部加入 steady_clock 打点（白盒）。

- IntelligentTrackingErrorMeasurer（B4 数据源）
  - 以 system monotonic 为 t0，elapsed_time_s = (now − t0)。
  - Frenet 线段投影计算 s_vehicle；理论 s_ref = v*t；输出 longitudinal_error_m = s_vehicle − s_ref。
  - 自动检测“直线+恒速”并标注 test_active；只要订阅到 Odom 与 Trajectory 即可工作。

- V2RLatencyAnalyzer（基于日志 delay_ms/2）
  - 读取 timing_log.csv，筛选 event_type=CMD_SENT_BY_NRF 且 delay_ms ∈ [1, 500] ms。
  - 计算 v2r_latency_ms = delay_ms/2，输出逐条 CSV 与统计 JSON。
  - 不改 Arduino 代码；不做事件匹配；直接使用你的 PC 侧 delay_ms。

- ExperimentBAnalyzer（整合）
  - 读取 A1 的 r2v_total_latency_ms 统计作为 ΔT_R2V。
  - 读取 Planner（测得或估算）与 V2R 统计，计算总时延均值与近似带宽（p5—p95）。
  - B4：从 tracking_error.csv 获取 longitudinal_error_m 时间序列；以理论 v·ΔT_total 的均值和 [p5,p95] 带宽对比实测均值，并出图。

六、预期结果与判据

- 延迟分量（典型参考）
  - ΔT_R2V（复用 A1）：P50 ≈ 20—40 ms，P95 ≲ 70—90 ms，P99 ≲ 90—120 ms（依系统负载）。
  - ΔT_planner（黑盒）：P50 ≈ 5—20 ms，P95 ≲ 30—60 ms。
  - ΔT_V2R（基于串口+nRF）：均值常见 5—30 ms，P95 ≲ 50—80 ms（与空口环境相关）。
- 端到端（Total = R2V + Planner + V2R）
  - P99 < 150 ms（良好）；< 100 ms（优秀）。
- B4 一致性
  - 实测纵向误差均值与理论 v·ΔT_total 的一致性比 0.7—1.3 为可接受，优化后目标 0.9—1.1。
  - 时序图上，实测序列应大体落在理论带宽 [v·p5, v·p95] 附近。

七、常见问题与排查

- V2R 统计缺样或异常大
  - 检查 timing_log.csv 是否存在 CMD_SENT_BY_NRF；确认 delay_ms 合理（1—500 ms）。
  - 若空口干扰大，可暂时增加 rtt_max_ms 过滤上限或远离强干扰源。
- Planner 匹配率偏低
  - 窗口过小或话题不一致；适当增大 correlation_window_ms（如 300 ms），确认输入为 /localization/kinematic_state。
- B4 直线段不足
  - 提高测试时长或保证有足够直线恒速片段；可放宽 direction_var_deg_max 或速度阈值。

八、可扩展实验（可选）

- ΔT_planner 白盒版本：在规划器输入处与发布前加入 steady_clock 打点，输出诊断话题；以对比黑盒与算法纯耗时。
- 纵向误差带宽严谨化：用 ΔT_total 的分位数组合生成不确定性带宽，对比不同网络/射频设置对带宽的影响。
- 控制栈闭环扩展：将 ΔT_total 与轨迹跟踪控制周期/相位关系进行频域分析（Bode 近似），评估可稳定工作速度上限。

九、归档/回归

- 将本次实验的：
  - data：v2r_latency_*.csv、planner_timing_*.csv、tracking_error_*.csv
  - results：stacked_latency.png、error_timeseries.png、results.json、report.md
  - 运行配置（话题、窗口/阈值）
- 归档到以日期命名的目录，作为回归基线；系统或参数变更后复测比对。

备注

- 本实验不要求改动 Arduino 代码；V2R 直接使用 PC 侧日志 delay_ms/2。
- 与实验A1的衔接：R2V 直接复用 A1 输出的 r2v_total_latency_ms；确保同一会话/场景下的数据时段一致。
- 依赖：
  - ROS 2（与你的运行环境一致）
  - Python：pandas、numpy、matplotlib（已在脚本中使用）
- 若需要我把上述四个脚本按你现有目录打包成可执行的 ROS2 包（含 launch 与参数 YAML），告诉我你的 ROS 发行版即可。