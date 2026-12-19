# A1 传感器时延与匹配覆盖率

一、实验目标

- 主目标
  - 量化每次将 CARLA 车辆位姿用地面真值强制刷新（T2）后，到首帧 LiDAR 产出（T3）的渲染时延 T2→T3。
  - 量化该 LiDAR 帧被定位模块（优先 ndt_scan_matcher 输出）消费并产生定位输出（T4）的处理时延 T3→T4。
  - 量化端到端 T2→T4 总时延分布，并给出 P50/P90/P95/P99/Max。
- 次目标（覆盖度）
  - 覆盖率：有多少次强制刷新（T2）能在窗口内命中“首帧 LiDAR”（T3）。
  - 成功率：有多少次 T2→T3 对进一步命中“首个定位输出”（T4）。
- 结论口径
  - 用单调时钟（monotonic）计算运行时延；以“因果上一条/下一条”规则配对，避免跨时域误差。
  - T4建议选择 ndt_scan_matcher 的输出（而非 EKF 融合）以保持清晰因果链。若必须用 EKF，也沿用同一配对规则。

二、实验原理

- 因果链与匹配准则
  - T2：set_transform 调用后立即采样的单调时钟时刻，代表“动作提交给 CARLA”的真实本地时间。
  - T3：第一帧满足 t3_mono ≥ t2_mono 的 LiDAR 帧，即“动作被渲染后首帧可见”。
  - T4：第一条满足 t4_mono ≥ t3_mono 的定位输出（优选 ndt_pose/ndt_odom），即“该帧 LiDAR 被定位消化后的首个输出”。
- 预期分布
  - 异步模式下，T2→T3 受 LiDAR 采样相位影响，理论上在 [0, 1 个 LiDAR 周期] 内近似均匀分布，并叠加小量渲染/传输开销。
  - 同步模式（synchronous）下，T2→T3 基本稳定在 1 个 tick 内，分布更尖锐。
  - T3→T4 反映 NDT 处理管线的计算与调度开销，取决于匹配复杂度、CPU/GPU 资源、滤波与降采样参数等。
- 成功率口径
  - vs NDT（推荐）：应接近 100%（每条 NDT 都应追溯到某个 T3，再追溯到 T2）。
  - vs T2 覆盖（T2→T3 命中率）：应高于 95%（窗口 200ms 时）。
  - vs LiDAR：约等于 NDT/LiDAR 频率比（10/20≈50%），不建议用它评价好坏。

三、方法（仪器化方案）

- Updater 节点（强制刷新）
  - 每次 set_transform 成功后，用 time.monotonic_ns() 记录 T2。
  - 以 TimeReference 发布（header=输入位姿 T1，仅诊断；time_ref=单调时钟 T2；source 标注 clock=MONOTONIC）。
- Recorder 节点（采集与配对）
  - 订阅 TimeReference（T2）、LiDAR PointCloud2（T3）、NDT/EKF 输出（T4）。
  - 使用“因果上一条/下一条”匹配：
    - T2→T3：在 LiDAR 回调中，选择最近且不晚于本帧的上一条 T2（t3≥t2），并要求 t3−t2 ≤ render_max_ns。
    - T3→T4：在 NDT 回调中，选择最近且不晚于本条的上一条 T3（t4≥t3），并要求 t4−t3 ≤ ndt_max_ns。
  - 全部时延以单调时钟计算；header 仅用于诊断。
- Analysis 脚本
  - 读取 CSV，统一导出三类延时指标：Render（T2→T3）、NDT Processing（T3→T4）、Total（T2→T4）。
  - 输出统计（P50/P90/P95/P99/Max）、图表与评估结论。

四、操作步骤（Runbook）

1) 环境准备

- 启动 CARLA Server（建议 0.9.13+），确认 LiDAR 20 Hz，ndt_scan_matcher 输出 10 Hz。
- 启动 Autoware/定位栈，并确保订阅的 LiDAR 与 NDT 输出话题可用。

2) 节点与配置

- 启动 Updater（强制刷新 CARLA 车辆位姿）。关键参数：
  - 输入位姿话题（地面真值）：/real_world/follow_adtruck/transformed_with_covariance
  - 车辆 role_name：环境变量 VEHICLE_ROLE_NAME 或默认 pygame_adtruck
  - 每次 set_transform 成功后发布 /fsm_sandbox/timing/t1_t2（time_ref=单调时钟 T2）
- 启动 Recorder（时延记录）：
  - timing_sync: /fsm_sandbox/timing/t1_t2
  - lidar_input: /sensing/lidar/concatenated/pointcloud
  - ndt_output: 建议 /localization/pose_estimator/pose_with_covariance（或你的 ndt_pose/odometry）
  - ndt_msg_type: PoseWithCovarianceStamped（或 Odometry / PoseStamped）
  - render_max_ns: 200,000,000（200ms）
  - ndt_max_ns: 200,000,000（200ms）

3) 采集

- 正常运行场景 2–10 分钟，确保车辆持续以地面真值更新。Recorder 将连续写入 CSV（含 T2/T3/T4 单调时间与延时）。

4) 分析

- 运行分析脚本：python analysis_causal.py data/timing_t2_t3_t4_YYYYMMDD_HHMMSS.csv
- 查看输出的 JSON/报告/图表与阈值评估（可调 --total-p99 等）。

5) 判据

- 查看 T2→T3 的 P99 是否低于 1–2 个 LiDAR 周期；查看覆盖度与成功率是否达标（见“预期结果”）。

6) 归档/回归

- 保存 CSV 与报告，作为回归基线；变更参数/硬件后复测对比。

五、代码解释（逻辑/流程/设计/使用）

- Updater（carla_update_vehicle_handler.py）
  - 逻辑
    - 订阅地面真值 PoseWithCovarianceStamped → 坐标/朝向转换 → 阈值判断（减少无谓更新）→ ego.set_transform。
    - set_transform 成功后立即 t2_mono_ns = time.monotonic_ns()。
    - 发布 TimeReference：
      - header.stamp = 输入位姿的 header（T1，仅诊断）
      - time_ref = T2 的单调时钟（非 ROS 时钟）
      - source = "...;clock=MONOTONIC;v=2"
    - 以 50 Hz 施加刹车，避免物理引擎干扰。
  - 设计原理
    - 将“动作提交给 CARLA”的真实本地时间直接注入消息，避免跨时域换算误差。
    - 阈值/限频可控，避免向 CARLA 发送过量 set_transform。
  - 使用
    - 环境变量 VEHICLE_ROLE_NAME 指定车辆角色名。
    - 运行后检查 /fsm_sandbox/timing/t1_t2 是否有数据；source 字段应包含 clock=MONOTONIC。
- Recorder（log_recorder_node.py）
  - 数据结构
    - t2_queue：按时间递增存 T2（used=False）。
    - t23_pairs：已绑定的 T2→T3 对（等待 NDT）。
  - 流程
    - t1_t2_callback：接收 TimeReference，读取 time_ref 作为 T2 单调时钟入队。
    - lidar_callback：计算 t3_mono_ns，反向遍历 t2_queue，找上一条未用 T2（t3≥t2 且 Δ≤render_max），绑定为 T2→T3。
    - ndt_callback_*：计算 t4_mono_ns，反向遍历 t23_pairs，找上一条未用 T3（t4≥t3 且 Δ≤ndt_max），形成完整 T2→T3→T4 记录，写 CSV。
    - 定时清理过期项；定时打印统计（成功率与覆盖率）。
  - 设计原理
    - 纯因果匹配，避免将 T4 关联到“未来”的 T3；避免跨时域做差。
    - 窗口仅为健壮性边界（默认 200ms），可按实际收紧。
  - 使用
    - 修改 config.yaml 中的话题与消息类型；运行节点；检查日志中统计口径（vs NDT、vs T2 覆盖）。
- Analysis（analysis_causal.py）
  - 逻辑
    - 自动识别“causal”CSV（T2_mono_ns/T3_mono_ns/T4_mono_ns），计算 Render/NDT/Total 三类延时并统计 P50/P90/P95/P99/Max。
    - 生成直方图、箱线图、时间序列、CDF；输出评估结果。
  - 使用
    - python analysis_causal.py <csv> [--total-p99 100 --render-mean 50 --pipeline-std 30 --ndt-p95 20]
    - 输出到 results/analysis_YYYYMMDD_HHMMSS 下。

六、预期结果与判据

- 频率与成功率（在 LiDAR 20 Hz、NDT 10 Hz 下）
  - 成功率 vs NDT：≥ 95–100%（若 NDT 话题即 ndt_scan_matcher 输出）
  - 覆盖率 vs T2（命中首帧 LiDAR）：≥ 95%（render_max=200ms）
  - 成功率 vs LiDAR：≈ 50%（频率比的自然结果，不作为质量指标）
- 时延分布（异步模式常见数值，供参考）
  - Render（T2→T3）：P50 ≈ 10–25 ms，P95 ≲ 50 ms，P99 ≲ 60–70 ms
  - NDT Processing（T3→T4）：P50 ≈ 5–15 ms，P95 ≲ 20–30 ms，P99 ≲ 40–60 ms
  - Total（T2→T4）：P50 ≈ 20–40 ms，P95 ≲ 70–90 ms，P99 ≲ 90–120 ms
- 同步模式（CARLA synchronous）
  - Render（T2→T3）会集中在 1 tick，P99 可明显低于 1 个 LiDAR 周期。
- 通过/不通过判据（可按需调整）
  - Total P99 < 100 ms（良好），< 70–80 ms（优秀）
  - Render Mean < 50 ms
  - NDT Processing P95 < 20 ms
  - 覆盖率 vs T2 ≥ 95%

七、常见问题与排查

- T2→T3 偶发大于 1 个周期
  - 检查 CARLA 是否拥塞（GPU/CPU）、LiDAR sensor_tick、ROS QoS（sensor_data/reliable）、点云拼接/融合延迟。
  - 考虑同步模式或提高 LiDAR 线程优先级。
- T3→T4 偶发升高
  - 检查 NDT 参数（分辨率、体素、迭代上限）、输入点数、CPU 负载；若用 EKF 输出，IMU 传播会导致“首个受影响输出”的时间分布变化。
- 成功率 vs NDT 偏低
  - 多为话题不匹配/窗口过小；放宽 ndt_max 到 200 ms；确保订阅的是 ndt_scan_matcher 的输出，而非高频 EKF。
- Δheader 与 Δmono 不一致
  - 属正常（跨时域），只把 header 用作诊断，不做时延计算。

八、可扩展实验（可选）

- 选择 EKF 输出为 T4 重复实验，用同一方法比较“LiDAR 直接触发”与“IMU+EKF 传播”的时延特性。
- 端到端扩展：T4（定位）→ 地图/规划/控制的下一步可观测输出，评估下游链路附加时延。
- A/B 测试：不同 LiDAR 频率/分辨率/NDT 参数对时延和稳定性的影响。

备注

- 实验所需的 Updater/Recorder/Analysis 的完整代码你已拥有（上一轮已提供）。按本方案配置并运行，即可得到与目标一致的结论与报告。若你需要我把它们打包成一个可执行的 ROS2 包（含 launch 与 config），告诉我你的 ROS 发行版与话题清单，我可以整理成可直接 colcon 编译和 ros2 launch 的版本。