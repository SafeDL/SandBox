# CARLA 与 Autoware 严格同步评测方案

本提案以不修改 Autoware 的方式设计逐帧时延与空间误差测量。相关资料包括 [Tick 管理方案](new_design_extral_files_1.md)和[改造清单](change_list.md)。默认启动链见[项目说明](../docs/README.md)。

一、目标与范围
- 总体目标
  - 构建一个对 Autoware 零修改、可严格锁步（lock-step）的 CARLA-HIL 测试环境。
  - 建立可加、可复验的时序度量体系（逐帧 latency 分解）与空间误差分解体系（CTE 及其归因）。
  - 输出 E2E 性能评估（CTE 指标）、分模块测评、以及对 E2E 表现的可解释归因。
- 范围与边界
  - SUT（System Under Test）定义：Autoware 软件栈及其 ROS I/O 接口。SUT 不包含 CARLA 本体、外部真值系统（Tracker）、重定时器、Tick Governor、Bridge 门控与时钟服务。
  - 环境：单机运行（CARLA、Autoware、Bridge、Governor 同机），使用统一 steady_clock；如需多机，采用 PTP/Chrony 并声明对时误差。
  - 传感器模型：优先使用 CARLA 同步渲染（瞬时曝光语义）。滚动快门/扫描周期差异在威胁效度中声明。

二、方法论
- 两套时间
  - sim_time：仿真时间，CARLA fixed_delta_seconds 离散递增。用于几何/轨迹对齐与消息 Header.stamp。
  - wall-time：主机稳态单调时钟（steady_clock）。用于所有 latency 计量、对时与日志。
- 锁步模型（因果保证）
  - 每帧 k 的流程：R2V 重定时 → apply_transform → world.tick → 传感器发布 → 等待首条“响应本帧”的命令 → 应用命令 → 下一帧。
  - Bridge/ Governor 通过“单帧在途门控”保证：无命令不前进下一帧，确保输入-输出因果绑定。
- R2V 重定时（retiming）
  - Tracker 异步源通过 ZOH/FOH/预测生成 tick 对齐的 pose_k。
  - 显式度量 AoI_R2V（信息时新度）与 E_interp（重定时误差/上界）并单列入账。
- Latency 分段与口径
  - E2E 口径（含外部环节）：用于物理闭环解释与对 GT 的一致性验证。
  - SUT-only 口径（剔除外部环节）：用于评价与优化被测软件栈。
- 空间误差分解
  - CTE_total：X vs Γ；CTE_planning：L vs Γ；CTE_exec_raw：X vs L；CTE_exec_aligned：时间对齐后 X vs L（剥离纯滞后）。
- 物理闭环验证
  - 近恒速、低曲率段：e_long_pred ≈ v · ΔT_total 与 Frenet 纵向误差逐帧/统计一致。

三、技术路线
- 阶段 1：严格同步架构搭建（CARLA 同步 + Governor + Bridge 门控 + /clock 服务）
- 阶段 2：R2V 重定时器实现（ZOH/FOH/预测，伴随 AoI/E_interp）
- 阶段 3：全链路埋点与日志体系（统一 wall-time、seq、双时间戳）
- 阶段 4：时序与空间误差计算、闭环验证、自洽性校验
- 阶段 5：注入实验与灵敏度分析（R2V/V2R 延迟注入），模块归因
- 阶段 6：报告与可复现实验资产发布

四、系统架构与实现逻辑
- 组件
  - CARLA（synchronous_mode + fixed_delta_seconds）
  - Tick Governor（锁步调度与 /clock 发布者）
  - R2V Retimer（异步 GT → tick 对齐 pose_k）
  - Bridge Gatekeeper（传感器发布/命令门控与时间戳规范）
  - Autoware（SUT，use_sim_time=true，零改）
  - Logger/Tracer（ros2_tracing/LTTng + 自定义日志器）
  - 可选：Sidecar 观察器（只读监听，辅助配对与统计）
- 帧级时序（k）
  - Retimer 产出 pose_k（附 t_src_used、mode、AoI、E_interp_est）
  - Governor: apply_transform(ego, pose_k) [+ set_target_velocity/ang_vel 可选] → world.tick() → 得到 sim_time=t_k、seq=k
  - Bridge 发布传感器消息（Header.stamp=t_k、seq=k、source_stamp_wall、bridge_tx_wall）
  - 等待 Autoware 首条“stamp ≥ t_k”的控制命令（记录 t_cmd_pub_wall），超时降级（保持/安全停）
  - Governor 应用该命令（t_cmd_apply_wall），再允许下一帧
  - 记录 t_tick_wall(k)、t_tick_wall(k+1)、Autoware 侧回调时刻等

五、具体实现细节
- 时间与戳
  - 所有 ROS 消息：Header.stamp=sim_time（t_k）；另加自定义字段：
    - msg.seq=k
    - msg.source_stamp_wall（源采样 wall-time，如 tracker/相机）
    - msg.bridge_tx_wall / msg.bridge_rx_wall
  - Logger 统一 steady_clock；多进程共享时钟基准。
- QoS 与门控
  - QoS：Reliable，KEEP_LAST 深度 ≥ 2×帧率×最大往返延迟；禁止历史补发干扰。
  - Bridge 门控：每次仅放行一帧输入给 Autoware；下一帧必须等待命令应用后发布。
  - 命令采样规则：对帧 k，取 Autoware 发布的第一条 Header.stamp ≥ t_k 的命令，视为响应本帧。
- Retimer 算法
  - ZOH：零阶保持；易引入滞后，E_interp 上界 |Δx|≤v_max·Δt、|Δθ|≤ω_max·Δt。
  - FOH：线性插值；延迟 δ_ret≈半采样周期；E_interp 上界 ≈ 0.5·a_max·Δt^2。
  - 预测：恒速/常加速度或卡尔曼滤波；零等待但有预测误差；记录预测视距 Δt_pred。
  - 输出：pose_k、t_src_used、mode、AoI_R2V、E_interp_est/upper_bound。
- 执行“生效时刻”
  - 仿真：t_cmd_apply_wall（命令应用到 CARLA），效果可在下一个 t_tick_wall(k+1) 观察。
  - 实车：t_act_onset_wall（IMU/编码器/电流边沿检测），优先用于 V2R 度量。
- Tick Governor 伪代码
  - for k in 0..:
    - pose_k, meta = retimer.query(t_k)
    - carla.apply_transform(ego, pose_k) [+ set_target_velocity/ang_vel]
    - t_tick(k) = world.tick()
    - bridge.publish_sensors(seq=k, stamp=t_k, meta)
    - cmd = wait_first_cmd_with_stamp_ge(t_k, deadline)
    - if !cmd: cmd = hold_or_safe_stop()
    - apply_cmd(cmd); log t_cmd_apply
- 资源与系统配置
  - CPU 绑核、性能模式；关闭省电/频率缩放；合适的线程优先级。
  - 若多机：PTP/Chrony；记录对时误差作为不确定度项。
- 物理一致性与限制
  - 若频繁 set_transform，IMU/动力学一致性可能受影响；若评 IMU，请同时设置速度/角速或改用动力学控制模式；论文中声明适用范围。

六、时序与误差指标
- 记录点（wall-time，逐帧 seq=k）
  - t_src_trk_wall(k_used)：tracker 源采样（GT 节点）
  - t_set_wall(k)：apply_transform（Governor）
  - t_tick_wall(k)、t_tick_wall(k+1)：tick 完成（Governor/Bridge）
  - t_sense_bridge_tx_wall(k)：传感器发布（Bridge）
  - t_sense_aw_rx_wall(k)：传感器接收（Autoware 订阅回调）
  - t_plan_start/end_wall(k)：规划/控制回调起止（ros2_tracing，可选）
  - t_cmd_pub_wall(k)：命令发布（Autoware）
  - t_cmd_bridge_rx_wall(k)：命令接收（Bridge）
  - t_cmd_apply_wall(k)：命令应用（Governor/车端）
  - t_act_onset_wall(k)：实车执行起始（车端）
- Latency（E2E 口径，用于物理解释）
  - ΔT_R2V^E2E(k) = t_sense_aw_rx_wall(k) − t_src_trk_wall(k_used)
  - ΔT_Planner(k) = t_cmd_pub_wall(k) − t_sense_aw_rx_wall(k)
  - ΔT_V2R_net(k) = t_cmd_apply_wall(k) − t_cmd_pub_wall(k)
  - ΔT_effect_sim(k) = t_tick_wall(k+1) − t_cmd_apply_wall(k)（可计入 ΔT_pace）
  - 实车替代：ΔT_V2R_phys(k) = t_act_onset_wall(k) − t_cmd_pub_wall(k)
  - ΔT_total_sim(k) = t_tick_wall(k+1) − t_src_trk_wall(k_used)
- Latency（SUT-only 口径，用于软件考核）
  - ΔT_R2V^SUT(k) = t_sense_aw_rx_wall(k) − t_sense_bridge_tx_wall(k)
  - ΔT_Planner(k) 同上
  - ΔT_V2R^SUT(k) = t_cmd_bridge_rx_wall(k) − t_cmd_pub_wall(k)
- AoI 与节拍
  - AoI_R2V(k) = t_tick_wall(k) − t_src_trk_wall(k_used)
  - ΔT_pace(k) = t_tick_wall(k+1) − max{t_cmd_apply_wall(k), t_tick_wall(k)}
- 空间误差与归因
  - CTE_total(k+1) = d_perp(X(k+1), Γ)
  - CTE_planning(k) = d_perp(L(k), Γ)
  - CTE_exec_raw(k+1) = d_perp(X(k+1), L(k))
  - CTE_exec_aligned(k+1) = d_perp(X(k+1), shift(L(k), ΔT_total(k)))
  - e_long_pred(k+1) = v(k) · ΔT_total(k)；e_long_actual(k+1) = Frenet 纵向误差

七、验证方案（方法正确性与物理一致性）
- 同步性与因果性
  - 帧生命周期闭合率=100%（每帧输入→有输出命令→有应用→下一帧）
  - 无乱序/跳号；命令采样规则命中率≈100%
- 可加性自洽
  - |ΔT_total − (ΔT_R2V + ΔT_Planner + ΔT_V2R_net + ΔT_effect/ΔT_pace)| < ε（ε 由时间戳分辨率与对时误差界定）
- 物理闭环
  - 在低曲率、近恒速段：e_long_pred vs e_long_actual 的 RMSE、相关系数、斜率（接近 1）
- Retimer 影响可控
  - 报告 AoI_R2V 分布与 E_interp 上界，证明其相对 CTE 的影响次要或给出可解释上界

八、测试方案（覆盖、应力与归因）
- 测试矩阵
  - 速度：低/中/高（例如 2/5/10 m/s）
  - 曲率：直线/缓弯/急弯
  - 帧率：CARLA tick 10/20/50 Hz；Tracker 频率 50 Hz 固定
  - Retimer：ZOH/FOH/预测（卡尔曼）
  - Governor 节拍：RTF≈1 与 RTF>1
  - QoS：不同 depth、deadline、reliability 组合
  - 负载：CPU 干扰（背景负载 0%、50%、80%）
- 指标与合格线（示例）
  - 同步与自洽：闭合率=100%，自洽误差中位 < 1 ms，P95 < 3 ms
  - 延迟分布：ΔT_Planner 中位与 P95，ΔT_V2R_net 中位与 P95，AoI_R2V 中位与 P95
  - 误差：CTE_total/CTE_planning/CTE_exec_{raw,aligned} 的均值、P95；e_long_pred vs actual 的 R≥0.9、斜率 0.9–1.1
  - 稳定性：丢帧率<0.1%，超时率<0.1%
- 干预/灵敏度试验
  - R2V 注入延迟：在重定时器/Bridge 上加时间戳门控队列，注入 0/50/100/150 ms（记录实际注入分布）
  - V2R 注入延迟：在 cmd 应用前门控，注入相同等级
  - 输出：d(CTE_exec_raw)/d(ΔT_R2V)、d(CTE_exec_raw)/d(ΔT_V2R) 的斜率与置信区间
- 回放/隔离
  - 固定输入回放评估 Autoware 规划一致性与耗时稳定性；与在线结果对比，讨论通信/调度差异

九、威胁效度与风险缓解
- set_transform 的物理一致性：若需评 IMU/动力学，改为动力学驱动或同步设置速度/角速；声明不评 IMU 时的适用性
- 传感器时域差异：滚动快门/扫描周期与 CARLA 模型差异；列为威胁并量级化其可能影响
- 对时误差：单机 steady_clock 基本可忽略；多机 PTP 残余 100 μs–1 ms，作为不确定度项加入
- ROS2/DDS 抖动：通过 QoS、深度与去历史补发控制；监控丢帧与重传
- 系统负载：CPU 绑核与性能模式；在应力条件下单独报告指标退化
- Retimer 预测误差：记录 Δt_pred 分布与 E_interp 上界；对高动态场景进行保护阈值与降级策略

十、交付物
- 源码与配置
  - Tick Governor、R2V Retimer、Bridge Gatekeeper、Logger/Tracer 工程
  - ROS2 包与参数文件、QoS 配置、/clock 服务节点
- 工具与脚本
  - 数据记录与离线分析脚本（Python/Notebook）
  - 互相关/自洽性/闭环验证与图表生成
  - 延迟注入工具（时间戳门控队列）
- 数据资产
  - 典型场景 rosbag（含双时间戳与 seq）
  - 复现实验的配置快照（CARLA 地图、车辆、传感器、Autoware 参数）
- 文档
  - 快速开始（环境、依赖、启动顺序）
  - 指标定义与字段说明表（时间源、计算公式、适用域）
  - 测试报告模板与样例

十一、里程碑计划（示例）
- W1–W2：Governor/Bridge 门控与 /clock；CARLA 同步闭环跑通；自洽性粗验证
- W3：R2V Retimer（ZOH/FOH/预测）与 AoI/E_interp 输出；双时间戳规范
- W4：全链路日志与 ros2_tracing；SUT-only/E2E 两口径指标产出
- W5：闭环验证（v·ΔT vs e_long）、CTE 分解；基础报告
- W6：注入实验与灵敏度；应力/多配置测试矩阵
- W7：风险与边界验证；完善文档与复现实验资产
- W8：最终报告与论文撰写材料定稿

十二、成功判据
- 同步锁步：零修改 Autoware 前提下，因果配对与逐帧时序可加成立（自洽误差在 ms 级内）
- 可解释性：e_long_pred 与实际纵向误差高度一致（R≥0.9）
- 归因有效：注入实验中 CTE 对 ΔT_R2V/ΔT_V2R 的灵敏度单调、线性区间显著
- 稳定性：在标准测试矩阵中，CTE_total、ΔT_*、AoI 的统计指标达到预设阈值；丢帧/超时低

附：口径与归因对照（摘要）
- E2E 解释用 ΔT_total^E2E 与 AoI/E_interp；SUT 优化用 ΔT_*^SUT
- 纯滞后贡献 ≈ CTE_exec_raw − CTE_exec_aligned；动态跟踪/控制贡献 ≈ CTE_exec_aligned
- 纵向误差主要由 ΔT_total 主导；横向/航向误差与曲率/动态耦合增强，需通过分场景报告与回归/灵敏度分解呈现

该方案在不修改 Autoware 的前提下，将异步源（R2V）通过重定时与指标入账可控化，通过锁步握手构造逐帧因果链，提供可发表级别的时序-空间闭环验证与归因证据链。