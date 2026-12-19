# 车辆同步与位姿控制改造提案

本文记录备选设计。当前 R2V 默认保留 CARLA 物理，具体行为见[项目说明](../../../docs/README.md)。

一、world_launcher.py 修改指南
- 目标
  - 将 CARLA 世界强制配置为“固定步长 + 同步模式”，且无论地图是否已加载，都要明确应用相同设置，避免继承旧状态导致不一致。
- 现状问题
  - 仅在新加载地图时设置 fixed_delta_seconds，且 synchronous_mode 被注释；已在目标地图时返回，不再 apply_settings，可能沿用旧设置（异步/不同步长）。
- 设计逻辑
  - 始终在获取到 world 之后，统一设置：
    - settings.synchronous_mode = True
    - settings.fixed_delta_seconds = 1.0 / AGENT_FRAME_RATE
    - world.apply_settings(settings)
  - 如需要 Traffic Manager（TM），也要设置 tm.set_synchronous_mode(True)，避免 TM 参与者与世界不同步。
- 具体改动步骤
  1) 在 load_world 中，无论“地图已存在/刚加载”，都执行同一段 apply_settings 逻辑：
     - 获取 settings = world.get_settings()
     - settings.synchronous_mode = True
     - settings.fixed_delta_seconds = 1.0 / self.frame_rate
     - world.apply_settings(settings)
  2) 可选：若存在 Traffic Manager，设置为同步：
     - tm = self.client.get_trafficmanager(int(os.environ.get("TRAFFIC_MANAGER_PORT", "8000")))
     - tm.set_synchronous_mode(True)
  3) 为了可重复性，打印当前设置，便于日志核对。
- 伪代码/修改片段
  - 在世界对象 self.world 确认后立刻加入：
    - settings = self.world.get_settings()
    - settings.synchronous_mode = True
    - settings.fixed_delta_seconds = 1.0 / self.frame_rate
    - self.world.apply_settings(settings)
    - 可选 TM 同步如上
- 注意事项
  - 如果有其它同步客户端未消费 tick，world.tick 会阻塞；确保只有你的主循环驱动或所有同步客户端都跟随。
  - 若之后在 pygame 中按键 C 触发的 autopilot 分支也会动同步设置，建议去除那里的设置变更，避免反复切换。
- 验收点
  - 启动后打印的 world.get_settings() 显示 synchronous_mode=True，fixed_delta_seconds 符合 AGENT_FRAME_RATE。
  - 主循环调用 world.tick() 时稳定推进，每秒帧数与 fixed_delta_seconds 一致。

二、test_vehicle_launcher.py 修改指南（Ego 脚本外层：生成车 + 主循环）
- 目标
  - 完全绕开车辆物理引擎与施控：车辆位姿由“外部真实车位姿”驱动，CARLA 仅负责渲染与传感器；主循环保持同步 tick。
- 现状问题
  - EgoVehicleHandler 默认 set_simulate_physics(True)；EgoVehicleLoop.tick_agent 会在非 pygame 模式下 apply_control(ego_action)。
  - pygame 按键 C 会切换 autopilot 并修改同步设置，与你的“固定同步世界”策略冲突。
- 设计逻辑
  - 新增“旁路物理模式”开关，如环境变量 BYPASS_VEHICLE_PHYSICS=true（或 CONTROL_MODE=external_pose）。
  - 在旁路模式下：
    - 关闭自车物理：ego.set_simulate_physics(False)
    - 主循环不再 apply_control（丢弃 agent 返回的控制）
    - 禁用 pygame 的 autopilot 切换逻辑（避免再次改变 world 设置或让 TM 接管）
- 具体改动步骤
  1) 增加环境变量判断
     - BYPASS = os.getenv("BYPASS_VEHICLE_PHYSICS", "false").lower() == "true"
  2) EgoVehicleHandler.__init__
     - 在拿到 self.ego_vehicle 后，若 BYPASS 为真：self.ego_vehicle.set_simulate_physics(False)
     - 保持 setup_sensors(...) 不变（传感器仍需工作）
  3) EgoVehicleLoop.tick_agent
     - 现有逻辑中，调用 self.agent() 后：
       - 原：如果 CONTROL_MODE != "pygame" 则 self.ego_vehicle.apply_control(ego_action)
       - 改：若 BYPASS 为真，不调用 apply_control；否则沿用原逻辑
     - world.tick() 仍在末尾调用（由 world_launcher 的同步设置保证这是“推进一步”）
  4) EgoVehicleTerminal（pygame）
     - 若 BYPASS 为真，屏蔽 C/P 键对应的 autopilot 开关分支，或直接在事件处理时忽略这些键
     - 仍可保留窗口显示（相机拼接）功能
- 伪代码/修改片段
  - BYPASS 环境开关解析
  - Handler 中 set_simulate_physics(False) 条件调用
  - Loop 中 if not BYPASS: apply_control(...)
  - Terminal 中 if BYPASS: 忽略 K_c/K_p 分支
- 注意事项
  - 不要在任何地方对 Ego 车辆调用 set_autopilot(True) 或 TrafficManager 接管。
  - 仍需保留 world.tick() 驱动帧推进。
- 验收点
  - 运行时车辆不再因控制指令移动，只因外部位姿 set_transform 而瞬时更新位置/朝向。
  - 不按 C 时，世界仍保持 synchronous_mode，不被 pygame 分支重置。

三、AutonomousAgent（EgoVehicleInit）修改指南
- 目标
  - 在每帧 tick 前，用“外部系统提供的真实车位姿”覆盖 Ego 车辆的 transform；不再依赖 CARLA 物理速度。
  - 使用“外部位姿差分”或“外部速度话题”来发布 Odometry/VelocityReport/heading_rate，保证下游（Autoware）收到正确运动状态。
  - 修正频率门控，统一使用仿真时钟。
- 现状问题
  - run_step 中仍以 CARLA 物理状态发布速度/角速度（get_velocity/get_angular_velocity），关闭物理后会恒 0。
  - 发布的 Clock 在 {topic_base}/clock，很多节点默认订阅 /clock。
  - 频率门控用 timedelta.microseconds，超过1秒会计算错误。
- 设计逻辑
  - 新增订阅“外部位姿”话题（如 /real_world/follow_adtruck/transformed_with_covariance，类型 PoseWithCovarianceStamped）。
  - 回调仅“缓存最新位姿”，不直接 set_transform（避免与 tick 时序错位）。
  - 在 run_step(...) 开头，先读取“最新外部位姿缓存”，转换为 CARLA Transform，调用 ego.set_transform(...)，使下一帧按此位姿渲染。
  - 速度/航向率采用“已应用的外部位姿”做差分（或直接使用外部速度话题）。
- 具体改动步骤
  1) 新增配置
     - EXTERNAL_POSE_TOPIC（默认 /real_world/follow_adtruck/transformed_with_covariance）
     - 可选：EXTERNAL_VEL_TOPIC（若外部直接提供速度）
  2) 在 setup/init_subscribers 中新增订阅
     - self.external_pose_lock = threading.Lock()
     - self.latest_external_pose = None
     - self.latest_external_pose_stamp = None  // 可用 ROS Header.stamp 或接收时刻
     - 订阅 QoS depth=1，回调仅缓存：
       - with lock: 保存 data、时间戳
  3) 在 run_step(self, input_data, timestamp) 的“最开头”插入：
     - with lock 读取最新 pose（若 None 则跳过）
     - 转 CARLA Transform：
       - 优先使用你已有 trans.ros_pose_to_carla_transform(pose)；若你之前手工做过轴翻转（y 取负、yaw 取反），确保与 trans 实现一致
     - ego = self.get_ego_vehicle(); ego.set_transform(carla_transform)
     - 记录本次“应用到 CARLA 的位姿”和仿真时间，用于下一帧差分：
       - self.last_applied_pose = 当前外部位姿（用 CARLA 或 ROS 坐标系都行，但要一致）
       - self.last_applied_stamp = 当前 CARLA 仿真时间戳（timestamp）
  4) 替换 publish_odometry/publish_can 中速度来源
     - 不再使用 ego.get_velocity()/get_angular_velocity()
     - 若有外部速度话题，直接用；否则用 self.last_applied_pose 与上次的差值计算：
       - Δt = fixed_delta_seconds（或使用 CARLA timestamp 差）
       - 平移速度：vx = Δs / Δt（建议投影到车辆前向方向，或直接用平面速度）
       - 航向率：yaw_rate = Δyaw / Δt（注意角度归一化到 [-pi, pi]）
       - 将 vx、yaw_rate 写入：
         - Odometry.twist.twist.linear.x
         - Odometry.twist.twist.angular.z
         - VelocityReport.longitudinal_velocity
         - VelocityReport.heading_rate
     - IMU 如需使用：
       - orientation 仍可用车辆姿态（set_transform 后即可）
       - angular_velocity.z 可用 yaw_rate；线加速度可置 0 或来自外部 IMU
  5) 修正频率门控
     - checkFrequency 改为使用 total_seconds():
       - time_delta = (datetime.datetime.now() - prev_time).total_seconds()
       - if time_delta < 1.0/target_freq: return True
  6) 统一仿真时钟
     - 建议将 Clock 发布到 /clock，且让相关节点 use_sim_time=true
     - header.stamp 继续用 CARLA timestamp（你已有逻辑）
- 伪代码/修改片段
  - 回调缓存外部位姿：
    - def on_external_pose(msg):
      - with lock: self.latest_external_pose = msg.pose.pose; self.latest_external_pose_stamp = msg.header.stamp
  - run_step 开头：
    - with lock: pose = self.latest_external_pose
    - if pose: T = trans.ros_pose_to_carla_transform(pose); ego.set_transform(T); 记录 last_applied_pose/时间
  - 速度差分：
    - if last_applied_pose 存在：计算 Δx, Δy, Δyaw，除以 Δt 得 vx/ yaw_rate
    - 写入 Odom/VelocityReport
- 注意事项
  - 外部位姿频率可能低于仿真频率：若本帧无新位姿，就重复使用上一帧的“已应用位姿”，速度差分会变为 0；可后续加入插值/预测。
  - z 高度可能导致穿地/悬空，可根据地图高度做轻微偏置。
  - 保留 on_auto_vehicle_control_callback 不会有害，但主循环不会 apply_control；请在注释中注明“控制被旁路，回调仅保留兼容性”。
- 验收点
  - 每帧 tick 前均调用 ego.set_transform，车辆镜头与点云反映外部位姿。
  - Odometry/VelocityReport 中速度与航向率符合外部运动（而非 0）。
  - 传感器频率按门控生效（修正后无 >1s 时出错），Clock 在 /clock。

四、全局一致性与配置建议
- 环境变量示例
  - CONTROL_MODE=autoware
  - BYPASS_VEHICLE_PHYSICS=true
  - EXTERNAL_POSE_TOPIC=/real_world/follow_adtruck/transformed_with_covariance
  - AGENT_FRAME_RATE=20（或你希望的值）
  - 使用 ROS 仿真时钟：所有相关节点设置 use_sim_time=true
- 坐标系一致性
  - 确认 trans.ros_pose_to_carla_transform 的轴/符号与之前手工转换一致（y 取负、yaw 取反等），避免不同模块不一致。
- 端到端时序
  - 世界同步 + 固定步长 ← world_launcher
  - 每帧 run_step 开头 set_transform（驱动下一帧传感器）← EgoVehicleInit
  - 不施控，不启用 autopilot/TM ← test_vehicle_launcher 调整

如需，我可以在此基础上生成对应的最小补丁代码段，便于直接粘贴到你的三份文件中。