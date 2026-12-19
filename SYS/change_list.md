下面给你一份“严格同步架构改造清单”，按“是什么/为什么/怎么改”的格式列出。全部聚焦逻辑和操作，不给出代码实现细节，方便你据此在现有工程中逐项落地。

总览
- 改造目标：构建一个零修改 Autoware 的严格同步（lock-step）测试架构，让每一帧“输入→Autoware 产生命令→命令被应用→推进下一帧”形成单一因果链，并可对时延进行逐段可加的度量。
- 基本原则：
  - 只有一个“Tick 推进权”（Governor）；其它任何地方都不准 tick。
  - 单帧在途门控：上一帧未闭环，禁止发布下一帧传感器数据。
  - 两套时间：sim_time 用于所有消息 Header.stamp；wall-time 用于时延计量与日志。
  - 命令配对规则：把“第一条 stamp ≥ 本帧 sim_time 的控制指令”视为该帧响应。
  - SUT 定义：Autoware 软件栈（含 ROS I/O），其它（CARLA、Governor、Retimer）皆为测试夹具。

1) world_launcher.py：将 CARLA 固定步长+同步运行
- 是什么
  - 启用 CARLA 同步模式（synchronous_mode=True）和固定步长（fixed_delta_seconds=1/AGENT_FRAME_RATE）。
- 为什么
  - 同步模式让 world.tick() 成为唯一的帧边界，保证“每 tick 一帧”，是锁步的前提。
- 怎么改
  - 在加载地图后，对 world.settings 设置：
    - synchronous_mode=True
    - fixed_delta_seconds=1.0/AGENT_FRAME_RATE
  - 明确“此处为全局唯一配置”，后续任何模块不得再改世界设置。
  - 启动顺序中，先启动 world_launcher，让设置生效。

2) EgoVehicleLoop.tick_agent：交出 tick 与控制权
- 是什么
  - 取消在 Agent 循环中推进 world.tick()；取消在 Agent 内部直接 apply_control（控制命令的生效交给 Governor）。
- 为什么
  - 多处 tick 会破坏帧边界和因果；桥接直接 apply_control 会绕过“命令配对规则”，破坏“单帧在途门控”。
- 怎么改
  - tick_agent 只做两件事：读当前 snapshot 显示时间、驱动 agent.run_step 发布传感器；不推进 tick、不应用控制。
  - 若有任何“world().tick()”或“ego_vehicle.apply_control()”调用，移除或加条件开关（STRICT_SYNC=1 时禁用）。

3) EgoVehicleTerminal（pygame UI）：禁止改世界同步设置
- 是什么
  - 禁止 UI 热键（如 c/p）修改 world.synchronous_mode/fixed_delta_seconds 或 traffic_manager 同步模式。
- 为什么
  - 这些设置必须由 Governor 统一管理，避免并发改动破坏锁步。
- 怎么改
  - 引入环境开关 STRICT_SYNC=1 时，拦截 c/p 热键分支，不再执行任何 world.apply_settings 或 TM 同步设置。
  - UI 仍可用于可视化，但不干预同步配置。

4) EgoVehicleInit（ROS Agent）：仿真时钟与时间戳规范
- 是什么
  - 通过 /clock 向 Autoware 发布仿真时钟；所有发布的消息 Header.stamp 使用本帧 sim_time。
- 为什么
  - Autoware 需 use_sim_time 才能用仿真时间驱动；命令 stamp 必须与帧 sim_time 可比较，才能做“命令配对规则”。
- 怎么改
  - 将 clock 发布话题固定为 /clock（而非自定义前缀）。
  - run_step 内基于 CARLA 的 timestamp 组装 Clock 与所有消息 Header.stamp。
  - 确保 Autoware 启动参数 use_sim_time=true（在 Autoware 启动脚本/参数中设置）。

5) 新增“Tick Governor”进程（逻辑组件，不改 Autoware）
- 是什么
  - 一个独立的测试进程，承担三项唯一职责：
    - 推进 world.tick()（唯一 tick 权）
    - 实施“单帧在途门控”（未应用命令不发下一帧）
    - 依据“命令配对规则”选择/应用 Autoware 命令
- 为什么
  - 把时序权力集中到一个地方，建立起“输入→输出→应答→推进”的严格因果链，方便延迟度量与归因。
- 怎么改（逻辑）
  - 启动后检查并确认世界为同步+固定步长（若不符则设置）。
  - 帧循环：
    1) 推进 world.tick()，得到本帧 sim_time。
    2) 等待“第一条 stamp ≥ 本帧 sim_time”的 AckermannControlCommand（设置一个 deadline=1.0–1.5×fixed_dt）。
    3) 命令到达则转换为 VehicleControl；超时则使用“保持/轻刹车”安全策略。
    4) apply_control（命令在下一 tick 生效）。
    5) 返回步骤 1。
  - 注意：Bridge/Agent 不得再 tick 或 apply_control；Governor 是唯一生效点。

6) 单帧在途门控（Bridge 侧发布策略）
- 是什么
  - 确保 Autoware 在任意时刻只能看到“一帧最新的传感器输入”；在 Governor 未应用命令前不发布下一帧。
- 为什么
  - 避免 Autoware 内部积压多帧输入导致“命令响应帧”混淆，破坏因果配对。
- 怎么改（逻辑）
  - 在 Governor 上控制节拍：一帧 tick 完成后，Bridge 发布该帧所有传感器；随后等待命令并应用；再允许进入下一帧。
  - QoS 设置 Reliable + KEEP_LAST 有限深度，且消费端使用“只取最新帧”的策略。
  - 不做“历史补发”。

7) 命令配对规则
- 是什么
  - 将“第一条 Header.stamp ≥ 本帧 sim_time 的控制命令”视为本帧的响应命令。
- 为什么
  - 在零修改 Autoware 的前提下，用仿真时间戳实现稳定配对，避免引入自定义 seq。
- 怎么改（逻辑）
  - Governor 订阅控制话题（/control/command/control_cmd），维护一个最新命令缓存（及其 stamp）。
  - 每帧以 sim_time 为阈值，等待缓存里第一条满足“≥阈值”的命令；超时走降级。

8) R2V 重定时器（可选但推荐）
- 是什么
  - 处理外部 tracker 的异步位姿，输出与 tick 对齐的 ego pose（ZOH/FOH/预测）。
- 为什么
  - tracker 与 tick 不同频，引入 AoI 与插值/预测误差；需显式管理并入账，避免误归因到 SUT。
- 怎么改（逻辑）
  - 在 Governor 推进 tick 之前，从重定时器获取 pose_k（附 AoI、E_interp 标志），对 ego set_transform 或 set_target_velocity/ang_vel。
  - 记录 AoI_R2V（t_tick_wall − t_src_wall）与 E_interp（估计/上界），用于报告与归因。

9) /clock 与 Autoware 配置
- 是什么
  - 让 Autoware 全局使用仿真时钟。
- 为什么
  - 使 Autoware 的命令 stamp 与 CARLA sim_time 一致，配对才成立。
- 怎么改（逻辑）
  - Autoware 全局 use_sim_time=true。
  - 确保 /clock 连续、单调、按 fixed_dt 步进（由 Agent 按帧发布）。

10) 两套时间与日志埋点
- 是什么
  - sim_time（消息 Header.stamp）与 wall-time（steady_clock）并行使用。
- 为什么
  - sim_time 用于帧几何/配对；wall-time 用于延迟计量，可加。
- 怎么改（逻辑）
  - 在 Bridge/Autoware/Governor 埋点 wall-time：
    - t_tick(k)、t_sense_bridge_tx(k)、t_sense_aw_rx(k)
    - t_cmd_pub(k)、t_cmd_apply(k)、t_tick(k+1)
  - 以 sim_time 做帧键，wall-time 计算：
    - ΔT_R2V、ΔT_Planner、ΔT_V2R_net、ΔT_effect/pace、ΔT_total
  - 自洽检查：ΔT_total ≈ 各段之和（误差在时间戳分辨率内）。

11) QoS/队列与过期丢弃
- 是什么
  - 稳定传输策略与过期策略。
- 为什么
  - 避免历史消息污染当前帧，保证“单帧在途”。
- 怎么改（逻辑）
  - 传感器与命令话题 QoS：Reliable + KEEP_LAST（深度≥2×帧率×最大往返时延）。
  - 消费端策略：只消费“最新帧”；过期丢弃，不做补发。
  - 命令等待超时（≥1.0×Δt，≤1.5×Δt）→ 应用降级控制。

12) 启动顺序与环境变量
- 是什么
  - 确保配置按正确顺序生效，避免竞态。
- 为什么
  - 先有同步世界与桥接，再有 Autoware，再上 Governor 锁步。
- 怎么改（逻辑）
  - 顺序：world_launcher（同步设置）→ bridge/ego agent（发布 /clock、传感器）→ Autoware（use_sim_time=true）→ Governor（唯一 tick 与门控）。
  - 环境建议：
    - STRICT_SYNC=1（启用严格同步路径、禁用 UI 改设置）
    - SYNC_DEADLINE_FACTOR=1.5（命令等待上限因子）
    - AGENT_FRAME_RATE=30（或场景所需）

13) 安全与降级策略
- 是什么
  - 命令缺失或系统负载下的行为与记录。
- 为什么
  - 防止车辆失控，同时给出可解释数据。
- 怎么改（逻辑）
  - 超时策略：保持上一命令或轻刹车；记录为 missed_cmd；统计超时率。
  - 如果连续多帧超时：进入安全停车；日志记录触发点与恢复点。

14) 验收逻辑（上线前自测）
- 是什么
  - 用最小样例验证锁步与可加性。
- 为什么
  - 保证上线后数据可信。
- 怎么做
  - 验证 1：观察 /clock 单调步进，与 AGENT_FRAME_RATE 对齐。
  - 验证 2：禁用 Governor 时车辆不动（无 tick）；启用后按帧推进。
  - 验证 3：日志中逐帧 ΔT_total ≈ ΔT_R2V + ΔT_Planner + ΔT_V2R_net + ΔT_effect。
  - 验证 4：在近恒速、低曲率段，e_long_actual ≈ v · ΔT_total（相关系数≥0.9）。

15) 风险与对应逻辑
- 其它模块仍调用 tick
  - 风险：破坏锁步。
  - 对策：审核全局搜索 tick/async settings；STRICT_SYNC=1 时统一禁用。
- Autoware 未启用 use_sim_time
  - 风险：cmd stamp 用 wall-time，不满足“≥ sim_time”。
  - 对策：强制 Autoware 配置 use_sim_time=true；启动后检查 /clock 消费状态。
- UI 改同步参数
  - 风险：与 Governor 冲突。
  - 对策：STRICT_SYNC=1 时拦截按键，不改 world 设置。
- DDS 缓存/重传导致命令抖动
  - 风险：等待命令超时/错配。
  - 对策：QoS 配置合理深度；命令采样用“stamp 阈值”，并设定超时降级。

帧生命周期（逻辑时序总览）
- 输入阶段（本帧 k）
  1) world.tick() 完成，得到 sim_time=t_k
  2) Bridge 发布本帧传感器，Header.stamp=t_k
  3) Autoware 消费传感器（use_sim_time）
- 决策阶段
  4) Autoware 发布第一条“stamp ≥ t_k”的控制命令
- 应用阶段
  5) Governor 应用命令（VehicleControl）
- 推进阶段
  6) 进入下一帧，重复步骤 1

延迟链与口径（用于后续分析）
- E2E 口径：ΔT_R2V^E2E（source→AW RX）+ ΔT_Planner（AW RX→cmd pub）+ ΔT_V2R_net（cmd pub→apply）+ ΔT_effect（apply→下一帧可见）
- SUT-only 口径：ΔT_R2V^SUT（bridge TX→AW RX）+ ΔT_Planner + ΔT_V2R^SUT（AW pub→bridge RX）
- 备注：AoI_R2V 与 E_interp 单列报告，不混入 SUT-only 指标；ΔT_effect/ΔT_pace 归 Governor 节拍，不算 SUT。

这份清单给出的每一项都包含了“是什么/为什么/怎么改”的操作导向与逻辑边界。你可以据此逐条在当前工程中落地：先收权（唯一 tick 权）、再建门控（单帧在途）、最后配对（stamp≥sim_time），同时确保 /clock 与 use_sim_time 的一致性。完成后，你的时序分析与延迟归因就建立在一个严格、可复验的因果链上。