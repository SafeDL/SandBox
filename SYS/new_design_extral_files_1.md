很好，你已经能在“按 C 键”时把 CARLA 切到同步模式并由自己来推进 world.tick()。要把它从“看起来同步”提升为“完整、可控、可评测”的同步架构，建议把“Tick 管理器”从单纯的 world.tick 驱动提升为“全链路时序协调者”。下面先给出 Tick 管理应承担的完整职责清单，再给出清晰的系统架构与对接点。

一、Tick 管理应负责的全部事项（按逻辑分层）

A. 生命周期与模式切换
- 连接与保存原始设置：保存 world 原始 settings、Traffic Manager 状态，确保可恢复。
- 模式切换（异步→同步/同步→异步）：
  - world.apply_settings(synchronous_mode, fixed_delta_seconds[, substepping…])
  - Traffic Manager set_synchronous_mode(True/False)
  - 做一次或两次 tick 作为“对齐帧”（刷新传感器/时钟）。
- 会话管理：开始/结束、地图重载后的复位、异常恢复（超时/断链）。

B. 步进调度与时基管理
- 固定步长调度：Δt = 1/目标帧率（如 0.05s=20Hz）。
- 实时因子与节拍控制：墙钟节拍对齐（real-time factor=1.0）或“尽快跑满”模式。
- 暂停/单步/多步：pause、step_once、step_n、慢速播放（slow motion）。
- 超时策略：每步等待下游反馈（控制命令/传感器发布）的最大等待时间，超时兜底而不饿死。

C. /clock 与时间戳的一致性
- 拥有 /clock 的唯一归属：由 Tick 管理统一发布（推荐），或明确谁是“clock owner”（桥接节点/ros-bridge），避免双源时钟。
- 发布顺序保证：每次 tick 后先发布 /clock，再发布（或放行）TF/里程计/传感器数据，保证 Autoware 的 use_sim_time 单调推进且与该帧一致。
- 消息时间戳规范：统一使用 snapshot.timestamp.elapsed_seconds 作为该帧 sim_time。

D. 控制命令配对与安全落地
- 订阅控制命令：订阅 /control/command/control_cmd，记录最近 cmd_stamp（sec+nanosec）。
- 帧配对规则：latest_cmd_stamp >= current_frame_sim_time 视作“已消费”上一帧。
- 超时兜底：在 deadline 内未等到配对命令时的行为：
  - 继续推进（允许掉帧，保持数据流），或
  - 应用安全控制（保守刹停/保持上次控制），再推进。
- 去抖与队列清理：只认“最新有效命令”，避免积压命令一次性被消耗。

E. 传感器帧放行与背压策略
- 放行策略：每帧 tick 后允许传感器发布。本地网压/CPU 紧张时可配置“跳帧”策略（如仅发布每 k 帧）。
- 顺序与一致性：一帧内的各传感器 stamp 相同（=本帧 sim_time）。
- QoS/深度策略：高频话题用 KEEP_LAST(1..3)，避免积压；/clock 用 KEEP_LAST(1)+BEST_EFFORT。

F. NPC 与 Traffic Manager 协同
- 同步模式下 TM 跟随 world.tick()，不再独立节拍。
- 进入/退出同步时切换 TM 同步标志；必要时调整车辆期望速度/安全距离等全局参数。

G. 运行时控制接口与健康监控
- 控制接口（ROS2 服务/动作）：
  - /sim/switch_sync_mode(bool)
  - /sim/pause(bool)
  - /sim/step_once()
  - /sim/set_rate(float hz)
  - /sim/set_deadline_factor(float)
  - /sim/reset_episode()
- 状态与诊断（话题）：
  - /sim/status（当前状态、实时因子、最近命令延迟、掉帧计数）
  - /sim/step_events（frame_id、sim_time、deadline 超时等事件）
- 看门狗与日志：检测卡死（长时间无 cmd 或 world.tick 超时），输出结构化日志，暴露指标（Prometheus/文本）。

H. 清理与回收
- 离开同步模式恢复原设置。
- 终止时保证没有“孤儿进程”（GNSS/SLAM/Autoware/rviz/tmux 窗口）与 zombie actor。
- 记录回放标记（起止帧号、Δt、real-time factor、掉帧与超时次数）。

二、建议的清晰架构（组件、状态机、对接点）

1) 组件与角色
- CARLA Server：仿真内核。
- TickManager（新组件，推荐是独立 ROS2 节点，亦可并入你的 EgoVehicleHandler）：
  - 职责：A–H 全部。
  - 接口：服务/话题（见上）。
- Bridge/Agent（你的 EgoVehicleInit/AgentWrapper）：
  - 职责：传感器与车辆状态的 ROS 发布、控制命令回调做车辆控制映射。
  - 选项：关闭内部严格门控与 /clock；或在“外部接管”后通过服务关闭内部门控，防止“双门控”。
- Autoware：
  - use_sim_time=true，消费 /clock、传感器，发布 control_cmd。
- Traffic Manager：
  - 由 TickManager 切换同步/异步、设置参数。
- 可选：外部场景管理器/菜单（你已有），作为 TickManager 的“上层 orchestrator”。

2) 状态机（示例）
- INIT：连接 CARLA/读取设置，等待 ROS 环境与桥接就绪。
- ASYNC_WARMUP（默认）：异步模式推进（或 ros-bridge 自行 tick），让 /clock 稳定推进，Autoware 初始化。
- SYNC_READY：检测 Autoware 就绪（收到 /clock、位置/规划、或者仅超时容忍）。
- SYNC_RUNNING：进入同步、TickManager 掌控 tick：
  - 每帧：tick → 发布 /clock → 放行传感器 → 等 cmd（有超时）→ 下一帧。
- PAUSED：暂停推进（可单步）。
- SHUTDOWN：恢复设置、释放资源。

3) 归属矩阵（关键共识）
- /clock 归属：
  - 方案A（推荐）：TickManager 统一发布 /clock（由 snapshot.timestamp 取 sim_time）。桥接节点停止发布 /clock（通过环境变量/服务“关闭桥接时钟”）。
  - 方案B：保留桥接发布 /clock，但 TickManager 不发布。要保证“每 tick 触发桥接一帧发布 /clock”的时序一致。
- 门控归属：
  - 推荐“单一门控”，即仅 TickManager 进行“等待控制命令”的门控；桥接内部严格门控关闭或仅保留超短兜底超时。
- world.tick 推进者：
  - 只能有一个（TickManager）。其它组件（ros-bridge/ScenarioRunner）不可同时 tick。

三、落地参考：最小可用 TickManager 轮廓

- 订阅：
  - /control/command/control_cmd（AckermannControlCommand）
  - 可选：/clock（若桥接为 clock owner，用来得知 sim_time）
- 发布（当它是 clock owner 时）：
  - /clock（Clock, KEEP_LAST(1), BEST_EFFORT）
  - /sim/status（诊断）
  - /sim/step_events（帧事件）
- 服务：
  - /sim/switch_sync_mode, /sim/pause, /sim/step_once, /sim/set_rate, /sim/set_deadline_factor, /sim/reset_episode

- 主循环（核心逻辑，伪代码）：
  1) 若 state==SYNC_RUNNING 且 not paused:
     - t0=wall_time_now()
     - frame_id = world.tick()
     - snap = world.get_snapshot(); sim_time = snap.timestamp.elapsed_seconds
     - 若 clock_owner → publish /clock(sim_time)
     - 等待控制命令：latest_cmd_stamp >= sim_time，直到 deadline=deadline_factor*Δt
       - 超时：记录告警，执行兜底（继续推进或应用安全控制）
     - pace：若需要实时对齐，sleep(max(0, Δt - (now-t0)))
  2) state==ASYNC_WARMUP：不 tick（或仅监控），等 ready → 切 SYNC
  3) 提供 pause/step once 逻辑。

- 与你的“按 C 键”对接：
  - C 键触发时，不直接在 UI 内改 world.settings，而是调用 TickManager 的 /sim/switch_sync_mode(True) 服务。
  - P 键触发 pause、O 键 step_once 等同理调用服务。
  - 这样键盘只是“上层 orchestrator”，底层一致由 TickManager 操作。

四、你现有代码该如何对齐（关键改造点）

- EgoVehicleHandler.run_agent 循环里目前已经在 tick；把“tick 主控”抽到 TickManager（或把现有 Handler 提升为 TickManager），并：
  - 把 /clock 统一改为 TickManager 发布；桥接（EgoVehicleInit）通过环境变量关闭自身时钟发布。
  - 桥接内部的“严格同步门控”关闭（或保留超短兜底），避免“双门控”。
- 你的 pygame C 键切换：改为调用 TickManager 的服务，不在 UI 内直接改 world.settings/Traffic Manager。
- 加入“命令配对等待”：
  - 订阅 /control/command/control_cmd，记录 latest_cmd_stamp。
  - 每帧 sim_time 基于 snapshot.timestamp，等待 latest_cmd_stamp >= sim_time 直到 deadline；超时则继续推进并记日志。
- QoS 调整：
  - /clock：KEEP_LAST(1) + BEST_EFFORT
  - 控制命令：KEEP_LAST(1) + RELIABLE
  - 传感器：KEEP_LAST(1..3)（高频话题可 BEST_EFFORT）

五、进阶功能（可选但推荐）
- 实时因子监控：报告“每帧墙钟耗时/Δt”的比值，用于发现性能瓶颈。
- 目标帧率动态调整：/sim/set_rate(hz) 即时更改 fixed_delta_seconds。
- 统计指标：命令延迟分布、超时次数、掉帧计数、传感器发布频率偏差。
- 多车支持：如需多 ego，TickManager 仍单一推进者；命令配对按车分流。

六、总结

- 你现在已经实现了“人工切换同步 + 手动 tick”，下一步的关键是把 Tick 管理提升为“单一时序主控”：统一 /clock、统一门控（命令配对 + 超时）、统一模式切换、统一接口（服务/话题），并提供清晰的状态与诊断。
- 这样既能保证启动期异步预热不卡死，又能在测试期获得确定性与可复现性，同时把“按键/菜单/脚本”都规范为调用同一套服务。

如果你愿意，我可以基于你当前三个文件（bash 启动器、vehicle_launcher.py、EgoVehicleInit）给出一份精简补丁：新增 TickManager 节点（约 150~220 行），以及在按键 C/P/O 触发时调用其服务的改动点。