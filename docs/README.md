# MMRHP 仿真沙盘的研究设计与实验结果

MMRHP 研究自动驾驶系统的定位误差、控制时延与路径跟踪偏差之间的关系。平台在 CARLA 中构建道路与传感器环境，使用 Autoware 生成规划轨迹和控制指令。在实体模型车实验中，外部真值系统提供独立的位姿观测，可用于区分规划偏差、定位误差与车辆执行偏差。

## 1. 实验模式与文档索引

首次使用时，先按[全局部署指南](deployment.md)安装软件并检查工作区，再按实验对象选择操作手册。

| 实验模式 | 车辆运动与反馈 | 适用研究问题 | 操作手册 |
| --- | --- | --- | --- |
| Town10HD 纯软件仿真 | CARLA 计算车辆运动并生成虚拟传感器数据，Autoware 经仿真接口返回控制指令 | 定位、规划和控制在给定虚拟场景中能否形成闭环 | [纯软件仿真操作手册](simulation.md) |
| FSM Lab 硬件在环实验 | 外部定位系统测量实体模型车位姿并更新虚拟主车，控制指令经 CAMEL V2 链路传至模型车 | 物理执行、无线传输和虚实配准如何影响跟踪误差 | [实体模型车接入与操作手册](hardware-in-the-loop.md) |

FSM Lab 另提供固定位姿输入，可在未连接模型车时检查主车生成、点云传输和定位初始化。固定输入无法表征车辆动态响应。本文所称实车为沙盘内的实验模型车，研究结论的适用范围限于相应的尺度、场地和工况。

## 2. 设计需求与系统构成

| 设计需求 | 实现方法 | 验证依据 |
| --- | --- | --- |
| 独立测量车辆位姿 | 外部真值系统（GTS）将跟踪器观测转换到场地及地图坐标系 | 独立控制点残差、车体参考点偏移、车头朝向 |
| 保持虚实位置一致 | 实到虚链路（R2V）将观测位姿写入 CARLA | 同一主车的输入时间戳、写入事件与位置变化 |
| 传输并执行控制指令 | 虚到实链路（V2R）将目标速度和轮转角转换为执行命令 | 串口收发、无线确认、转向与驱动响应的独立记录 |
| 区分规划与执行误差 | 在同一时基下对齐全局路径、局部轨迹与实测位姿 | 分层横向误差（CTE）、速度、曲率与缺失率 |
| 比较不同实验条件 | 固定地图、路线、随机种子、车辆配置与速度范围，分别改变时延、抖动或丢包率 | 无注入基线与各工况重复试验的统计结果 |

### 实体模型车模式的数据流

```mermaid
flowchart LR
    V[实体模型车] --> G[跟踪器与坐标变换]
    G -->|实时位姿| R[R2V]
    R -->|校正主车位姿| C[CARLA]
    G -->|首帧| I[定位初始化桥]
    C -->|虚拟传感器| P[点云桥与车辆代理]
    P --> A[Autoware 定位、规划与控制]
    I --> A
    A -->|仿真控制| C
    A -->|控制指令| D[CAMEL V2 适配器]
    D -->|Mega 与 nRF24| V
    G --> L[会话记录与离线分析]
    A --> L
    R --> L
    D --> L
```

1. **位姿与初始化。** [位姿发布器](../experiment/_Sys/coordinate_publisher_with_rbf.py) 以 0.02 秒为目标周期读取 `tracker_1`。[变换器](../experiment/_Sys/advanced_vr2sx_transformer.py) 使用基于奇异值分解（SVD）的刚性配准和 XZ 平面的三次径向基函数（RBF）校正，再结合车体偏移和场地到地图的变换。无效帧默认跳过。实时话题 `/real_world/follow_adtruck/transformed_with_covariance` 的类型为 `PoseWithCovarianceStamped`，供生成主车和 R2V 使用。发布器每秒在带有 `_initial` 后缀的话题上重发首帧。
2. **虚拟传感器与定位。** [主启动器](../experiment/_Sys/car/test_run_car.sh) 加载场景并启动主车、Autoware 及两个桥接节点。[点云桥](../experiment/_Sys/tools/pointcloud_xyzircaedt_bridge.py) 把 `/carla_pointcloud` 转成定位和感知需要的点云。[初始化桥](../experiment/_Sys/tools/initialpose_bridge.py) 等待定位点云与首帧后调用 `/localization/initialize`，成功后停止重试。后续定位由 Autoware 维护。沙盘默认关闭 CARLA GNSS 初始化。
3. **实到虚。** [R2V 节点](../experiment/_Sys/car/r2v/carla_update_vehicle_handler.py) 查找角色 `pygame_adtruck`，转换 Y 轴和航向符号后调用 `set_transform`。默认保留仿真物理，另以 50 Hz 定时器补写最近位姿。记录 `/fsm_sandbox/timing/r2v_ingest` 和 `/fsm_sandbox/timing/r2v_write_tail` 能区分接收与写入，渲染帧边界还需独立观测。
4. **虚到实。** [CAMEL 节点](../experiment/_Sys/car/v2r/pc/camel_v2_control_publisher.py) 识别 `/control/command/control_cmd` 的新旧消息类型，将速度和转角映射为 15 字节 CAMEL 帧，经 USB 串口、Mega、nRF24 到 RF-NANO。速度采用开环映射，需按车标定。默认发送频率 50 Hz，控制超时 500 ms、无线确认超时 750 ms 会触发中立控制。这里的频率与超时为配置参数，实际值需由运行记录确定。

**实现边界。** 当前 `run_r2v.sh` 直接调用位姿写入节点，未读取 `config/r2v_latency_config.yaml`。主动延迟及丢包实验应核对 V2R 实际加载的配置和时间日志。[SYS 同步设计](../SYS/new_design.md) 中的严格锁步方案与日常沙盘启动链分开维护。一次位姿写入仅能证明该更新已提交，感知与控制是否在同一帧内完成仍需单独测量。

## 3. 已有结果与证据范围

下表汇总离线配准与车轮架空条件下的通信试验。原始日志、现场标定结果、ROS bag 和生成的图表保留在采集端，克隆源码无法直接重算这些数值。

| 证据 | 数值与复核方法 | 结论范围 |
| --- | --- | --- |
| 离线配准基线 | 原始数据包含 1,576 对对应点，其中测试集包含 316 对。按 `T_svd_enhanced.txt` 变换 `test_evaluation_data.txt` 的源点，计算三维位置的均方根误差（RMSE），得到 **23.391 mm** | 复算值与历史摘要一致 |
| 离线校正模型 | 历史摘要记录全数据模型 **8.837 mm**、内点模型 **11.121 mm** 的测试 RMSE | 两种模型的误差均低于 SVD 基线，仍高于该次设定的 4 mm 目标。两份摘要的训练样本计数不同，模型数值仅按原表摘录，不能代替当前在线 SVD + RBF 复测 |
| 2026-08-26 两次车轮架空试验 | 两轮分别确认 **1,062/1,062** 和 **1,063/1,063** 帧，合并均值 **6.54 ms**，中位数 **6.58 ms**，P95 **7.03 ms** | 两份记录中软件判定和人工观察均为通过。计时从 PC 发帧至收到 Mega 返回的无线确认，未覆盖电机、舵机或车辆运动响应 |

历史配准记录位于采集主机的 `experiment/_Sys/RSR_results_1205/` 的 `comprehensive_summary.txt` 和 `simple_split_summary.txt`。架空测试记录位于 `experiment/_Sys/logs/camel_raised_tests/20260826_*/`。统计时在每个会话内按 `sequence_id` 匹配 `CMD_SENT` 和 `MEGA_NRF_ACK`，只取后者的 `delay_ms`，避免把同一回执的 `CMD_RECEIVED` 再计一次。判定逻辑见[架空测试脚本](../experiment/_Sys/car/v2r/pc/camel_v2_raised_chain_test.py)。

[实验计划](../experiment/experiments_outline.md) 将约 65 ms 的端到端时延列为待验证的估计值。验证该估计值还需要同一场次的真值、路径、轨迹、各段时序及物理响应，至少覆盖直线、弯道与重复试验。匀速直线可用速度乘总延迟估算纵向滞后，不能直接据此推算弯道横向误差。

## 4. 数据采集与分析方法

[场景控制模块](../experiment/_integrated_scenario_test/docs/README.md)负责选择场景与启动采集。[系统验证方案](../experiment/Validation/design.md)将传感器时序、定位、传输时延、轨迹和执行器响应分别测量。每次试验应分配独立的会话编号，并记录代码提交、地图与标定版本、速度区间、路线和注入参数。

| 分析任务 | 所需数据与方法 | 解释限制 |
| --- | --- | --- |
| [离线定位比较](../experiment/Case/CE_1_offline_ndt_analysis/) | 回放同一场次的 ROS 2 数据包，将正态分布变换（NDT）定位结果与同步真值比较 | 核查在线、离线与真值记录的时间基准和坐标系 |
| [时延与横向误差分析](../experiment/Case/CE_2_latency_cte_analysis/guideline.md) | 按会话融合路径、轨迹、位姿和各段时延，按速度与曲率分层比较 | 最近邻时间匹配只能描述关联。须另行验证各段事件的因果顺序 |

[融合程序](../experiment/Case/CE_2_latency_cte_analysis/fusion_cte_latency.py)以位姿的 ROS 时间为基准，默认匹配窗口为 50 ms。部分原始记录缺少统一的 ROS 时间列，需利用同一场次的时钟记录换算，并报告无法匹配的样本比例。CAMEL 的 `e2e_latency_ms` 与 `serial_latency_ms` 可能来自同一回执，直接相加将导致重复计时。

[仓库目录](../readme.md)列出各模块的位置。实验方案、接口说明、历史调试记录和第三方资料随所属模块维护。
