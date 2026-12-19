# MMRHP 仿真沙盘项目说明

车偏离路线时，偏差从哪里开始出现？MMRHP 将 CARLA、Autoware 与可选的实体模型车接在同一条测试链路上，分别记录全局路径、局部规划轨迹和独立测得的车辆位姿，再把误差与定位、规划、通信的耗时对齐。只有先量化测量系统和通信链路自身的误差，才能判断被测算法的影响。

**现有证据能支持离线配准和架空车无线链路的局部结论。** 两次架空测试的 2,125 帧均获无线确认，平均耗时 6.54 ms。现有材料不足以给出车辆落地后的端到端延迟、横向跟踪误差或整套系统的实时定位精度。

## 1. 选择运行方式

| 目标 | 入口与依赖 | 能验证什么 |
| --- | --- | --- |
| 检查通信代码 | [CAMEL V2 单元测试](../experiment/_Sys/car/v2r/pc/test/)，Python 3.10 | 协议、控制映射、限幅、超时逻辑和测试配置，无需接车 |
| 跑纯软件仿真 | [Town10HD](external/autoware_carla/README.md)，CARLA 和 Autoware 官方接口 | 从虚拟传感器到规划、控制的仿真流程 |
| 检查沙盘初始化 | FSM Lab 自定义场景、[固定位姿发布器](../experiment/_Sys/run_fixed_pose_test.sh) | 主车生成、点云转换和定位初始化。固定输入无法验证运动跟踪 |
| 评估实体车闭环 | FSM Lab 场景、外部真值系统、CAMEL V2 与实验采集工具 | 按实车位姿更新仿真，并对齐控制指令、无线确认和实测轨迹 |

两套仿真入口默认都会占用本机 CARLA 的 2000 端口。请分开运行。Town10HD 无需 Tracker、沙盘关卡或实车固件。

### 文档导航

| 要做的事 | 对应资料 |
| --- | --- |
| 初次部署 | [实验前检查表](DEPLOYMENT_CHECKLIST.md) · [Town10HD](external/autoware_carla/README.md) · [沙盘地图与启动配置](external/op_agent/README.md) · [外部依赖](external/README.md) |
| 连接设备 | [SteamVR](external/vive_tracker/steamvr_setting.md) · [坐标变换](external/vive_tracker/tracker_transform.md) · [CAMEL V2](experiment/_Sys/car/v2r/readme.md) · [实车验收](experiment/_Sys/car/v2r/CAMEL_V2_MIGRATION_CHECKLIST.md) |
| 运行实验 | [实验计划](experiment/experiments_outline.md) · [场景操作与采集](experiment/_integrated_scenario_test/README.md) · [延迟注入](experiment/_Sys/readme.md) · [CE1 与 A2 共享的定位验证设计](experiment/Validation/A_2_visual_location_error/design.md) · [CE2 时延融合](experiment/Case/CE_2_latency_cte_analysis/guideline.md) |
| 排查异常 | [ROS 2 网络](experiment/_Sys/ros2_disable_lan_multicast.md) · [Autoware 调试记录](experiment/_Sys/autoware_runtime_debug_log.md) · [验证方案](experiment/Validation/design.md) |
| 查阅设计与研究资料 | [同步设计](SYS/new_design.md) · [场景架构](experiment/_integrated_scenario_test/DESIGN.md) · [审阅记录](reviews/OPTIMIZATION_REVIEW.md) · [SOTIF 文献笔记](Literature/sofit.md) · [图表计划](imgs/design.md) · [时序图源文件](imgs/timing.html) |

下文给出当前运行流程。研究计划、设计提案和调试记录反映各自编写时的版本。命令从[仓库根目录](../)执行，文档路径与同名源码目录分开维护。

## 2. 设计需求如何落到系统中

| 需求 | 实现与验收依据 |
| --- | --- |
| 独立测量车的位置 | 外部真值系统（GTS）将 Tracker 位姿转换到场地和地图坐标。每次改变基站、车体安装位置或地图，都应重新核对控制点、坐标轴和车头朝向 |
| 让仿真中的主车跟随实体车 | 实到虚（R2V）将实时位姿写入 CARLA。检查同一主车的位姿变化、时间戳和写入事件，避免把重复写入旧位姿当作新观测 |
| 将虚拟控制送往实体车 | 虚到实（V2R）将 Autoware 指令映射成转向与驱动命令。首次联调保持中立输出，分别核验串口、无线回执和机械响应 |
| 分辨规划与执行偏差 | 同一会话记录路径、局部轨迹和真值。按统一时基比较各段横向误差（CTE），同时检查速度、曲率、数据缺失和延迟 |
| 可重复地比较工况 | 固定地图、路线、种子、车辆配置和速度范围。先测无注入基线，再单独改变延迟、抖动或丢包率 |

### 沙盘数据流

```mermaid
flowchart LR
    V[实体模型车] --> G[Tracker 与坐标变换]
    G -->|实时位姿| R[R2V]
    R -->|校正主车位姿| C[CARLA]
    G -->|首帧| I[定位初始化桥]
    C -->|虚拟传感器| P[点云桥与 Agent]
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

1. **位姿与初始化。** [位姿发布器](../experiment/_Sys/coordinate_publisher_with_rbf.py) 以 0.02 秒为目标周期读取 `tracker_1`。[变换器](../experiment/_Sys/advanced_vr2sx_transformer.py) 使用 SVD 刚性配准和 XZ 平面的三次径向基函数（RBF）校正，再结合车体偏移和场地到地图的变换。无效帧默认跳过。实时话题 `/real_world/follow_adtruck/transformed_with_covariance` 的类型为 `PoseWithCovarianceStamped`，供生成主车和 R2V 使用。首帧单独在同名加 `_initial` 的话题上每秒重发。
2. **虚拟传感器与定位。** [主启动器](../experiment/_Sys/car/test_run_car.sh) 启动世界、主车、Autoware 及两个桥。[点云桥](../experiment/_Sys/tools/pointcloud_xyzircaedt_bridge.py) 把 `/carla_pointcloud` 转成定位和感知需要的点云。[初始化桥](../experiment/_Sys/tools/initialpose_bridge.py) 等待定位点云与首帧后调用 `/localization/initialize`，成功后停止重试。后续定位由 Autoware 维护。沙盘默认关闭 CARLA GNSS 初始化。
3. **实到虚。** [R2V 节点](../experiment/_Sys/car/r2v/carla_update_vehicle_handler.py) 查找角色 `pygame_adtruck`，转换 Y 轴和航向符号后调用 `set_transform`。默认保留仿真物理，另以 50 Hz 定时器补写最近位姿。记录 `/fsm_sandbox/timing/r2v_ingest` 和 `/fsm_sandbox/timing/r2v_write_tail` 能区分接收与写入，渲染帧边界还需独立观测。
4. **虚到实。** [CAMEL 节点](../experiment/_Sys/car/v2r/pc/camel_v2_control_publisher.py) 识别 `/control/command/control_cmd` 的新旧消息类型，将速度和转角映射为 15 字节 CAMEL 帧，经 USB 串口、Mega、nRF24 到 RF-NANO。速度采用开环映射，需按车标定。默认发送频率 50 Hz，控制超时 500 ms、无线确认超时 750 ms 会触发中立控制。这些是配置值。

**实现边界。** 当前 `run_r2v.sh` 直接调用位姿写入节点，未读取 `config/r2v_latency_config.yaml`。主动延迟及丢包实验应核对 V2R 实际加载的配置和时间日志。[SYS 同步设计](SYS/new_design.md) 中的严格锁步方案与日常沙盘启动链分开维护。不能从一次位姿写入推断同一仿真帧已经完成感知和控制。

## 3. 已有结果与证据范围

以下统计来自整理项目时可读的历史文件。原始日志、现场标定结果、ROS bag 和生成的图表保留在采集端，克隆源码无法直接重算这些数值。

| 证据 | 数值与复核方法 | 结论范围 |
| --- | --- | --- |
| 离线配准基线 | 原始数据 1,576 对，测试 316 对。按 `T_svd_enhanced.txt` 变换 `test_evaluation_data.txt` 的源点，计算三维欧氏距离的均方根，得到 **23.391 mm** | 复算值与历史摘要一致 |
| 离线校正模型 | 同一摘要记录全数据模型 **8.837 mm**、内点模型 **11.121 mm** 的测试 RMSE | 两者均低于 SVD 基线，均未达到该次设定的 4 mm 目标。两份摘要的训练样本计数不同，模型数值仅按原表摘录，不能代替当前在线 SVD + RBF 复测 |
| 2026-08-26 两次架空车测试 | 两轮分别确认 **1,062/1,062** 和 **1,063/1,063** 帧，合并均值 **6.54 ms**，中位数 **6.58 ms**，P95 **7.03 ms** | 两份记录中软件判定和人工观察均为 PASS。计时从 PC 发帧至收到 Mega 返回的无线确认，未覆盖电机、舵机或车辆运动响应 |

配准记录位于本机 `experiment/_Sys/RSR_results_1205/` 的 `comprehensive_summary.txt` 和 `simple_split_summary.txt`。架空测试记录位于 `experiment/_Sys/logs/camel_raised_tests/20260826_*/`。统计时在每个会话内按 `sequence_id` 匹配 `CMD_SENT` 和 `MEGA_NRF_ACK`，只取后者的 `delay_ms`，避免把同一回执的 `CMD_RECEIVED` 再计一次。判定逻辑见[架空测试脚本](../experiment/_Sys/car/v2r/pc/camel_v2_raised_chain_test.py)。

[实验计划](experiment/experiments_outline.md) 将约 65 ms 的端到端延迟、定位精度和延迟对跟踪误差的影响列为预期。验证这些假设还需要同场次的真值、路径、轨迹、各段时序及物理响应，至少覆盖直线、弯道与重复试验。匀速直线可用速度乘总延迟估算纵向滞后，不能直接据此推算弯道横向误差。

## 4. 部署前准备

在 Linux 的 Bash 中运行。下列命令以仓库根目录为起点。推荐先做离线检查，再根据目标选一条运行路线。

```bash
git lfs install
git clone https://github.com/SafeDL/SandBox.git
cd SandBox
git lfs pull
git lfs ls-files -s
conda env create -f environment_mmrhp.yml
conda activate mmrhp
cp -n environment.example environment.local
```

编辑 [environment.example](../environment.example) 的本机副本 `environment.local`，设置 `CARLA_ROOT` 和 `AUTOWARE_ROOT`。沙盘每个终端都要在仓库根目录执行 `source environment.local`。Town10HD 脚本会自动加载。启动器自行计算仓库位置。默认使用仓库内的 OP Bridge、ScenarioRunner 和 Agent。需要覆盖时，在本机配置中设置 `OP_BRIDGE_ROOT`、`SCENARIO_RUNNER_ROOT`、`OP_AGENT_ROOT`、`TEAM_AGENT` 或 `OP_ROS_PLUGINS_ROOT`。不要把个人目录或端口配置写进共享源码。

- [Conda 环境](../environment_mmrhp.yml) 提供 Python 和分析依赖。另行安装 ROS 2 Humble、CycloneDDS、CARLA 及匹配的 Python API，构建 Autoware 工作区。确认 `MMRHP_PYTHON` 指向能在加载 ROS 环境后同时导入 `carla` 和 `rclpy` 的 Python 3.10。
- Town10HD 的[版本锁](../external/autoware_carla/manifest/autoware.lock) 指定 CARLA 0.9.16、Python cp310 和 Autoware 提交 `e0baba82457bee4a7f08b12a93a7477670bb3e49`。启动脚本需要 Unreal Engine 4.26 编辑器，可用 `CARLA_EDITOR` 和 `MMRHP_CARLA_PYTHON_PATH` 指定编辑器与包含 `carla/` 的目录。
- 沙盘需要 CARLA 能加载的 `fsm_lab_sandbox_right_hand_driving_scene` 关卡。仓库中的 OpenDRIVE、Lanelet2 和点云用于路网和定位，完整 Unreal 关卡需另行准备。安装 `rg` 供主启动器查重，使用多终端采集时准备 `tmux`。

### 无设备检查

```bash
(cd external/autoware_carla/maps/Town10HD && sha256sum -c checksums.sha256)
MMRHP_DRY_RUN=1 FREE_MAP_NAME=fsm_lab_sandbox_right_hand_driving_scene \
  ./external/op_agent/start_ros2.sh pygame_adtruck fsm_lab_sandbox_right_hand_driving_scene
python -m pip install pytest
(cd experiment/_Sys/car/v2r/pc && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -rs test/)
```

本次整理时，Town10HD 的 OSM、PCD 和投影文件均校验通过，沙盘地图路径解析成功。Python 3.10 下 CAMEL 测试 35 项通过，依赖 `rclpy` 的伪串口集成测试跳过。当前检查环境未配置可用的 Autoware 工作区、ROS 2 Humble 和 Unreal 编辑器，无法完成两套启动验证及 `SYS/carla_autoware_brige/test` 测试。未启动仿真或实车。

## 5. 路线一 · Town10HD 纯软件仿真

```bash
./external/autoware_carla/scripts/validate-stack.sh
# 验证通过后在终端 1 启动 CARLA，等待服务就绪
./external/autoware_carla/scripts/start-carla-server.sh
# 在终端 2 启动 Autoware
./external/autoware_carla/scripts/start-autoware-carla.sh
```

启动链为 `e2e_simulator.launch.xml` → `autoware_carla_interface` → 定位、感知、规划和控制。检查终端需加载相同 ROS 环境、DDS 配置和域，未指定域时默认为 0。依次检查以下话题有持续数据，只有时钟时先查主车和传感器生成。

```bash
ros2 topic hz /clock
ros2 topic hz /vehicle/status/velocity_status
ros2 topic hz /sensing/gnss/pose_with_covariance
ros2 topic hz /sensing/lidar/top/pointcloud_before_sync
```

每项检查后用 Ctrl+C 返回。RViz 中等待地图加载，选择 **Initialize with GNSS**，用 **2D Goal Pose** 设置目的地。出现路线和轨迹后选 **Auto**，若停在 **Starting**，检查状态后选择 **Accept Start**。

## 6. 路线二 · FSM Lab 沙盘

### 构建与预检

需要仓库内的 ROS 插件时，在已配置 rosdep 和 colcon 的环境中构建。预检只检查路径和 Python 模块能否被找到，不启动图节点。

```bash
source environment.local
(
  cd external/op_ros_plugins
  source /opt/ros/humble/setup.bash
  rosdep install --from-paths src --ignore-src -r -y
  colcon build --symlink-install
)
MMRHP_VALIDATE_ONLY=1 ./experiment/_Sys/car/test_run_car.sh
source experiment/_Sys/initial_config.bash
"$MMRHP_PYTHON" -c 'import carla, rclpy, leaderboard, srunner'
```

### 启动与验收顺序

下面每一步使用一个独立终端，先激活环境并加载 `environment.local`。沙盘默认 ROS 域为 46，CycloneDDS 限本机。另开观察终端时再执行 `source experiment/_Sys/initial_config.bash`。

| 顺序 | 入口 | 继续前应看到 |
| --- | --- | --- |
| 1 | 源码版 CARLA 使用 `(cd "$CARLA_ROOT" && make launch)`，在编辑器中启动场景 | 服务在本机 2000 端口就绪，目标关卡可加载 |
| 2 | 无硬件时用 `./experiment/_Sys/run_fixed_pose_test.sh`。接入 GTS 时改用 `./experiment/_Sys/run_pub_coor.sh` | 仅一个位姿源，实时与首帧话题都有数据。固定模式默认 20 Hz，只检查初始化，保持 V2R 断开 |
| 3 | `./experiment/_Sys/car/test_run_car.sh` | 主车已生成，定位点云到达，初始化成功。主启动器已拉起点云桥和初始化桥，避免重复启动 |
| 4 | `./experiment/_Sys/run_r2v.sh` | 有 `r2v_ingest` 和 `r2v_write_tail` 事件。移动 Tracker 时主车同步变化，方向与地图一致 |
| 5 | 仅在具备硬件联调条件时按下方要求检查 `./experiment/_Sys/run_v2r.sh` | 启动日志显示 `DISABLED (neutral only)`，串口握手和无线确认可用 |
| 6 | `./experiment/_Sys/run_sceneria.sh` | 场景菜单可用。先检查路线、定位和控制状态，再按测试目标选择回环、NPC 或采集 |

**GTS 现场准备。** 启动 SteamVR 并确认发现 `tracker_1`。在 `environment.local` 用 `MMRHP_CALIBRATION_RESULTS_DIR` 指定本场地的标定目录，提供 `T_svd.txt` 和 `ransac_inliers.txt`。可用 `rotation_matrix.npy` 替换内置方向矩阵。核对发布器中的地图变换与车体偏移。替换为其他定位源时，应保持实时与首帧话题、类型、单位、坐标及时间约定一致。

**实车输出检查。** 使用 [CAMEL V2 指南](experiment/_Sys/car/v2r/readme.md) 和[分阶段验收清单](experiment/_Sys/car/v2r/CAMEL_V2_MIGRATION_CHECKLIST.md)。预烧录验证另需本地配置 `external/CAMEL` 中的固件及 Arduino CLI。初次测试先断开动力或将车轮可靠架空，准备独立断电手段。检查实际加载的[配置](../experiment/_Sys/car/v2r/pc/config/v2r_latency_config.yaml)，确保 `camel_v2.actuation_enabled` 为未加引号的布尔值 `false`。`MMRHP_CAMEL_V2_CONFIG` 可覆盖整个文件，`MMRHP_V2R_PORT` 可覆盖串口。架空测试和转向标定脚本会临时启用动作，不能作为纯软件测试运行。完成方向、限幅、失联回中和机械标定后再评估落地条件。结束实验时先停车、切断动力并停止 V2R，再退出其他进程。

## 7. 实验采集与分析

[场景主控](../experiment/_integrated_scenario_test/scripts/enhanced_integrated_scenario_test.py) 的菜单 8 前往回环起点，3、6、7 用于不同圈数的回环，2 用于 NPC 测试，10、11、12 用于开始、停止和查看采集。采集启动失败时主控仍可运行，应单独确认文件正在写入。轨迹记录器输出到 `experiment/Validation/C_path_trajectory_gt/data/`，需将同一场次的文件整理至下方案例目录。记录会话 ID、代码版本、地图、标定版本、路况和注入参数，避免跨场次混用。

| 问题 | 代码与数据 | 解读要点 |
| --- | --- | --- |
| 平台自身引入多少误差 | [Validation](../experiment/Validation/) 中 A1 记录传感器时序，A2 对比定位，B 测时延基线，C 对照路径、轨迹和真值，D 检查 SUT 与 CARLA，F 分析执行器 | 分开报告时间、空间和执行器响应，保留样本数与缺失比例 |
| 同一输入下定位是否一致 | [CE_1](../experiment/Case/CE_1_offline_ndt_analysis/) 回放 ROS bag，对照真值与离线 NDT，可加在线 NDT | 另行启动能发布 `/current_pose` 的定位节点。脚本会选最新 CSV，先确认数据同源 |
| 延迟与横向误差有什么关系 | [CE_2](../experiment/Case/CE_2_latency_cte_analysis/run_session.py) 按会话融合三层轨迹与时延 | 控制速度、曲率及路线差异，比较无注入与不同注入工况。最近邻对齐不能证明逐帧因果 |

CE_1 需要在案例目录的 `data/` 放入对应的 `ground_truth_poses_*.csv`。CE_2 在案例目录的 `data/<会话ID>/` 按类型取最新文件。准备 `path_*.log`、`trajectory_*.log`、`transformed_pose_*.log` 或 `pose_*.log`、`planner_timing_*.csv` 和 `transceiver_latency_*.csv`（旧版为 `v2r_latency_*.csv`）。完整的三段时延融合还需 `r2v_latency_*.csv`，或可生成该文件的 `timing_t2_t3_t4_*.csv`。

```bash
# BAG_DIR 和 SESSION_ID 分别指向本机 bag 目录和已整理的会话目录名
./experiment/Case/CE_1_offline_ndt_analysis/a2_offline_analysis.sh "${BAG_DIR:?请指定回放目录}"
python3 experiment/Case/CE_2_latency_cte_analysis/run_session.py \
  --timestamp "${SESSION_ID:?请指定会话 ID}" --window-ms 50
```

CE_2 把原始快照、融合结果和清单保存到 `results/session_<会话ID>/` 下的 `raw/`、`fusion/` 与 `manifest.json`。[融合程序](../experiment/Case/CE_2_latency_cte_analysis/fusion_cte_latency.py) 以位姿的 ROS 时间为基准，在默认 50 ms 窗口内匹配各段数据。当前 A1 和 B 规划记录器的原始 CSV 缺少融合所需的 ROS 时间列。先依据同场次的时钟记录做时间转换，再核查 `ros_time` 和各段缺失率。仅更改列名无法对齐时钟。CAMEL 日志中的 `e2e_latency_ms` 与 `serial_latency_ms` 可来自同一回执，不能相加。

## 8. 常见故障与维护入口

| 现象 | 优先检查 |
| --- | --- |
| 地图缺失或校验失败 | 确认点云是完整 PCD，检查 `git lfs ls-files -s`、`git lfs pull`。若远端未提供对象，需要补齐对应版本的点云 |
| 观察不到话题 | 在观察终端加载相同 ROS 工作区，检查域、RMW 和 CycloneDDS 配置。沙盘域 46 与纯软件默认域 0 不互通 |
| 初始化卡住或主车停在原位 | 检查首帧、实时位姿是否更新，定位点云 `/sensing/lidar/top/outlier_filtered/pointcloud` 和初始化服务是否可用。R2V 补写旧帧会掩盖断流 |
| 有路线但车辆不动 | 检查定位、自动模式可用性、故障状态及 `ros2 topic info -v /control/command/control_cmd`，再核对中立开关、串口和 ACK |
| 桌面端无法启动 | [GUI](../GUI/) 为可选原型，含 Python 后端、静态前端和 Electron 外壳。场景插件存在弯引号语法错误，Electron 按文件启动后端也与相对导入冲突。联调优先使用上面的命令行入口 |

**旧脚本的适用环境。** Python 3.10 语法检查发现 6 处文件级错误。除上述 GUI 插件外，`external/op_bridge/op_bridge/__init__.py` 的首行语法无效。沙盘预检解析的是 `leaderboard` 和 `srunner` 等模块，未验证直接导入这个旧包的路径。两份 Tracker 工具目录中的 `laser_tracker_data_process.py` 和 `transform_release_v0_3.py` 共 4 个文件保留了 Colab 的 `!ls` 和云盘挂载语句。在线位姿入口使用 `advanced_vr2sx_transformer.py`，可独立于这些笔记本导出文件检查。

配置模板、地图校验清单和源代码随仓库管理。设备配置、标定文件、原始记录、构建产物及实验输出单独归档。运行时可从 `experiment/_Sys/car/logs/`、`experiment/_Sys/logs/` 和 `experiment/_integrated_scenario_test/logs/` 分别查找主启动、通信和场景记录。
