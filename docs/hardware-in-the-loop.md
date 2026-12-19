# FSM Lab 实体模型车接入与硬件在环实验手册

FSM Lab 将实体模型车、CARLA 虚拟场景和 Autoware 接入同一实验闭环。外部真值系统（GTS）测量模型车位姿，实到虚链路（R2V）据此更新 CARLA 主车。Autoware 根据虚拟传感器数据完成定位、规划与控制，虚到实链路（V2R）将目标速度和转向角映射为模型车执行命令。实体车运动经 GTS 再次观测，构成反馈。

本文中的“实车”指装有 CAMEL V2 执行端的实验模型车。更换定位源、车辆或场地后，需要重新验证坐标变换和执行映射。本流程不覆盖道路车辆接入。通用依赖见[部署指南](deployment.md)，无实体设备的 Town10HD 实验见[纯软件仿真](simulation.md)，研究问题及指标见[项目总览](README.md)。

## 1. 选择实验范围

| 实验 | 需要的输入 | 结束条件 |
| --- | --- | --- |
| 固定位姿初始化 | FSM Lab 关卡、地图、固定位姿发布器 | 主车生成，点云到达，Autoware 初始化成功。执行第 2 节和第 4 节的 A、B1、C，随后下线 |
| 外部定位与虚实配准 | 已标定的 GTS，模型车驱动保持断开 | 执行第 2 至 4 节，选 B2。验证车体位置、朝向和 R2V 更新 |
| CAMEL 台架验收 | Mega、nRF24、RF-NANO、对应固件与实验模型车 | 在独立会话中执行第 5 节。关闭 Autoware 及其他控制发布器 |
| 动态闭环实验 | 已通过配准和台架验收的同一套设备 | 以 B2 重建沙盘会话，依次完成第 6 至 8 节 |

**固定位姿与 GTS 只能启用一个。** 固定输入不能反映车辆运动，禁止用其开展带动力的路径跟踪实验。台架验收脚本会临时启用执行输出，不能与运行中的自动驾驶控制链路共用。

## 2. 工作区与地图预检

以下命令使用 Bash，从仓库根目录执行。首次部署时按[本机配置模板](../environment.example)设置 `CARLA_ROOT` 和 `AUTOWARE_ROOT`。如果沙盘依赖额外的 ROS 插件，先构建 `external/op_ros_plugins`，或用 `OP_ROS_PLUGINS_ROOT` 指定已构建的工作区。每个新终端先加载同一环境。

```bash
conda activate mmrhp
source environment.local
```

在**观察终端**执行下列检查。其余章节的 ROS 2 检查均在该终端运行。沙盘使用 ROS 域 46 和本机 CycloneDDS，CARLA 服务地址为 `localhost:2000`。先退出占用该端口的 Town10HD 实例。

```bash
git rev-parse HEAD
MMRHP_VALIDATE_ONLY=1 ./experiment/_Sys/car/test_run_car.sh
source experiment/_Sys/initial_config.bash
"$MMRHP_PYTHON" -c 'from carla import Client; import rclpy, leaderboard, srunner, transforms3d, setproctitle'
MMRHP_DRY_RUN=1 ./external/op_agent/start_ros2.sh pygame_adtruck "$FREE_MAP_NAME"
git lfs ls-files --long -s
```

记录提交号和地图点云的 LFS 对象标识。路径检查应报告 `Validation passed`。它检查路径和 Python 模块解析，后续 Python 命令才实际导入模块。地图预检应解析到 [fsm_lab_maps](../external/op_agent/autoware-contents/maps/fsm_lab_maps/) 或其对应的地图子目录，且无文件缺失警告。核对 `lanelet2_map.osm`、完整的 `pointcloud_map.pcd` 及 `map_projector_info.yaml`。点云对应条目应显示 `*`，若仍是 LFS 指针，先运行 `git lfs pull`。

计划使用场景菜单或录制轨迹时，先完成[部署指南](deployment.md)第 6.2 节的旧版消息接口检查。场景主控加载 `autoware_auto_vehicle_msgs` 失败时会停用接管功能。即使菜单仍可显示，也应先解决接口兼容问题。

CARLA 端还需单独安装可加载的 `fsm_lab_sandbox_right_hand_driving_scene` 关卡。Autoware 地图预检通过仅说明找到了本地地图文件，不能据此判定模拟器已包含该关卡。

## 3. 外部定位与坐标约定

### 3.1 确认场地标定

启动 SteamVR，确认随车 Tracker 可被识别为 `tracker_1`。在 `environment.local` 中用 `export MMRHP_CALIBRATION_RESULTS_DIR=...` 指定该场地的标定目录绝对路径。未指定时，发布器会在 `experiment/_Sys/` 中按名称排序并选取第一个以 `RANSAC_SVD_Deformation_results` 开头的目录，可能选中旧批次。现场标定数据不随仓库分发。

| 文件 | 用途 |
| --- | --- |
| `T_svd.txt` | 齐次刚性变换矩阵。项目[离线配准脚本](../external/vive_tracker/Iteratively_process_data/release/ransac_svd_nl_2_release.py)输出 4 × 4 矩阵 |
| `ransac_inliers.txt` | 首行为表头，随后每行依次给出源点和目标点的三维坐标，共六列 |
| `rotation_matrix.npy` | 可选的 3 × 3 方向变换矩阵。缺失时使用代码内置矩阵，须独立复核航向 |

重新加载本机配置，在观察终端检查格式。此处只核对数值与矩阵维度，配准精度仍需用独立控制点验证。

```bash
source environment.local
"$MMRHP_PYTHON" - <<'PY'
import os
from pathlib import Path
import numpy as np

root = Path(os.environ["MMRHP_CALIBRATION_RESULTS_DIR"])
transform = np.loadtxt(root / "T_svd.txt")
points = np.loadtxt(root / "ransac_inliers.txt", skiprows=1, ndmin=2)
assert transform.shape == (4, 4) and np.isfinite(transform).all()
assert points.shape[1] == 6 and len(points) >= 3 and np.isfinite(points).all()
rotation = root / "rotation_matrix.npy"
if rotation.is_file():
    matrix = np.load(rotation, allow_pickle=False)
    assert matrix.shape == (3, 3) and np.isfinite(matrix).all()
print(root, "内点数", len(points), "方向矩阵", rotation if rotation.is_file() else "内置")
PY
```

### 3.2 核对坐标与尺度

[位姿变换器](../experiment/_Sys/advanced_vr2sx_transformer.py)先用 SVD 矩阵配准位置，再在 XZ 平面构建三次径向基函数（RBF）插值，最多使用 50 个控制点。查询点超出模型工作范围时，仅保留刚性变换结果。航向由独立的方向矩阵计算。

[位姿发布器](../experiment/_Sys/coordinate_publisher_with_rbf.py)将校正后的 X、Z 分量作为场地平面坐标，补偿 Tracker 至车体参考点的偏移，再应用 `similarity_matrix`。当前代码使用 0.025 m 的纵向偏移量，平面尺度约为 32.78。发布前翻转变换结果的第二个坐标分量，并按 `90° − 场地航向角` 计算 ROS 航向，写入四元数。**地图位移和模型车在场地中的位移具有不同尺度**，报告误差与速度时应写明坐标系、单位和比例。

两个上游话题均为 `geometry_msgs/msg/PoseWithCovarianceStamped`，默认 `frame_id` 为 `real_world`，数值已采用 ROS 地图约定。

| 话题 | 消费方与用途 |
| --- | --- |
| `/real_world/follow_adtruck/transformed_with_covariance` | 主车启动器接收第一条实时位姿生成车辆，R2V 持续读取后续观测 |
| `/real_world/follow_adtruck/transformed_with_covariance_initial` | 发布器缓存首个有效位姿，以 1 Hz 更新消息时间戳并重发同一位姿，供定位初始化 |

[初始化桥](../experiment/_Sys/tools/initialpose_bridge.py)将首帧标记为 `map`，保持位置和四元数不变。主车生成与 R2V 则将 ROS 的 Y 坐标和航向角取反后写入 CARLA。外接其他定位系统时应在上游完成场地配准，保留上述两个接口，避免重复翻转坐标。基站、Tracker 安装位置或地图改变后，须重新核对参考点、比例与朝向。

## 4. 分终端建立沙盘会话

每个步骤通过后再进行下一步。持续运行的进程留在各自终端。观察终端中，`ros2 topic hz` 和未带 `--once` 的 `ros2 topic echo` 命令会持续运行，观察数秒后用 Ctrl+C 结束。

### 终端 A · CARLA

源码版 CARLA 使用下列入口。等待编辑器完成加载，若场景尚未运行，单击 **Play**。

```bash
(cd "$CARLA_ROOT" && make launch)
```

在观察终端查询当前世界和可用关卡，确认目标场景可用。[世界启动器](../experiment/_Sys/car/world_launcher.py)会在需要时加载该关卡。

```bash
"$MMRHP_PYTHON" - <<'PY'
import carla
client = carla.Client("localhost", 2000)
client.set_timeout(10)
print("当前场景", client.get_world().get_map().name)
print("沙盘关卡", [name for name in client.get_available_maps() if "fsm_lab" in name])
PY
```

### 终端 B · 选择位姿源

**B1 固定输入。** 只检查初始化时运行[固定位姿发布器](../experiment/_Sys/tools/fixed_pose_test_publisher.py)。下列参数是该脚本的默认值，位置采用地图坐标，航向单位为度。

```bash
./experiment/_Sys/run_fixed_pose_test.sh --x -7.0250 --y 50.8108 --z 0.0016 --yaw 181.5471 --rate 20
```

**B2 实体模型车。** 先让车辆停在已确认的起始位置。保持静止直至主车生成和定位初始化均完成，以免首次实时观测与缓存首帧不一致。

```bash
test -s "${MMRHP_CALIBRATION_RESULTS_DIR:?请在本机配置中指定标定目录}/T_svd.txt" &&
  test -s "$MMRHP_CALIBRATION_RESULTS_DIR/ransac_inliers.txt" &&
  ./experiment/_Sys/run_pub_coor.sh
```

在观察终端核对发布者数量、位姿和频率。固定输入默认 20 Hz，GTS 目标周期为 0.02 秒。首帧内容应与车辆起始位置一致。若首帧错误，停止相关进程，纠正位姿源后重新初始化。

```bash
pose=/real_world/follow_adtruck/transformed_with_covariance
ros2 topic info -v "$pose"
ros2 topic echo --once "${pose}_initial"
ros2 topic hz "$pose"
```

### 终端 C · 主车、点云与 Autoware

```bash
./experiment/_Sys/car/test_run_car.sh
```

[主启动器](../experiment/_Sys/car/test_run_car.sh)负责世界、主车、RViz、点云桥和初始化桥，由 Agent 启动 Autoware。无需另开第二套 Autoware 或点云桥。默认关闭 CARLA GNSS 自动初始化，初始位姿由终端 B 提供。

在观察终端依次检查时钟、定位服务和点云。

```bash
ros2 topic echo --once /clock
ros2 service type /localization/initialize
ros2 topic hz /sensing/lidar/top/outlier_filtered/pointcloud
ros2 topic hz /sensing/lidar/concatenated/pointcloud
ros2 topic echo --once /api/localization/initialization_state
```

[点云桥](../experiment/_Sys/tools/pointcloud_xyzircaedt_bridge.py)将 `/carla_pointcloud` 转为定位和感知所需格式。初始化桥等候首帧、定位点云和服务就绪，默认以自动模式将初值提交给 Autoware，成功后停止重试。检查 `experiment/_Sys/logs/log_initialpose_bridge_*.log` 中的 `Autoware initialization succeeded`，并确认 RViz 显示定位已初始化。固定输入实验到此结束。

### 终端 D · R2V 位姿校正

确认 CARLA 中已有角色 `pygame_adtruck`，并且终端 B 运行 GTS。保持驱动断开。

```bash
./experiment/_Sys/run_r2v.sh
```

在观察终端确认实时位姿的时间戳持续递增，再检查位姿接收与写入事件。

```bash
ros2 topic echo /real_world/follow_adtruck/transformed_with_covariance --field header.stamp
ros2 topic hz /fsm_sandbox/timing/r2v_ingest
ros2 topic hz /fsm_sandbox/timing/r2v_write_tail
ros2 topic info -v /control/command/control_cmd
```

通过已知位置与朝向的对照，核实实体位移方向、地图比例和 CARLA 主车朝向。两类事件的 `header.frame_id` 包含可配对的 `corr` 编号，`time_ref` 使用单调时钟。写入事件中的 `target_frame` 只是提示值。

[R2V 节点](../experiment/_Sys/car/r2v/carla_update_vehicle_handler.py)默认保留 CARLA 车辆物理，在外部观测中断时以 50 Hz 定时器补写最后位姿。与此同时，GTS 默认跳过无效帧，小于变化阈值的有效帧也可能复用位置。判断测量是否有效时，应同时比较实时话题、输入变化和写入事件。仅凭画面中主车静止无法判断 GTS 是否正常。

## 5. 在独立会话验收 CAMEL V2

**先按第 8 节关闭现有会话。** 台架试验不需要 CARLA 或 Autoware 进程。软件测试会在 ROS 图上发布测试命令，先确认没有运行中的实体控制节点。实物验收按[执行端手册](../experiment/_Sys/car/v2r/readme.md)和[分阶段清单](../experiment/_Sys/car/v2r/CAMEL_V2_MIGRATION_CHECKLIST.md)实施。以下命令使用独立台架终端，已按第 2 节加载环境。

### 5.1 编译和接口检查

本机需另备 `external/CAMEL/`，其中包含 `tools/arduino/bin/arduino-cli`、Mega 桥接固件及 RF-NANO 整车控制固件。先在无动力输出的条件下验证配置、协议、伪串口与固件编译。

```bash
./experiment/_Sys/car/v2r/test_camel_v2_preburn.sh
./experiment/_Sys/car/v2r/run_camel_raised_chain_test.sh --dry-run
./experiment/_Sys/car/v2r/run_camel_steering_calibration.sh --dry-run
```

核查预检结果、固件源码哈希及测试是否跳过。上述命令不上传固件，也不执行真实车辆动作。由操作者按执行端手册分别确认两块板的端口、固件版本和烧录结果。将确认过的 **Mega** 串口写入本机配置的 `MMRHP_V2R_PORT`，重新加载 `environment.local`。

### 5.2 中立通信验证

在驱动电源断开的条件下执行。以下命令在子进程内显式指定[仓库中立配置](../experiment/_Sys/car/v2r/pc/config/v2r_latency_config.yaml)，覆盖当前环境可能存在的动作配置。先检查布尔开关、串口读写权限及固件源码。**检查通过后会自动打开指定串口并发送中立帧。** 子进程退出后，原终端的环境变量保持原值。

```bash
(
  set -e
  source experiment/_Sys/initial_config.bash
  export MMRHP_V2R_PORT="${MMRHP_V2R_PORT:?请指定已核对的 Mega 串口}"
  export MMRHP_CAMEL_V2_CONFIG="$PWD/experiment/_Sys/car/v2r/pc/config/v2r_latency_config.yaml"
  "$MMRHP_PYTHON" - <<'PY'
import os
from pathlib import Path
import yaml

config = Path(os.environ["MMRHP_CAMEL_V2_CONFIG"]).resolve()
port = Path(os.environ["MMRHP_V2R_PORT"])
print("中立配置", config, "Mega 串口", port)
if not port.is_char_device() or not os.access(port, os.R_OK | os.W_OK):
    raise SystemExit("请核对串口设备和读写权限")
if yaml.safe_load(config.read_text(encoding="utf-8"))["camel_v2"]["actuation_enabled"] is not False:
    raise SystemExit("执行输出未明确关闭，停止测试")
PY
  "$MMRHP_PYTHON" experiment/_Sys/car/v2r/pc/camel_v2_preflight.py --config "$MMRHP_CAMEL_V2_CONFIG"
  ./experiment/_Sys/run_v2r.sh camel_v2
)
```

确认日志显示 `DISABLED (neutral only)`、Mega 就绪及收到 RF-NANO 确认。检查 `experiment/_Sys/logs/transceiver_latency_*.csv`，发送帧中的 `linear_command`、`angular_command` 均应为零，按 `sequence_id` 配对 `CMD_SENT` 和 `MEGA_NRF_ACK`。出现持续失败、意外输出或端口占用时停止测试。完成后按 Ctrl+C 并等待串口释放。

### 5.3 分阶段验证物理响应

先完成清单中无动力通信和转向外设验收，再进入架空驱动试验。确认驱动轮可靠架空、前轮活动范围无障碍、动力电源限流且能立即切断，已退出 V2R、Autoware 和其他控制发布器。**下列两个命令均会使用临时配置启用真实执行动作，应分别运行。** 发现运动方向错误、异响或异常电流时立即切断动力。

转向标定使用独立的交互终端，纵向目标固定为零。按提示输入目标轮角和左右实测角，`c` 回中，`q` 退出。检查 `experiment/_Sys/logs/camel_steering_calibration/` 中的 `steering_measurements.csv`。

```bash
./experiment/_Sys/car/v2r/run_camel_steering_calibration.sh \
  --port "${MMRHP_V2R_PORT:?请指定 Mega 串口}" --confirm-raised
```

架空链路试验包含转向、前进、滑行和后退。执行结束后，按实际观察填写结果。核查 `experiment/_Sys/logs/camel_raised_tests/` 中对应的 `raised_chain_result.txt`，分别记录 `software_result` 和 `physical_result`。`UNVERIFIED` 表示尚未确认物理动作。

```bash
./experiment/_Sys/car/v2r/run_camel_raised_chain_test.sh \
  --port "${MMRHP_V2R_PORT:?请指定 Mega 串口}" --confirm-raised
```

### 5.4 动态实验准入

依据验收清单逐项记录执行方向、回中、档位、通信中断和超时行为。架空试验通过后，按清单的低速落地阶段标定 A/B 档前进与后退的速度映射，并记录电池状态、负载、轮角、电流和温升。车辆采用开环驱动，须用 GTS 或独立计时测定实际速度。未经现场复核的默认曲线不能作为速度真值。

为该车辆准备独立的本机 YAML 副本，保留仓库默认的 `actuation_enabled: false`。只有完成对应阶段验收、确定可用的接管及断电措施后，才允许在本机试验配置中启用动作。开关须写成 YAML 布尔值，带引号的 `"false"` 是非空字符串，当前程序会将它解析为已启用。留存固件版本、标定表、车辆编号、配置和试验日期。

## 6. 建立动态闭环

按第 4 节重启 A、B2、C、D。在驱动电源断开的条件下，以第 5.2 节中立配置接入 Autoware，核对 `/control/command/control_cmd` 的发布方和消息类型。默认 `auto` 支持 `autoware_control_msgs/msg/Control` 与旧版 `autoware_auto_control_msgs/msg/AckermannControlCommand`。确认记录出现 `AUTOWARE_CMD_RX`，发送帧仍为中立。结束这次中立会话，核实车辆静止且无待执行的运动指令。

### 终端 E · V2R

[CAMEL 节点](../experiment/_Sys/car/v2r/pc/camel_v2_control_publisher.py)默认使用 AUTO 模式。将 `MMRHP_CAMEL_V2_CONFIG` 明确指定为已完成车辆标定与现场复核的本机配置绝对路径。以下预检仅验证配置及协议，无法判断车辆是否具备上电条件。

```bash
(
  set -e
  source experiment/_Sys/initial_config.bash
  export MMRHP_CAMEL_V2_CONFIG="${MMRHP_CAMEL_V2_CONFIG:?请指定本机试验配置}"
  "$MMRHP_PYTHON" - <<'PY'
import os
from pathlib import Path
import yaml

path = Path(os.environ["MMRHP_CAMEL_V2_CONFIG"]).expanduser().resolve()
config = yaml.safe_load(path.read_text(encoding="utf-8"))
if config["camel_v2"]["actuation_enabled"] is not True:
    raise SystemExit("本机试验配置未明确启用动作，停止联调")
print("试验配置", path, "键盘监听", config["manual_control"]["enable_keyboard"])
PY
  "$MMRHP_PYTHON" experiment/_Sys/car/v2r/pc/camel_v2_preflight.py \
    --config "$MMRHP_CAMEL_V2_CONFIG" --require-actuation-enabled
)
```

**检查键盘输入是否冲突。** 启用 `manual_control.enable_keyboard` 时，CAMEL 通过 `pynput` 监听键盘。数字 `1`、`2` 可请求换档，`T` 控制喇叭，`M` 切换模式。这些按键也可能来自场景菜单或其他窗口。联调前须隔离两套键盘输入。若在本机配置中关闭 V2R 键盘监听，空格回零和键盘接管也会失效，应先验证其他接管与断电措施。

通过上述检查后，才可在终端 E 启动允许动作的执行端。

```bash
MMRHP_CAMEL_V2_CONFIG="${MMRHP_CAMEL_V2_CONFIG:?请指定本机试验配置}" \
MMRHP_V2R_PORT="${MMRHP_V2R_PORT:?请指定 Mega 串口}" \
  ./experiment/_Sys/run_v2r.sh camel_v2
```

默认心跳为 50 Hz。首次收到无线确认后，控制器保持中立至少 700 ms。自动控制命令超时 500 ms 或无线确认中断超过 750 ms 会触发回零保护。链路恢复后会重新经过中立窗口。以上是默认软件设置，现场应核对实际配置和实测行为。中立命令对应滑行，不能替代硬件急停。

### 终端 F · 场景与采集

先确认 `experiment/Validation/` 与 `experiment/_Sys/logs/` 可写，磁盘剩余空间足以容纳本次录包。准备 `tmux` 或受支持的桌面终端。需要 A1 帧时序时，在采集开始前完成第 7 节的帧监听检查。

```bash
df -h experiment/Validation experiment/_Sys
./experiment/_Sys/run_sceneria.sh
```

按[场景指南](../experiment/_integrated_scenario_test/docs/README.md)选择路线。菜单 **10** 启动采集，**12** 检查登记的窗口和日志。核实所需文件持续写入、时间戳有效，再用 **8** 前往回环起点，**3** 执行单圈。导航选项会发送目标及接管请求，操作前应确认试验区和设备状态。记录会话编号、路线、速度范围、现场标定版本和延迟注入参数。先记录无延迟注入的基线，再比较单一扰动条件。

## 7. 数据验收

如需分析 A1 帧时序，先检查 `/fsm_sandbox/timing/carla_frame_start` 是否有发布者。若没有，在另一个已加载环境的终端启动[被动帧监听器](../experiment/_Sys/car/r2v/carla_frame_listener.py)，避免重复发布。该节点记录主机收到 CARLA 帧回调的时刻。

```bash
source experiment/_Sys/initial_config.bash
"$MMRHP_PYTHON" experiment/_Sys/car/r2v/carla_frame_listener.py
```

| 数据 | 核查内容 |
| --- | --- |
| 轨迹 | `experiment/Validation/C_path_trajectory_gt/data/` 中路径、规划轨迹、实测位姿均有有效数据，时间范围覆盖本轮任务 |
| 时延 | A1 的 `r2v_latency_*.csv` 和 B 的 `planner_timing_*.csv` 有效行数、配对率和时钟定义。原始表缺少融合所需的 `ros_time`，需先建立可靠的时间对应关系 |
| 执行端 | `experiment/_Sys/logs/` 中的 `transceiver_latency_*.csv` 和 `timing_log_*.csv` 可追溯接收、目标生效、发帧和无线确认。按序号去重，分别统计失败和超时 |
| 定位回放 | 启用 A2 时，用 `ros2 bag info` 检查 `experiment/Validation/A_2_visual_location_error/bags/` 下对应录包的时长、话题和消息数 |

无线确认只覆盖发帧和无线回执。若研究对象为执行器响应，还需外部位姿、惯性或其他独立观测。归档时按实际时间范围匹配各进程，分开保存原始数据和分析结果，记录各时钟来源与尺度。缺失时钟映射或测量区间不重合时，保留单段统计，不报告整条链路的时延。

## 8. 下线与故障定位

1. 正常结束时，先结束运动任务并确认车辆静止、驱动回零，再切断动力。遇到失控或意外动作时，优先使用现场独立断电措施。
2. 终端 E 按 Ctrl+C，等待退出中立帧和串口清理完成。默认退出中立时长为 300 ms。
3. 终端 F 选 **11** 停止采集，核对输出后选 **0** 退出。若单独启动帧监听器，在其终端按 Ctrl+C。
4. 依次停止 D、C、B，最后停止 A 的 CARLA 仿真。仅执行初始化或配准的实验跳过未启用的终端。

| 现象 | 排查顺序 |
| --- | --- |
| 主车一直等待位姿 | 检查 B 的实时话题、域 46 和唯一发布者。首帧话题不能代替实时输入 |
| 定位未初始化 | 检查初值与地图是否一致，再查点云、`/localization/initialize` 服务及初始化桥日志，避免重复运行点云桥或同时使用 GNSS 初始化 |
| 主车位置不变或方向相反 | 先核对 Tracker 是否有新观测、R2V 是否在补写旧帧，再查 XZ 平面、车体偏移、地图比例和坐标符号 |
| CAMEL 无回执 | 检查 Mega 端口及串口占用、就绪状态、双端固件和无线参数。保持动力断开，重新执行中立验证 |
| 有回执但车辆不动 | 先区分中立验证和动态试验，检查实际加载的配置、控制消息类型、目标值、控制模式、超时事件和换档保持状态。不要通过放宽保护阈值排查故障 |
| 采集窗口存在但数据为空 | 查 `experiment/Validation/logs/` 与 `experiment/_integrated_scenario_test/logs/`，核对发布频率、消息类型、子进程 Python 环境和帧时序来源 |
