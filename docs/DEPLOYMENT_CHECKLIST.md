# MMRHP 实验前检查表

在仓库根目录用 Bash 执行下列检查。先完成共用检查，再选 Town10HD 或 FSM Lab。若只检查固定位姿初始化，可跳过 Tracker 和实车两节。安装、启动顺序与故障排查见[项目说明](README.md)。

## 共用环境

- [ ] 记录本次代码版本和地图版本。执行 `git lfs pull` 后，`git lfs ls-files -s` 中所选地图的点云显示 `*`。
- [ ] 已配置 ROS 2 Humble、CycloneDDS、Python 3.10、CARLA 及匹配的 Python API，并完成 Autoware 构建。
- [ ] 首次部署用 `cp -n environment.example environment.local` 创建本机配置，按实际安装位置设置 `CARLA_ROOT` 和 `AUTOWARE_ROOT`。本机配置不提交到 Git。
- [ ] 本机 2000 端口没有被另一套仿真占用。观察终端与被测系统使用相同的 ROS 域和 DDS 配置。

## Town10HD 纯软件仿真

- [ ] 按 [Town10HD 部署说明](external/autoware_carla/README.md) 核对 CARLA 0.9.16、Unreal Engine 4.26 编辑器和 Autoware 版本。需要时在本机配置中设置 `CARLA_EDITOR` 和 `MMRHP_CARLA_PYTHON_PATH`。
- [ ] 三项地图校验均返回 `OK`，启动预检通过。

```bash
(cd external/autoware_carla/maps/Town10HD && sha256sum -c checksums.sha256)
./external/autoware_carla/scripts/validate-stack.sh
```

- [ ] 启动后确认时钟、车速、GNSS 与激光雷达点云均持续更新，RViz 中完成定位并生成规划轨迹。

## FSM Lab 沙盘

- [ ] 已备好 CARLA 可加载的 `fsm_lab_sandbox_right_hand_driving_scene` 关卡和对应的 Autoware 地图。关卡需另行部署。
- [ ] 在每个沙盘终端激活 Python 环境并执行 `source environment.local`。需要 ROS 插件时已构建 `external/op_ros_plugins`，或通过 `OP_ROS_PLUGINS_ROOT` 选择其他工作区。
- [ ] 先检查启动路径与地图，再确认所选解释器能导入实际依赖。这组命令不启动仿真和 ROS 节点。

```bash
source environment.local
MMRHP_VALIDATE_ONLY=1 ./experiment/_Sys/car/test_run_car.sh
MMRHP_DRY_RUN=1 FREE_MAP_NAME=fsm_lab_sandbox_right_hand_driving_scene \
  ./external/op_agent/start_ros2.sh pygame_adtruck fsm_lab_sandbox_right_hand_driving_scene
source experiment/_Sys/initial_config.bash
"$MMRHP_PYTHON" -c 'from carla import Client; import rclpy, leaderboard, srunner, transforms3d, setproctitle'
```

- [ ] 仅启用一个位姿源。固定位姿模式保持 V2R 断开。使用 Vive 时先完成下节检查。
- [ ] 启动后在 ROS 域 46 检查实时位姿与首帧话题、主车 `pygame_adtruck`、定位点云和初始化服务。接入 R2V 后核实外部位姿时间戳持续更新。

### 使用 Vive Tracker 时

- [ ] SteamVR 能识别 `tracker_1`。已核对基站位置、坐标轴、地图变换、车体偏移和航向。
- [ ] 已在本机另备本场地的标定文件，并在 `environment.local` 中导出 `MMRHP_CALIBRATION_RESULTS_DIR`。标定结果不随仓库分发。若需覆盖内置方向矩阵，另备 `rotation_matrix.npy`。

```bash
test -s "${MMRHP_CALIBRATION_RESULTS_DIR:?请指定现场标定目录}/T_svd.txt" &&
  test -s "$MMRHP_CALIBRATION_RESULTS_DIR/ransac_inliers.txt" &&
  echo "已找到两份标定文件"
```

### 接入 CAMEL V2 实体车时

- [ ] 按 [CAMEL V2 指南](experiment/_Sys/car/v2r/readme.md) 核对固件和串口。预烧录测试依赖另备的 `external/CAMEL` 固件和 Arduino CLI。
- [ ] 首次联调先断开动力或可靠架空车轮，准备独立断电手段。核实 `MMRHP_CAMEL_V2_CONFIG` 与 `MMRHP_V2R_PORT` 的覆盖值。以下检查仅读取配置和设备权限，不打开串口。

```bash
"$MMRHP_PYTHON" - <<'PY'
import os
from pathlib import Path
import yaml

default = "experiment/_Sys/car/v2r/pc/config/v2r_latency_config.yaml"
path = Path(os.environ.get("MMRHP_CAMEL_V2_CONFIG", default)).expanduser().resolve()
config = yaml.safe_load(path.read_text(encoding="utf-8"))
port = os.environ.get("MMRHP_V2R_PORT", config["serial_config"].get("port", "/dev/ttyUSB0"))
print(path, port)
if config["camel_v2"]["actuation_enabled"] is not False:
    raise SystemExit("首次联调要求 actuation_enabled 为布尔值 false")
if not Path(port).is_char_device() or not os.access(port, os.R_OK | os.W_OK):
    raise SystemExit("请核对串口设备和读写权限")
PY
```

- [ ] 首次启动确认日志显示 `DISABLED (neutral only)`，串口握手正常且收到无线确认。架空测试和转向标定会临时启用动作，须单独验收。核对转向、限幅、失联回中和机械响应后再评估落地条件。

## 开始采集前

- [ ] 确认采集目录可写、磁盘空间充足。沙盘场景主控可使用 `tmux` 或受支持的图形终端。
- [ ] 记录会话 ID、路线、速度范围、标定版本与延迟注入参数。开始采集后核实所需文件持续写入，时间戳有效，再执行正式实验。
