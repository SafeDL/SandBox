# Town10HD 纯软件仿真操作手册

本实验在 CARLA 的 Town10HD 场景中运行 Autoware，检验虚拟传感器、定位、路径规划与车辆控制能否形成闭环。验收依据包括 ROS 2 话题的连续性、RViz 中的定位与规划状态，以及虚拟车辆对控制指令的响应。实验范围不涉及实体车、外部位姿测量或无线通信。接入这些设备时，请参阅[硬件在环实验手册](hardware-in-the-loop.md)。

## 1. 确认实验环境

先按[部署指南](deployment.md)安装 CARLA、ROS 2 和 Autoware。以下命令均在仓库根目录的 Bash 终端中执行。请为本实验打开三个独立终端，避免加载 FSM Lab 的 `initial_config.bash`。两套系统默认使用同一个 CARLA 服务端口，运行前应先退出其他仿真实例。

[版本清单](../external/autoware_carla/manifest/autoware.lock)记录的参考组合为 ROS 2 Humble、CARLA 0.9.16、Python 3.10（`cp310`）和 Autoware 提交 `e0baba82457bee4a7f08b12a93a7477670bb3e49`。本手册采用 Unreal Engine 4.26 编辑器启动 CARLA 源码工程。目录结构和启动参数见[仿真模块说明](../external/autoware_carla/README.md)。

### 1.1 本机配置

两个启动脚本均自动读取仓库根目录的 `environment.local`。首次配置时用下列命令复制[模板](../environment.example)，已有配置会保留。

```bash
cp -n environment.example environment.local
```

按实际安装路径编辑该文件。若使用[项目 Conda 环境](../environment_mmrhp.yml)，仍需确认 CARLA 的 Python 包与服务端版本一致。

| 变量 | 取值与用途 |
| --- | --- |
| `CARLA_ROOT` | CARLA 源码根目录。默认工程为 `$CARLA_ROOT/Unreal/CarlaUE4/CarlaUE4.uproject`，可用 `CARLA_PROJECT` 指定其他工程文件 |
| `CARLA_EDITOR` | 编辑器可执行文件的完整路径。若省略，脚本从 `UE4_ROOT` 和预设目录查找 |
| `AUTOWARE_ROOT` | 已构建的工作区根目录。脚本默认加载该目录下的 `install/local_setup.bash` |
| `MMRHP_CARLA_PYTHON_PATH` | 包含 `carla/` 子目录的 Python 搜索路径，通常为安装对应版本客户端的 `site-packages` 目录 |
| `MMRHP_PYTHON` | 检查 CARLA 客户端导入时使用的解释器，默认 `/usr/bin/python3` |

默认客户端连接 `localhost:2000`，超时参数 `TIMEOUT` 为 60 秒。地图为 `Town10HD`，车辆与传感器模型分别为 `sample_vehicle` 和 `carla_sensor_kit`，初始生成点参数 `SPAWN_POINT` 为 `None`。若指定 `CARLA_MAP` 和 `MAP_PATH`，须确认 CARLA 场景与 Autoware 地图对应。

### 1.2 地图完整性与启动预检

先在终端 1 校验仓库提供的[地图文件](../external/autoware_carla/maps/Town10HD/)。矢量地图描述车道拓扑，点云提供定位参考，投影配置指定本地坐标系。

```bash
(cd external/autoware_carla/maps/Town10HD && sha256sum -c checksums.sha256)
```

确认 `lanelet2_map.osm`、`pointcloud_map.pcd` 和 `map_projector_info.yaml` 三项均显示 `OK`。若克隆后点云仍为 Git LFS 指针，执行 `git lfs pull` 后重新校验。自定义地图需使用与其版本对应的校验清单。

```bash
./external/autoware_carla/scripts/validate-stack.sh
```

[预检脚本](../external/autoware_carla/scripts/validate-stack.sh)依次检查编辑器、工程文件、ROS 环境、地图、所需软件包及 CARLA 客户端导入。出现 `Town10HD CARLA + Autoware stack validation passed.` 后再启动仿真。预检期间不会启动 CARLA 或 ROS 节点。Autoware 提交与参考版本不同时，脚本可能仅发出警告，复现实验时应另行记录版本差异。

## 2. 启动仿真

### 终端 1 · CARLA

```bash
./external/autoware_carla/scripts/start-carla-server.sh
```

[服务端脚本](../external/autoware_carla/scripts/start-carla-server.sh)默认以 Vulkan 打开 Unreal 工程。编辑器加载完成后，若场景尚未运行，单击 **Play**。确认场景持续运行并且 CARLA 开始监听服务端口，再启动 Autoware。保持该终端和编辑器运行。

### 终端 2 · Autoware

```bash
./external/autoware_carla/scripts/start-autoware-carla.sh
```

[启动脚本](../external/autoware_carla/scripts/start-autoware-carla.sh)调用 `autoware_launch/e2e_simulator.launch.xml`，通过 `autoware_carla_interface` 连接仿真器。核对终端打印的地图、客户端路径、主机和端口，等待主车与传感器生成。记录输出的 `RMW_IMPLEMENTATION`、`CYCLONEDDS_URI` 和 `ROS_DOMAIN_ID`，供观察终端核对。

### 终端 3 · ROS 2 观测

启动器修改的环境变量仅对自身及子进程生效。在终端 3 中加载相同的工作区和通信配置。默认 [CycloneDDS 配置](../external/autoware_carla/config/cyclonedds.xml)使用本机回环接口并禁用组播，未指定的 ROS 域默认为 0。

```bash
source "${MMRHP_ENV_FILE:-$PWD/environment.local}"
source "${ROS_SETUP:-/opt/ros/humble/setup.bash}"
source "${AUTOWARE_LOCAL_SETUP:-$AUTOWARE_ROOT/install/local_setup.bash}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"
export CYCLONEDDS_URI="${MMRHP_CYCLONEDDS_URI:-file://$PWD/external/autoware_carla/config/cyclonedds.xml}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
printf '%s\n' "$RMW_IMPLEMENTATION" "$CYCLONEDDS_URI" "$ROS_DOMAIN_ID"
ros2 topic list
```

若在终端 2 单独设置了域或通信参数，先将终端 3 的相应变量调整为相同取值。随后逐条运行下列命令。每次观察多个统计周期，按 `Ctrl+C` 结束当前测量后再执行下一条。

```bash
ros2 topic hz /clock
ros2 topic hz /vehicle/status/velocity_status
ros2 topic hz /sensing/gnss/pose_with_covariance
ros2 topic hz /sensing/lidar/top/pointcloud_before_sync
```

| 观测量 | 验收依据 |
| --- | --- |
| 仿真时钟 | 场景运行期间持续收到时钟消息 |
| 车辆速度 | 主车静止时仍有状态更新。进入自动驾驶后，可用 `ros2 topic echo /vehicle/status/velocity_status` 对照车速与仿真画面 |
| GNSS 位姿 | 定位初始化前持续收到位姿消息 |
| 激光雷达点云 | 主车生成后持续收到点云消息 |

话题可见只能说明 ROS 2 已发现相应接口。测量时应记录各话题的接收频率和中断现象。若只有时钟更新，先排查车辆与传感器的生成过程。

## 3. 在 RViz 中完成导航试验

1. 等待地图显示完整，选择 **Initialize with GNSS**。确认定位初始化完成，主车位置与车道几何相符。
2. 选择 **2D Goal Pose**，在可达车道内指定目标位置和朝向。等待全局路线与局部规划轨迹出现。
3. 在 **Autoware Control** 面板选择 **Auto**。若 **Motion** 显示 **Starting**，确认路线和周边场景无异常后选择 **Accept Start**。
4. 对照 RViz 轨迹、CARLA 主车运动和终端 3 的车速反馈，观察车辆是否沿规划路线行驶并在目标附近停车。

验收时分别记录定位是否成功、规划是否生成、车辆是否起步和是否到达目标。若用于比较实验，同时记录代码版本、地图校验结果、实际起点与目标位姿、车辆和传感器模型，以及试验期间的异常。单次导航成功仅能说明该工况下的功能闭环可运行。

## 4. 退出与故障排查

结束观测后，在终端 3 按 `Ctrl+C` 退出当前命令。在终端 2 按 `Ctrl+C` 停止 Autoware，等待接口及其子节点退出。最后在 Unreal 编辑器中停止场景并关闭编辑器。重新运行前检查原实例是否仍占用服务端口。

| 现象 | 排查方法 |
| --- | --- |
| 找不到编辑器或工程 | 检查 `CARLA_EDITOR` 是否指向有执行权限的文件，检查 `CARLA_PROJECT` 或默认工程路径。显式指定编辑器时脚本只检查该路径 |
| 找不到 `carla` 或接口启动后退出 | 核对客户端与服务端是否同为 0.9.16，检查解释器是否为 Python 3.10，以及 `MMRHP_CARLA_PYTHON_PATH` 下是否直接包含 `carla/` |
| ROS 包缺失或工作区不符 | 根据预检报错核对 `ros2 pkg prefix autoware_launch` 的结果。启动脚本要求其位于 `$AUTOWARE_ROOT/install/` 下。使用新终端并保留默认的 `MMRHP_CLEAN_ROS_ENV=1` |
| 连接超时 | 确认编辑器已进入运行状态，检查客户端的 `HOST`、`PORT` 是否与服务端一致。仅修改客户端端口不会变更服务端监听端口 |
| 观察终端没有消息 | 对照终端 2 的 ROS 域、RMW 和 DDS 配置。默认通信范围限于本机。用 `ros2 topic info -v /clock` 查看发布端 |
| 已定位但车辆未起步 | 依次检查目标是否可达、路线和轨迹是否已生成、自动模式是否可用，以及界面是否仍等待 **Accept Start** |

返回[项目说明](README.md)。
