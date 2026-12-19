# MMRHP_open 新设备部署检查表

适用范围：
- 当前仓库副本：MMRHP_open
- 启动顺序：
  1. 启动 CARLA 并点击 play
  2. 运行 experiment/_Sys/run_pub_coor.sh
  3. 运行 experiment/_Sys/car/test_run_car.sh
  4. 运行 experiment/_Sys/run_r2v.sh
  5. 运行 experiment/_Sys/run_v2r.sh
  6. 运行 experiment/_Sys/run_sceneria.sh

本文目标：
- 在处理运行环境前，先确认仓库内容、外部源码、副本内路径和运行前提是否齐全。
- 将“仓库迁移问题”和“系统环境问题”拆开检查。

## 0. 结论边界

当前 MMRHP_open 已完成：
- 关键入口脚本不再默认回指旧仓库目录。
- 外部源码目录已迁入 external/。
- GTS 所需标定目录已迁入 experiment/_Sys/。

当前 MMRHP_open 未包含：
- /opt/ros/humble
- CARLA 安装目录
- Autoware install 工作区
- 串口设备本身
- SteamVR/Vive 运行环境

因此，新设备需要同时满足：
- 仓库内容检查通过
- 系统环境检查通过

## 1. 仓库内容总检查

在仓库根目录执行：

```bash
cd <repo-root>
```

确认以下目录存在：

```bash
test -d experiment/_Sys
test -d experiment/_integrated_scenario_test
test -d experiment/Validation
test -d external/op_bridge
test -d external/packages/1_vive_tracker
test -d external/packages/7_autoware_comm
test -d external/source_code/tracker2carla
test -d external/workspace_autoware
```

确认 GTS 标定结果目录存在：

```bash
test -d experiment/_Sys/RANSAC_SVD_Deformation_results
test -d experiment/_Sys/RANSAC_SVD_Deformation_results_1208
test -d experiment/_Sys/RANSAC_SVD_Deformation_results_260209
test -d experiment/_Sys/RSR_results_1205
```

若以上任一目录不存在：
- 先不要启动系统。
- 先重新执行：

```bash
./tools/sync_external_dependencies.sh
```

## 2. 环境变量检查

以下环境变量属于运行前提：

```bash
CARLA_ROOT
CARLA_UE4_ROOT
AUTOWARE_ROOT
OP_BRIDGE_ROOT
SCENARIO_RUNNER_ROOT
OP_ROS_PLUGINS_ROOT
OP_AGENT_ROOT
MMRHP_PYTHON
```

仓库路径由脚本位置自动计算，不依赖用户名、clone 目录或当前工作目录。
不要在 shell profile 中设置 `MMRHP` 或 `MMRHP_ROOT`。

建议从模板创建本机配置：

```bash
cp environment.example environment.local
# 编辑后加载：
source environment.local
```

默认路径规则：

```bash
CARLA_ROOT=${CARLA_UE4_ROOT:-$HOME/Carla/carla}
AUTOWARE_ROOT=$HOME/autoware
OP_BRIDGE_ROOT=<repo-root>/external/op_bridge
SCENARIO_RUNNER_ROOT=<repo-root>/external/scenario_runner
OP_ROS_PLUGINS_ROOT=<repo-root>/external/op_ros_plugins
OP_AGENT_ROOT=<repo-root>/external/op_agent
MMRHP_ROOT=<repo-root>
MMRHP_PYTHON=$(command -v python3)
```

如果仓库内 ROS 插件尚未构建，会继续尝试
`$HOME/Carla/carla-ros-bridge`。其他安装位置必须显式设置
`OP_ROS_PLUGINS_ROOT`。

构建仓库内插件：

```bash
cd <repo-root>/external/op_ros_plugins
source /opt/ros/humble/setup.bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
```

检查方式：

```bash
printf '%s\n' "$CARLA_ROOT" "$AUTOWARE_ROOT" "$OP_BRIDGE_ROOT" "$SCENARIO_RUNNER_ROOT" "$OP_ROS_PLUGINS_ROOT" "$OP_AGENT_ROOT" "$MMRHP_PYTHON"
```

最低要求：
- CARLA_ROOT 非空，且包含 CARLA 可执行环境。
- AUTOWARE_ROOT 非空，且存在 install/setup.bash。
- OP_BRIDGE_ROOT 非空，且能提供 op_bridge Python 模块。
- SCENARIO_RUNNER_ROOT 非空。
- OP_ROS_PLUGINS_ROOT 在使用 fsm_lab 地图时应可用。
- OP_AGENT_ROOT 非空，且存在 Autoware agent 的启动脚本。RViz 资源是可选项，缺失时启动脚本会跳过 RViz。
- `MMRHP_PYTHON` 必须能同时 import `rclpy` 和 `carla.Client`。可以指向系统 Python、虚拟环境或 Conda 环境。

推荐检查：

```bash
test -f "$AUTOWARE_ROOT/install/setup.bash"
test -d "$OP_BRIDGE_ROOT"
test -d "$SCENARIO_RUNNER_ROOT"
test -d "$OP_AGENT_ROOT"
test -x "$MMRHP_PYTHON"
```

主调用链预检，不启动模拟器或 ROS 节点：

```bash
cd <repo-root>
MMRHP_VALIDATE_ONLY=1 ./experiment/_Sys/car/test_run_car.sh
```

## 3. ROS 与 Python 依赖检查

系统级依赖：

```bash
test -f /opt/ros/humble/setup.bash
"$MMRHP_PYTHON" -c "import rclpy"
"$MMRHP_PYTHON" -c "import carla; assert hasattr(carla, 'Client')"
"$MMRHP_PYTHON" -c "import serial"
"$MMRHP_PYTHON" -c "import pynput"
"$MMRHP_PYTHON" -c "import transforms3d"
"$MMRHP_PYTHON" -c "import setproctitle"
```

如果场景管理器需要完整功能，再检查：

```bash
"$MMRHP_PYTHON" -c "import numpy"
command -v tmux
```

说明：
- 缺少 rclpy、carla、serial、pynput、transforms3d、setproctitle 中任意一项，都可能导致 2-6 步失败。
- 如果默认 `python3` 无法同时导入 ROS 2 与 CARLA，请在 `environment.local` 中显式设置 `MMRHP_PYTHON`。
- 当前 CARLA Python API 由 `carla0916` conda 环境中的 wheel 提供；`initial_config.bash` 会先检查所选 Python 是否已经能 import `carla.Client`，成功时不会再用 `PYTHONPATH` 覆盖它。
- fsm_lab 地图文件应位于 `external/op_agent/autoware-contents/maps/fsm_lab_maps`，或位于其下以 CARLA map name 命名的子目录；至少需要 `lanelet2_map.osm`、`pointcloud_map.pcd`、`map_projector_info.yaml`。
- 缺少 tmux 不一定阻塞，但会影响场景管理器的进程拉起体验。

## 4. 硬件与设备检查

### 4.1 CARLA 服务器

检查 CARLA 是否可启动，且启动后手工点击 play：

```bash
cd "$CARLA_ROOT"
```

### 4.2 串口设备

V2R 默认依赖：

```bash
/dev/ttyUSB0
```

检查：

```bash
test -e /dev/ttyUSB0
ls -l /dev/ttyUSB0
```

如果设备名不是 /dev/ttyUSB0，需要在 V2R 节点参数层修改或映射。

### 4.3 SteamVR / Vive

GTS 路径依赖 SteamVR / Vive Tracker 运行环境。
如果新设备没有该硬件或驱动，run_pub_coor.sh 不会正常工作。

## 5. 启动链逐步检查

## 5.1 第一步：CARLA

检查项：
- CARLA 可启动。
- 地图可加载。
- 点击 play 后仿真处于运行状态。

失败常见原因：
- CARLA_ROOT 未设置。
- 显卡驱动或显示环境不完整。

## 5.2 第二步：run_pub_coor.sh

入口：
- experiment/_Sys/run_pub_coor.sh

直接依赖：
- experiment/_Sys/coordinate_publisher_with_rbf.py
- experiment/_Sys/advanced_vr2sx_transformer.py
- experiment/_Sys/RANSAC_SVD_Deformation_results*
- external/op_bridge/op_bridge/fsm_lab_simulation

检查项：

```bash
test -f experiment/_Sys/run_pub_coor.sh
test -f experiment/_Sys/coordinate_publisher_with_rbf.py
test -f experiment/_Sys/advanced_vr2sx_transformer.py
test -d experiment/_Sys/RANSAC_SVD_Deformation_results_1208
test -d external/op_bridge/op_bridge/fsm_lab_simulation
```

运行级前提：
- Vive Tracker 可用。
- 标定结果目录存在且内部文件完整。
- OP_BRIDGE_ROOT 或 MMRHP_FSM_LAB_SIMULATION_PATH 能提供相应 Python 模块。

## 5.3 第三步：test_run_car.sh

入口：
- experiment/_Sys/car/test_run_car.sh

直接依赖：
- experiment/_Sys/car/world_launcher.py
- experiment/_Sys/car/test_vehicle_launcher.py
- TEAM_AGENT 指向的 test_ego_vehicle_initializer2.py

检查项：

```bash
test -f experiment/_Sys/car/test_run_car.sh
test -f experiment/_Sys/car/world_launcher.py
test -f experiment/_Sys/car/test_vehicle_launcher.py
test -f experiment/_Sys/car/test_ego_vehicle_initializer2.py
```

运行级前提：
- AUTOWARE_ROOT 有效。
- OP_BRIDGE_ROOT 有效。
- SCENARIO_RUNNER_ROOT 有效。
- OP_AGENT_ROOT 有效。
- CARLA 已处于 play 状态。

## 5.4 第四步：run_r2v.sh

入口：
- experiment/_Sys/run_r2v.sh

直接依赖：
- experiment/_Sys/car/r2v/carla_update_vehicle_handler.py

检查项：

```bash
test -f experiment/_Sys/run_r2v.sh
test -f experiment/_Sys/car/r2v/carla_update_vehicle_handler.py
```

运行级前提：
- 第三步已成功拉起 ego vehicle。
- /real_world/follow_adtruck/transformed_with_covariance 有消息输入。

## 5.5 第五步：run_v2r.sh

入口：
- experiment/_Sys/run_v2r.sh

直接依赖：
- experiment/_Sys/car/v2r/pc/keyboard_auto_Timing.py
- experiment/_Sys/car/v2r/pc/config/v2r_latency_config.yaml
- /dev/ttyUSB0

检查项：

```bash
test -f experiment/_Sys/run_v2r.sh
test -f experiment/_Sys/car/v2r/pc/keyboard_auto_Timing.py
test -f experiment/_Sys/car/v2r/pc/config/v2r_latency_config.yaml
test -e /dev/ttyUSB0
```

运行级前提：
- 串口设备可访问。
- pyserial 可用。
- Arduino / nRF 链路正常。

## 5.6 第六步：run_sceneria.sh

入口：
- experiment/_Sys/run_sceneria.sh

直接依赖：
- experiment/_integrated_scenario_test/scripts/enhanced_integrated_scenario_launcher.sh
- experiment/_integrated_scenario_test/scripts/enhanced_integrated_scenario_test.py
- experiment/Validation

检查项：

```bash
test -f experiment/_Sys/run_sceneria.sh
test -f experiment/_integrated_scenario_test/scripts/enhanced_integrated_scenario_launcher.sh
test -f experiment/_integrated_scenario_test/scripts/enhanced_integrated_scenario_test.py
test -d experiment/Validation
```

运行级前提：
- Python 模块齐全。
- 终端后端可用，推荐 tmux。
- Validation 子目录具备日志和数据写入权限。

## 6. 推荐的启动前一次性检查命令

在仓库根目录执行：

```bash
pwd
python3 --version
printf '%s\n' "$CARLA_ROOT" "$AUTOWARE_ROOT" "$OP_BRIDGE_ROOT" "$SCENARIO_RUNNER_ROOT" "$OP_ROS_PLUGINS_ROOT" "$OP_AGENT_ROOT" "$MMRHP_PYTHON"
test -f /opt/ros/humble/setup.bash && echo ROS_OK
test -d external/op_bridge && echo EXT_OP_BRIDGE_OK
test -d experiment/_Sys/RANSAC_SVD_Deformation_results_1208 && echo CALIB_OK
test -e /dev/ttyUSB0 && echo SERIAL_OK
command -v tmux && echo TMUX_OK
```

## 7. 当前状态说明

就仓库迁移而言，当前已经完成：
- 调用链上的关键脚本去旧仓库路径。
- 外部源码迁入 external/。
- GTS 标定数据迁入 experiment/_Sys/。

当前还未处理的，不属于仓库内容缺失，而属于目标设备环境建设：
- ROS2 / Autoware / CARLA 安装
- 串口权限
- SteamVR / Vive 硬件链路
- 图形终端 / tmux

## 8. 下一步建议

当本清单检查通过后，再进入下一阶段：
- 逐项搭建运行环境
- 逐步执行 1-6 启动链
- 对每一步记录成功标志和失败日志
