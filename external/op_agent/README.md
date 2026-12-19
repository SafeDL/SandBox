# FSM Lab 的 Autoware 启动接口与地图

本目录是沙盘实验默认的 `OP_AGENT_ROOT`。[主车初始化程序](../../experiment/_Sys/car/test_ego_vehicle_initializer2.py)调用 [start_ros2.sh](start_ros2.sh)，由该脚本将主车角色名、地图名、探索模式和路线话题依次转交给[启动脚本](../packages/7_autoware_comm/bash/start_ros2.sh)。安装要求见[部署指南](../../docs/deployment.md)，实验流程见[硬件在环实验手册](../../docs/hardware-in-the-loop.md)。

## 启动配置

| 变量 | 解析规则 |
| --- | --- |
| `MMRHP_AUTOWARE_CARLA_LAUNCH_ROOT` | 默认使用 `$OP_AGENT_ROOT/autoware_carla_launch`。所选目录不存在时，回退至 [7_autoware_comm/launch](../packages/7_autoware_comm/launch/) |
| `MMRHP_AUTOWARE_CONTENTS_ROOT` | 默认使用 `$OP_AGENT_ROOT/autoware-contents`，脚本在其 `maps/` 子目录中查找地图 |
| `FREE_MAP_NAME` | 包含 `fsm_lab` 时选择[沙盘启动文件](autoware_carla_launch/carla_simulator_fsm_lab.launch.xml)，其他情况选择[通用启动文件](autoware_carla_launch/carla_simulator_carla.launch.xml) |
| `MMRHP_ENABLE_CARLA_GNSS` | 沙盘分支传给 `gnss_enabled` 的值，默认为 `false`，由外部位姿提供定位初值 |

两个分支均使用 `sample_vehicle` 车辆模型和 `carla_sensor_kit` 传感器模型。沙盘点云转换由[主启动器](../../experiment/_Sys/car/test_run_car.sh)单独启动，沙盘 XML 中已停用对应的 C++ 点云节点。

## 地图目录与解析顺序

`FREE_MAP_NAME` 决定启动分支，第二个位置参数 `map_name` 决定地图子目录。沙盘分支按以下顺序查找同时包含 `lanelet2_map.osm` 和 `pointcloud_map.pcd` 的首个目录。

1. `maps/fsm_lab_maps/<map_name>/`
2. [maps/fsm_lab_maps/](autoware-contents/maps/fsm_lab_maps/)

两处均未匹配时，脚本仍返回第一个候选路径。通用分支直接使用 `maps/<map_name>/`。投影文件 `map_projector_info.yaml` 应与路网和点云位于同一目录。[hdmaps/](hdmaps/) 中的 OpenDRIVE 文件用于描述 CARLA 路网，主车初始化程序会将当前场景的路网写入 `hdmaps/<map_name>.xodr`。

在仓库根目录可独立核对沙盘地图的解析结果。

```bash
MMRHP_DRY_RUN=1 FREE_MAP_NAME=fsm_lab_sandbox_right_hand_driving_scene \
  ./external/op_agent/start_ros2.sh pygame_adtruck fsm_lab_sandbox_right_hand_driving_scene
```

此模式只打印路径和缺失文件警告，不启动 ROS。即使文件缺失，脚本仍可返回成功。应核对输出中的 `Map Path` 和警告，并另行确认点云已从 Git LFS 下载。
