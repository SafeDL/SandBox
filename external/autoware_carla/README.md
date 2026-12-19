# Town10HD 仿真接口与地图

本模块为 Autoware 的 `autoware_carla_interface` 提供版本清单、仿真参数和 Town10HD 地图。软件安装见[部署指南](../../docs/deployment.md)，分终端启动、RViz 操作与验收见[纯软件仿真手册](../../docs/simulation.md)。

## 组成与接口

| 文件 | 功能 |
| --- | --- |
| [manifest/autoware.lock](manifest/autoware.lock) | 记录参考环境与验证日期，包括 Autoware 提交、ROS 2 Humble、CARLA 0.9.16 和 Python 3.10 ABI |
| [scripts/start-carla-server.sh](scripts/start-carla-server.sh) | 解析 Unreal Engine 4.26 编辑器及 CARLA 工程路径，默认使用 `-vulkan` |
| [scripts/start-autoware-carla.sh](scripts/start-autoware-carla.sh) | 以 `simulator_type:=carla` 调用 `autoware_launch/e2e_simulator.launch.xml`，通过官方接口接入虚拟传感器与车辆控制 |
| [scripts/validate-stack.sh](scripts/validate-stack.sh) | 设置 `MMRHP_VALIDATE_ONLY=1`，依次检查服务端和 Autoware 启动条件 |
| [config/cyclonedds.xml](config/cyclonedds.xml) | 绑定本机回环接口 `lo`，禁用组播并将 `localhost` 指定为发现对端 |

[地图目录](maps/Town10HD/)包含 Lanelet2 路网 `lanelet2_map.osm`、投影配置 `map_projector_info.yaml`（`Local`）及 Git LFS 管理的 `pointcloud_map.pcd`。该点云含 9,987,028 个 XYZ 点，采用 PCD 二进制压缩格式。三项文件的摘要见 [checksums.sha256](maps/Town10HD/checksums.sha256)。

## 参数解析

启动脚本默认读取仓库根目录的 `environment.local`，可通过 `MMRHP_ENV_FILE` 指定其他配置文件。下表列出传入 Autoware 的默认值。

| 环境变量 | 默认值 |
| --- | --- |
| `CARLA_MAP`、`MAP_PATH` | `Town10HD`、本模块下的 `maps/$CARLA_MAP` |
| `HOST`、`PORT`、`TIMEOUT` | `localhost`、`2000`、`60` 秒 |
| `SPAWN_POINT` | `None` |
| `VEHICLE_MODEL`、`SENSOR_MODEL` | `sample_vehicle`、`carla_sensor_kit` |

脚本优先使用 `MMRHP_CARLA_PYTHON_PATH`，其次使用 `CARLA_PYTHON_PATH`，最后查找本机预设环境和 CARLA 的 CPython 3.10 构建目录。指定路径应直接包含 `carla/`。

默认的 `MMRHP_CLEAN_ROS_ENV=1` 会清除继承的工作区搜索路径，再依次加载 `ROS_SETUP` 和 `AUTOWARE_LOCAL_SETUP`，后者默认指向 `$AUTOWARE_ROOT/install/local_setup.bash`。仅在需要继承额外工作区时设为 `0`。通信参数由 `RMW_IMPLEMENTATION`、`MMRHP_CYCLONEDDS_URI` 和 `ROS_DOMAIN_ID` 控制。

脚本会将附加参数传给 `ros2 launch`。例如，在仓库根目录执行以下命令可请求启用交通管理器。

```bash
./external/autoware_carla/scripts/start-autoware-carla.sh use_traffic_manager:=True
```
