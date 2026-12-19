# 外部组件与本机依赖

[源码目录](../../external/)保存桥接代码、启动文件、场景工具和地图。以下文档按组件组织。当前部署步骤见[项目说明](../README.md)和[实验前检查表](../DEPLOYMENT_CHECKLIST.md)。

| 组件 | 仓库中的作用 | 参考文档 |
| --- | --- | --- |
| Town10HD | 纯软件仿真入口、版本锁、DDS 配置和地图 | [部署与地图校验](autoware_carla/README.md) |
| OP Agent 与 OP Bridge | FSM Lab 启动脚本、地图选择、沙盘 Agent 与桥接依赖 | [启动路径](op_agent/README.md) · [上游桥接说明](op_bridge/README.md) |
| ROS 插件 | 点云转换、GNSS 和 LiDAR SLAM 相关源码，工作区需在本机编译 | [点云](op_ros_plugins/src/op_carla_bridge/carla_pointcloud/README.md) · [GNSS](op_ros_plugins/src/carla_gnss_ros2/) · [SLAM](op_ros_plugins/src/lidarslam_ros2/README.md) |
| ScenarioRunner | 场景定义、执行、评测及 CARLA 测试替身 | [组件说明](scenario_runner/README.md) · [文档站首页](scenario_runner/Docs/index.md) · [测试替身](scenario_runner/srunner/tests/carla_mocks/README.md) |
| Vive Tracker | 外部位姿采集、场地标定与配准。新旧两套工具共用这组说明 | [SteamVR](vive_tracker/steamvr_setting.md) · [坐标变换](vive_tracker/tracker_transform.md) · [V5 配准](vive_tracker/Iteratively_process_data/v5/README.md) · [采集说明](vive_tracker/sg_collect/readme.md) |
| 早期通信组件 | 旧版 Agent、ROS 与 Arduino 联调记录，仅供核对旧配置 | [Autoware 通信](packages/7_autoware_comm/) · [控制量映射](vive_tracker/arduino/scale_cmd.md) · [串口记录](vive_tracker/arduino/serial_setup.md) · [坐标发布器](source_code/tracker2carla/readme.md) |

## 在新机器上使用

ROS 2、CARLA、Autoware、SteamVR 和 CAMEL 固件需按使用场景另行准备。仓库内地图的点云由 Git LFS 管理。现场标定和录制数据不随源码分发。上游资料中的版本、工作区布局或硬件协议可能与当前入口不同。

[依赖同步脚本](../../tools/sync_external_dependencies.sh) 用于从旧的本机工作区导入源码和标定文件。它按来源同步整个目标目录，可能覆盖本地修改或重新引入上游文档。常规克隆和部署无需运行它。

## 构建 ScenarioRunner 文档站

在独立 Python 环境中，从仓库根目录运行以下命令。站点输出到临时目录，原有 MkDocs 配置路径保持不变。

```bash
python -m pip install -r docs/external/scenario_runner/Docs/requirements.txt
python -m mkdocs build --strict -f external/scenario_runner/mkdocs.yml --site-dir "$(mktemp -d)/site"
```
