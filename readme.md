# MMRHP 沙盘项目目录

| 目录 | 内容 |
| --- | --- |
| [docs/](docs/README.md) | 项目设计、部署指南、实验方法与结果、外部组件说明和图表资料 |
| [experiment/](experiment/) | 沙盘运行、场景控制、数据采集与分析 |
| [SYS/](SYS/) | CARLA 与 Autoware 同步桥的原型、基准测试和集成测试 |
| [GUI/](GUI/) | 桌面端原型，包含 Python 后端、前端页面和 Electron 外壳 |
| [external/](external/) | 桥接组件、ROS 插件、ScenarioRunner、Tracker 工具、地图和 Town10HD 仿真配置 |
| [tools/](tools/) | 配置管理与外部依赖同步脚本 |

## experiment 子目录

| 目录 | 内容 |
| --- | --- |
| [_Sys/](experiment/_Sys/) | 位姿发布、车辆启动、点云与定位桥、实车与仿真之间的双向通信 |
| [_integrated_scenario_test/](experiment/_integrated_scenario_test/) | 场景参数、NPC 与回环测试、交互式采集主控 |
| [Validation/](experiment/Validation/) | 点云及定位验证、时延与跟踪基线、轨迹记录和执行器分析 |
| [Case/](experiment/Case/) | 离线 NDT 定位对比和时延与横向误差的关联分析 |
