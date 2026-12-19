# MMRHP 仿真沙盘项目目录

| 目录 | 内容 |
| --- | --- |
| [docs/](docs/README.md) | [研究设计与结果](docs/README.md)、[全局部署](docs/deployment.md)、[纯软件仿真](docs/simulation.md)和[实体模型车接入](docs/hardware-in-the-loop.md) |
| [experiment/](experiment/) | 沙盘运行、场景控制、实验设计、数据采集与分析 |
| [SYS/](SYS/) | CARLA 与 Autoware 同步桥原型及其基准测试和集成测试 |
| [GUI/](GUI/) | 桌面端原型，包括 Python 后端、前端页面和 Electron 外壳 |
| [external/](external/README.md) | 仿真接口、ROS 2 插件、场景工具、定位设备工具、地图及各组件说明 |
| [tools/](tools/) | 配置管理、外部依赖同步、[备用 pip 依赖清单](tools/requirements/)及[历史代码审阅记录](tools/reviews/) |

## 实验目录

| 目录 | 内容 |
| --- | --- |
| [experiment/_Sys/](experiment/_Sys/) | 位姿发布、车辆启动、点云与定位桥、实体车与仿真之间的双向通信 |
| [experiment/_integrated_scenario_test/](experiment/_integrated_scenario_test/) | 场景参数、交通参与者、回环试验及采集控制 |
| [experiment/Validation/](experiment/Validation/) | 传感器、定位、时延、轨迹与执行器的验证方法 |
| [experiment/Case/](experiment/Case/) | 离线定位对比、时延与横向误差的关联分析 |
| [experiment/Literature/](experiment/Literature/) 与 [experiment/imgs/](experiment/imgs/) | 文献笔记、实验图表设计与时序图源文件 |

## 根目录文件

| 文件 | 用途 |
| --- | --- |
| [readme.md](readme.md) | 仓库目录与文件索引 |
| [environment_mmrhp.yml](environment_mmrhp.yml) | Conda 环境 `mmrhp` 的 Python 版本及依赖约束 |
| [environment.example](environment.example) | 本机路径与解释器的配置模板，个人配置副本为 `environment.local` |
| [AGENTS.md](AGENTS.md) | 面向代码协作工具的开发、测试与提交规范 |
| [.gitattributes](.gitattributes) | 指定由 Git LFS 管理点云文件 |
| [.gitignore](.gitignore) | 排除本机配置、日志、实验数据和构建产物 |
