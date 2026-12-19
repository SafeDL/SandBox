# FSM Lab 场景测试与数据采集

场景主控向 Autoware 发布导航目标和接管请求，按外部位姿判断车辆是否到达，并可启动验证记录器。先按[部署指南](../../../docs/deployment.md)配置环境，再按[实体模型车操作手册](../../../docs/hardware-in-the-loop.md)建立 FSM Lab 会话。模块分工见[设计说明](DESIGN.md)，运行行为以[当前主控](../scripts/enhanced_integrated_scenario_test.py)为准。

## 启动前检查

确认 CARLA 已加载沙盘关卡，主车已生成，Autoware 已完成定位。检查时钟和实时位姿是否持续更新。固定位姿只适合验证初始化，无法完成导航。涉及实体车时，先完成独立的 V2R 验收。

从仓库根目录启动，两个 `ros2 topic hz` 命令各观察几秒后按 Ctrl+C 返回。

```bash
conda activate mmrhp
source environment.local
source experiment/_Sys/initial_config.bash
ros2 topic hz /clock
ros2 topic hz /real_world/follow_adtruck/transformed_with_covariance
./experiment/_Sys/run_sceneria.sh
```

[启动器](../../../experiment/_integrated_scenario_test/scripts/enhanced_integrated_scenario_launcher.sh)检查 Python、ROS 2 和 CARLA 连接。确认地图和参数后按回车进入菜单。此时尚未开始采集。建议安装 `tmux`，主控也可使用受支持的桌面终端。

## 先跑一圈

1. 选 **8** 前往回环起点。若要从出发前开始录制，先选 **10**，再选 **12** 查看子进程窗口和日志。到采集目录确认文件有数据写入。
2. 选 **3** 跑一圈。已通过菜单 10 启动采集时，在回环的可选采集提示中选 `n` 即可保留现有进程。单独使用回环提示只能选择 A2、A1 和 B，需记录路径、轨迹和真值时应使用 **10**。
3. 回到起点后核对记录，选 **11** 停止采集，选 **0** 退出。使用 tmux 时，菜单 11 会关闭本次采集会话。下一轮独立实验应重启主控，取得新会话编号，避免同名轨迹文件被覆盖。

| 菜单 | 用途 |
| --- | --- |
| 1、5、9 | 分别前往 NPC 任务起点、终点 1、终点 2 |
| 2、4 | 依次经过两个任务终点。2 在首次发送接管请求后等待 5 秒再生成 NPC，4 不生成 NPC，可用作对照 |
| 8 | 前往回环起点，当前与 NPC 终点 2 共用坐标 |
| 3、6、7 | 分别执行一圈、三圈或自定圈数。7 输入正整数指定圈数，直接回车持续循环，输入 0 取消 |
| 10、12、11 | 分别启动采集、查看已登记的进程和日志、停止采集 |
| 0 | 退出主控并清理其管理的进程 |

**热键随任务变化。** 菜单 2 前往终点 1 时，`T` 清除本次生成的 NPC，等待 5 秒后重新请求接管。菜单 7 进入回环路段后，`P` 暂停并询问是否重试该圈，`S` 结束循环，`Q` 请求退出主控。`R` 没有自动重启整段 NPC 测试的逻辑。菜单 3、6 的导航不处理暂停和停止热键。热键依赖 `pynput`，无法代替实体车的紧急断电措施。

## 参数与路点

可在调用入口时设置环境变量，例如 `NUM_VEHICLES=3 SEED=17 ./experiment/_Sys/run_sceneria.sh`。记录本次使用的参数及实际生成的车辆数，方便复测。

| 参数 | 默认值与作用 |
| --- | --- |
| `HOST`、`PORT` | CARLA 地址 `127.0.0.1` 和端口 `2000` |
| `TM_PORT`、`ALT_TM_PORT` | Traffic Manager 首选 `8100`，备用 `8200` |
| `NUM_VEHICLES`、`SEED` | 请求 5 辆车，随机种子 42。车辆列表目前最多支持 5 辆 |
| `WAIT_BEFORE_ENGAGE`、`WAIT_AT_WAYPOINT` | 发布目标后等 2 秒请求接管，到达路点后等 5 秒 |
| `POSITION_CHECK_INTERVAL`、`GOAL_DISTANCE_THRESHOLD`、`START_POINT_THRESHOLD` | 每 0.5 秒检查位置，目标和起点距离阈值分别为 8 米、10 米 |

[test_config.json](../../../experiment/_integrated_scenario_test/config/test_config.json) 只部分生效。主控可用 JSON 覆盖仍为参数解析器默认值的连接和车辆选项。导航参数由启动脚本显式传入，路点、车型列表和快捷键由 Python 主控内的定义决定。修改 JSON 后应核对实际目标与生成记录。

## 采集与归档

菜单 10 依次尝试启动 A2、A1、B 和 C。某项启动失败可能让后续采集缺失，导航仍可能继续。下表目录均相对于 [experiment/Validation/](../../../experiment/Validation/)。

| 模块 | 输出及检查方法 |
| --- | --- |
| A2 定位 | `A_2_visual_location_error/bags/a2_session_*/` 记录点云、TF、IMU 和时钟，真值及在线定位 CSV 位于同模块的 `data/`。停止后用 `ros2 bag info` 检查时长和消息数 |
| A1 时延 | `A_1_sensor_latency/data/r2v_latency_*.csv`。若只有表头，检查 R2V 接收、写入、CARLA 帧起点和点云事件能否配对 |
| B 规划与跟踪 | `B_latency_baseline/data/` 下的 `planner_timing_*.csv` 和 `tracking_error_*.csv` |
| C 路径与位姿 | `C_path_trajectory_gt/data/` 下的 `path_*.log`、`trajectory_*.log` 和 `transformed_pose_*.log` |

菜单 2 成功生成 NPC 时还会尝试启动[车辆记录器](../../../experiment/_integrated_scenario_test/scripts/recorder.py)，按 10 Hz 记录。检查 C 模块的 `data/<会话编号>/` 下是否存在 `ego_state.csv`、`npc_*.csv`、`meta.json` 和 `carla_topology.json`。仅完成导航不能证明 NPC 已生成。

**跨模块归档需要手动完成。** 主控用启动时间命名 C 的轨迹文件，其他进程可能自行生成时间戳。先按实际录制时段核对来源，再将同一轮的输入复制到 `experiment/Case/CE_2_latency_cte_analysis/data/<会话编号>/`。V2R 由独立进程记录，默认从 `experiment/_Sys/logs/` 取对应的 `transceiver_latency_*.csv`。保留原始文件，按 [CE_2 分析指南](../../Case/CE_2_latency_cte_analysis/guideline.md)单独运行融合。

当前 A1 和 B 规划记录器的原始 CSV 缺少融合所需的 `ros_time`。三段时延分析前应依据同场次的 ROS 时钟记录校准时间并核对单位。缺少可靠对应关系时，不能直接将墙钟或单调时钟列改名后参与融合。

## 故障定位

- **主控初始化失败。** 检查 ROS 域 46、Autoware 工作区和 `autoware_auto_vehicle_msgs/msg/Engage`。主控发布 `/planning/mission_planning/goal` 与 `/autoware/engage`，确认当前 Autoware 有对应订阅者。
- **菜单显示已启动但未写入。** 查看 `experiment/Validation/logs/` 中对应组件的日志。若使用 tmux，可通过 `tmux ls` 找到 `validation_*` 会话，再用 `tmux attach -t 会话名` 查看子窗口。子进程调用 `python3`，需确认其 ROS 消息包和主控使用的解释器一致。
- **导航超时。** 查看 `experiment/_integrated_scenario_test/logs/enhanced_scenario_run_*.log` 中的目标距离，核对位姿是否变化以及规划轨迹能否持续发布。主控默认单段导航超时为 120 秒。
