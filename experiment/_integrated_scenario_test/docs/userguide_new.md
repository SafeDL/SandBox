# 以下是“新的场景启动器”完整使用说明

## base

- experiment/_integrated_scenario_test/scripts/enhanced_integrated_scenario_launcher.sh
- experiment/_integrated_scenario_test/scripts/enhanced_integrated_scenario_test.py

一、整体概览（你要知道的组件）

- 启动器 SH：只做环境配置/检查与启动主控 Python，不会在此阶段拉起采集进程。
- 主控 Python：保留你原有菜单（1~9），并新增验证采集菜单（10 启动采集、11 停止采集、12 查看状态）。在回环类实验（3/6/7）前会自动校验 A2 录包（必开）。
- 采集/分析子进程（由主控拉起，独立终端运行）：
  - A1 Recorder：Validation/A_1_sensor_latency/log_recorder_node.py
  - A2 录包一体脚本：Validation/A_2_visual_location_error/a2_bag_recorder_plus.sh
  - B 分析器：Validation/B_latency_baseline/{planner_latency_analyzer.py,intelligent_tracking_error_measurer.py}
- 手动组件（主控不拉起）：
  - Updater：experiment/_Sys/test_update_vehicle_4.py
  - V2R 控制链路：你的控制进程（如 IntegratedControlPublisher）

二、启动前准备（Pre-flight Checklist）

- 环境
  - ROS2 Humble 已安装；可执行 source /opt/ros/humble/setup.bash
  - Autoware 工作区已编译（colcon build）并可 source <你的工作区>/install/setup.bash
  - Python 3.10+；pip 能安装 pynput、numpy、transforms3d、setproctitle
- 进程后端
  - 建议安装 tmux；无 tmux 时需有桌面终端之一：gnome-terminal/konsole/xfce4-terminal/mate-terminal/kitty/alacritty/xterm
- 路径与权限
  - A2 一体脚本存在：Validation/A_2_visual_location_error/a2_bag_recorder_plus.sh，并有执行权限 chmod +x
  - 启动器有执行权限：chmod +x experiment/_integrated_scenario_test/scripts/enhanced_integrated_scenario_launcher.sh
- CARLA 服务器
  - 启动 CARLA Server（或确保稍后能连接到 HOST:PORT，默认 127.0.0.1:2000）
- 可选环境变量（若自动探测不生效）
  - export AUTOWARE_ROOT=/path/to/your/autoware_ws
  - 或 export MANUAL_AUTOWARE_SETUP=/path/to/your/autoware_ws/install/setup.bash

三、启动时的操作流程（Step by Step）

1) 启动手动组件（建议）
   - Updater：python3 experiment/_Sys/test_update_vehicle_4.py
   - V2R 控制链路：启动你的控制进程（如 IntegratedControlPublisher）

2) 运行启动器（环境检查 + 启动主控菜单）
   - cd experiment/_integrated_scenario_test/scripts
   - ./enhanced_integrated_scenario_launcher.sh
   - 启动器会执行：
     - ROS2 环境加载；尝试自动 source Autoware（根据 AUTOWARE_ROOT、MANUAL_AUTOWARE_SETUP 或常见目录）
     - Python 依赖检查与必要时的 pip 安装提示
     - CARLA 连通性快速检查（可选择忽略继续）
     - 最终确认后，启动主控 Python 脚本，并将日志写入 experiment/_integrated_scenario_test/logs/enhanced_scenario_run_*.log

3) 主控进入交互式菜单（终端内）
   - 原有菜单 1~9 保留（导航/NPC/回环等）
   - 新增菜单：
     - 10 启动验证采集（A1 Recorder + A2 录包 + B 分析器）
     - 11 停止验证采集（统一停止上述采集/分析终端）
     - 12 查看验证采集状态（显示 tmux 窗口名或终端 PID 与日志路径）
   - 回环类实验（3/6/7）被选择时，系统会自动校验：
     - 若 A2 录包未开启，会询问是否现在启动（必选）；拒绝则取消本次回环
     - 可选是否同时启动 A1 与 B 分析器

4) 采集/分析终端的打开方式
   - 优先 tmux（session 名：validation_YYYYmmdd_HHMMSS）
     - 查看窗口：tmux attach -t validation_…
   - 若没有 tmux，会以系统终端窗口方式启动（gnome-terminal/konsole/…）
   - 每个组件有单独日志（Validation/logs 下），并且控制台也会打印到相同日志

5) 运行期间可用热键（在主控菜单的同一终端按键）
   - T：触发管理员干预（NPC 碰撞恢复）逻辑
   - R：请求重启当前测试序列
   - P：暂停（在回环测试中可继续/退出）
   - S：停止（结束当前一次/序列）
   - Q：请求退出程序
   - 注意：热键由主控 Python 监听，不在子终端内按

四、常用操作场景示例

- 仅做一次回环并采集
  - 启动 Updater 与 V2R
  - 运行启动器 -> 进入主菜单
  - 选 3（进行一次回环测试）
  - 系统提示未开 A2 录包 -> 选“是”；提示是否开 A1/B -> 建议“是”
  - 等测试自动进行，完成后主控停在菜单；采集终端仍在运行（若你没选 11 停止）

- 先手动一键开采集，再自由选择实验
  - 在主菜单选 10（启动验证采集）
  - 随后做 2（NPC 测试）或 3/6/7（回环）
  - 结束后选 11（停止验证采集）

- 无限回环
  - 选 7（N 次回环），输入回车选择“无限”
  - 期间可用 P 暂停、S 停止；返回主菜单后，可 11 停止采集

五、产物与路径（你在哪里找数据）

- 主控运行日志
  - experiment/_integrated_scenario_test/logs/enhanced_scenario_run_*.log
- A1 Recorder 日志
  - Validation/logs/A1_recorder_*.log
- A2 录包脚本日志
  - Validation/logs/A2_bag_*.log
- A2 录制的 ros2 bag
  - Validation/A_2_visual_location_error/bags/a2_session_YYYYmmdd_HHMMSS/
- A2 子进程 CSV（ground_truth_recorder.py、online_ndt_recorder.py）
  - Validation/A_2_visual_location_error/logs/*.log（子进程日志）
  - Validation/A_2_visual_location_error/data/*.csv（如脚本这样实现）
- B 分析器输出
  - PlannerLatency CSV：Validation/B_latency_baseline/data/planner_timing_*.csv
  - TrackingError CSV：Validation/B_latency_baseline/data/tracking_error_*.csv
  - 各自日志：Validation/logs/B_planner_*.log、Validation/logs/B_tracking_*.log

六、结束录制后的手动部分（收尾与数据整理）

- 停止采集
  - 推荐在主控菜单选 11（停止验证采集），统一关闭 A1/A2/B
  - 或直接 Ctrl+C 结束主控脚本：主控会调用“进程管家”一键 kill 它启动的一切（tmux 会话/外部终端）
- 验证 bag 与 CSV 完整性
  - ros2 bag info Validation/A_2_visual_location_error/bags/a2_session_YYYYmmdd_HHMMSS
  - 查看 B CSV 尾部几行是否持续写入直至停止
- 数据归档（建议）
  - 将本轮实验相关目录打包存档：
    - Validation/A_2_visual_location_error/bags/a2_session_…/
    - Validation/A_2_visual_location_error/data/*.csv
    - Validation/B_latency_baseline/data/*.csv
    - 主控与各组件日志
  - 可加实验元数据（日期、地图、参数、分支版本）到同名 JSON/README
- 可选后处理（示例）
  - 进一步将 CSV 合并/画图
  - 对 bag 做剪裁/转码（如 ros2 bag reindex 或导出特定话题）
  - 离线复现/回放（若有 a2_offline_replay.sh，可在 Validation/A_2_visual_location_error/ 中离线生成对比 CSV）

七、自定义与进阶

- 自定义 A2 录制参数
  - 菜单 10/回环自动启动时，默认话题为：
    - LiDAR: /sensing/lidar/concatenated/pointcloud
    - Odom: /localization/kinematic_state
    - IMU: /sensing/imu/imu
  - 如需改话题/时长，可直接手工运行：
    - cd Validation/A_2_visual_location_error
    - bash a2_bag_recorder_plus.sh --lidar-topic <T> --odom-topic <T> --imu-topic <T> --duration <sec> --name <prefix> [--no-tf --no-imu --no-clock]
  - 或按需修改 enhanced_integrated_scenario_test.py 中 start_a2_bag_record() 的默认参数
- 指定终端后端
  - export TERMINAL_BACKEND=tmux（或 gnome/konsole/…）；默认 auto 优先 tmux
- Autoware 环境强制加载
  - 若自动探测不到工作区，设置 MANUAL_AUTOWARE_SETUP 指向 install/setup.bash

八、常见问题与排查

- 报错：No module named autoware_auto_vehicle_msgs
  - 确认已 source Autoware 工作区：source <ws>/install/setup.bash
  - 可设置 AUTOWARE_ROOT 或 MANUAL_AUTOWARE_SETUP，让启动器自动 source
  - 在同一终端测试：python3 -c "from autoware_auto_vehicle_msgs.msg import Engage; print('OK')"
- B 分析器崩溃：ParameterAlreadyDeclaredException: use_sim_time
  - 已修复版本会先 has_parameter 再声明；如果你还没替换，请按我提供的“_ensure_use_sim_time”改法修补
- 采集进程没有打开/没有窗口
  - 检查是否安装 tmux 或系统终端；export TERMINAL_BACKEND=tmux 再试
- A2 bag 空包或体积为 0
  - 检查话题是否存在（ros2 topic list）以及是否有消息（ros2 topic echo）
  - 确认录制时长/手动停止时是否留出 1~2 秒让 ros2 bag flush

九、推荐操作清单（简版）

- 启动前
  - 启动 CARLA；source ROS2 + Autoware；启动 Updater、V2R
- 启动
  - ./enhanced_integrated_scenario_launcher.sh
  - 主菜单选 10（先开采集）或直接选 3/6/7（会自动校验并引导开启 A2）
- 进行实验
  - 按需使用热键 T/R/P/S；完成后回到主菜单
- 结束与收尾
  - 选 11 停止采集；或直接 Ctrl+C 杀主控（会一键清理）
  - 整理 Validation/.../bags 与 data 目录、日志与参数


## 怎么理解两套流程

- 你在“valid B”里写的离线分析步骤（v2r_latency_analyzer.py → experiment_b_analyzer.py）是“单次会话的深入分析”。目的：把本次实验的 ΔT_R2V/ΔT_planner/ΔT_V2R 拼成端到端，并与 B4 实测误差做理论对比，产出图和一个结果 JSON。
- 我之前给你的 tools（pack_session.py、a2_loc_error_offline.py、ab_analyze.py）是“跨多次会话的打包与 A/B 统计”。目的：把多轮 A、B 结果统一放到 sessions 下，做组间统计检验和汇总表。

两边如何对齐

- 共用数据源
  - B_PlannerLatency 输出 planner_timing_*.csv（两边都用）
  - B_TrackingError 输出 tracking_error_*.csv（两边都用）
  - V2R 来自 timing_log.csv（仅“valid B”里的 v2r_latency_analyzer 与 experiment_b_analyzer 用）
  - A1 的 R2V 统计（“valid B”里的 experiment_b_analyzer用；在 tools 里目前不参与 A/B 汇总）
- 目录与产物互不覆盖
  - v2r_latency_analyzer 输出到 Validation/B_latency_baseline/data
  - experiment_b_analyzer 输出到 Validation/B_latency_baseline/results/experiment_b_时间戳
  - tools 会把本轮的 CSV“收拢”到 Validation/sessions/<会话名>/，以及在 Validation/ab_summary_* 下出 A/B 汇总
- 唯一需要注意的点
  - 我提供的 ab_analyze.py 默认没把 V2R 指标纳入 A/B 汇总（它聚焦 planner 延迟、直线段 tracking 误差和可选的 A2）。这不是冲突，只是“覆盖范围不同”。如果你希望把 V2R 也做 A/B 汇总，只需在会话里顺手拷一份 v2r_latency_*.csv，并在后续把 ab_analyze 扩展读取它；不扩展也没问题，A/B 结论仍然成立（只是少了 V2R 维度）。
  - TrackingError 要把速度阈值调到与你工况一致（例如 2–3 m/s），否则 test_active 长期为 False，会导致 tools 的 A/B 汇总与 experiment_b_analyzer 都拿不到有效样本。这是“数据不足”，不是流程冲突。

推荐组合用法（不改任何已有代码）

- 单次会话快速自检（图+总时延分解）
  1) 跑 v2r_latency_analyzer.py，得到 v2r_latency_*.csv
  2) 跑 experiment_b_analyzer.py（喂 A1 的 R2V、B 的 planner/tracking 以及上一步 V2R）
  3) 查看 Validation/B_latency_baseline/results/experiment_b_*/ 下的 stacked_latency.png 与 error_timeseries.png
- 扩展到 A/B 统计对比
  1) 运行 pack_session.py 给本轮数据贴上 A 或 B 标签（可顺手把 v2r_latency_*.csv 手动复制进会话目录，方便留档）
  2) 对每个会话重复上述打包
  3) 跑 ab_analyze.py 汇总 A、B 组的 planner 与 tracking 指标、显著性检验
  4) 如需把 V2R 也纳入 A/B 汇总，后续再扩展 ab_analyze 读取会话内 v2r CSV（不做也不影响现有流程）

常见疑问

- 我先跑 experiment_b_analyzer，再打包 sessions，会相互干扰吗？
  - 不会。experiment_b_analyzer 的结果放在 results/experiment_b_*，tools 不会动它。
- 我只想用 tools，不跑 experiment_b_analyzer 行吗？
  - 行。tools 会给到跨会话的 A/B 统计；只是不会生成端到端堆叠图与“理论 v·ΔT_total 对比”那张时序图。
- 我只想做单次会话的端到端图，不做 A/B 汇总？
  - 直接跑 v2r_latency_analyzer.py + experiment_b_analyzer.py 即可。

结论

- 现有“valid B 离线分析步骤”和“tools 工作流”没有冲突；它们解决不同层级的问题，数据与输出目录也不重叠。
- 把它们串起来用：单次会话用 experiment_b_analyzer 产出端到端与理论对比；多会话用 tools 做 A/B 统计。唯一要确保的是 tracking 的阈值配置与工况匹配，避免出现“没有有效样本”的假负例。