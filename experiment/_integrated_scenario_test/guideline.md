# 四、使用手册

## 1) 最少参数快速启动

- 直接运行：
  ./enhanced_integrated_scenario_launcher.sh
- 脚本会：
  - 自动检查 Python/ROS2/Autoware
  - 启动 Python 交互主控 enhanced_integrated_scenario_test.py
  - 完成后自动将产物归档到 DATA_DIR/<timestamp>/
  - 询问是否立即进行融合分析（run_session.py）

## 2) 显式指定数据与程序目录（推荐用于模块插拔/多版本）

- 临时覆盖（当前一次执行有效）：
  DATA_DIR=/mnt/ssd/val_data PROGRAMS_DIR=/opt/robot/experiment ./enhanced_integrated_scenario_launcher.sh
- 持久覆盖：在你的 shell 配置中导出环境变量：
  export DATA_DIR=/mnt/ssd/val_data
  export PROGRAMS_DIR=$HOME/ws/experiment
  然后直接执行脚本。

## 3) 产物目录结构

- 本次会话的数据将位于：
  ${DATA_DIR}/${TIMESTAMP}/
  典型文件包括：
  - path_<ts>.log, trajectory_<ts>.log, transformed_pose_<ts>.log
  - planner_timing_<ts>.csv
  - r2v_latency_<ts>.csv 或 timing_t2_t3_t4_<ts>.csv
  - transceiver_latency_<ts>.csv 或 v2r_latency_<ts>.csv（或 RTT 原始日志）
  - tracking_error_<ts>.csv（若启动）
- run_session.py 会以该目录为主根自动发现所需输入。

## 4) 一键融合分析（两种方式）

- 在脚本末尾选择“Y”，脚本会自动运行：
  python3 Validation/C_path_trajectory_gt/run_session.py --timestamp <ts> --window-ms 50.0
- 若选择“N”，稍后可手动运行：
  python3 Validation/C_path_trajectory_gt/run_session.py --timestamp <ts> --window-ms 50.0

## 5) 与 Python 主控的关系

- 你的 enhanced_integrated_scenario_test.py 已集成一键采集开关（菜单 10/11/12）与回环任务。这个 Bash 启动器不改变你的交互逻辑；它只负责设置目录、统一时间戳、以及会话归档和可选的自动融合。

## 6) 常见问题

- 找不到 Validation：设置 PROGRAMS_DIR 指向包含 Validation 的根目录。
- Autoware 未加载：设置 AUTOWARE_ROOT 或确保工作区 install/setup.bash 可被检测到。
- V2R CSV 缺失：确保 transceiver 节点已输出 transceiver_latency_<ts>.csv；没有的话 run_session.py 会退化使用 legacy v2r_latency 或 RTT 原始日志生成。
- 归档失败：检查你是否有权限写入 DATA_DIR，或 Validation 各模块是否按新口径输出了对应文件。

简答先答疑

- 是否需要改动 Python 代码？在你已按我们此前对齐口径完成子模块替换的前提下，本次提供的增强版 Bash 启动器即可直接配合现有 Python 模块使用，不需要再改 Python。也就是说：
  - enhanced_integrated_scenario_test.py 无需改。
  - planner_latency_analyzer.py（输出 ros_time, delta_planner_ms）已对齐，无需改。
  - analyze_timing_data.py、v2r_latency_analyzer.py、fusion_cte_latency.py、run_session.py 均可直接用。
  - 仅通过 Bash 指定 DATA_DIR 和 PROGRAMS_DIR，实现“少手动参数”的一键采集与可选一键融合。



## 实验过程设计（端到端验证，覆盖直道/弯道/拥堵三类工况）

### 目标

- 验证三段延迟（R2V、Planner、V2R）在 ROS 时间轴上的可加性与稳定性。
- 评估 CTE 的空间-统计表现，并建立 ΔT_total 与 CTE 的关联（直线段近似 v·E[ΔT_total] ≈ 纵向误差均值）。
- 检查平台在不同工况（直道巡航、缓弯、急弯、拥堵/障碍）下的鲁棒性。

### 测试前准备

- 环境与路径：
  - 设置 PROGRAMS_DIR 指向包含 Validation 的根；设置 DATA_DIR 指向你希望的会话归档根。
  - 确认 Autoware 工作区已编译并可 source；ROS_DOMAIN_ID 与 CARLA 端口按需配置。
- 运行服务：
  - 启动 CARLA 服务器（推荐同步模式 off，后续可做对比）。
  - 启动 Autoware 栈（或所需最小子系统），确保话题与节点可用：/planning/scenario_planning/trajectory、/localization/kinematic_state、/clock 等。
  - 若采用现代 V2R，确保 IntegratedControlPublisher 正在输出 transceiver_latency_<ts>.csv。

### 实验步骤

A. 基线会话（直道巡航）
- 目标：在低曲率、稳定速度环境下，采集一段清洁数据建立延迟与 CTE 的基准。
- 操作流程：
  1) 运行一键启动器
     PROGRAMS_DIR=/path/to/experiment DATA_DIR=/mnt/ssd/val_data ./enhanced_integrated_scenario_launcher.sh
  2) 在交互菜单中：
     - 进入“导航到回环起点”（菜单 8），确保初始位置统一。
     - 选择“回环测试”（菜单 3 或 6：3次回环），按提示选择“启动验证采集”（A2 录包、A1 Recorder 可选、B 分析器与 CTE YAML 推荐都开）。
  3) 测试过程中保持交通环境简单（尽量少干扰 NPC），车速稳定。
  4) 测试结束后，脚本会归档会话产物至 DATA_DIR/<ts>/，选择“立即进行融合分析”。
- 期望结果：
  - run_session 产出 results/session_<ts>/fusion 包含 fused_timeseries、segment_stats 与图表。
  - 直线段 Figure 3/4 中的 |CTE| 均值较低；三段延迟缺失率低于 5%。

B. 曲率敏感性（缓弯与急弯）
- 目标：验证曲率上升对规划/执行误差与 ΔT_total 的影响。
- 操作流程：
  1) 启动同样脚本，开采集。
  2) 菜单 5/9 导航到弯道路点（或在地图中选择包含缓弯与急弯的路径段）。
  3) 采集不少于 3 分钟，覆盖直-缓-急多段切换。
  4) 结束后融合分析。
- 关注指标：
  - Figure 2 的热力段图：sharp 区段的 |CTE| 分布应显著高于 straight。
  - Figure 3 的分组柱状与 CI：sharp > mild > straight 的层级应明显。
  - 段统计中 total_mean（ΔT_total）在急弯处可能略增，Planner 分段均值在弯道通常高于直线。

C. 拥堵/障碍干扰（NPC 环境）
- 目标：在动态干扰下评估跟踪与延迟稳定性。
- 操作流程：
  1) 菜单 2：NPC 测试（包含延迟生成 NPC、T 键碰撞恢复）。
  2) 记录至少一次 T 键触发的恢复过程，观察干预前后路径与延迟变化。
  3) 结束后融合分析。
- 关注指标：
  - Figure 1 空间对齐中，GT 与 L 的偏差在拥堵路段增大。
  - segment_stats 中 cte_exec_mean 提升，且三段延迟的波动（std）增大。
  - 若 tracking_error_<ts>.csv 可用，将其引入 fusion 脚本对比 |CTE| 与 tracking error 的一致性。

D. 参数扫描（可选）
- 对齐窗口扫描：run_session.py --window-ms {30, 50, 70, 100}
  - 观察缺失率 vs. 错配率（窗口太小 → 缺失多；太大 → 近邻错配上升）。建议选在缺失率与错配之间的拐点（通常 50±20ms）。
- ROS_DOMAIN_ID 与节点间 RTT 对比（如有多域）：评估 V2R serial_latency_ms 的分布是否与网络条件一致。

采集要点与口径一致性检查清单
- 数据完备性（DATA_DIR/<ts>/）：
  - path/traj/pose YAML 各 1 份
  - planner_timing_<ts>.csv 1 份
  - r2v_latency_<ts>.csv 或 timing_t2_t3_t4_<ts>.csv 至少其一
  - transceiver_latency_<ts>.csv（推荐）或 v2r_latency_<ts>.csv 或 logs RTT
  - 可选 tracking_error_<ts>.csv、seg_map_<ts>.csv
- 字段口径：
  - r2v_latency：必须 ros_time 与 delta_r2v_ms
  - planner_timing：必须 ros_time 与 delta_planner_ms
  - V2R：优先 transceiver.serial_latency_ms；若仅有 e2e_latency_ms，报告会注明口径
- 对齐质量：
  - run_session 输出的 Samples fused，缺失率（R2V/Planner/V2R）各自 < 10% 为佳
  - delta_total_ms ≈ 三段相加，基本一致
  - 直线恒速片段验证 v·E[ΔT_total] 与 Frenet 纵向误差均值接近

结果判据与验收线
- 直线段：|CTE| 均值 < 0.15 m，RMSE < 0.25 m；ΔT_total 均值稳定，std 小于均值的 40%。
- 缓弯段：|CTE| 均值较直线增加不超过 2 倍；Planner 分段延迟均值上升，但无异常尖峰。
- 急弯段：|CTE| 有显著提升且统计显著（Figure 2/3/4 体现），但无持续性系统偏置（Figure 4 的总体均值接近 0，或可被解释）。
- 拥堵段：出现短时 CTE 和 ΔT_total 增大可接受，但恢复后回归基线。

实验复现小抄
- 最快路径（全部默认）：
  - 启动 CARLA 和 Autoware
  - PROGRAMS_DIR=… DATA_DIR=… ./enhanced_integrated_scenario_launcher.sh
  - 菜单 10 启动采集 → 菜单 3/6/7 回环测试 → 测试完成选择“立即融合”
- 仅后处理（已有数据）：
  - python3 Validation/C_path_trajectory_gt/run_session.py --timestamp 20250812_181747 --window-ms 50

补充
- 如果你希望把“会话归档”和“自动融合”封装为脚本参数（比如 AUTO_FUSION=true），我可以在 Bash 中加两行小开关；也可以提供一个 make target 或简单的 runner.sh，进一步缩短操作步骤。
- 如需将实验流程固化为一套“批处理脚本”（多回合自动采集与融合，输出统一报告），也可以基于当前组件快速拼装。