# CE2 时延与横向误差分析

[会话入口](../../../../experiment/Case/CE_2_latency_cte_analysis/run_session.py)从同级目录 `data/<会话编号>/` 查找输入，复制原始快照，再调用[融合程序](../../../../experiment/Case/CE_2_latency_cte_analysis/fusion_cte_latency.py)。运行前按[场景指南](../../_integrated_scenario_test/README.md)整理同一轮记录。主控结束时不会自动归档或触发融合。

## 输入检查

同类文件有多份时，脚本按修改时间取最新一份，文件名中的时间戳可以不同。先确认各文件的实际录制时段重合。

| 内容 | 匹配文件 | 用途 |
| --- | --- | --- |
| 规划与实测轨迹 | `path_*.log`、`trajectory_*.log`、`transformed_pose_*.log` 或 `pose_*.log` | 三类都必需，分别提供全局路径、局部轨迹和车辆实测位姿 |
| 规划耗时 | `planner_timing_*.csv` | 必需。完整融合需要 ROS 时间与规划耗时列，例如 `ros_time`、`delta_planner_ms` |
| V2R | 优先 `transceiver_latency_*.csv`，其次 `v2r_latency_*.csv` | 必需。检查回执行的时间和延迟列，单独提供 `timing_log_*.csv` 无法通过入口检查 |
| R2V | `r2v_latency_*.csv`，或提供 `timing_t2_t3_t4_*.csv` 交给 A1 分析器生成 | 完整三段时延融合需要这一项。检查 ROS 时间与 `delta_r2v_ms` 等时延列 |
| 补充信息 | `tracking_error_*.csv`、`seg_map_*.csv` | 前者用于跟踪误差对照，后者与 `--strict-spatial` 目前属于预留参数 |

**先核对时间基准。** 当前 Validation 目录下 A1 和 B 的规划记录器没有直接输出融合所需的 ROS 时间列。保留原文件，在分析副本中用同场次的时钟锚点转换时间。ROS 时间单位为秒，延迟单位为毫秒。无可靠时钟对应关系时，不能把不同时间轴的值直接相减或仅改列名。

## 运行与复核

从仓库根目录执行，将示例编号换成本机已准备的会话目录名。

```bash
SESSION_ID=20250820_193054
python3 experiment/Case/CE_2_latency_cte_analysis/run_session.py \
  --timestamp "$SESSION_ID" --window-ms 50
```

结果位于案例目录的 `results/session_<会话编号>/`。先对照 `manifest.json` 和 `raw/` 检查实际选中的文件。如运行了 A1，检查 `a1_r2v/` 中的结果确属本次会话。最后检查 `fusion/` 中各段的匹配数、缺失率与误差统计。只有 R2V、规划和 V2R 三段均提供有效数据时，才可解读合计时延。

最近邻窗口默认 50 ms。比较工况时应同时报告窗口宽度、有效样本数及缺失比例。无线回执与执行器物理响应的区别见[时延记录说明](../../_Sys/readme.md)。
