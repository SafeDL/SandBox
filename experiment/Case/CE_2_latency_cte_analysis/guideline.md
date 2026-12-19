结论：不一定“直接 run 就行”。这个一键脚本依赖会话目录 data/<timestamp>/ 下若干输入文件的自动发现结果。你需要先把上一轮运行产生的各类产物按约定命名/放置好，再运行它。按下面清单核对即可一次跑通。

前置条件与目录约定
- 你要提供的会话时间戳：--timestamp 例如 20250820_193054，对应 data/20250820_193054/ 目录。
- 脚本会在这些位置尝试自动发现输入：
  - data/<ts>/path_<ts>.log
  - data/<ts>/trajectory_<ts>.log
  - data/<ts>/(transformed_pose|pose)_<ts>.log
  - data/<ts>/planner_timing_<ts>.csv
  - R2V 来源二选一：
    - data/<ts>/r2v_latency_<ts>.csv，或
    - data/<ts>/timing_t2_t3_t4_<ts>.csv（若没有 r2v_latency，脚本会调用 analyze_timing_data.py 生成）
  - V2R 来源三选一（按优先级）：
    - data/<ts>/transceiver_latency_<ts>.csv（你现在的新版 PC 端会产出，就用它）
    - data/<ts>/v2r_latency_<ts>.csv（旧制）
    - logs/(v2r_rtt|timing_log)_<ts>.csv（兜底，脚本会调用 v2r_latency_analyzer.py 生成 v2r_latency_*.csv）
  - 可选：
    - data/<ts>/seg_map_<ts>.csv
    - data/<ts>/tracking_error_<ts>.csv

最小操作流程
1) 运行 integrated 节点并完成一次会话录制，确保生成 transceiver_latency_<ts>.csv、planner_timing_<ts>.csv、路径/轨迹/位姿日志等，并把它们放到 data/<ts>/ 下，文件名带同一时间戳 <ts>。
2) 运行一键脚本：
   - python3 run.py --timestamp <ts>
   - 可选参数：
     - --window-ms 50.0 融合时的最近邻窗口（毫秒）
     - --strict-spatial 融合时开启严格空间约束
3) 成功后产物位置：
   - results/session_<ts>/
     - raw/ 输入快照
     - a1_r2v/ 若运行了 R2V分析器，这里有 r2v_latency_*.csv
     - fusion/ 融合输出
     - manifest.json 本次会话清单

常见报错与排查
- 缺失必要输入：
  - 脚本会抛 Missing 必要输入 的 RuntimeError。按上面列表把缺的文件放到 data/<ts>/ 并命名正确。
- 找不到 V2R 源：
  - 确认新版 transceiver_latency_<ts>.csv 是否在 data/<ts>/。放在 logs/ 也可以，但脚本优先在 data 查找。
- 路径/权限问题：
  - 确保 run.py 同目录下存在 analyze_timing_data.py、planner_latency_analyzer.py、v2r_latency_analyzer.py、fusion_cte_latency.py，且可执行。
- 后台绘图环境：
  - 脚本已在子进程用 MPLBACKEND=Agg 处理，无需显示环境。

建议
- 为避免“发现不到”的问题，把 integrated 产出的关键 CSV/LOG 直接复制到 data/<ts>/，文件名中的时间戳保持一致。
- 首次运行可先用小会话测试，观察控制台 [AUTO] 发现的文件 列表是否完整。

总结
- 不是录完就盲目 run；先把数据按命名规则放到 data/<ts>/，确认 transceiver_latency_<ts>.csv 等齐备，再执行一键脚本即可。