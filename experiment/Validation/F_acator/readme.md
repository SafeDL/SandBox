# F 执行器响应与开环辨识

本方案记录早期底盘辨识方法。当前车辆联调请先查阅 [CAMEL V2 验收清单](../../_Sys/car/v2r/CAMEL_V2_MIGRATION_CHECKLIST.md)。

一、目标与产出
- 目标：在不依赖 SUT 的情况下，对小车底盘执行器的动态特性做“开环辨识”，得到两条通道的动态与非线性参数：
  - 转向通道：一阶+纯滞后 FOPDT 参数 Lδ（纯滞后）、Tδ（时间常数）、Kδ（增益），以及死区/饱和的粗估。
  - 纵向通道：Lv、Tv、Kv、低速死区/饱和的粗估。
- 产出：
  - 参数统计 JSON、每段拟合 CSV、拟合图 PNG。
  - 可直接替换论文 VI-A 小节里的“XX ms / X%”占位文本。
  - 可用于解释“40 ms 延迟 cliff”的闭环现象与硬件固有 L 的关系。

二、软硬件准备
- 硬件与场地：
  - 1:28 车底盘、电源充足；4×4 m 空旷平整场地。
  - 场地允许倒车时可做负速度阶跃，否则请禁用负速度段。
- 关键节点/脚本：
  - GTS 发布节点（你的 RBFTransformedSandBoxCoorPublisherNode），话题：/real_world/follow_adtruck/transformed_with_covariance。
  - valid 专用 V2R 节点（我给你的 integrated_control_publisher_valid.py，含开环测试执行器）。
  - GTS CSV 录制脚本：tools/gts_record_to_csv.py。
  - 离线拟合脚本：tools/offline_fit_csv.py（使用 CSV，不依赖 rosbag）。
- 配置建议（valid 测试时）：
  - 关闭延迟注入：config/v2r_latency_config.yaml 中 v2r_latency.delay_mode: none。
  - V2R 最小命令间隔：min_command_interval_ms=20（50 Hz），如需更密/更稀可调整。

三、在线采集流程（Step-by-step）
1) 启动时间源与 GTS
- 启动 ROS2 系统与 /clock（来自 CARLA 或你的仿真时钟源）。无 /clock 将无法对齐时间轴。
- 启动 GTS 节点（RBF…node），确认话题 /real_world/follow_adtruck/transformed_with_covariance 正在更新。

2) 启动 GTS→CSV 录制
- 终端 A：
  - python3 tools/gts_record_to_csv.py --topic /real_world/follow_adtruck/transformed_with_covariance --out logs/gts_pose.csv
- 脚本开始落盘 CSV：logs/gts_pose.csv。保持运行直到测试结束。

3) 启动 valid 专用 V2R 节点
- 终端 B：
  - python3 integrated_control_publisher_valid.py
- 观察日志：
  - 出现 “ROS anchor set” 表示 V2R 已用 /clock 设置了 ROS 时间锚点。
  - 日志中会显示 logs/transceiver_latency_*.csv 的路径。

4) 执行开环测试
- 推荐顺序：
  - 按 F2：转向阶跃（steer_step）
    - 固定速度 ≈0.4 m/s
    - 转角阶跃 [+10°, 0°, −10°, 0°]；每步 3.5 s；重复 3 轮
    - 稳定、覆盖常用幅度，拟合 r 对 δ 的一阶模型更可靠
  - 按 F3：纵向阶跃（long_step）
    - 固定转角 0°
    - 速度阶跃 [0→0.6→0→−0.4→0]；每步 4.0 s；重复 2 轮
    - 如果场地不允许倒车，请改为 [0→0.6→0]；重复 3 轮
  - 可选 按 F4：转向正弦扫频（steer_sine）
    - 幅 5°；频率 0.2→2.0 Hz 分段
    - 用于估计带宽，但 FOPDT 拟合主要看阶跃段
- 安全与控制：
  - 紧急停车：空格键
  - 停止当前测试：F1
  - 推出程序：Esc（退出前会尝试停车并保存日志）
- 期间会产生：
  - logs/transceiver_latency_*.csv（含 TEST_SESSION_BEGIN/END、TEST_SEG_BEGIN/END 元事件，channel、meta 字段；CMD_SENT 等命令事件含 ros_time）

5) 结束
- 先按 Esc 退出 V2R 节点（会安全停车与保存日志），再 Ctrl+C 停止 GTS CSV 录制脚本。

四、离线分析流程
- 环境依赖：
  - pip install numpy scipy pandas matplotlib
- 运行：
  - python3 tools/offline_fit_csv.py --gts_csv logs/gts_pose.csv --v2r_csv logs/transceiver_latency_YYYYMMDD_HHMMSS.csv --outdir fit_results_csv --plot
- 输出：
  - fit_results_csv/fit_summary.json：两通道 L/T/K/R²/RMSE 的统计（median/mean/p05/p95/n）
  - fit_results_csv/steer_segments.csv、fit_results_csv/long_segments.csv：每段拟合的原始参数（包含 meta，便于溯源）
  - 若加 --plot：每段拟合曲线叠图 PNG

五、将结果用于论文与平台
- 论文 VI-A 小节写法（示例，请用你的真实数值替换）：
  - 转向通道（r 对 δ）：纯滞后 Lδ=32.4 ms [29.8, 36.1]，时间常数 Tδ=118.7 ms [110.2, 135.8]，稳态增益 Kδ=1.95 (rad/s)/deg，R²≈0.97，RMSE≈0.08 rad/s；死区 Δδ≈0.7°（粗估）。
  - 纵向通道（v 对 speed_cmd）：Lv=41.3 ms，Tv=210.5 ms，Kv=0.88 (m/s)/命令单位，R²≈0.95；低速死区 Δv≈0.08 m/s（粗估）。
- 平台参数回填（可选，但强烈建议）：
  - 用稳态散点更新 V2R 的 AngleToPInterpolator 点表与 map_speed_sigmoid 参数，减小死区/饱和导致的稳态误差。
  - 在“延迟敏感性”章节解释性能 cliff 时引用固有 Lδ：当外加 40 ms 延迟与固有 Lδ 叠加，闭环相位裕度降低导致转弯失稳的风险上升。

六、常见问题与排查
- 对齐失败（No overlapping time between V2R CSV and GTS CSV）：
  - 检查 V2R 是否收到 /clock 并打印 “ROS anchor set”。
  - 确保 valid 测试（F2/F3）在 GTS CSV 录制时段内进行。
- r 噪声较大、拟合不稳：
  - offline_fit_csv.py 中增大 Savitzky–Golay window（compute_derivatives 的 window 参数），例如 21 或 31。
  - 降低 fs（--fs 40），避免导数过噪。
  - 增加阶跃保持时间，确保接近稳态。
- 纵向通道拟合困难：
  - 加长每步保持时间到 5–6 s，或增大阶跃幅度（如 0.8 m/s），但注意安全。
  - 若轮胎打滑或地面不平造成速度测量噪声，可对 v 信号先低通。
- 负速度不允许：
  - 将 long_step 的序列改为 [0→0.6→0]，重复 3 轮；拟合同样有效。

七、一次成功实验的最小样本配置
- 转向阶跃（F2）：
  - 速度 0.4 m/s；幅值 [+10, 0, −10, 0]，每步 3.5 s，重复 3 轮；总约 1.5–2 分钟
- 纵向阶跃（F3）：
  - 转角 0°；速度 [0→0.6→0→−0.4→0]，每步 4.0 s，重复 2 轮；总约 1.5–2 分钟
- 输出的 fit_summary.json 会有足够段数（n_segments≥6）用于统计，报告中位数与 5–95 分位更稳健。

八、目录与文件对照
- logs/
  - gts_pose.csv（GTS 录制）
  - transceiver_latency_*.csv（V2R 事件）
- fit_results_csv/
  - fit_summary.json（统计结果）
  - steer_segments.csv / long_segments.csv
  - 若 --plot：各段拟合图 PNG

九、最后的提示
- valid 贯穿两条主线：一致的时钟（ROS-time）与可审计的元事件（TEST_SEG_BEGIN/END + channel/meta）。

