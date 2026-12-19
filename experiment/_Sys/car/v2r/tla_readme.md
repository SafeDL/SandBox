# 旧版收发时延日志字段

当前 CAMEL V2 的事件与序号规则见[时延注入与记录](../../readme.md)。

- e2e_latency_ms（E2E latency）
  - 含义：从 PC 端发出一条控制命令，到 PC 端收到 Arduino 回传该命令结果（含 nRF 发送耗时）的总往返延迟，单位毫秒。
  - 口径来源：在 PC 端发送时记录 send_time_e2e = time.perf_counter()；收到 Arduino 响应 0x71 帧时再次取 now = time.perf_counter()；e2e_latency_ms = (now - send_time_e2e) × 1000。
  - 注意：这是“PC 侧可观测的端到端往返”，覆盖 PC→串口→Arduino→nRF 发送→Arduino→串口→PC 的完整链路，不包含车辆执行/传感器层的实际动作时间。

CSV 列逐项说明

- event_type
  - 事件类型字符串。主要包括：
    - CMD_SENT：PC 已向 Arduino 发送一条控制帧（0x70）。
    - CMD_RECEIVED：PC 收到 Arduino 的响应（0x71），其中带回 nRF 发送耗时；这是统计的主行。
    - CMD_SENT_BY_NRF：与上面同一请求对应的“nRF 发送完成”标记行（便于阅读，一般与 CMD_RECEIVED 时间几乎一致）。
    - CMD_FAILED：PC 收到的 0x71 表示 nRF 写入失败（nrf_latency_us 为缺失/NRF_FAIL_FLAG）。
    - 其他可能出现的事件：V2R_ENQUEUE、V2R_DEQUEUED_SEND（延迟注入队列），SYNC_ACK_RECV（时间同步），等。
- sequence_id
  - 每条命令的 32 位序列号，PC 端自增生成，用来将发送与接收对应起来。
- pc_time
  - 记录该事件时的 PC 侧单调时钟时间戳（time.perf_counter），单位秒（浮点）。用于高精度时序分析。
- wall_time
  - 记录该事件时的 PC 侧墙钟时间（time.time），单位秒（浮点）。易与外部日志对齐。
- ros_time
  - 将 pc_time/wall_time 映射到 ROS 时间轴后的时间戳，单位秒（浮点）。只有在 EnhancedTimingLogger 收到 /clock 并建立锚点后才有值。
- delay_ms
  - 对不同事件含义不同：
    - CMD_RECEIVED：serial_latency_ms 的便捷重复（同一行也会单列给出 serial_latency_ms）。
    - CMD_SENT_BY_NRF：常放 e2e_latency_ms，便于快速查看。
    - 其他事件：按需要写入的延迟辅助字段，可能为空。
- nrf_latency_us
  - Arduino 上 nRF24 写入调用的耗时（micros() 差），单位微秒。由固件测量，通过 0x71 帧带回。
  - 若写入失败，字段会缺失或被特定失败值（在 PC 端解析后置为空）。
- steering_angle
  - 该命令的目标转角（度），由 PC 端处理 Autoware/wheel 后发送时记录。
- speed
  - 该命令的目标速度（m/s），同上。
- trumpet_on
  - 该命令发送时的喇叭状态（True/False）。
- e2e_latency_ms
  - 如上定义，为 PC 可观测的端到端往返时延，单位毫秒。只在 CMD_RECEIVED 与 CMD_SENT_BY_NRF 等回报事件中填写。
- serial_latency_ms
  - 仅 PC 侧计算：从“串口写出时间点”到“收到 Arduino 回包”的用时，单位毫秒。
  - send_time_serial 在真正调 Serial.write 前后记录；接收时再次取 now，与之相减。

分析脚本衍生列与指标

- nrf_ms
  - 由 nrf_latency_us / 1000.0 转成毫秒，便于与 e2e 对比。
- one_way_ms_est
  - 估算的单程时延 = e2e_latency_ms / 2。只是粗略参考。
- comm_overhead_ms
  - 通信开销近似 = e2e_latency_ms - nrf_ms。代表“非无线物理写入”的其余部分（PC↔串口、Arduino解析、队列、应答往返等）。
  - 若出现负值，多半是测量噪声、时钟量化或 nRF 延迟偶发偏小所致，作为质量误差进行关注。
- e2e_diff
  - 抖动指标：相邻 e2e_latency_ms 的绝对差分，单位毫秒。

统计输出与图

- statistics.json / report.txt
  - e2e、serial、nrf、one_way、comm_overhead 的均值、中位、标准差、P90/P95/P99、最大值。
  - jitter_abs_ms：|ΔE2E| 的统计，反映短期抖动。
  - sent_unique / received_unique 与 drop_ratio：丢包率估计（基于 CMD_SENT vs CMD_RECEIVED 的去重序列号）。
  - neg_overhead_ratio：comm_overhead_ms < 0 的比例。
  - missing_nrf_ratio：nrf_ms 缺失比例。
- distributions.png
  - e2e、serial、nrf、one_way 的分布直方图与均值/P95参考线。
- timeseries_e2e.png
  - e2e 随时间的曲线与滚动均值。
- correlations.png
  - E2E vs nRF、E2E vs Serial、Comm overhead vs nRF 的散点与相关系数（已修复对齐问题）。
- box_e2e_by_trumpet.png / box_e2e_by_steer_bucket.png / box_e2e_by_speed_bucket.png
  - 分组箱线图，观察特定状态或幅度区间对时延分布的影响。
- jitter_timeseries.png
  - 抖动时间序列与滚动均值。

常见解读建议

- 若 e2e 与 serial 强相关，说明往返链路的主导在串口/协议处理与 ACK 返回环节；若 e2e 与 nrf 强相关，则无线写入耗时占主导。
- comm_overhead_ms 的大小和波动可以帮助你定位“无线之外”的瓶颈与抖动来源。
- neg_overhead_ratio 偏高时，优先排查计时精度、采样点选择与时间同步质量。
- drop_ratio 提升时，关注发送频率是否过高、串口缓冲是否拥塞、nRF 重试配置是否合适。
