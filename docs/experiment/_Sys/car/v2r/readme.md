# V2R：CAMEL V2 小车执行端

当前默认 V2R 后端已经迁移为 CAMEL V2。这是 ROS 2 Humble / `rclpy`
节点，不使用 ROS 1：

```text
CARLA / Autoware
        | /control/command/control_cmd
        v
camel_v2_control_publisher.py
        | USB Serial: 0x70 + sequence + CAMEL 15-byte frame
        v
Arduino Mega -> nRF24 -> CAMEL V2 RF-NANO -> 小车执行器
```

旧 10 字节小车协议仍保留为 `legacy` 回退入口，但不再是默认后端。

## 关键文件

下列脚本与配置均相对于[执行端源码目录](../../../../../experiment/_Sys/car/v2r/)。固件需另行准备。

- `pc/camel_v2_control_publisher.py`：ROS 2、延迟注入、50 Hz 心跳、串口 ACK 和安全状态机；
- `pc/camel_v2_protocol.py`：CAMEL 15 字节帧与 PC-to-Mega 外层帧；
- `pc/camel_v2_mapping.py`：转向和无编码器条件下的开环速度映射；
- `pc/camel_v2_runtime.py`：Autoware 消息兼容和延迟目标队列；
- `pc/config/v2r_latency_config.yaml`：串口、安全门、映射和延迟参数；
- `test_camel_v2_preburn.sh`：不烧录、不打开真实硬件串口的完整烧录前验证；
- [CAMEL V2 迁移和实车验收清单](CAMEL_V2_MIGRATION_CHECKLIST.md)

固件源文件：

- Mega：`external/CAMEL/firmware/mega-bridge/Mega_TX2nano/Mega_TX2nano.ino`；
- RF-NANO：
  `external/CAMEL/firmware/vehicle-controller/vehicle_bench_integration/vehicle_bench_integration.ino`。

## 烧录前验证

在仓库根目录运行：

```bash
./experiment/_Sys/car/v2r/test_camel_v2_preburn.sh
```

该命令执行协议、映射、延迟队列测试，检查 Mega/Nano 的 RF 地址、频道、速率、
5 字节地址宽度、32 字节载荷、16 bit CRC 和 AutoAck，并编译两份 Arduino 固件。
它还会用伪终端模拟 Mega，运行真实 ROS 2 节点与 ROS 2 publisher，验证 50 Hz
心跳、固定延迟、RF 断链重解锁、看门狗、安全门以及启动脚本 Ctrl+C 退出中立帧。
原开发机记录的结果为 `37 passed`。它不会上传固件，也不会打开真实硬件串口；即使环境中已设置
`MMRHP_V2R_PORT`，测试也会强制使用临时伪终端。

当前已确认的编译目标：

```text
Mega:    arduino:avr:mega
RF-NANO: arduino:avr:nano
```

当前已通过上述验证的源码哈希：

```text
Mega SHA-256:    ad27f2f1a5287b4e3f62c6b35be3273b620375a275b116bb2dc796877cd7e47c
RF-NANO SHA-256: 9b22a75315227bde97f3f044181c0132dbeb5bede25fc3fc5303995408a9983b
```

若 Nano 兼容板上传同步失败，再尝试 `arduino:avr:nano:cpu=atmega328old`；这只影响
bootloader 上传方式，不改变应用固件。

## 操作者烧录步骤

以下命令只是交接模板，不会由预烧录脚本自动执行。先用 `arduino-cli board list`
分别确认 Mega 和 RF-NANO 的端口，不要同时对两块板使用同一端口占位符。

```bash
# Mega 2560
external/CAMEL/tools/arduino/bin/arduino-cli upload \
  --port <MEGA_PORT> \
  --fqbn arduino:avr:mega \
  external/CAMEL/firmware/mega-bridge/Mega_TX2nano

# RF-NANO / ATmega328P
external/CAMEL/tools/arduino/bin/arduino-cli upload \
  --port <NANO_PORT> \
  --fqbn arduino:avr:nano \
  external/CAMEL/firmware/vehicle-controller/vehicle_bench_integration
```

烧录 RF-NANO 时断开或架空动力端；若只接 USB 而 A3 没有电池分压，固件会正常进入
临界低压锁存，烧录后接好电池重新上电即可。烧录完成后仍保持
`camel_v2.actuation_enabled: false`，先做中立链路验收。

## 首次启动安全门

配置中的：

```yaml
camel_v2:
  actuation_enabled: false
```

是刻意保留的首次联调安全门。此状态会完整运行 ROS 2、延迟注入、串口、Mega、nRF24
和日志链路，但 50 Hz 会强制 `linear=0`、`angular=0`、flags=0、gear sequence=0。
烧录后应先在该状态确认 ACK 和失联行为。

只有在以下条件满足后，才将其改为 `true`：

1. 驱动轮架空，前轮周围无障碍；
2. 动力电源限流且可立即切断；
3. Mega 和 RF-NANO 均烧录了本文指定版本；
4. 中立帧和 nRF24 ACK 连续正常；
5. 操作者准备从低命令开始验证方向。

默认 `max_linear_command: 300` 仍会把首轮动力限制在约 28% 占空比。该值只用于低风险
bring-up，不是最终速度标定。

## 运行与回退

### 架车单次链路测试

车辆可靠架起、动力可立即切断，并确认 Autoware 和其他控制 publisher
均未运行后，可用一条命令验证 Autoware 输出接口之后的映射、USB/Mega、
nRF24 和 CAMEL 物理执行：

```bash
MMRHP_V2R_PORT=/dev/ttyUSB0 \
  ./experiment/_Sys/car/v2r/run_camel_raised_chain_test.sh --confirm-raised
```

脚本不会启动 Autoware、CARLA、EKF 或 `pub-coor`。它使用临时 YAML 开启执行门，
把 `max_linear_command` 限制为 `100`，关闭延迟、丢包和键盘输入；生产配置文件
不会被修改。20 秒序列依次测试中立、左转、回中、右转、低速前进、COAST、
低速后退、前进左转和最终中立。任何中断都会先发布中立，再优雅关闭 V2R。

先查看序列但不打开串口：

```bash
./experiment/_Sys/car/v2r/run_camel_raised_chain_test.sh --dry-run
```

测试会拒绝在 `/control/command/control_cmd` 已有 publisher 或另一个 CAMEL V2R
节点存在时运行。结束后自动核对 `AUTOWARE_CMD_RX`、`V2R_TARGET_APPLIED`、
`CMD_SENT`、`MEGA_NRF_ACK` 和 sequence ACK 比例，并将 CSV 与结果保存在
`experiment/_Sys/logs/camel_raised_tests/`。人工确认物理方向后才报告完整 PASS。

### 架车交互式转向标定

需要逐点测量前轮角时，关闭 Autoware 和其他控制 publisher，可靠架起车辆后运行：

```bash
MMRHP_V2R_PORT=/dev/ttyUSB0 \
  ./experiment/_Sys/car/v2r/run_camel_steering_calibration.sh --confirm-raised
```

程序单独启动临时 CAMEL V2R 配置，纵向速度始终锁定为 `0 m/s`，生产 YAML 不会被
修改。默认只接受 `-15°..+15°`；正值为 Autoware 左转、负值为右转。例如输入 `5`
或 `l 5` 左转 5°，输入 `-5` 或 `r 5` 右转 5°，输入 `c` 回中，输入 `q` 回中后退出。
目标会以 20 Hz 持续发布，所以操作者停留在提示符测量时不会触发控制 watchdog。

测得左右前轮角后，可直接输入：

```text
m <左前轮实测角> <右前轮实测角>
```

程序会将目标角、CAMEL `angular` 和两侧实测角保存到
`experiment/_Sys/logs/camel_steering_calibration/*/steering_measurements.csv`。实测角同样
使用左正、右负。任何退出或异常都会先持续发布 1 秒回中，再关闭 V2R。

只查看当前映射、不打开串口：

```bash
./experiment/_Sys/car/v2r/run_camel_steering_calibration.sh --dry-run
```

CAMEL V2 默认启动：

```bash
./experiment/_Sys/run_v2r.sh
```

指定 Mega 串口：

```bash
MMRHP_V2R_PORT=/dev/ttyUSB1 ./experiment/_Sys/run_v2r.sh camel_v2
```

ROS 2 控制消息默认使用 graph 发现：等待 `/control/command/control_cmd` publisher
出现后，自动选择 `autoware_control_msgs/msg/Control` 或
`autoware_auto_control_msgs/msg/AckermannControlCommand`。两个消息包同时安装也不会误选。
如果 publisher 必须在 V2R 节点之后很晚才启动，仍建议保持 `auto`；只有明确需要
固定类型时，才将 `ros2.control_message_type` 设为 `new` 或 `legacy`。

回退到旧 V2R：

```bash
./experiment/_Sys/run_v2r.sh legacy
```

串口以独占方式打开，第二个 V2R 进程会启动失败，避免两个控制源同时发送。

## 控制和安全语义

- Autoware 回调只更新目标；独立线程以 50 Hz 连续发送当前生效目标。
- 启动后从首个 RF-NANO ACK 起发送至少 700 ms 中立帧，满足 Nano 的 500 ms 解锁要求；Nano 晚上电也不会跳过该窗口。
- Autoware 控制命令超过 500 ms 未更新时，延迟队列清空并持续发送中立帧。
- RF ACK 超过 750 ms 中断时，PC 先回中；链路恢复后重新执行 700 ms 中立窗口和默认档位同步。
- 正常退出时发送 300 ms 中立帧；RF-NANO 的 1 s timeout 是最终后备。
- `run_v2r.sh` 的 Ctrl+C 会先给 ROS 2 节点发 SIGINT，等待中立帧和串口清理，超时才升级终止。
- Space 按下时会立即强制运动命令回零，但仍只是 `COAST`，不是主动 H 桥刹车，也不是硬件急停。
- 延迟注入改变“目标何时生效”，不会暂停 50 Hz RF 心跳。
- 逻辑丢包丢弃一次目标更新，心跳继续发送上一个生效目标。
- S1 换档请求会先强制线速度为零，收到该 gear sequence 的 RF ACK 后再保持至少 500 ms。
- 首次允许动力前会自动同步 `default_gear_position_b` 对应的物理 S1 位置，避免选错开环速度表。

## 开环速度和转向映射

车辆没有编码器，因此 Autoware 的目标速度通过标定表转换为开环 CAMEL
`linear_command`，不能解释为精确速度闭环。配置已分别预留：

- S1 A 前进；
- S1 A 后退；
- S1 B 前进；
- S1 B 后退。

初始表只是受 `max_linear_command: 300` 限制的 bring-up 曲线。落地实验后必须用
Vive/GTS 或固定距离计时数据替换。日志同时保存 Autoware 目标速度和最终
`linear_command`，不能把二者混为实测速度。

转向默认按“Autoware 左正、CAMEL 左负”设置 `steering_sign: -1`。架空前轮确认符号后，
可以继续使用线性映射，也可以填写 `signed_command_points` 做左右不对称的分段标定。

## 延迟日志口径

nRF24 AutoAck 只能证明 RF-NANO 已接收无线包，不证明电机或舵机已经产生物理响应。
因此：

- `MEGA_NRF_ACK`：Mega 得到 RF-NANO 无线 ACK；
- `CMD_RECEIVED`：PC 收到 Mega 对该 sequence 的发送结果；
- `CMD_SENT_BY_NRF`：为兼容旧分析脚本保留的别名，其含义仍只是 RF ACK；
- 物理执行延迟必须由 Vive/GTS、IMU、电流边沿或其他外部观测定义。

## 原有日志格式说明

- 目标
  - 在不改变现有功能的前提下，将 V2R 日志（transceiver_latency_*.csv）扩展为“统一口径”：包含 wall_time 与 ros_time（以 ROS /clock 为主轴），为后续同会话 R2V/Planner/V2R × CTE 融合提供直接对齐依据。

- 方法
  - 在 EnhancedTimingLogger 中引入时间锚点：perf_anchor、wall_anchor、ros_anchor。
  - 收到首个 /clock 后调用 set_ros_anchor(ros_time_now)，记录新的 wall/perf 与 ros 的对应关系，并在 CSV 写入一行 #meta 锚点记录。
  - 每条事件行写入 wall_time（time.time()），并用锚点线性映射得到 ros_time；若 ros_anchor 未设，则 ros_time 留空，后续可用 #meta 拟合补回。

- 输入
  - ROS 时钟话题 /clock（rosgraph_msgs/Clock）
  - 控制命令发送/回包事件（内部产生）
  - 配置文件 config/v2r_latency_config.yaml（与原版相同）

- 输出（日志文件）
  - logs/transceiver_latency_{ts}.csv，列：
    - event_type, sequence_id
    - pc_time（perf_counter 秒）
    - wall_time（time.time 秒）
    - ros_time（double 秒，若锚点可用）
    - delay_ms, nrf_latency_us
    - steering_angle, speed, trumpet_on
    - e2e_latency_ms, serial_latency_ms
  - 文件首行后紧跟一行 #meta，记录当前 perf_anchor、wall_anchor、ros_anchor，便于离线映射复现。

- 字段解释
  - wall_time：墙钟时间（秒，浮点），统一来自 time.time()。
  - ros_time：用锚点将 wall_time（或 perf_counter）线性映射到 ROS 时间轴；作为后续融合的对齐主轴。
  - serial_latency_ms：作为 ΔT_V2R 的代理延迟口径；e2e_latency_ms 与 nrf_latency_us 用于进一步拆解/解释。
  - steering_angle/speed/trumpet_on：上下文，支持工况切片与相关性分析。

- 对齐
  - 融合脚本以 df_actual（X/pose YAML）的 ros_time 为基准，最近邻对齐 V2R/Planner/R2V；本节点已将 V2R 事件行写入 ros_time，直接可对齐。
  - 若个别事件 ros_time 为空（锚点设定前），融合侧可读取 #meta 行（perf_anchor、wall_anchor、ros_anchor），按 ros = ros_anchor + (wall - wall_anchor) 回填。

- 验证
  - 时钟锚点：启动后观察日志出现 “ROS anchor set: ros_time=...”，同时 transceiver_latency.csv 第二行（#meta）有 ros_anchor。
  - 行级验证：CSV 每行应有 wall_time，绝大多数行有 ros_time；pc_time 单调递增。
  - 融合端自洽性测试（建议在融合脚本中执行）：
    - 在恒速直线路段，检验 v·E[ΔT_total] 与 Frenet 纵向误差均值的一致性；
    - 检查最近邻匹配残差分布是否在 window_ms 范围内，且无系统性漂移。
