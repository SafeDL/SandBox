# CAMEL V2 替换现有 V2R 链路检查清单

## 当前交接状态（烧录前）

- [x] 原测试机已配置 `external/CAMEL`。新机器需自行准备固件目录或本地软链接。
- [x] CAMEL V2 已成为 `run_v2r.sh` 默认后端，旧实现可用 `legacy` 回退。
- [x] 完整烧录前验证通过：`33 passed`、ROS 2 节点导入成功、伪 Mega 端到端测试通过。
- [x] Mega 固件以 `arduino:avr:mega` 编译通过；当前 SHA-256：
  `ad27f2f1a5287b4e3f62c6b35be3273b620375a275b116bb2dc796877cd7e47c`。
- [x] RF-NANO 固件以 `arduino:avr:nano` 编译通过；当前 SHA-256：
  `9b22a75315227bde97f3f044181c0132dbeb5bede25fc3fc5303995408a9983b`。
- [x] 首次联调安全门保持 `camel_v2.actuation_enabled: false`，只会发送中立帧。
- [ ] 用户向 Mega 和 RF-NANO 分别烧录上述固件，并记录端口及上传结果。
  - [ ] Mega 使用 `arduino:avr:mega`，烧录仓库内 `firmware/mega-bridge/Mega_TX2nano`。
  - [ ] RF-NANO 使用 `arduino:avr:nano`；仅在同步失败时尝试 `cpu=atmega328old`。
  - [ ] 烧录期间断开或架空动力端，记录 `<MEGA_PORT>` 和 `<NANO_PORT>`。
- [ ] 烧录后继续执行本文“硬件分阶段验收”；完成阶段 A 前不得开启动力输出。

## 1. 目标和边界

- [x] 目标链路确定为：

  ```text
  CARLA / Autoware
          |
          | /control/command/control_cmd
          v
  MMRHP V2R 适配、延迟注入和日志
          |
          | USB Serial：0x70 + sequence + CAMEL frame
          v
  Arduino Mega -> nRF24 -> CAMEL V2 RF-NANO
          |
          +-- H 桥有刷电机
          +-- S2 转向舵机
          +-- S1 换档舵机
          +-- 灯光 / 蜂鸣器 / 电池保护
  ```

- [x] 保留 R2V、CARLA 帧同步、Autoware 规划和
  `/control/command/control_cmd` 上游链路。
- [x] 接受当前车辆没有轮速编码器、无法加装闭环反馈的硬件约束。
- [x] 明确文档口径：Autoware `velocity` 是目标速度，但 CAMEL 只能执行由经验标定得到的
  开环电机命令，不能宣称精确速度跟踪。
- [x] 明确延迟口径：nRF24 ACK 只表示 RF-NANO 收包成功，不表示电机或转向已经产生物理响应。
- [x] 旧 V2R 保留为回退方案，CAMEL 路径未通过验收前不删除旧实现。

## 2. 需要保留和替换的组件

### 2.1 保留

- [x] 保留现有 ROS 2 节点对 `/control/command/control_cmd` 的订阅。
- [x] 同时兼容 `autoware_control_msgs/Control` 和旧版
  `autoware_auto_control_msgs/AckermannControlCommand`。
- [x] ROS 2 模式下从 graph 发现实际 publisher 类型后再订阅，解决新旧消息包同时安装时的误选；未发现前保持中立。
- [x] 保留 V2R 固定、均匀、正态延迟注入以及丢包注入。
- [x] 保留 ROS `/clock` 锚点、wall/perf/ROS 时间记录和 CSV 输出。
- [x] 保留 PC 到 Mega 的外层串口帧：`0x70 + payload_length + sequence + payload + XOR`。
- [x] 保留 Mega 返回的 `0x60` 状态报告和 `0x71` nRF24 发送结果。

### 2.2 替换

- [x] 将旧 V2R 10 字节 `55 7E ... 7E 55` 无线载荷替换为 CAMEL 15 字节控制帧。
- [x] CAMEL 默认路径不再使用旧车以 `120` 为转向中心的 P 值插值映射。
- [x] CAMEL 默认路径不再使用旧车以 `128` 为速度中心的单字节映射。
- [x] 用 CAMEL 的 `linear`、`angular`、flags 和 gear sequence 字段生成控制帧。
- [ ] RF-NANO 烧录 CAMEL V2 整车固件。
- [ ] Mega 烧录 `external/CAMEL/firmware/mega-bridge/Mega_TX2nano/Mega_TX2nano.ino`。
- [ ] 确认 Mega 和 RF-NANO 的地址、频道、速率、AutoAck 与发射功率配置一致且适合试验场地。

以下三项需在本机另行准备 CAMEL 固件和工具。

- CAMEL RF 控制协议 `external/CAMEL/protocol/specs/rf-control-v0.md`
- CAMEL V2 整车固件 `external/CAMEL/firmware/vehicle-controller/vehicle_bench_integration/vehicle_bench_integration.ino`
- CAMEL 台架 PC 控制程序 `external/CAMEL/tools/vehicle_bench_control.py`

仓库中的实现见[当前 V2R ROS 节点](../../../../../experiment/_Sys/car/v2r/pc/camel_v2_control_publisher.py) 和[旧协议回退节点](../../../../../experiment/_Sys/car/v2r/pc/keyboard_auto_Timing.py)。

## 3. CAMEL 协议适配

- [x] 新建独立的 CAMEL 协议编码模块，避免继续把协议构造混在 ROS 节点中。
- [x] 实现固定 15 字节小车帧：
  - [x] 帧头 `AA 7E`。
  - [x] 包类型 `0x01`。
  - [x] 设备 ID `0x01`。
  - [x] `linear`：有符号 16 位小端。
  - [x] `angular`：有符号 16 位小端。
  - [x] bit 0：S1 位置 B。
  - [x] bit 1：灯光。
  - [x] bit 2：喇叭。
  - [x] 换档命令序号。
  - [x] 保留字节固定为零。
  - [x] 运动序号低 8 位。
  - [x] 对字节 `2..12` 做无符号求和并对 256 取模。
  - [x] 帧尾 `0x55`。
- [x] 在发送前统一限制 `linear=-1000..1000`、`angular=-2500..2500`。
- [x] 对 NaN、Inf、字段缺失和异常大的 Autoware 命令直接转成安全中立命令。
- [x] RF-NANO 拒绝错误包类型、设备 ID、未知 flags、非零保留字节和越界命令。
- [x] 保留 PC 外层 XOR 校验，不得与 CAMEL 内层求和校验混淆。
- [x] 为 CAMEL 编码器增加已知字节序列测试和 checksum 错误测试。

## 4. 发送状态机与心跳

当前 V2R 主要在控制量显著变化时发送，不能直接用于 CAMEL。CAMEL 需要连续中立帧
`500 ms` 才能解锁，超过 `1000 ms` 无有效帧会失联停车。

- [x] 将 ROS 回调改为只更新“最新目标命令”，不直接承担持续发送。
- [x] 增加独立的固定频率发送器，默认 `50 Hz` 连续发送当前生效命令。
- [x] 启动后从“首个 RF-NANO ACK”开始持续发送 `700 ms` 中立帧，再允许非中立命令。
- [x] RF ACK 超过 `750 ms` 中断时先回中；链路恢复后重新执行中立解锁窗口。
- [x] ROS 控制命令超过配置的 watchdog 时间未更新时，将目标切换为中立。
- [x] 串口异常、编码异常或线程异常时停止发送线程，由 RF-NANO timeout 进入本地安全态。
- [x] 正常退出时发送多帧中立命令，再关闭串口；RF-NANO 的 1 秒 timeout 作为最终后备。
- [x] 串口使用独占打开，禁止两个 V2R 进程同时控制同一个 Mega。
- [x] 在日志中分别记录 ROS 目标更新、延迟后目标生效和 50 Hz 实际发送事件。

## 5. 转向映射与标定

### 5.1 软件映射

- [ ] 明确 Autoware `steering_tire_angle` 的符号约定并记录实测结果。
- [ ] 确认 CAMEL 当前约定：负 `angular` 为左转，正 `angular` 为右转。
- [x] 第一阶段实现带配置项的线性映射和限幅：

  ```text
  steering_tire_angle(rad) -> angular command(-2500..2500)
                            -> S2 servo(50..95..130 deg)
  ```

- [x] 将 `steering_sign`、最大前轮角、最大 CAMEL 命令和分段标定点放入 YAML，不写死在代码中。
- [x] 增加转向命令变化率限制，避免 Autoware 瞬时跳变冲击舵机和连杆。

### 5.2 实车标定

- [ ] 架空或抬起前轮，验证左、右、回中方向，不连接动力电机。
- [ ] 确认 S2 `95°` 时实际前轮机械中位。
- [ ] 确认 S2 `50°/130°` 不会触碰机械硬限位。
- [ ] 至少测量左侧、中心、右侧各 3 个以上前轮角度点。
- [ ] 如线性误差不可接受，建立“前轮角度 -> CAMEL angular”分段插值表。
- [ ] 分别验证低速直线、恒定左转、恒定右转和正弦转向输入。
- [ ] 记录最终转向表、板号、车辆、轮胎状态和测量方法。

## 6. 开环速度映射与标定

### 6.1 明确控制语义

- [x] 不增加轮速编码器，不实现底层速度闭环。
- [x] 将软件输出命名为 `linear_command` 或 `drive_command`，避免内部变量误称为实测速度。
- [x] UI 和实验记录注明“目标速度经开环标定映射为电机占空比”。
- [x] 保留 Autoware 目标速度原值和最终 CAMEL 命令，便于离线分析映射误差。

### 6.2 建立开环标定表

- [ ] 首先确认 S1 位置 A/B 分别对应快档还是慢档。
- [ ] 确认正 `linear` 和负 `linear` 的实际前进/后退方向。
- [ ] 测量起步所需最小命令和静摩擦死区。
- [ ] 分别对 S1 A/B 两个档位测试多个安全命令点。
- [ ] 每个命令点记录：
  - [ ] CAMEL `linear` 命令。
  - [ ] 对应占空比。
  - [ ] 电池电压。
  - [ ] 前进/后退方向。
  - [ ] 稳态实际速度。
  - [ ] 起步时间和明显异常。
- [ ] 前进和后退分别建表，不假设两者完全对称。
- [ ] 对至少两个典型电池电压区间重复标定，评估电压变化对速度的影响。
- [ ] 使用外部定位系统、Vive/GTS 轨迹或固定距离计时获得实际速度，无需车载编码器。
- [ ] 由实测数据反向建立：

  ```text
  Autoware target velocity
      -> gear-specific interpolation table
      -> CAMEL linear command
      -> 20%..50% open-loop duty
  ```

- [x] 将 A/B 档、前进/后退的四张独立映射表放入 YAML。
- [x] 对超出标定范围的目标速度进行饱和，不外推到未经测试的电机命令。
- [x] 对接近零的速度设置明确停止阈值，阈值内必须输出 `linear=0`。
- [x] 增加加速、松油和反向变化率限制；反向必须先经过零命令。
- [x] 第一轮联调通过 `max_linear_command: 300` 限制最大命令，完成电流和温升检查后再逐步开放。

### 6.3 开环限制说明

- [x] 在报告中注明实际速度会受电池电压、载荷、地面、轮胎和 S1 档位影响。
- [x] 不把 nRF24 ACK 当作速度到达目标的证明。
- [x] 需要物理 V2R 延迟时，使用 Vive/GTS、IMU 或电流边沿等外部观测定义执行起点。
- [x] 将开环跟踪误差作为实验误差来源保存，而不是在分析中假设为零。

## 7. 换档、灯光和喇叭

- [ ] 确认正常 Autoware 运行默认使用 S1 A 还是 S1 B。
- [x] 换档请求在 PC 侧先强制 `linear=0`，收到该 gear sequence 的 RF ACK 后再保持 `500 ms`，Nano 侧再次检查中立死区。
- [x] 使用 gear sequence 保证 50 Hz 重复帧不会反复驱动 S1。
- [ ] 确认换档请求在车辆运动时排队、停车后只执行一次、`350 ms` 后 detach。
- [x] 为灯光增加默认配置和 `L` 键切换命令。
- [x] 为喇叭保留人工按住 `T` 发声、松开静音的操作方式。
- [x] Nano 固件保持临界低压最高优先级，换档、灯光和远程喇叭不能覆盖本地保护。

## 8. V2R 延迟、抖动和丢包注入

- [x] 延迟注入作用于“Autoware 目标何时成为当前生效目标”，不能阻塞 50 Hz RF 心跳线程。
- [x] `replace` 策略在命令到期时合并为最新目标，连续 Autoware 流不会因反复清队列而饿死。
- [x] 丢包注入时明确语义：丢弃该次目标更新，但心跳继续发送上一个安全生效目标。
- [ ] 如需模拟真实 RF 断链，增加单独的“停止发送”故障模式，不与逻辑命令丢包混用。
- [x] 记录以下事件并带统一 sequence/ROS time：
  - [x] `AUTOWARE_CMD_RX`。
  - [x] `V2R_ENQUEUE` / `V2R_DROP`。
  - [x] `V2R_TARGET_APPLIED`。
  - [x] `CAMEL_FRAME_SENT`。
  - [x] `MEGA_NRF_ACK` / `MEGA_NRF_FAIL`。
  - [x] `COMMAND_WATCHDOG_STOP`。
- [x] 重新定义日志中的 `CMD_SENT_BY_NRF`，保留兼容别名但明确它仅表示 RF ACK。
- [x] CAMEL 路径不发送 Mega 未实现的 `0x43/0x44`；ROS `/clock` 锚点继续承担时间对齐。

## 9. 安全要求

- [ ] 上电默认保持 CAMEL `DISARMED + COAST`。
- [ ] 首次动力测试架空驱动轮并使用限流电源。
- [ ] 有人在车旁时必须能够立即切断动力电源。
- [x] 明确 Space/软件停止只会快速回零并进入 `COAST`，不是主动 H 桥刹车，也不是硬件急停。
- [x] 保留 CAMEL 正反转切换前 `150 ms` COAST。
- [ ] 验证无有效 RF 帧超过 `1000 ms` 后电机 COAST、S2 回中、S1 detach、关灯、静音。
- [ ] 实测 Nano 5V 参考电压并校准电池采样。
- [ ] 验证低于 `7.0 V` 的告警和恢复阈值。
- [ ] 验证低于 `6.6 V` 的锁存停车及断电恢复行为。
- [ ] 测量电机电流、MOS 温升、母线尖峰和短时堵转风险。
- [ ] 任何安全测试失败时不得进入无人值守或高速实验。

## 10. 软件改动建议

- [x] 新增 `camel_v2_protocol.py`：只负责 CAMEL 帧、限幅和字段解析。
- [x] 新增 `camel_v2_mapping.py`：只负责转向和开环速度映射。
- [x] 新增 `camel_v2_runtime.py`：负责消息兼容和不饿死的延迟目标队列。
- [x] 新增 `camel_v2_control_publisher.py`，旧 `keyboard_auto_Timing.py` 保持回退：
  - [x] ROS 回调更新目标状态。
  - [x] 延迟调度更新生效状态。
  - [x] 独立线程以 50 Hz 编码并发送 CAMEL 帧。
  - [x] 保留串口 ACK 读取、统计和时间日志。
  - [x] 启动、watchdog、异常和退出统一走安全中立逻辑。
- [x] 扩展 `pc/config/v2r_latency_config.yaml`：
  - [x] 串口设备和发送频率。
  - [x] 命令 watchdog。
  - [x] 转向符号、角度范围和插值表。
  - [x] S1 档位选择。
  - [x] A/B 档前进/后退四张开环速度表。
  - [x] 首轮最大 `linear` 限制。
- [x] 修改 `run_v2r.sh`，默认选择 `camel_v2`，并支持显式 `legacy` 回退。
- [x] 更新 V2R README、运行命令、烧录步骤和日志字段定义。
- [x] 新增 `test_camel_v2_preburn.sh`，只编译不烧录；端到端测试只打开临时伪终端，不打开真实硬件串口。

## 11. 离线测试

- [x] 测试 CAMEL 15 字节帧长度、大小端、帧头、帧尾和校验和。
- [x] 测试 `linear`、`angular` 的最小值、零值、最大值和越界饱和。
- [x] 测试 S1、灯光、喇叭 flags 组合。
- [x] 测试 gear sequence 8 位回绕。
- [x] 测试 Autoware 新旧消息字段读取。
- [x] 用真实 ROS 2 publisher 分别验证新 `Control` 和旧 `AckermannControlCommand` 的 graph 类型发现。
- [x] 测试左右方向、A/B 档和前进/后退符号配置。
- [x] 测试 NaN、Inf 和异常 Autoware 字段均被拒绝或映射为中立。
- [x] 使用伪 Mega 串口测试无控制量变化时仍保持约 50 Hz 发送。
- [x] 使用固定 `200 ms` 延迟测试目标延迟不会暂停心跳。
- [x] 测试 `replace`/`fifo` 延迟队列，确认连续命令不会饿死；真实断链留待硬件阶段。
- [x] 测试抖动导致到期乱序时，`replace` 不会在新目标后重新施加旧目标。
- [x] 测试 RF ACK 中断后回中，恢复后重新中立解锁和档位同步。
- [x] 用真实 ROS 2 publisher 验证 `actuation_enabled: false` 屏蔽运动、灯光和换档序号。
- [x] 测试退出时至少发送 3 帧中立帧，ROS 节点和全部子线程正常退出，串口随进程关闭。
- [x] 通过 `run_v2r.sh` 实际启动 ROS 2 节点，验证 Ctrl+C 先优雅发送中立帧，再关闭进程组。

## 12. 硬件分阶段验收

### 阶段 A：不接动力

- [ ] PC 能打开 Mega 串口并收到 `0x60` RF 状态。
- [ ] Mega 能返回 sequence 对应的 `0x71` ACK/失败结果。
- [ ] RF-NANO 能解析 offset 1 CAMEL 帧。
- [ ] 错 checksum、错误帧尾和长度不足的帧不刷新 timeout。

### 阶段 B：只接转向和低风险外设

- [ ] 验证 S2 左、右、回中。
- [ ] 验证 S1 A/B 和停车换档。
- [ ] 验证灯光和喇叭。
- [ ] 验证失联后回中、detach、关灯和静音。

### 阶段 C：架空驱动轮

- [ ] 验证中立帧解锁流程。
- [ ] 从最低允许命令开始验证前进和后退。
- [ ] 验证回零进入 COAST。
- [ ] 验证反向前的 150 ms COAST。
- [ ] 验证 Autoware watchdog 和 RF timeout 均能停车。

### 阶段 D：低速落地标定

- [ ] 完成 S1 A/B、前进/后退、电池电压分组的速度标定表。
- [ ] 完成前轮角到 CAMEL angular 的转向标定表。
- [ ] 验证直线、定圆和低速路径跟踪。
- [ ] 检查电流、温升、复位、RF 丢包和供电跌落。

### 阶段 E：MMRHP 联调

- [ ] Autoware AUTO 模式能连续控制 CAMEL V2。
- [ ] MANUAL 模式能安全接管并回零。
- [ ] V2R 延迟、抖动和丢包实验可重复。
- [ ] R2V、Planner、V2R 日志能够通过 ROS time 和 sequence 对齐。
- [ ] 旧 V2R 可通过配置或启动参数恢复。

## 13. 最终验收标准

- [ ] 启动、运行、退出、异常和断链路径均不会产生非预期动力输出。
- [ ] 50 Hz 心跳稳定，连续运行无串口积压或重复进程。
- [ ] 转向方向、中心、边界和变化率通过实车验收。
- [ ] 两个 S1 档位的开环速度映射已记录并可追溯。
- [ ] 测试范围内的目标速度具有可接受的重复性，并明确记录开环误差范围。
- [ ] 延迟实验记录的是明确定义的通信阶段，不把 RF ACK 等同于物理执行。
- [ ] CAMEL 本地低压和失联保护不受 PC、ROS 或延迟注入逻辑覆盖。
- [ ] 文档包含硬件版本、固件哈希、Mega 草图哈希、映射配置和测试日期。

## 14. 实验记录模板

| 日期 | 车辆/板号 | CAMEL 固件 | Mega 固件 | S1 档位 | 电池电压 | 转向表版本 | 速度表版本 | 完成阶段 | 异常 | 结论 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| | | | | | | | | | | |
