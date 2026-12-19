# 沙盘时延注入与记录

当前可注入延迟的环节是 Autoware 控制目标进入 [CAMEL V2 节点](../../../experiment/_Sys/car/v2r/pc/camel_v2_control_publisher.py)之后、成为有效目标之前。无线发送心跳按独立定时器运行。[R2V 节点](../../../experiment/_Sys/car/r2v/carla_update_vehicle_handler.py)直接将收到的位姿写入 CARLA，当前入口未读取 `experiment/_Sys/config/r2v_latency_config.yaml`。

## 准备一次试验

1. 从仓库根目录复制[默认配置](../../../experiment/_Sys/car/v2r/pc/config/v2r_latency_config.yaml)，用本地副本记录本次参数。下列命令不会启动车辆或打开串口。
2. 先检查实际加载文件和 `camel_v2.actuation_enabled`。首次联调保持布尔值 `false`，按照 [CAMEL V2 指南](car/v2r/readme.md)完成设备验收。
3. 首轮使用 `delay_mode: none` 和 `drop_prob: 0.0` 建立基线。后续每轮只变更一个因素，记录路线、速度范围、种子和会话编号。配置在节点启动时读取。

```bash
cp -n experiment/_Sys/car/v2r/pc/config/v2r_latency_config.yaml v2r-latency.local
export MMRHP_CAMEL_V2_CONFIG="$PWD/v2r-latency.local"
```

## 参数含义

下例仅展示本地 YAML 中的 `v2r_latency` 段。保留串口、设备、日志及其他配置段。

```yaml
v2r_latency:
  delay_mode: fixed
  delay_ms: 50
  jitter_ms: 0
  drop_prob: 0.0
  queue_policy: replace
  seed: 12345
```

| 参数 | 节点行为 |
| --- | --- |
| `delay_mode` | `none` 立即应用目标，`fixed` 使用固定延迟，`uniform` 与 `normal` 分别加入均匀或正态扰动 |
| `delay_ms`、`jitter_ms` | 单位为毫秒。前者为基准，后者为均匀分布的半宽或正态分布的标准差，抽样结果最低为零 |
| `drop_prob` | 范围 0 到 1。先抽样决定是否丢弃本次目标，再计算延迟。关闭延迟后仍可丢弃目标 |
| `queue_policy` | [队列](../../../experiment/_Sys/car/v2r/pc/camel_v2_runtime.py)的 `replace` 策略在已到期目标中选最新一条，防止旧目标回写。`fifo` 逐个取出到期项，抖动可能改变到期顺序 |
| `seed` | 随机数种子。比较工况时还要核实控制输入序列与实际采样数量 |

## 核对日志

默认查看 `experiment/_Sys/logs/transceiver_latency_*.csv`。先按事件类型区分两组序号，再在同一会话和同一组内配对。

- **控制目标**。从 `AUTOWARE_CMD_RX` 跟踪到 `V2R_ENQUEUE`、`V2R_TARGET_APPLIED` 或 `V2R_DROP`。无延迟模式可直接应用。用应用和接收的 `pc_time` 之差核算实际等待时间，`delay_ms` 只表示为该目标抽取的延迟。
- **无线帧**。从 `CMD_SENT` 配对到 `MEGA_NRF_ACK` 或 `MEGA_NRF_FAIL`。同一帧的兼容事件 `CMD_RECEIVED` 不能重复计数。回执时间只覆盖发送与确认过程。分析旧协议时可参考[历史字段说明](car/v2r/tla_readme.md)。

需要关联横向误差时，按[场景采集指南](../_integrated_scenario_test/README.md)归档数据，再按 [CE2 指南](../Case/CE_2_latency_cte_analysis/guideline.md)检查时钟与输入列。
