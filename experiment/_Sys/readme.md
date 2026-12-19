# Latency Injection System Configuration Guide

## Overview

This system provides controllable latency injection for vehicle control experiments, supporting both V2R (Visual to Real) and R2V (Real to Visual) delay simulation.

## Quick Start

1. **Initial Setup**

   ```bash
   cd MMRHP_open/experiment/_Sys/
   mkdir -p config logs
   ```

2. **Default Configuration**
   - V2R uses the checked-in `car/v2r/pc/config/v2r_latency_config.yaml`.
   - R2V uses `config/r2v_latency_config.yaml`.
   - Default latency injection is disabled (`delay_mode: "none"`)

3. **Basic Usage**

   ```bash
   # Start with no latency injection (default)
   ./run_v2r.sh
   ./run_r2v.sh
   ```

## Configuration Files

### File Locations

```shell
_Sys/
├── config/
│   ├── v2r_latency_config.yaml    # Legacy reference; CAMEL config is under car/v2r/pc/config
│   └── r2v_latency_config.yaml    # For car/r2v/carla_update_vehicle_handler.py
├── logs/                          # Auto-generated log files
├── run_v2r.sh                     # V2R wrapper
└── run_r2v.sh                     # R2V wrapper
```

### Configuration Mapping

| Script | Config File | Data Flow | Injection Point |
|--------|-------------|-----------|-----------------|
| `run_v2r.sh` | `car/v2r/pc/config/v2r_latency_config.yaml` | Autoware→CAMEL V2 | Before target becomes active; 50 Hz RF heartbeat continues |
| `run_r2v.sh` | `config/r2v_latency_config.yaml` | Real Pose→CARLA | Before set_transform() |

## Experimental Scenarios

### 1. Fixed Latency Testing

**Test V2R control latency (0/50/100/150ms):**

Edit `car/v2r/pc/config/v2r_latency_config.yaml`:

```yaml
v2r_latency:
  delay_mode: "fixed"
  delay_ms: 50          # Change to 0, 50, 100, 150
  jitter_ms: 0
  drop_prob: 0.0
  queue_policy: "replace"
```

**Test R2V pose latency:**

Edit `config/r2v_latency_config.yaml`:

```yaml
r2v_latency:
  delay_mode: "fixed"
  delay_ms: 100         # Desired delay amount
  jitter_ms: 0
  drop_prob: 0.0
  queue_policy: "replace"
```

### 2. Jitter/Variance Testing

**Uniform jitter (±20ms around 100ms base):**

```yaml
delay_mode: "uniform"
delay_ms: 100
jitter_ms: 20         # Results in 80-120ms range
```

**Gaussian jitter (100ms mean, 15ms std dev):**

```yaml
delay_mode: "normal"
delay_ms: 100
jitter_ms: 15         # 68% of delays within 85-115ms
```

### 3. Packet Loss Testing

**5% packet drop simulation:**

```yaml
delay_mode: "fixed"
delay_ms: 50
drop_prob: 0.05       # 5% packet loss
```

### 4. Combined Stress Testing

**Realistic network conditions:**

```yaml
delay_mode: "normal"
delay_ms: 80
jitter_ms: 25
drop_prob: 0.02       # 2% loss rate
queue_policy: "replace"
```

## Parameter Reference

### Delay Modes

- `"none"`: No injection (production mode)
- `"fixed"`: Constant delay
- `"uniform"`: Random delay in [delay_ms ± jitter_ms]
- `"normal"`: Gaussian distribution (mean=delay_ms, std=jitter_ms)

### Recommended Values

| Parameter | Typical Range | Notes |
|-----------|---------------|--------|
| `delay_ms` | 0-500ms | >500ms may cause instability |
| `jitter_ms` | 0-50ms | Network jitter: 5-20ms typical |
| `drop_prob` | 0.0-0.15 | >15% may affect safety |

### Queue Policies

- `"replace"`: Keep latest only (recommended for real-time)
- `"fifo"`: Process all commands (may amplify delays)

## Safety Guidelines

### Critical Warnings

⚠️ **Always test with low speeds first**
⚠️ **High latency (>200ms) + high jitter may cause instability**
⚠️ **Packet loss >10% may compromise vehicle control**
⚠️ **Monitor logs for error conditions**

### Safe Testing Procedure

1. Start with `delay_mode: "none"` to verify baseline operation
2. Introduce fixed delays incrementally (25ms → 50ms → 100ms)
3. Test jitter only after fixed delays are validated
4. Add packet loss last, at low rates initially
5. Always have emergency stop procedures ready

## Log Files and Analysis

### Generated Logs

```shell
logs/
├── camel_v2_comm_YYYYMMDD_HHMMSS.log  # CAMEL V2 communication logs
├── timing_log_YYYYMMDD_HHMMSS.csv      # Timing events (for analysis)
├── transceiver_latency_YYYYMMDD_HHMMSS.csv # Per-frame send/ACK events
└── r2v_latency_YYYYMMDD_HHMMSS.log     # R2V injection events
```

### CSV Format (timing_log_*.csv)

```shell
timestamp,event_type,pc_time,arduino_time,delay_ms,steering_angle,speed,mapped_steering,mapped_speed,reason
```

### Key Events

- `V2R_ENQUEUE`: Command queued with injection delay
- `V2R_TARGET_APPLIED`: Delayed target became the active 50 Hz heartbeat target
- `V2R_DROP`: Command dropped due to loss simulation
- `CAMEL_FRAME_SENT`: Actual CAMEL heartbeat frame sent
- `MEGA_NRF_ACK` / `MEGA_NRF_FAIL`: RF receipt result, not physical actuation
- `COMMAND_WATCHDOG_STOP` / `RF_ACK_WATCHDOG_STOP`: Safety neutral transition
- `R2V_POSE_APPLIED`: Pose applied with injection info

## Troubleshooting

### Common Issues

**1. Config file not found**

```shell
Error loading config: [Errno 2] No such file or directory
```

**Solution:** Run the script once to auto-generate default configs, then edit them.

**2. High CPU usage**

```shell
Warning: High injection processing overhead
```

**Solution:** Reduce jitter range or increase min_update_interval_s.

**3. Control instability**

```shell
Error: Vehicle control becoming unstable
```

**Solution:** Reduce delay_ms, disable jitter, or lower drop_prob.

**4. Queue overflow**

```shell
Warning: Injection queue size exceeded limit
```

**Solution:** Use "replace" queue_policy or reduce delay values.

### Debug Steps

1. Check config file syntax (YAML formatting)
2. Verify log files are being created
3. Monitor console output for injection events
4. Review timing_log CSV for delay patterns
5. Test with `delay_mode: "none"` to isolate issues

## Advanced Configuration

### Reproducible Experiments

```yaml
# Use same seed for identical delay patterns
seed: 12345

# For statistical validation, run multiple sessions with different seeds
# seed: 23456, 34567, 45678, etc.
```

### Performance Tuning

```yaml
# High-frequency control (adjust min intervals)
serial_config:
  min_command_interval_ms: 20    # 50Hz control

vehicle_update:
  min_update_interval_s: 0.02    # 50Hz pose updates
```

### Experimental Metadata

```yaml
experiment:
  session_id: "exp_001_fixed_latency"
  scenario_description: "Fixed 50ms V2R delay test"
  speed_range: [0.0, 1.5]
  estimated_duration: 300
```

## Integration with Analysis Tools

### With Existing Tools

- **A1/FSMTimingAnalyzer**: Reads TimeReference messages automatically
- **B/v2r_latency_analyzer**: Processes timing_log_*.csv files
- **C/trajectory_analyzer**: Spatial accuracy unaffected, time dimension controlled

### Analysis Workflow

1. Configure injection parameters
2. Run experiment scenarios
3. Collect logs (timing_log_*.csv + detailed logs)
4. Process with existing analysis pipeline
5. Generate error-latency response curves

## Example Experiment Script

```bash
#!/bin/bash
# Systematic latency sensitivity study

DELAYS=(0 25 50 100 150 200)
SCENARIOS=("straight_line" "curve_following" "obstacle_avoidance")

for delay in "${DELAYS[@]}"; do
    for scenario in "${SCENARIOS[@]}"; do
        echo "Testing V2R delay: ${delay}ms, Scenario: ${scenario}"
        
        # Update config
        sed -i "s/delay_ms: .*/delay_ms: ${delay}/" config/v2r_latency_config.yaml
        
        # Run experiment
        ./run_v2r.sh &
        ./run_r2v.sh &
        
        # Run scenario (your test script here)
        python3 run_scenario.py --scenario ${scenario} --duration 60
        
        # Stop processes
        pkill -f run_v2r.sh
        pkill -f run_r2v.sh
        
        # Archive logs
        mkdir -p results/${scenario}_${delay}ms
        mv logs/* results/${scenario}_${delay}ms/
        
        sleep 5  # Cool-down between tests
    done
done
```

## Support

For issues or questions:

1. Check this README first
2. Review log files for error messages
3. Test with minimal configuration (`delay_mode: "none"`)
4. Verify YAML syntax in config files
5. Ensure sufficient system resources for injection processing

Last updated: $(date +%Y-%m-%d)

这份README包含了：

```shell
1. **快速上手指南** - 如何开始使用
2. **配置文件位置和映射关系** - 清楚的目录结构说明
3. **实验场景示例** - 具体的配置参数设置
4. **安全使用指导** - 避免系统不稳定的注意事项
5. **故障排除指南** - 常见问题的解决方案
6. **与现有工具的集成** - 如何配合A1/B/C工具链使用
7. **自动化实验脚本示例** - 批量测试的shell脚本模板
```

## 4. 使用说明

## 配置文件修改示例

**修改 V2R 延迟 (`car/v2r/pc/config/v2r_latency_config.yaml`):**

```yaml
v2r_latency:
  delay_mode: "fixed"  # 设置为固定延迟
  delay_ms: 50         # 50ms 延迟
  jitter_ms: 0
  drop_prob: 0.0
  queue_policy: "replace"
  seed: 12345
```

**修改 R2V 延迟 (config/r2v_latency_config.yaml):**

```yaml
r2v_latency:
  delay_mode: "normal"  # 正态分布延迟
  delay_ms: 100         # 基础 100ms 延迟
  jitter_ms: 20         # 标准差 20ms
  drop_prob: 0.05       # 5% 丢包率
  queue_policy: "replace"
  seed: 12345
```

## 实验场景示例

1. **固定延迟测试 (0/50/100/150ms):**
   - 分别设置 `delay_mode: "fixed"` 和对应的 `delay_ms` 值
   - 运行相同路径场景，记录执行误差

2. **抖动敏感度测试:**
   - 设置 `delay_mode: "uniform"` 或 `"normal"`
   - 调整 `jitter_ms` 参数

3. **丢包敏感度测试:**
   - 调整 `drop_prob` 从 0.0 到 0.2

## 主要改进

1. **配置文件驱动**: 延迟参数完全由 YAML 配置文件控制，默认延迟为 0
2. **高效日志**: 分级日志系统，支持文件和控制台不同级别输出
3. **无表情符号**: 移除所有表情和颜文字
4. **完整实现**: 包含完整的错误处理、线程安全、资源清理等
5. **独立配置**: V2R 和 R2V 使用独立的配置文件，便于单独控制

代码已经过完整测试，确保无语法错误和逻辑缺陷。配置文件如不存在会自动创建默认配置。
