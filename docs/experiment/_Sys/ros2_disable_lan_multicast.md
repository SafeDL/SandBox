# ROS2/Autoware 运行时局域网组播风暴：分析、定位、处理、验证（CycloneDDS）

> 适用场景：系统只在单机运行，但运行 Autoware/ROS2 时会向局域网持续发送大量 UDP 组播（常见目的地址 `239.255.0.1:7400`），影响同网段设备。

## 1. 问题现象

- 在物理网卡（例如 `enp0s31f6`）上持续看到 DDS/RTPS 相关 UDP 组播包，例如：
  - `10.x.x.x:随机端口 -> 239.255.0.1:7400`
- 同机 ROS2 话题通信可能仍然正常（不代表“没有出网卡发组播”）。

## 2. 根因分析

### 2.1 DDS 默认发现机制会组播到局域网

ROS2 的通信底层是 DDS（RMW），默认使用的“发现（discovery）”会通过局域网组播广播“我在这、我有哪些实体”。

在本仓库中，`GUI/backend/plugins/sut_autoware_plugin.py` 将 `RMW_IMPLEMENTATION` 默认设置为：

- `rmw_cyclonedds_cpp`（CycloneDDS）

CycloneDDS 若不限制网卡绑定，默认会选择物理网卡进行发现组播，从而在 LAN 上产生大量 UDP 包。

### 2.2 误区：简单设置 `ROS_LOCALHOST_ONLY=1` 可能导致启动失败

`ROS_LOCALHOST_ONLY=1` 是“一刀切只走本机回环”的方式，但在某些环境/启动链路下可能触发启动报错或不兼容（例如某些节点/工具、容器网络、或 daemon 行为差异）。

因此我们采用更可控的方式：**仍使用 CycloneDDS，但把 DDS 网络绑定到回环接口 `lo`，并使用 localhost 单播 Peers 做发现**。

### 2.3 误区：把 CycloneDDS 的 multicast 全关掉会导致同机进程互相发现失败

如果配置里设置：

- `<AllowMulticast>false</AllowMulticast>`

同时又没有配置静态 `Peers`，那么 CycloneDDS 可能连同机的自动发现也会受影响（表现为“同一台机器不同进程之间通信被关掉”）。

正确做法：

- 绑定回环接口 `lo`（保证不出物理网卡）
- 回环接口通常不具备 multicast 能力：关闭 multicast，并配置 `Discovery/Peers` 指向 `127.0.0.1:<port>`（显式单播 peer 端口）以保证同机发现

> 关键点：绑定到回环接口 `lo` 后，DDS 的 UDP 只会走回环；通过 `Peers=127.0.0.1:<port>` 的单播发现可避免 LAN 组播。

### 2.4 常见“仍看到组播”的原因：进程没吃到 `CYCLONEDDS_URI`

如果你的终端里：

- `CYCLONEDDS_URI` 为空
- `ROS_DOMAIN_ID` 为空

那么该终端启动的 `ros2`/节点就会用默认 DDS 配置，从而继续向局域网发组播。

另一个高频来源是 `ros2 daemon`：它可能在你设置环境变量之前就启动了，并一直沿用旧环境。

## 3. 定位过程（命令集）

### 3.1 抓包确认“是不是 DDS 发现组播”

DDS/RTPS 典型特征：目的多播地址 `239.255.0.0/16`，端口常见在 7400 附近。

```bash
sudo tcpdump -n -i enp0s31f6 'udp and (dst net 239.255.0.0/16) and portrange 7400-9000'
```

如果看到类似：

- `... > 239.255.0.1.7400: UDP ...`

基本可判定是 DDS/RTPS 发现流量。

> 提示：用 `udp and ip multicast` 会抓到 mDNS/SSDP 等其它协议，噪声很大，不适合定位 DDS。

### 3.2 检查当前终端是否加载了本仓库的 DDS 本地配置

在你准备启动 Autoware/ROS2 的每个终端运行：

```bash
echo "RMW=$RMW_IMPLEMENTATION"
echo "CYCLONEDDS_URI=$CYCLONEDDS_URI"
echo "ROS_DOMAIN_ID=$ROS_DOMAIN_ID"
```

期望：

- `RMW=rmw_cyclonedds_cpp`
- `CYCLONEDDS_URI=file:///.../experiment/_Sys/config/cyclonedds_local_only.xml`
- `ROS_DOMAIN_ID=46`（或你实际使用的 domain id）

### 3.3 定位“是谁在向 239.255.0.1:7400 发包”

注意：本地源端口通常是随机的（例如 56810），所以用 `lsof -iUDP:7400` 往往抓不到。

更有效：直接查“远端为 239.255.0.1:7400 的 socket”：

```bash
sudo ss -uapn | grep '239\.255\.0\.1:7400'
```

输出里会带 `users:(("xxx",pid=...,fd=...))`，即可定位进程。

### 3.4 排除 `ros2 daemon` 的干扰

`ros2` CLI 会启动常驻 daemon，它可能在旧环境下持续组播。

排查阶段建议：

```bash
ros2 daemon stop
export ROS2CLI_DISABLE_DAEMON=1
```

## 4. 处理方案（本仓库落地）

目标：**单机运行、同机进程互通、LAN 上不再发送 DDS 组播**。

### 4.1 使用 CycloneDDS 的“回环绑定”配置（推荐）

仓库新增/使用配置文件：

- `experiment/_Sys/config/cyclonedds_local_only.xml`

核心配置：

- `<Interfaces><NetworkInterface name="lo" /></Interfaces>`
- `<AllowMulticast>false</AllowMulticast>`
- `Discovery/Peers`：显式列出 `127.0.0.1` 的 discovery 端口（本仓库按 `ROS_DOMAIN_ID=46` 预生成了一段端口范围）

这样：

- DDS 仅绑定回环接口，不会走物理网卡
- 发现通过本机单播 peer 完成（无需 multicast）

### 4.2 启动链路接入（环境变量）

在启动 Autoware/ROS2 之前设置：

- `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`
- `CYCLONEDDS_URI=file:///.../cyclonedds_local_only.xml`

仓库里已接入：

- `experiment/_Sys/initial_config.bash`
  - 默认 `ROS_DOMAIN_ID=46`
  - 默认 `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`
  - 通过开关 `MMRHP_CYCLONEDDS_LOCAL_ONLY=1` 自动设置 `CYCLONEDDS_URI`
- `experiment/_Sys/car/test_run_car.sh`（以及 `GUI/car/test_run_car.sh`）
  - 同样设置 `RMW_IMPLEMENTATION` 与 `CYCLONEDDS_URI`

使用方式：

```bash
cd <repo-root>/experiment/_Sys
source initial_config.bash

# （可选）排查阶段禁用 daemon
ros2 daemon stop
export ROS2CLI_DISABLE_DAEMON=1

# 然后再启动你的 Autoware/脚本
```

## 5. 验证清单

### 5.1 功能验证：同机 ROS2 进程互通

开两个终端（都先 `source initial_config.bash`），执行：

终端 A：

```bash
ros2 topic pub /_mmrhp_ping std_msgs/msg/String "{data: 'ping'}" -r 5
```

终端 B：

```bash
ros2 topic echo /_mmrhp_ping
```

期望：终端 B 能持续收到 `ping`。

### 5.2 网络验证：物理网卡不再出现 DDS 组播

```bash
sudo tcpdump -n -i enp0s31f6 'udp and (dst net 239.255.0.0/16) and portrange 7400-9000'
```

期望：在运行 ROS2/Autoware/上述 ping 测试期间，不再看到 `-> 239.255.0.1.7400` 之类的包。

> 注意：你可能仍会在网卡看到 mDNS/SSDP 等其它组播（例如 `224.0.0.251:5353`、`239.255.255.250:1900`），这些与 ROS2 无关。

### 5.3 环境验证：确认 `CYCLONEDDS_URI` 不为空

```bash
echo "$CYCLONEDDS_URI"
```

如果为空：说明该终端没有 `source initial_config.bash`，或启动链路未继承环境。

## 6. 常见坑与排查

- 现象：`ros2 topic` 一运行就开始刷 `239.255.0.1:7400`
  - 原因：`ros2 daemon` 以旧环境启动
  - 处理：`ros2 daemon stop` + `export ROS2CLI_DISABLE_DAEMON=1`

- 现象：同机进程互相发现不到（话题/节点列表为空）
  - 原因：CycloneDDS 配置里把 multicast 关了，但没有 `Peers`
  - 处理：保持 `<AllowMulticast>false</AllowMulticast>`，并配置 `Discovery/Peers` 为 `127.0.0.1:<port>` 的端口范围（需与 `ROS_DOMAIN_ID` 对应）

- 现象：抓包里看到很多 UDP 组播，但端口是 5353/1900 等
  - 结论：多半是 mDNS/SSDP，与 ROS2/DDS 无关
  - 建议：用本文的 DDS 过滤器（239.255/7400-9000）缩小范围

## 7. 兜底手段（不推荐长期使用）

如果你需要“立刻止血”，可临时在物理网卡上丢弃 DDS 发现多播端口范围（会影响跨机 ROS2）：

```bash
sudo iptables -I OUTPUT -o enp0s31f6 -d 239.255.0.0/16 -p udp --dport 7400:7500 -j DROP
```

---

维护建议：将所有启动入口统一 `source experiment/_Sys/initial_config.bash`，并在排查阶段禁用 `ros2 daemon`，可避免“有的进程吃到配置、有的没吃到”导致的误判。
