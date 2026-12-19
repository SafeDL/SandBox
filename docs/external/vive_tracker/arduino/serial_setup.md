# Arduino 串口检查

旧版 Tracker 与 Autoware 通信工具都使用 USB 串口。接入当前 CAMEL V2 时，先按[实验前检查表](../../../DEPLOYMENT_CHECKLIST.md)核对设备、串口覆盖值和中立控制设置。

## 识别设备

以下命令仅读取设备信息。将 `/dev/ttyUSB0` 换成实际串口。

```bash
ls "/lib/modules/$(uname -r)/kernel/drivers/usb/serial"
ls -l /dev/ttyUSB0
id -nG
test -r /dev/ttyUSB0 && test -w /dev/ttyUSB0 && echo "当前用户可读写串口"
```

![实验机的 USB 串口驱动目录](img/2024-09-13-12-48-36.png)

## 常见现象

- 没有设备节点时，核实数据线、设备编号和 CH34x 驱动是否已加载。
- 节点出现后又消失时，检查内核日志中是否有 `ch341` 与 `brltty` 争用同一 USB 接口的记录。
- 节点存在但无读写权限时，对照设备所属组与当前用户组，按本机的设备权限设置处理。
