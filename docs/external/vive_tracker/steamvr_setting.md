# SteamVR 与 Tracker 采点

以下是原实验机的无头显设置，另存有[早期操作记录（PDF）](../../experiment/steamvr_setting.pdf)。

## 识别追踪器

原实验机在 Steam 安装目录的 `steamapps/common/SteamVR/resources/settings/` 下使用 `default.vrsettings`。核对本机版本和原始配置后再调整设置。

![SteamVR 目录](img/img-2025-02-12-16-59-45.png)
![设置文件](img/img-2025-02-12-17-03-38.png)

原实验机的相关字段如下。

```json
{
  "requireHmd": false,
  "forcedDriver": null,
  "activateMultipleDrivers": true
}
```

![无头显配置片段](img/img-2025-02-12-17-00-49.png)

## 检查位置和姿态

启动 SteamVR，确认可识别 `tracker_1`。从仓库根目录运行[采点脚本](../../../external/vive_tracker/scripts/test_mutil_pose.py)。

```bash
cd external/vive_tracker/scripts
python3 test_mutil_pose.py
```

按 `r` 记录一次位姿，按 Esc 退出并写入当前目录的 `tracker_log.txt`。脚本会覆盖同名文件，需提前保存上次记录。采点后按[坐标变换说明](tracker_transform.md)核对坐标轴和航向。
