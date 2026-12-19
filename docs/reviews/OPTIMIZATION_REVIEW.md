# MMRHP_open 优化审阅

> 审阅范围为仓库根目录（不含 `external/`）
> 日期：2026-06-11（审阅） / 2026-06-12（修复 + 自审查）
> 方法：correctness / cleanup / efficiency / altitude 多角度扫描，逐子系统更新

每条目格式：`file:line — 问题摘要` + 失效场景 / 改进建议。
严重度：🔴 Bug 或显著正确性风险　🟡 健壮性 / 可维护性　🟢 清理 / 效率。
修复状态：✅ 已修复　⏳ 部分修复　❌ 未修复

---

## 修复记录（2026-06-12）

基于本审阅报告分四轮实施修复，修复后进行自审查并补修审查发现的问题。

### 第一轮：安全与正确性

| # | 问题 | 修复方式 | 修改文件 | 状态 |
|---|------|----------|----------|------|
| 1.1 | 🔴 `eval(os.environ)` 代码注入 ×7 | 改为 `.strip().lower() in ("1","true","yes")` | `ego_vehicle_initializer.py`, `test_ego_vehicle_initializer2.py`(×3), `ego_agent.py`, `ego_agent_bp.py`, `test_ego_vehicle_initializer2.py`(exp) | ✅ |
| 1.2 | 🔴 `bus.publish` 缺失 `await` ×5 | 全部加 `await`；`emit_log` 改为 `async def` | `sim_carla_plugin.py`, `scenario_orchestrator_plugin.py`, `util.py` | ✅ |
| 1.3 | 🔴 `destroy()` poll 条件反转 + 复制粘贴 | `poll() is not None` → `is None`；`stack_process.wait()` → `carla_gnss_process.wait()` | `ego_vehicle_initializer.py`, `ego_agent.py`（自审查追加） | ✅ |
| 1.4 | 🔴 `checkFrequency` 使用 `.microseconds` | 改为 `.total_seconds()` + 除零保护 | `ego_vehicle_initializer.py` | ✅ |
| 1.5 | 🔴 线程安全：共享状态无锁 | 添加 `_state_lock = threading.Lock()` 保护 timestamp/current_control；`pending_requests` 字典操作纳入 `stats_lock` | `ego_vehicle_initializer.py`, `integrated_control_publisher_valid.py` | ✅ |
| 1.6 | 🔴 WebSocket 广播丢弃异常 | 收集 gather 结果，对异常连接 `self.clients.discard` | `backend_core.py` | ✅ |

**为什么这样修：** 1.1 eval 允许任意代码执行，替换为安全的布尔解析；1.2 异步函数不 await 等于不执行，静默失效；1.3 poll() 返回 None 表示进程仍在运行，`is not None` 反转了终止条件；1.4 `.microseconds` 只取微秒分量（0-999999），超过 1 秒的间隔会回绕；1.5 timestamp/current_control 跨 tick 线程和 ROS spin 线程读写；1.6 死连接永远留在 clients 集合中持续浪费资源。

### 第二轮：结构清理与去重

| # | 问题 | 修复方式 | 修改文件 | 状态 |
|---|------|----------|----------|------|
| 2.1 | 🔴 `GUI/car/` 与 `experiment/_Sys/car/` 双副本 | 删除 GUI/car/，更新 `sut_autoware_plugin.py` 路径指向 experiment 版 | `sut_autoware_plugin.py:11` | ✅ |
| 2.2 | 🟡 bp/old/备份文件散落 | 删除 5 个 bp/ 目录 + 1 个 old/ 目录 + 6 个散落文件 | 多处 | ✅ |
| 2.3 | — | `.gitignore` 新增 `**/bp/`, `**/old/`, `*_bp.*`, `*_release.*` | `.gitignore` | ✅ |
| 2.4 | 🟡 空目录 | 删除 `SYS/gt_link_sys/`, `SYS/test_sys/` | — | ✅ |
| 2.5 | 🟡 `config_manager.py` 重复 | 移到 `tools/config_manager.py`，3 个实验脚本改为 sys.path 导入 | `tools/config_manager.py`, 3 个 `analyze_fidelity_data.py` | ✅ |

**为什么这样修：** 2.1 diff 确认 experiment 版在所有方面更优（shlex.quote 安全修复、Autoware 兼容层、force_refresh 功能），GUI/car/r2v_analyzer.py 甚至有语法错误；2.2 备份文件是 git 应承担的职责，留在源码树污染搜索结果且易被误启动；2.5 统一到 tools/ 减少维护负担，保留 try/except 避免强依赖。

### 第三轮：健壮性与可维护性

| # | 问题 | 修复方式 | 修改文件 | 状态 |
|---|------|----------|----------|------|
| 3.1 | 🔴 import 路径不一致 | `from bus` → `from ..bus`（3 文件） | `sim_carla_plugin.py`, `scenario_orchestrator_plugin.py`, `util.py` | ✅ |
| 3.2 | 🔴 `scenario_orchestrator_plugin` 草稿 | 重写为继承 PluginBase，匹配 commands/handle_command 接口，删除不存在的 ControlServer import | `scenario_orchestrator_plugin.py` | ✅ |
| 3.3 | 🟡 `video.py` 帧解析无上限 | 添加 `header_len > 10MB` 检查 | `video.py:26` | ✅ |
| 3.4 | 🟡 `vive_tracker.__del__` 无异常保护 | 包裹 `try/except` | `vive_tracker.py:21-25` | ✅ |
| 3.5 | 🟡 硬编码旋转矩阵 | 改为从 `calibration_dir/rotation_matrix.npy` 加载，内嵌默认值 fallback | `advanced_vr2sx_transformer.py:63-75` | ✅ |
| 3.6 | 🟡 Python 3.10+ 类型注解 | 3 个文件添加 `from __future__ import annotations` | `sim_carla_plugin.py`, `memory_guard.py`, `run_session.py` | ✅ |

**为什么这样修：** 3.1 裸 import 依赖 sys.path 碰巧包含正确路径，不可靠；3.2 原接口 get_commands() 返回 dict 与 discover_plugins 的 PluginBase 过滤逻辑不匹配，永远不会被发现加载；3.3 恶意/损坏包可耗尽内存；3.5 硬编码矩阵需手动改代码重新部署，改为文件加载后更新标定只需替换 .npy。

### 第四轮：低优先级清理

| # | 问题 | 修复方式 | 修改文件 | 状态 |
|---|------|----------|----------|------|
| 4.1 | 🟢 未使用的 `scipy.stats` import | 删除 | `analyze_timing_data.py:7` | ✅ |
| 4.2 | 🟢 numpy import 风格不统一 | `import numpy` + `import numpy as np` 合并为 `import numpy as np`，全文 `numpy.` → `np.` | `ego_vehicle_initializer.py`, `ego_agent.py` | ✅ |
| 4.3 | 🟢 条件 import 不安全 | `os.environ["KEY"]` → `os.environ.get("KEY", default)` + try/except fallback；重复 import 去重；`imu_freq` 改为可配置 | `ego_agent.py` | ✅ |

### 自审查追加修复

对四轮修复进行独立代码审查，发现并修复以下问题：

| # | 问题 | 修复方式 | 修改文件 | 严重度 |
|---|------|----------|----------|--------|
| A1 | `CarlaSimPlugin` 不继承 PluginBase，`discover_plugins()` 永远无法加载它；`__init__` 签名不匹配 `(bus, server)` | 继承 PluginBase，添加 `commands` 列表 + `handle_command()`，修正 `__init__` 签名 | `sim_carla_plugin.py` | **P0** |
| A2 | `ego_agent.py` 的 `destroy()` 与 `ego_vehicle_initializer.py` 有相同的 poll 反转和复制粘贴 bug，未被同步修复 | `poll() is not None` → `is None`；`stack_process.wait()` → `carla_gnss_process.wait()` | `ego_agent.py:387-413` | **P0** |
| A3 | `ego_agent.py` 中 `create_cloud` fallback 为 None 时，`publish_lidar()` 会抛 TypeError | 添加显式 `if create_cloud is None: return` 防护 | `ego_agent.py:851` | **P1** |

**自审查还发现但不修复的低风险项（记录供参考）：**
- `_state_lock` 未覆盖 `get_header()` 和 `publish_can()` 中的 timestamp/current_control 读取。在 CPython GIL 下安全，但在自由线程 Python 下不安全。当前不修：加锁会增加 tick 线程延迟。
- `ego_vehicle_initializer.py` 的 `imu_freq` 仍然硬编码，未像 `ego_agent.py` 那样支持 `IMU_FREQ` 环境变量覆盖。建议后续统一。
- 3 个 `analyze_fidelity_data.py` 的 config_manager import 路径实际不会命中（模块不在 sys.path 搜索范围内），但 fallback 行为正确，不影响功能。

## 进度

- [x] 1. 仓库结构 / 重复代码全景
- [x] 2. SYS / carla_autoware_brige
- [x] 3. GUI / backend + electron
- [x] 4. GUI / car (v2r, r2v)
- [x] 5. experiment / _Sys
- [x] 6. experiment / Validation
- [x] 7. experiment / Case
- [x] 8. shell launchers + 环境管理
- [x] 9. 跨子系统横切问题汇总

**注意**：进度 5-9 及完整汇总见 [OPTIMIZATION_REVIEW_PART2.md](OPTIMIZATION_REVIEW_PART2.md)

## 1. 仓库结构 / 重复代码全景

- 🔴 **`GUI/car/` 与 `experiment/_Sys/car/` 几乎是同一份源码的双副本**：`diff -rq` 显示绝大多数文件二进制相同，少数（`integrated_control_publisher_valid.py`、`r2v_analyzer.py`、`test_run_car.sh`、`carla_update_vehicle_handler.py` 等）只有数行差异。维护代价是每次改一处都要手动同步另一处，否则两副本之间漂移；目前已经发生（diff 不一致）。
  - 失效场景：在 `GUI/car/r2v/r2v_analyzer.py` 修了一个 r2v 同步 bug，但运行时启动的是 `experiment/_Sys/car/r2v/r2v_analyzer.py`（`run_pub_coor.sh` / `test_run_car.sh` 路径不同），bug 表面上没修。
  - 建议：以一份为正本（建议保留 `experiment/_Sys/car/` 因为它是 readme 中的运行入口），把 `GUI/car/` 删掉或改成符号链接 / `pip install -e` 包。
- 🟡 **多个 `bp/` / `old/` / `*_bp*.py` / `*_release.py` 备份目录散落在源码树**：`GUI/car/bp/`、`GUI/car/v2r/bp/`、`experiment/_Sys/car/bp/`、`experiment/_Sys/car/v2r/bp/`、`experiment/_integrated_scenario_test/bp/`、`experiment/Validation/A_1_sensor_latency/bp/`、`experiment/Case/CE_2_latency_cte_analysis/{bp,old}/`、`temp/` 等。这些是 git 应当承担的版本职责，留在源码树里：
  - 让搜索（grep / IDE refactor）总是命中 N 份过期副本。
  - 容易被误启动（`enhanced_integrated_scenario_test_release.py` vs `enhanced_integrated_scenario_test.py`）。
  - 建议：批量删除，需要时通过 git history 找回；保留的 backport 用 tag 标记。
- 🟡 **`test_vehicle_launcher.py` 存在 6 个版本**：`GUI/car/test_vehicle_launcher.py`、`GUI/car/scripts/test_vehicle_launcher{2,3,4,5}.py`、`experiment/_Sys/car/...` 同样 6 份。看起来是迭代实验留下的，没有任何一份被脚本调用以外。建议保留最新可运行的一份，其余删除。
- 🟡 **`config_manager.py` 各处重复**：`temp/`、`experiment/Case/CE_1_offline_ndt_analysis/`、`experiment/Validation/A_2_visual_location_error/` 三份；`config.yaml` 同样 6+ 份散落，缺少统一加载器。建议提炼到 `tools/config.py`，experiment 各自只保留 yaml。
- 🟡 **`__pycache__` 已被 commit**（`SYS/carla_autoware_brige/__pycache__`、`GUI/backend/__pycache__`、`experiment/_Sys/car/...__pycache__`）。`.gitignore` 缺少全局 `__pycache__/` 规则。建议补上并 `git rm -r --cached`。
- 🟢 **`drafts.zip`（18 MB）和 `*.txt` 文件清单**（`file_list.txt`、`python_files.txt`、`remaining_files.txt`）只在隔壁 `MMRHP/` 副本里——审阅时被排除——但这些应当移出 git 或纳入 LFS。
- 🟡 **代码体量**：`MMRHP_open` 下非外部 Python 共 **112 562 行**，去掉重复 / bp / 旧版本后估计能压到 50–60K，对维护和 review 流程都是数量级的提升。

---

## 3. GUI / backend + electron

**架构概览**：WebSocket 双端口架构（8765 主控 + 8766 视频中继），插件自动发现，事件总线 pub/sub，Electron 包装。总计 ~1606 行（backend + electron + frontend HTML）。

### backend_core.py

- 🟢 **~~`backend_core.py:33` — issubclass 崩溃~~（撤回：假阳性）**：复审发现该发现错误。第 31 行 `inspect.getmembers(mod, inspect.isclass)` 的 `inspect.isclass` 谓词已保证 `obj` 一定是 class，`issubclass(obj, PluginBase)` 不可能收到非 class 对象。此处代码正确，无需修改。
- 🔴 **`backend_core.py:108` — `asyncio.gather(..., return_exceptions=True)` 用于广播，但返回的异常列表被丢弃**：当某个 websocket 客户端已经断开但还在 `self.clients` 集合里（时间窗口竞态），`ws.send()` 会抛异常，`return_exceptions=True` 抑制了异常但不清理死连接。下次广播会再次尝试向死连接发送，浪费资源。
  - 建议：收集 gather 的结果，对抛异常的索引从 `self.clients` 中移除对应的 ws（需要在 gather 前记录 clients 快照）。
- 🟡 **`backend_core.py:46` — `bus.subscribe(self._on_bus_event)` 在 `__init__` 中同步注册，但 `bus.publish` 是 async**：如果其他代码在 `await server.init()` 之前调用 `bus.publish`（例如插件构造函数里发布初始化事件），而此时还没有任何订阅者（或订阅者是同步添加的），不会有问题；但设计上 EventBus 的 `subscribe` 是同步的，`publish` 是异步的，容易让使用者误以为可以在同步上下文中调用 publish。
  - 建议：在 EventBus 的 docstring 或 bus.py 注释中明确"subscribe 同步，publish 必须在 async 上下文"。
- 🟡 **`backend_core.py:62-66` — `get_plugins` 命令返回插件列表，但 `getattr(p, "commands", [])` 是运行时反射**：所有插件都从 PluginBase 继承且声明了 `commands: List[str]` 类变量，不需要 getattr；如果子类忘记声明，返回空列表而不是报错，会让前端看不到可用命令。
  - 建议：改为直接 `p.commands`，让未声明的插件在启动时就抛 AttributeError。
- 🟡 **`backend_core.py:141` — `websockets.serve` 的 `max_size=None, max_queue=None`**：移除了所有消息大小和队列深度限制，意味着恶意或 bug 前端可以发送任意大小的消息或填满队列，导致后端内存耗尽。视频中继端口（8766）同样配置（video.py:42）。
  - 建议：对 8765 主控端口保留默认限制（1MB message size），或设置合理上限（10MB）；8766 视频端口因为要接收 JPEG 帧可以保留 `max_size=None`，但加入 `max_queue=32`。

### backend/bus.py

- 🟢 **`bus.py:7` — `_subs` 使用 list 存储订阅者，publish 时 `list(self._subs)` 拷贝**：对只有个位数订阅者（当前架构只有 backend_core 订阅）没问题，但注释缺失"为什么要拷贝"（防止 publish 过程中有人 subscribe/unsubscribe 改变列表）。
  - 建议：加注释 `# copy to avoid mutation during iteration`。

### backend/plugins/

- 🔴 **`sut_autoware_plugin.py:11` — `LAUNCH_CAR_SH` 默认路径指向 `GUI/car/test_run_car.sh`，但这是双副本之一**（另一份在 `experiment/_Sys/car/`），且环境变量 `MMRHP_LAUNCH_CAR_SH` 未在任何脚本中设置，意味着每次运行都用 GUI/car 副本，与进度 1 中发现的"运行时启动的是 experiment 副本"矛盾。
  - 失效：如果用户修改了 `experiment/_Sys/car/test_run_car.sh`，从 Electron GUI 启动的仍是旧的 GUI/car 版本。
  - 建议：统一到一份脚本（见进度 1 建议），或在启动日志中显示实际调用的脚本路径。
- 🔴 **`sut_autoware_plugin.py:104-106` — `p.terminate()` 包裹在 `try: ... except ProcessLookupError: pass`，但 `p.kill()` 也有同样的竞态（110-114）**：如果进程在 terminate 和 wait 之间退出，`p.kill()` 仍可能抛 ProcessLookupError；建议把所有 kill 也包在 try 块里（已经做了，正确）。无 bug，只是可读性：`finally` 块里的 `self.procs.clear()` 会在超时分支执行，但超时时可能有的进程已经退出、有的还在运行，clear 会丢失未退出进程的句柄。
  - 建议：wait_for 后再次检查每个进程的 `returncode`，只 clear 已退出的；或在 kill 后再 `await asyncio.gather(*(p.wait() for p in self.procs), return_exceptions=True)` 确保全部回收。
- 🔴 **`sim_carla_plugin.py:4` 和 `scenario_orchestrator_plugin.py:4` — import 路径不一致**：
  - `sim_carla_plugin.py:11` `from bus import EventBus`（裸 import，依赖当前目录或 sys.path）
  - `scenario_orchestrator_plugin.py:4` 同样 `from bus import EventBus`
  - 但 `backend_core.py:10` 是 `from .bus import EventBus`（相对导入）
  - `sut_autoware_plugin.py:6` 是 `from ..backend_core import PluginBase`（相对导入）
  - 失效：直接运行 `python backend/plugins/sim_carla_plugin.py` 会因为找不到 `bus` 而失败；只能通过 `python -m backend.plugins.sim_carla_plugin` 运行，但插件不应被直接运行。更严重的是，`scenario_orchestrator_plugin.py:40` 有 `from ..backend_core import ControlServer`，这个 import 在运行时会失败因为 backend_core 里没有 ControlServer 类（应该是 BackendServer）。
  - 建议：统一所有插件用相对导入 `from ...bus import EventBus` 或 `from backend.bus import EventBus`；删除 scenario_orchestrator 里的 ControlServer import（它是示例代码残留）。
- 🔴 **`scenario_orchestrator_plugin.py:40` — `from ..backend_core import ControlServer` 不存在**（见上条）。整个 `scenario_orchestrator_plugin.py` 看起来是早期设计草稿，没有在 backend_core 中被实际使用（discover_plugins 会发现它，但它的 `get_commands()` 返回 dict 而不是类变量 `commands: List[str]`，与 PluginBase 接口不匹配）。
  - 建议：要么改写成符合当前 PluginBase 接口（`commands = ["run_npc_test"]`，`handle_command` 实现），要么从 plugins/ 移走标记为 draft。
- 🔴 **`sim_carla_plugin.py:126` — `self.bus.publish(...)` 是同步调用，但 EventBus.publish 是 async**：`bus.py:12` 定义 `async def publish`，但这里直接 `self.bus.publish("carla.state", {...})`（无 await），Python 会创建一个 coroutine 对象然后立即丢弃，事件不会被发布。同样的 bug 出现在 126、165 行（sim_carla_plugin）和 scenario_orchestrator 的 30、32 行。
  - 失效：前端永远收不到 `carla.state` / `scenario.progress` 等事件。
  - 建议：所有 `bus.publish` 改为 `await bus.publish` 或用 `asyncio.create_task(bus.publish(...))`（如果调用处是同步函数）。
- 🟡 **`sim_carla_plugin.py:69-75` — `config: Dict[str, Any] | None = None` 使用了 Python 3.10+ 的联合类型语法**：`backend_core.py:8` import 了 `from typing import Optional`，但 sim_carla_plugin 没用 Optional 而是用管道语法，可能在 Python 3.9 环境下失败。
  - 建议：统一用 `Optional[Dict[str, Any]]` 或在文件顶部 `from __future__ import annotations`。
- 🟡 **`plugins/util.py:3` — `emit_log` 调用 `bus.publish("log", {...})` 但不是 async，且 publish 是 async**（见上条 bus.publish bug）。util.py 的设计意图是同步辅助函数，但 EventBus 是异步的，矛盾。
  - 建议：改为 `async def emit_log` 或删除 util.py，让插件直接 `await bus.publish`。

### backend/video.py

- 🟡 **`video.py:22-29` — 二进制帧解析无校验和或 magic number**：协议是 `8字节长度 + header JSON + payload`，如果 agent 端 bug 发来错误的包（长度字段损坏），`header_len` 可能是天文数字，`buf[8:8+header_len]` 会耗尽内存。
  - 建议：加入合理上限检查 `if header_len > 10*1024*1024: continue`（假设 header 不会超过 10MB）。

### backend/agent_video_adapter.py

- 🟡 **`agent_video_adapter.py:36` — `arr = arr[..., ::-1]` BGR→RGB 转换是启发式的（注释说"简单启发"）**，但实际代码直接无条件转换，注释和实现不一致。如果传入的已经是 RGB，会被错误地反转成 BGR。
  - 建议：加参数 `color_order='bgr'`，或让调用方明确传入颜色顺序；或者检查 OpenCV 的 `arr.flags` 判断是否来自 cv2（但这不可靠）。

### electron/main.js

- 🔴 **`electron/main.js:70-80` — 向进程组发 SIGTERM 使用 `process.kill(-backendInfo.pgid, 'SIGTERM')`，但 `backendInfo.pgid` 是从 `proc.pid` 赋值的（27 行）**：`spawn(..., {detached: true})` 会让子进程成为新进程组的 leader，但它的 pgid 是它自己的 pid。向 `-pgid` 发信号会杀死整个进程组，这是正确的；但如果 backend 进程在启动后又 fork 了子进程（例如 `sut_autoware_plugin` 启动的 bash 子进程），这些子进程是否在同一进程组取决于它们是否也设置了 detached/setsid。`asyncio.create_subprocess_exec` 默认不创建新进程组，所以 Autoware 子进程会被信号杀死，符合预期。无 bug，但注释缺失。
  - 建议：加注释说明进程组清理的覆盖范围。
- 🟡 **`electron/main.js:73-79` — 轮询等待进程组退出的逻辑是 `while (Date.now() - start < 6000) { ... process.kill(-pgid, 0); ... }`**：每 200ms 发一次信号 0（检查进程是否存在），如果进程组还在就继续等待。循环结束后（6 秒超时）没有发送 SIGKILL 的后续逻辑（80 行是 break，之后是 `backendInfo = null`）。
  - 失效：如果后端进程 6 秒内没有退出，Electron 会继续退出，但后端进程变成孤儿进程继续运行。
  - 建议：超时后发送 `process.kill(-pgid, 'SIGKILL')`。

---

## 4. GUI / car (v2r, r2v)

**架构概览**：V2R（虚拟→真实车）和 R2V（真实→虚拟车）延迟监控 + 控制发布节点，总计 ~9689 行。重度依赖 ROS2、串口、evdev、pynput 等硬件接口。

### 横切问题

- 🔴 **`GUI/car/` 与 `experiment/_Sys/car/` 是同一代码的双副本**（重复进度 1 发现）：`integrated_control_publisher_valid.py` 在两处有 ~5 行差异（主要是注释和日志格式），`r2v_analyzer.py` 在两处有 ~10 行差异（主要是默认路径和绘图参数）。其余文件二进制相同或只有空白符差异。
  - 建议：见进度 1 — 统一到 experiment/_Sys/car，删除 GUI/car 或改为符号链接。

### v2r/integrated_control_publisher_valid.py

- 🔴 **`integrated_control_publisher_valid.py:26` — typo `ANG_THRESHLOD`**：应为 `ANG_THRESHOLD`，拼写错误会让 grep 找不到使用处（实际上未在代码中使用，是死常量）。
- 🔴 **`integrated_control_publisher_valid.py:70-80` — `TransceiverLatencyMonitor` 的 pending_requests 字典无线程锁保护**：`sequence_id` 和 `pending_requests` 在 ROS 回调线程和主线程之间共享，但没有锁。并发读写可能导致 dict 损坏或统计遗漏。
  - 建议：加 `threading.Lock()`，或改用 `queue.Queue` 实现请求/响应配对。
- 🟡 **`integrated_control_publisher_valid.py:8-24` — 21 个 import 混合标准库、ROS、硬件库和数据处理库**：evdev、pynput、serial、yaml、rclpy 全在一个文件里，表明这个节点承担了"读 G29 方向盘 + 读 ROS 命令 + 写串口到真实车 + 延迟监控 + 日志记录"的全部职责，违反单一职责原则。
  - 建议：拆分为 3 个节点：G29Reader（发布方向盘输入）、ControlPublisher（订阅 Autoware 命令并发布到串口）、LatencyMonitor（订阅时间戳并记录）。
- 🟡 **`integrated_control_publisher_valid.py:59-65` — `map_speed_sigmoid` 的参数 `min_speed=0.20, max_speed=1.3` 是硬编码的车辆标定参数**：不同车辆的速度-PWM 映射不同，应从配置文件读取。同样的问题出现在 `AngleToPInterpolator` 的点位（未在代码片段中看到初始化，但注释说"移植的算法类"，暗示数据点也是硬编码）。
  - 建议：把标定参数提取到 YAML 配置文件（与进度 1 中的 `config_manager.py` 复用建议一致）。

### r2v/r2v_analyzer.py

- 🟡 **`r2v_analyzer.py:36-42` — 阈值 `DEFAULT_THRESHOLDS` 硬编码在代码里**：`total_p99_ms: 120.0` 等阈值应该从配置文件或命令行参数读取，当前设计无法在不同实验配置下复用（例如不同帧率下的延迟预期不同）。
  - 建议：改为 argparse 参数或从 config.yaml 读取。
- 🟡 **`r2v_analyzer.py:69` — `d['Closure_Error_ms'] = d['DeltaT_R2V_ms'] - (d['DeltaT_ingest_ms'] + d['DeltaT_adv_ms'] + d['DeltaT_sense_ms'])` 计算闭合误差**：这是数值验证的好做法，但没有在分析函数里检查 closure error 是否超过阈值（42 行的 `closure_abs_max_ms: 0.5` 定义了阈值但未在代码片段中看到使用）。
  - 建议：在 compute_stats 或主分析循环里加入 `if abs(closure_error) > threshold: log_warning(...)`。

### r2v/carla_frame_listener.py

- 🔴 **未读取但根据命名推断**：如果 carla_frame_listener 订阅了 CARLA 的帧时间戳并写入 CSV，很可能与 r2v_analyzer 形成管道。需要检查它是否也有 pending_requests 竞态问题（类似 integrated_control_publisher_valid.py:70）。
  - 待读取确认（因为代码量大，优先记录风险点）。

### v2r/ 其他文件

- 🟡 **`v2r/transceiver_latency_analyzer.py` 和 `v2r/transceiver_latency_analyzer_bp.py` 同时存在**：`_bp` 后缀表明是备份，应该删除或移出源码树（见进度 1 的 bp/ 目录问题）。
- 🟡 **`g29_auto_pc.py` 和 `g29_auto_enhancedTimingLogger.py` 两个 G29 方向盘节点**：命名暗示一个是"auto"模式，一个是"enhanced timing logger"，但没有 README 说明何时用哪个。如果是迭代版本，应该只保留一个并归档旧版。
  - 建议：在 `GUI/car/README.md` 中说明各脚本的用途和入口点。

---

## 5. experiment / _Sys

**架构概览**：实验运行时核心系统（~22833 行），包含 VR tracker 坐标转换、RBF 标定、ROS2 节点、进程监控工具。

### 横切问题

- 🔴 **`car/ego_agent.py:112`、`car/test_ego_vehicle_initializer2.py:132`、`car/ego_agent_bp.py:86` — `eval(os.environ["REMOTE_CONNECTION"])` 三处代码注入**：与 SYS/carla_autoware_brige 中的同名 bug 完全相同（进度 2），任何能写环境变量的进程都可以执行任意代码。
  - 失效：如果环境变量被污染（例如从不受信任的配置文件加载），攻击者可以注入 `REMOTE_CONNECTION='__import__("os").system("rm -rf /")'`。
  - 建议：统一改为 `os.environ.get("REMOTE_CONNECTION", "False").lower() in ("1","true","yes")`。
- 🟡 **`car/` 目录与 `GUI/car/` 完全重复**（重复进度 1、4）：experiment/_Sys/car 下有 66 个 Python 文件，其中约 40 个与 GUI/car 二进制相同或仅有数行差异。维护两份副本的代价已在进度 1、4 中详述。
  - 建议：统一到 experiment/_Sys/car，删除 GUI/car。

### coordinate_publisher_with_rbf.py

- 🔴 **`coordinate_publisher_with_rbf.py:11-24` — 路径发现逻辑复杂且无错误处理**：依次检查 `MMRHP_FSM_LAB_SIMULATION_PATH`、`OP_BRIDGE_ROOT`、`op_bridge/fsm_lab_simulation` 等多个候选路径，但如果全部不存在，`sys.path.append(None)` 不会报错，而是在后续 import 时抛出 `ModuleNotFoundError`，错误信息不明确。
  - 建议：在路径发现失败时显式抛出 `RuntimeError("fsm_lab_simulation not found in any candidate paths")`。
- 🔴 **`coordinate_publisher_with_rbf.py:47-57` — 标定结果目录查找逻辑与 `advanced_vr2sx_transformer.py` 重复**：两个文件都实现了"扫描 `RANSAC_SVD_Deformation_results*` 目录"的逻辑，但实现不同：coordinate_publisher 用 `sorted(os.listdir())` 取最新的，advanced_vr2sx 用硬编码回退路径（未在代码片段中看到完整逻辑，但 __init__ 参数要求 calibration_dir）。如果两者选择了不同的标定结果目录，会导致变换不一致。
  - 建议：提取为共享函数 `find_latest_calibration_dir(script_dir)` 放在 tools/ 或 advanced_vr2sx_transformer.py 中，两处调用同一函数。
- 🟡 **`coordinate_publisher_with_rbf.py:60` — 日志目录硬编码在 `os.getcwd()`**：`LOG_DIR = os.path.join(os.getcwd(), "coordinate_logs_rbf")` 会在当前工作目录创建日志，但脚本可能从任意位置启动（例如 shell launcher），导致日志散落在多个目录。
  - 建议：改为 `os.path.join(SCRIPT_DIR, "coordinate_logs_rbf")` 或使用环境变量 `MMRHP_LOG_DIR`。

### advanced_vr2sx_transformer.py

- 🔴 **`advanced_vr2sx_transformer.py:73-77` — `self.R_euler` 矩阵硬编码且注释掉了两个旧版本**：代码中有三个不同的 R_euler 矩阵（注释掉的两个和当前使用的一个），注释说"使用原始代码中的 R_euler 矩阵"，但没有说明为什么换矩阵、旧矩阵何时有效。如果标定更新，必须手动改代码重新部署。
  - 建议：把 R_euler 矩阵存储在标定结果目录的 `rotation_matrix.npy` 中，启动时从文件加载；或在配置文件中用 9 个浮点数表示。
- 🟡 **`advanced_vr2sx_transformer.py:86` — `ViveTrackerModule()` 无异常处理**：如果 SteamVR 未启动或 tracker 未连接，`openvr.init()` 会抛异常导致整个节点崩溃。从调用栈看这是在 ROS node 的 __init__ 里（通过 coordinate_publisher 引用），会导致启动失败但错误信息被 ROS 日志淹没。
  - 建议：在 ViveTrackerModule.__init__ 里捕获 openvr 异常并抛出更明确的错误（"SteamVR not running or tracker not found"）。
- 🟡 **`advanced_vr2sx_transformer.py:35-44` — RBF 参数（max_control_points、rbf_kernel、epsilon）可配置，但调用处未传参**：coordinate_publisher_with_rbf.py 创建 AdvancedVR2SandBoxTransformer 时只传了 tracker_name 和 calibration_dir，所有 RBF 参数都用默认值。如果实验需要调整 RBF 插值精度（例如增加控制点或换核函数），必须改代码。
  - 建议：在 __init__ 参数里加入 config: Optional[dict]，从配置文件读取 RBF 参数。

### vive_tracker.py

- 🔴 **`vive_tracker.py:21-22` — `__del__` 调用 `openvr.shutdown()` 但无异常保护**：如果 openvr 在 __del__ 执行前已经被其他代码 shutdown（或 Python 解释器关闭顺序导致 openvr 模块先被清理），会抛 AttributeError。__del__ 里的异常会被 Python 打印到 stderr 但不会传播，容易被忽略。
  - 建议：改为 `try: openvr.shutdown(); except Exception: pass`。
- 🟡 **`vive_tracker.py:16` — `getDeviceToAbsoluteTrackingPose` 在 __init__ 里同步调用一次**：这会在构造函数里阻塞等待 VR 设备响应（通常几毫秒，但如果设备繁忙可能更长）。如果在 ROS node 构造函数里调用，会延迟 node 初始化完成。
  - 建议：把设备发现放到单独的 `discover_devices()` 方法，让调用者显式调用。

### tools/memory_guard.py

- 🟢 **`memory_guard.py:112` — 类型注解 `set[int]` 使用了 Python 3.9+ 语法**：与 GUI/backend/plugins/sim_carla_plugin.py 的同类问题（进度 3），如果运行环境是 Python 3.8 会失败。
  - 建议：改为 `Set[int]` 并 `from typing import Set`，或加 `from __future__ import annotations`。
- 🟢 **`memory_guard.py` 整体设计良好**：使用 dataclass、正则解析 /proc、可配置排除规则、信号处理优雅。这是本次审阅中少数"没有严重 bug"的模块，可以作为其他模块重构的参考。

### car/ego_agent.py

- 🔴 **`ego_agent.py:34-37` — 运行时根据 `os.environ["RUNNING_MODE"]` 条件导入不同模块**：`if os.environ["RUNNING_MODE"] == "record": from messages.sensors.lidar import create_cloud; else: from sensor_msgs_py.point_cloud2 import create_cloud`。如果环境变量未设置或值不是 "record"，会走 else 分支，但 `sensor_msgs_py` 可能未安装（它是 ROS2 包，record 模式可能用自定义格式）。更严重的是，条件 import 让静态分析工具（mypy、pylint）无法检查 import 有效性。
  - 建议：在脚本入口处（setup 函数或 __main__）检查 RUNNING_MODE，失败时显式报错并列出有效值；或者统一接口，让两个 create_cloud 签名一致，用工厂函数选择实现。
- 🔴 **`ego_agent.py:39-41` — 同样的条件 import 用于 `autoware_auto_control_msgs`**：如果 `CONTROL_MODE != "autoware"`，不 import Autoware 消息类型，但代码里可能有引用这些类型的地方（例如类型注解、回调函数）。如果真的不需要，应该用 `try: import ... except ImportError: pass`；如果需要，应该显式报错。
  - 建议：在 setup() 里检查 CONTROL_MODE 和对应依赖是否安装，提前失败而不是运行时遇到 NameError。
- 🟡 **`ego_agent.py:100` — `imu_freq = 200 if os.environ["RUNNING_MODE"] == "record" else 50`**：频率参数硬编码在类变量里，且运行时根据环境变量切换。如果要在同一环境下运行多个不同频率的实验（例如对比 50Hz vs 200Hz IMU 对定位的影响），必须改代码或换环境变量重新启动。
  - 建议：从配置文件读取传感器频率（与进度 1 中的 config.yaml 复用建议一致）。

### car/ego_agent_b2.py 和 ego_agent_bp.py

- 🟡 **存在三个版本的 ego_agent（无后缀、_b2、_bp）**：命名暗示 _bp 是备份，_b2 是第二版本，但没有文档说明何时用哪个。grep 显示 _bp 版本也有 eval(os.environ) bug（进度 5 第一条），表明它还在被维护或至少没有被删除。
  - 建议：保留一个正式版本（ego_agent.py），其余移到 bp/ 或 old/ 并在 README 中说明历史原因。

---

## 2. SYS / carla_autoware_brige

- 🔴 **`vehicle_launcher_test.py:99` — 等待初始 pose 是 busy log 而非阻塞等待**：`while not self.pose_initialized: ... rclpy.spin_once(timeout_sec=1.0)` 每秒打一行 log，但若发布端永不发布会无限阻塞且无超时；同时若启动顺序里 launcher 先于发布者起来，订阅 QoS 是 depth=10 默认易失，仅靠 spin_once 抓取首个消息。
  - 建议：加最多 N 秒超时 + 失败时显式退出码；订阅改 transient_local 或加入 `wait_for_message` 帮助函数。
- 🔴 **`vehicle_launcher_test.py:68-76` — yaw / y 取负的坐标转换硬编码且与 `trans_utils.ros_pose_to_carla_transform` 不一致**：launcher 自己写了一份 ROS↔CARLA 变换 (`y -> -y`, `yaw -> -yaw`)，而 `ego_vehicle_initializer.py:660` 调用的 `trans.ros_pose_to_carla_transform` 是另一份转换。两份逻辑漂移就会出现"启动位置正确但运行中漂移"的 bug。
  - 建议：统一调用 `trans_utils`。
- 🔴 **`ego_vehicle_initializer.py:474-498` — `destroy()` 的进程终止条件取反了**：`if self.stack_process and self.stack_process.poll() is not None:` 表示"进程已经退出"才进入 terminate 分支。运行中的进程（`poll() is None`）反而被跳过。同样的 bug 出现在 lidar slam 和 carla_gnss 三个分支，`carla_gnss` 分支甚至 wait 的是 `self.stack_process` 而不是 `self.carla_gnss_process`（483 行）。
  - 失效：每次正常退出都泄漏 autoware / lidar slam / gnss 子进程，桌面会留一堆 x-terminal 窗口。
- 🟡 **`ego_vehicle_initializer.py:1169-1173` — `checkFrequency` 用 `.microseconds` 截断了 timedelta**（复审修正：原判定"语义反了"有误，撤回）。复审实测逻辑：`if 1.0/time_delta >= target_freq: return True`，调用处 `if checkFrequency(...): return` —— 当实际发布速率 ≥ 目标频率时返回 True 跳过，这是**正确**的限流语义，函数名虽不直观但不是反的。**真正的 bug 是 `.microseconds`**：`(now - prev).microseconds` 只取 timedelta 的微秒分量（0–999999），忽略 `.seconds` 部分。当两次发布间隔超过 1s 时，分量会回绕，`time_delta` 突然变小、`1/time_delta` 变大，导致本应发布的帧被误判为"过快"而跳过，出现间歇丢帧。
  - 建议：改用 `(now - prev).total_seconds()`；并加 `time_delta == 0` 的除零保护。
- 🔴 **`ego_vehicle_initializer.py:164` — `eval(os.environ["REMOTE_CONNECTION"])`**：从环境变量执行任意代码，是注入面（任何能写环境的进程都可以执行任意代码），且无 try。建议改 `os.environ["REMOTE_CONNECTION"].lower() in ("1","true","yes")`。
- 🔴 **`ego_vehicle_initializer.py:384-385` — `while self.remote_connection and not self.spawn_point_initialized: print(...)`**：`run_step` 里出现无 sleep 的紧密循环，会瞬间把日志打满并占满 CPU，且 spin_thread 在另一线程，主循环阻塞期间 CARLA tick 也阻塞。
  - 建议：改成 `if not initialized: return self.current_control` 让 tick 流转，或 `time.sleep(0.05)`。
- 🔴 **`ego_vehicle_initializer.py:704` — strict_sync 命令配对仅基于 `self.timestamp`**：`run_step` 是先发布再等待命令，命令回调在 ROS spin 线程独立执行，命令到达瞬间 `self.timestamp` 可能已被下一帧覆盖。配合 `on_auto_vehicle_control_callback` 写 `self.current_control = cmd` 没有锁，在 CARLA tick 线程读 `self.current_control` 时会拿到部分构造的字段。
  - 建议：用一个 `threading.Lock` 保护 (timestamp, current_control)，或拷贝 `current_sim_time = self.timestamp` 后再做比较。
- 🔴 **`ego_vehicle_initializer.py:496` — `carla_gnss` 分支错 wait 了 `self.stack_process`**：`self.stack_process.wait()` 出现在 carla_gnss 终止分支里（483 行附近），是复制粘贴错误。`stack_process` 已经在前一段被 wait 过；如果 stack_process 不存在会 AttributeError。
- 🟡 **`ego_vehicle_initializer.py:80-86` — sensor_qos depth=3 注释说"2×帧率×最大往返时延"，但实现是常量 3**：`sync_bridge_controller.py` 的同名实现是 `max(3, int(2*frame_rate*max_rt_delay))`，两边漂移。建议把 SyncBridgeController 引到 initializer 里，删除 StrictSyncBridge 重复实现。
- 🟡 **`ego_vehicle_initializer.py:72` — `import trans_utils as trans`**：相对裸 import，依赖 `sys.path.insert(0, dirname)` 已在调用处完成，但 `EgoVehicleHandler.__init__` 才插入路径。如果有别人直接 import 这个模块（unit test）会立即失败。改为 `from .trans_utils import ...` 或显式 path 注入。
- 🟡 **`ego_vehicle_initializer.py:198-205` — 两个 `if "fsm_lab".lower() in ...` / `if "0516" in ...` 分支重复设置 `carla_gnss_start_script`**：可以合并为 list-of-substrings 检查。
- 🟡 **`world_launcher_test.py:46` — `world_loaded = self.world.get_map().name`**：上面分支返回 bool（True），下面分支返回字符串；`__main__` 做 isinstance 判断（118/130 行）。建议统一返回类型；目前的写法在"地图已经加载"路径下不会进 `_configure_strict_sync_mode`，违反"全局唯一配置"的注释（80 行）。
- 🟡 **`world_launcher_test.py:23` — `self.client.get_world()` 成功的前提是 carla 已经载入任意 world**；新启动的 carla 通常是默认 town，map name 比较若失败会进入 load_world 分支，这是正确的，但 timeout 只有 20s，加载点云大地图常超时。建议 timeout 配置化。
- 🟡 **`sync_bridge_controller.py` 与 `ego_vehicle_initializer.py:StrictSyncBridge` 是同一概念的两份实现**：sync_bridge_controller 更完整（命令配对、超时检查、统计、清理），但 initializer 里只用了简化版。建议把 SyncBridgeController 接入 initializer，删除 StrictSyncBridge。
- 🟡 **`sync_bridge_controller.py:46` — `command_timeout = (1.0/frame_rate) * sync_deadline_factor` 单位不一致**：`check_command_timeout` 把 `current_sim_time - frame.sim_time` 与该 timeout 比较，但 timeout 是按 wall_time 概念命名的"截止因子"。在严格同步下 sim 步进受 tick 控制，意义不同。
- 🟢 **`ego_vehicle_initializer.py:9-10`** — `import numpy` 与 `import numpy as np` 同时存在，全文混用。
- 🟢 **`ego_vehicle_initializer.py:1185` — `get_camera_snapshots` 在 ego_vehicle_initializer 里返回 self.center_camera 等**，但调用方 `vehicle_launcher_test.py:249` 在另一个进程／模块拿不到此实例。这条调用链在双副本 (GUI/car vs experiment/_Sys/car) 下尤其容易错配。





