# MMRHP 全局部署与运行环境配置

本指南以 Ubuntu 22.04、Bash 和单机 ROS 2 为部署条件，按依赖关系说明从源码获取到启动预检的全过程。首次安装依次完成第 1 至 5 节。已有工作区可直接核对版本、路径和第 6 节的检查结果。所有命令均从沙盘仓库根目录执行，克隆步骤除外。括号中的命令在子进程内切换目录。

| 实验任务 | 共用软件之外的条件 | 操作与验收 |
| --- | --- | --- |
| Town10HD 纯软件仿真 | CARLA 自带关卡、仓库中的 Town10HD 地图、Autoware 仿真接口 | [纯软件仿真操作手册](simulation.md) |
| FSM Lab 固定位姿检查 | 自定义 Unreal 关卡、同名地图、沙盘车辆代理与初始化桥 | [沙盘手册第 2、4 节](hardware-in-the-loop.md) |
| FSM Lab 实体模型车实验 | 在沙盘环境上增加定位设备、场地标定、CAMEL V2 固件和实体模型车 | [实体模型车接入与硬件在环实验](hardware-in-the-loop.md) |

## 1. 主机、源码与地图

### 1.1 确定参考版本

[Town10HD 版本清单](../external/autoware_carla/manifest/autoware.lock)记录了 ROS 2 Humble、CARLA 0.9.16、CPython 3.10 和 Autoware 提交 `e0baba82457bee4a7f08b12a93a7477670bb3e49`。本指南采用配套的 Unreal Engine 4.26 编辑器。FSM Lab 使用独立的[沙盘启动配置](../external/op_agent/autoware_carla_launch/carla_simulator_fsm_lab.launch.xml)，仓库未提供独立的版本清单。共用工作区时，应逐项核对第 6 节的消息接口。

根据 [CARLA 0.9.16 的 Linux 构建说明](https://carla.readthedocs.io/en/0.9.16/build_linux/)，引擎和仿真器构建需预留约 130 GB 磁盘空间，建议显存至少 6 GB。Autoware 构建、模型权重、地图和录制数据还需额外空间。主机应能运行 Vulkan 和图形桌面。两套实验默认使用本机 TCP 端口 2000、2001，应分别运行。

在未激活 Conda 的系统终端安装基础工具。检查显卡驱动、可用空间和系统 Python。若终端自动进入 Conda 基础环境，先执行 `conda deactivate`。

```bash
sudo apt-get update
sudo apt-get install build-essential cmake g++-12 ninja-build autoconf \
  libvulkan1 libpng-dev libjpeg-dev libtiff5-dev python3 python3-dev \
  python3-pip python3-venv git git-lfs wget curl unzip rsync ripgrep tmux
/usr/bin/python3 --version
df -h "$HOME"
```

### 1.2 获取仓库与点云

首次下载时执行以下命令。已有本地仓库时，从仓库根目录执行最后三行即可。

```bash
git lfs install
git clone https://github.com/SafeDL/SandBox.git
cd SandBox
git lfs pull
git lfs ls-files -s
git lfs fsck
```

当前版本含四个点云对象，分别为两套实验地图和两个激光雷达配准样例。`git lfs ls-files -s` 中完整对象显示星号。若仍显示短横线，应先核对 Git LFS 下载情况。以下命令检验 Town10HD 地图的三个文件，并在不启动 ROS 节点的条件下显示 FSM Lab 地图路径。

```bash
(cd external/autoware_carla/maps/Town10HD && sha256sum -c checksums.sha256)
MMRHP_DRY_RUN=1 FREE_MAP_NAME=fsm_lab_sandbox_right_hand_driving_scene \
  ./external/op_agent/start_ros2.sh pygame_adtruck fsm_lab_sandbox_right_hand_driving_scene
```

三项摘要均应通过。沙盘检查应指向 [fsm_lab_maps](../external/op_agent/autoware-contents/maps/fsm_lab_maps/) 或其对应的地图子目录，无地图缺失警告。仅有 Lanelet2 路网、点云和投影信息还不能在 CARLA 中生成沙盘关卡。

## 2. 本机配置与环境隔离

首次部署时复制[路径模板](../environment.example)。`cp -n` 保留已有配置。

```bash
cp -n environment.example environment.local
```

以下为 `environment.local` 中的路径设置。按实际安装位置编辑同名变量，每个变量只保留一个生效值。第 5 节将补充 Python 路径。仓库内各模块的位置由启动器自动推导。

```bash
export UE4_ROOT="$HOME/UnrealEngine/UnrealEngine_4.26"
export CARLA_ROOT="$HOME/Carla/carla"
export CARLA_EDITOR="$UE4_ROOT/Engine/Binaries/Linux/UE4Editor"
export AUTOWARE_ROOT="$HOME/autoware"
```

| 环境 | 使用阶段 | 检查要点 |
| --- | --- | --- |
| 系统 Python 3.10 | 安装 ROS 2、编译 Autoware 与 ROS 插件 | 新终端中 `command -v python3` 应指向系统解释器，避免继承其他工作区 |
| 临时 Python 虚拟环境 | 编译 CARLA 客户端 | 使用系统 Python 创建，编译后仅将生成的安装包交给运行环境 |
| Conda 环境 `mmrhp` | 沙盘车辆代理、测量、数据采集与分析 | 与 ROS 2 的 Python 扩展保持相同的 3.10 二进制接口 |
| `environment.local` | 记录当前主机的依赖路径 | Town10HD 脚本自动加载。FSM Lab 的每个新终端均需手动加载 |

本机配置由 Bash 执行，仅使用已核对的内容。该文件、现场标定、串口配置和原始数据不提交到 Git。

## 3. 编译并配置 CARLA

### 3.1 Unreal Engine 4.26

先按 [CARLA 构建说明](https://carla.readthedocs.io/en/0.9.16/build_linux/)将 GitHub 账户与 Epic Games 关联，确认可读取 CARLA 使用的 Unreal Engine 分支。访问沙盘仓库的权限与引擎源码权限相互独立。以下安装命令使用尚未创建的目标目录。已有安装时跳过克隆和编译，直接检查路径与版本。

```bash
source environment.local
(
  set -e
  mkdir -p "$(dirname "$UE4_ROOT")"
  git clone --depth 1 --branch carla https://github.com/CarlaUnreal/UnrealEngine.git "$UE4_ROOT"
  cd "$UE4_ROOT"
  ./Setup.sh
  ./GenerateProjectFiles.sh
  make
  test -x "$CARLA_EDITOR"
  git rev-parse HEAD
)
```

### 3.2 仿真工程、资源与 Python 接口

使用 [CARLA 0.9.16 的构建目标](https://github.com/carla-simulator/carla/blob/0.9.16/Util/BuildTools/Linux.mk)单独生成编辑器工程与 Python 安装包。下列命令不会启动仿真。构建期间需联网下载场景资源和编译依赖。

```bash
source environment.local
(
  set -e
  mkdir -p "$(dirname "$CARLA_ROOT")"
  git clone --branch 0.9.16 --depth 1 https://github.com/carla-simulator/carla.git "$CARLA_ROOT"
  cd "$CARLA_ROOT"
  ./Update.sh
  /usr/bin/python3 -m venv "$HOME/.venvs/carla-build-0916"
  source "$HOME/.venvs/carla-build-0916/bin/activate"
  python -m pip install -r PythonAPI/carla/requirements.txt
  python3 -c 'import sys; assert sys.version_info[:2] == (3, 10)'
  make PythonAPI.wheel
  make CarlaUE4Editor
  test -f Unreal/CarlaUE4/CarlaUE4.uproject
  ls PythonAPI/carla/dist/carla-0.9.16-cp310-*.whl
)
```

若资源下载失败，先核对该提交的 `Util/ContentVersions.txt` 及 [Update.sh](https://github.com/carla-simulator/carla/blob/0.9.16/Update.sh) 指定的资源版本。Town10HD 启动器需要可执行的编辑器和完整的 `.uproject` 工程。安装 Python 客户端只能提供连接接口。

**FSM Lab 另需场地资源。** 将与实验地图对应的 `fsm_lab_sandbox_right_hand_driving_scene` 关卡及其引用资源部署至该 CARLA 工程。完整关卡未随仓库分发。使用[沙盘操作手册](hardware-in-the-loop.md)中的关卡查询命令，确认服务端能列出目标场景后再启动主车。

## 4. 安装 ROS 2 Humble 与 Autoware

### 4.1 固定源码版本并安装开发依赖

在未激活 Conda、未加载其他 ROS 工作区的终端中执行。以下命令只用于新工作区。若已有 Autoware 安装，先用 `git -C "$AUTOWARE_ROOT" rev-parse HEAD` 核对提交，保留已有修改。需要复现实验时，可在新目录安装指定版本并修改本机配置。

```bash
source environment.local
(
  set -e
  lock=external/autoware_carla/manifest/autoware.lock
  revision=$(sed -n 's/^commit=//p' "$lock")
  test -n "$revision"
  git clone https://github.com/autowarefoundation/autoware.git "$AUTOWARE_ROOT"
  cd "$AUTOWARE_ROOT"
  git checkout --detach "$revision"
  ./setup-dev-env.sh --ros-distro humble --download-artifacts --data-dir "$HOME/autoware_data"
)
```

[该提交的安装脚本](https://github.com/autowarefoundation/autoware/blob/e0baba82457bee4a7f08b12a93a7477670bb3e49/setup-dev-env.sh)默认使用 Universe 开发环境，安装系统软件并下载运行所需的模型等资源。按主机情况确认管理员权限、显卡驱动、CUDA 和 TensorRT 选项。已由系统管理员维护驱动的主机可在脚本参数末尾加 `--no-cuda-drivers`。沙盘启动文件默认从 `$HOME/autoware_data` 加载运行资源。记录安装结果，如驱动安装要求重新启动，应先重启再继续。

### 4.2 导入子仓库并构建

另开系统终端，检查 `/opt/ros/humble/setup.bash`、`vcs`、`rosdep` 和 `colcon` 均已就绪。若尚未初始化 rosdep，在首次执行 `rosdep update` 前运行一次 `sudo rosdep init`。已初始化的主机跳过此操作。

```bash
source environment.local
(
  set -e
  source /opt/ros/humble/setup.bash
  sudo apt-get install ros-humble-rmw-cyclonedds-cpp ros-humble-cv-bridge \
    ros-humble-sensor-msgs-py ros-humble-rviz2
  cd "$AUTOWARE_ROOT"
  mkdir -p src
  vcs import src < repositories/autoware.repos
  rosdep update
  rosdep install --from-paths src --ignore-src --rosdistro humble -y
  colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
  test -f install/setup.bash
  test -f install/local_setup.bash
  vcs export --exact src > autoware-resolved.repos
)
```

[该版本的子仓库清单](https://github.com/autowarefoundation/autoware/blob/e0baba82457bee4a7f08b12a93a7477670bb3e49/repositories/autoware.repos)指定了 Autoware Universe 0.50.2 和启动包 0.50.0，分别提供 [CARLA 接口](https://github.com/autowarefoundation/autoware_universe/tree/0.50.2/simulator/autoware_carla_interface)和[传感器配置](https://github.com/autowarefoundation/autoware_launch/tree/0.50.0/sensor_kit/carla_sensor_kit_launch)。建议保存导出的子仓库提交清单。上游接口文档中的 CARLA 示例为 0.9.15，复现本仓库的 Town10HD 实验时服务端和客户端均使用 0.9.16。

编译内存不足时可在 `colcon build` 后加入 `--executor sequential`，并在构建前设置 `export CMAKE_BUILD_PARALLEL_LEVEL=2`。保留默认的分包安装布局，Town10HD 预检会核对 `autoware_launch` 的安装前缀。

### 4.3 核对工作区

```bash
source environment.local
(
  set -e
  source /opt/ros/humble/setup.bash
  source "$AUTOWARE_ROOT/install/local_setup.bash"
  for pkg in autoware_launch autoware_carla_interface autoware_raw_vehicle_cmd_converter \
    carla_sensor_kit_description carla_sensor_kit_launch rmw_cyclonedds_cpp
  do
    ros2 pkg prefix "$pkg"
  done
  test -d "$HOME/autoware_data"
)
```

应能找到全部六个包，其中 `autoware_launch` 应解析到指定工作区的 `install/` 子目录。若出现其他工作区路径，在新终端重新加载 ROS 2 基础环境及当前工作区的 `local_setup.bash`。

### 4.4 按需编译沙盘扩展插件

默认 [FSM Lab 启动器](../experiment/_Sys/car/test_run_car.sh)使用独立的 Python 点云桥。只有使用额外的 GNSS、激光雷达同步定位与建图等组件时，才需构建[扩展插件工作区](../external/op_ros_plugins/)或设置 `OP_ROS_PLUGINS_ROOT` 指向已有安装。避免同时运行两个向同一话题发布数据的点云桥。

```bash
(
  set -e
  source /opt/ros/humble/setup.bash
  cd external/op_ros_plugins
  rosdep install --from-paths src --ignore-src -r -y
  colcon build --symlink-install
  test -f install/setup.bash
)
```

## 5. 创建 Conda 运行环境

### 5.1 配置 Python 依赖

若尚无 Conda，按 [Conda 的 Linux 安装说明](https://docs.conda.io/projects/conda/en/stable/user-guide/install/linux.html)完成安装与 Bash 初始化，重新打开终端并返回仓库根目录。使用[环境清单](../environment_mmrhp.yml)创建 Python 3.10 环境。已有 `mmrhp` 环境时，先核对依赖，跳过创建步骤。

```bash
conda env create -f environment_mmrhp.yml
conda activate mmrhp
source environment.local
python --version
(
  set -e
  shopt -s nullglob
  wheels=("$CARLA_ROOT"/PythonAPI/carla/dist/carla-0.9.16-cp310-*.whl)
  if (( ${#wheels[@]} != 1 )); then
    echo "请确认目录中只有一个匹配本机架构的 CARLA 0.9.16 安装包" >&2
    exit 1
  fi
  python -m pip install "${wheels[0]}"
)
python -m pip install pytest
python -m pip check
```

环境清单包含数值计算、图像处理、场景执行、串口和定位设备接口。ROS 消息与 `rclpy` 来自系统及 Autoware 工作区。[备用 pip 清单](../tools/requirements/)供单独维护 Python 环境时参考。仅在运行特定标定或监测脚本时补充 Open3D、NVML 等可选依赖。

### 5.2 将解释器与客户端路径写入本机配置

在已激活 `mmrhp` 的终端运行下列命令，核对版本并生成两行配置。将输出的两行 `export` 复制到 `environment.local`，替换同名设置。这样新终端即使没有激活 Conda，也能解析已安装的客户端。

```bash
python - <<'PY'
import shlex
import sys
from importlib.metadata import version
from pathlib import Path
import carla

assert sys.version_info[:2] == (3, 10)
assert version("carla") == "0.9.16" and hasattr(carla, "Client")
root = Path(carla.__file__).resolve().parent.parent
assert (root / "carla").is_dir()
print("export MMRHP_PYTHON=" + shlex.quote(sys.executable))
print("export MMRHP_CARLA_PYTHON_PATH=" + shlex.quote(str(root)))
PY
```

`MMRHP_PYTHON` 指向可执行文件。`MMRHP_CARLA_PYTHON_PATH` 指向直接包含 `carla/` 的父目录，通常为 `site-packages`。不要将压缩安装包或 `carla/` 子目录本身填入该变量。

```bash
source environment.local
(
  set -e
  source /opt/ros/humble/setup.bash
  source "$AUTOWARE_ROOT/install/local_setup.bash"
  "$MMRHP_PYTHON" -c 'from carla import Client; import rclpy, cv_bridge, sensor_msgs_py'
)
```

若 `rclpy` 或 `cv_bridge` 无法导入，先检查解释器是否为 Python 3.10，再核对 ROS 工作区加载顺序、NumPy 版本与动态库路径。避免将其他 Python 环境的搜索路径永久追加到 Shell 启动文件。

## 6. 分模式预检与实验入口

### 6.1 Town10HD 纯软件仿真

在新的系统终端中执行以下检查。脚本自行加载本机配置与 ROS 工作区。

```bash
./external/autoware_carla/scripts/validate-stack.sh
```

通过后按[纯软件仿真操作手册](simulation.md)依次启动 CARLA 与 Autoware，在第三个终端观测 ROS 2 消息。默认 ROS 域为 0。预检仅核对路径、软件包、地图文件与 Python 客户端，动态验收还需观测定位、轨迹与车辆运动。

### 6.2 FSM Lab 沙盘与实体模型车

在新的沙盘终端中执行以下检查。域编号默认为 46，默认通信范围限于本机。

```bash
conda activate mmrhp
source environment.local
MMRHP_VALIDATE_ONLY=1 ./experiment/_Sys/car/test_run_car.sh
source experiment/_Sys/initial_config.bash
"$MMRHP_PYTHON" -c 'from carla import Client; import rclpy, leaderboard, srunner, transforms3d, setproctitle'
"$MMRHP_PYTHON" -c 'from autoware_localization_msgs.srv import InitializeLocalization'
```

[初始化桥](../experiment/_Sys/tools/initialpose_bridge.py)依赖 `InitializeLocalization`。主车代理兼容新旧控制消息，但[场景主控](../experiment/_integrated_scenario_test/scripts/enhanced_integrated_scenario_test.py)和部分[轨迹记录器](../experiment/Validation/C_path_trajectory_gt/ptgt_topic_logger_yaml.py)仍导入旧版接口。使用场景菜单或采集工具前，在同一终端分别检查以下导入。

```bash
"$MMRHP_PYTHON" -c 'from autoware_auto_vehicle_msgs.msg import Engage'
"$MMRHP_PYTHON" -c 'from autoware_auto_planning_msgs.msg import Path, Trajectory'
```

若导入失败，应为相应脚本配置兼容的消息工作区，或完成接口适配后再运行。即使导入成功，也要在 ROS 图中用 `ros2 topic info -v` 确认实际发布者和订阅者的消息类型一致。存在同名话题不足以说明两端可通信。

实车接入前可在**未连接实体控制节点**的环境中运行协议与映射测试。依赖 ROS 的测试会使用伪串口，跳过的用例需单独记录。

```bash
(cd experiment/_Sys/car/v2r/pc && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$MMRHP_PYTHON" -m pytest -q -rs test/)
```

通过所需检查后，按[实体模型车操作手册](hardware-in-the-loop.md)完成关卡加载、固定位姿初始化、现场配准与台架验证。保留仓库配置中的 `actuation_enabled: false`。动态试验的执行许可、串口和标定参数由独立的本机配置管理。

### 6.3 复现实验所需记录

每次实验至少保存沙盘、引擎、CARLA、Autoware 的代码提交，子仓库版本清单、地图校验值、模型资源版本和 Python 依赖版本。硬件实验还需记录车辆、固件、场地标定、时间基准和安全检查结果。原始数据按会话编号单独归档。分析指标及已有结果见[研究设计与实验结果](README.md)。
