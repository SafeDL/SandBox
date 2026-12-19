# MMRHP

[中文项目说明](docs/README.md) 汇总了设计需求、沙盘数据流、历史实验结果、两条部署路线和验收步骤。

## Portable setup

Repository-owned paths are resolved from each launcher's location. The clone can
therefore live under any user name or directory; do not set `MMRHP` or
`MMRHP_ROOT` in your shell profile.

CARLA and Autoware are external installations. Configure them once after
cloning:

```bash
cd <repo-root>
cp environment.example environment.local
# Edit environment.local for this machine.
source environment.local
```

The following paths default to copies inside the repository and normally do not
need configuration:

```text
OP_BRIDGE_ROOT
SCENARIO_RUNNER_ROOT
OP_AGENT_ROOT
TEAM_AGENT
```

`external/op_ros_plugins` is also detected automatically after it has been
built. A separately installed plugin workspace can be selected with
`OP_ROS_PLUGINS_ROOT`.

Build the bundled ROS plugins when needed:

```bash
cd <repo-root>/external/op_ros_plugins
source /opt/ros/humble/setup.bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
```

This workspace includes the `carla_pointcloud` bridge required by the bundled
CARLA-Autoware launch files. Its ROS dependencies are declared in the package's
`package.xml`, so a fresh clone can install them with the `rosdep` command
above instead of relying on another local workspace.

Validate all resolved paths without starting CARLA or ROS nodes:

```bash
cd <repo-root>
MMRHP_VALIDATE_ONLY=1 ./experiment/_Sys/car/test_run_car.sh
```

## Software-only CARLA + Autoware simulation

The Town10HD software-only stack uses Autoware's official
`autoware_carla_interface`. Its entry points, local-only DDS configuration,
version lock, and high-definition map are under `external/autoware_carla`.
This is distinct from the FSM Lab sandbox/real-vehicle workflow described
below.

Validate the complete stack without launching CARLA or ROS processes:

```bash
./external/autoware_carla/scripts/validate-stack.sh
```

Start CARLA and Autoware in separate terminals:

```bash
./external/autoware_carla/scripts/start-carla-server.sh
```

```bash
./external/autoware_carla/scripts/start-autoware-carla.sh
```

See `external/autoware_carla/README.md` for prerequisites, overrides, runtime
checks, RViz operation, map integrity verification, and troubleshooting.

The FSM Lab and Town10HD point clouds are stored with Git LFS. Install Git LFS
before cloning, or run `git lfs pull` after installing it.

## guideline

按以下顺序启动系统。推荐从仓库根目录运行，路径不要写死到旧机器目录。

1. 启动 CARLA

    ```shell
    cd "$CARLA_ROOT"
    make launch
    ```

    点击start，成功启动后点击stop随后再次start（让carla预加载资源）

2. 启动 GTS / pose publisher

    打开steam，启动steam vr （实车不需要这一步骤，启动实车的GTS）

    ```shell
    cd <repo-root>
    ./experiment/_Sys/run_pub_coor.sh
    ```

    需要重写，建议将坐标变换在该部分完成，这样可以不用修改R2V，而是直接复用carla_update_vehicle_handler.py

3. 启动 agent / Autoware bridge

    agent不需要改动，当前入口已使用仓库内相对路径。

    ```shell
    cd <repo-root>
    ./experiment/_Sys/car/test_run_car.sh
    ```

4. 启动 R2V

    ```shell
    cd <repo-root>
    ./experiment/_Sys/run_r2v.sh
    ```

5. 启动 V2R

    当前默认执行端为 CAMEL V2（Mega → nRF24 → RF-NANO）。首次烧录和架空车轮验收前，
    `camel_v2.actuation_enabled` 保持 `false`，此时只发送中立心跳。完整说明见
    `experiment/_Sys/car/v2r/readme.md`。

    ```shell
    cd <repo-root>
    ./experiment/_Sys/run_v2r.sh
    ```

6. 启动场景管理器

    场景管理器是独立于基础架构的，不用修改代码可以直接使用

    ```shell
    cd <repo-root>
    ./experiment/_Sys/run_sceneria.sh
    ```

## Parts to be modified

### 1. GTS

coordinate_publisher_with_rbf.py: RBFTransformedSandBoxCoorPublisherNode 类从AdvancedVR2SandBoxTransformer类请求pose坐标（position+yaw），transform_coordinates_from_sandbox2carla方法实现坐标变换（similarity_matrix是仿射变换矩阵）,计算的结果依旧是position+yaw，随后调用create_pose_message创建PoseWithCovarianceStamped类型的消息,publish到topics：/real_world/follow_adtruck/transformed_with_covariance (PoseWithCovarianceStamped)

建议的处理逻辑：请求/监听 pose（slam/RTK），坐标变换、转发到topics：/real_world/follow_adtruck/transformed_with_covariance (PoseWithCovarianceStamped); 因为autoware会监听/real_world/follow_adtruck/transformed_with_covariance (PoseWithCovarianceStamped)作为plan的输入坐标，r2v脚本carla_update_vehicle_handler.py也是监听该话题并完成帧刷新，因此只需要确保GTS输出了正确的该话题

### 2. V2R

V2R 已迁移到 ROS 2 Humble / `rclpy` 的 CAMEL V2 节点，入口监听
`/control/command/control_cmd`，保留延迟注入与统一
日志，再将目标编码成 CAMEL 15 字节帧，经 Mega/nRF24 下发到整车控制器。旧 G29/10
字节协议仅作为 `./experiment/_Sys/run_v2r.sh legacy` 回退路径保留。

## debug

1. 如果出现实车不动，但carla小车却自己移动的情况（帧刷新失效），可以重启脚本carla_update_vehicle_handler.py
