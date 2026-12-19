# Town10HD CARLA + Autoware stack

[external/autoware_carla/](../../../external/autoware_carla/) contains the configuration and map assets for
the software-only CARLA + Autoware simulation. It is separate from the FSM Lab
sandbox/real-vehicle stack launched by `experiment/_Sys/car/test_run_car.sh`.

The runtime installations remain external:

- ROS 2 Humble, normally under `/opt/ros/humble`;
- an Autoware workspace built from the revision in [manifest/autoware.lock](../../../external/autoware_carla/manifest/autoware.lock);
- CARLA 0.9.16 and Unreal Engine 4.26;
- a Python 3.10 CARLA package.

Repository-owned content includes the Town10HD Lanelet2 and point-cloud maps,
the local-only CycloneDDS policy, portable launch wrappers, checksums, and the
tested Autoware revision.

## Quick start

From the MMRHP repository root, validate all paths and packages without
starting CARLA or ROS processes:

```bash
./external/autoware_carla/scripts/validate-stack.sh
```

Start the simulator in two terminals:

```bash
# Terminal 1: CARLA server
./external/autoware_carla/scripts/start-carla-server.sh
```

```bash
# Terminal 2: Autoware and the official CARLA interface
./external/autoware_carla/scripts/start-autoware-carla.sh
```

The second entry point resolves this launch chain:

```text
start-autoware-carla.sh
  -> autoware_launch/e2e_simulator.launch.xml
  -> autoware_carla_interface/autoware_carla_interface.launch.xml
  -> Autoware map, sensing, localization, perception, planning and control
```

Defaults are:

```text
CARLA_MAP=Town10HD
MAP_PATH=<repo>/external/autoware_carla/maps/Town10HD
HOST=localhost
PORT=2000
TIMEOUT=60
SPAWN_POINT=None
VEHICLE_MODEL=sample_vehicle
SENSOR_MODEL=carla_sensor_kit
```

Additional Autoware launch arguments can be appended directly:

```bash
./external/autoware_carla/scripts/start-autoware-carla.sh \
  use_traffic_manager:=True
```

## Machine configuration

Copy `environment.example` to the ignored `environment.local` file at the
repository root. The portable scripts load it automatically when present.

Required external roots normally need only these values:

```bash
export CARLA_ROOT="$HOME/Carla/carla"
export AUTOWARE_ROOT="$HOME/autoware"
```

Useful optional overrides are:

```bash
export CARLA_EDITOR="$HOME/UnrealEngine/UnrealEngine_4.26/Engine/Binaries/Linux/UE4Editor"
export MMRHP_CARLA_PYTHON_PATH="$HOME/miniconda3/envs/carla0916/lib/python3.10/site-packages"
```

The Autoware wrapper sources `install/local_setup.bash`, not `setup.bash`, and
cleans inherited ROS workspace paths by default. Set `MMRHP_CLEAN_ROS_ENV=0`
only when deliberately using another overlay.

Other supported overrides include `MAP_PATH`, `CARLA_MAP`, `HOST`, `PORT`,
`TIMEOUT`, `SPAWN_POINT`, `VEHICLE_MODEL`, `SENSOR_MODEL`, `ROS_SETUP`,
`AUTOWARE_LOCAL_SETUP`, `RMW_IMPLEMENTATION`, `MMRHP_CYCLONEDDS_URI`, and
`ROS_DOMAIN_ID`.

## Map assets

`maps/Town10HD` contains:

- `lanelet2_map.osm`: Lanelet2 high-definition vector map;
- `pointcloud_map.pcd`: compressed binary point-cloud map;
- `map_projector_info.yaml`: Local projector configuration;
- `checksums.sha256`: integrity checks for the three source assets.

The PCD is managed by Git LFS. After cloning, run:

```bash
git lfs pull
```

If the PCD is still an LFS pointer, validation fails with an explicit message.
To verify map integrity manually:

```bash
cd external/autoware_carla/maps/Town10HD
sha256sum -c checksums.sha256
```

## Expected runtime behavior

After CARLA and the bridge connect, these topics should exist and carry data:

```bash
ros2 topic list | grep -E \
  '^/clock$|^/vehicle/status/velocity_status$|^/sensing/gnss/pose_with_covariance$|^/sensing/lidar/top/pointcloud_before_sync$'
```

In RViz:

1. Wait for map and localization components to stabilize.
2. Select **Initialize with GNSS**.
3. Set a goal with **2D Goal Pose**.
4. Wait for a route and trajectory.
5. Select **Auto** in Autoware Control.
6. If Motion is `Starting`, select **Accept Start**.

## Troubleshooting

### Bridge exits immediately

Check that CARLA server and client versions match. This stack uses CARLA
0.9.16 and a Python 3.10 package. Do not put a CARLA 0.9.15 Python package
ahead of the configured path.

### `No module named carla`

Set `MMRHP_CARLA_PYTHON_PATH` to a directory containing the `carla` Python
package. The wrapper validates the import before launching ROS.

### Map is missing after cloning

Run `git lfs pull`, then rerun `scripts/validate-stack.sh`.

### Only `/clock` is visible

Check ego-vehicle and sensor spawning. In particular, inspect the velocity,
GNSS, and LiDAR topics listed above; `/clock` alone does not prove the bridge
is fully connected.

### Wrong Autoware workspace is used

The wrapper rejects `autoware_launch` when it resolves outside
`$AUTOWARE_ROOT/install`. Avoid sourcing another Autoware workspace before the
wrapper, or leave `MMRHP_CLEAN_ROS_ENV=1` enabled.
