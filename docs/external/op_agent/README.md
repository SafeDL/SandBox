# OP Agent shim

[external/op_agent/](../../../external/op_agent/) is the default `OP_AGENT_ROOT`.

It provides `start_ros2.sh` as a portable wrapper around:

```bash
external/packages/7_autoware_comm/bash/start_ros2.sh
```

The wrapper selects [the bundled launch files](../../../external/op_agent/autoware_carla_launch/) by default. Set `MMRHP_AUTOWARE_CARLA_LAUNCH_ROOT` to override the directory. The fallback directory is `external/packages/7_autoware_comm/launch`.

Map content is expected under:

```bash
external/op_agent/autoware-contents/maps
```

For the FSM Lab map, `start_ros2.sh` accepts either of these layouts:

```bash
external/op_agent/autoware-contents/maps/fsm_lab_maps/lanelet2_map.osm
external/op_agent/autoware-contents/maps/fsm_lab_maps/pointcloud_map.pcd
```

or:

```bash
external/op_agent/autoware-contents/maps/fsm_lab_maps/<carla_map_name>/lanelet2_map.osm
external/op_agent/autoware-contents/maps/fsm_lab_maps/<carla_map_name>/pointcloud_map.pcd
```

`map_projector_info.yaml` should live beside those map files.
