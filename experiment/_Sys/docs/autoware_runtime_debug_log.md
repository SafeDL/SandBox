# Autoware Runtime Debug Log

## 2026-07-03 Auto/Motion Stopped and Stop-Go Debug

### Symptoms

- RViz AutowareStatePanel showed Auto button flickering or unavailable.
- Vehicle could move, but followed Autoware in a stop-go pattern.
- Later state became:
  - `Routing | Set`
  - `Localization | Initialized`
  - `Motion | Stopped`
  - `MRM State | Inactive`
  - `MRM Behavior | Inactive`
- `run_sceneria` could not progress because Autoware stayed stopped or unavailable for autonomous mode.

### ROS evidence observed

- Autoware was not simply missing a route or localization:
  - `/api/routing/state`: `state: 2` (`SET`)
  - `/api/localization/initialization_state`: `state: 3` (`INITIALIZED`)
- During the emergency-stop phase:
  - `/system/emergency/hazard_status`: `emergency: true`
  - `/system/fail_safe/mrm_state`: `state: 3`, `behavior: 2`
  - `behavior: 2` is `EMERGENCY_STOP`
- The hazard source included stale diagnostics for a gate that was not launched:
  - `control_command_gate: timeout_output`
  - `control_command_gate: timeout_builtin`
  - actual active node was `/control/vehicle_cmd_gate`
- NDT also contributed WARN diagnostics:
  - `ndt_scan_matcher: scan_matching_status`
  - message included iteration limit / skipped publish warnings
- When stuck at `Motion | Stopped`:
  - `/system/operation_mode/state`: `mode: 1` (`STOP`)
  - `/api/autoware/get/engage`: `engage: false`
  - `/system/operation_mode/availability`: `autonomous: false`
  - `/control/command/control_cmd`: `velocity: 0.0`, braking acceleration
- The currently running stack was still the old process and had not picked up the new fixes:
  - `initialpose_bridge.py ... -p repeat:=true`
  - diagnostic graph still contained `control_command_gate`

### Root causes

1. V2R subscribed to the old control message type.
   - Autoware publishes `/control/command/control_cmd` as `autoware_control_msgs/msg/Control`.
   - The V2R node was using the old `AckermannControlCommand` type and field names.

2. `/initialpose3d` was being continuously republished.
   - `/initialpose3d` means "initialize localization", not continuous ego pose.
   - Repeating it while Auto is running can repeatedly disturb localization/NDT.

3. Autoware diagnostic graph was mismatched with the selected gate implementation.
   - Runtime uses `vehicle_cmd_gate`.
   - The diagnostic graph still monitored `control_command_gate`.
   - With `include_latent_fault_in_emergency: true`, these WARN/STALE diagnostics could become emergency and block autonomous availability.

4. SteamVR pose source could temporarily return `None`.
   - The coordinate publisher stopped publishing on invalid tracker frames.
   - For a stationary real vehicle, reusing the previous valid pose is safer than dropping the pose stream.

### Code changes

- `experiment/_Sys/car/v2r/pc/keyboard_auto_Timing.py`
  - Switched the Auto control subscription to `autoware_control_msgs/msg/Control`.
  - Kept fallback import for the old `AckermannControlCommand`.
  - Read longitudinal velocity from `msg.longitudinal.velocity`, falling back to `speed` for old messages.

- `experiment/_Sys/advanced_vr2sx_transformer.py`
  - Added explicit handling when `tracker.get_pose_euler()` returns `None`.
  - Avoids a downstream `NoneType` indexing exception.

- `experiment/_Sys/coordinate_publisher_with_rbf.py`
  - Added invalid/stale pose counters.
  - If SteamVR has a transient invalid frame and a previous valid pose exists, reuse the previous pose and keep publishing.
  - If no previous valid pose exists, wait and log throttled warnings.

- `experiment/_Sys/car/r2v/carla_update_vehicle_handler.py`
  - Added periodic `set_transform` logging.
  - Makes R2V activity visible instead of only logging the subscription line.

- `experiment/_Sys/car/test_run_car.sh`
  - Changed initialpose bridge default from `repeat:=true` to `repeat:=false`.
  - Added `MMRHP_INITIALPOSE_REPEAT=true` as an explicit opt-in for NDT initialization retries.

- `experiment/_Sys/config/autoware_diagnostics/`
  - Added MMRHP-specific diagnostic graph files.
  - `autoware-mmrhp.yaml` keeps useful map/planning/perception/control/vehicle/system diagnostics.
  - Removes `control_command_gate` from the autonomous-mode fault tree when `vehicle_cmd_gate` is the active gate.
  - Keeps NDT diagnostics visible in `/diagnostics`, but does not let NDT WARN alone force MRM emergency in this MMRHP runtime path.

- `external/op_agent/autoware_carla_launch/carla_simulator_fsm_lab.launch.xml`
- `external/op_agent/autoware_carla_launch/carla_simulator_carla.launch.xml`
  - Added `diagnostic_graph_aggregator_graph_path`.
  - Default points to:
    - `$(env MMRHP_ROOT)/experiment/_Sys/config/autoware_diagnostics/autoware-mmrhp.yaml`
  - Passed the graph path through to `autoware.launch.xml`.

### Verification performed

- Python syntax:
  - `python3 -m py_compile experiment/_Sys/advanced_vr2sx_transformer.py experiment/_Sys/coordinate_publisher_with_rbf.py experiment/_Sys/car/r2v/carla_update_vehicle_handler.py experiment/_Sys/car/v2r/pc/keyboard_auto_Timing.py`
- Shell syntax:
  - `bash -n experiment/_Sys/car/test_run_car.sh`
- XML parsing:
  - Parsed both CARLA Autoware launch XML files with Python `xml.etree.ElementTree`.
- YAML parsing:
  - Parsed every file under `experiment/_Sys/config/autoware_diagnostics/`.
- ROS launch argument check:
  - `ros2 launch external/op_agent/autoware_carla_launch/carla_simulator_fsm_lab.launch.xml --show-args`
  - Confirmed `diagnostic_graph_aggregator_graph_path` defaults to the MMRHP diagnostic graph.
- Diagnostic graph load check:
  - `ros2 run autoware_diagnostic_graph_aggregator tree experiment/_Sys/config/autoware_diagnostics/autoware-mmrhp.yaml`
  - Confirmed the generated tree does not include `control_command_gate` under the active autonomous fault path.

### Required runtime action

The fixes only take effect after restarting the currently running stack.

Stop the old `test_run_car.sh` / Autoware launch process and restart it. After restart, confirm:

- `initialpose_bridge.py` runs with `repeat:=false`.
- `/diagnostics_graph` no longer contains `control_command_gate` as an active autonomous fault source.
- `/system/operation_mode/availability.autonomous` becomes `true`.
- `/api/autoware/get/engage` becomes `true` after switching to Auto.
- `/control/command/control_cmd.longitudinal.velocity` becomes nonzero when the planner wants motion.

### Follow-up correction: wrong initialization source

After restart, the vehicle could be initialized at the wrong place. The risky part was not
the idea of stopping continuous `/initialpose3d` itself, but the selected input source and
map-pose calculation:

- The first correction changed defaults away from `/vehicle_transform` and toward
  `/real_world/follow_adtruck/transformed_with_covariance_initial` or the live RBF topic.
- That was wrong for map initialization because it bypassed the original path where the
  vehicle is first spawned/applied in CARLA, then converted back to ROS/map coordinates via
  `carla_transform_to_ros_pose()`.

That made the `/initialpose3d` map pose no longer guaranteed to match the pose actually
set on the CARLA actor.

Correction:

- `experiment/_Sys/car/test_run_car.sh`
  - `/initialpose3d` now defaults to
    `/vehicle_transform`.
  - `repeat:=false` is kept, so Autoware receives one initial pose and is not continuously
    reset while Auto is running.
  - Override with `MMRHP_INITIALPOSE_INPUT_TOPIC` only when needed.
- `experiment/_Sys/car/test_vehicle_launcher.py`
  - CARLA spawn default was restored to the first live
    `/real_world/follow_adtruck/transformed_with_covariance` message after launcher start,
    matching the original spawn transform semantics.
  - Override with `MMRHP_CARLA_SPAWN_POSE_TOPIC` only when needed.
- `experiment/_Sys/tools/initialpose_bridge.py`
  - Default input restored to `/vehicle_transform`, because that topic is already the CARLA
    actor pose converted into ROS/map coordinates.

Validation:

- `bash -n experiment/_Sys/car/test_run_car.sh`
- `python3 -m py_compile experiment/_Sys/tools/initialpose_bridge.py experiment/_Sys/car/test_vehicle_launcher.py`
- `MMRHP_VALIDATE_ONLY=1 ./experiment/_Sys/car/test_run_car.sh`

### Follow-up correction: R2V pose refresh source semantics

After the wrong-initialization fix, R2V pose refresh still showed wrong coordinates. The
coordinate transform math itself was not changed:

- publisher side still applies the original sandbox-to-CARLA matrix and `y` sign flip;
- R2V/CARLA side still maps `x` directly, maps `y` with another sign flip, and negates
  yaw.

The behavior change was in invalid SteamVR/RBF frames. The coordinate publisher had been
changed to reuse the previous valid pose and keep publishing when the tracker returned
`None`. That changed the original R2V refresh semantics: a dropped/invalid tracker frame
could keep writing a stale coordinate into CARLA.

Correction:

- `experiment/_Sys/coordinate_publisher_with_rbf.py`
  - Default behavior restored: if RBF/SteamVR returns `None`, skip this frame and do not
    publish a refreshed R2V pose.
  - Previous-pose reuse is now explicit opt-in only:
    `MMRHP_REUSE_LAST_POSE_ON_INVALID=true`.

Validation:

- `python3 -m py_compile experiment/_Sys/coordinate_publisher_with_rbf.py`
