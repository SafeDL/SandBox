#!/bin/bash

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MMRHP_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
export MMRHP_ROOT

# Keep logs with this launcher, regardless of the caller's current directory.
mkdir -p "${SCRIPT_DIR}/logs"

ts=$(date +%Y-%m-%d_%H-%M-%S)
log_file="${SCRIPT_DIR}/logs/log_${ts}.log"
exec > >(tee -a "$log_file") 2>&1

rviz_pid=""
pointcloud_bridge_pid=""
initialpose_bridge_pid=""
wl_pid=""
vl_pid=""

process_group_alive() {
    local pgid="$1"
    [[ "$pgid" =~ ^[0-9]+$ ]] || return 1
    pgrep -g "$pgid" >/dev/null 2>&1
}

terminate_process_group() {
    local pgid="$1"
    local label="$2"

    if ! process_group_alive "$pgid"; then
        return 0
    fi

    echo "[test_run_car.sh] Terminating ${label} process group ${pgid}..."
    kill -TERM -- "-$pgid" 2>/dev/null || true
    for _ in {1..50}; do
        if ! process_group_alive "$pgid"; then
            return 0
        fi
        sleep 0.1
    done

    echo "[test_run_car.sh] ${label} process group ${pgid} did not stop; sending SIGKILL." >&2
    kill -KILL -- "-$pgid" 2>/dev/null || true
}

cleanup_orphaned_autoware_sessions() {
    local process_dir
    local executable
    local pid
    local pgid
    local sid
    local session_leader_sid
    local seen=" "

    # Locate only NDT executables from this AUTOWARE_ROOT. An NDT process is a
    # reliable marker for the complete Autoware graph, while helper publishers
    # such as /fixed_pose_test_publisher are intentionally ignored.
    for process_dir in /proc/[0-9]*; do
        executable="$(readlink -f "${process_dir}/exe" 2>/dev/null || true)"
        case "$executable" in
            "${AUTOWARE_ROOT}/install/autoware_ndt_scan_matcher/"*/autoware_ndt_scan_matcher_node)
                ;;
            *)
                continue
                ;;
        esac

        pid="${process_dir##*/}"
        pgid="$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d '[:space:]')"
        sid="$(ps -o sid= -p "$pid" 2>/dev/null | tr -d '[:space:]')"
        [[ "$pgid" =~ ^[0-9]+$ && "$sid" =~ ^[0-9]+$ ]] || continue

        # MMRHP launches test_vehicle_launcher with setsid, so its Autoware
        # descendants share PGID=SID. Never auto-stop a differently structured
        # stack, and process each group only once.
        if [ "$pgid" != "$sid" ] || [[ "$seen" == *" $pgid "* ]]; then
            continue
        fi
        seen="${seen}${pgid} "

        session_leader_sid="$(ps -o sid= -p "$sid" 2>/dev/null | tr -d '[:space:]')"
        if [ "$session_leader_sid" = "$sid" ]; then
            echo "[test_run_car.sh] Autoware session ${sid} still has a live launcher; keeping it." >&2
            continue
        fi

        echo "[test_run_car.sh] Found orphaned MMRHP Autoware session ${sid}; cleaning it automatically."
        terminate_process_group "$pgid" "orphaned Autoware"
    done
}

# 定义清理函数：终止我们启动的进程组(setsid)
cleanup() {
    local status=$?
    trap - SIGINT SIGTERM EXIT

    echo "[test_run_car.sh] Terminating process groups..."
    for pid in "$vl_pid" "$wl_pid" "$initialpose_bridge_pid" "$pointcloud_bridge_pid" "$rviz_pid"; do
        if [[ -n "$pid" ]]; then
            kill -TERM -- "-$pid" 2>/dev/null || true
        fi
    done

    for _ in {1..50}; do
        sleep 0.1
        local any_alive=0
        for pid in "$vl_pid" "$wl_pid" "$initialpose_bridge_pid" "$pointcloud_bridge_pid" "$rviz_pid"; do
            if [[ -n "$pid" ]] && process_group_alive "$pid"; then
                any_alive=1
            fi
        done
        if [[ "$any_alive" -eq 0 ]]; then
            break
        fi
    done

    for pid in "$vl_pid" "$wl_pid" "$initialpose_bridge_pid" "$pointcloud_bridge_pid" "$rviz_pid"; do
        if [[ -n "$pid" ]]; then
            kill -KILL -- "-$pid" 2>/dev/null || true
        fi
    done

    echo "[test_run_car.sh] Cleanup complete."
    exit "$status"
}

# 捕获 SIGINT (Ctrl+C) / SIGTERM / 退出并调用 cleanup 函数
trap cleanup SIGINT SIGTERM EXIT

#############################
# Launch the Carla Ego-Vehicle
#############################

export SIMULATOR_LOCAL_HOST="localhost"
export SIMULATOR_PORT="2000"
export TRAFFIC_MANAGER_PORT="8000"
#export TEAM_AGENT=${OP_BRIDGE_ROOT}/op_bridge/fsm_lab_simulation/test_ego_vehicle_initializer.py
export CARLA_ROOT="${CARLA_ROOT:-${CARLA_UE4_ROOT:-$([ -d "$HOME/Carla/carla" ] && printf '%s\n' "$HOME/Carla/carla" || true)}}"
if [ -n "${CARLA_ROOT:-}" ]; then
    export CARLA_UE4_ROOT="${CARLA_UE4_ROOT:-${CARLA_ROOT}}"
fi
export AUTOWARE_ROOT="${AUTOWARE_ROOT:-$([ -f "$HOME/autoware/install/setup.bash" ] && printf '%s\n' "$HOME/autoware" || true)}"
export OP_BRIDGE_ROOT="${OP_BRIDGE_ROOT:-${MMRHP_ROOT}/external/op_bridge}"
export SCENARIO_RUNNER_ROOT="${SCENARIO_RUNNER_ROOT:-$([ -d "${MMRHP_ROOT}/external/scenario_runner" ] && printf '%s\n' "${MMRHP_ROOT}/external/scenario_runner" || true)}"
export OP_ROS_PLUGINS_ROOT="${OP_ROS_PLUGINS_ROOT:-$(
    if [ -f "${MMRHP_ROOT}/external/op_ros_plugins/install/setup.bash" ]; then
        printf '%s\n' "${MMRHP_ROOT}/external/op_ros_plugins"
    elif [ -f "$HOME/Carla/carla-ros-bridge/install/setup.bash" ]; then
        printf '%s\n' "$HOME/Carla/carla-ros-bridge"
    fi
)}"
export OP_AGENT_ROOT="${OP_AGENT_ROOT:-${MMRHP_ROOT}/external/op_agent}"
export MMRHP_PYTHON="${MMRHP_PYTHON:-$(command -v python3 2>/dev/null || true)}"
export MMRHP_PYTHON="${MMRHP_PYTHON:-/usr/bin/python3}"
if [ ! -x "$MMRHP_PYTHON" ]; then
    export MMRHP_PYTHON="$(command -v python3)"
fi
_MMRHP_CPYTHON_TAG="$("$MMRHP_PYTHON" -c 'import sys; print(f"cpython-{sys.version_info.major}{sys.version_info.minor}")' 2>/dev/null || true)"
_MMRHP_CARLA_API_PATH=""
_MMRHP_CARLA_INSTALLED="$("$MMRHP_PYTHON" -c 'import carla, sys; sys.exit(0 if hasattr(carla, "Client") else 1)' >/dev/null 2>&1 && printf '1' || true)"
if [ -n "${CARLA_ROOT:-}" ] && [ -z "$_MMRHP_CARLA_INSTALLED" ] && [ -n "$_MMRHP_CPYTHON_TAG" ]; then
    for candidate in "${CARLA_ROOT}"/PythonAPI/carla/build/lib.*-"${_MMRHP_CPYTHON_TAG}"; do
        if [ -d "$candidate" ]; then
            _MMRHP_CARLA_API_PATH="$candidate"
            break
        fi
    done
fi
export TEAM_AGENT="${TEAM_AGENT:-${MMRHP_ROOT}/experiment/_Sys/car/test_ego_vehicle_initializer2.py}"
export PYTHONPATH="${_MMRHP_CARLA_API_PATH:+${_MMRHP_CARLA_API_PATH}:}${CARLA_ROOT}/PythonAPI/carla/":"${SCENARIO_RUNNER_ROOT}":"${OP_BRIDGE_ROOT}":${PYTHONPATH}
export AGENT_FRAME_RATE="30"
export REMOTE_CONNECTION="False"
# Autonomous actor default role_name and type
export AGENT_ROLE_NAME="pygame_adtruck" #############################################pygame-adtruck
export AGENT_MODEL_TYPE="vehicle.dodge.charger_police" #"vehicle.mitsubishi.fusorosa" #"vehicle.audi.etron" #"vehicle.dodge.charger_police" #"vehicle.mitsubishi.fusorosa" #"vehicle.tesla.cybertruck" #"vehicle.bmw.grandtourer"  #"vehicle.audi.etron" #"vehicle.dodge.charger_police" #"vehicle.carlamotors.carlacola" #"vehicle.dodge.charger_police" #"vehicle.tesla.cybertruck" #  #"vehicle.tesla.cybertruck" #"vehicle.mitsubishi.fusorosa" #"vehicle.dodge.charger_police"   #"vehicle.tesla.model3"

# modes are
#   * "leaderboard" : when runner the leaderboard (route based) scenario collections
#   * "srunner" : when scenario is loaded using scenario runner, and only agent is attached
#   * "free" : when loading empty map only , either carla town or any OpenDRIVE map
export OP_BRIDGE_MODE="free"

# CARLA town name or custom OpenDRIVE absolute path, when BRIDGE_MODE is free
export FREE_MAP_NAME="fsm_lab_sandbox_right_hand_driving_scene"

# Spawn point for the autonomous agent, when BRIDGE_MODE is free
# "x,y,z,roll,pitch,yaw"
# Empty string means random starting position
# export FREE_AGENT_POSE="175.4,195.14,0,0,0,180"
# export FREE_AGENT_POSE="88.6,-226,0,0,0,0"
export FREE_AGENT_POSE="0"

# Set controller. ["autoware", "pygame", "follow", "teleop"]
#export CONTROL_MODE="pygame"
export CONTROL_MODE="autoware"

# Set the running mode. ["normal", "record"]
export RUNNING_MODE="normal"

# MMRHP's transformed first pose is the authoritative Autoware initializer.
# CARLA GNSS remains opt-in for diagnostics, but must not race the upstream
# pose and overwrite /initialpose3d during normal or fixed-pose runs.
export MMRHP_ENABLE_CARLA_GNSS="${MMRHP_ENABLE_CARLA_GNSS:-false}"

prefer_conda_libs() {
    if [ -n "${CONDA_PREFIX:-}" ] && [ -d "${CONDA_PREFIX}/lib" ]; then
        case ":${LD_LIBRARY_PATH:-}:" in
            *":${CONDA_PREFIX}/lib:"*) ;;
            *) export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}" ;;
        esac
    fi
}

remove_library_path_entry() {
    local path_value="$1"
    local path_to_remove="$2"
    local entry
    local result=""
    local old_ifs="$IFS"

    IFS=":"
    for entry in $path_value; do
        if [ -n "$entry" ] && [ "$entry" != "$path_to_remove" ]; then
            result="${result:+${result}:}${entry}"
        fi
    done
    IFS="$old_ifs"
    printf '%s\n' "$result"
}

: "${CARLA_ROOT:?CARLA_ROOT must point to the CARLA installation}"
: "${AUTOWARE_ROOT:?AUTOWARE_ROOT must point to the Autoware workspace}"
: "${OP_BRIDGE_ROOT:?OP_BRIDGE_ROOT must point to external/op_bridge or an op_bridge checkout}"
: "${SCENARIO_RUNNER_ROOT:?SCENARIO_RUNNER_ROOT must point to ScenarioRunner}"
: "${OP_AGENT_ROOT:?OP_AGENT_ROOT must point to the Autoware agent/team_code workspace}"

if [ ! -d "$CARLA_ROOT" ]; then
    echo "[test_run_car.sh] ERROR: CARLA_ROOT is not a directory: $CARLA_ROOT" >&2
    exit 1
fi
if [ ! -f "${AUTOWARE_ROOT}/install/setup.bash" ]; then
    echo "[test_run_car.sh] ERROR: missing Autoware setup: ${AUTOWARE_ROOT}/install/setup.bash" >&2
    exit 1
fi

for required_path in \
    "${MMRHP_ROOT}/experiment/_Sys/car/world_launcher.py" \
    "${MMRHP_ROOT}/experiment/_Sys/car/test_vehicle_launcher.py" \
    "${MMRHP_ROOT}/experiment/_Sys/run_pointcloud_bridge.sh" \
    "${MMRHP_ROOT}/experiment/_Sys/run_initialpose_bridge.sh" \
    "${TEAM_AGENT}" \
    "${OP_BRIDGE_ROOT}/leaderboard" \
    "${SCENARIO_RUNNER_ROOT}/srunner" \
    "${OP_AGENT_ROOT}/start_ros2.sh"; do
    if [ ! -e "$required_path" ]; then
        echo "[test_run_car.sh] ERROR: required path not found: $required_path" >&2
        exit 1
    fi
done

if [ ! -f /opt/ros/humble/setup.bash ]; then
    echo "[test_run_car.sh] ERROR: ROS 2 Humble was not found at /opt/ros/humble." >&2
    exit 1
fi
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=46

# Keep DDS traffic local-only (no LAN multicast) when using CycloneDDS
export RMW_IMPLEMENTATION=${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}
export MMRHP_CYCLONEDDS_LOCAL_ONLY=${MMRHP_CYCLONEDDS_LOCAL_ONLY:-1}
if [ "${MMRHP_CYCLONEDDS_LOCAL_ONLY}" = "1" ]; then
    export CYCLONEDDS_URI="file://${MMRHP_ROOT}/experiment/_Sys/config/cyclonedds_local_only.xml"
fi

echo "[launch env] ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-}"
echo "[launch env] RMW_IMPLEMENTATION=${RMW_IMPLEMENTATION:-}"
echo "[launch env] MMRHP_CYCLONEDDS_LOCAL_ONLY=${MMRHP_CYCLONEDDS_LOCAL_ONLY:-}"
echo "[launch env] CYCLONEDDS_URI=${CYCLONEDDS_URI:-}"

if [ "${MMRHP_CLEAN_STALE_ONLY:-0}" = "1" ]; then
    echo "[test_run_car.sh] Cleanup-only mode"
    cleanup_orphaned_autoware_sessions
    echo "[test_run_car.sh] Cleanup-only mode complete; no simulator or ROS nodes were launched."
    exit 0
fi

if [ "${MMRHP_VALIDATE_ONLY:-0}" = "1" ]; then
    echo "[test_run_car.sh] Validation-only mode"
    for path_name in MMRHP_ROOT CARLA_ROOT AUTOWARE_ROOT OP_BRIDGE_ROOT SCENARIO_RUNNER_ROOT OP_ROS_PLUGINS_ROOT OP_AGENT_ROOT TEAM_AGENT MMRHP_PYTHON; do
        path_value="${!path_name:-}"
        echo "[resolved path] ${path_name}=${path_value}"
    done
    "$MMRHP_PYTHON" - <<'PY'
import importlib.util

for module_name in ("carla", "rclpy", "leaderboard", "srunner"):
    spec = importlib.util.find_spec(module_name)
    if spec is None:
        raise SystemExit(f"[python check] ERROR: cannot resolve {module_name}")
    print(f"[python check] {module_name} -> {spec.origin}")
PY
    echo "[test_run_car.sh] Validation passed; no simulator or ROS nodes were launched."
    exit 0
fi

if [ "${CONTROL_MODE}" = "autoware" ]
then
    # ROS Humble is already sourced above. Use local_setup to avoid stale
    # underlay paths recorded when an external workspace was built.
    source "${AUTOWARE_ROOT}/install/local_setup.bash"
    if [[ ${FREE_MAP_NAME} == *fsm_lab* ]]
    then
        if [ -n "${OP_ROS_PLUGINS_ROOT:-}" ] && [ -f "${OP_ROS_PLUGINS_ROOT}/install/local_setup.bash" ]; then
            source "${OP_ROS_PLUGINS_ROOT}/install/local_setup.bash"
            echo "Apply the official map in FSM Lab."
        else
            echo "[test_run_car.sh] WARNING: OP_ROS_PLUGINS_ROOT is missing; FSM Lab ROS plugins may be unavailable." >&2
        fi
    else
        echo "Apply the official map in Carla Simulator."
    fi

    # A simulator/RViz crash can kill the setsid session leader before its ROS
    # children. Remove only such orphaned MMRHP Autoware sessions. A live stack
    # remains protected by the duplicate-node guard below.
    cleanup_orphaned_autoware_sessions

    # Never launch a second Autoware graph in the same ROS domain. A detached
    # stack publishes duplicate /tf, localization, map and planning topics and
    # makes RViz appear geometrically inconsistent.
    if [ "${MMRHP_ALLOW_EXISTING_AUTOWARE:-0}" != "1" ]; then
        existing_nodes="$(timeout 8s ros2 node list --no-daemon 2>/dev/null || true)"
        for sentinel_node in \
            /localization/pose_estimator/ndt_scan_matcher \
            /localization/pose_twist_fusion_filter/ekf_localizer \
            /system/duplicated_node_checker; do
            if printf '%s\n' "$existing_nodes" | rg -x -q -- "$sentinel_node"; then
                echo "[test_run_car.sh] ERROR: an Autoware stack is already active in ROS_DOMAIN_ID=${ROS_DOMAIN_ID}: ${sentinel_node}" >&2
                echo "[test_run_car.sh] Stop the existing stack before launching another one." >&2
                exit 1
            fi
        done
    fi

    # 将 rviz2 作为后台进程启动 (独立进程组，便于清理)
    if [ -f "${OP_AGENT_ROOT}/rviz/carla_autoware.rviz" ]; then
        rviz_ld_library_path="${LD_LIBRARY_PATH:-}"
        if [ -n "${CONDA_PREFIX:-}" ]; then
            rviz_ld_library_path="$(remove_library_path_entry "$rviz_ld_library_path" "${CONDA_PREFIX}/lib")"
        fi
        setsid env LD_LIBRARY_PATH="$rviz_ld_library_path" ros2 run rviz2 rviz2 \
            -d "${OP_AGENT_ROOT}/rviz/carla_autoware.rviz" \
            -s "${OP_AGENT_ROOT}/rviz/image/autoware.png" &
        rviz_pid=$!
    else
        echo "[test_run_car.sh] WARNING: RViz config not found under OP_AGENT_ROOT; skipping RViz launch." >&2
    fi

    # CARLA Python bindings may depend on libraries from the active Conda env.
    prefer_conda_libs

    # Newer Autoware requires PointXYZIRCAEDT, so keep the pointcloud adapter.
    # Both fixed tests and normal runs publish their authoritative first map
    # pose on *_initial. Submit that pose through Autoware's initialization
    # service so pose_initializer performs NDT alignment and owns EKF/NDT
    # activation. CARLA GNSS initialization is disabled by default above.
    setsid "${MMRHP_ROOT}/experiment/_Sys/run_pointcloud_bridge.sh" &
    pointcloud_bridge_pid=$!

    enable_initialpose_bridge="${MMRHP_ENABLE_INITIALPOSE_BRIDGE:-true}"
    if [[ "${enable_initialpose_bridge,,}" =~ ^(1|true|yes|on)$ ]]; then
        initialpose_input_topic="${MMRHP_INITIALPOSE_INPUT_TOPIC:-/real_world/follow_adtruck/transformed_with_covariance_initial}"
        initialpose_method="${MMRHP_INITIALPOSE_METHOD:-auto}"
        echo "[test_run_car.sh] Upstream pose initializer enabled: input=${initialpose_input_topic} api=autoware_localization_msgs method=${initialpose_method}"
        setsid "${MMRHP_ROOT}/experiment/_Sys/run_initialpose_bridge.sh" \
            --ros-args \
            -p input_topic:="${initialpose_input_topic}" \
            -p method:="${initialpose_method}" &
        initialpose_bridge_pid=$!
    else
        echo "[test_run_car.sh] Upstream pose initializer disabled."
    fi

    # 启动其他脚本 (独立进程组，便于清理)
    setsid "${MMRHP_PYTHON:-python3}" "${MMRHP_ROOT}/experiment/_Sys/car/world_launcher.py" &
    wl_pid=$!
    wait "$wl_pid"
    sleep 5
    setsid "${MMRHP_PYTHON:-python3}" "${MMRHP_ROOT}/experiment/_Sys/car/test_vehicle_launcher.py" &
    vl_pid=$!
    wait "$vl_pid"

    # # 启动视觉 UI
    # echo "启动车辆可视化界面..."
    # python3 ${MMRHP_ROOT}/external/packages/7_autoware_comm/scripts/vehicle_monitor.py --host 127.0.0.1 --port 2000 --role-name pygame_adtruck
    #python3 ${OP_BRIDGE_ROOT}/op_bridge/fsm_lab_simulation/vehicle_follow.py
    #python3 ${MMRHP_ROOT}/external/source_code/tracker2carla/transformed_world_coor_publisher.py

    #python3 ${OP_BRIDGE_ROOT}/op_bridge/fsm_lab_simulation/vehicle_launcher_follow.py
    #python3 ${OP_BRIDGE_ROOT}/op_bridge/fsm_lab_simulation/testing_scripts/launch_vehicle.py
else
    prefer_conda_libs
    setsid "${MMRHP_PYTHON:-python3}" ${OP_BRIDGE_ROOT}/op_bridge/fsm_lab_simulation/world_launcher.py &
    wl_pid=$!
    wait "$wl_pid"
    setsid "${MMRHP_PYTHON:-python3}" ${OP_BRIDGE_ROOT}/op_bridge/fsm_lab_simulation/vehicle_launcher.py &
    vl_pid=$!
    wait "$vl_pid"

    #python3 ${OP_BRIDGE_ROOT}/op_bridge/fsm_lab_simulation/vehicle_launcher_follow.py
    #python3 ${OP_BRIDGE_ROOT}/op_bridge/fsm_lab_simulation/testing_scripts/launch_vehicle.py
fi

# 等待所有后台进程完成
wait
