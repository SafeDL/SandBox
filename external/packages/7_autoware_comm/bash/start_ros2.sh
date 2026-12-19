#! /bin/bash -e
role_name=$1
map_name=$2
explore_mode=$3
route_topic=$4

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MMRHP_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
export MMRHP_ROOT
OP_AGENT_ROOT="${OP_AGENT_ROOT:-${MMRHP_ROOT}/external/op_agent}"
AUTOWARE_CARLA_LAUNCH_ROOT="${MMRHP_AUTOWARE_CARLA_LAUNCH_ROOT:-${OP_AGENT_ROOT}/autoware_carla_launch}"
if [ ! -d "$AUTOWARE_CARLA_LAUNCH_ROOT" ]; then
    AUTOWARE_CARLA_LAUNCH_ROOT="${MMRHP_ROOT}/external/packages/7_autoware_comm/launch"
fi
AUTOWARE_CONTENTS_ROOT="${MMRHP_AUTOWARE_CONTENTS_ROOT:-${OP_AGENT_ROOT}/autoware-contents}"

resolve_map_path() {
    local map_root="${AUTOWARE_CONTENTS_ROOT}/maps"
    local candidate

    if [[ ${FREE_MAP_NAME:-} == *fsm_lab* ]]; then
        for candidate in "${map_root}/fsm_lab_maps/${map_name}" "${map_root}/fsm_lab_maps"; do
            if [ -f "${candidate}/lanelet2_map.osm" ] && [ -f "${candidate}/pointcloud_map.pcd" ]; then
                printf '%s\n' "$candidate"
                return 0
            fi
        done
        printf '%s\n' "${map_root}/fsm_lab_maps/${map_name}"
        return 0
    fi

    printf '%s\n' "${map_root}/${map_name}"
}

MAP_PATH="$(resolve_map_path)"

echo "carla_release"
echo "-------------------------------"
echo "Starting OpenPlanner .. "
echo "-------------------------------"
echo "Agent Name: " $role_name
echo "Exploration Mode: " $explore_mode
# echo $route_topic
echo "Map Path: " "${MAP_PATH}"
echo "CARLA Path: " ${CARLA_ROOT}
echo "Launch Root: " ${AUTOWARE_CARLA_LAUNCH_ROOT}
echo "-------------------------------"
echo ""

for required_map_file in lanelet2_map.osm pointcloud_map.pcd map_projector_info.yaml; do
    if [ ! -f "${MAP_PATH}/${required_map_file}" ]; then
        echo "[start_ros2.sh] WARNING: missing map file ${MAP_PATH}/${required_map_file}" >&2
    fi
done

if [ "${MMRHP_DRY_RUN:-0}" = "1" ]; then
    echo "[start_ros2.sh] DRY RUN: resolved map path only; not launching ROS."
    exit 0
fi

if [ ! -f /opt/ros/humble/setup.bash ]; then
    echo "[start_ros2.sh] ERROR: ROS 2 Humble was not found at /opt/ros/humble." >&2
    exit 1
fi
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID}
export FREE_MAP_NAME=${FREE_MAP_NAME}
if [ -n "${AUTOWARE_ROOT:-}" ] && [ -f "${AUTOWARE_ROOT}/install/local_setup.bash" ]; then
    source "${AUTOWARE_ROOT}/install/local_setup.bash"
else
    echo "[start_ros2.sh] WARNING: AUTOWARE_ROOT is not set to a workspace with install/local_setup.bash" >&2
fi

if [[ ${FREE_MAP_NAME} == *fsm_lab* ]]
then
    if [ -n "${OP_ROS_PLUGINS_ROOT:-}" ] && [ -f "${OP_ROS_PLUGINS_ROOT}/install/local_setup.bash" ]; then
        source "${OP_ROS_PLUGINS_ROOT}/install/local_setup.bash"
    else
        echo "[start_ros2.sh] WARNING: OP_ROS_PLUGINS_ROOT is missing; carla_pointcloud/op_fix2pose may be unavailable." >&2
    fi
    exec ros2 launch "${AUTOWARE_CARLA_LAUNCH_ROOT}/carla_simulator_fsm_lab.launch.xml" map_path:="${MAP_PATH}" vehicle_model:=sample_vehicle sensor_model:=carla_sensor_kit gnss_enabled:="${MMRHP_ENABLE_CARLA_GNSS:-false}"
else
    exec ros2 launch "${AUTOWARE_CARLA_LAUNCH_ROOT}/carla_simulator_carla.launch.xml" map_path:="${MAP_PATH}" vehicle_model:=sample_vehicle sensor_model:=carla_sensor_kit
fi
# $SHELL
