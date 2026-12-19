#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
STACK_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
MMRHP_ROOT="$(cd -- "${STACK_ROOT}/../.." && pwd)"
export MMRHP_ROOT

ENV_FILE="${MMRHP_ENV_FILE:-${MMRHP_ROOT}/environment.local}"
if [[ -f "${ENV_FILE}" ]]; then
    set +u
    # shellcheck disable=SC1090
    source "${ENV_FILE}"
    set -u
fi

AUTOWARE_ROOT="${AUTOWARE_ROOT:-${HOME}/autoware}"
CARLA_ROOT="${CARLA_ROOT:-${CARLA_UE4_ROOT:-${HOME}/Carla/carla}}"
ROS_SETUP="${ROS_SETUP:-/opt/ros/humble/setup.bash}"
AUTOWARE_LOCAL_SETUP="${AUTOWARE_LOCAL_SETUP:-${AUTOWARE_ROOT}/install/local_setup.bash}"

CARLA_MAP="${CARLA_MAP:-Town10HD}"
MAP_PATH="${MAP_PATH:-${STACK_ROOT}/maps/${CARLA_MAP}}"
VEHICLE_MODEL="${VEHICLE_MODEL:-sample_vehicle}"
SENSOR_MODEL="${SENSOR_MODEL:-carla_sensor_kit}"
HOST="${HOST:-localhost}"
PORT="${PORT:-2000}"
TIMEOUT="${TIMEOUT:-60}"
SPAWN_POINT="${SPAWN_POINT:-None}"

export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"
export CYCLONEDDS_URI="${MMRHP_CYCLONEDDS_URI:-file://${STACK_ROOT}/config/cyclonedds.xml}"

if [[ -n "${MMRHP_CARLA_PYTHON_PATH:-}" ]]; then
    CARLA_PYTHON_PATH="${MMRHP_CARLA_PYTHON_PATH}"
elif [[ -n "${CARLA_PYTHON_PATH:-}" ]]; then
    CARLA_PYTHON_PATH="${CARLA_PYTHON_PATH}"
elif [[ -d "${HOME}/miniconda3/envs/carla0916/lib/python3.10/site-packages/carla" ]]; then
    CARLA_PYTHON_PATH="${HOME}/miniconda3/envs/carla0916/lib/python3.10/site-packages"
else
    CARLA_PYTHON_PATH=""
    for candidate in "${CARLA_ROOT}"/PythonAPI/carla/build/lib.*-cpython-310; do
        if [[ -d "${candidate}/carla" ]]; then
            CARLA_PYTHON_PATH="${candidate}"
            break
        fi
    done
fi

require_file() {
    local path="$1"
    local label="$2"
    if [[ ! -f "${path}" ]]; then
        echo "[start-autoware-carla] ERROR: missing ${label}: ${path}" >&2
        exit 1
    fi
}

require_directory() {
    local path="$1"
    local label="$2"
    if [[ ! -d "${path}" ]]; then
        echo "[start-autoware-carla] ERROR: missing ${label}: ${path}" >&2
        exit 1
    fi
}

require_file "${ROS_SETUP}" "ROS 2 setup"
require_file "${AUTOWARE_LOCAL_SETUP}" "Autoware local setup"
require_file "${STACK_ROOT}/config/cyclonedds.xml" "CycloneDDS configuration"
require_directory "${MAP_PATH}" "Autoware map directory"

for map_file in lanelet2_map.osm pointcloud_map.pcd map_projector_info.yaml; do
    require_file "${MAP_PATH}/${map_file}" "Town10HD map file"
    if LC_ALL=C head -c 200 "${MAP_PATH}/${map_file}" | grep -q 'version https://git-lfs.github.com/spec'; then
        echo "[start-autoware-carla] ERROR: ${MAP_PATH}/${map_file} is a Git LFS pointer." >&2
        echo "[start-autoware-carla] Run 'git lfs pull' from ${MMRHP_ROOT}." >&2
        exit 1
    fi
done

if [[ -z "${CARLA_PYTHON_PATH}" ]]; then
    echo "[start-autoware-carla] ERROR: no Python 3.10 CARLA package path was found." >&2
    echo "[start-autoware-carla] Set MMRHP_CARLA_PYTHON_PATH in environment.local." >&2
    exit 1
fi
require_directory "${CARLA_PYTHON_PATH}/carla" "CARLA Python package"

# Avoid reintroducing an Autoware underlay recorded by another workspace's
# setup.bash. The CARLA interface receives its Python path explicitly below.
if [[ "${MMRHP_CLEAN_ROS_ENV:-1}" == "1" ]]; then
    unset AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH PYTHONPATH LD_LIBRARY_PATH || true
fi

set +u
# shellcheck disable=SC1090
source "${ROS_SETUP}"
# shellcheck disable=SC1090
source "${AUTOWARE_LOCAL_SETUP}"
set -u

required_packages=(
    autoware_launch
    autoware_carla_interface
    autoware_raw_vehicle_cmd_converter
    carla_sensor_kit_description
    carla_sensor_kit_launch
    rmw_cyclonedds_cpp
)

for package_name in "${required_packages[@]}"; do
    if ! ros2 pkg prefix "${package_name}" >/dev/null 2>&1; then
        echo "[start-autoware-carla] ERROR: ROS package is unavailable: ${package_name}" >&2
        exit 1
    fi
done

autoware_launch_prefix="$(ros2 pkg prefix autoware_launch)"
case "${autoware_launch_prefix}" in
    "${AUTOWARE_ROOT}/install"/*) ;;
    *)
        echo "[start-autoware-carla] ERROR: autoware_launch resolved outside AUTOWARE_ROOT:" >&2
        echo "  expected under ${AUTOWARE_ROOT}/install" >&2
        echo "  resolved ${autoware_launch_prefix}" >&2
        exit 1
        ;;
esac

python_check="${MMRHP_PYTHON:-/usr/bin/python3}"
if [[ ! -x "${python_check}" ]]; then
    python_check="$(command -v python3)"
fi
PYTHONPATH="${CARLA_PYTHON_PATH}${PYTHONPATH:+:${PYTHONPATH}}" \
    "${python_check}" -c 'import carla; assert hasattr(carla, "Client")'

if [[ -d "${AUTOWARE_ROOT}/.git" && -f "${STACK_ROOT}/manifest/autoware.lock" ]]; then
    expected_commit="$(awk -F= '$1 == "commit" {print $2}' "${STACK_ROOT}/manifest/autoware.lock")"
    current_commit="$(git -C "${AUTOWARE_ROOT}" rev-parse HEAD 2>/dev/null || true)"
    if [[ -n "${expected_commit}" && -n "${current_commit}" && "${expected_commit}" != "${current_commit}" ]]; then
        echo "[start-autoware-carla] WARNING: Autoware revision differs from the tested lock." >&2
        echo "  tested  ${expected_commit}" >&2
        echo "  current ${current_commit}" >&2
    fi
fi

echo "[start-autoware-carla] MMRHP_ROOT=${MMRHP_ROOT}"
echo "[start-autoware-carla] AUTOWARE_ROOT=${AUTOWARE_ROOT}"
echo "[start-autoware-carla] CARLA_ROOT=${CARLA_ROOT}"
echo "[start-autoware-carla] CARLA_MAP=${CARLA_MAP}"
echo "[start-autoware-carla] MAP_PATH=${MAP_PATH}"
echo "[start-autoware-carla] CARLA_PYTHON_PATH=${CARLA_PYTHON_PATH}"
echo "[start-autoware-carla] HOST=${HOST} PORT=${PORT} TIMEOUT=${TIMEOUT}"
echo "[start-autoware-carla] RMW_IMPLEMENTATION=${RMW_IMPLEMENTATION}"
echo "[start-autoware-carla] CYCLONEDDS_URI=${CYCLONEDDS_URI}"
echo "[start-autoware-carla] ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0 (default)}"

if [[ "${MMRHP_VALIDATE_ONLY:-0}" == "1" ]]; then
    echo "[start-autoware-carla] Validation passed; CARLA and Autoware were not launched."
    exit 0
fi

cmd=(
    ros2 launch autoware_launch e2e_simulator.launch.xml
    "map_path:=${MAP_PATH}"
    "vehicle_model:=${VEHICLE_MODEL}"
    "sensor_model:=${SENSOR_MODEL}"
    "simulator_type:=carla"
    "carla_map:=${CARLA_MAP}"
    "carla_python_path:=${CARLA_PYTHON_PATH}"
    "spawn_point:=${SPAWN_POINT}"
    "timeout:=${TIMEOUT}"
    "host:=${HOST}"
    "port:=${PORT}"
)
cmd+=("$@")

printf '[start-autoware-carla] Command:'
printf ' %q' "${cmd[@]}"
printf '\n'

exec "${cmd[@]}"
