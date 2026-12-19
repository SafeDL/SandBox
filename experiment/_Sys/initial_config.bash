_MMRHP_SYS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MMRHP_ROOT="$(cd "${_MMRHP_SYS_DIR}/../.." && pwd)"
export OP_BRIDGE_ROOT="${OP_BRIDGE_ROOT:-${MMRHP_ROOT}/external/op_bridge}"

_mmrhp_first_dir() {
	for candidate in "$@"; do
		if [ -n "$candidate" ] && [ -d "$candidate" ]; then
			printf '%s\n' "$candidate"
			return 0
		fi
	done
	return 1
}

_mmrhp_first_file_parent() {
	for candidate in "$@"; do
		if [ -n "$candidate" ] && [ -f "$candidate" ]; then
			dirname "$(dirname "$candidate")"
			return 0
		fi
	done
	return 1
}

export CARLA_ROOT="${CARLA_ROOT:-${CARLA_UE4_ROOT:-$(_mmrhp_first_dir "$HOME/Carla/carla" 2>/dev/null || true)}}"
if [ -n "${CARLA_ROOT:-}" ]; then
	export CARLA_UE4_ROOT="${CARLA_UE4_ROOT:-${CARLA_ROOT}}"
fi
export AUTOWARE_ROOT="${AUTOWARE_ROOT:-$(_mmrhp_first_file_parent "$HOME/autoware/install/setup.bash" 2>/dev/null || true)}"
export SCENARIO_RUNNER_ROOT="${SCENARIO_RUNNER_ROOT:-$(_mmrhp_first_dir "${MMRHP_ROOT}/external/op_carla/scenario_runner" "${MMRHP_ROOT}/external/scenario_runner" "$HOME/Workspace/Carla/op_carla/scenario_runner" "$HOME/Carla/op_carla/scenario_runner" "$HOME/op_carla/scenario_runner" "$HOME/SafeBenchHK/SafeBenchHK/TCP/scenario_runner" "$HOME/VLA/Bench2Drive/scenario_runner" 2>/dev/null || true)}"
export OP_ROS_PLUGINS_ROOT="${OP_ROS_PLUGINS_ROOT:-$(_mmrhp_first_file_parent "${MMRHP_ROOT}/external/op_ros_plugins/install/setup.bash" "$HOME/Carla/carla-ros-bridge/install/setup.bash" 2>/dev/null || true)}"
export OP_AGENT_ROOT="${OP_AGENT_ROOT:-${MMRHP_ROOT}/external/op_agent}"
export MMRHP_PYTHON="${MMRHP_PYTHON:-$(command -v python3 2>/dev/null || true)}"
export MMRHP_PYTHON="${MMRHP_PYTHON:-/usr/bin/python3}"
if [ ! -x "$MMRHP_PYTHON" ]; then
	export MMRHP_PYTHON="$(command -v python3)"
fi
_MMRHP_PY_VERSION="$("$MMRHP_PYTHON" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>/dev/null || true)"
_MMRHP_CPYTHON_TAG="$("$MMRHP_PYTHON" -c 'import sys; print(f"cpython-{sys.version_info.major}{sys.version_info.minor}")' 2>/dev/null || true)"
_MMRHP_CARLA_API_PATH=""
_MMRHP_CARLA_WHEEL=""
_MMRHP_CARLA_INSTALLED="$("$MMRHP_PYTHON" -c 'import carla, sys; sys.exit(0 if hasattr(carla, "Client") else 1)' >/dev/null 2>&1 && printf '1' || true)"
if [ -n "${CARLA_ROOT:-}" ] && [ -z "$_MMRHP_CARLA_INSTALLED" ] && [ -n "$_MMRHP_PY_VERSION" ]; then
	for candidate in "${CARLA_ROOT}"/PythonAPI/carla/dist/carla-*"-py${_MMRHP_PY_VERSION}-linux-x86_64.egg"; do
		if [ -f "$candidate" ]; then
			_MMRHP_CARLA_API_PATH="$candidate"
			break
		fi
	done
fi
if [ -n "${CARLA_ROOT:-}" ] && [ -z "$_MMRHP_CARLA_INSTALLED" ] && [ -z "$_MMRHP_CARLA_API_PATH" ] && [ -n "$_MMRHP_CPYTHON_TAG" ]; then
	for candidate in "${CARLA_ROOT}"/PythonAPI/carla/build/lib.*-"${_MMRHP_CPYTHON_TAG}"; do
		if [ -d "$candidate" ]; then
			_MMRHP_CARLA_API_PATH="$candidate"
			break
		fi
	done
fi
if [ -n "${CARLA_ROOT:-}" ] && [ -z "$_MMRHP_CARLA_INSTALLED" ] && [ -z "$_MMRHP_CARLA_API_PATH" ] && [ -n "$_MMRHP_CPYTHON_TAG" ]; then
	for candidate in "${CARLA_ROOT}"/PythonAPI/carla/dist/carla-*"-cp${_MMRHP_CPYTHON_TAG#cpython-}-cp${_MMRHP_CPYTHON_TAG#cpython-}"*.whl; do
		if [ -f "$candidate" ]; then
			_MMRHP_CARLA_WHEEL="$candidate"
			break
		fi
	done
fi

export SIMULATOR_LOCAL_HOST="localhost"
export SIMULATOR_PORT="2000"
export TRAFFIC_MANAGER_PORT="8000"
export TEAM_AGENT="${TEAM_AGENT:-${MMRHP_ROOT}/experiment/_Sys/car/test_ego_vehicle_initializer2.py}"
export PYTHONPATH="${_MMRHP_CARLA_API_PATH:+${_MMRHP_CARLA_API_PATH}:}${CARLA_ROOT}/PythonAPI:${CARLA_ROOT}/PythonAPI/util:${CARLA_ROOT}/PythonAPI/carla:${CARLA_ROOT}/PythonAPI/carla/agents:${SCENARIO_RUNNER_ROOT}:${OP_BRIDGE_ROOT}:${PYTHONPATH}"
export AGENT_FRAME_RATE="20"
export REMOTE_CONNECTION="False"
# Autonomous actor default role_name and type
export AGENT_ROLE_NAME="pygame_adtruck"
export AGENT_MODEL_TYPE="vehicle.tesla.model3"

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

if [ -f /opt/ros/humble/setup.bash ]; then
	source /opt/ros/humble/setup.bash
else
	echo "[initial_config] WARNING: /opt/ros/humble/setup.bash not found" >&2
fi
export ROS_DOMAIN_ID=46

# Prefer CycloneDDS and keep DDS traffic local-only (no LAN multicast).
# This avoids some setups where `ROS_LOCALHOST_ONLY=1` breaks startup.
export RMW_IMPLEMENTATION=${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}

export MMRHP_CYCLONEDDS_LOCAL_ONLY=${MMRHP_CYCLONEDDS_LOCAL_ONLY:-1}
if [ "${MMRHP_CYCLONEDDS_LOCAL_ONLY}" = "1" ]; then
	export CYCLONEDDS_URI="file://${_MMRHP_SYS_DIR}/config/cyclonedds_local_only.xml"
fi

if [ -n "${AUTOWARE_ROOT:-}" ] && [ -f "${AUTOWARE_ROOT}/install/setup.bash" ]; then
	source "${AUTOWARE_ROOT}/install/setup.bash"
else
	echo "[initial_config] WARNING: AUTOWARE_ROOT is not set to a workspace with install/setup.bash" >&2
fi

if [ -n "${OP_ROS_PLUGINS_ROOT:-}" ] && [ -f "${OP_ROS_PLUGINS_ROOT}/install/setup.bash" ]; then
	source "${OP_ROS_PLUGINS_ROOT}/install/setup.bash"
else
	echo "[initial_config] WARNING: OP_ROS_PLUGINS_ROOT is not set to a workspace with install/setup.bash" >&2
fi

if [ -n "${CARLA_ROOT:-}" ] && [ -z "$_MMRHP_CARLA_INSTALLED" ] && [ -z "$_MMRHP_CARLA_API_PATH" ]; then
	if [ -n "$_MMRHP_CARLA_WHEEL" ]; then
		echo "[initial_config] WARNING: found CARLA wheel ${_MMRHP_CARLA_WHEEL}, but wheels with libcarla must be installed or unpacked before import." >&2
	else
		echo "[initial_config] WARNING: no importable CARLA Python API matching ${MMRHP_PYTHON} (${_MMRHP_PY_VERSION}) under ${CARLA_ROOT}/PythonAPI/carla" >&2
	fi
fi

# export ROS_LOCALHOST_ONLY=1
