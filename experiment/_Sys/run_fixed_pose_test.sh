#!/bin/bash

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MMRHP_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# Load the same ROS, DDS, Python and external dependency setup as run_pub_coor.sh.
source "${SCRIPT_DIR}/initial_config.bash"

export ROS_LOG_DIR="${ROS_LOG_DIR:-${SCRIPT_DIR}/logs/ros}"
mkdir -p "$ROS_LOG_DIR"

exec "${MMRHP_PYTHON:-python3}" \
    "${SCRIPT_DIR}/tools/fixed_pose_test_publisher.py" "$@"
