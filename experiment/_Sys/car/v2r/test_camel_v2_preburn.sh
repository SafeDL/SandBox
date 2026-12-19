#!/bin/bash

# Compile and validate the complete MMRHP -> CAMEL V2 path without uploading to
# either board and without opening a physical serial port. The ROS integration
# test uses a temporary PTY as a fake Mega.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
PC_DIR="${SCRIPT_DIR}/pc"
ARDUINO_CLI="${REPO_ROOT}/external/CAMEL/tools/arduino/bin/arduino-cli"
NANO_SKETCH="${REPO_ROOT}/external/CAMEL/firmware/vehicle-controller/vehicle_bench_integration"
MEGA_SKETCH_FILE="${MMRHP_CAMEL_MEGA_SKETCH:-${REPO_ROOT}/external/CAMEL/firmware/mega-bridge/Mega_TX2nano/Mega_TX2nano.ino}"
MEGA_SKETCH="$(dirname "${MEGA_SKETCH_FILE}")"
BUILD_ROOT="$(mktemp -d /tmp/mmrhp-camel-preburn.XXXXXX)"
export MMRHP_CAMEL_MEGA_SKETCH="${MEGA_SKETCH_FILE}"

export PYTHONPATH="${PYTHONPATH:-}"
set +u
source "${REPO_ROOT}/experiment/_Sys/initial_config.bash"
set -u

echo "[preburn] Python protocol/mapping tests and ROS 2 PTY integration"
(
    cd "${PC_DIR}"
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "${MMRHP_PYTHON:-python3}" -m pytest -q \
        test/test_camel_v2_protocol.py \
        test/test_camel_v2_mapping.py \
        test/test_camel_v2_runtime.py \
        test/test_camel_v2_raised_chain_test.py \
        test/test_camel_v2_steering_calibration.py \
        test/test_camel_v2_node_pty.py
)

echo "[preburn] Configuration and RF contract"
"${MMRHP_PYTHON:-python3}" "${PC_DIR}/camel_v2_preflight.py"

echo "[preburn] ROS 2 node import"
PYTHONPATH="${PC_DIR}:${PYTHONPATH:-}" \
    "${MMRHP_PYTHON:-python3}" -c "import camel_v2_control_publisher; print('ROS node import PASS')"

echo "[preburn] Compile RF-NANO firmware (no upload)"
"${ARDUINO_CLI}" compile \
    --fqbn arduino:avr:nano \
    --build-path "${BUILD_ROOT}/nano" \
    "${NANO_SKETCH}"

echo "[preburn] Compile Mega bridge firmware (no upload)"
"${ARDUINO_CLI}" compile \
    --fqbn arduino:avr:mega \
    --build-path "${BUILD_ROOT}/mega" \
    "${MEGA_SKETCH}"

echo "[preburn] PASS: no firmware was uploaded and no physical serial port was opened"
echo "[preburn] Build artifacts: ${BUILD_ROOT}"
