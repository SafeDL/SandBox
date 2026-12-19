#!/bin/bash
# Shim: keep the same source pattern as experiment/_Sys/run_pub_coor.sh
# This file lives next to enhanced_integrated_scenario_launcher.sh.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SYS_DIR="$(cd "${SCRIPT_DIR}/../../_Sys" && pwd)"

# shellcheck disable=SC1091
source "${SYS_DIR}/initial_config.bash"
