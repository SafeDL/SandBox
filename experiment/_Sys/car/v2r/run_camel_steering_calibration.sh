#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SYS_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

export PYTHONPATH="${PYTHONPATH:-}"
set +u
source "${SYS_DIR}/initial_config.bash"
set -u

export PYTHONPATH="${SCRIPT_DIR}/pc:${PYTHONPATH:-}"
exec "${MMRHP_PYTHON:-python3}" \
    "${SCRIPT_DIR}/pc/camel_v2_steering_calibration.py" "$@"
