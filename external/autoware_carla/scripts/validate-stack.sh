#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

MMRHP_VALIDATE_ONLY=1 "${SCRIPT_DIR}/start-carla-server.sh"
MMRHP_VALIDATE_ONLY=1 "${SCRIPT_DIR}/start-autoware-carla.sh"

echo "[validate-stack] Town10HD CARLA + Autoware stack validation passed."
