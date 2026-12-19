#!/bin/bash

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Ensure logs directory exists (fixed to script dir, independent from cwd)
mkdir -p "${SCRIPT_DIR}/logs"

ts=$(date +%Y-%m-%d_%H-%M-%S)
log_file="${SCRIPT_DIR}/logs/log_memory_guard_${ts}.log"
exec > >(tee -a "$log_file") 2>&1

main_pid=""

cleanup() {
    local status=$?
    trap - SIGINT SIGTERM EXIT

    echo "[run_memory_guard.sh] Terminating process group..."
    if [[ -n "${main_pid}" ]]; then
        kill -TERM -- "-${main_pid}" 2>/dev/null || true
        for _ in {1..50}; do
            sleep 0.1
            if ! kill -0 "${main_pid}" 2>/dev/null; then
                break
            fi
        done
        kill -KILL -- "-${main_pid}" 2>/dev/null || true
    fi
    echo "[run_memory_guard.sh] Cleanup complete."
    exit "$status"
}

trap cleanup SIGINT SIGTERM EXIT

# Run memory guard (args are passed through)
# Examples:
#   ./run_memory_guard.sh --min-available-gb 4 --min-available-ratio 0.08
#   ./run_memory_guard.sh --no-kill --interval 1

setsid python3 "${SCRIPT_DIR}/tools/memory_guard.py" "$@" &
main_pid=$!
wait "$main_pid"
