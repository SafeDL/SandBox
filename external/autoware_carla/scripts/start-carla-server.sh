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

CARLA_ROOT="${CARLA_ROOT:-${CARLA_UE4_ROOT:-${HOME}/Carla/carla}}"
CARLA_PROJECT="${CARLA_PROJECT:-${CARLA_ROOT}/Unreal/CarlaUE4/CarlaUE4.uproject}"

if [[ -n "${CARLA_EDITOR:-}" ]]; then
    editor_candidates=("${CARLA_EDITOR}")
else
    editor_candidates=()
    if [[ -n "${UE4_ROOT:-}" ]]; then
        editor_candidates+=(
            "${UE4_ROOT}/Engine/Binaries/Linux/UE4Editor"
            "${UE4_ROOT}/Engine/Binaries/Linux/UnrealEditor"
        )
    fi
    editor_candidates+=(
        "${HOME}/UnrealEngine/UnrealEngine_4.26/Engine/Binaries/Linux/UE4Editor"
        "${HOME}/UnrealEngine/Engine/Binaries/Linux/UE4Editor"
        "${HOME}/UnrealEngine/Engine/Binaries/Linux/UnrealEditor"
    )
fi

resolved_editor=""
for candidate in "${editor_candidates[@]}"; do
    if [[ -x "${candidate}" ]]; then
        resolved_editor="${candidate}"
        break
    fi
done

if [[ -z "${resolved_editor}" ]]; then
    echo "[start-carla-server] ERROR: no executable Unreal Editor was found." >&2
    printf '[start-carla-server] Checked: %s\n' "${editor_candidates[@]}" >&2
    echo "[start-carla-server] Set CARLA_EDITOR or UE4_ROOT in environment.local." >&2
    exit 1
fi

if [[ ! -f "${CARLA_PROJECT}" ]]; then
    echo "[start-carla-server] ERROR: CARLA project was not found: ${CARLA_PROJECT}" >&2
    echo "[start-carla-server] Set CARLA_ROOT or CARLA_PROJECT in environment.local." >&2
    exit 1
fi

echo "[start-carla-server] MMRHP_ROOT=${MMRHP_ROOT}"
echo "[start-carla-server] CARLA_ROOT=${CARLA_ROOT}"
echo "[start-carla-server] CARLA_EDITOR=${resolved_editor}"
echo "[start-carla-server] CARLA_PROJECT=${CARLA_PROJECT}"

if [[ "${MMRHP_VALIDATE_ONLY:-0}" == "1" ]]; then
    echo "[start-carla-server] Validation passed; CARLA was not launched."
    exit 0
fi

editor_args=("${CARLA_PROJECT}")
if [[ -n "${CARLA_RHI_ARG:--vulkan}" ]]; then
    editor_args+=("${CARLA_RHI_ARG:--vulkan}")
fi
editor_args+=("$@")

exec "${resolved_editor}" "${editor_args[@]}"
