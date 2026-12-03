#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
if [[ -z "${SOCIAL_NAV_PYTHON:-}" ]]; then
  editor_env="${SOCIAL_NAV_RUNTIME_ENV:-outputs/runtime/environment/activate.sh}"
  if [[ -f "$editor_env" ]]; then
    source "$editor_env"
  elif [[ -n "${SOCIAL_NAV_RUNTIME_ENV:-}" ]]; then
    echo "找不到指定的运行环境：$editor_env" >&2
    exit 2
  fi
fi
exec "${SOCIAL_NAV_PYTHON:-python3}" -B -m perception.visualization.map_editor "$@"
