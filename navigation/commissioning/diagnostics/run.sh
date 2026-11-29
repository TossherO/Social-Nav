#!/usr/bin/env bash
set -eo pipefail
SOCIAL_NAV_DIAGNOSTICS_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$SOCIAL_NAV_DIAGNOSTICS_ROOT"

usage() {
  printf '%s\n' '用法：bash navigation/commissioning/diagnostics/run.sh <项目> [--dry-run|--execute]' \
    '  response-batch  六段低速响应。前进 0.01、0.03、0.06 m/s，倒车 0.05 m/s，左右各转 0.10 rad/s。每段发令 2 秒，段间归零并检查静止。' \
    '  silence         单次直行断发。最高 0.10 m/s，发令 1.5 秒，最长断发 0.8 秒。' \
    '  remaining       左右主动制动和前进断发，可用 --steps 选择固定工况。' \
    '  profile-gaps    前进与倒车主动归零，可用 --steps 选择固定工况。' \
    '  video-silence   单次前进断发，要求相机同时拍到车轮、地面参照和同步屏幕。' \
    '默认只打印计划。实际执行须车体停稳、座椅无人、手柄回中，场地平整且相应运动范围空旷，现场看护可直接操作物理急停。' \
    '响应批次发生安全异常时立即终止，后续工况不会执行。' \
    '断发由程序处理。不要拔 USB、关闭程序或操作手柄，出现异常时立即按物理急停。'
}

case "${1:-}" in
  ''|-h|--help)
    usage
    if [[ $# -le 1 ]]; then exit 0; fi
    exit 2
    ;;
  response-batch|silence|remaining|profile-gaps|video-silence)
    operation="$1"
    shift
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac

command=(/usr/bin/python3 -B -m)
case "$operation" in
  response-batch|silence)
    if [[ $# -gt 1 ]]; then
      printf '%s\n' '该项目只接受 --dry-run、--execute 或 --help。' >&2
      exit 2
    fi
    case "${1:-}" in
      ''|--dry-run|--execute) ;;
      -h|--help)
        usage
        exit 0
        ;;
      *)
        printf '%s\n' '该项目只接受 --dry-run、--execute 或 --help。' >&2
        exit 2
        ;;
    esac
    if [[ "$operation" == response-batch ]]; then
      command+=(navigation.control.response_probe)
      output_prefix=response
    else
      command+=(navigation.control.ground_probe --speed 0.10 --pulse-s 1.5 --silence-s 0.8)
      output_prefix=silence
    fi
    if [[ "${1:-}" == --execute ]]; then
      output="$SOCIAL_NAV_DIAGNOSTICS_ROOT/outputs/navigation/ground_probe/${output_prefix}_$(date +%Y%m%d_%H%M%S_%N)"
      command+=(--execute
        --port /dev/serial/by-id/usb-Silicon_Labs_CP2102_USB_to_UART_Bridge_Controller_0001-if00-port0
        --output "$output")
      if [[ "$operation" == silence ]]; then
        command+=(--motion)
        printf '%s\n' "本次检查记录：$output" \
          '即将检查静止与手柄中立，随后短时直行、断发观察并恢复零速。请保持物理急停看护。'
      else
        printf '%s\n' "本次批次记录：$output" \
          '即将执行六段固定低速动作。请全程保持急停看护，异常时立即停车。'
      fi
    fi
    ;;
  remaining|profile-gaps|video-silence)
    if [[ "$operation" == video-silence ]]; then
      command+=(navigation.commissioning.diagnostics.video_silence)
    else
      command+=(navigation.commissioning.diagnostics.measure "$operation")
    fi
    for arg in "$@"; do
      if [[ "$arg" == --execute ]]; then
        source perception/capture/env.sh
        source outputs/runtime/environment/mapping.sh
        break
      fi
    done
    command+=("$@")
    ;;
esac
exec "${command[@]}"
