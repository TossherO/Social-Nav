#!/usr/bin/env bash
# Capture a short CUDA timeline without changing the navigation command.
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
session="${SOCIAL_NAV_PROFILE_SESSION:-social-nav-detector}"
if [[ ! "$session" =~ ^[A-Za-z0-9_-]+$ ]]; then
  echo '采集会话名只能包含英文字母、数字、连字符和下划线。' >&2
  exit 2
fi
trigger="/tmp/social-nav-profile-${UID}-${session}"
if ! command -v nsys >/dev/null; then
  echo '未找到 Nsight Systems 的 nsys 命令。' >&2
  exit 1
fi

case "${1:-}" in
  launch)
    shift
    if [[ $# -eq 0 ]]; then
      echo 'launch 后需要指定完整启动命令，并加上 --trace-timing。' >&2
      exit 2
    fi
    output="${SOCIAL_NAV_PROFILE_DIR:-$root/outputs/performance/detector_timeline}"
    mkdir -p "$output"
    report="$output/$(date +%Y%m%d_%H%M%S_%N)"
    if ! mkdir -m 700 "$trigger"; then
      echo '此采集会话已经存在。请退出原会话或换一个 SOCIAL_NAV_PROFILE_SESSION。' >&2
      exit 1
    fi
    trap 'rm -f -- "$trigger/start" "$trigger/stop"; rmdir -- "$trigger"' EXIT
    export SOCIAL_NAV_DETECTOR_NVTX=1
    export SOCIAL_NAV_PROFILE_TRIGGER="$trigger"
    printf '时间线输出位置为 %s.nsys-rep\n' "$report"
    nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none --cuda-event-trace=false \
      --osrt-threshold=100000 --capture-range=cudaProfilerApi --capture-range-end=stop \
      --export=sqlite --output="$report" "$@"
    ;;
  start|stop)
    if [[ ! -d "$trigger" ]]; then
      echo '未找到对应采集会话，请先运行 launch。' >&2
      exit 1
    fi
    : > "$trigger/$1"
    printf '已通知检测线程执行 %s。\n' "$1"
    ;;
  *)
    printf '%s\n' '用法：bash scripts/profile_navigation.sh launch <含 --trace-timing 的启动命令>' \
      '第二个终端：bash scripts/profile_navigation.sh start' \
      '结束采集：bash scripts/profile_navigation.sh stop'
    exit 2
    ;;
esac
