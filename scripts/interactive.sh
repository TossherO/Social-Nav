#!/usr/bin/env bash
# 通用交互入口，以及本车观察、执行和部署检查的预设。
set -eo pipefail
case "${1:-}" in
  ''|-h|--help)
    cat <<'HELP'
bash scripts/interactive.sh observe                         RViz 选点与规划
bash scripts/interactive.sh observe --agent-observations    Agent 长程任务
bash scripts/interactive.sh observe --t2-backend reid       T2 行人跟随
bash scripts/interactive.sh observe --agent-seating         T3 桌边停靠

以上观察命令不连接底盘。T2 和 T3 可同时启用。使用 observe --help 查看楼层、权重和其他后端。
执行准备与授权见 execute --help，部署自检用 preflight。录包选点用 --bag 文件 --output 新目录。
完整回放选项见 python -B -m runtime.interactive --help。
HELP
    exit 0 ;;
  observe|execute|preflight) ;;
  *)
    source "$(dirname -- "${BASH_SOURCE[0]}")/../perception/scripts/ros1_env.sh"
    exec "${SOCIAL_NAV_PYTHON:-python}" -B -m runtime.interactive "$@"
    ;;
esac
SOCIAL_NAV_LOCAL_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SOCIAL_NAV_LOCAL_ROOT"
SOCIAL_NAV_LAUNCH_KIND="${1:-}"
if [[ $# -gt 0 ]]; then shift; fi
if [[ "$SOCIAL_NAV_LAUNCH_KIND" == preflight && $# -gt 0 ]]; then
  if [[ $# == 1 && "$1" == --help ]]; then
    printf '%s\n' '用法：bash scripts/interactive.sh preflight' '只读检查地图、ROS、RViz、原生库与 GPU，不连接底盘。'
    exit 0
  fi
  echo '此检查入口不接受其他参数。' >&2
  exit 2
fi

SOCIAL_NAV_AGENT_OBSERVATIONS=0
SOCIAL_NAV_AGENT_FOLLOW_CANDIDATES=0
SOCIAL_NAV_T2_BACKEND=''
SOCIAL_NAV_T2_REID_WEIGHTS=''
SOCIAL_NAV_AGENT_SEATING=0
SOCIAL_NAV_AGENT_EXECUTION=0
SOCIAL_NAV_TRACE_TIMING=0
SOCIAL_NAV_CANTEEN_ROUTE=0
SOCIAL_NAV_AGENT_FLOOR=''
SOCIAL_NAV_INITIAL_Z=''
SOCIAL_NAV_PEDESTRIAN_POLICY=''
SOCIAL_NAV_INITIAL_Z_SET=0
SOCIAL_NAV_MODE_ARG=''
SOCIAL_NAV_LAUNCH_CONFIG=navigation/commissioning/interactive.yaml
while [[ $# -gt 0 ]]; do
  case "$1" in
    --agent-observations) SOCIAL_NAV_AGENT_OBSERVATIONS=1 ;;
    --agent-follow-candidates) SOCIAL_NAV_AGENT_FOLLOW_CANDIDATES=1 ;;
    --t2-backend)
      if [[ $# -lt 2 || -n "$SOCIAL_NAV_T2_BACKEND" || ( "$2" != dspark && "$2" != hosted && "$2" != reid ) ]]; then echo '--t2-backend 仅接受 dspark、hosted 或 reid。' >&2; exit 2; fi
      SOCIAL_NAV_T2_BACKEND="$2"; shift ;;
    --t2-reid-weights)
      if [[ $# -lt 2 || -n "$SOCIAL_NAV_T2_REID_WEIGHTS" || -z "$2" || "$2" == --* ]]; then echo '--t2-reid-weights 需要一个本地 .onnx 或 .engine 路径且只能指定一次。' >&2; exit 2; fi
      SOCIAL_NAV_T2_REID_WEIGHTS="$2"; shift ;;
    --agent-seating) SOCIAL_NAV_AGENT_SEATING=1 ;;
    --agent-execution) SOCIAL_NAV_AGENT_EXECUTION=1 ;;
    --pedestrian-policy)
      if [[ $# -lt 2 || ( "$2" != transit && "$2" != interaction ) ]]; then echo '--pedestrian-policy 仅接受 transit 或 interaction。' >&2; exit 2; fi
      SOCIAL_NAV_PEDESTRIAN_POLICY="$2"; shift ;;
    --trace-timing) SOCIAL_NAV_TRACE_TIMING=1 ;;
    --canteen-route) SOCIAL_NAV_CANTEEN_ROUTE=1 ;;
    --floor)
      if [[ $# -lt 2 || -n "$SOCIAL_NAV_AGENT_FLOOR" || ( "$2" != floor1 && "$2" != floor2 ) ]]; then echo '--floor 仅接受 floor1 或 floor2，且只能指定一次。' >&2; exit 2; fi
      SOCIAL_NAV_AGENT_FLOOR="$2"; shift ;;
    --initial-z)
      if [[ $# -lt 2 || "$SOCIAL_NAV_INITIAL_Z_SET" == 1 || -z "$2" ]]; then echo '--initial-z 需要一个高度值且只能指定一次。' >&2; exit 2; fi
      SOCIAL_NAV_INITIAL_Z="$2"; SOCIAL_NAV_INITIAL_Z_SET=1; shift ;;
    --initial-z=*)
      if [[ "$SOCIAL_NAV_INITIAL_Z_SET" == 1 || -z "${1#--initial-z=}" ]]; then echo '--initial-z 需要一个高度值且只能指定一次。' >&2; exit 2; fi
      SOCIAL_NAV_INITIAL_Z="${1#--initial-z=}"; SOCIAL_NAV_INITIAL_Z_SET=1 ;;
    *)
      if [[ -z "$SOCIAL_NAV_MODE_ARG" ]]; then SOCIAL_NAV_MODE_ARG="$1"
      else echo '参数过多，请使用 --help 查看用法。' >&2; exit 2; fi ;;
  esac
  shift
done
if [[ "$SOCIAL_NAV_MODE_ARG" == --help ]]; then
  if [[ "$SOCIAL_NAV_LAUNCH_KIND" == execute ]]; then
    printf '%s\n' 'bash scripts/interactive.sh execute [--dry-run|--check|--execute] [--agent-execution]' \
      '默认只打印命令。--check 核对车辆档案及所选地图，无法验证实际制动或失联停车。' \
      '--execute 启动实机会话，仍需单独人工使能。允许 Agent 提交目标须显式加 --agent-execution。'
  else
    printf '%s\n' 'bash scripts/interactive.sh observe [--dry-run]' '先启动传感器。观察会话只规划，不连接底盘。'
  fi
  printf '%s\n' '默认在 RViz 选点。可加 --floor floor1|floor2、--initial-z 米、--trace-timing。食堂路线可加 --canteen-route。行人避让可选 --pedestrian-policy transit|interaction。' \
    '使用 --agent-observations 提供长程任务观察。以下选项会自动准备所需观察，可组合使用。' \
    '  T2  --t2-backend reid|dspark|hosted 或 --agent-follow-candidates 使用本机配置' \
    '      reid 可用 --t2-reid-weights 指定本机 .onnx 或 .engine 权重' \
    '  T3  --agent-seating'
  exit 0
fi
case "$SOCIAL_NAV_LAUNCH_KIND" in
  observe)
    SOCIAL_NAV_LAUNCH_MODE="${SOCIAL_NAV_MODE_ARG:---start}"
    case "$SOCIAL_NAV_LAUNCH_MODE" in
      --start|--dry-run) ;;
      *) echo '观察入口只支持 --help 或 --dry-run。' >&2; exit 2;;
    esac
    SOCIAL_NAV_LAUNCH_OUTPUT=live_observation
    ;;
  execute)
    SOCIAL_NAV_LAUNCH_MODE="${SOCIAL_NAV_MODE_ARG:---dry-run}"
    case "$SOCIAL_NAV_LAUNCH_MODE" in
      --dry-run|--check|--execute) ;;
      *) echo '执行入口只支持 --help、--dry-run、--check 或 --execute。' >&2; exit 2;;
    esac
    SOCIAL_NAV_LAUNCH_OUTPUT=live_execution
    ;;
  preflight) SOCIAL_NAV_LAUNCH_MODE=--check ;;
esac

if [[ "$SOCIAL_NAV_AGENT_FLOOR" == floor1 ]]; then
  SOCIAL_NAV_LAUNCH_CONFIG=navigation/commissioning/interactive_floor1.yaml
fi

# Keep the wheelchair's existing local activation when present. An explicitly
# selected Python works on other machines without creating an artificial file.
SOCIAL_NAV_REQUESTED_PYTHON="${SOCIAL_NAV_PYTHON:-}"
if [[ "$SOCIAL_NAV_LAUNCH_MODE" != --dry-run && -f outputs/runtime/environment/activate.sh ]]; then
  source outputs/runtime/environment/activate.sh
fi
if [[ -n "$SOCIAL_NAV_REQUESTED_PYTHON" ]]; then
  SOCIAL_NAV_LAUNCH_PYTHON="$SOCIAL_NAV_REQUESTED_PYTHON"
elif [[ -n "${SOCIAL_NAV_PYTHON:-}" ]]; then
  SOCIAL_NAV_LAUNCH_PYTHON="$SOCIAL_NAV_PYTHON"
elif [[ -x /home/tl/miniconda3/envs/social-nav-runtime/bin/python ]]; then
  SOCIAL_NAV_LAUNCH_PYTHON=/home/tl/miniconda3/envs/social-nav-runtime/bin/python
else
  SOCIAL_NAV_LAUNCH_PYTHON=python
fi
if [[ "$SOCIAL_NAV_LAUNCH_MODE" != --dry-run && ! -f outputs/runtime/environment/activate.sh ]]; then
  echo '未找到本机 activate.sh，使用当前环境和所选 Python。' >&2
fi

if [[ "$SOCIAL_NAV_LAUNCH_KIND" == preflight ]]; then
  source perception/scripts/ros1_env.sh
  exec "$SOCIAL_NAV_LAUNCH_PYTHON" -B -m runtime.preflight \
    --config "$SOCIAL_NAV_LAUNCH_CONFIG" --gpu "${GPU_ID:-0}"
fi

source navigation/commissioning/performance.env
SOCIAL_NAV_SESSION_DIR="outputs/navigation/$SOCIAL_NAV_LAUNCH_OUTPUT/$(date +%Y%m%d_%H%M%S_%N)"
SOCIAL_NAV_LAUNCH_COMMAND=(taskset -c "$SOCIAL_NAV_COMMISSIONING_CPU_LIST" "$SOCIAL_NAV_LAUNCH_PYTHON" -B -m runtime.interactive
  --live --gpu "${GPU_ID:-0}" --config "$SOCIAL_NAV_LAUNCH_CONFIG"
  --environment-window-m "$SOCIAL_NAV_COMMISSIONING_WINDOW_M"
  --roll-gravity-deg "$SOCIAL_NAV_COMMISSIONING_ROLL_GRAVITY_DEG"
  --vehicle-profile configs/wheelchair_vehicle.yaml)
if [[ -n "$SOCIAL_NAV_T2_BACKEND" ]]; then SOCIAL_NAV_AGENT_FOLLOW_CANDIDATES=1; fi
if [[ "$SOCIAL_NAV_AGENT_EXECUTION" == 1 && "$SOCIAL_NAV_LAUNCH_KIND" != execute ]]; then
  echo '--agent-execution 只适用于 execute。' >&2
  exit 2
fi
if [[ -n "$SOCIAL_NAV_T2_REID_WEIGHTS" && ( "$SOCIAL_NAV_AGENT_FOLLOW_CANDIDATES" != 1 ||
      ( -n "$SOCIAL_NAV_T2_BACKEND" && "$SOCIAL_NAV_T2_BACKEND" != reid ) ) ]]; then
  echo '--t2-reid-weights 要求启用跟随并使用 reid 后端。' >&2
  exit 2
fi
if ((SOCIAL_NAV_AGENT_OBSERVATIONS || SOCIAL_NAV_AGENT_FOLLOW_CANDIDATES || SOCIAL_NAV_AGENT_SEATING || SOCIAL_NAV_AGENT_EXECUTION)); then
  SOCIAL_NAV_LAUNCH_COMMAND+=(--agent-observations)
fi
if ((SOCIAL_NAV_AGENT_FOLLOW_CANDIDATES)); then
  SOCIAL_NAV_LAUNCH_COMMAND+=(--agent-follow-candidates)
  if [[ -n "$SOCIAL_NAV_T2_BACKEND" ]]; then SOCIAL_NAV_LAUNCH_COMMAND+=(--t2-backend "$SOCIAL_NAV_T2_BACKEND"); fi
  if [[ -n "$SOCIAL_NAV_T2_REID_WEIGHTS" ]]; then SOCIAL_NAV_LAUNCH_COMMAND+=(--t2-reid-weights "$SOCIAL_NAV_T2_REID_WEIGHTS"); fi
  if [[ "$SOCIAL_NAV_T2_BACKEND" != reid ]]; then SOCIAL_NAV_LAUNCH_COMMAND+=(--t2-jpeg-quality 80); fi
fi
if [[ -n "$SOCIAL_NAV_PEDESTRIAN_POLICY" ]]; then
  SOCIAL_NAV_LAUNCH_COMMAND+=(--pedestrian-policy "$SOCIAL_NAV_PEDESTRIAN_POLICY")
fi
if ((SOCIAL_NAV_AGENT_SEATING)); then SOCIAL_NAV_LAUNCH_COMMAND+=(--agent-seating); fi
if ((SOCIAL_NAV_AGENT_EXECUTION)); then SOCIAL_NAV_LAUNCH_COMMAND+=(--agent-execution); fi
if ((SOCIAL_NAV_CANTEEN_ROUTE)); then SOCIAL_NAV_LAUNCH_COMMAND+=(--canteen-route); fi
if [[ "$SOCIAL_NAV_TRACE_TIMING" == 1 ]]; then
  SOCIAL_NAV_LAUNCH_COMMAND+=(--trace-timing)
fi
if [[ -n "$SOCIAL_NAV_INITIAL_Z" ]]; then
  SOCIAL_NAV_LAUNCH_COMMAND+=(--initial-z "$SOCIAL_NAV_INITIAL_Z")
fi
if [[ "$SOCIAL_NAV_LAUNCH_KIND" == execute ]]; then
  SOCIAL_NAV_LAUNCH_COMMAND+=(--execute --chassis-port /dev/serial/by-id/usb-Silicon_Labs_CP2102_USB_to_UART_Bridge_Controller_0001-if00-port0)
fi
SOCIAL_NAV_LAUNCH_COMMAND+=(--output "$SOCIAL_NAV_SESSION_DIR")
if [[ "$SOCIAL_NAV_LAUNCH_MODE" == --dry-run ]]; then
  printf '%q ' "${SOCIAL_NAV_LAUNCH_COMMAND[@]}"; printf '\n'; exit 0
fi

if [[ "$SOCIAL_NAV_LAUNCH_KIND" == execute ]]; then
  "$SOCIAL_NAV_LAUNCH_PYTHON" -B - "$SOCIAL_NAV_LAUNCH_CONFIG" "$SOCIAL_NAV_AGENT_FLOOR" <<'PY'
import sys
from pathlib import Path
import yaml
from runtime.interactive import motion_selection, session_inputs
from navigation.control.vehicle import load_vehicle_profile
from navigation.planning.motion import load_motion_config
try:
    scene = yaml.safe_load(Path(sys.argv[1]).read_text())
    asset = None
    if sys.argv[2] == 'floor1' or 'no_long_obstacle_regions' in scene or 'ground_adjustment_regions' in scene:
        scene, asset, _ = session_inputs(sys.argv[1])
        if asset.ground_adjustment_polygons:
            print(f'地面高度补偿已登记 {len(asset.ground_adjustment_polygons)} 处，覆盖 {(asset.ground_adjustment_labels > 0).sum()} 个实测空闲格。')
    if sys.argv[2] == 'floor1':
        from decision.agent.passage_site import PASSAGE_IDS
        if not asset.ramp_polygons:
            raise ValueError('室内外场景缺少坡道区域登记 ramp_regions')
        if len(asset.passage_keepout_segments) != len(PASSAGE_IDS):
            raise ValueError('室内外地图缺少北门或路口 1 凸起的人工通行标注')
        print(f'室内外地图与标注核对通过，已加载 {len(asset.ramp_polygons)} 个坡道区域，北门和路口 1 凸起均由人工通行。')
        if asset.parking_polygons:
            print(f'停车区已登记 {len(asset.parking_polygons)} 处，可复核占据 {asset.parking_mask.sum()} 格。')
    if asset is not None and asset.no_long_obstacle_polygons:
        print(f'已登记 {len(asset.no_long_obstacle_polygons)} 处禁止长时占据区域，覆盖 {asset.no_long_obstacle_mask.sum()} 格。')
    path, profile = motion_selection(scene)
    load_vehicle_profile('configs/wheelchair_vehicle.yaml',
        load_motion_config(path, profile=profile, live=True), require_execution=True)
except (ValueError, KeyError, OSError) as error:
    raise SystemExit('执行准备未通过：'+str(error)+'。未启动 ROS、GPU 计算或底盘串口。')
print('车辆档案检查通过；实际执行仍需现场准备与单独人工使能。')
PY
  if [[ "$SOCIAL_NAV_LAUNCH_MODE" == --check ]]; then exit 0; fi
fi

source perception/scripts/ros1_env.sh
# Both live presets require a real-time ROS master; a stale bag clock must not
# be interpreted as a live sensor clock.
"$SOCIAL_NAV_LAUNCH_PYTHON" -B - <<'PY'
import rosgraph
master=rosgraph.Master('/social_nav_live_start')
try:
    master.getPid()
except Exception as error:
    raise SystemExit('未连接 ROS master，请先运行 bash perception/capture/start_sensors.sh。') from error
try:
    simulated=master.getParam('/use_sim_time')
except rosgraph.MasterError:
    simulated=False
if simulated:
    raise SystemExit('当前 master 启用了 /use_sim_time，请使用真实传感器会话后再启动。')
PY
printf '%s\n' "本次记录：$SOCIAL_NAV_SESSION_DIR" \
  '请在 RViz 选择轮椅当前雷达位置与朝向，然后选择目标。'
if [[ "$SOCIAL_NAV_LAUNCH_KIND" == observe ]]; then
  printf '%s\n' '本入口仅记录规划建议，不连接底盘；终端输入 q 并回车退出。'
else
  printf '%s\n' '执行会话需要单独人工使能；终端输入 q 并回车退出。'
fi
exec "${SOCIAL_NAV_LAUNCH_COMMAND[@]}"
