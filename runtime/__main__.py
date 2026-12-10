"""Direct perception/navigation; shadow by default, explicitly armed live tests optional."""
import argparse
from collections import Counter, deque
from contextlib import ExitStack
import json
import os
from pathlib import Path
import socket
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import numpy as np
import yaml

from .transport import Connection,frame_ref
from .metrics import Metrics

ROOT=Path(__file__).resolve().parents[1]


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-run',help='Existing geometry/calibration, never computed poses; execution backends use current defaults')
    p.add_argument('--bag',help='Override the recorded bag while retaining explicit algorithm parameters')
    p.add_argument('--live',action='store_true',help='Subscribe only to sensor topics at the ROS boundary')
    p.add_argument('--mode',choices=['mapping','localization','odometry'])
    p.add_argument('--lio-backend',choices=['cpu','cuda'],help='Override module CUDA default for FAST-LIO matching')
    p.add_argument('--roll-backend',choices=['cpu','cuda'],help='Override module CUDA default for ROLL; unused by pure odometry')
    p.add_argument('--roll-gravity-deg',type=float,help='Fixed-map gravity correction limit in degrees (bag default: 8)')
    p.add_argument('--deskew-backend',choices=['cpu','cuda'],help='Override module CUDA default for deskew')
    p.add_argument('--linearization-backend',choices=['cpu','cuda'],help='Experimental CUDA observation reduction; CPU by default')
    p.add_argument('--map',dest='map_directory');p.add_argument('--pose',nargs=6,type=float);p.add_argument('--pose-file')
    p.add_argument('--start',type=float);p.add_argument('--lidar-imu-calibration');p.add_argument('--camera-calibration')
    p.add_argument('--sensor-clock-group',help='Declared continuous sensor/driver clock session; never inferred from bag dates')
    p.add_argument('--sensor-session',help='Bag-bound clock-session JSON; defaults to BAG.clock.json')
    p.add_argument('--output',required=True);p.add_argument('--gpu',help='Physical visible-device selection; otherwise preserve CUDA_VISIBLE_DEVICES');p.add_argument('--duration',type=float)
    p.add_argument('--rate',type=float,default=1.);p.add_argument('--static-map');p.add_argument('--goal',nargs='+',type=float)
    p.add_argument('--replay-fixed-map', action='store_true',
                   help='Bag localization only: use the selected static map as a retrospective test fixture, including later survey observations')
    p.add_argument('--catalog',help='Fixed annotation catalog for the selected static map navigation window')
    p.add_argument('--ramp-region', action='append', dest='ramp_regions',
                   help='Semantic region ID with a ramp speed limit; repeat for more regions')
    p.add_argument('--parking-region', action='append', dest='parking_regions',
                   help='Semantic region ID with revocable vehicle occupancy; repeat for more regions')
    p.add_argument('--no-long-obstacle-region', action='append', dest='no_long_obstacle_regions',
                   help='Semantic region ID where new obstacles use ordinary retention only')
    p.add_argument('--goal-frame',default='odom');p.add_argument('--coverage');p.add_argument('--record-views',action='store_true')
    p.add_argument('--record-planning',action='store_true',help='Bounded asynchronous planning evidence: 2 Hz maps plus footprint/ground/budget failure snapshots; preserves normal map scheduling')
    p.add_argument('--trace-timing',action='store_true',help='Bounded scalar timing events, flushed at shutdown; no map/image recording or scheduling change')
    p.add_argument('--replay-live-scheduling', action='store_true',
                   help='Use live detector and map scheduling on a 1x localization bag, including Agent observations')
    p.add_argument('--record-decision-inputs',action='store_true',help='Optional VLM worker: prepare YOLO associations and freeze causal three-frame task windows; no VLM request')
    p.add_argument('--record-t2-requests',action='store_true',help='Save actual T2 requests and results locally, including RGB images')
    p.add_argument('--agent-observations',action='store_true',help='Bounded optional Agent RGB/scene outlet; no YOLO, API or chassis output')
    p.add_argument('--agent-follow-candidates',action='store_true',help='Enable optional continuous T2 follow input and candidate preparation')
    p.add_argument('--t2-backend',choices=('dspark','hosted','reid'),help='Explicit T2 decision backend; otherwise use the local override or dspark')
    p.add_argument('--t2-reid-weights',help='Local OSNet .onnx (OpenCV CPU) or .engine (TensorRT CUDA) for reid T2')
    p.add_argument('--t2-jpeg-quality',type=int,help='Optional T2 JPEG image quality (1..95)')
    p.add_argument('--t2-raw-rgb',action='store_true',help='Experimental nonexecuting T2 without 2D detection or association')
    p.add_argument('--agent-seating',action='store_true',help='Enable current RGB/lidar table-edge selection for T3')
    p.add_argument('--agent-execution',action='store_true',help='Allow owned Agent goal intents through the existing safety path; requires manual arming')
    p.add_argument('--handoff-arm-token',help=argparse.SUPPRESS)
    p.add_argument('--no-image',action='store_true',help='Compatibility flag: the core never loads YOLO; disallows optional VLM image preparation')
    p.add_argument('--runtime-config',default=str(ROOT/'configs/runtime.yaml'))
    p.add_argument('--environment-update-hz',type=float,help='Override the environment update rate without changing observation age limits')
    p.add_argument('--environment-window-m',type=float,help='Override the square local environment window in metres')
    p.add_argument('--motion-config',help='Explicit motion YAML shared by reference planning, DWA and independent safety')
    p.add_argument('--motion-profile',help='Named profile in the selected motion YAML')
    p.add_argument('--display',action='store_true',help='Publish optional RViz display topics; no core subscribes to them')
    p.add_argument('--interactive-session',action='store_true',help='Enable session status and bag pause/preview commands')
    p.add_argument('--pause-at',type=float,help='Pause an interactive bag after this many source seconds; hold at bag end')
    p.add_argument('--bag-shadow',action='store_true',help='Offer recorded-route planning review in an interactive bag')
    p.add_argument('--shadow-route-run',help='Reuse a successful fixed-map localization run for the same bag and map')
    p.add_argument('--shadow-fixed-distance',type=float,
                   help='Hold one recorded-route goal this many metres ahead per shadow activation')
    p.add_argument('--vehicle-profile',help='Explicit measured vehicle geometry, limits and protocol')
    p.add_argument('--test-person-extraction',action='store_true',
                   help='Bag only: accept all confidence scores for tracked person point extraction')
    p.add_argument('--execute',action='store_true',help='Enable supervised live hardware output; separate operator arming required')
    p.add_argument('--chassis-port',help='Exclusive serial device, only with --execute')
    p.add_argument('--commissioning-request',help='Frozen live velocity test plan; uses existing hardware arming and safety')
    p.add_argument('--commands',help='Explicit timed goal/cancel/override list for causal shadow replay')
    p.add_argument('--route',help='Source-bound recorded demonstration route JSON; bag shadow replay only')
    p.add_argument('--route-floor',help='Explicit floor selection within --route; never inferred from the elevator')
    p.add_argument('--record-scans','--record-environment-scans',action='store_true',default=None)
    p.add_argument('--no-record-scans',action='store_false',dest='record_scans')
    return p


def load_command_schedule(path):
    if path is None:
        return deque()
    entries = json.loads(Path(path).read_text())
    if not isinstance(entries, list):
        raise ValueError('Command schedule must be a list')
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {'offset_s', 'kind', 'value'}:
            raise ValueError('Command schedule requires offset_s, kind and value')
        offset = entry['offset_s']
        if type(offset) not in (int, float) or not np.isfinite(offset) or offset < 0:
            raise ValueError('Scheduled offset_s must be finite and nonnegative')
    return deque(sorted(entries, key=lambda entry: entry['offset_s']))


def _runtime_inputs(args):
    if args.replay_live_scheduling and (not args.bag or args.live or args.execute or args.rate != 1.
            or args.mode != 'localization' or args.record_scans or args.record_views or args.record_decision_inputs):
        raise ValueError('--replay-live-scheduling requires a 1x localization bag without scan or decision archives')
    if args.replay_fixed_map and (args.live or args.execute or not args.static_map):
        raise ValueError('--replay-fixed-map requires nonexecuting bag playback and --static-map')
    if args.catalog and not args.static_map:
        raise ValueError('--catalog requires --static-map')
    if args.ramp_regions and not args.static_map:
        raise ValueError('--ramp-region requires --static-map')
    if args.parking_regions and not args.static_map:
        raise ValueError('--parking-region requires --static-map')
    if args.no_long_obstacle_regions and not args.static_map:
        raise ValueError('--no-long-obstacle-region requires --static-map')
    if args.execute and (not args.live or not args.interactive_session or not args.vehicle_profile or not args.chassis_port):
        raise ValueError('--execute requires --live --interactive-session --vehicle-profile and --chassis-port')
    if args.commissioning_request is not None:
        if not (args.live and args.execute and args.interactive_session and args.mode=='localization' and
                args.map_directory and args.static_map and args.pose is not None and np.isfinite(args.pose).all()):
            raise ValueError('Commissioning requires --live --execute --interactive-session --mode localization, --map, --static-map and a confirmed --pose')
        if not args.motion_config or args.motion_profile is not None:
            raise ValueError('Commissioning requires a frozen --motion-config without --motion-profile')
        if (args.goal is not None or args.commands or args.route or args.agent_observations or args.agent_execution or
                args.agent_follow_candidates or args.agent_seating or args.source_run):
            raise ValueError('Commissioning is a dedicated fixed-map velocity test session')
    if args.agent_execution and not (args.execute and args.agent_observations):
        raise ValueError('--agent-execution requires --execute and --agent-observations')
    if args.handoff_arm_token is not None and not (args.handoff_arm_token and args.live and args.agent_execution):
        raise ValueError('--handoff-arm-token requires live Agent execution')
    if args.agent_follow_candidates and (not args.agent_observations or args.no_image):
        raise ValueError('--agent-follow-candidates requires --agent-observations and RGB input')
    if args.t2_backend and not args.agent_follow_candidates:
        raise ValueError('--t2-backend requires --agent-follow-candidates')
    if args.t2_reid_weights is not None and not args.agent_follow_candidates:
        raise ValueError('--t2-reid-weights requires --agent-follow-candidates')
    if args.t2_raw_rgb and (not args.agent_follow_candidates or args.execute or args.agent_execution):
        raise ValueError('--t2-raw-rgb requires follow candidates and nonexecuting observation')
    if args.t2_jpeg_quality is not None and (not args.agent_follow_candidates or not 1<=args.t2_jpeg_quality<=95):
        raise ValueError('--t2-jpeg-quality requires --agent-follow-candidates and quality in 1..95')
    if args.record_t2_requests and not args.agent_follow_candidates:
        raise ValueError('--record-t2-requests requires --agent-follow-candidates')
    if args.agent_follow_candidates:
        from decision.vlm.t2.hosted import follow_settings
        args.t2_backend,args.t2_reid_weights=follow_settings(args.t2_backend,weights=args.t2_reid_weights,
                                                            raw_rgb=args.t2_raw_rgb)
    if args.agent_seating and (not args.agent_observations or args.no_image or not args.live):
        raise ValueError('--agent-seating requires live agent observations with RGB')
    if args.chassis_port and not args.execute:raise ValueError('--chassis-port requires --execute')
    if args.record_decision_inputs and args.no_image:
        raise ValueError('--record-decision-inputs explicitly enables VLM image preparation; remove --no-image')
    if args.gpu is not None:os.environ['CUDA_VISIBLE_DEVICES']=str(args.gpu)
    os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
    from .config import runtime_settings
    from perception.mapping_localization.configuration import algorithm_config,DEFAULT_CALIBRATION,replay_start
    from perception.sensors.clock_session import check_time_calibration
    source=Path(args.source_run).resolve() if args.source_run else None
    run={} if source is None else json.loads((source/'run.json').read_text())
    args.start=(0. if args.live else replay_start(run)) if args.start is None else args.start
    if args.coverage is None and args.map_directory is None:
        args.coverage=run.get('association_coverage')
    if args.duration is None and source is not None and not args.live:args.duration=run.get('duration')
    mode=args.mode or run.get('mode','odometry')
    if args.replay_fixed_map and mode != 'localization':
        raise ValueError('--replay-fixed-map requires --mode localization')
    if args.live and (args.start or args.rate!=1. or args.pose_file):raise ValueError('Live input uses ROS time; bag offset/rate/pose file are not applicable')
    if args.live and mode=='localization' and args.pose is None:raise ValueError('Live map localization requires an explicit current --pose')
    if args.live and args.bag:raise ValueError('Select either bag or live input')
    if args.pause_at is not None and (not args.interactive_session or args.live or not np.isfinite(args.pause_at) or args.pause_at<0):
        raise ValueError('--pause-at requires an interactive bag and a finite nonnegative offset')
    if args.interactive_session and (args.route or args.commands):
        raise ValueError('Interactive goals cannot share a recorded route or scheduled commands')
    if args.bag_shadow and (args.live or args.execute or not args.interactive_session or
                            mode!='localization' or not args.static_map or args.goal is not None):
        raise ValueError('--bag-shadow requires an interactive fixed-map bag without hardware output or an initial goal')
    if args.shadow_route_run and not args.bag_shadow:
        raise ValueError('--shadow-route-run requires --bag-shadow')
    if args.shadow_fixed_distance is not None and (not args.bag_shadow or
            not np.isfinite(args.shadow_fixed_distance) or args.shadow_fixed_distance <= 0):
        raise ValueError('--shadow-fixed-distance requires --bag-shadow and a positive finite distance')
    if not args.live and not args.bag and not run.get('bag'):raise ValueError('Select --bag, --live or a source run with an original bag')
    if args.route and (args.live or not args.route_floor or args.goal is not None or args.commands):
        raise ValueError('--route needs a bag and --route-floor, without --goal or --commands')
    if args.route and mode!='localization':raise ValueError('Recorded mixed-route replay needs --mode localization')
    if args.route_floor and not args.route:raise ValueError('--route-floor requires --route')
    bag=None if args.live else Path(args.bag or run['bag']).expanduser().resolve()
    config,run=algorithm_config(mode=mode,source_run=source,map_directory=args.map_directory,pose=args.pose,pose_file=args.pose_file,
        bag=bag,start=args.start,calibration=args.lidar_imu_calibration,coverage=args.coverage,lio_backend=args.lio_backend,
        roll_backend=args.roll_backend,deskew_backend=args.deskew_backend,linearization_backend=args.linearization_backend)
    gravity_deg=args.roll_gravity_deg
    if gravity_deg is None and mode=='localization' and bag is not None and source is None:
        gravity_deg=8.
    if gravity_deg is not None:
        if mode!='localization' or not np.isfinite(gravity_deg) or not 0<gravity_deg<=15:
            raise ValueError('--roll-gravity-deg requires fixed-map localization and a finite value in (0,15] degrees')
        config['roll']['coverageGate']['maxGravity']=float(np.deg2rad(gravity_deg))
    if args.rate<=0:raise ValueError('Integrated timing/independent safety requires positive real-time replay rate')
    if args.goal is not None and len(args.goal) not in (2,3):raise ValueError('Goal requires x y [yaw]')
    if args.environment_update_hz is not None and (not np.isfinite(args.environment_update_hz) or not 0<args.environment_update_hz<=10):
        raise ValueError('Environment update rate must be finite and in (0,10] Hz')
    if args.environment_window_m is not None and (not np.isfinite(args.environment_window_m) or not 0<args.environment_window_m<=60):
        raise ValueError('Environment window must be finite and in (0,60] metres')
    settings=runtime_settings(args.runtime_config)
    from perception.environment.layers import load_config as environment_config
    env_config=environment_config()
    if args.test_person_extraction:
        if bag is None or args.live:
            raise ValueError('--test-person-extraction requires bag playback')
        env_config['dynamic']['min_score']=0.
    if args.environment_update_hz is not None:env_config['update_hz']=args.environment_update_hz
    if args.environment_window_m is not None:
        if args.environment_window_m<2*env_config['ground_fit_radius_m'] or args.environment_window_m/env_config['resolution']>600:
            raise ValueError('Environment window must cover ground fitting and fit within 600 cells per axis')
        env_config['window_m']=args.environment_window_m
    if (not np.isfinite([args.start,args.rate]).all() or args.start<0 or
            args.duration is not None and (not np.isfinite(args.duration) or args.duration<=0)):
        raise ValueError('Start/rate/duration must be finite with nonnegative start and positive rate/duration')
    calibration_source=Path(args.lidar_imu_calibration) if args.lidar_imu_calibration else source/'run.json' if source else DEFAULT_CALIBRATION
    timing=check_time_calibration(config,bag=bag,group=args.sensor_clock_group,session_file=args.sensor_session,
        previous=run.get('imu_time_calibration'),source_file=calibration_source)
    return source, mode, bag, config, settings, env_config, timing


def _socket_pair(handles, *args):
    first, second = socket.socketpair(*args)
    return handles.enter_context(first), handles.enter_context(second)


def _live_agent_scan_queue(args, *, archiving):
    return args.agent_observations and (args.live or args.replay_live_scheduling) and not archiving


def _close_resources(resources):
    # Stop producers before the consumers and storage they still use.
    order = ('scan_inbox', 'map_worker', 'commands', 'control', 'agent_observations', 'seating', 'follow_decision',
             'safety_telemetry', 'safety', 'reference', 'environment', 'detector', 'reader', 'journal', 'exporter',
             'planning_recorder', 'associations', 'decision_inputs', 'interactive_session', 'bag_shadow', 'display')
    reports, errors = {}, []
    for name in order:
        resource = resources.pop(name, None)
        if resource is None:
            continue
        try:
            reports[name] = resource.close()
            if name == 'display' and not reports[name]['complete']:
                errors.append('display: ' + str(reports[name]['error'] or 'worker failed to drain'))
        except Exception as error:
            errors.append(name + ': ' + str(error))
    return reports, errors


def main():
    args = parser().parse_args()
    resources = {}
    with ExitStack() as handles:
        try:
            _run(args, resources, handles)
        finally:
            # Startup may fail before the reporting loop is ready.
            if resources:
                _, errors = _close_resources(resources)
                for error in errors:
                    print(error, file=sys.stderr)


def _run(args, resources, handles):
    source, mode, bag, config, settings, env_config, timing = _runtime_inputs(args)
    is_commissioning = args.commissioning_request is not None
    schedule = load_command_schedule(args.commands)
    from .static_map import load_static_map
    from perception.mapping_localization.surveyed_slope import bind_surveyed_slopes
    asset=load_static_map(args.static_map,args.catalog,ramp_regions=args.ramp_regions,
                          parking_regions=args.parking_regions,
                          no_long_obstacle_regions=args.no_long_obstacle_regions) if args.static_map else None
    bind_surveyed_slopes(config, asset)
    if asset is not None:
        asset.surveyed_slopes = tuple(config['roll'].get('localizationSlopePatches', ()))
    if is_commissioning:
        from navigation.control.commissioning import CommissioningPlan,check_map_asset
        roll=config['roll']
        check_map_asset(Path(roll['saveKeyframeMapDirectory']).parent,asset,roll['localization_coverage'])
    from perception.mapping_localization.results import file_fingerprint
    from navigation.planning.inputs import load_config as planning_config
    from navigation.planning.motion import DEFAULT_MOTION_CONFIG, load_motion_config, motion_profile_name, planning_motion_constraints
    from navigation.planning.footprint import VehicleGeometry
    motion_path=Path(args.motion_config or args.vehicle_profile or DEFAULT_MOTION_CONFIG).expanduser().resolve()
    motion_document=yaml.safe_load(motion_path.read_text())
    if is_commissioning and isinstance(motion_document,dict) and (
            'profiles' in motion_document or motion_document.get('format') == 'wheelchair_vehicle_profile'):
        raise ValueError('Commissioning requires a flat --motion-config')
    profile_name=motion_profile_name(motion_document,args.motion_profile)
    motion_source=dict(path=str(motion_path),fingerprint=file_fingerprint(motion_path),
        profile=profile_name)
    if motion_document.get('format')=='wheelchair_vehicle_profile':
        from navigation.control.config import DEFAULT_CONTROL_CONFIG
        motion_source['motion_estimation']=dict(path=str(DEFAULT_CONTROL_CONFIG),fingerprint=file_fingerprint(DEFAULT_CONTROL_CONFIG))
    planning=planning_config();motion=load_motion_config(motion_path,profile=args.motion_profile,live=args.live)
    if args.vehicle_profile:
        from navigation.control.vehicle import load_vehicle_profile
        geometry,motion,vehicle_profile=load_vehicle_profile(args.vehicle_profile,motion,require_execution=args.execute,
                                                              commissioning=is_commissioning)
    elif settings.get('observation_vehicle_profile'):
        from navigation.control.vehicle import load_observation_geometry
        geometry=load_observation_geometry(ROOT/settings['observation_vehicle_profile'])
    else:
        geometry=VehicleGeometry.historical(ROOT/planning['geometry_reference'])
    commissioning=None
    commissioning_vehicle_limits=None
    if is_commissioning:
        commissioning_vehicle_limits=vehicle_profile['measured_limits']
        commissioning=CommissioningPlan.load(args.commissioning_request,motion,vehicle_limits=commissioning_vehicle_limits)
    with_rgb=bool((args.display and settings['display']['rgb_hz']>0) or args.record_views or
        args.record_decision_inputs or args.agent_observations)
    import torch
    if not torch.cuda.is_available():raise RuntimeError('Selected CUDA device unavailable; check device access before changing dependencies')
    torch.cuda.set_device(0)
    from perception.detection_tracking.inference.config import load_config as detection_config
    from .detector_process import DetectorProcess
    from .environment import LatestMapWorker
    from perception.environment.scene import assemble_scene
    from perception.mapping_localization.context import pose_matrix
    from navigation.planning.footprint import warm_polygon_status
    from navigation.planning.reference import ReferenceRuntime
    from navigation.control.device import DeviceDwaBatch
    from navigation.control.shadow import DwaShadowController,load_config as shadow_config
    from navigation.planning.runtime import Worker
    from .safety import SafetyProcess,SafetyTelemetry
    from .export import SceneExporter,materialize_scene
    from .command import CommandInbox
    from .control import ControlLoop
    clock_domain='runtime_live' if args.live else 'runtime_bag'
    output=Path(args.output).resolve();output.mkdir(parents=True,exist_ok=False)
    metrics=Metrics(trace_path=output/'timing.jsonl' if args.trace_timing else None);startup=time.perf_counter();device=torch.device('cuda:0')
    warm_polygon_status()
    det_cfg=detection_config()
    has_ramps=asset is not None and bool(asset.ramp_polygons)
    log=handles.enter_context((output/'detector.log').open('x'))
    ramp=(dict(directory=args.static_map,catalog_path=args.catalog,ramp_regions=args.ramp_regions,
               max_association_age_s=planning['max_association_age_s']) if has_ramps else None)
    detector = resources['detector'] = DetectorProcess(
        det_cfg, ramp=ramp, trace_timing=args.trace_timing,
        log=log,startup_timeout=settings['startup_timeout_s'],timeout=settings['sensor_input_timeout_s'])
    camera_record=None
    if args.camera_calibration:
        from decision.vlm.image_inputs import camera_calibration
        camera_record=camera_calibration(args.camera_calibration)
    from perception.environment.scans import AsyncScanJournal
    record_scans=mode=='mapping' if args.record_scans is None else args.record_scans
    journal = resources['journal'] = AsyncScanJournal(output/'environment/scans.sqlite',env_config['scan_recording'],dict(config=env_config,
        sensor_frame=det_cfg['ros']['localization_child_frame'],evidence='frontend_accepted_deskewed_points_not_feature_keyframes')) if record_scans else None
    display=None
    exporter = resources['exporter'] = SceneExporter(output/'scenes',env_config['scene'],metrics=metrics,prior_directory=args.static_map) if args.record_views else None
    decision_recorder=None
    if args.record_decision_inputs:
        from .decision import DecisionRecorder
        decision_recorder = resources['decision_inputs'] = DecisionRecorder(output/'decision_inputs',metrics=metrics,
            image_policy=det_cfg['image_association'],camera_calibration=args.camera_calibration)
    if asset is None:
        from perception.environment.local_flat import LocalFlatEnvironment
        environment = LocalFlatEnvironment(env_config)
    else:
        from perception.environment.flat_map import FlatMapEnvironment
        environment = FlatMapEnvironment(asset, env_config, replay_fixed_map=args.replay_fixed_map)
    resources['environment'] = environment
    environment.warmup()
    planning['motion_constraints']=planning_motion_constraints(motion)
    planning['pose_search']['native_library']=str(ROOT/'outputs/runtime/build/planning/libsocial_nav_pose_search.so')
    motion.update(collision_backend='cuda',collision_library=str(ROOT/settings['collision_library']))
    if asset is not None and asset.snapshot.metadata.get('projection_strategy') in ('docker_assume_free', 'ground_relative_assume_free'):
        print('[static map] Non-hit cells are assumed free; measured local safety checks remain required.',
              file=sys.stderr,flush=True)
    support_counts = Counter()
    map_time_policy = 'retrospective_fixed_map' if args.replay_fixed_map else 'as_of_scan'
    if args.replay_fixed_map:
        print('[静态地图] 使用选定的固定地图进行回顾性功能测试。后采地图证据保留原始时间，本次结果仅适用于该地图假设。', flush=True)
    route_replay=None
    if args.route:
        from navigation.planning.route_replay import RouteReplay
        route_replay=RouteReplay(args.route,bag,args.route_floor,geometry,planning,settings['route_replay'],asset)
    reference = resources['reference'] = ReferenceRuntime(planning,motion,geometry,
        worker_factory=lambda *parts:Worker(*parts,metrics=metrics,
            initial_asset=asset))
    batch=DeviceDwaBatch(device=device,library=ROOT/settings['dwa_library'],metrics=metrics)
    shadow=shadow_config(period_s=settings['control_period_s'])
    controller=DwaShadowController(planning,motion,geometry,asset=asset,device_batch=batch,settings=shadow,
                                   execution=args.execute,commissioning=commissioning)
    planning_recorder=None
    if args.record_planning:
        from .planning_record import PlanningRecorder
        planning_recorder = resources['planning_recorder'] = PlanningRecorder(output/'planning',metrics=metrics)
        reference.diagnostics=controller.controller.diagnostics=True
        (output/'planning/config.json').write_text(json.dumps(dict(planning=reference.planning,motion=motion,
            reference=reference.settings,dwa=controller.controller.settings,safety=controller.controller.safety_settings,
            geometry=dict(footprint=geometry.footprint.tolist(),base_from_lidar=geometry.base_from_lidar.tolist(),source=geometry.source),
            static_map=args.static_map,catalog=args.catalog,
            navigation_window=None if asset is None else asset.navigation_window),allow_nan=False,indent=2)+'\n')
    if args.display:
        from perception.visualization.runtime import RuntimeDisplay
        reference.display_enabled=asset is not None and settings['display']['navigation_hz']>0
        display = resources['display'] = RuntimeDisplay(settings['display'],geometry,planning,asset=asset,
            reference_max_age_s=reference.settings['max_age_s'],
            trajectory_max_age_s=controller.controller.safety_settings['max_input_age_s'],metrics=metrics,
            clock_rate=args.rate,publish_static=not args.interactive_session,replay=not args.live)
        reference.display_subscribed=lambda:display.subscribed('reference_search_map')
    state_parent, state_input = _socket_pair(handles)
    safety = resources['safety'] = SafetyProcess(state_parent,planning,motion,geometry,clock_domain=clock_domain,asset=asset,
        slots=settings['shared_safety_slots'],slot_bytes=settings['shared_safety_slot_bytes'],settings=shadow,
        chassis_port=args.chassis_port,chassis_output=output/'chassis',trace_timing=args.trace_timing,
        commissioning=commissioning,vehicle_limits=commissioning_vehicle_limits)
    main_pose,pose_input=_socket_pair(handles, socket.AF_UNIX, socket.SOCK_DGRAM);main_pose.setblocking(False)
    from .association import AssociationInbox
    association_socket,association_input=_socket_pair(handles, socket.AF_UNIX, socket.SOCK_DGRAM)
    associations = resources['associations'] = AssociationInbox(association_socket,metrics)
    interactive=None
    if args.interactive_session:
        from .session import CommissioningStartCheck,InteractiveSession
        bag_shadow = None
        if args.bag_shadow:
            from .bag_shadow import BagShadow
            bag_shadow = resources['bag_shadow'] = BagShadow(bag, config, settings, geometry, asset,
                start=args.start, duration=args.duration, cache=ROOT/'outputs/runtime/shadow_routes',
                route_run=args.shadow_route_run, output=output, fixed_distance=args.shadow_fixed_distance)
        start_check=None if commissioning is None else CommissioningStartCheck(commissioning,asset,geometry,motion,planning)
        interactive = resources['interactive_session'] = InteractiveSession(live=args.live,safety=safety,output=output,
            execute=args.execute,bag_shadow=bag_shadow,commissioning=start_check,
            commissioning_vehicle_limits=commissioning_vehicle_limits,planning_recorder=planning_recorder,
            handoff_arm_token=args.handoff_arm_token)
        if display is not None and not args.live:
            display.on_review_displayed=interactive.confirm_review_display
    commands = resources['commands'] = CommandInbox(output/'commands.sock',safety,session=interactive,agent_execution=args.agent_execution,
                          follow_enabled=args.agent_follow_candidates,follow_backend=args.t2_backend,asset=asset,
                          geometry=geometry)
    commands.agent_state.configure_vehicle(geometry,motion)
    agent_observer=None
    follow_decision=None
    if args.agent_observations:
        from decision.agent.adapters.runtime import ObservationWorker
        commands.agent_state.enable_goal_observations()
        if args.agent_seating:
            from .seating import SeatingWorker
            commands.agent_state.seating=resources['seating']=SeatingWorker(geometry,planning,motion,clock_rate=args.rate,asset=asset)
        agent_observer = resources['agent_observations'] = ObservationWorker(commands.agent_state.publish_observation,
            metrics=metrics,geometry=geometry,seating=commands.agent_state.seating)
    if args.agent_follow_candidates:
        from .follow_camera import CameraPairClient
        camera_socket,camera_input=_socket_pair(handles)
        camera_client=CameraPairClient(camera_socket)
        from .follow_decision import FollowDecisionWorker
        from decision.agent.adapters.runtime import FollowAgentFrame
        from navigation.search import follow_candidates
        def publish_agent_frame(handle,scene,pixels,association,camera_info,*,image_metadata=None,bound_candidates=None,reid_observation=None):
            frame=FollowAgentFrame(scene,pixels,association,geometry,camera_info,image_metadata=image_metadata,
                                  bound_candidates=bound_candidates,reid_observation=reid_observation,metrics=metrics)
            commands.agent_state.offer_follow_frame(frame,handle)
        def search_factory(source,context):
            value=context or {}
            return follow_candidates(source,asset,geometry,value.get('last'),anchor=value.get('anchor'),
                                     margin=planning['safety_margin_m'],planning=planning,
                                     continuation=value.get('continuation'),local_reid=value.get('local_reid',False),
                                     loss=value.get('loss'))
        reid_options=dict(reid_weights=args.t2_reid_weights,reid_device=device) if args.t2_backend=='reid' else {}
        follow_decision = resources['follow_decision'] = FollowDecisionWorker(search_factory,metrics=metrics,image_policy=det_cfg['image_association'],
                                             camera_calibration=args.camera_calibration,publish_agent_frame=publish_agent_frame,
                                             backend=args.t2_backend,camera_client=camera_client,
                                             record_directory=output/'t2_requests' if args.record_t2_requests else None,
                                             jpeg_quality=None if reid_options else args.t2_jpeg_quality,raw_rgb=args.t2_raw_rgb,
                                             preview_requested=commands.agent_state.follow_candidates_requested if args.t2_raw_rgb else None,
                                             **reid_options)
    first_observation = None
    state_parent.close()
    parent, child = _socket_pair(handles)
    wire = Connection(parent)
    worker = reader = None
    names=('localization','people','control','safety','reference')+(('route',) if route_replay is not None else ())
    if args.trace_timing:
        names += ('timing_map',)
    streams = {name: handles.enter_context((output / (name + '.jsonl')).open('x')) for name in names}
    def record(name,value):
        streams[name].write(json.dumps(value,allow_nan=False,separators=(',',':'))+'\n')
        # Segment archives and the T2 replay monitor read these streams before shutdown.
        if ((commissioning is not None and name in ('localization', 'safety', 'control')) or
                (name=='reference' and value.get('event','').startswith('follow_t2_'))):
            streams[name].flush()
    scene=None;next_export=-np.inf;control_loop=None;safety_telemetry=None;initial_goal=None;map_worker=None;map_stream=None;scan_inbox=None;input_epoch=None
    if args.goal is not None:
        initial_goal=dict(request_id='runtime-goal',task_id='runtime-shadow',goal_revision=0,mode='mapped' if args.goal_frame=='map' else 'local',
            goal=args.goal,frame_id=args.goal_frame,target_reference='base_link',algorithm='hybrid_astar',goal_behavior='stop',motion_intent='forward_preferred')
        if asset is not None:initial_goal['map_snapshot_id']=asset.manifest['snapshot_id']
    counts=dict(scans=0,maps=0,controls=0,safety=0);source_metrics=None;last_device=None;failure=None;run_start=None;cpu_start=None
    reset_map = environment.reset
    def compute_map(job):
        nonlocal map_stream
        from perception.environment.device import DeviceGridSnapshot
        # Drain late matches at consumption, before any geometry or proof is built.
        options=dict(job['options'])
        options['association']=associations.select(options['association'])
        measured=options['association'].get('measurement_stamp_s')
        if measured is not None:
            metrics.add('map_association_source_lag',job['stamp']-measured)
        metrics.trace('map_start',measurement_stamp_s=job['stamp'])
        if args.trace_timing:map_cpu=time.thread_time()
        torch.cuda.set_device(0)
        if map_stream is None:map_stream=torch.cuda.Stream()
        with metrics.span('environment'), torch.cuda.stream(map_stream):
            capsule = environment.update(job['points'],job['pose'],job['stamp'],job['identity'],
                observation_id=job['observation_id'],stamp_ns=job['stamp_ns'],**options)
            support_counts[capsule.metadata['navigation_support_status']] += 1
            layers = {}
            for name in ('occupancy','navigation_occupancy'):
                if name in capsule.layers:
                    values = torch.from_numpy(capsule.layers[name].copy()).pin_memory()
                    layers[name] = values.to(device, non_blocking=True)
                    metrics.transfer('h2d',capsule.layers[name].nbytes,'flat_navigation_dwa')
            grid = DeviceGridSnapshot.seal(capsule.metadata,layers,host=capsule)
            current = assemble_scene(capsule,clock_domain=clock_domain,people=job['people'],
                                     stamp_ns=job['stamp_ns'],settings=env_config['scene'])
            if args.trace_timing:
                metrics.trace('map_ready',measurement_stamp_s=job['stamp'],scene_binding=current.record['input_fingerprint'],
                    map_thread_cpu_ms=1000*(time.thread_time()-map_cpu),
                    masked_people_points=capsule.metadata.get('dynamic_filter',{}).get('masked_points',0))
            return current,grid
    def publish_map(result):
        if result is None:control_loop.offer(None,None);return
        current,grid=result
        metrics.trace('map_publish_start',measurement_stamp_s=current.record['as_of'],scene_binding=current.record['input_fingerprint'])
        safety_sent=safety.scene(current)
        if args.trace_timing:
            record('timing_map', dict(measurement_stamp_s=current.record['as_of'],
                monotonic_s=time.monotonic(), safety_sent=safety_sent))
        if interactive is not None and args.live and planning_recorder is not None:
            interactive.note_safety_scene(current if safety_sent else None)
        metrics.trace('map_safety_sent' if safety_sent else 'map_safety_dropped',
                      measurement_stamp_s=current.record['as_of'],scene_binding=current.record['input_fingerprint'])
        control_loop.offer(current,grid);counts['maps']+=1
        if display is not None:display.environment(grid,host=current.geometry)
    archiving=any(source is not None for source in (journal,exporter,decision_recorder))
    sync_latest_input=_live_agent_scan_queue(args,archiving=archiving)
    previous_interrupt=None;stop_requested=False
    try:
        with tempfile.TemporaryDirectory(prefix='social-nav-runtime-') as tmp:
            deadline=time.monotonic()+settings['startup_timeout_s']
            while not safety.ready or not reference.worker.ready:
                safety.poll();reference.worker.poll()
                if time.monotonic()>deadline:raise RuntimeError('CPU worker startup exceeded its budget')
                time.sleep(.01)
            safety_telemetry = resources['safety_telemetry'] = SafetyTelemetry(safety,record)
            control_loop = resources['control'] = ControlLoop(reference,controller,batch,safety,main_pose,commands,settings,env_config['scene'],metrics,record,asset=asset,initial_goal=initial_goal,clock_domain=clock_domain,display=display,route_replay=route_replay,planning_recorder=planning_recorder,session=interactive,follow_decision=follow_decision)
            # Archives retain every selected scan and its matching optional inputs.
            # Normal navigation bounds the work queue to the newest pending scan.
            if not (archiving or agent_observer):
                map_worker = resources['map_worker'] = LatestMapWorker(compute_map,publish_map,reset_map)
            cfg=Path(tmp)/'algorithm.yaml';cfg.write_text(yaml.safe_dump(config))
            command=[settings['input_python'],'-B','-m','runtime.input_worker','--socket-fd',str(child.fileno()),'--pose-fd',str(state_input.fileno()),
                '--main-pose-fd',str(pose_input.fileno()),
                '--association-fd',str(association_input.fileno()),
                '--shared-slots',str(settings['shared_scan_slots']),'--slot-bytes',str(settings['shared_scan_slot_bytes']),
                '--origin-gap',str(env_config['max_origin_interpolation_gap_s']),
                '--config',str(cfg),'--mode',mode,'--rate',str(args.rate),'--start',str(args.start)]
            command+=['--live'] if args.live else ['--bag',str(bag)]
            if args.trace_timing:command+=['--timing-output',str(output/'timing_input.jsonl')]
            if with_rgb:command+=['--with-rgb']
            if args.duration:command+=['--duration',str(args.duration)]
            if args.coverage:command+=['--coverage',str(Path(args.coverage).resolve())]
            if mode=='mapping':command+=['--map-output',str(output/'map')]
            pass_fds=(child.fileno(),state_input.fileno(),pose_input.fileno(),association_input.fileno())
            if args.agent_follow_candidates:
                command+=['--follow-camera-fd',str(camera_input.fileno())]
                pass_fds+=(camera_input.fileno(),)
            if interactive is not None and interactive.child is not None:
                command+=['--playback-fd',str(interactive.child.fileno())]
                pass_fds+= (interactive.child.fileno(),)
                if args.pause_at is not None:command+=['--pause-at',str(args.pause_at)]
            child_env=dict(os.environ,PYTHONNOUSERSITE='1',PYTHONPATH=str(ROOT)+':/opt/ros/noetic/lib/python3/dist-packages')
            child_env['LD_LIBRARY_PATH']='/opt/ros/noetic/lib:'+str(ROOT/'outputs/perception/dependencies/gtsam/lib')+':'+child_env.get('LD_LIBRARY_PATH','')
            worker_log = handles.enter_context((output / 'input.log').open('x'))
            worker=subprocess.Popen(command,cwd=ROOT,env=child_env,pass_fds=pass_fds,stdout=worker_log,stderr=subprocess.STDOUT,start_new_session=True)
            if args.agent_follow_candidates:camera_input.close()
            if interactive is not None and interactive.child is not None:interactive.child.close()
            def request_stop(*_):
                nonlocal stop_requested
                if stop_requested:raise KeyboardInterrupt
                stop_requested=True;safety.command('override',dict(manual_override=False,emergency_stop=True));worker.send_signal(signal.SIGINT)
            previous_interrupt=signal.signal(signal.SIGINT,request_stop)
            child.close();state_input.close();pose_input.close();association_input.close();parent.settimeout(settings['startup_timeout_s'])
            reader = resources['reader'] = wire.recv_array_reader()
            ready=wire.recv()
            if ready.get('kind')!='ready':raise RuntimeError('Input initialization failed: '+str(ready))
            detector.attach(reader)
            metrics.add('startup',time.perf_counter()-startup)
            run_start=time.monotonic();cpu_start=time.process_time()
            parent.settimeout(settings['sensor_input_timeout_s'])
            def record_localization(packet, row):
                if commissioning is not None or (args.execute and args.record_planning and args.live):
                    row=dict(row,**{key:packet[key] for key in ('source_mono','source_clock_s','producer_complete_mono') if key in packet})
                record('localization',row)
            limit_detector = sync_latest_input or args.replay_live_scheduling or args.live
            same_scan_required = env_config['dynamic']['enabled']
            early_map = limit_detector and map_worker is not None and not same_scan_required
            from .scan_inbox import LatestScanInbox,ScanCadence
            map_rate=ScanCadence(env_config['update_hz'],centered=True)
            detector_rate=ScanCadence(settings['live_detector_hz'])
            detector_reset_count=0
            latest_people=None

            def map_job(packet, arrays, pose, people, *, same_scan_people):
                row=packet['state'];stamp=packet['stamp_s']
                map_rate.record(row)
                return dict(points=arrays['deskewed'][:,:3],pose=pose,stamp=stamp,
                    stamp_ns=row['stamp_ns'],observation_id=packet['observation_id'],
                    identity=(row['session_id'],row['generation']),people=people,
                    options=dict(frame=row['frame_id'],association=packet['association'],
                        scan_duration=packet['scan_duration_s'],ray_origins=arrays.get('ray_origins'),
                        people=people if same_scan_people else None,clock_domain=clock_domain,
                        localization_source=row['source'],sensor_frame=packet['sensor_frame']))

            def queue_map(job, source_mono):
                # Only copy the views that outlive the input slot lease.
                points=job['points']=job['points'].copy()
                points.flags.writeable=False
                origins=job['options']['ray_origins']
                if origins is not None:
                    origins=job['options']['ray_origins']=origins.copy()
                    origins.flags.writeable=False
                metrics.transfer('host_copy',points.nbytes+(0 if origins is None else origins.nbytes),'environment_job')
                metrics.add('scan_to_map_submit',time.monotonic()-source_mono)
                metrics.trace('map_submit',measurement_stamp_s=job['stamp'])
                map_worker.submit(job,identity=(*job['identity'],job['options']['frame']))

            def invalidate_scan(row):
                if map_worker is not None:
                    map_worker.invalidate()
                reason='localization_invalid' if row['health']!=0 else 'localization_lifecycle_changed'
                safety.invalidate_scene(reason)
                if interactive is not None:interactive.note_safety_scene(None)
                cutoff=row['stamp_ns'] if row['health']!=0 else row['stamp_ns']-1
                fault=SimpleNamespace(reason=reason, stamp_ns=cutoff,frame=row['frame_id'],
                                      identity=(row['session_id'],row['generation']))
                control_loop.invalidate_environment(fault)
                if agent_observer is not None:agent_observer.invalidate_observations(reason)
                if follow_decision is not None:follow_decision.invalidate_observations()
                if display is not None:display.clear_environment(row['frame_id'],row['stamp_s'])

            def offer_agent_observation(packet, arrays, people, scene, current_scene, clock):
                if current_scene is not None:
                    agent_observer.submit(current_scene,arrays.get('rgb'),packet['rgb_stamp'],packet['rgb_frame'],packet['camera_info'],
                                          packet['rgb_stamp_ns'],points=arrays.get('deskewed'),clock=clock)
                if commands.agent_state.seating is not None and (scene is None or current_scene is not None):
                    commands.agent_state.seating.update_scene(current_scene,clock)
                if follow_decision is not None:
                    follow_decision.submit(people,arrays,scene=current_scene,context=control_loop.follow_context(),
                        image_metadata=dict(rgb_stamp_ns=packet['rgb_stamp_ns'],rgb_frame=packet['rgb_frame'],
                                            camera_info=packet['camera_info']))

            if map_worker is not None or sync_latest_input:
                def observe_scan(packet):
                    nonlocal first_observation
                    metrics.trace('scan_received',measurement_stamp_s=packet['stamp_s'])
                    if first_observation is None:first_observation=packet['stamp_s']
                    record_localization(packet,dict(packet['state'],clock_domain=clock_domain))
                    row=packet['state']
                    if limit_detector and display is not None:
                        display.observe_localization(row,(packet['source_clock_s'],packet['source_mono']),packet['association'])
                    if not early_map or row['health']!=0 or not map_rate.due(row):return
                    arrays=reader.arrays(frame_ref(packet['buffer']))
                    if 'deskewed' not in arrays:return
                    pose=pose_matrix(row['position'],row['quaternion_xyzw'])
                    # Earlier tracks can inform prediction but cannot claim
                    # or remove returns from this scan. Scene assembly checks
                    # their original source age and localization identity.
                    tracked=latest_people
                    people=tracked[1] if tracked is not None and tracked[0]==packet['_input_epoch'] else None
                    job=map_job(packet,arrays,pose,people,same_scan_people=False)
                    queue_map(job,packet['source_mono'])
                scan_inbox = resources['scan_inbox'] = LatestScanInbox(wire,observe_scan,invalidate_scan,settings['finalization_timeout_s'])
            while True:
                with metrics.span('input_wait'):packet=wire.recv() if scan_inbox is None else scan_inbox.recv()
                if packet['kind']=='end':source_metrics=packet['metrics'];break
                if packet['kind']=='draining':parent.settimeout(settings['finalization_timeout_s']);continue
                if packet['kind']=='error':raise RuntimeError(packet['error'])
                if packet['kind']=='playback':
                    if interactive is None:raise RuntimeError('Unexpected playback event')
                    if packet['paused'] and not interactive.paused and map_worker is not None:map_worker.flush()
                    interactive.update_playback(packet)
                    if control_loop.error:raise RuntimeError(control_loop.error)
                    continue
                ref=frame_ref(packet['buffer']);arrays=reader.arrays(ref);began=time.monotonic()
                try:
                    row=dict(packet['state'],clock_domain=clock_domain);stamp=packet['stamp_s'];counts['scans']+=1
                    if first_observation is None:first_observation=stamp
                    while schedule and schedule[0]['offset_s']<=stamp-first_observation:
                        item=schedule.popleft();commands.offer(item['kind'],item['value'])
                    if control_loop.error:raise RuntimeError(control_loop.error)
                    if safety_telemetry.error:raise RuntimeError(safety_telemetry.error)
                    if scan_inbox is None:
                        record_localization(packet,row)
                        if limit_detector and display is not None:
                            display.observe_localization(row,(packet['source_clock_s'],packet['source_mono']),packet['association'])
                    elif packet['_input_epoch']!=input_epoch:
                        detector_reset_count+=1;input_epoch=packet['_input_epoch']
                        detector_rate=ScanCadence(settings['live_detector_hz'])
                        if sync_latest_input:
                            reset_map();scene,last_device=None,None
                            map_rate=ScanCadence(env_config['update_hz'],centered=True)
                    if limit_detector:
                        if not detector_rate.due(row):
                            if scan_inbox is None and row['health'] != 0:
                                detector_reset_count+=1;reset_map();control_loop.offer(None,None)
                                scene,last_device=None,None
                                if commands.agent_state.seating is not None:
                                    commands.agent_state.seating.update_scene(None,(packet['source_clock_s'],packet['source_mono']))
                            metrics.event('detector_rate_skipped')
                            continue
                        detector_rate.record(row)
                    pose=pose_matrix(row['position'],row['quaternion_xyzw']) if row['health']==0 else None
                    frame_info=dict(observation_id=packet['observation_id'],sequence_id=str(bag) if bag else 'live',
                        stamp_s=stamp,sensor_frame=packet['sensor_frame'],clock_domain=clock_domain,
                        world_from_lidar=None if pose is None else pose.tolist(),
                        world_frame=row['frame_id'],pose_source='localization',pose_health='valid' if pose is not None else 'invalid',
                        pose_stamp_s=stamp,pose_identity=(row['session_id'],row['generation']),rgb_stamp_s=packet['rgb_stamp'])
                    metrics.trace('detector_start',measurement_stamp_s=stamp)
                    with metrics.span('detector_tracking'):
                        submitted=time.monotonic()
                        people,detector_started=detector.step(
                            packet['buffer'],frame_info,reset=detector_reset_count,
                            association=packet['association'] if has_ramps else None)
                        metrics.add('detector_process_ipc',max(0.,time.monotonic()-submitted-people['timing_s']['pipeline']))
                        detector_reset_count=0
                    metrics.trace('detector_done',measurement_stamp_s=stamp)
                    if args.trace_timing:
                        people['timing_s'].update(input_to_detector=detector_started-packet['source_mono'],
                            producer_to_detector=detector_started-packet['producer_complete_mono'],
                            detector_started_mono=detector_started)
                    people['stamp_ns']=row['stamp_ns']
                    people['localization_binding']=dict(session_id=row['session_id'],generation=row['generation'],frame_id=row['frame_id'],source=row['source'])
                    record('people',people)
                    if sync_latest_input and not scan_inbox.current(packet):continue
                    if early_map and people['health']=='valid':
                        latest_people=(packet['_input_epoch'],people)
                    if map_worker is not None:
                        latest=map_worker.latest()
                        scene,last_device=(None,None) if latest is None else latest
                    if pose is None:
                        # The scan inbox already invalidated asynchronous map work
                        # before making this failed localization observable here.
                        if scan_inbox is None:reset_map();control_loop.offer(None,None)
                        scene=None;last_device=None
                    elif (not early_map and (scan_inbox is None or scan_inbox.current(packet)) and
                            'deskewed' in arrays and map_rate.due(row,
                                selected_by=detector_rate if limit_detector and same_scan_required else None)):
                        job=map_job(packet,arrays,pose,people,same_scan_people=True)
                        if map_worker is None:
                            metrics.trace('map_submit',measurement_stamp_s=stamp)
                            result=compute_map(job)
                            if sync_latest_input:
                                if not scan_inbox.submit_if_current(packet,lambda:publish_map(result)):continue
                            else:publish_map(result)
                            scene,last_device=result if isinstance(result,tuple) else (None,None)
                        else:
                            scan_inbox.submit_if_current(packet,lambda:queue_map(job,packet['source_mono']))
                        if journal is not None:
                            if not journal.submit(arrays['deskewed'][:,:3],pose,row['stamp_ns'],last_device.metadata,
                                arrays.get('ray_origins'),arrays['deskewed'][:,4]):raise RuntimeError('Scan journal failed: '+str(journal.summary()))
                        if (exporter is not None and scene is not None and scene.record['stamp_ns']==row['stamp_ns']
                                and stamp>=next_export-1e-6):
                            rgb=None if 'rgb' not in arrays else dict(pixels=arrays['rgb'].copy(),stamp_s=packet['rgb_stamp'],
                                frame_id=packet['rgb_frame'],stamp_ns=packet['rgb_stamp_ns'],
                                reference=dict(source='live' if args.live else 'bag',bag=None if bag is None else str(bag),stamp_s=packet['rgb_stamp']))
                            exporter.submit(last_device,scene,rgb=rgb,name=packet['observation_id'])
                            next_export=stamp+1/settings['scene_export_hz']
                    clock=(packet['source_clock_s'],packet['source_mono'])
                    current_scene=scene if scene is not None and scene.record['stamp_ns']==row['stamp_ns'] else None
                    if agent_observer is not None:
                        if sync_latest_input:
                            if not scan_inbox.submit_if_current(packet,lambda:offer_agent_observation(packet,arrays,people,scene,current_scene,clock)):continue
                        else:offer_agent_observation(packet,arrays,people,scene,current_scene,clock)
                    if decision_recorder is not None:
                        decision_recorder.submit(people,arrays,scene=current_scene,
                            image_metadata=dict(rgb_stamp_ns=packet['rgb_stamp_ns'],
                                rgb_frame=packet['rgb_frame'],camera_info=packet['camera_info']))
                    if display is not None:
                        display.submit(arrays['raw'],row,people,rgb=arrays.get('rgb'),rgb_frame=packet['rgb_frame'],
                            clock=clock,association=packet['association'],observe_localization=not limit_detector)
                    now=packet['source_clock_s']+(time.monotonic()-packet['source_mono'])*args.rate
                    metrics.add('sensor_ready_to_compute_complete',time.monotonic()-packet['source_mono'])
                    metrics.add('source_observation_age',max(0.,now-stamp))
                    metrics.add('scan_consumer_compute',time.monotonic()-began)
                finally:
                    arrays.clear()
                    if scan_inbox is None:wire.send(dict(slot=ref.slot,epoch=ref.epoch))
                    else:scan_inbox.release(packet)
            worker.wait(timeout=20)
            if worker.returncode:raise RuntimeError('Native input worker failed: '+str(worker.returncode))
            if map_worker is not None:
                map_worker.flush();latest=map_worker.latest()
                scene,last_device=(None,None) if latest is None else latest
            if last_device is not None:
                final_scene=materialize_scene(last_device,scene,consumer='final_review',metrics=metrics)
                final_scene.save(output/'final_scene')
    except (Exception,KeyboardInterrupt) as error:
        failure=type(error).__name__+': '+str(error);raise
    finally:
        if previous_interrupt is not None:signal.signal(signal.SIGINT,previous_interrupt)
        if worker is not None and worker.poll() is None:
            worker.terminate()
            try:worker.wait(timeout=5)
            except subprocess.TimeoutExpired:worker.kill();worker.wait(timeout=2)
        process_cpu_s=None if cpu_start is None else time.process_time()-cpu_start
        run_wall_s=None if run_start is None else time.monotonic()-run_start
        reports, cleanup_errors = _close_resources(resources)
        decision_report = reports.get('decision_inputs')
        try:
            metrics.write_trace()
        except Exception as error:cleanup_errors.append('timing_trace: '+str(error))
        if cleanup_errors:failure=failure or '; '.join(cleanup_errors)
        if control_loop is not None:counts['controls']=control_loop.count
        if safety_telemetry is not None:counts['safety']=safety_telemetry.count
        counts['safety_scene_drops']=safety.scenes_dropped
        counts['source_scans']=counts['scans'] if scan_inbox is None else scan_inbox.received
        for stream in streams.values():stream.close()
        performance=metrics.summary()
        if worker_metrics:=reports.get('detector'):
            performance['stages_ms'].update(worker_metrics['stages_ms'])
            for key in ('transfer_bytes','transfer_calls','events'):
                performance[key]=dict(Counter(performance[key])+Counter(worker_metrics[key]))
        report=dict(success=failure is None,error=failure,counts=counts,metrics=performance,source_metrics=source_metrics,imu_time_calibration=timing,
            source_bag=None if bag is None else str(bag),configuration_source=str(source/'run.json') if source else 'current_module_configs',mode=mode,rate=args.rate,
            internal_ros_transport=False,native_localization=True,gpu_device=str(torch.cuda.get_device_name(0)),
            scope='supervised_live_navigation; inspect chassis events for transmitted targets; not physical acceptance' if args.execute else
                'nonexecuting_shadow; bag motion is observed input, never navigation execution feedback',
            detector=detector.metadata,detector_process=True,
            environment_backend='cpu_flat' if asset is not None else 'cpu_flat_local',
            environment_config=env_config,runtime_config=settings,scene_export=reports.get('exporter'),display=reports.get('display'),
            decision_inputs=decision_report,planning_record=reports.get('planning_recorder'),association_delivery=reports.get('associations'),
            map_scheduling=dict(policy='synchronous_same_scan' if sync_latest_input else 'synchronous_archive') if map_worker is None else dict(map_worker.counts,policy='one_active_one_latest_pending'),
            scan_scheduling=dict(policy='synchronous_archive') if scan_inbox is None else dict(policy='one_active_one_latest_pending',received=scan_inbox.received,replaced=scan_inbox.replaced),
            main_process_cpu_s=process_cpu_s,run_wall_s=run_wall_s,cleanup_errors=cleanup_errors)
        report['route_replay']=None if route_replay is None else route_replay.summary()
        report['shadow_navigation']=reports.get('bag_shadow')
        report['agent_observations']=reports.get('agent_observations')
        if asset is not None:
            report['static_map_time_policy'] = map_time_policy
            report['static_support_counts'] = dict(support_counts)
        report['termination']='user_stop' if stop_requested else 'source_end'
        (output/'summary.json').write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
        manifest=dict(success=failure is None,source='live' if args.live else 'bag',clock_domain=clock_domain,backend='native_roll_fast_lio',mode=mode,bag=None if bag is None else str(bag),imu_time_calibration=timing,
            algorithm_parameters=config,localization_source='fast_lio' if mode=='odometry' else 'roll_fast_lio',
            map=str(output/'map') if mode=='mapping' else str(Path(config['roll']['saveKeyframeMapDirectory']).parent) if mode=='localization' else None,
            playback=dict(records='localization.jsonl',bag_fingerprint=None if bag is None else file_fingerprint(bag),
                          start_offset_s=args.start,replay_live_scheduling=args.replay_live_scheduling),
            people=dict(configuration=det_cfg,detector=detector.metadata),
            navigation_motion=dict(source=motion_source,parameters=motion),
            runtime=dict(summary='summary.json',internal_ros_transport=False,core_image_association=False,
                rgb_requested=with_rgb))
        manifest['termination']=report['termination']
        if commissioning is not None:
            manifest['commissioning']=dict(goal_id=commissioning.goal_id,uses_commissioning_limits='commissioning_baseline' in motion,
                linear_mps=commissioning.linear_mps,
                angular_rps=commissioning.angular_rps,hold_s=commissioning.hold_s,target_hold_s=commissioning.target_hold_s,
                linear_accel_mps2=commissioning.linear_accel_mps2,angular_accel_rps2=commissioning.angular_accel_rps2,
                max_window_s=commissioning.window_s)
        manifest['start']=args.start;manifest['duration']=args.duration
        manifest['association_coverage']=args.coverage
        if asset is not None:
            manifest['static_navigation']=dict(static_map=args.static_map,catalog=args.catalog,
                snapshot_id=asset.manifest['snapshot_id'],navigation_window=asset.navigation_window,
                time_policy=map_time_policy)
            if asset.ramp_polygons:
                manifest['static_navigation']['ramp_polygons_map_xy_m']=[p.tolist() for p in asset.ramp_polygons]
            if asset.passage_keepout_segments:
                manifest['static_navigation']['passage_keepout_segments_map_xy_m']=asset.passage_keepout_segments
            if asset.parking_polygons:
                manifest['static_navigation']['parking_polygons_map_xy_m']=asset.parking_polygons
                manifest['static_navigation']['revocable_parking_cells']=int(asset.parking_mask.sum())
            if asset.no_long_obstacle_polygons:
                manifest['static_navigation']['no_long_obstacle_polygons_map_xy_m']=asset.no_long_obstacle_polygons
        manifest['interactive']=dict(enabled=args.interactive_session,execution_requested=args.execute,
            vehicle_source=motion.get('vehicle_source'),geometry_source=geometry.source,chassis_port=args.chassis_port,
            physical_acceptance=False,task_completed=False)
        manifest['t2_follow']=dict(enabled=follow_decision is not None,
                                   backend=None if follow_decision is None else follow_decision.backend)
        if route_replay is not None:manifest['route_replay']=report['route_replay']
        if decision_report is not None:manifest['decision_inputs']=dict(directory='decision_inputs',**decision_report)
        if mode in ('mapping','localization'):
            from perception.mapping_localization.results import map_fingerprint
            if Path(manifest['map'],'COMPLETE').is_file():manifest['playback']['map_fingerprint']=map_fingerprint(manifest['map'])
        if journal is not None and not cleanup_errors:manifest['environment_scans_fingerprint']=file_fingerprint(output/'environment/scans.sqlite')
        manifest['detector_metadata']=detector.metadata;manifest['people_transport']=det_cfg['ros']
        if camera_record is None and decision_report and decision_report.get('image_preparation'):
            camera_record=decision_report['image_preparation']['calibration']
        if camera_record is not None:manifest['camera_calibration']=camera_record
        (output/'run.json').write_text(json.dumps(manifest,allow_nan=False,indent=2)+'\n')
    if failure:raise RuntimeError(failure)
    print(json.dumps(dict(success=True,output=str(output),counts=counts,metrics=metrics.summary())))


if __name__=='__main__':main()
