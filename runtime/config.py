"""Shared runtime arguments, transport and display settings."""
import argparse
import math
from pathlib import Path
import yaml
from interfaces.shared import validate_pool_capacity
from perception.mapping_localization.configuration import merge_config

ROOT=Path(__file__).resolve().parents[1]


REGION_OPTIONS = {
    'ramp_regions': '--ramp-region',
    'parking_regions': '--parking-region',
    'no_long_obstacle_regions': '--no-long-obstacle-region',
    'ground_adjustment_regions': '--ground-adjustment-region',
}


def add_agent_options(parser):
    """The RViz launcher and direct runtime accept the same Agent inputs."""
    group = parser.add_argument_group('Agent, T2 and T3')
    group.add_argument('--canteen-route', action='store_true', help='Check transient floor offsets on the surveyed canteen route')
    group.add_argument('--agent-observations', action='store_true', help='Publish synchronized Agent observations')
    group.add_argument('--agent-execution', action='store_true', help='Accept Agent goals only with supervised execution and manual arming')
    group.add_argument('--agent-follow-candidates', action='store_true', help='Prepare candidates and continuous T2 follow input')
    group.add_argument('--t2-backend', choices=('dspark', 'hosted', 'reid'), help='Override the configured T2 backend')
    group.add_argument('--t2-reid-weights', help='Local OSNet .onnx or .engine file for ReID')
    group.add_argument('--t2-jpeg-quality', type=int, help='Optional T2 JPEG quality (1..95)')
    group.add_argument('--t2-raw-rgb', action='store_true', help='Nonexecuting T2 comparison without 2D association')
    group.add_argument('--record-t2-requests', action='store_true', help='Save T2 inputs and responses, including RGB')
    group.add_argument('--agent-seating', action='store_true', help='Prepare stopped RGB and lidar views for T3 pose selection')
    group.add_argument('--handoff-arm-token', help=argparse.SUPPRESS)


def resolve_agent_options(args):
    """Check task prerequisites and freeze the selected follow backend and weights."""
    if args.agent_execution and not (args.execute and args.agent_observations):
        raise ValueError('--agent-execution requires --execute and --agent-observations')
    if args.handoff_arm_token is not None and not (args.handoff_arm_token and args.live and args.agent_execution):
        raise ValueError('--handoff-arm-token requires live Agent execution')
    if args.agent_follow_candidates and not args.agent_observations:
        raise ValueError('--agent-follow-candidates requires --agent-observations and RGB input')
    if args.t2_backend and not args.agent_follow_candidates:
        raise ValueError('--t2-backend requires --agent-follow-candidates')
    if args.t2_reid_weights is not None and not args.agent_follow_candidates:
        raise ValueError('--t2-reid-weights requires --agent-follow-candidates')
    if args.t2_raw_rgb and (not args.agent_follow_candidates or args.execute or args.agent_execution):
        raise ValueError('--t2-raw-rgb requires follow candidates and nonexecuting observation')
    if args.t2_jpeg_quality is not None and (not args.agent_follow_candidates or not 1 <= args.t2_jpeg_quality <= 95):
        raise ValueError('--t2-jpeg-quality requires --agent-follow-candidates and quality in 1..95')
    if args.record_t2_requests and not args.agent_follow_candidates:
        raise ValueError('--record-t2-requests requires --agent-follow-candidates')
    if args.agent_seating and not (args.live and args.agent_observations):
        raise ValueError('--agent-seating requires --live and --agent-observations')
    if args.agent_follow_candidates:
        from decision.vlm.t2.hosted import follow_settings
        args.t2_backend, args.t2_reid_weights = follow_settings(
            args.t2_backend, weights=args.t2_reid_weights, raw_rgb=args.t2_raw_rgb)
        if args.t2_backend == 'reid':
            args.t2_jpeg_quality = None


def runtime_settings(path):
    """Partial machine overrides inherit current transport/display defaults."""
    defaults=yaml.safe_load((ROOT/'configs/runtime.yaml').read_text())
    settings=merge_config(defaults,yaml.safe_load(Path(path).read_text()))
    if settings['dwa_ranking_backend'] not in ('cpu', 'cuda'):
        raise ValueError('dwa_ranking_backend must be cpu or cuda')
    profile=settings.get('observation_vehicle_profile')
    if profile is not None and (not isinstance(profile,str) or not profile.strip()):
        raise ValueError('observation_vehicle_profile must be a vehicle profile path or null')
    for pool in ('scan', 'safety'):
        validate_pool_capacity(settings[f'shared_{pool}_slots'], settings[f'shared_{pool}_slot_bytes'])
    for key in ('control_period_s', 'live_detector_hz', 'scene_export_hz', 'sensor_input_timeout_s', 'startup_timeout_s', 'finalization_timeout_s'):
        value = settings[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError('Positive finite runtime setting required: ' + key)
    if not .01 <= settings['control_period_s'] <= .2:
        raise ValueError('Control period must stay in [0.01,0.2] seconds')
    display=settings['display'];route=settings['route_replay']
    for key in ('scan_hz','people_hz','map_hz','rgb_hz','navigation_hz'):
        value=display[key]
        if type(value) not in (int,float) or not math.isfinite(value) or not 0<=value<=60:
            raise ValueError('Display frequency must be in [0,60]: '+key)
    if type(display['max_scan_points']) is not int or not 1<=display['max_scan_points']<=200000:
        raise ValueError('Invalid display point budget')
    if type(display['path_z_m']) not in (int,float) or not math.isfinite(display['path_z_m']):
        raise ValueError('Display drawing height must be finite')
    clearance=display['vehicle_clearance_m']
    if type(clearance) not in (int,float) or not math.isfinite(clearance) or clearance<0:
        raise ValueError('Display vehicle ground clearance must be nonnegative and finite')
    if display['height_mode'] not in ('ground','plane'):raise ValueError('Invalid display height mode')
    radius=display['ground_plane_radius_m']
    if type(radius) not in (int,float) or not math.isfinite(radius) or radius<0:
        raise ValueError('Display floor-fit radius must be nonnegative and finite')
    if any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in route.values()):
        raise ValueError('Route replay bounds must be positive and finite')
    shadow = settings['bag_shadow']
    distances = (shadow['renew_remaining_m'], shadow['lookahead_m'])
    if (not all(type(v) in (int, float) and math.isfinite(v) for v in distances)
            or not 0 < distances[0] < distances[1]):
        raise ValueError('Bag shadow renewal distance must be positive and shorter than its lookahead')
    return settings
