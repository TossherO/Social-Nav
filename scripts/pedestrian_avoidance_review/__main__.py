"""Run one navigation version offline or compare two saved evaluations."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import platform

import numpy as np

from navigation import DEFAULT_PEDESTRIAN_POLICY, PEDESTRIAN_POLICIES
from navigation.control.vehicle import load_vehicle_profile
from navigation.planning.backend import FootprintSearch, POSE_SEARCH_ABI
from navigation.planning.inputs import load_config
from navigation.planning.motion import load_motion_config, planning_motion_constraints
from perception.environment.layers import load_config as load_environment_config

from .near_simulation import CASES, ONCOMING, REGRESSION, evaluate
from .simulate import (Actor, Scenario, BACKGROUND_COVERAGE, DEFAULT_SCAN_PATTERN, DENSE_SCAN_MAX_RAYS, DETECTION_COVERAGE,
                       DT, FLOOR_Z, PROFILE, ROOT, SCAN_ASSOCIATION_AGE_S, SCAN_ASSOCIATION_DISTANCE_M,
                       SCAN_AZIMUTH_STEP_DEG, SCAN_PATTERNS, TRACK_TIMEOUT_S, TRUTH_DT)


REGRESSION_NAMES = {case.name for case in REGRESSION}
CROSSINGS = (
    Scenario('empty', '空走廊对照', ()),
    Scenario('early_crossing', '行人提前穿过', (Actor(5.3, 5.6, ((0., 4., 0., -1.),)),)),
    Scenario('stop_before', '横穿前停下', (Actor(5.6, 5.65, ((0., 2., 0., -.54),)),)),
    Scenario('stop_after', '刚过中线停下', (Actor(5.6, 5.65, ((0., 4., 0., -.52),)),)),
)
BY_NAME = {case.name: case for case in (*CASES, *ONCOMING, *CROSSINGS)}
REPRESENTATIVE = ('empty', 'early_crossing', 'moving_crossing', 'late_crossing', 'stop_before', 'stop_after',
                  'wide_stationary_left', 'wide_slow_same_direction', 'head_on_cooperative',
                  'head_on_uncooperative', 'moving_wait_restart', 'two_sided_through', 'dense_bidirectional')
# Delays are explicit assumptions. Measurement-based medians do not reproduce the tail.
TIMINGS = dict(short=(.012, .040, .013, .15, .080), measured=(.016, .054, .017, .20, .098))
NATIVE_EXTENSIONS = ('.c', '.cc', '.cpp', '.cu', '.h', '.hpp', '.cuh')


def configure(case, args):
    if args.timing != 'original':
        phase, compute, wire, drive, search = TIMINGS[args.timing]
        case = replace(case, observation_period_s=DT, observation_latency_s=DT,
                       background_period_s=DT, background_latency_s=DT, control_phase_s=phase,
                       decision_s=compute, write_s=wire, actuation_latency_s=drive, planning_s=search)
    return replace(case, policy=args.policy, switch_at_s=args.switch_at)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def sources():
    harness = Path(__file__).resolve().parent
    extensions = ('.py', '.yaml', '.json', *NATIVE_EXTENSIONS)
    production = sorted(path for path in (ROOT / 'navigation').rglob('*')
                        if path.suffix in extensions and path.is_file())
    environment = ROOT / 'perception/environment'
    production += [environment / name for name in ('flat_map.py', 'layers.py', 'context.py',
                                                   'navigation.py', 'scene.py', 'person_objects.py',
                                                   'obstacle_memory.py', 'configs/environment.yaml')]
    runners = ('__main__.py', 'simulate.py', 'near_simulation.py')
    return {**{str(path.relative_to(ROOT)): digest(path) for path in production},
            **{f'evaluation/{name}': digest(harness / name) for name in runners},
            str(PROFILE.relative_to(ROOT)): digest(PROFILE)}


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, separators=(',', ':'),
                                    allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def simulation(job):
    scenario, planning, motion, geometry, duration, scan_pattern = job
    case = evaluate(scenario, planning, motion, geometry, duration, scan_pattern=scan_pattern)
    case['group'] = 'regression' if scenario.name in REGRESSION_NAMES else 'representative'
    report = case['audit']
    print(json.dumps({key: report.get(key) for key in (
        'arrival_s', 'body_contact_s', 'wall_contact_s', 'min_person_gap_m', 'min_wall_gap_m',
        'forward_progress_m', 'stopped_s', 'velocity_candidates', 'elapsed_wall_s')},
        ensure_ascii=False, allow_nan=False), case['id'], flush=True)
    return case


def run(args):
    starting = sources()
    geometry, motion, _ = load_vehicle_profile(
        PROFILE, load_motion_config(PROFILE), require_execution=True)
    polygon = geometry.footprint
    if len(polygon) != 4 or not np.all((polygon == polygon.min(axis=0)) | (polygon == polygon.max(axis=0))):
        raise ValueError('The synthetic ground truth fixture requires a rectangular footprint')
    motion['collision_backend'] = 'cpu'
    library = args.pose_library.resolve(strict=True)
    FootprintSearch(library)
    planning = load_config()
    planning['pose_search']['native_library'] = str(library)
    planning['motion_constraints'] = planning_motion_constraints(motion)
    cpuinfo = Path('/proc/cpuinfo')
    cpu = next((line.split(':', 1)[1].strip() for line in cpuinfo.read_text().splitlines()
                if line.startswith('model name')), platform.processor()) if cpuinfo.is_file() else platform.processor()
    metadata = dict(policy=args.policy, timing=args.timing, source_root=str(ROOT), source_sha256=starting,
                    fixture_source_sha256={name: value for name, value in starting.items()
                                           if name.startswith('evaluation/')},
                    native_source_sha256={name: value for name, value in starting.items()
                                          if Path(name).suffix in NATIVE_EXTENSIONS},
                    python=platform.python_version(),
                    numpy=np.__version__, cpu=cpu, workers=args.jobs, duration_s=args.duration,
                    control_dt_s=DT, truth_dt_s=TRUTH_DT, pose_library=str(library),
                    pose_library_abi=POSE_SEARCH_ABI, pose_library_sha256=digest(library),
                    profile_sha256=digest(PROFILE), configured_comfort=planning['people']['comfort'],
                    simulated_sensors=dict(detection=asdict(DETECTION_COVERAGE),
                                           background=asdict(BACKGROUND_COVERAGE),
                                           track_timeout_s=TRACK_TIMEOUT_S,
                                           scan_association_age_s=SCAN_ASSOCIATION_AGE_S,
                                           scan_association_distance_m=SCAN_ASSOCIATION_DISTANCE_M,
                                           base_from_lidar=geometry.base_from_lidar.tolist(),
                                           pattern=args.scan_pattern,
                                           max_rays=(DENSE_SCAN_MAX_RAYS if args.scan_pattern == 'dense'
                                                     else load_environment_config()['max_rays']),
                                           azimuth_step_deg=SCAN_AZIMUTH_STEP_DEG,
                                           elevation_deg=SCAN_PATTERNS[args.scan_pattern],
                                           flat_floor_z_m=FLOOR_Z,
                                           scope='synthetic_first_returns_from_walls_floor_and_body_cylinders',
                                           limitations='snapshot geometry without chassis occlusion, calibrated beam angles or multi-return'),
                    thread_limits={name: os.environ.get(name)
                                   for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS')})
    dataset = dict(schema_version=2, metadata=metadata, scenarios=[])
    if args.representative:
        cases = [BY_NAME[name] for name in REPRESENTATIVE]
    elif args.case:
        cases = [case for name, case in BY_NAME.items() if name in args.case]
    else:
        cases = ONCOMING if args.oncoming else CASES
    jobs = [(configure(case, args), planning, motion, geometry, args.duration, args.scan_pattern) for case in cases]
    if args.jobs == 1:
        dataset['scenarios'].extend(map(simulation, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            dataset['scenarios'].extend(pool.map(simulation, jobs))
    if sources() != starting or digest(library) != metadata['pose_library_sha256']:
        raise RuntimeError('Evaluation code, production source or pose library changed during the run')
    identifiers = Counter(case['id'] for case in dataset['scenarios'])
    if any(count != 1 for count in identifiers.values()):
        raise ValueError(f'Duplicate scenario identifiers: {identifiers}')
    save(args.out / 'evaluation.json', dataset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    evaluate_cmd = commands.add_parser('run', help='Run closed-loop pedestrian simulations')
    evaluate_cmd.add_argument('--pose-library', required=True, type=Path)
    evaluate_cmd.add_argument('--out', required=True, type=Path)
    selection = evaluate_cmd.add_mutually_exclusive_group()
    selection.add_argument('--representative', action='store_true')
    evaluate_cmd.add_argument('--policy', choices=PEDESTRIAN_POLICIES, default=DEFAULT_PEDESTRIAN_POLICY)
    evaluate_cmd.add_argument('--switch-at', type=float, help='Switch once at the indicated simulation time (s)')
    evaluate_cmd.add_argument('--timing', choices=(*TIMINGS, 'original'), default='short')
    selection.add_argument('--case', action='append', choices=BY_NAME)
    selection.add_argument('--oncoming', action='store_true', help='Run only head-on, mirrored and delay cases')
    evaluate_cmd.add_argument('--scan-pattern', choices=SCAN_PATTERNS, default=DEFAULT_SCAN_PATTERN)
    evaluate_cmd.add_argument('--jobs', type=int, default=1)
    evaluate_cmd.add_argument('--duration', type=float, default=32.)
    compare_cmd = commands.add_parser('compare', help='Create an HTML report from two completed runs')
    compare_cmd.add_argument('--before', required=True, type=Path)
    compare_cmd.add_argument('--after', required=True, type=Path)
    compare_cmd.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.command == 'compare':
        from .build_page import compare

        compare(args.before, args.after, args.out)
    else:
        if args.jobs < 1 or not np.isfinite(args.duration) or args.duration < DT:
            evaluate_cmd.error('Use one or more workers and at least one 0.1 s tick')
        if args.switch_at is not None and not 0 <= args.switch_at <= args.duration:
            evaluate_cmd.error('Switch time must lie within the simulation')
        run(args)


if __name__ == '__main__':
    main()
