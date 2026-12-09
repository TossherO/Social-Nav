"""Run one navigation version offline or compare two saved evaluations."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform

import numpy as np

from navigation.control.vehicle import load_vehicle_profile
from navigation.planning.backend import FootprintSearch, POSE_SEARCH_ABI
from navigation.planning.inputs import load_config
from navigation.planning.motion import load_motion_config, planning_motion_constraints
from perception.environment.layers import load_config as load_environment_config

from .near_simulation import CASES, COMFORT_CASES, REGRESSION, evaluate
from .simulate import (BACKGROUND_COVERAGE, DEFAULT_SCAN_PATTERN, DENSE_SCAN_MAX_RAYS, DETECTION_COVERAGE,
                       DT, FLOOR_Z, PROFILE, ROOT, SCAN_ASSOCIATION_AGE_S, SCAN_ASSOCIATION_DISTANCE_M,
                       SCAN_AZIMUTH_STEP_DEG, SCAN_PATTERNS, TRACK_TIMEOUT_S, TRUTH_DT)


REGRESSION_NAMES = {case.name for case in REGRESSION}
NATIVE_EXTENSIONS = ('.c', '.cc', '.cpp', '.cu', '.h', '.hpp', '.cuh')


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
    runners = ('__main__.py', 'simulate.py', 'near_simulation.py', 'replay_bags.py', 'near_recorded_window.py')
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
    scenario, comfort, planning, motion, geometry, duration, scan_pattern = job
    if comfort is not None:
        planning = deepcopy(planning)
        planning['people']['comfort'] = comfort
    case = evaluate(scenario, planning, motion, geometry, duration, scan_pattern=scan_pattern)
    case['group'] = 'regression' if scenario.name in REGRESSION_NAMES else 'representative'
    if comfort is not None:
        case.update(id=f'{scenario.name}@{comfort:g}', group='comfort', comfort=comfort,
                    title=f'{scenario.title} · 舒适度 {comfort:g}')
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
    if args.comfort and 'comfort' not in planning['people']:
        raise ValueError('This source tree does not provide people.comfort')
    cpuinfo = Path('/proc/cpuinfo')
    cpu = next((line.split(':', 1)[1].strip() for line in cpuinfo.read_text().splitlines()
                if line.startswith('model name')), platform.processor()) if cpuinfo.is_file() else platform.processor()
    metadata = dict(source_root=str(ROOT), source_sha256=starting,
                    fixture_source_sha256={name: value for name, value in starting.items()
                                           if name.startswith('evaluation/')},
                    native_source_sha256={name: value for name, value in starting.items()
                                          if Path(name).suffix in NATIVE_EXTENSIONS},
                    python=platform.python_version(),
                    numpy=np.__version__, cpu=cpu, workers=args.jobs, duration_s=args.duration,
                    control_dt_s=DT, truth_dt_s=TRUTH_DT, pose_library=str(library),
                    pose_library_abi=POSE_SEARCH_ABI, pose_library_sha256=digest(library),
                    profile_sha256=digest(PROFILE), configured_comfort=planning['people'].get('comfort'),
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
    if args.suite in ('all', 'simulation'):
        selected = [case for case in CASES if not args.case or case.name in args.case]
        jobs = [(case, None, planning, motion, geometry, args.duration, args.scan_pattern) for case in selected]
        jobs += [(case, value, planning, motion, geometry, args.duration, args.scan_pattern)
                 for case in selected if args.case or case.name in COMFORT_CASES for value in args.comfort]
        if args.jobs == 1:
            dataset['scenarios'].extend(map(simulation, jobs))
        else:
            with ProcessPoolExecutor(max_workers=args.jobs) as pool:
                dataset['scenarios'].extend(pool.map(simulation, jobs))
    if args.suite in ('all', 'recorded'):
        from .near_recorded_window import windows
        from .replay_bags import recordings

        dataset['scenarios'].extend(recordings())
        dataset['scenarios'].extend(windows(planning))
    if sources() != starting or digest(library) != metadata['pose_library_sha256']:
        raise RuntimeError('Evaluation code, production source or pose library changed during the run')
    identifiers = Counter(case['id'] for case in dataset['scenarios'])
    if any(count != 1 for count in identifiers.values()):
        raise ValueError(f'Duplicate scenario identifiers: {identifiers}')
    save(args.out / 'evaluation.json', dataset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    evaluate_cmd = commands.add_parser('run', help='Run the loaded production navigation version')
    evaluate_cmd.add_argument('--pose-library', required=True, type=Path)
    evaluate_cmd.add_argument('--out', required=True, type=Path)
    evaluate_cmd.add_argument('--suite', choices=('all', 'simulation', 'recorded'), default='all')
    evaluate_cmd.add_argument('--case', action='append', choices=[case.name for case in CASES])
    evaluate_cmd.add_argument('--scan-pattern', choices=SCAN_PATTERNS, default=DEFAULT_SCAN_PATTERN)
    evaluate_cmd.add_argument('--comfort', action='append', type=float, default=[])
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
        if any(not 0 <= value <= 1 for value in args.comfort):
            evaluate_cmd.error('Comfort must be in [0, 1]')
        if args.suite == 'recorded' and (args.case or args.comfort):
            evaluate_cmd.error('Case and comfort selections apply to synthetic scenarios')
        args.comfort = list(dict.fromkeys(args.comfort))
        run(args)


if __name__ == '__main__':
    main()
