"""Run independent comparisons or render a saved experiment."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json
from pathlib import Path

from .scenarios import MAPS, SPECIAL_MAPS, CASES, SPECIAL, pairs


def execute(args):
    from .controllers import ALGORITHMS
    from .engine import LIBRARY, ROOT
    from .records import manifest, save, simulate, sources, summarize, empty_run

    keys = ('suite', 'maps', 'scenarios', 'seeds', 'algorithms', 'duration', 'jobs')
    params = {k: getattr(args, k) for k in keys}
    params['conditions'] = {}
    if args.config:
        overrides = json.loads(args.config.read_text())
        if set(overrides) - set(params):
            raise ValueError('Unknown experiment parameter')
        params.update(overrides)
    conditions = params['conditions']
    allowed = {'observation_latency_s', 'observation_period_s', 'background_latency_s', 'background_period_s',
               'control_phase_s', 'decision_s', 'write_s', 'actuation_latency_s', 'planning_s',
               'detection_noise_m', 'slow_ticks', 'dropped_ticks', 'timing_seed', 'missed_detection_rate'}
    if not isinstance(conditions, dict) or set(conditions) - allowed:
        raise ValueError(f'Unknown condition. Choose from {sorted(allowed)}')
    for name, choices in (('maps', (*MAPS, *SPECIAL_MAPS)), ('scenarios', (*CASES, *SPECIAL)),
                          ('algorithms', ALGORITHMS), ('seeds', None)):
        values = params[name]
        if name in ('maps', 'scenarios') and values is None:
            continue
        if not isinstance(values, list) or not values or len(set(values)) != len(values):
            raise ValueError(f'{name} requires distinct values')
        if choices and not set(values).issubset(choices):
            raise ValueError(f'{name} must be selected from {list(choices)}')
    if any(type(s) is not int or s < 0 for s in params['seeds']) or params['jobs'] < 1:
        raise ValueError('Expect non-negative seeds and at least one job')
    # A JSON override can change the scenario and therefore the required map.
    if args.operation == 'run':
        if params['scenarios'] is None:
            params['scenarios'] = ['cross_sync' if params['suite'] == 'interaction' else 'crossing']
        if params['maps'] is None:
            params['maps'] = list(dict.fromkeys(SPECIAL.get(name, 'hall') for name in params['scenarios']))
    experiments = pairs(params['suite'], params['maps'], params['scenarios'])
    params['pairs'] = experiments
    library = (args.pose_library or LIBRARY).resolve(strict=True)
    root = (args.output or ROOT / 'outputs/navigation/simulation' / datetime.now().strftime('%Y%m%d-%H%M%S')).resolve()
    metadata = manifest(library, params)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(f'Choose an empty directory. Existing results at {root}')
    save(root / 'manifest.json', metadata)
    print(root, flush=True)
    # No pedestrians or feedback noise in these controls. One run per layout and method.
    layouts = {m: c for m, c in experiments}
    controls = [(root, library, params, m, c, a) for m, c in layouts.items() for a in params['algorithms']]
    (root / 'empty').mkdir()
    with ProcessPoolExecutor(params['jobs']) as pool:
        free = dict(pool.map(empty_run, controls))
        save(root / 'empty' / 'summary.json', free)
        jobs = [(root, library, params, m, c, s, free) for s in params['seeds'] for m, c in experiments]
        rows = [row for batch in pool.map(simulate, jobs) for row in batch]
    if metadata['source_sha256'] != sources():
        raise RuntimeError('Simulation sources changed during the run')
    summarize(root, rows)
    if args.video:
        from .render import render
        render(root, 'mp4', None, None, 1., params['jobs'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='operation', required=True)
    for op in ('run', 'benchmark'):
        p = modes.add_parser(op)
        single = op == 'run'
        p.add_argument('--suite', choices=['basic', 'interaction', 'all'], default='all' if single else 'basic')
        p.add_argument('--map' if single else '--maps', nargs=1 if single else '+', choices=(*MAPS, *SPECIAL_MAPS),
                       dest='maps')
        p.add_argument('--scenario' if single else '--scenarios', nargs=1 if single else '+',
                       choices=(*CASES, *SPECIAL), dest='scenarios')
        p.add_argument('--seed' if single else '--seeds', nargs=1 if single else '+', type=int,
                       dest='seeds', default=[42])
        p.add_argument('--algorithms', nargs='+', default=['baseline', 'transit'],
                       help='Select baseline, prediction, transit or interaction')
        p.add_argument('--config', type=Path, help='JSON fields override CLI parameters')
        p.add_argument('--duration', type=float, default=30.)
        p.add_argument('--pose-library', type=Path)
        p.add_argument('--output', type=Path)
        p.add_argument('--jobs', type=int, default=1)
        p.add_argument('--video', action='store_true')
    p = modes.add_parser('render')
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--format', choices=('mp4', 'svg', 'html'), default='mp4')
    p.add_argument('--output', type=Path, help='Destination directory')
    p.add_argument('--algorithms', nargs='+')
    p.add_argument('--speed', type=float, default=1.)
    p.add_argument('--jobs', type=int, default=1)
    args = parser.parse_args()
    if args.operation == 'render':
        from .render import render
        try:
            render(args.input.resolve(), args.format, args.output, args.algorithms, args.speed, args.jobs)
        except (FileNotFoundError, ValueError) as error:
            parser.error(str(error))
    else:
        execute(args)


if __name__ == '__main__':
    main()
