"""Machine-readable paired records and metrics. Never consumed by navigation."""

from dataclasses import asdict, replace
import csv
import hashlib
import json
import os
from pathlib import Path
import platform

import numpy as np

from navigation.control.dwa import load_config as dwa_config
from navigation.planning.reference import load_config as reference_config

from .crowd import Crowd
from .engine import ROOT, PROFILE, run, settings
from .scenarios import DT, TRUTH_DT, scenario
from .sensors import BACKGROUND_COVERAGE, DETECTION_COVERAGE


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n',
                    encoding='utf-8')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    paths = [PROFILE]
    for name in ('simulation', 'navigation', 'perception/environment'):
        paths.extend(p for p in (ROOT / name).rglob('*')
                     if p.suffix in ('.py', '.cpp', '.h', '.yaml', '.json') and p.is_file()
                     and p != ROOT / 'simulation/render.py')
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}


def manifest(library, params):
    cpuinfo = Path('/proc/cpuinfo')
    cpu = next((line.split(':', 1)[1].strip() for line in cpuinfo.read_text().splitlines()
                if line.startswith('model name')), platform.processor()) if cpuinfo.exists() else platform.processor()
    planning, motion, geometry = settings(library)
    return dict(parameters=params, source_sha256=sources(), pose_library_sha256=digest(library),
                cpu=cpu, python=platform.python_version(), numpy=np.__version__,
                threads={k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
                control_dt_s=DT, max_integration_dt_s=TRUTH_DT, footprint_m=geometry.footprint.tolist(),
                detector=asdict(DETECTION_COVERAGE), scan=asdict(BACKGROUND_COVERAGE),
                planning=planning, motion=motion, dwa=dwa_config(), reference=reference_config())


def unimpeded(case, radius, duration):
    """Counterfactual with other pedestrians still present, no wheelchair."""
    group = Crowd(case, radius)
    coords = [[w.xy for w in group.walkers]]
    for k in range(round(duration / DT)):
        group.step(k * DT)
        coords.append([w.xy for w in group.walkers])
    return np.asarray(coords), [w.arrival for w in group.walkers]


def distances(xy):
    return np.linalg.norm(np.diff(xy, axis=0), axis=-1).sum(axis=0)


def evaluate(result, free, arrivals):
    trace = result.pop('trace')
    n = len(arrivals)
    t = trace[:, 0]
    xy = trace[:, 7+n:].reshape(len(t), n, 2)
    frame = np.clip(t / DT, 0., len(free) - 1)
    k = np.minimum(frame.astype(int), len(free) - 2)
    counter = free[k] + (frame - k)[:, None, None] * (free[k+1] - free[k])
    gaps = trace[:, 7:7+n]
    shift = np.linalg.norm(xy - counter, axis=-1)
    delays = [round(a - b, 6) if a is not None and b is not None and b <= t[-1] + 1e-8 else None
              for a, b in zip(result['walker_arrivals_s'], arrivals)]
    rates = np.diff(trace[:, 4:6], axis=0) / np.maximum(np.diff(t)[:, None], 1e-9)
    result.update(walker_delay_s=delays, walker_path_delta_m=(distances(xy) - distances(counter)).tolist(),
                  max_walker_shift_m=shift.max(axis=0).tolist(),
                  mean_walker_shift_m=(float(np.average((shift[:-1] + shift[1:]).mean(axis=1)/2, weights=np.diff(t)))
                                       if len(t) > 1 else None),
                  near_s=float(np.diff(t)[gaps[:-1].min(axis=1) < .3].sum()),
                  peak_deceleration_mps2=float(max(0., -rates[:, 0].min())) if len(t) > 1 else None,
                  total_turn_rad=float(abs(np.diff(np.unwrap(trace[:, 3]))).sum()))
    return dict(time_s=t, pose=trace[:, 1:4], velocity=trace[:, 4:6], wall_gap_m=trace[:, 6],
                person_gap_m=gaps, people_xy=xy, no_chair_xy=counter)


def simulate(job):
    root, library, params, layout, name, seed = job
    case = replace(scenario(layout, name, seed), **params['conditions'])
    planning, motion, geometry = settings(library)
    folder = root / case.name
    folder.mkdir()
    radius = planning['people']['body_radius_m']
    free, arrivals = unimpeded(case, radius, params['duration'])
    save(folder / 'scene.json', dict(case=asdict(case), map=layout, radius_m=radius,
                                     no_chair_arrival_s=arrivals, algorithms=params['algorithms']))
    rows = []
    for algorithm in params['algorithms']:
        result = run(case, planning, motion, geometry, params['duration'], algorithm=algorithm)
        arrays = evaluate(result, free, arrivals)
        np.savez_compressed(folder / f'{algorithm}.npz', **arrays)
        save(folder / f'{algorithm}.json', result)
        keys = ('algorithm', 'outcome', 'arrival_s', 'duration_s', 'collision_s', 'wall_contact_s',
                'body_contact_s', 'path_length_m', 'stopped_s', 'min_person_gap_m', 'min_wall_gap_m',
                'near_s', 'peak_deceleration_mps2', 'total_turn_rad', 'mean_walker_shift_m',
                'walker_holds', 'safety_veto_ticks', 'control_budget_overruns')
        rows.append(dict(map=layout, case=name, seed=seed, people=len(case.actors),
                         **{key: result[key] for key in keys}, reference_queries=len(result['ref_queries']),
                         contact_v_mps=None if result['contact_velocity'] is None else result['contact_velocity'][0],
                         eval_p95_ms=(result['velocity_eval_ms'] or {}).get('p95'),
                         budget_exits=sum(result['budget_exits'].values())))
        print(case.name, algorithm, result['outcome'], f"{result['duration_s']:.2f}s",
              f"gap={result['min_person_gap_m']:.3f}m", flush=True)
    return rows


def summarize(root, rows):
    with (root / 'episodes.csv').open('w', encoding='utf-8', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    methods = list(dict.fromkeys(r['algorithm'] for r in rows))
    def identity(r):
        return r['map'], r['case'], r['seed']
    paired = set.intersection(*({identity(r) for r in rows if r['algorithm'] == a and r['outcome'] == 'arrived'}
                                for a in methods))
    summary = {}
    for algorithm in methods:
        sample = [r for r in rows if r['algorithm'] == algorithm]
        common = [r for r in sample if identity(r) in paired]
        counts = {key: sum(r['outcome'] == key for r in sample) for key in ('arrived', 'contact', 'timeout')}
        summary[algorithm] = dict(**counts, episodes=len(sample), paired_arrivals=len(common),
                                  budget_exits=sum(r['budget_exits'] for r in sample),
                                  paired_mean={k: float(np.mean([r[k] for r in common])) if common else None
                                               for k in ('arrival_s', 'stopped_s', 'path_length_m',
                                                         'min_person_gap_m', 'near_s', 'mean_walker_shift_m')})
    save(root / 'summary.json', summary)
    print(json.dumps(summary, indent=2))
