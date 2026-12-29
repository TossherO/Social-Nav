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
from .scenarios import DT, TRUTH_DT, SPECIAL, scenario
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


def empty_run(job):
    root, library, params, layout, name, method = job
    key = f'{layout}-{method}'
    case = replace(scenario(layout, name, 0), name=key, actors=(), **params['conditions'])
    if case.feedback_noise:
        raise ValueError('Noiseless feedback required for a shared empty-map control')
    result = run(case, *settings(library), params['duration'], algorithm=method)
    trace = result['trace']
    np.savez_compressed(root / 'empty' / f'{key}.npz', time_s=trace[:, 0], pose=trace[:, 1:4],
                        velocity=trace[:, 4:6])
    return key, {k: result[k] for k in ('outcome', 'arrival_s', 'path_length_m', 'budget_exits')}


def interaction_metrics(case, geometry, radius, data, empty, result):
    """Truth-only diagnostics. Measure crossing occupancy on the nominal straight corridor."""
    t, p, v, xy = (data[k] for k in ('time_s', 'pose', 'velocity', 'people_xy'))
    ok = result['arrival_s'] is not None and empty['arrival_s'] is not None
    result['robot_delay_s'] = result['arrival_s'] - empty['arrival_s'] if ok else None
    result['extra_path_m'] = result['path_length_m'] - empty['path_length_m'] if ok else None
    # Count a stop only after motion and before the terminal approach.
    active = (p[:, 0] < case.goal[0] - 1.) & (np.maximum.accumulate(v[:, 0]) > .1)
    stopped = (np.abs(v) <= .03).all(axis=1) & active
    result['stop_count'] = int(np.sum(stopped[1:] & ~stopped[:-1]))
    edges = np.flatnonzero(np.diff(np.r_[False, stopped[:-1], False]))
    result['longest_stop_s'] = float(np.max(t[edges[1::2]] - t[edges[::2]], initial=0.))
    slow = active & ~stopped & (abs(v[:, 0]) < .2)
    result['low_speed_s'] = float(np.diff(t)[slow[:-1]].sum())
    turns = np.sign(v[active & (abs(v[:, 1]) > .1), 1])
    result['turn_reversals'] = int(np.count_nonzero(np.diff(turns)))
    braking = np.flatnonzero(active & (np.maximum.accumulate(v[:, 0]) - v[:, 0] >= .1))
    result['first_slow_s'] = float(t[braking[0]]) if len(braking) else None
    result['detour_queries'] = sum(q['people_detour'] for q in result['ref_queries'])
    result['search_expansions'] = sum(q['expanded'] for q in result['ref_queries'])
    result['disconnected_queries'] = sum(q['disconnected'] for q in result['ref_queries'])
    frames = result['frames']
    first = next((i for i,f in enumerate(frames) if f['result']['reference']), len(frames))
    result['reference_gap_s'] = sum(frames[i+1]['t'] - frames[i]['t'] for i in range(first, len(frames)-1)
                                    if not frames[i]['result']['reference'])
    refs = [r['result']['reference'] for r in result['frames'] if r['result']['reference']]
    result['reference_changes'] = sum(a != b for a, b in zip(refs, refs[1:]))
    # The specialist routes are straight. Exclude the final approach and all
    # subsequent corrections, including a reversal across the cutoff.
    approaching = np.maximum.accumulate(p[:, 0]) < case.goal[0] - 2.
    result['approach_yaw_deg'] = result['approach_lateral_m'] = None
    if case.title in SPECIAL and approaching.any():
        result['approach_yaw_deg'] = float(np.degrees(abs(np.unwrap(p[approaching, 2]) - case.start[2]).max()))
        result['approach_lateral_m'] = float(abs(p[approaching, 1] - case.start[1]).max())
    # Use the pedestrian integration clock, not 10 ms subdivisions or a truncated final step.
    ticks = np.searchsorted(t, np.arange(0., t[-1]+1e-8, DT) - 1e-8)
    speed = np.linalg.norm(np.diff(xy[ticks], axis=0), axis=-1) / DT
    # An arrived walker is frozen on its goal. Exclude this artificial final velocity jump.
    arrival = np.array([a if a is not None else np.inf for a in result['walker_arrivals_s']])
    moving = t[ticks[2:], None] <= arrival + 1e-8
    # Goal approach and the programmed stop at a waypoint are not yielding.
    for i, walker in enumerate(case.actors):
        for goal in (walker.goal, walker.via):
            if goal:
                moving[:, i] &= np.linalg.norm(xy[ticks[2:], i] - goal, axis=1) > .5
    result['walker_peak_decel_mps2'] = (float(np.maximum(0., -np.diff(speed, axis=0)[moving]).max() / DT)
                                        if moving.any() else None)
    result['crossings'] = []
    result.update(pause_offset_s=None, pause_pass_s=None, restart_gap_m=None)
    x = p[:, :1] + np.cos(p[:, 2:3])*geometry.footprint[:, 0] - np.sin(p[:, 2:3])*geometry.footprint[:, 1]
    width = np.max(abs(geometry.footprint[:, 1])) + radius
    for i, w in enumerate(case.actors):
        if w.start[0] != w.goal[0] or (w.start[1] == w.goal[1] and not w.via):
            continue
        line = w.start[0]
        y = (xy[:, i, 1] - case.start[1]) * np.sign(w.start[1] - case.start[1])
        inside = np.flatnonzero(abs(y) <= width)
        chair = np.flatnonzero((x.min(axis=1) <= line+radius) & (x.max(axis=1) >= line-radius))
        gap = recovery = None
        if w.pause_s and len(case.actors) == 1:
            # Only count actual lateral motion and full clearance while the
            # pedestrian is still stopped. A planned detour is not a pass.
            events = {e['action']: e['t'] for e in result['walker_events'][i]}
            if 'pause' in events:
                start = events['pause']
                during = (t >= start) & (t < events.get('resume', np.inf))
                offset = abs(p[:, 1] - np.interp(start, t, p[:, 1])) >= .2
                passed = x.min(axis=1) > line + radius
                for key, condition in (('pause_offset_s', offset), ('pause_pass_s', passed)):
                    hit = np.flatnonzero(during & condition)
                    if hit.size:
                        result[key] = float(t[hit[0]] - start)
                if 'resume' in events:
                    after = t >= events['resume']
                    if after.any():
                        result['restart_gap_m'] = float(data['person_gap_m'][after, i].min())
        if len(inside) and abs(y[-1]) > width:
            clear = inside[-1] + 1
            before = v[:clear, 0].max()
            crossed = np.flatnonzero((t >= t[clear]) & (v[:, 0] >= .9 * before))
            if before > .1 and len(crossed):
                recovery = float(t[crossed[0]] - t[clear])
            if len(chair) and x[-1].min() > line+radius:
                gap = float(max(t[chair[0]] - t[clear], t[inside[0]] - t[chair[-1]+1]))
        result['crossings'].append(dict(actor=i+1, interval_s=gap, recovery_s=recovery))
    for field, key in (('cross_interval_s', 'interval_s'), ('recovery_s', 'recovery_s')):
        result[field] = result['crossings'][0][key] if len(result['crossings']) == 1 else None


def simulate(job):
    root, library, params, layout, name, seed, empty = job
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
        interaction_metrics(case, geometry, radius, arrays, empty[f'{layout}-{algorithm}'], result)
        np.savez_compressed(folder / f'{algorithm}.npz', **arrays)
        save(folder / f'{algorithm}.json', result)
        keys = ('algorithm', 'outcome', 'arrival_s', 'duration_s', 'collision_s', 'wall_contact_s',
                'body_contact_s', 'path_length_m', 'stopped_s', 'min_person_gap_m', 'min_wall_gap_m',
                'near_s', 'peak_deceleration_mps2', 'total_turn_rad', 'mean_walker_shift_m',
                'walker_holds', 'safety_veto_ticks', 'control_budget_overruns', 'robot_delay_s',
                'extra_path_m', 'max_lateral_m', 'stop_count', 'turn_reversals', 'first_slow_s',
                'longest_stop_s', 'low_speed_s', 'reference_gap_s', 'search_expansions', 'disconnected_queries',
                'reference_changes', 'detour_queries', 'walker_peak_decel_mps2', 'cross_interval_s', 'recovery_s',
                'approach_yaw_deg', 'approach_lateral_m', 'pause_offset_s', 'pause_pass_s', 'restart_gap_m')
        delays = [d for d in result['walker_delay_s'] if d is not None]
        rows.append(dict(map=layout, case=name, seed=seed, people=len(case.actors),
                         walker_delay_s=float(np.mean(delays)) if delays else None, walkers_paired=len(delays),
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
                                                         'min_person_gap_m', 'near_s', 'mean_walker_shift_m',
                                                         'stop_count', 'turn_reversals', 'reference_changes',
                                                         'longest_stop_s', 'low_speed_s', 'reference_gap_s',
                                                         'search_expansions')})
    save(root / 'summary.json', summary)
    print(json.dumps(summary, indent=2))
