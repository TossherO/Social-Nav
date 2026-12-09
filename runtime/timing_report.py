"""Summarize an integrated run recorded with --trace-timing, without loading ROS or CUDA."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np


def rows(directory, name):
    with (directory / (name + '.jsonl')).open() as stream:
        for line in stream:
            yield json.loads(line)


def distribution(values):
    if not values:
        return {'n': 0}
    p50, p95 = np.percentile(values, [50, 95])
    return dict(n=len(values), p50=float(p50), p95=float(p95), maximum=float(max(values)))


def map_and_goal_timings(trace, input_ready=None):
    first_control = {}
    goals = {}
    first_reference = {}
    publications = []
    queued = {}
    waits = []
    input_to_publish = []
    has_goal_trace = False
    map_starts = {}
    stages = defaultdict(list)
    for row in trace:
        event = row['event']
        stamp = row.get('measurement_stamp_s')
        if event == 'map_submit':
            queued[stamp] = row['monotonic_s']
        elif event == 'map_start':
            if stamp in queued:
                waits.append(1000 * (row['monotonic_s'] - queued.pop(stamp)))
            map_starts[stamp] = row['monotonic_s']
        elif event == 'map_ready' and stamp in map_starts:
            stages['map_wall_ms'].append(1000*(row['monotonic_s']-map_starts.pop(stamp)))
            if 'map_thread_cpu_ms' in row:
                stages['map_thread_cpu_ms'].append(row['map_thread_cpu_ms'])
        elif event == 'map_safety_sent':
            publications.append(row)
            if input_ready is not None and stamp in input_ready:
                input_to_publish.append(1000 * (row['monotonic_s'] - input_ready[stamp]))
        elif event == 'control_cycle':
            for field in ('controller_wall_ms','controller_thread_cpu_ms'):
                if field in row:stages[field].append(row[field])
            has_goal_trace |= 'goal_key' in row
            if row.get('scene_binding') is not None:
                first_control.setdefault(row['scene_binding'], 1000 * (row['now'] - stamp))
            if row.get('goal_key') is not None:
                goal = (row['reference_epoch'], *row['goal_key'])
                goals.setdefault(goal, row['goal_checked_mono'])
            if row.get('reference_goal_key') is not None:
                key = (row['reference_epoch'], *row['reference_goal_key'])
                if key in goals:
                    first_reference.setdefault(key, 1000 * (row['reference_checked_mono'] - goals[key]))
    hz = None
    if len(publications) > 1:
        elapsed = publications[-1]['monotonic_s'] - publications[0]['monotonic_s']
        if elapsed > 0:
            hz = (len(publications) - 1) / elapsed
    return dict(published_maps=len(publications), published_maps_per_wall_s=hz,
                has_goal_use_trace=has_goal_trace,
                input_ready_to_map_sent_ms=distribution(input_to_publish),
                submit_to_map_start_ms=distribution(waits),
                map_source_to_first_control_ms=distribution(list(first_control.values())),
                observed_goal_revisions=len(goals),
                goal_to_first_available_reference_ms=distribution(list(first_reference.values())),
                host_stage_timings_ms={name:distribution(values) for name,values in stages.items()})


def summarize(directory):
    directory = Path(directory)
    summary = json.loads((directory / 'summary.json').read_text())
    input_ready = {}
    localization_wall,localization_cpu=[],[]
    for row in rows(directory, 'timing_input'):
        stamp=row.get('measurement_stamp_s')
        if row['event']=='input_ready':
            input_ready[stamp]=row['monotonic_s']
        elif row['event']=='localization_done' and stamp in input_ready:
            localization_wall.append(1000*(row['monotonic_s']-input_ready[stamp]))
            if 'thread_cpu_ms' in row:localization_cpu.append(row['thread_cpu_ms'])
    report = map_and_goal_timings(rows(directory, 'timing'), input_ready)
    report['localization_wall_ms']=distribution(localization_wall)
    report['localization_thread_cpu_ms']=distribution(localization_cpu)
    safety_uses = {}
    gate_times = []
    safety_cpu=[]
    telemetry_dropped = 0
    for row in rows(directory, 'safety'):
        telemetry_dropped = max(telemetry_dropped, row.get('telemetry_dropped', 0))
        for use in row.get('grid_uses', ()):
            key = (use['measurement_stamp_s'], use['snapshot_id'])
            safety_uses.setdefault(key, 1000 * (use['source_clock_s'] - use['measurement_stamp_s']))
        if row.get('current_observation_revalidated') and 'total' in row['timing_ms']:
            gate_times.append(row['timing_ms']['total'])
            if 'decision_thread_cpu_ms' in row:safety_cpu.append(row['decision_thread_cpu_ms'])
    report.update(map_source_to_first_safety_check_ms=distribution(list(safety_uses.values())),
                  active_safety_wall_ms=distribution(gate_times), safety_telemetry_dropped=telemetry_dropped)
    report['active_safety_decision_thread_cpu_ms']=distribution(safety_cpu)
    dwa = []
    for row in rows(directory, 'control'):
        proposal = row.get('proposal') or {}
        if proposal.get('control_mode') == 'dwa' and proposal.get('candidate_count', 0) > 0:
            dwa.append(row['compute_ms'])
    report['control_with_dwa_candidates_ms'] = distribution(dwa)
    times = defaultdict(list)
    events = Counter()
    exits = Counter()
    for row in rows(directory, 'reference'):
        events[row['event']] += 1
        if row['event'] not in ('discarded', 'reference_ready'):
            continue
        native_search = any(a.get('expanded') is not None for a in row.get('search_attempts', ()))
        group = 'native_search' if native_search else 'no_native_search'
        exits[(group, row.get('result_reason') or row.get('result_status') or 'no_result')] += 1
        for field in ('elapsed_ms','compute_ms','worker_process_cpu_ms'):
            if field in row:times[field].append(row[field])
    report['reference_events'] = dict(events)
    report['reference_outcomes'] = {'/'.join(key): n for key, n in exits.items()}
    report['reference_timings_ms'] = {k: distribution(v) for k, v in sorted(times.items())}
    report['run_counts'] = summary['counts']
    report['map_scheduling'] = summary.get('map_scheduling')
    report['trace_loss'] = {name: json.loads((directory / (name + '.summary.json')).read_text())['dropped']
                            for name in ('timing', 'timing_input')}
    if (directory / 'people.jsonl').is_file():
        detection = defaultdict(list)
        for row in rows(directory, 'people'):
            timing = row.get('timing_s', {})
            for field in ('detector','tracking','pipeline','input_to_detector'):
                if field in timing:detection[field].append(1000*timing[field])
        report['detection_tracking_ms'] = {name:distribution(values) for name,values in detection.items()}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='run directory containing timing.jsonl and summary.json')
    print(json.dumps(summarize(parser.parse_args().run), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
