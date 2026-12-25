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


def hardware_summary(samples):
    fields = ('cpu_package_c','cpu_busy_pct','gpu_temperature_c','gpu_sm_mhz',
              'gpu_memory_mhz','gpu_utilization_pct','sample_ms')
    result = {key:distribution([s[key] for s in samples if s.get(key) is not None]) for key in fields}
    peaks = [max(values) for s in samples if (values := [v for v in s['cpu_mhz'].values() if v is not None])]
    counts = [s['package_throttle_count'] for s in samples if s.get('package_throttle_count') is not None]
    delta = None
    if len(counts)>=2 and all(b>=a for a,b in zip(counts,counts[1:])):
        delta = counts[-1]-counts[0]
    return dict(samples=len(samples), package_throttle_delta=delta,
                cpu_peak_mhz=distribution(peaks), **result)


def map_and_goal_timings(trace, input_ready=None, packet_times=None):
    ready = {}
    first_control = {}
    control_ages, goal_ages = [], []
    warmup_start = warmup_ms = None
    previous = None
    consecutive = max_consecutive = reused = missing = 0
    goals = {}
    first_reference = {}
    publications = skipped = 0
    first_publication = last_publication = None
    reid_ms, applied_ms = [], []
    queued = {}
    waits = []
    input_to_publish = []
    has_goal_trace = False
    map_starts = {}
    stages = defaultdict(list)
    slow = []
    timeouts = []
    hardware = []
    for row in trace:
        event = row['event']
        stamp = row.get('measurement_stamp_s')
        if event == 'hardware_sample':
            hardware.append(row)
        elif event == 'slow_stage':
            slow.append(row)
            stages['slow_only_' + row['stage'] + '_ms'].append(row['wall_ms'])
        elif event == 't2_yolo_warmup_start':
            warmup_start = row['monotonic_s']
        elif event == 't2_yolo_warmup_done' and warmup_start is not None and not row.get('error'):
            warmup_ms = 1000 * (row['monotonic_s'] - warmup_start)
        elif event == 'map_submit':
            queued[stamp] = row['monotonic_s']
        elif event == 'map_start':
            if stamp in queued:
                waits.append(1000 * (row['monotonic_s'] - queued.pop(stamp)))
            map_starts[stamp] = row['monotonic_s']
        elif event == 'map_ready':
            if row.get('scene_binding'):
                ready[row['scene_binding']] = row['monotonic_s']
            if stamp not in map_starts:
                continue
            stages['map_wall_ms'].append(1000*(row['monotonic_s']-map_starts.pop(stamp)))
            if 'map_thread_cpu_ms' in row:
                stages['map_thread_cpu_ms'].append(row['map_thread_cpu_ms'])
        elif event == 'map_safety_sent':
            if not publications:
                first_publication = row['monotonic_s']
            last_publication = row['monotonic_s']
            publications += 1
            if input_ready is not None and stamp in input_ready:
                input_to_publish.append(1000 * (row['monotonic_s'] - input_ready[stamp]))
        elif event == 't2_reid_stable_skipped':
            skipped += 1
        elif event == 't2_reid_done':
            reid_ms.append(1000 * row['elapsed_s'])
        elif event == 't2_result_applied' and row.get('accepted') and stamp is not None:
            applied_ms.append(1000 * (row['apply_stamp_s'] - stamp))
        elif event == 'control_cycle':
            if row.get('reference_updated_mono') is not None:
                stages['reference_update_ms'].append(1000 * (row['reference_updated_mono'] - row['goal_checked_mono']))
            if packet_times is not None and row.get('packet_binding'):
                packet_times[row['packet_binding']] = row['control_started_mono'], row['controller_ended_mono']
            if row.get('proposal_reason') == 'certification_time_budget_exceeded':
                timeouts.append(row)
            for field in ('controller_wall_ms','controller_thread_cpu_ms'):
                if field in row:stages[field].append(row[field])
            has_goal_trace |= 'goal_key' in row
            scene = row.get('scene_binding')
            if scene is not None and stamp is not None:
                age = 1000 * (row['now'] - stamp)
                if scene in ready and scene not in first_control and 'goal_checked_mono' in row:
                    stages['map_ready_to_first_control_ms'].append(1000 * (row['goal_checked_mono'] - ready.pop(scene)))
                first_control.setdefault(scene, age)
                control_ages.append(age)
                if row.get('goal_key') is not None:
                    goal_ages.append(age)
                reused += int(scene == previous)
                consecutive = consecutive + 1 if scene == previous else 1
                max_consecutive = max(max_consecutive, consecutive)
                previous = scene
            else:
                missing += 1
                previous = None
            if row.get('goal_key') is not None:
                goal = (row['reference_epoch'], *row['goal_key'])
                goals.setdefault(goal, row['goal_checked_mono'])
            if row.get('reference_goal_key') is not None:
                key = (row['reference_epoch'], *row['reference_goal_key'])
                if key in goals:
                    first_reference.setdefault(key, 1000 * (row['reference_checked_mono'] - goals[key]))
    hz = None
    if publications > 1 and last_publication > first_publication:
        hz = (publications - 1) / (last_publication - first_publication)
    # Slow spans may end after the control record. Overlap alone does not establish causality.
    details = []
    for row in timeouts:
        start, end = row.get('controller_started_mono'), row.get('controller_ended_mono')
        overlaps = None
        if start is not None and end is not None:
            overlaps = [dict(stage=s['stage'], overlap_ms=1000*(min(end,s['ended_mono'])-max(start,s['started_mono'])),
                             thread_cpu_ms=s['thread_cpu_ms'])
                        for s in slow if s['started_mono'] < end and s['ended_mono'] > start]
        details.append(dict(sequence_id=row['sequence_id'], stamp_s=row['now'], wall_ms=row['controller_wall_ms'],
                            thread_cpu_ms=row.get('controller_thread_cpu_ms'), overlapping_slow_stages=overlaps))
    return dict(published_maps=publications, published_maps_per_wall_s=hz,
                hardware=hardware_summary(hardware),
                certification_timeouts=details,
                t2_warmup_ms=warmup_ms, t2_reid_stable_skipped=skipped, t2_reid_worker_ms=distribution(reid_ms),
                t2_accepted_source_age_ms=distribution(applied_ms),
                has_goal_use_trace=has_goal_trace,
                input_ready_to_map_sent_ms=distribution(input_to_publish),
                submit_to_map_start_ms=distribution(waits),
                map_source_to_first_control_ms=distribution(list(first_control.values())),
                control_map_age_ms=distribution(control_ages),
                control_map_age_with_goal_ms=distribution(goal_ages),
                control_map_reuse=dict(repeated_cycles=reused, maximum_consecutive_uses=max_consecutive,
                                       no_map_cycles=missing),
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
    packet_times = {}
    report = map_and_goal_timings(rows(directory, 'timing'), input_ready, packet_times)
    report['localization_wall_ms']=distribution(localization_wall)
    report['localization_thread_cpu_ms']=distribution(localization_cpu)
    safety_uses = {}
    gate_times = []
    safety_cpu=[]
    allowed, sent = {}, {}
    telemetry_dropped = 0
    for row in rows(directory, 'safety'):
        telemetry_dropped = max(telemetry_dropped, row.get('telemetry_dropped', 0))
        for use in row.get('grid_uses', ()):
            key = (use['measurement_stamp_s'], use['snapshot_id'])
            safety_uses.setdefault(key, 1000 * (use['source_clock_s'] - use['measurement_stamp_s']))
        key = row.get('proposal_binding')
        if key in packet_times and row.get('state') == 'allowed':
            start, end = packet_times[key]
            if 'decision_complete_mono' in row:
                allowed.setdefault(key, 1000 * (row['decision_complete_mono'] - end))
            if 'authorization_sent_mono' in row:
                sent.setdefault(key, 1000 * (row['authorization_sent_mono'] - start))
        if row.get('current_observation_revalidated') and 'total' in row['timing_ms']:
            gate_times.append(row['timing_ms']['total'])
            if 'decision_thread_cpu_ms' in row:safety_cpu.append(row['decision_thread_cpu_ms'])
    report.update(controller_result_to_first_allowed_ms=distribution(list(allowed.values())),
                  control_start_to_first_authorization_sent_ms=distribution(list(sent.values())),
                  map_source_to_first_safety_check_ms=distribution(list(safety_uses.values())),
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
    traces = {name: json.loads((directory / (name + '.summary.json')).read_text())
              for name in ('timing', 'timing_input')}
    report['trace_loss'] = {name: row['dropped'] for name, row in traces.items()}
    report['trace_peak_queued'] = {name: row.get('peak_queued') for name, row in traces.items()}
    metrics = summary.get('metrics') or {}
    report['process_resources'] = dict(main=metrics.get('process'), detector=metrics.get('detector_process'),
                                       input=(summary.get('source_metrics') or {}).get('process'))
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
