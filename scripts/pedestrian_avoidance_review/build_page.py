"""Render two recorded evaluations without rerunning either version."""

import json
from pathlib import Path

import numpy as np

from .near_simulation import FIELDS as SIMULATION_FIELDS
from .replay_bags import FIELDS as BAG_FIELDS


RECORDED_FIELDS = (
    ('共同支持的控制周期', 'ticks'),
    ('终点相对起点的位移（m）', 'displacement_m'),
    ('最近跟踪圆的观测间距（m）', 'track_gap_m'),
    ('前进指令归零帧', 'command_zero_ticks'),
    ('最大反馈速度跳变（m/s 每 0.1 s）', 'max_step_mps'),
    ('实际速度候选', 'velocity_candidates'),
    ('实际速度评估帧', 'evaluated_ticks'),
    ('进入速度评估前退出帧', 'early_exit_ticks'),
    ('实际速度评估 P95（ms）', 'evaluated_p95_ms'),
)


def load(directory):
    path = directory / 'evaluation.json' if directory.is_dir() else directory
    dataset = json.loads(path.read_text(encoding='utf-8'))
    if dataset['schema_version'] != 2:
        raise ValueError(f'Unsupported evaluation schema in {path}')
    return dataset


def recorded_statistics(frames):
    rows = [frame['result'] for frame in frames]
    gaps = [person['observation_gap_m'] for frame in frames for person in frame['people']]
    evaluated = [row['ms'] for row in rows if row['candidates']]
    speed = [row['velocity'][0] for row in rows]
    poses = [row['pose'][:2] for row in rows]
    return dict(
        ticks=len(rows), displacement_m=float(np.linalg.norm(np.subtract(poses[-1], poses[0]))),
        track_gap_m=min(gaps, default=None),
        command_zero_ticks=sum(abs(row['command'][0]) <= .03 for row in rows),
        max_step_mps=float(np.max(np.abs(np.diff(speed)), initial=0.)),
        velocity_candidates=sum(row['candidates'] for row in rows),
        evaluated_ticks=len(evaluated), early_exit_ticks=len(rows) - len(evaluated),
        evaluated_p95_ms=float(np.percentile(evaluated, 95)) if evaluated else None,
    )


def matching(old, new, fields):
    for field in fields:
        if old[field] != new[field]:
            raise ValueError(f'Paired evidence differs in {field}')


def frame_pairs(old, new, kind):
    if kind != 'simulation':
        if kind == 'bag' and len(old) != len(new):
            raise ValueError('Fixed-feedback traces cover different observations')
        if not old or not new:
            raise ValueError('Recorded traces have no common observations')
        fields = ('t', 'scene_binding', 'packet_binding', 'source_stamp_s', 'scene_stamp_s')
        fields += ('source_sequence', 'reference_binding') if kind == 'bag' else ('recorded_pose',)
        for left, right in zip(old, new):
            matching(left, right, fields)
        old, new = old[:len(new)], new[:len(old)]
    joined = {}
    side_fields = ('result', 'observation') if kind == 'simulation' else ('result',)
    for label, frames in (('baseline', old), ('updated', new)):
        for frame in frames:
            primary = joined.setdefault(frame['t'], {key: value for key, value in frame.items()
                                                     if key not in side_fields})
            sample = dict(frame['result'])
            if frame['people'] != primary['people']:
                sample['people'] = frame['people']
            if kind == 'simulation' and 'observation' in frame:
                sample['observation'] = frame['observation']
            primary[label] = sample
    return [joined[stamp] for stamp in sorted(joined)]


def pair(old, new):
    kind = new['kind']
    matching(old, new, ('kind', 'footprint'))
    left, right = old['audit'], new['audit']
    frames = frame_pairs(old['frames'], new['frames'], kind)
    audit = dict(baseline=left, updated=right)
    overview = None
    if kind == 'simulation':
        matching(old, new, ('fixture',))
        fields, old_metrics, new_metrics = SIMULATION_FIELDS, left, right
    elif kind == 'bag':
        matching(left, right, ('bag_fingerprint', 'map_layers_sha256', 'cycles_sha256', 'control_sha256'))
        fields, old_metrics, new_metrics = BAG_FIELDS, left, right
        audit['velocity_changed_cycles'] = sum(
            not np.allclose(frame['baseline']['velocity'], frame['updated']['velocity'], atol=1e-7, rtol=0.)
            for frame in frames)
        checked = [frame for frame in frames
                   if all(frame[side].get('safety_velocity') is not None for side in ('baseline', 'updated'))]
        audit['comparable_safety_velocity_cycles'] = len(checked)
        audit['safety_velocity_changed_cycles'] = sum(
            not np.allclose(frame['baseline']['safety_velocity'], frame['updated']['safety_velocity'],
                            atol=1e-7, rtol=0.) for frame in checked)
    else:
        matching(left, right, ('goal', 'start_t', 'start_pose', 'start_velocity', 'bag_fingerprint',
                                'cycles_sha256', 'control_sha256', 'map_layers_sha256',
                                'execution_motion_profile_sha256'))
        common = len(frames)
        old_metrics = recorded_statistics(old['frames'][:common])
        new_metrics = recorded_statistics(new['frames'][:common])
        fields = RECORDED_FIELDS
        audit.update(shared_ticks=common, shared_end_bag_s=frames[-1]['t'])
        overview = f'共同有效范围为 {common} 个控制周期，截止录包时间 {frames[-1]["t"]:.2f} s。'
    metrics = [dict(label=label, baseline=old_metrics.get(key), updated=new_metrics.get(key))
               for label, key in fields]
    return {**new, 'frames': frames, 'audit': audit, 'metrics': metrics, 'overview': overview}


def input_paths(audit, root):
    located = dict(audit)
    for field in ('bag', 'static_map', 'map_path', 'execution_motion_profile'):
        if not located.get(field):
            continue
        path = Path(located[field])
        if path.is_relative_to(root):
            located[field] = path.relative_to(root).as_posix()
    return located


def count(cases, side):
    rows = [case['audit'][side] for case in cases]
    p95 = [row['velocity_eval_p95_ms'] for row in rows if row['velocity_eval_p95_ms'] is not None]
    return dict(
        cases=len(rows),
        arrivals=sum(row['arrival_s'] is not None for row in rows),
        body_contacts=sum(row['body_contact_s'] is not None for row in rows),
        wall_contacts=sum(row['wall_contact_s'] is not None for row in rows),
        median_case_velocity_evaluated_p95_ms=float(np.median(p95)) if p95 else None,
        velocity_candidates=sum(row.get('velocity_candidates', 0) for row in rows),
        velocity_evaluated_ticks=sum(row.get('velocity_evaluated_ticks', 0) for row in rows),
        early_exit_ticks=sum(row.get('velocity_early_exits', 0) for row in rows),
        reference_queries=sum(row['reference_queries'] for row in rows),
        stopped_s=round(sum(row['stopped_s'] for row in rows), 2),
        controller_budget_overruns=sum(row['control_budget_overruns'] for row in rows),
    )


def compare(before, after, out):
    baseline, updated = load(before), load(after)
    old, new = baseline['metadata'], updated['metadata']
    matching(old, new, ('duration_s', 'control_dt_s', 'truth_dt_s', 'pose_library_sha256', 'profile_sha256'))
    matching(old['source_sha256'], new['source_sha256'],
             tuple(name for name in old['source_sha256'] if name.startswith('evaluation/')
                   and name != 'evaluation/__main__.py'))
    previous = {case['id']: case for case in baseline['scenarios']}
    current = {case['id']: case for case in updated['scenarios']}
    if any(case['kind'] == 'simulation' for scenarios in (previous, current) for case in scenarios.values()):
        missing = object()
        if old.get('simulated_sensors', missing) != new.get('simulated_sensors', missing):
            raise ValueError('Paired evidence differs in simulated_sensors')
    if previous.keys() != {case['id'] for case in current.values() if case.get('group') != 'comfort'}:
        raise ValueError('Before and after must contain matching base scenarios')
    cases = []
    for case in current.values():
        counterpart = previous[case['id'].split('@', 1)[0]]
        compared = pair(counterpart, case)
        for side, metadata in (('baseline', old), ('updated', new)):
            compared['audit'][side] = input_paths(compared['audit'][side], Path(metadata['source_root']))
        if case.get('group') == 'comfort':
            compared['source'] += ' 改造前沿用冻结版本配置，改造后使用场景所列舒适度。'
        cases.append(compared)
    aggregates = {
        group: {side: count([case for case in cases if case.get('group') == group], side)
                for side in ('baseline', 'updated')}
        for group in ('regression', 'representative')
    }
    for case in cases:
        group = case.get('group')
        if group in aggregates:
            left, right = (aggregates[group][side] for side in ('baseline', 'updated'))
            scope = '开发回归' if group == 'regression' else '代表场景'
            case['overview'] = (f'{scope}共 {left["cases"]} 例。到达 {left["arrivals"]} → {right["arrivals"]} 例，'
                                f'人车身体接触 {left["body_contacts"]} → {right["body_contacts"]} 例，'
                                f'墙体接触 {left["wall_contacts"]} → {right["wall_contacts"]} 例。')
        if group == 'comfort':
            related = sorted((item for item in cases if item.get('group') == group
                              and item['audit']['updated']['scenario'] == case['audit']['updated']['scenario']),
                             key=lambda item: item['comfort'])
            case['overview'] = '；'.join(
                f'舒适度 {item["comfort"]:g}，人车净距 {item["audit"]["updated"]["min_person_gap_m"]:.2f} m，'
                f'沿任务方向前进 {item["audit"]["updated"]["forward_progress_m"]:.2f} m'
                for item in related) + '。'
    groups = {'representative': 0, 'comfort': 1, 'recorded': 2, 'bag': 3, 'regression': 4}
    cases.sort(key=lambda case: groups[case.get('group', case['kind'])])
    encoded = json.dumps(cases, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    template = Path(__file__).with_name('timeline.html').read_text(encoding='utf-8')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'index.html').write_text(template.replace('{{REPLAY_JSON}}', encoded), encoding='utf-8')
    summary = dict(
        aggregates=aggregates, source=dict(baseline=old, updated=new),
        methodology=dict(
            artificial_inputs='所有合成场景用于开发和回归。行人按已定义的轨迹前进，反应行人仅使用当前接近状态。',
            contact='仿真以每 0.01 s 的车体与圆形行人身体、墙面的几何距离判断接触。任一接触发生即结束该例。',
            brake='当前反馈不低于 0.10 m/s 且安全指令低于反馈至少 0.08 m/s 记作首次降速。'
                  '有初始速度的场景只统计前 8 s。纵向反馈不高于 0.03 m/s 后达到 0.08 m/s 记作重新前进。',
            timings='控制周期在逻辑时间内为 0.1 s。后台参考和安全指令按下一逻辑周期交付。'
                    '候选统计分开记录有实际速度评估的周期与提前退出的周期。'
                    '耗时以 CPU 墙钟计，各阶段分位数分别统计。',
            recorded='固定反馈重算使用当时保存的栅格、目标与参考。半闭环对比限双方都在原位姿证据范围的周期。',
        ),
        scenarios=[{key: value for key, value in case.items() if key != 'frames'} for case in cases],
    )
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False,
                                                 separators=(',', ':')) + '\n', encoding='utf-8')
