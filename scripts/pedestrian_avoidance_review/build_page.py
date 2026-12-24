"""Render two saved simulations without rerunning either version."""

import json
from pathlib import Path

import numpy as np

from .near_simulation import FIELDS as SIMULATION_FIELDS


def load(directory):
    path = directory / 'evaluation.json' if directory.is_dir() else directory
    dataset = json.loads(path.read_text(encoding='utf-8'))
    if dataset['schema_version'] != 2:
        raise ValueError(f'Unsupported evaluation schema in {path}')
    return dataset


def matching(old, new, fields):
    for field in fields:
        if old[field] != new[field]:
            raise ValueError(f'Paired evidence differs in {field}')


def frame_pairs(old, new):
    joined = {}
    for label, frames in (('baseline', old), ('updated', new)):
        for frame in frames:
            primary = joined.setdefault(frame['t'], {key: value for key, value in frame.items()
                                                     if key not in ('result', 'observation')})
            sample = dict(frame['result'])
            if frame['people'] != primary['people']:
                sample['people'] = frame['people']
            if 'observation' in frame:
                sample['observation'] = frame['observation']
            primary[label] = sample
    return [joined[stamp] for stamp in sorted(joined)]


def pair(old, new):
    matching(old, new, ('kind', 'footprint', 'fixture', 'group'))
    frames = frame_pairs(old['frames'], new['frames'])
    left, right = old['audit'], new['audit']
    metrics = [dict(label=label, baseline=left.get(key), updated=right.get(key))
               for label, key in SIMULATION_FIELDS]
    return {**new, 'frames': frames, 'audit': dict(baseline=left, updated=right), 'metrics': metrics}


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
             ('evaluation/simulate.py', 'evaluation/near_simulation.py'))
    matching(old, new, ('simulated_sensors',))
    for dataset in (baseline, updated):
        scenarios = dataset['scenarios']
        if not scenarios or len({case['id'] for case in scenarios}) != len(scenarios):
            raise ValueError('A nonempty set of unique scenarios is required')
        if any(case['kind'] != 'simulation' or case['group'] not in ('representative', 'regression')
               or not case['frames'] for case in scenarios):
            raise ValueError('Only completed simulation traces can be compared')
    previous = {case['id']: case for case in baseline['scenarios']}
    if previous.keys() != {case['id'] for case in updated['scenarios']}:
        raise ValueError('Before and after must contain matching scenarios')
    cases = [pair(previous[case['id']], case) for case in updated['scenarios']]
    aggregates = {
        group: {side: count([case for case in cases if case.get('group') == group], side)
                for side in ('baseline', 'updated')}
        for group in ('regression', 'representative')
    }
    for case in cases:
        group = case.get('group')
        left, right = (aggregates[group][side] for side in ('baseline', 'updated'))
        scope = '开发回归' if group == 'regression' else '代表场景'
        case['overview'] = (f'{scope}共 {left["cases"]} 例。到达 {left["arrivals"]} → {right["arrivals"]} 例，'
                            f'人车身体接触 {left["body_contacts"]} → {right["body_contacts"]} 例，'
                            f'墙体接触 {left["wall_contacts"]} → {right["wall_contacts"]} 例。')
    cases.sort(key=lambda case: case['group'] == 'regression')
    encoded = json.dumps(cases, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    template = Path(__file__).with_name('timeline.html').read_text(encoding='utf-8')
    labels = {'interaction': '交互模式', 'transit': '通行模式', 'baseline': '重构前'}
    left, right = labels.get(old.get('policy')), labels.get(new.get('policy'))
    if not left or not right or left == right:
        left, right = '改造前', '改造后'
    elif any(case['fixture'].get('switch_at_s') is not None for case in cases):
        left, right = '起始为' + left, '起始为' + right
    template = template.replace('{{LEFT}}', left).replace('{{RIGHT}}', right)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'index.html').write_text(template.replace('{{REPLAY_JSON}}', encoded), encoding='utf-8')
    summary = dict(
        aggregates=aggregates, source=dict(baseline=old, updated=new),
        methodology=dict(
            artificial_inputs='所有合成场景用于开发和回归。行人按已定义的轨迹前进，反应行人仅使用当前接近状态。',
            contact='仿真以每 0.01 s 的车体与圆形行人身体、墙面的几何距离判断接触。任一接触发生即结束该例。',
            brake='当前反馈不低于 0.10 m/s 且安全指令低于反馈至少 0.08 m/s 记作首次降速。'
                  '有初始速度的场景只统计前 8 s。纵向反馈不高于 0.03 m/s 后达到 0.08 m/s 记作重新前进。',
            timings='控制周期在逻辑时间内为 0.1 s。后台查询在模拟完成后按控制周期取回。指令按决策、写出和驱动时延生效。'
                    '候选统计分开记录有实际速度评估的周期与提前退出的周期。'
                    '耗时以 CPU 墙钟计，各阶段分位数分别统计。',
        ),
        scenarios=[{key: value for key, value in case.items() if key != 'frames'} for case in cases],
    )
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False,
                                                 separators=(',', ':')) + '\n', encoding='utf-8')
