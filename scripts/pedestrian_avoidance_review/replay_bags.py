"""Recompute controls on saved bag inputs without actuation."""

import base64
from collections import Counter
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import yaml

from navigation.control.dwa import DwaController
from navigation.planning.footprint import VehicleGeometry
from navigation.planning.inputs import load_config
from navigation.planning.people import PeopleModel
from navigation.planning.planner import se2
from navigation.safety.guard import LocalSafety
from perception.environment.scene import SceneInputs
from perception.environment.storage import StaticEnvironmentMap
from perception.mapping_localization.results import file_fingerprint

from .simulate import ROOT, guidance_action

FROZEN_MAPS = ROOT / 'data/maps/wheelchair/replay_inputs'
RUNS = (
    ('11-19-34', '一楼 · 11时19分（开发复核）',
     'outputs/navigation/gpu_map_fix_20261125/final'),
    ('11-27-09', '一楼 · 11时27分（另一录包复核）',
     'outputs/navigation/oct23_shadow/2026-10-23-11-27-09_20261124_122005_027912497/run'),
)
LAYERS = np.array([[218, 225, 228], [245, 248, 248], [79, 101, 113]], np.uint8)
HORIZONS = (.5, 1., 2., 3.)
FIELDS = (
    ('控制器调用帧', 'invoked_cycles'),
    ('实际速度评估帧', 'candidates_evaluated_cycles'),
    ('实际速度候选', 'candidate_count_total'),
    ('进入速度评估前退出帧', 'early_exit_cycles'),
    ('当前车体足迹拦截帧', 'footprint_blocked_cycles'),
    ('影子安全复核通过帧', 'safety_accepted_cycles'),
    ('实际速度评估 P95（ms）', 'evaluated_p95_ms'),
    ('全部控制调用 P95（ms）', 'all_calls_p95_ms'),
)


def load(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def recorded_static_map(journal, saved):
    bindings = set()
    for reference in (journal / 'references').glob('*.json'):
        static = load(reference)['result']['input_binding'].get('static_map')
        if static:
            bindings.add((static.get('snapshot_id'), static.get('layers_sha256')))
    if len(bindings) != 1:
        raise ValueError(f'Expected one complete recorded static map binding in {journal}')
    binding, = bindings
    expected_snapshot, expected_layers = binding
    if not expected_snapshot or not expected_layers:
        raise ValueError(f'Incomplete recorded static map binding in {journal}')
    recorded_path = ROOT / saved['static_map']
    candidates = (recorded_path, *(p.parent for p in sorted(FROZEN_MAPS.glob('*/manifest.yaml'))))
    errors = []
    for path in candidates:
        try:
            manifest = yaml.safe_load((path / 'manifest.yaml').read_text())
            if not isinstance(manifest, dict):
                raise ValueError('Expected a static map manifest')
            if (manifest.get('snapshot_id'), manifest.get('layers_sha256')) != binding:
                continue
            asset = StaticEnvironmentMap(path, navigation_window=saved.get('navigation_window'))
            if (asset.manifest['snapshot_id'], asset.manifest['layers_sha256']) == binding:
                return path, asset
        except (OSError, ValueError, KeyError, yaml.YAMLError) as error:
            errors.append(f'{path}: {error}')
    problems = '\n' + '\n'.join(errors) if errors else ''
    raise ValueError(f'No matching static map for {journal}: {expected_snapshot}, layers SHA-256 '
                     f'{expected_layers}. Checked {recorded_path} and {FROZEN_MAPS}{problems}')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def finite(value):
    return value if value is not None and np.isfinite(value) else None


def raster(grid):
    meta = grid.metadata
    cells = grid.layers['occupancy']
    stream = io.BytesIO()
    # The first grid row is at the smallest world y; the PNG starts at the top.
    image = Image.fromarray(LAYERS[np.where(cells[::-1] == 100, 2, np.where(cells[::-1] == 0, 1, 0))])
    image.save(stream, format='PNG')
    width, height = image.size
    x, y = meta['origin_xy']
    resolution = meta['resolution']
    return dict(bounds=[x, y, x + width * resolution, y + height * resolution],
                source_stamp_s=meta['stamp_s'],
                image='data:image/png;base64,' + base64.b64encode(stream.getvalue()).decode('ascii'))


def get_people(scene, settings):
    people = PeopleModel(scene, settings)
    entries = []
    if people.tracks:
        horizons = [h for h in HORIZONS if scene.record['as_of'] + h - people.origin <= settings['horizon_s']]
        means, covariances, _ = people.gaussians(scene.record['as_of'] + np.asarray(horizons))
        for index, track in enumerate(people.tracks):
            entries.append(dict(id=track['identity'][2].rsplit(':', 1)[-1],
                identity=list(track['identity']), xy=track['xy'].tolist(), radius=track['radius'],
                velocity=None if track['velocity'] is None else track['velocity'].tolist(),
                covariance_source=track['covariance_source'],
                forecasts=[dict(h=h, xy=means[k, index].tolist(), cov=covariances[k, index].tolist())
                           for k, h in enumerate(horizons)]))
    return entries, people.summary()


def local_reference(reference, scene, geometry):
    if reference is None:
        return []
    points = np.asarray(reference['result']['path'])
    if len(points) == 0:
        return []
    if reference['result']['request']['mode'] == 'mapped':
        world = np.asarray(scene.record['localization']['world_from_lidar'])
        mapped = geometry.pose(np.asarray(scene.record['prior']['map_from_local']) @ world)
        inverse = se2(geometry.pose(world)) @ np.linalg.inv(se2(mapped))
        points = points[:, :2] @ inverse[:2, :2].T + inverse[:2, 2]
    return points[:, :2].tolist()


def evaluate(controller, safety, request, scene, feedback, reference, cycle):
    if not request or not feedback:
        controller.clear()
        return dict(reason='no_active_goal' if not request else 'feedback_missing',
                    status='unavailable', velocity=[0, 0], candidates=None, ms=None)
    now, dt = cycle['stamp_s'], cycle['dt']
    clock = scene.record['clock_domain']
    proposal = controller.command(request, scene, feedback, reference, now=now, clock_domain=clock, dt=dt)
    result = controller.result or {}
    gate = safety.gate(proposal, request, scene, feedback, now=now, clock_domain=clock, dt=dt)
    assert not proposal['executable'] and not gate['executable'] and not feedback['execution_feedback']
    trajectory = result.get('trajectory') or {}
    protection = gate.get('people_check') or {}
    return dict(status=proposal['status'], reason=proposal['reason'], velocity=proposal['velocity'],
        ms=proposal['compute_ms'], candidates=result.get('candidate_count', proposal.get('candidate_count')),
        attempts=result.get('certification_attempts', proposal.get('certification_attempts')),
        proposal=[point[1:3] for point in trajectory.get('points', [])],
        safety_state=gate['state'], safety_reason=gate['reason'], safety_velocity=gate['velocity'],
        clearance=finite(protection.get('minimum_clearance_m')),
        guidance=guidance_action(proposal), timing_ms=proposal.get('timing_ms', {}),
        footprint_blocked=proposal['reason'] == 'current_footprint_not_free')


def stats(frames):
    samples = [frame['result'] for frame in frames]
    evaluated = [sample for sample in samples if sample.get('candidates')]
    times = [sample['ms'] for sample in evaluated]
    all_times = [sample['ms'] for sample in samples if sample.get('ms') is not None]
    p95 = lambda values: round(float(np.percentile(values, 95)), 3) if values else None
    return dict(invoked_cycles=len(all_times),
        candidates_evaluated_cycles=len(evaluated),
        candidate_count_total=sum(sample['candidates'] for sample in evaluated),
        candidate_count_max=max((sample['candidates'] for sample in evaluated), default=None),
        early_exit_cycles=len(all_times) - len(evaluated),
        footprint_blocked_cycles=sum(bool(v.get('footprint_blocked')) for v in samples),
        candidate_cycles=sum(v['status'] == 'candidate' for v in samples),
        safety_accepted_cycles=sum(v.get('safety_state') == 'allowed' for v in samples),
        reasons=dict(Counter(v['reason'] or 'candidate' for v in samples)),
        safety_states=dict(Counter(v.get('safety_state') or 'not_called' for v in samples)),
        evaluated_p95_ms=p95(times), all_calls_p95_ms=p95(all_times))


def replay(name, title, folder):
    run = ROOT / folder
    source = load(run / 'run.json')
    assert source['success'] and load(run / 'summary.json')['success']
    bag = ROOT / 'data/datasets/wheelchair_rosbag/2026-10-23' / Path(source['bag']).name
    assert file_fingerprint(bag) == source['playback']['bag_fingerprint']
    journal = run / 'planning'
    saved = load(journal / 'config.json')
    map_path, asset = recorded_static_map(journal, saved)
    profile = saved['geometry']
    geometry = VehicleGeometry(profile['footprint'], profile['base_from_lidar'],
                               source=profile['source'], assumed=not profile['source'].get('geometry_confirmed', False))
    motion = dict(saved['motion'], collision_backend='cpu')
    planning = load_config()
    controller = DwaController(planning, motion, geometry, asset=asset)
    safety = LocalSafety(geometry, motion, planning['safety_margin_m'], people_settings=planning['people'],
                         asset=asset, shadow=True)
    packets = {packet['sequence_id']: packet for packet in rows(run / 'control.jsonl')}
    cycles = rows(journal / 'cycles.jsonl')
    origin = rows(run / 'localization.jsonl')[0]['stamp_s']
    frames, inventory, scene_cache, reference_cache = [], Counter(), {}, {}
    previous_sequence, previous_stamp = None, -np.inf
    for cycle in cycles:
        sequence = cycle['sequence_id']
        packet = packets[sequence]
        assert packet['packet_binding'] == cycle['packet_binding'] and not packet['executable']
        scene_key = cycle['saved_scene']
        if not scene_key or not (journal / 'scenes' / scene_key / 'scene.json').exists():
            inventory['without_saved_scene'] += 1
            continue
        if scene_key not in scene_cache:
            scene_cache[scene_key] = SceneInputs.load(journal / 'scenes' / scene_key)
        scene = scene_cache[scene_key]
        assert packet['stamp_s'] == cycle['stamp_s']
        as_of = scene.record['as_of']
        assert scene.record['input_fingerprint'] == cycle['scene_binding'] == packet['scene_binding'] == scene_key
        assert as_of <= cycle['stamp_s']
        # A historical seek replayed a short interval. Retain its first pass.
        if cycle['stamp_s'] < previous_stamp:
            inventory['repeated_clock_interval_cycles'] += 1
            continue
        previous_stamp = cycle['stamp_s']
        request, feedback = packet['request'], packet['feedback']
        assert not feedback or feedback['stamp_s'] is None or feedback['stamp_s'] <= cycle['stamp_s']
        reference_key = cycle['reference_binding']
        reference = None
        if reference_key:
            if reference_key not in reference_cache:
                reference_cache[reference_key] = load(journal / 'references' / f'{reference_key}.json')
            reference = reference_cache[reference_key]
            if request and request['mode'] == 'mapped':
                assert request['map_snapshot_id'] == asset.manifest['snapshot_id']
                static = reference['result']['input_binding']['static_map']
                assert static['layers_sha256'] == asset.manifest['layers_sha256']
            assert reference['as_of'] <= cycle['stamp_s'] and reference_key == reference['binding']
        inventory['with_saved_scene'] += 1
        inventory['with_active_goal'] += bool(request)
        inventory['with_valid_feedback'] += bool(feedback and feedback['status'] == 'valid')
        inventory['with_reference'] += bool(reference)
        inventory['with_goal_valid_feedback_reference'] += bool(
            request and feedback and feedback['status'] == 'valid' and reference)
        if previous_sequence is not None and sequence != previous_sequence + 1:
            controller.clear()
        previous_sequence = sequence
        outcome = evaluate(controller, safety, request, scene, feedback, reference, cycle)
        pose = (feedback or {}).get('pose')
        if pose is None:
            transform = scene.record['localization'].get('world_from_lidar')
            if transform is not None:
                pose = geometry.pose(np.asarray(transform)).tolist()
        path = local_reference(reference, scene, geometry)
        goal_transform = (scene.record.get('prior') or {}).get('map_from_local')
        goal = request['goal'][:2] if request else None
        if goal and request['mode'] == 'mapped' and goal_transform is not None:
            world = np.asarray(scene.record['localization']['world_from_lidar'])
            transform = se2(geometry.pose(world)) @ np.linalg.inv(se2(geometry.pose(np.asarray(goal_transform) @ world)))
            goal = (transform[:2, :2] @ goal + transform[:2, 2]).tolist()
        if pose is not None:
            path = [point for point in path if np.linalg.norm(np.subtract(point, pose[:2])) <= 9.]
        outcome.update(pose=pose, reference=path)
        people, state = get_people(scene, planning['people'])
        local = raster(scene.geometry)
        close_count = sum(bool(pose is not None and np.linalg.norm(np.subtract(person['xy'], pose[:2])) <= 5.)
                          for person in people)
        frames.append(dict(t=round(cycle['stamp_s'] - origin, 4), source_stamp_s=cycle['stamp_s'],
            scene_stamp_s=as_of, scene_binding=scene_key, packet_binding=packet['packet_binding'],
            reference_binding=reference_key, reference_stamp_s=None if reference is None else reference['as_of'],
            source_sequence=sequence, recorded_reason=(packet['proposal'] or {}).get('reason') or packet['reason'],
            feedback_stamp_s=None if not feedback else feedback['stamp_s'], nearby_people=close_count,
            people=people, people_state=state, map=local, goal=goal, result=outcome,
            current_reference_reason=None if reference is None else reference['result']['reason']))
    timestamps = [frame['t'] for frame in frames]
    assert timestamps == sorted(timestamps)
    for lower, upper, label in ((0, 1, '0 人'), (1, 2, '1 人'), (2, 4, '2–3 人'), (4, np.inf, '4 人及以上')):
        group = [frame for frame in frames if lower <= frame['nearby_people'] < upper]
        inventory[f'density_{label}'] = len(group)
    return dict(id=name, title=title, kind='bag', source=(
        f'{bag.name}。使用同帧动态占据栅格、原目标、记录定位与当时接受的参考。'
        f'{len(cycles)} 个日志周期中恢复 {len(frames)} 个可核对周期。'
        '近邻密度统计以记录车体基座为中心，半径 5 米。候选耗时为本机 CPU 局部控制墙钟；'
        '车辆始终沿录包轨迹，独立安全仅在影子模式复核，页面轨迹为建议。'),
        footprint=profile['footprint'], inventory=dict(inventory), frames=frames,
        audit=dict(run=str(folder), bag=str(bag), bag_fingerprint=source['playback']['bag_fingerprint'],
            config_sha256=digest(journal / 'config.json'), static_map=str(map_path),
            recorded_static_map=saved['static_map'], map_layers_sha256=asset.manifest['layers_sha256'],
            static_map_snapshot=asset.manifest['snapshot_id'], cycles_sha256=digest(journal / 'cycles.jsonl'),
            control_sha256=digest(run / 'control.jsonl'), stored_scenes=len(scene_cache),
            stored_references=len(reference_cache), total_cycles=len(cycles), bag_clock_origin_s=origin,
            **stats(frames)))


def recordings():
    for descriptor in RUNS:
        case = replay(*descriptor)
        print(case['id'], case['inventory'], flush=True)
        yield case
