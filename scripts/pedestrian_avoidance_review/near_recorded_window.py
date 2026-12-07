"""Replay causal recorded geometry and people against a simulated wheelchair."""

from bisect import bisect_right
from collections import Counter
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch
import json

import numpy as np

from navigation.control.runtime import DwaNavigationControl
from navigation.kinematics import advance, velocity_step
from navigation.planning.footprint import VehicleGeometry, footprint_status
from navigation.planning.planner import transform_poses
from navigation.planning.reference import ReferenceRuntime
from navigation.safety.guard import LocalSafety
from perception.environment.scene import SceneInputs
from perception.environment.storage import StaticEnvironmentMap
from perception.mapping_localization.results import file_fingerprint

from navigation.control.vehicle import load_vehicle_profile
from navigation.planning.motion import load_motion_config, planning_motion_constraints

from .replay_bags import ARCHIVED_MAP, ROOT, digest, get_people, load, raster, rows
from .simulate import DT, PROFILE, InProcessWorker, array, distribution, guidance_action


FULLER_RUN = 'outputs/navigation/shadow_demo_20261023/run_cpu'
WINDOWS = ((181.35, 185.2, 192.), (232., 236.2, 239.95))
MAX_POSE_DIVERGENCE_M = 1.
MAX_YAW_DIVERGENCE_RAD = .6


def source_records(folder):
    run = ROOT / folder
    manifest = load(run / 'run.json')
    saved = load(run / 'planning/config.json')
    bag = ROOT / 'data/datasets/wheelchair_rosbag/2026-10-23' / Path(manifest['bag']).name
    if file_fingerprint(bag) != manifest['playback']['bag_fingerprint']:
        raise ValueError(f'Original bag fingerprint differs for {bag}')
    map_path = ROOT / saved['static_map']
    if not map_path.is_dir():
        map_path = ARCHIVED_MAP
    asset = StaticEnvironmentMap(map_path, navigation_window=saved.get('navigation_window'))
    bindings = [
        load(path)['result']['input_binding'].get('static_map')
        for path in (run / 'planning/references').glob('*.json')
    ]
    if not any(binding and binding.get('layers_sha256') == asset.manifest['layers_sha256']
               and binding.get('snapshot_id') == asset.manifest['snapshot_id'] for binding in bindings):
        raise ValueError(f'Static asset does not match a bound recorded reference in {run}')
    profile = saved['geometry']
    geometry = VehicleGeometry(profile['footprint'], profile['base_from_lidar'], source=profile['source'],
                               assumed=not profile['source'].get('geometry_confirmed', False))
    motion = dict(saved['motion'], collision_backend='cpu')
    origin = rows(run / 'localization.jsonl')[0]['stamp_s']
    packets = {packet['sequence_id']: packet for packet in rows(run / 'control.jsonl')}
    scene_paths = run / 'planning/scenes'
    last = -np.inf
    for cycle in rows(run / 'planning/cycles.jsonl'):
        stamp = cycle['stamp_s']
        key = cycle['saved_scene']
        if stamp <= last or not key or not (scene_paths / key / 'scene.json').is_file():
            continue
        packet = packets[cycle['sequence_id']]
        feedback = packet['feedback']
        if (not feedback or feedback['status'] != 'valid' or feedback['stamp_s'] is None
                or feedback['stamp_s'] > stamp):
            continue
        if (packet['scene_binding'] != key or cycle['scene_binding'] != key
                or packet['packet_binding'] != cycle['packet_binding']
                or packet['stamp_s'] != stamp or packet['executable'] or feedback['execution_feedback']):
            raise ValueError(f'Archive binding mismatch at {stamp}')
        last = stamp
        yield dict(t=stamp-origin, stamp=stamp, stamp_origin=origin, key=key, feedback=feedback,
                   path=scene_paths / key, asset=asset, geometry=geometry, motion=motion,
                   bag=bag, bag_fingerprint=manifest['playback']['bag_fingerprint'], map_path=map_path,
                   packet_binding=packet['packet_binding'])


def geometry_check(row, planning):
    scene = SceneInputs.load(row['path'])
    if scene.record['as_of'] > row['stamp'] or scene.record['input_fingerprint'] != row['key']:
        raise ValueError('Recorded scene and control times or identities do not match')
    people, _ = get_people(scene, planning['people'])
    pose = np.asarray(row['feedback']['pose'])
    try:
        grid = scene.verify_navigation(now=row['stamp'], asset=row['asset'], check_asset=True)
        status = footprint_status(grid, row['geometry'], pose, planning['safety_margin_m'])
    except (ValueError, TypeError) as error:
        status = str(error)
    c, s = np.cos(pose[2]), np.sin(pose[2])
    axes = np.array([[c, s], [-s, c]])
    near = []
    for person in people:
        relative = axes @ (np.asarray(person['xy']) - pose[:2])
        if -.8 <= relative[0] <= 5. and abs(relative[1]) <= 2.5:
            near.append((person['id'], *array(relative)))
    return scene, status, near


def assess(folder, begin, end, target_at, planning):
    material = list(source_records(folder))
    window = [row for row in material if begin - .6 <= row['t'] <= end]
    origin = window[0]['stamp_origin']
    goal_frame = min(material, key=lambda row: abs(row['t'] - target_at))
    goal_scene, _, _ = geometry_check(goal_frame, planning)
    start = min(window, key=lambda row: abs(row['t'] - begin))
    geometry, asset = (start[key] for key in ('geometry', 'asset'))
    measured, motion, _ = load_vehicle_profile(PROFILE, load_motion_config(PROFILE), require_execution=True)
    if (not np.allclose(geometry.footprint, measured.footprint)
            or not np.allclose(geometry.base_from_lidar, measured.base_from_lidar)):
        raise ValueError('Recorded footprint or LiDAR extrinsics differ from configured execution profile')
    geometry = measured
    motion['collision_backend'] = 'cpu'
    planning['motion_constraints'] = planning_motion_constraints(motion)
    owner = ReferenceRuntime(planning, motion, geometry, worker_factory=InProcessWorker)
    map_from_local = owner._map_from_local(goal_scene)
    goal = transform_poses([goal_frame['feedback']['pose']], map_from_local)[0][:2]
    request = dict(request_id='recorded-intersection', task_id='recorded-intersection', goal_revision=1,
                   mode='mapped', frame_id=asset.snapshot.metadata['frame_id'], target_reference='base_link',
                   goal=goal.tolist(), goal_behavior='stop', map_snapshot_id=asset.manifest['snapshot_id'])
    control = DwaNavigationControl(planning, motion, geometry, asset=asset, simulation=True)
    control.safety = LocalSafety(geometry, motion, planning['safety_margin_m'],
                                 people_settings=planning['people'], execution=True, asset=asset)
    pose, velocity = (np.asarray(start['feedback'][key]) for key in ('pose', 'velocity'))
    target = velocity.copy()
    ready_at = [row['stamp'] for row in window]
    prepared = {}
    hist, counts, actual_cost = [], Counter(), []
    clock = SimpleNamespace(now=0.)
    finish = 'input_window_ended'
    with owner, patch('navigation.planning.reference.time', SimpleNamespace(monotonic=lambda: clock.now)), \
            patch('navigation.planning.runtime.query_time', lambda job: job['now']):
        for index in range(round((end - start['t']) / DT) + 1):
            clock.now = index * DT
            now = start['stamp'] + clock.now
            src = window[bisect_right(ready_at, now) - 1]
            if src['key'] not in prepared:
                scene, map_status, near = geometry_check(src, planning)
                prepared[src['key']] = scene, map_status, near, raster(scene.geometry)
            scene, recorded_footprint, _, picture = prepared[src['key']]
            recorded = np.asarray(src['feedback']['pose'])
            dx = np.linalg.norm(recorded[:2] - pose[:2])
            dyaw = abs(np.arctan2(np.sin(recorded[2] - pose[2]), np.cos(recorded[2] - pose[2])))
            if dx > MAX_POSE_DIVERGENCE_M or dyaw > MAX_YAW_DIVERGENCE_RAD:
                finish = 'left_recorded_pose_support'
                break
            clock_domain = scene.record['clock_domain']
            local_identity = [scene.record[key] for key in ('session_id', 'generation', 'frame_id')]
            feedback = dict(status='valid', source='simulated_wheelchair_on_recorded_scene', pose=pose.tolist(),
                            velocity=velocity.tolist(), stamp_s=now, local_identity=local_identity,
                            clock_domain=clock_domain, forward_motion_evidence=bool(velocity[0] > .04))
            if max(np.max(abs(velocity)), np.max(abs(target))) < .01:
                feedback['stationary_evidence'] = dict(position_span_m=0., yaw_span_rad=0.,
                                                       linear_bound_mps=0., angular_bound_rps=0.)
            owner.update(request, scene, feedback, asset, now=now)
            status = owner.tick(now=now, clock_domain=clock_domain)
            tick = control.step(request, scene, feedback, now=now, clock_domain=clock_domain, dt=DT,
                                result=status['result'])
            proposal, command, result = tick['proposal'], tick['command'], tick['result'] or {}
            owner.note_control(dict(stamp_s=now, request=request, feedback=feedback, clock_domain=clock_domain,
                                    scene_binding=scene.record['input_fingerprint'], proposal=proposal))
            count = int(result.get('candidate_count', proposal.get('candidate_count')) or 0)
            counts['velocity_candidates'] += count
            counts['velocity_evaluated_ticks'] += bool(count)
            counts['velocity_early_exits'] += not count
            if count:
                actual_cost.append(proposal['compute_ms'])
            for key, value in (('command', command['reason']), ('proposal', proposal['reason']),
                               ('reference', status.get('reason'))):
                counts[f'{key}/{value or "provided"}'] += 1
            people, _ = get_people(scene, planning['people'])
            for person in people:
                x, y = np.asarray(person['xy']) - pose[:2]
                c, s = np.cos(pose[2]), np.sin(pose[2])
                relative = np.array([c*x+s*y, -s*x+c*y])
                nearest = np.clip(relative, geometry.footprint.min(axis=0), geometry.footprint.max(axis=0))
                person['observation_gap_m'] = float(np.linalg.norm(relative-nearest) - person['radius'])
            counts['multipeople_ticks'] += sum(
                bool(np.linalg.norm(np.asarray(person['xy']) - pose[:2]) <= 5.) for person in people) >= 2
            local = np.linalg.inv(owner._map_from_local(scene))
            local_goal = transform_poses([[*goal, 0.]], local)[0][:2]
            envelope = status['result']
            path = envelope['result']['path'] if envelope else []
            traj = (result.get('trajectory') or {}).get('points', [])
            elapsed = round(now-origin, 4)
            frame = dict(t=elapsed, people=people, map=picture, goal=array(local_goal), scene_binding=src['key'],
                         packet_binding=src['packet_binding'], source_stamp_s=src['stamp'],
                         scene_stamp_s=scene.record['as_of'],
                         recorded_pose=array(recorded), recorded_footprint=recorded_footprint,
                         recorded_velocity=src['feedback']['velocity'], evidence_distance_m=round(float(dx), 4),
                         observation_age_s=round(now-scene.record['as_of'], 4),
                         result=dict(pose=array(pose), velocity=array(velocity), command=command['velocity'],
                                reason=proposal['reason'], safety_reason=command['reason'],
                                footprint_world=array(geometry.polygon(pose)),
                                reference=array(transform_poses(path, local)[:, :2]) if len(path) else [],
                                proposal=array(np.asarray(traj)[:, 1:3]) if len(traj) else [],
                                ms=proposal['compute_ms'], candidates=count, guidance=guidance_action(proposal),
                                timing_ms=proposal.get('timing_ms', {})))
            hist.append(frame)
            if tick['goal']['task_completed']:
                finish = 'goal_completed'
                break
            next_velocity = velocity_step(velocity, target, motion, DT)
            pose = advance(pose, (velocity + next_velocity) / 2, [DT])[0]
            velocity = next_velocity
            target = np.asarray(command['velocity'])
    valid_distances = [p['observation_gap_m'] for f in hist for p in f['people']]
    return dict(id=f'recorded-{begin:g}', title=f'真实多人连续窗口 · {start["t"]:.2f} s',
                kind='recorded', source='使用原始时钟、原录包定位建立的栅格和实测行人轨迹。仅轮椅速度、位置随控制输出变化；'
                '偏离录制位置 1 m 或航向 0.6 rad 即停止评测。原图中未知区域保留。空白或陈旧帧仍按生产逻辑处理。',
                footprint=geometry.footprint.tolist(), frames=hist,
                audit=dict(run=str(folder), bag=str(start['bag']), bag_fingerprint=start['bag_fingerprint'],
                           map_path=str(start['map_path']), map_layers_sha256=asset.manifest['layers_sha256'],
                           execution_motion_profile=str(PROFILE), execution_motion_profile_sha256=digest(PROFILE),
                           goal_from_recorded_t=goal_frame['t'], goal=goal.tolist(),
                           goal_local_to_map_se2=map_from_local.tolist(),
                           start_t=start['t'], end_t=end, sampled_ticks=len(hist), finish=finish,
                           start_pose=start['feedback']['pose'], start_velocity=start['feedback']['velocity'],
                           last_supported_pose=hist[-1]['result']['pose'] if hist else None,
                           observed_track_gap_m=min(valid_distances, default=None),
                           observation_age_s=distribution([frame['observation_age_s'] for frame in hist]),
                           velocity_evaluated_ms=distribution(actual_cost), counts=dict(counts),
                           reference_queries=len(owner.worker.calls),
                           cycles_sha256=digest(ROOT / folder / 'planning/cycles.jsonl'),
                           control_sha256=digest(ROOT / folder / 'control.jsonl'), source_config_sha256=digest(
                               ROOT / 'navigation/planning/configs/planning.yaml')))


def windows(planning):
    for window in WINDOWS:
        began = perf_counter()
        case = assess(FULLER_RUN, *window, planning)
        case['audit']['wall_s'] = round(perf_counter() - began, 3)
        print(case['id'], json.dumps(case['audit'], ensure_ascii=False), flush=True)
        yield case
