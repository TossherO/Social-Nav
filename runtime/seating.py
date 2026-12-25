"""T3 pose proposals from stopped observations and current route checks."""
import copy
import hashlib
import json
import math
import threading
import time
from collections import OrderedDict, deque

import numpy as np

from decision.vlm.project_config import load_config as load_vlm_config
from decision.vlm.t3 import POSE_REJECTION_REASONS, table_keepout_circle
from decision.vlm.t3.direct import MAX_HISTORY, T3_DECISION_TIMEOUT_S, RequestSignal, prepare_direct, request_direct
from decision.vlm.t3.geometry import round_clearance, validate_round_table
from navigation.control.tracking import load_config as load_tracking_config
from navigation.planning.footprint import footprint_details, footprint_status, parking_geometry, swept_check, wrap
from navigation.planning.inputs import navigation_grid
from navigation.planning.mapped_footprint import parking_margin_grid
from navigation.planning.motion import planning_motion_constraints
from navigation.planning.overlay import flat_navigation, mapped_people_background
from navigation.planning.people import PeopleModel
from navigation.planning.planner import Planner, se2, transform_poses
from navigation.planning.reference import planning_config
from perception.environment.context import fingerprint
from perception.environment.layers import GridSnapshot
from perception.environment.navigation import navigation_geometry
from perception.environment.person_objects import observed_objects, circle_indices


RGB_SOURCE_MAX_AGE_S = 8.
POINT_ERRORS = POSE_REJECTION_REASONS | {
    'seating_local_footprint_unknown', 'seating_local_path_unknown',
    'seating_view_reference_not_supported_by_map',
    'seating_observation_budget_exhausted', 'seating_footprint_not_currently_free',
    'goal_footprint_unknown', 'seating_approach_not_feasible',
}


def _transform_pose(pose, transform):
    x, y, yaw = transform_poses([pose], transform)[0]
    return [float(x), float(y), float(wrap(yaw))]


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _vector(value, size):
    return isinstance(value, list) and len(value) == size and all(map(_finite, value))


class SeatingWorker:
    def __init__(self, geometry, planning, motion, *, clock_rate=1., asset=None, output=None,
                 allow_local_approach=False):
        self.geometry, self.planning, self.asset = geometry, planning, asset
        self.parking_approval = None
        self.clock_rate, self.output = clock_rate, output
        self.allow_local_approach = allow_local_approach
        self.tracking = load_tracking_config()
        self.seating = load_vlm_config()['tasks']['seating']
        self.planner_config = planning_config(planning)
        self.planner_config['motion_constraints'] = planning_motion_constraints(motion)
        self.frames = deque(maxlen=8)
        self.displayed_frames = OrderedDict()
        self.keyframes = deque(maxlen=MAX_HISTORY)
        self.history_scope = None
        self.latest_geometry = None
        self.stopped = None
        self.lock = threading.Lock()
        self.changed = threading.Condition(self.lock)
        self.operator = None
        self.points = {}
        self.advice = None
        self.waiting = False
        self.rejection = self.retry_context = None
        self.adopt = False
        self.thread = None
        self.signal = None
        self.result = None
        self.proposal = None
        self.closed = False
        self.epoch = 0
        self.deadline = None

    def observe(self, scene, observation, clock):
        """Keep short-lived exact observations published by agent_state."""
        with self.lock:
            if not self.closed:
                self.frames.append((scene, observation, clock))

    def preserve_displayed(self, observation_binding):
        """Retain the exact RGB shown to an outer model while the vehicle stays stopped."""
        with self.lock:
            if self.closed or self.stopped is None or observation_binding in self.displayed_frames:
                return
            frame = next((frame for frame in reversed(self.frames)
                          if frame[1].record['input_fingerprint'] == observation_binding), None)
            if frame is None:
                return
            scene, observation, _ = frame
            try:
                binding = self._binding(scene)
            except ValueError:
                return
            if (self.stopped['binding'] != binding or
                    observation.record['rgb']['stamp_s'] < self.stopped['since']):
                return
            self.displayed_frames[observation_binding] = frame
            if len(self.displayed_frames) > self.frames.maxlen:
                self.displayed_frames.popitem(last=False)

    def update_scene(self, scene, clock):
        with self.lock:
            self.latest_geometry = None if scene is None else (scene, clock)

    def note_control(self, control):
        """Track continuous, causal idle feedback in the same source clock as RGB."""
        feedback = control.get('idle_feedback') or {}
        mapping = control.get('map_binding') or {}
        localization = control.get('localization') or {}
        identity = [localization.get(k) for k in ('session_id', 'generation', 'frame_id')]
        stamp, now = feedback.get('stamp_s'), control.get('stamp_s')
        velocity, pose = feedback.get('velocity'), feedback.get('pose')
        stopped = (control.get('request') is None and not control.get('environment_fault') and
                   localization.get('health') == 0 and mapping.get('valid') is True and
                   feedback.get('local_identity') == identity and
                   feedback.get('clock_domain') == control.get('clock_domain') and
                   feedback.get('status') == 'valid' and
                   feedback.get('source') == 'causal_algorithm_poses_not_chassis_feedback' and
                   _finite(stamp) and _finite(now) and 0 <= now-stamp <= self.tracking['feedback_max_age_s'] and
                   _vector(pose, 3) and _vector(velocity, 2) and abs(velocity[0]) <= self.tracking['stopped_linear_mps'] and
                   abs(velocity[1]) <= self.tracking['stopped_angular_rps'])
        with self.lock:
            if self.closed:
                return
            self._expire()
            if stopped:
                binding = (identity, control['clock_domain'], mapping)
                previous = self.stopped
                continuous = (previous is not None and previous['binding'] == binding and
                              0 <= stamp-previous['stamp'] <= self.tracking['feedback_max_age_s'] and
                              math.dist(pose[:2], previous['anchor'][:2]) <= self.tracking['goal_position_tolerance_m'] and
                              abs(wrap(pose[2]-previous['anchor'][2])) <= self.tracking['goal_yaw_tolerance_rad'])
                if continuous:
                    since, anchor = previous['since'], previous['anchor']
                    mono = previous['mono'] if stamp == previous['stamp'] else time.monotonic()
                else:
                    since, anchor, mono = stamp, pose, time.monotonic()
                    self.displayed_frames.clear()
                    if previous is not None and (self.result or {}).get('status') == 'selecting':
                        self._discard('seating_stop_evidence_changed')
                self.stopped = dict(binding=binding, anchor=anchor, since=since, stamp=stamp, mono=mono)
                return
            self.stopped = None
            self.displayed_frames.clear()
            if (self.result or {}).get('status') == 'selecting':
                self._discard('seating_vehicle_no_longer_stopped')

    def configure_operator(self, value):
        """Scope queued map poses to one upcoming seating stage, including its preceding follow."""
        if value is not None and (not isinstance(value, dict) or set(value) != {'task_binding','mode'}
                or not isinstance(value['task_binding'], str) or not value['task_binding']
                or value['mode'] not in ('assisted','manual')):
            raise ValueError('invalid_seating_operator')
        with self.lock:
            if self.operator != value:
                if self.operator and self.result and self.operator['task_binding']==self.result.get('task_binding'):
                    self._discard('seating_operator_changed')
                self.operator = copy.deepcopy(value)
                self.rejection = self.retry_context = None
                self.points.clear()
                self.advice = None
                self.adopt = False
        return dict(accepted=True, executable=False, execution_feedback=False)

    def panel(self):
        with self.lock:
            if not self.operator:
                return None
            return dict(**self.operator, points=copy.deepcopy(self.points), waiting=self.waiting,
                        rejection=copy.deepcopy(self.rejection),
                        advice=copy.deepcopy(self.advice) if self.waiting else None,
                        selection_id=(self.result or {}).get('selection_id'))

    def set_point(self, value):
        with self.changed:
            if not self.operator or value.get('task_binding') != self.operator['task_binding']:
                raise ValueError('T3 任务已变化，请重新选点')
            action = value.get('action')
            if action == 'clear':
                self.rejection = None
                self.points.clear()
                self.adopt = False
            elif action == 'adopt':
                if (not self.waiting or not (self.advice or {}).get('pose') or
                        value.get('selection_id') != self.result['selection_id']):
                    raise ValueError('当前没有可采用的 T3 建议')
                self.adopt = True
            elif action in ('park','observe') and _vector(value.get('pose'),3):
                self.points[action] = list(value['pose'])
            else:
                raise ValueError('invalid_seating_point')
            self.changed.notify_all()
        return dict(accepted=True, execution_feedback=False)

    def _expire(self):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            self._discard('seating_selection_timeout')

    def _discard(self, reason, *, status='unavailable'):
        self.parking_approval = None
        if self.signal is not None:
            self.signal.cancel()
        self.waiting = self.adopt = False
        self.rejection = self.retry_context = None
        self.changed.notify_all()
        self.epoch += 1
        self.proposal = None
        self.deadline = None
        if self.result is not None:
            self.result = dict(self.result, status=status, reason=reason)

    def invalidate_observations(self, reason):
        with self.lock:
            self.frames.clear()
            self.displayed_frames.clear()
            self.keyframes.clear()
            self.history_scope = self.latest_geometry = self.stopped = None
            self.points.clear()
            self._discard(reason)

    def _source_now(self, clock):
        source_s, source_mono = clock
        return source_s + (time.monotonic() - source_mono) * self.clock_rate

    def _stopped_epoch(self, binding):
        stopped = self.stopped
        if (stopped is None or stopped['binding'] != binding or
                time.monotonic()-stopped['mono'] > self.tracking['observation_max_age_s'] or
                stopped['stamp']-stopped['since'] < self.tracking['goal_dwell_s']):
            raise ValueError('seating_vehicle_stop_unavailable')
        return stopped['since']

    def stop_since(self):
        with self.lock:
            if self.closed or self.stopped is None:
                return None
            try:
                return self._stopped_epoch(self.stopped['binding'])
            except ValueError:
                return None

    def select(self, value):
        required = {'selection_id', 'task_binding', 'observation_binding', 'instruction'}
        if (not isinstance(value, dict) or not required <= value.keys() or
                value.keys()-required-{'roi', 'round_table', 'manual_observation', 'operator_mode'} or
                not all(isinstance(value[k], str) and 0 < len(value[k]) <= 2048 for k in required)):
            raise ValueError('Invalid seating selection request')
        roi, table = value.get('roi'), value.get('round_table')
        if 'round_table' in value:
            validate_round_table(table)
        if 'roi' in value and (table is not None or not _vector(roi, 4) or
                               not (0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1)):
            raise ValueError('Normalized table ROI must lie within the current RGB')
        event = value.get('manual_observation', dict(after_s=0., visited_xy_m=[]))
        if (not isinstance(event, dict) or event.keys()-{'after_s', 'visited_xy_m', 'rejected_views'} or
                not _finite(event.get('after_s')) or event['after_s'] < 0 or
                not isinstance(event.get('visited_xy_m'), list) or len(event['visited_xy_m']) > 2 or
                not all(_vector(xy, 2) for xy in event['visited_xy_m'])):
            raise ValueError('Invalid seating observation request')
        rejected = event.get('rejected_views', [])
        if (not isinstance(rejected, list) or len(rejected) > 8 or
                any(not isinstance(item, dict) or set(item) != {'pose', 'reason'} or
                    not _vector(item['pose'], 3) or not isinstance(item['reason'], str) or
                    not 0 < len(item['reason']) <= 128 for item in rejected)):
            raise ValueError('Invalid rejected seating observation poses')
        with self.lock:
            self._expire()
            mode = value.get('operator_mode')
            if mode is not None and (mode not in ('manual','assisted') or
                    self.operator != dict(task_binding=value['task_binding'],mode=mode)):
                raise ValueError('seating_operator_context_changed')
            if self.closed or self.thread is not None and self.thread.is_alive():
                raise ValueError('seating_selection_busy')
            if (self.result or {}).get('selection_id') == value['selection_id']:
                raise ValueError('seating_selection_id_already_used')
            pinned = self.displayed_frames.get(value['observation_binding'])
            frame = pinned or next((frame for frame in reversed(self.frames)
                                    if frame[1].record['input_fingerprint'] == value['observation_binding']), None)
            if frame is None:
                raise ValueError('seating_rgb_observation_expired')
            scene, observation, clock = frame
            binding = self._binding(scene)
            since = self._stopped_epoch(binding)
            stamp, rgb_stamp = scene.record['as_of'], observation.record['rgb']['stamp_s']
            if min(stamp, rgb_stamp) < since or min(stamp, rgb_stamp) <= event['after_s']:
                return dict(accepted=False, executable=False, execution_feedback=False,
                            error='seating_waiting_for_new_view')
            if pinned is None and not 0 <= self._source_now(clock)-rgb_stamp <= RGB_SOURCE_MAX_AGE_S:
                raise ValueError('seating_rgb_observation_expired')
            scope = (value['task_binding'], value['instruction'], table, binding)
            if scope != self.history_scope:
                self.keyframes.clear()
                self.history_scope = copy.deepcopy(scope)
            if self.keyframes and (stamp <= self.keyframes[-1].source['stamp_s'] or
                                   rgb_stamp <= self.keyframes[-1].source['rgb_stamp_s']):
                return dict(accepted=False, executable=False, execution_feedback=False,
                            error='seating_waiting_for_new_view')
            self.epoch += 1
            self.proposal = None
            self.deadline = None if mode else time.monotonic() + T3_DECISION_TIMEOUT_S
            self.advice = None
            self.waiting = bool(mode)
            self.rejection = self.retry_context = None
            self.adopt = False
            self.result = dict(status='selecting', **{k: value[k] for k in
                               ('selection_id', 'task_binding', 'observation_binding')})
            self.signal = RequestSignal()
            args = (copy.deepcopy(value), copy.deepcopy(event), frame, binding, since, self.epoch, tuple(self.keyframes), self.signal)
            self.thread = threading.Thread(target=self._run, args=args, name='seating-t3', daemon=True)
            self.thread.start()
        return dict(accepted=True, selection_id=value['selection_id'], task_binding=value['task_binding'],
                    executable=False, execution_feedback=False)

    def cancel(self, selection_id):
        with self.lock:
            if (self.result or {}).get('selection_id') != selection_id:
                return dict(accepted=False, error='seating_selection_not_active',
                            executable=False, execution_feedback=False)
            self._discard('seating_selection_cancelled', status='cancelled')
            worker = self.thread
        # Let the awakened selection retire outside the lock. Never join the HTTP thread here.
        if worker is not None:
            worker.join(timeout=.05)
        return dict(accepted=True, selection_id=selection_id, executable=False, execution_feedback=False)

    @staticmethod
    def _binding(scene):
        record = scene.record
        prior = record['prior']
        identity = [record[k] for k in ('session_id', 'generation', 'frame_id')]
        if (record['localization']['status'] != 'valid' or not prior.get('valid') or
                not prior.get('map_id') or not prior.get('map_frame') or
                [prior.get(k) for k in ('local_session_id', 'local_generation', 'local_frame')] != identity):
            raise ValueError('seating_map_association_unavailable')
        return identity, record['clock_domain'], {k: prior.get(k) for k in
            ('valid', 'map_id', 'map_frame', 'map_revision', 'association_session', 'association_generation')}

    def _map_from_local(self, scene):
        record = scene.record
        matrix = np.asarray(record['prior']['map_from_local'])
        lidar = np.asarray(record['localization']['world_from_lidar'])
        return se2(self.geometry.pose(matrix @ lidar)) @ np.linalg.inv(se2(self.geometry.pose(lidar)))

    def _current(self, epoch, binding, since, source_stamp):
        with self.lock:
            self._expire()
            if self.closed or epoch != self.epoch or self._stopped_epoch(binding) != since:
                raise ValueError('seating_selection_superseded')
            latest = self.latest_geometry
        if latest is None:
            raise ValueError('seating_current_geometry_unavailable')
        scene, clock = latest
        now = self._source_now(clock)
        if (self._binding(scene) != binding or scene.record['as_of'] < source_stamp or
                not 0 <= now-scene.record['as_of'] <= self.tracking['observation_max_age_s']):
            raise ValueError('seating_current_geometry_unavailable')
        return scene, now

    def _save_frame(self, prepared, observation, binding, source_to_map):
        keyframe = dict(prepared.source, input_binding=prepared.input_binding,
                        bev_bounds_xy_m=list(prepared.bounds_xy_m), map_binding=binding[2],
                        map_from_source_se2=source_to_map.tolist(),
                        rgb_sha256=hashlib.sha256(observation.image).hexdigest(),
                        bev_sha256=hashlib.sha256(prepared.bev_bytes).hexdigest())
        if self.output is not None:
            folder = self.output / fingerprint(prepared.source)
            folder.mkdir(parents=True, exist_ok=False)
            (folder / 'rgb.png').write_bytes(observation.image)
            (folder / 'bev.png').write_bytes(prepared.bev_bytes)
            (folder / 'source.json').write_text(json.dumps(keyframe, ensure_ascii=False, indent=2)+'\n')
            keyframe['directory'] = folder.name
        return keyframe

    @staticmethod
    def _model_pose(prepared, source_to_map, timeout_s, signal, result):
        request_binding = prepared.input_binding
        response = request_direct(prepared, timeout_s=timeout_s, signal=signal)
        result.update(raw_response=response.get('raw_content'), raw_output=response.get('raw_output'),
                      timing=response.get('timing'), usage=response.get('usage'), cache=response.get('cache'),
                      requested_model=response.get('requested_model'), server_model=response.get('server_model'),
                      http_status=response.get('http_status'), provider_error_code=response.get('provider_error_code'))
        if response['status'] != 'complete':
            raise ValueError(response.get('reason') or 'seating_model_unavailable')
        if response['input_binding'] != request_binding or response['source'] != prepared.source:
            raise ValueError('seating_model_source_mismatch')
        phase = response['decision']
        if phase == 'insufficient':
            raise ValueError(response.get('reason') or 'seating_model_insufficient_evidence')
        local_pose = response['goal']
        if phase not in ('observe', 'park') or not _vector(local_pose, 3) or abs(local_pose[2]) > math.pi:
            raise ValueError('seating_invalid_model_pose')
        xy = np.asarray(local_pose[:2])
        lower, upper = np.asarray(prepared.bounds_xy_m).reshape(2, 2)
        if np.any(xy < lower) or np.any(xy > upper):
            raise ValueError('seating_pose_outside_displayed_area')
        map_pose = _transform_pose(local_pose, source_to_map)
        return phase, map_pose

    def _suggest(self, prepared, transform, epoch, signal, result):
        # This thread can write advice and an audit file, never an executable proposal.
        record = {}
        try:
            phase, pose = self._model_pose(prepared, transform, T3_DECISION_TIMEOUT_S, signal, record)
            advice = dict(phase=phase, pose=pose)
        except Exception as error:
            advice = dict(error=str(error)[:180] if isinstance(error, ValueError) else type(error).__name__)
        with self.lock:
            current = epoch == self.epoch and self.waiting
            if current:
                self.advice = advice
        if self.output is not None:
            path = self.output / result['keyframe']['directory'] / 'advice.json'
            try:
                path.write_text(json.dumps(dict(**record, **advice, current=current), ensure_ascii=False, indent=2))
            except OSError:
                import logging
                logging.exception('Could not save T3 advice')

    def _operator_pose(self, epoch):
        with self.changed:
            self.changed.wait_for(lambda: epoch != self.epoch or self.points or self.adopt)
            if self.closed or epoch != self.epoch:
                raise ValueError('seating_selection_superseded')
            self.waiting = False
            self.rejection = None
            if self.adopt:
                self.adopt = False
                phase = self.advice['phase']
                self.points.pop(phase, None)
                return phase, self.advice['pose'], 'adopted'
            phase = 'observe' if 'observe' in self.points else 'park'
            return phase, self.points.pop(phase), 'operator'

    def _run(self, value, event, frame, binding, since, epoch, history, signal):
        scene, observation, _ = frame
        result = dict(sequence=1, **{k: value[k] for k in ('selection_id', 'task_binding', 'observation_binding')})
        proposal = None
        try:
            if self.geometry.assumed:
                raise ValueError('seating_vehicle_calibration_unavailable')
            stamp = scene.record['as_of']
            self._current(epoch, binding, since, stamp)
            table = value.get('round_table')
            if table and self.asset is None:
                raise ValueError('seating_round_table_requires_static_map')
            source_to_map = self._map_from_local(scene)
            map_to_source = np.linalg.inv(source_to_map)
            local_table = None
            if table:
                if table['map_id'] != binding[2]['map_id']:
                    raise ValueError('seating_round_table_map_mismatch')
                local_table = dict(table, center_xy_m=_transform_pose([*table['center_xy_m'], 0.], map_to_source)[:2],
                                   park_gap_min_m=max(self.planning['safety_margin_m'], self.seating['table_clearance_m']))
            visited = event['visited_xy_m']
            rejected = event.get('rejected_views', [])
            allow_observe = len(visited) < 2
            feedback = dict(visited_xy_m=[_transform_pose([*xy, 0.], map_to_source)[:2] for xy in visited],
                            rejected_views=[dict(item, pose=_transform_pose(item['pose'], map_to_source))
                                            for item in rejected])
            prepared = prepare_direct(scene, observation, self.geometry, selection_id=value['selection_id'],
                                      task_binding=value['task_binding'], instruction=value['instruction'],
                                      table=local_table, roi=value.get('roi'), history=history,
                                      feedback=feedback, allow_observe=allow_observe)
            request_binding = prepared.input_binding
            result['keyframe'] = self._save_frame(prepared, observation, binding, source_to_map)
            with self.lock:
                self._expire()
                if self.closed or epoch != self.epoch:
                    return
                if self._stopped_epoch(binding) != since:
                    raise ValueError('seating_selection_superseded')
                self.keyframes.append(prepared)
                timeout_s = self.deadline-time.monotonic() if self.deadline else T3_DECISION_TIMEOUT_S
            result.update(source_stamp_s=stamp, source_rgb_stamp_s=prepared.source['rgb_stamp_s'],
                          source_observation_binding=prepared.source['observation_binding'],
                          request_binding=request_binding, local_identity=binding[0],
                          clock_domain=binding[1], map_binding=binding[2])
            mode = value.get('operator_mode')
            if mode:
                if mode == 'assisted':
                    threading.Thread(target=self._suggest, name='seating-advice', daemon=True,
                                     args=(prepared, source_to_map, epoch, signal, result)).start()
                context = (dict(result, sequence=0), table, binding, since, stamp, visited, epoch)
                with self.lock:
                    if epoch != self.epoch:
                        return
                    self.retry_context = context
                return self._run_operator(*context)
            phase, map_pose = self._model_pose(prepared, source_to_map, timeout_s, signal, result)
            result['pose_source'] = 'model'
            result.update(proposed_pose=map_pose, proposal_phase=phase)
            if phase == 'observe' and not allow_observe:
                raise ValueError('seating_observation_budget_exhausted')
            if phase == 'observe' and any(math.dist(map_pose[:2], xy) < .35 for xy in visited):
                raise ValueError('seating_view_already_visited')
            if any(math.dist(map_pose[:2], item['pose'][:2]) < .35 and
                   abs(wrap(map_pose[2]-item['pose'][2])) < math.pi/6 for item in rejected):
                raise ValueError('seating_pose_repeats_rejected_pose')
            if table and phase == 'park':
                result['mapped_round_table'] = dict(table, min_clearance_m=self.seating['table_clearance_m'])
            proposal = (phase, map_pose, table, binding, since, stamp)
            result.update(self._check(value['selection_id'], epoch, proposal, refresh_expired=True))
        except Exception as error:
            result.update(status='unavailable',
                          reason=str(error)[:240] if isinstance(error, ValueError) else type(error).__name__)
        self._finish(result, proposal, binding, since, epoch)

    def _retry_point_locked(self, epoch, phase, pose, checked):
        reason = checked.get('geometry_rejection') or checked.get('reason')
        if reason not in POINT_ERRORS:
            return False
        if self.closed or epoch != self.epoch or not self.retry_context:
            return False
        if phase == 'observe':
            self.points.pop('park', None)
        body = parking_geometry(self.geometry) if phase == 'park' else self.geometry
        self.rejection = dict(reason=reason, pose=pose, outline=body.polygon(pose).tolist(),
                              conflicts=checked.get('conflicts', []))
        if self.output is not None:
            original = self.retry_context[0]
            path = self.output / original['keyframe']['directory'] / 'rejections.jsonl'
            try:
                with path.open('a') as stream:
                    stream.write(json.dumps(dict(self.rejection, phase=phase, sequence=original['sequence']))+'\n')
            except OSError:
                import logging
                logging.exception('Could not save T3 rejection')
        self.waiting = True
        self.changed.notify_all()
        return True

    def _run_operator(self, original, table, binding, since, stamp, visited, epoch):
        proposal = None
        result = original.copy()
        try:
            while True:
                phase, pose, source = self._operator_pose(epoch)
                original['sequence'] += 1
                result = dict(original, proposed_pose=pose, proposal_phase=phase, pose_source=source)
                result['request_binding'] = fingerprint(dict(input=original['request_binding'], phase=phase,
                                                              pose=pose, source=source, sequence=result['sequence']))
                proposal = (phase, pose, table, binding, since, stamp)
                if table and phase == 'park':
                    result['mapped_round_table'] = dict(table, min_clearance_m=self.seating['table_clearance_m'])
                try:
                    if phase == 'observe' and len(visited) >= 2:
                        raise ValueError('seating_observation_budget_exhausted')
                    checked = self._check(result['selection_id'], epoch, proposal, refresh_expired=True)
                except ValueError as error:
                    checked = dict(status='unavailable', reason=str(error)[:240])
                with self.changed:
                    if checked['status']=='unavailable' and self._retry_point_locked(epoch, phase, pose, checked):
                        continue
                result.update(checked)
                break
        except Exception as error:
            result.update(status='unavailable', reason=str(error)[:240] if isinstance(error, ValueError) else type(error).__name__)
        self._finish(result, proposal, binding, since, epoch)

    def _finish(self, result, proposal, binding, since, epoch):
        if self.output is not None and 'keyframe' in result:
            folder = self.output / result['keyframe']['directory']
            try:
                (folder / 'proposal.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
            except (OSError, ValueError, TypeError):
                result.update(status='unavailable', reason='seating_proposal_recording_failed')
        with self.lock:
            self._expire()
            if not self.closed and epoch == self.epoch:
                if result['status'] in ('selected', 'observation') and not self._same_stop(binding, since):
                    result.update(status='unavailable', reason='seating_selection_superseded')
                self.proposal = proposal if result['status'] in ('selected', 'observation') else None
                if result['status']=='unavailable' and result.get('proposal_phase')=='observe':
                    # Never silently bypass a rejected observation and dispatch a queued park.
                    self.points.clear()
                self.waiting = False
                self.result = result
                self.deadline = None

    def _same_stop(self, binding, since):
        try:
            return self._stopped_epoch(binding) == since
        except ValueError:
            return False

    def _check(self, selection_id, epoch, proposal, *, refresh_expired=False):
        phase, pose, table, binding, since, stamp = proposal
        scene, now = self._current(epoch, binding, since, stamp)
        map_from_current = self._map_from_local(scene)
        current_from_map = np.linalg.inv(map_from_current)
        local = _transform_pose(pose, current_from_map)
        base = self.geometry.pose(scene.record['localization']['world_from_lidar'])
        margin = self.planning['safety_margin_m']
        body = parking_geometry(self.geometry) if phase == 'park' and self.asset is not None else self.geometry
        if phase == 'observe' and math.dist(local[:2], base[:2]) < .35 and abs(wrap(local[2]-base[2])) < math.pi/6:
            raise ValueError('seating_view_too_similar_to_current')
        if table:
            gap = round_clearance(table, body.polygon(pose))
            required_gap = max(margin, self.seating['table_clearance_m'] if phase == 'park' else 0.)
            if gap + 1e-6 < required_gap or gap <= 0.:
                raise ValueError('seating_pose_too_close_to_table')
        mapped = self.asset is not None
        request = dict(request_id=selection_id, task_id=selection_id, goal_revision=1,
                       mode='mapped' if mapped else 'local', frame_id=binding[2]['map_frame'] if mapped else binding[0][2],
                       target_reference='base_link', goal=pose if mapped else local,
                       goal_behavior='stop', motion_intent='forward_preferred')
        if mapped:
            request['map_snapshot_id'] = self.asset.manifest['snapshot_id']
        if mapped and table:
            request['map_keepout_circle'] = table_keepout_circle(table)
            if phase == 'park' and self.allow_local_approach:
                request['use_local_approach'] = True
        current = navigation_geometry(scene, now=now, asset=self.asset, check_asset=True,
                                      include_confirmed_free=bool(table) and self.allow_local_approach)
        endpoint = footprint_status(current, body, local, margin)
        parking = None
        if body is not self.geometry and endpoint == 'free':
            # Unknown cells never authorize later occupancy. Recheck them on each grid.
            full = footprint_details(current, self.geometry, local, margin, source_snapshot=current)
            if full.get('status') == 'outside':
                raise ValueError('seating_local_footprint_unknown')
            parking = dict(selection=selection_id, contacts=[])
            if full['occupied']:
                xy = np.asarray(full['occupied_cells']['xy_m'])
                ij = np.floor((xy-current.metadata['origin_xy'])/current.metadata['resolution']).astype(int)
                indices = ij[:,1]*current.layers['occupancy'].shape[1]+ij[:,0]
                if any(np.intersect1d(indices,circle_indices(current,o['xy'],o['radius_m'])).size
                       for o in observed_objects(scene.geometry)):
                    raise ValueError('seating_local_footprint_occupied')
                contacts = transform_poses(np.c_[xy,np.zeros(len(xy))],map_from_current)
                parking['contacts'] = contacts[:,:2].tolist()
            request['t3_parking'] = parking
            padding = parking_margin_grid(current, self.geometry, body, request, local, scene.geometry)
            extra = footprint_status(padding, self.geometry, local, margin)
            if extra != 'free':
                raise ValueError('seating_local_footprint_'+extra)
        if endpoint != 'free' and not (phase == 'observe' and mapped and self.allow_local_approach and endpoint == 'unknown'):
            if endpoint == 'occupied':
                details = footprint_details(current, body, local, margin, source_snapshot=current)
                centres = details.get('occupied_cells', {}).get('xy_m', [])
                return dict(status='unavailable', reason='seating_local_footprint_occupied',
                            conflicts=[_transform_pose([*xy, 0.], map_from_current)[:2] for xy in centres])
            raise ValueError('seating_local_footprint_'+endpoint)
        planner = Planner(self.planner_config, self.geometry, require_actual_start=True)
        route = planner.query(request, scene=scene, asset=self.asset, now=now, clock_domain=binding[1])
        if route['status'] != 'path_found':
            failure = dict(status='unavailable', reason=route.get('reason') or 'seating_approach_not_feasible',
                           path_status=route['status'], geometry_stamp_s=scene.record['as_of'],
                           geometry_scene_binding=scene.record['input_fingerprint'],
                           path_result_binding=route.get('result_binding'))
            attempts = route.get('search_attempts') or []
            if attempts and attempts[-1].get('reason') in ('no_curvature_route', 'disconnected_search_region'):
                failure['geometry_rejection'] = attempts[-1]['reason']
            return failure
        mapped_view = phase == 'observe' and mapped
        if mapped_view and self.allow_local_approach:
            self._audit_view(scene, route, current, current_from_map)
        elif not route.get('current_path_valid'):
            raise ValueError('seating_local_path_'+route.get('local_check', {}).get('status', 'unavailable'))
        if parking:
            audit = swept_check(padding, self.geometry.motion_frame, transform_poses(route['path'], current_from_map),
                                margin, self.planning['max_path_samples'], prefix=False)
            if audit['status'] != 'free':
                raise ValueError('seating_local_path_'+audit['status'])
        static = footprint_status(navigation_grid(self.asset), body, pose, margin) if mapped else None
        revised = (mapped and endpoint == 'free'
                   and (scene.geometry.metadata.get('navigation_fusion') or request.get('use_local_approach'))
                   and static in ('occupied', 'unknown'))
        if parking and static != 'free' and not revised:
            raise ValueError('seating_footprint_not_currently_free')
        latest, checked_now = self._current(epoch, binding, since, scene.record['as_of'])
        if checked_now-scene.record['as_of'] > self.tracking['observation_max_age_s']:
            # Repeat at most once, on a newer scene from the same stop.
            if refresh_expired and latest.record['as_of'] > scene.record['as_of']:
                return self._check(selection_id, epoch, proposal)
            raise ValueError('seating_checked_geometry_expired')
        return dict(status='observation' if phase == 'observe' else 'selected', reason=None,
                    pose=pose, geometry_stamp_s=scene.record['as_of'],
                    geometry_scene_binding=scene.record['input_fingerprint'], path_status='path_found',
                    path_result_binding=route.get('result_binding'),
                    mapped_reference_verified=mapped_view, conditional_prior_cleared=bool(revised),
                    parking_footprint_check=(dict(status='available',static_footprint=dict(status=static),
                                                  local_footprint=dict(status=endpoint)) if parking else None),
                    t3_parking=parking)

    def _audit_view(self, scene, route, current, local_from_map):
        """Verify static support and check occupied cells along the whole observation reference."""
        if route.get('reference_overlay', {}).get('status') != 'valid' or route.get('conditional_reference'):
            raise ValueError('seating_view_reference_not_supported_by_map')
        if route.get('local_check', {}).get('status') == 'occupied':
            raise ValueError('seating_view_current_path_occupied')
        raw = scene.geometry
        path = transform_poses(route['path'], local_from_map)
        if flat_navigation(raw) and raw.metadata.get('person_objects'):
            if footprint_status(current, self.geometry.motion_frame, path[-1], self.planning['safety_margin_m']) == 'occupied':
                raise ValueError('seating_view_current_path_occupied')
            people = PeopleModel(scene, self.planning['people'])
            background, _, _ = people.navigation_grid(scene, include_confirmed_free=True)
            routed = mapped_people_background(people, current, background)
            if routed is not None:
                current = routed
        blocked = (current.layers['occupancy'] == 100) | (raw.layers['occupancy'] == 100)
        if 'ground_conflict' in raw.layers:
            blocked |= raw.layers['ground_conflict']
        obstacle_grid = GridSnapshot(raw.metadata, dict(occupancy=np.where(blocked, 100, 0).astype(np.int8)))
        audit = swept_check(obstacle_grid, self.geometry.motion_frame, path, self.planning['safety_margin_m'],
                            self.planning['max_path_samples'], prefix=False)
        if audit['status'] != 'free':
            raise ValueError('seating_view_current_path_'+audit['status'])

    def recheck(self, value, *, footprint_rejected=False):
        required = {'selection_id', 'task_binding', 'request_binding'}
        if not isinstance(value, dict) or not required <= value.keys() or value.keys()-required-{'sequence'}:
            raise ValueError('Invalid seating recheck request')
        with self.lock:
            result = self.result or {}
            if (self.proposal is None or any(result.get(k) != v for k, v in value.items()) or
                    result.get('status') not in ('selected', 'observation')):
                return dict(accepted=False, error='seating_proposal_not_current',
                            executable=False, execution_feedback=False)
            proposal, epoch = self.proposal, self.epoch
        _, _, _, binding, since, _ = proposal
        try:
            if footprint_rejected:
                checked = dict(status='unavailable', reason='seating_footprint_not_currently_free')
            else:
                checked = self._check(value['selection_id'], epoch, proposal, refresh_expired=True)
        except ValueError as error:
            checked = dict(status='unavailable', reason=str(error)[:240], path_status=None,
                           path_result_binding=None, geometry_stamp_s=None, geometry_scene_binding=None)
        with self.lock:
            if self.closed or epoch != self.epoch or not self._same_stop(binding, since):
                return dict(accepted=False, error='seating_selection_superseded',
                            executable=False, execution_feedback=False)
            if self.result is not result or self.proposal is not proposal:
                return dict(accepted=False, error='seating_proposal_not_current', executable=False, execution_feedback=False)
            self.parking_approval = None
            if checked.get('status') == 'selected' and checked.get('t3_parking'):
                self.parking_approval = (proposal, copy.deepcopy(checked['t3_parking']),
                                         checked['geometry_stamp_s'])
            if checked['status']=='unavailable' and self._retry_point_locked(epoch, proposal[0], proposal[1], checked):
                self.proposal = None
                self.result = dict(status='selecting', selection_id=value['selection_id'], task_binding=value['task_binding'])
                self.thread = threading.Thread(target=self._run_operator, args=self.retry_context, daemon=True)
                self.thread.start()
                return dict(self.result, accepted=True, executable=False, execution_feedback=False)
            return dict(copy.deepcopy(result), **checked, accepted=True, executable=False, execution_feedback=False)

    def consume_parking(self, request):
        """An Agent may submit only the exact, freshly checked stop, once."""
        with self.lock:
            approval, self.parking_approval = self.parking_approval, None
            if not approval or approval[0] is not self.proposal or self.closed:
                raise ValueError('seating_parking_not_current')
            (phase, pose, table, binding, since, _), parking, stamp = approval
            if (phase != 'park' or request['goal'] != pose or request['t3_parking'] != parking
                    or request.get('map_keepout_circle') != (table_keepout_circle(table) if table else None)
                    or request.get('map_snapshot_id') != self.asset.manifest['snapshot_id']
                    or not self.latest_geometry or self._binding(self.latest_geometry[0]) != binding
                    or not self._same_stop(binding,since)):
                raise ValueError('seating_parking_not_current')
            age = self._source_now(self.latest_geometry[1])-stamp
            if age < 0 or self.latest_geometry[0].record['as_of'] < stamp:
                raise ValueError('seating_parking_not_current')
            if age > self.tracking['observation_max_age_s']:
                raise ValueError('seating_parking_geometry_expired')

    def snapshot(self):
        with self.lock:
            self._expire()
            return copy.deepcopy(self.result)

    def close(self):
        with self.lock:
            self.closed = True
            self._discard('seating_worker_closed')
            self.frames.clear()
            self.displayed_frames.clear()
            self.keyframes.clear()
        if self.thread is not None:
            self.thread.join(timeout=2.)
