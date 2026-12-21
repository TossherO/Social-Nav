"""Small interactive-session state beside the existing command and control owners."""
import copy
import json
import os
import re
import socket
import threading
import time
import math
import uuid


class CommissioningStartCheck:
    def __init__(self, plan, asset, geometry, motion, planning):
        from navigation.safety.config import load_safety_config

        self.plan, self.asset, self.geometry, self.motion = plan, asset, geometry, motion
        self.margin = planning['safety_margin_m']
        settings = load_safety_config()
        self.max_scene_age = planning['max_geometry_age_s']
        self.max_pose_age = min(settings['feedback_max_age_s'], motion['state_max_age_s'])
        self._cache = None
        self._lock = threading.Lock()

    def check(self, observation):
        from navigation.control.commissioning import map_status, state_matches_scene
        from navigation.planning.footprint import footprint_status
        from navigation.planning.inputs import validate_grid
        from perception.environment.navigation import navigation_geometry
        from perception.mapping_localization.context import pose_matrix

        result = dict(ready=False, reason='commissioning_observation_unavailable', footprint_status=None,
                      scene_stamp_s=None, association_stamp_s=None, local_identity=None)
        if observation is None or observation[0] is None:
            return result
        scene, row, source_now, source_mono = observation
        record = scene.record
        stamp = record['as_of']
        measured = record['prior'].get('measurement_stamp_s')
        result.update(scene_stamp_s=stamp, association_stamp_s=measured,
                      local_identity=[record[k] for k in ('session_id', 'generation', 'frame_id')])
        try:
            now = source_now + (time.monotonic() - source_mono)
            if (record['clock_domain'] != 'runtime_live' or not 0 <= now - stamp <= self.max_scene_age or
                    record['localization']['status'] != 'valid' or record['geometry']['status'] != 'valid'):
                return dict(result, reason='commissioning_scene_invalid_or_stale')
            reason = map_status(scene, self.asset, now)
            if reason:
                return dict(result, reason=reason)
            if not state_matches_scene(row, scene, now, self.max_pose_age):
                return dict(result, reason='commissioning_localization_unavailable')
            with self._lock:
                if self._cache is None or self._cache[0] is not scene:
                    scene.verify()
                    validate_grid(scene.geometry)
                    self._cache = scene, navigation_geometry(scene, now=now, asset=self.asset, check_asset=True)
                grid = self._cache[1]
            pose = self.geometry.pose(pose_matrix(row['position'], row['quaternion_xyzw']))
            status = footprint_status(grid, self.geometry, pose, self.margin)
            now = source_now + (time.monotonic() - source_mono)
            if not 0 <= now - stamp <= self.max_scene_age:
                return dict(result, reason='commissioning_scene_invalid_or_stale')
            if not 0 <= now - measured <= scene.geometry.metadata['navigation_fusion']['max_association_age_s']:
                return dict(result, reason='commissioning_map_association_unavailable')
            if not state_matches_scene(row, scene, now, self.max_pose_age):
                return dict(result, reason='commissioning_localization_unavailable')
        except (ValueError, KeyError, TypeError):
            return dict(result, reason='commissioning_scene_binding_invalid')
        return dict(result, ready=status == 'free', reason=None if status == 'free' else 'motion_sweep_' + status,
                    footprint_status=status)


class InteractiveSession:
    def __init__(self, *, live, safety, output, execute=False, bag_shadow=None, commissioning=None,
                 commissioning_vehicle_limits=None, planning_recorder=None, handoff_arm_token=None):
        self.live, self.safety, self.output, self.execute = live, safety, output, execute
        self.bag_shadow = bag_shadow
        self.lock = threading.RLock()
        self.handoff_arm_token = handoff_arm_token
        self.handoff_arm_inhibited = handoff_arm_token is not None
        self.parent = self.child = None
        if not live:
            self.parent, self.child = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.pause_requested = self.paused = self.source_ended = False
        self.epoch = 0
        self.command_generation = 0
        self.preview = self.observation = None
        self.review_source = None
        self.review_displayed = None
        self.goal_intent = None
        self.direct_goal_completion = None
        self.planning_recorder = planning_recorder
        self.record_goal_enabled = False
        self.record_goal_control = None
        self.last_safety_scene = None
        self.offset_s = self.stamp_s = None
        self.playback_epoch = None
        self.commissioning = commissioning
        self.commissioning_observation = None
        self.commissioning_vehicle_limits = commissioning_vehicle_limits
        self.commissioning_previous_token = None
        self.commissioning_control_token = None if commissioning is None else commissioning.plan.token
        self.commissioning_tokens = set() if commissioning is None else {commissioning.plan.token}
        self.commissioning_goal = None
        self.commissioning_retiring = False
        self.commissioning_cancel_sent = False
        self.commissioning_arm_sent = False

    def note_command(self, kind, value):
        with self.lock:
            if self.bag_shadow is not None:
                self.bag_shadow.toggle(False, reason='manual_override')
                self.goal_intent = None
            self.command_generation += 1
            self.preview = None

    def handle(self, kind, value, *, serial_link_epoch=None):
        if kind == 'record_goal_evidence':
            if (not self.live or self.commissioning is not None or self.planning_recorder is None
                    or not isinstance(value,dict) or set(value)!={'enabled'} or type(value['enabled']) is not bool):
                raise ValueError('Goal recording requires a live navigation session and a Boolean enabled flag')
            with self.lock:
                if value['enabled'] != self.record_goal_enabled:
                    self.record_goal_enabled = value['enabled']
                    self.record_goal_control = None
                    if value['enabled'] and self.last_safety_scene is not None:
                        self.planning_recorder.submit_safety_scene(self.last_safety_scene)
            return dict(accepted=True)
        if kind == 'save_anomaly_review':
            return self.save_anomaly_review(value)
        if kind == 'shadow_navigation':
            if self.live or self.execute or self.bag_shadow is None:
                raise ValueError('Recorded-route planning requires a bag without hardware output')
            if set(value) != {'enabled'} or type(value['enabled']) is not bool:
                raise ValueError('Shadow navigation requires a Boolean enabled value')
            with self.lock, self.bag_shadow.lock:
                if self.bag_shadow.enabled == value['enabled']:
                    return dict(accepted=True, changed=False, **self.bag_shadow.status())
                self.bag_shadow.toggle(value['enabled'])
                self.preview = None
                self.goal_intent = None
                self.command_generation += 1
                return dict(accepted=True, changed=True, **self.bag_shadow.status())
        if kind == 'session_status':
            if value != {}:
                raise ValueError('Session status takes an empty object')
            return self.status()
        if kind == 'playback':
            if self.live or set(value) != {'paused'} or type(value['paused']) is not bool:
                raise ValueError('Playback pause is available only for a bag')
            with self.lock:
                if self.source_ended and not value['paused']:
                    raise ValueError('End of bag: restart to seek to another interval')
                self.pause_requested = value['paused']
                self.review_source = None
                self.review_displayed = None
                self.preview = None
                self.command_generation += 1
                self.parent.send(json.dumps(value).encode())
            return dict(accepted=True, state='pausing' if value['paused'] else 'resuming', executable=False)
        if kind == 'release_handoff_arm_inhibit':
            with self.lock:
                if self.handoff_arm_token is None or value != {'token':self.handoff_arm_token}:
                    raise ValueError('Invalid destination floor handoff token')
                if self.handoff_arm_inhibited:
                    chassis = self._chassis_status() or {}
                    if chassis.get('status_fresh') is not True:
                        return dict(accepted=False, error='destination_chassis_status_unavailable', execution_feedback=False)
                    if chassis.get('state') != 'disarmed':
                        return dict(accepted=False, error='destination_disarm_required', execution_feedback=False)
                    self.handoff_arm_inhibited = False
            return dict(accepted=True, execution_feedback=False)
        if kind == 'arm':
            if not self.live or not self.execute:
                raise ValueError('This session has no enabled hardware output')
            if self.commissioning is not None:
                return self._arm_commissioning(value)
            if set(value) != {'enabled'} or type(value['enabled']) is not bool:
                raise ValueError('Arming requires a Boolean enabled value')
            with self.lock:
                if value['enabled'] and self.handoff_arm_inhibited:
                    raise ValueError('Destination floor handoff pending. Keep the chassis disarmed until the Agent allows manual arming.')
                epoch = serial_link_epoch
                if epoch is None:
                    epoch = getattr(self.safety, 'serial_link_epoch', None)
                if value['enabled']:
                    chassis = self._chassis_status() or {}
                    if type(epoch) is int and (not chassis.get('serial_ready') or
                                               chassis.get('serial_link_epoch') != epoch):
                        raise ValueError('chassis_serial_reconnecting')
                    if not chassis.get('status_fresh'):
                        raise ValueError('chassis_status_unavailable')
                    if chassis.get('state') in ('checking_stationary','arming','armed'):
                        return dict(accepted=True, unchanged=True, execution_feedback=False)
                    if chassis.get('state') != 'disarmed' or type(chassis.get('arm_revision')) is not int:
                        raise ValueError('chassis_status_unavailable')
                    value = dict(value, expected_arm_revision=chassis['arm_revision'])
                    if type(epoch) is int:
                        value['serial_link_epoch'] = epoch
                self.safety.command('arm', value)
            return dict(accepted=True, execution_feedback=False)
        raise ValueError('Unknown interactive session command')

    def update_playback(self, packet):
        with self.lock:
            if packet['epoch'] != self.playback_epoch or packet['paused'] != self.paused:
                self.epoch += 1
                self.review_source = None
                self.review_displayed = None
                self.preview = None
                self.goal_intent = None
                self.command_generation += 1
            self.playback_epoch = packet['epoch']
            self.paused = self.pause_requested = packet['paused']
            self.source_ended = packet['source_ended']
            self.offset_s, self.stamp_s = packet['offset_s'], packet['stamp_s']

    def publish_observation(self, scene, row, *, goal_intent=None, token=None, commissioning_clock=None):
        with self.lock:
            if token is None or token == self.command_generation:
                self.goal_intent = copy.deepcopy(goal_intent)
            self.observation = dict(localization=copy.deepcopy(row),
                prior=None if scene is None else copy.deepcopy(scene.record['prior']),
                scene_stamp_s=None if scene is None else scene.record['as_of'])
            if self.commissioning is not None:
                self.commissioning_observation = (None if commissioning_clock is None else
                    (scene, self.observation['localization'], *commissioning_clock))

    def complete_direct_goal(self, completion):
        with self.lock:
            if self.goal_intent == completion['request']:
                self.goal_intent = None
            self.direct_goal_completion = copy.deepcopy(completion)

    def require_commissioning_start(self, request=None):
        with self.lock:
            observation = self.commissioning_observation
            start = self.commissioning.check(observation)
            if not start['ready']:
                raise ValueError(start['reason'])
            if request is not None and not self.commissioning.plan.matches(request, observation[0]):
                raise ValueError('commissioning_goal_mismatch')
            reason = self._commissioning_start_gate(self._chassis_status())
            if reason is not None:
                raise ValueError(reason)

    def _commissioning_start_gate(self, chassis, *, allow_armed=False):
        if self.commissioning_retiring:
            return 'commissioning_stopped'
        if self.commissioning.plan.reusable:
            if not (self._commissioning_ack(chassis, 'disarmed') or
                    allow_armed and self._commissioning_ack(chassis, 'armed')):
                return 'commissioning_disarm_ack_unavailable'
            if chassis.get('commissioning_retired') is True:
                return 'commissioning_stopped'
        return None

    def _commissioning_ack(self, chassis, state):
        plan = self.commissioning.plan
        return (self.commissioning_control_token == plan.token and chassis is not None and
                chassis.get('status_fresh') is True and chassis.get('state') == state and
                chassis.get('commissioning_token') == plan.token and
                chassis.get('commissioning_binding') == plan.binding)

    def _commissioning_retired(self, chassis):
        return (self.commissioning_retiring and self.commissioning_goal is None and
                self._commissioning_ack(chassis, 'disarmed') and chassis.get('commissioning_retired') is True)

    def prepare_commissioning(self, value):
        """Stage a frozen plan for the control loop after CPU and chassis retirement."""
        with self.lock:
            if (not self.live or not self.execute or self.commissioning is None or
                    not self.commissioning.plan.reusable):
                raise ValueError('Commissioning preparation requires a reusable live velocity test session')
            if (not isinstance(value, dict) or set(value) != {'previous_token', 'token'} or
                    any(not isinstance(token, str) or re.fullmatch('[0-9a-f]{32}', token) is None
                        for token in value.values())):
                raise ValueError('Invalid commissioning preparation tokens')
            previous, token = value['previous_token'], value['token']
            plan = self.commissioning.plan
            if token == plan.token and previous == self.commissioning_previous_token:
                return None
            if previous != plan.token or token in self.commissioning_tokens:
                raise ValueError('commissioning_segment_mismatch')
            if not self._commissioning_retired(self._chassis_status()):
                raise ValueError('commissioning_previous_segment_not_retired')
            prepared = plan.next_segment(token, self.commissioning.motion,
                                         vehicle_limits=self.commissioning_vehicle_limits)
            self.safety.command('commissioning_prepare', value)
            self.commissioning.plan = prepared
            self.commissioning_previous_token = previous
            self.commissioning_tokens.add(token)
            self.commissioning_retiring = self.commissioning_cancel_sent = self.commissioning_arm_sent = False
            self.command_generation += 1
            self.goal_intent = None
            return prepared

    def submit_commissioning_intent(self, kind, value):
        """Forward an intent exactly once for the installed plan."""
        with self.lock:
            plan = self.commissioning.plan
            if kind == 'goal':
                if not plan.matches(value):
                    raise ValueError('commissioning_goal_mismatch')
                if self.commissioning_retiring:
                    raise ValueError('commissioning_stopped')
                if self.commissioning_goal is not None:
                    if value != self.commissioning_goal:
                        raise ValueError('commissioning_goal_changed')
                    return False
                self.require_commissioning_start(value)
                self.safety.command(kind, value)
                self.commissioning_goal = copy.deepcopy(value)
            else:
                if value['task_id'] != plan.goal_id or value['goal_revision'] != 1:
                    raise ValueError('commissioning_cancel_mismatch')
                if self.commissioning_cancel_sent:
                    return False
                self.safety.command(kind, value)
                self.commissioning_retiring = self.commissioning_cancel_sent = True
            return True

    def _arm_commissioning(self, value):
        with self.lock:
            plan = self.commissioning.plan
            fields = {'enabled', 'commissioning_token'}
            if (not isinstance(value, dict) or type(value.get('enabled')) is not bool or
                    (set(value) != fields and (plan.reusable or set(value) != {'enabled'}))):
                raise ValueError('Commissioning arming requires a Boolean and the current token')
            if value.get('commissioning_token', plan.token) != plan.token:
                raise ValueError('commissioning_segment_mismatch')
            if value['enabled']:
                if self.commissioning_retiring:
                    raise ValueError('commissioning_stopped')
                if self.commissioning_arm_sent:
                    raise ValueError('Commissioning requires a new segment to arm again')
                if self.commissioning_goal is None:
                    raise ValueError('Commissioning requires an accepted velocity test goal before arming')
                self.require_commissioning_start()
            elif self.commissioning_retiring:
                return dict(accepted=True, execution_feedback=False)
            self.safety.command('arm', dict(enabled=value['enabled'], commissioning_token=plan.token))
            if value['enabled']:
                self.commissioning_arm_sent = True
            else:
                self.commissioning_retiring = True
            return dict(accepted=True, execution_feedback=False)

    def commissioning_command_applied(self, kind, value):
        with self.lock:
            if kind == 'commissioning_prepare' and value == self.commissioning.plan:
                self.commissioning_control_token = value.token
            elif kind == 'cancel' and value['task_id'] == self.commissioning.plan.goal_id:
                self.commissioning_goal = None

    def commissioning_request_current(self, request):
        with self.lock:
            return not self.commissioning_retiring and request == self.commissioning_goal

    def freeze_review(self, scene, device, row, *, epoch, max_grid_age_s, max_association_age_s):
        """Pin the first eligible scene for this pause, independently of display sampling."""
        with self.lock:
            if self.live or not self.paused or not self.pause_requested or epoch!=self.epoch:
                return None
            if self.review_source is None and scene is not None and device is not None:
                meta=scene.geometry.metadata;prior=scene.record['prior'];stamp=scene.record['as_of']
                measured=prior.get('measurement_stamp_s')
                if (self.stamp_s is not None and stamp<=self.stamp_s and 0<=row['stamp_s']-stamp<=max_grid_age_s
                        and row['health']==0 and row.get('has_map_pose') and prior.get('valid')
                        and row.get('map_frame')==prior.get('map_frame') and row.get('map_revision')==prior.get('map_revision')
                        and measured is not None and 0<=row['stamp_s']-measured<=max_association_age_s
                        and all(meta[k]==row[k] for k in ('session_id','generation','frame_id'))
                        and device.metadata['snapshot_id']==meta['snapshot_id']):
                    self.review_source=(scene,device,copy.deepcopy(row))
            return self.review_source

    def confirm_review_display(self, epoch, snapshot_id):
        with self.lock:
            if (self.paused and self.pause_requested and epoch==self.epoch and self.review_source is not None
                    and self.review_source[0].geometry.metadata['snapshot_id']==snapshot_id):
                self.review_displayed=snapshot_id

    def save_anomaly_review(self, value):
        with self.lock:
            if self.live or not self.paused or not self.pause_requested or self.review_displayed is None:
                raise ValueError('请暂停回放并等待局部地图就绪。')
            if (not isinstance(value,dict) or value.get('epoch')!=self.epoch
                    or value.get('snapshot_id')!=self.review_displayed):
                raise ValueError('暂停画面已变化，请重新圈定区域。')
            scene,device,_ = self.review_source
            if self.stamp_s is None or scene.record['as_of']>self.stamp_s:
                raise ValueError('暂停时刻与局部地图时间尚未对齐。')
            prior = scene.record['prior']
            if not prior.get('valid') or value.get('frame')!=prior.get('map_frame'):
                raise ValueError('请在定位已就绪的地图坐标系中圈定区域。')
            corners = value.get('corners')
            if (not isinstance(corners,list) or len(corners)!=2 or any(not isinstance(p,list) or len(p)!=3
                    or any(type(n) not in (int,float) or not math.isfinite(n) for n in p) for p in corners)):
                raise ValueError('请选择两个有效的矩形对角点。')
            bounds = [[min(a,b),max(a,b)] for a,b in zip(*corners)]
            if any(low==high for low,high in bounds[:2]):
                raise ValueError('矩形需要有宽度和高度，请选择另一个对角点。')
            evidence = dict(frame=value['frame'], corners_xyz=corners,
                            bounds_xy=[bounds[0][0],bounds[1][0],bounds[0][1],bounds[1][1]],
                            playback_offset_s=self.offset_s, playback_stamp_s=self.stamp_s,
                            map_stamp_s=scene.record['as_of'], snapshot_id=scene.geometry.metadata['snapshot_id'])
            if device.metadata != scene.geometry.metadata:
                raise ValueError('Scene export/device observation mismatch')
        directory = self.output/'anomaly_reviews'/uuid.uuid4().hex[:12]
        scene.save(directory/'scene')
        evidence['scene_binding'] = scene.record['input_fingerprint']
        (directory/'review.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        return dict(accepted=True, path=str(directory), **evidence)

    def clear_preview(self, token):
        with self.lock:
            if token == self.command_generation:
                self.preview = None

    def publish_preview(self, value, token):
        with self.lock:
            if token != self.command_generation or not self.paused:
                return False
            self.preview = copy.deepcopy(value)
            # One current result; immutable source scenes stay in the runtime.
            (self.output/'preview.json').write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
            return True

    def chassis_status(self):
        """Read only the same chassis evidence returned by the full session snapshot."""
        with self.lock:
            return self._chassis_status()

    def _chassis_status(self):
        if not self.execute:
            return None
        try:
            chassis = json.loads((self.output/'chassis/status.json').read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return None
        if not isinstance(chassis, dict):
            return None
        stamp = chassis.get('status_mono')
        age = None if type(stamp) not in (int, float) else time.monotonic() - stamp
        chassis['status_age_s'] = age
        chassis['status_fresh'] = age is not None and 0 <= age <= .5
        if chassis.get('serial_owner_stopped') is True:
            chassis['status_fresh'] = False
            return chassis
        epoch = getattr(self.safety, 'serial_link_epoch', None)
        if type(epoch) is int and (chassis.get('serial_link_epoch') != epoch or not chassis.get('serial_ready')):
            chassis.update(state='unavailable', reason='chassis_serial_reconnecting', status_fresh=False)
            return chassis
        if not chassis['status_fresh']:
            chassis.update(reported_state=chassis.get('state'), state='unavailable', reason='chassis_status_stale')
        return chassis

    def _commissioning_segment_status(self, chassis):
        if self._commissioning_retired(chassis):
            state = 'retired'
        elif self.commissioning_retiring:
            state = 'retiring'
        elif self.commissioning_goal is not None:
            state = 'goal_accepted'
        elif self._commissioning_start_gate(chassis) is not None:
            state = 'preparing'
        else:
            state = 'ready'
        return dict(token=self.commissioning.plan.token, previous_token=self.commissioning_previous_token,
                    state=state)

    def note_safety_scene(self, scene):
        with self.lock:
            self.last_safety_scene = scene
            if self.record_goal_enabled and scene is not None:
                self.planning_recorder.submit_safety_scene(scene)

    def publish_goal_recording(self, packet, cancelled_request, idle_feedback, reference, fault, localization,
                               *, stamp_mono):
        with self.lock:
            if not self.record_goal_enabled:return
            self.record_goal_control = dict(
                sequence_id=packet['sequence_id'], received_mono=time.monotonic(), stamp_s=packet['stamp_s'],
                stamp_mono=stamp_mono,
                clock_domain=packet['clock_domain'], scene_binding=packet.get('scene_binding'),
                request=copy.deepcopy(packet.get('request')), cancelled_request=copy.deepcopy(cancelled_request),
                feedback=copy.deepcopy(packet.get('feedback')), idle_feedback=copy.deepcopy(idle_feedback),
                reference_status=None if reference is None else {k:reference.get(k) for k in ('status','reason')},
                environment_fault=fault, localization={k:localization.get(k) for k in
                    ('stamp_s','frame_id','generation','session_id','health')},
                safety_scenes_dropped=self.planning_recorder.safety_dropped,
                archive_error=self.planning_recorder.error)

    def status(self):
        with self.lock:
            chassis = self._chassis_status()
            result = dict(live=self.live, hardware_enabled=self.execute,
                        ros_master_uri=os.environ.get('ROS_MASTER_URI','http://localhost:11311'),
                        chassis=chassis,
                        paused=self.paused, pause_requested=self.pause_requested,
                        review_available=self.review_displayed is not None and self.paused and self.pause_requested,
                        review_snapshot_id=self.review_displayed,
                        source_ended=self.source_ended, epoch=self.epoch,
                        stamp_s=self.stamp_s, offset_s=self.offset_s,
                        observation=copy.deepcopy(self.observation), preview=copy.deepcopy(self.preview),
                        goal_intent=copy.deepcopy(self.goal_intent),
                        goal_recording=copy.deepcopy(self.record_goal_control),
                        shadow_navigation=(dict(available=False,enabled=False,state='unavailable')
                                           if self.bag_shadow is None else self.bag_shadow.status()),
                        executable=False, execution_feedback=False)
            if self.live and self.commissioning is None:
                result['direct_goal_completion'] = copy.deepcopy(self.direct_goal_completion)
            if self.handoff_arm_token is not None:
                result['handoff_arm_inhibited'] = self.handoff_arm_inhibited
            if self.commissioning is not None:
                result['commissioning_segment'] = self._commissioning_segment_status(chassis)
                reason = self._commissioning_start_gate(chassis, allow_armed=self.commissioning_arm_sent)
                observation = self.commissioning_observation
        if self.commissioning is not None:
            result['commissioning_start'] = self.commissioning.check(observation)
            if reason is not None:
                result['commissioning_start'].update(ready=False, reason=reason)
        return result

    def close(self):
        for channel in (self.parent, self.child):
            if channel is not None:
                channel.close()
