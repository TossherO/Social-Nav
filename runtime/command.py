"""Local navigation-intent IPC. Commands never bypass independent safety."""
import argparse
import base64
from collections import OrderedDict, deque
import copy
import json
import math
import os
from pathlib import Path
import queue
import socket
import threading
import tempfile
import time
from interfaces.runtime import AGENT_IMAGE_MAX_BYTES
from navigation import DEFAULT_PEDESTRIAN_POLICY, PEDESTRIAN_POLICIES
from navigation.planning.manual_goal import direct_rviz_goal
from navigation.planning.map_keepout import SEGMENT_FIELDS, map_segments
from .transport import Connection, exchange_request
from .metrics import trace_slow


ACTIVE_FOLLOW_STATES = ('starting', 'running', 'searching', 'observing_passage')
SESSION_COMMANDS = ('session_status', 'pedestrian_policy', 'seating_point', 'follow_motion', 'follow_search_pose', 'playback', 'arm', 'shadow_navigation', 'save_anomaly_review',
                    'commissioning_prepare', 'record_goal_evidence', 'operator_cancel', 'release_handoff_arm_inhibit')


class AgentState:
    def __init__(self):
        self.lock = threading.Lock()
        self.control = self.observation = self.image = self.updated_mono = None
        self.vehicle_context = None
        self.goal_evidence = None
        self.follow = None
        self.follow_frame = self.follow_candidate_frame = None
        self.follow_view_revision = 0
        self.follow_view_handle = None
        self.follow_candidate_history = deque(maxlen=16)
        self.follow_references = OrderedDict()
        self.follow_candidates_requested_mono = None
        self.seating=None
        self.follow_enabled=False
        self.follow_passage_enabled=False
        self.follow_passage_capable=False
        self.restored_follow_ids=[]
        self.environment_epoch=0
        self.environment_fault=None
        self.environment_cutoff=None

    def enable_goal_observations(self):
        with self.lock:
            self.goal_evidence = GoalObservationEvidence()

    def configure_vehicle(self, geometry, motion):
        from navigation.kinematics import DIRECTIONAL_RATE_AXES
        keys = ('allow_reverse','allow_in_place_rotation','min_turning_radius_m','max_forward_mps','max_reverse_mps',
                'max_angular_rps','max_acceleration_mps2','max_angular_acceleration_rps2',*DIRECTIONAL_RATE_AXES,'parameters_assumed')
        with self.lock:
            self.vehicle_context = dict(footprint=geometry.footprint.tolist(),base_from_lidar=geometry.base_from_lidar.tolist(),
                motion_center_xy_m=geometry.motion_center_xy_m.tolist(),
                source=copy.deepcopy(geometry.source),assumed=geometry.assumed,
                motion={k:copy.deepcopy(motion[k]) for k in keys if k in motion})

    def invalidate_environment(self, fault, epoch):
        with self.lock:
            self.environment_epoch=epoch
            self.environment_fault=fault.reason
            self.environment_cutoff=([*fault.identity,fault.frame],fault.stamp_ns)
            self.observation=self.image=None
            self._clear_follow_observations()
            if self.goal_evidence is not None:
                self.goal_evidence.key=self.goal_evidence.since=self.goal_evidence.last=None
            if self.control is not None:
                if self.control.get('goal_association') in ('tracking', 'recovered'):
                    self.control['goal_association'] = 'waiting'
                self.control.update(map_binding=None,scene_binding=None,agent_mapped_pose=None,
                    goal_observation=None,idle_feedback=None,manual_preview=None,feedback={},route_progress=None,
                    reason=fault.reason,planning_status='unavailable',planning_reason=fault.reason,
                    reference_observation=None,control_observation=None,
                    reference_accepted=False,environment_epoch=epoch,environment_fault=fault.reason)

    def _environment_observation_current(self, record):
        if self.environment_fault is not None:return False
        if self.environment_cutoff is None:return True
        identity,cutoff=self.environment_cutoff
        if record.get('local_identity')!=identity:return True
        stamp=record.get('stamp_ns')
        return stamp>cutoff if type(stamp) is int else record.get('stamp_s',-float('inf'))>cutoff/1e9

    def publish_control(self, packet, localization=None, *, map_binding=None, cancelled_request=None, idle_feedback=None,
                        manual_preview=None, reference_observation=None, control_observation=None,
                        agent_mapped_pose=None, environment_epoch=0, environment_fault=None, route_progress=None,
                        goal_association=None,association_follow_call=None):
        value = dict(request=copy.deepcopy(packet.get('request')), stamp_s=packet['stamp_s'], clock_domain=packet['clock_domain'],
            scene_binding=packet.get('scene_binding'), feedback=copy.deepcopy(packet.get('feedback') or {}),
            reason=packet.get('reason'), reference_accepted=packet.get('result_accepted', False),
            source_packet_binding=packet.get('packet_binding'), scope='shadow_recommendation_not_execution',
            execution_feedback=False, task_completed=False, executable=False)
        value['map_binding'] = copy.deepcopy(map_binding)
        value['cancelled_request'] = copy.deepcopy(cancelled_request)
        value['idle_feedback'] = copy.deepcopy(idle_feedback)
        value['manual_preview'] = copy.deepcopy(manual_preview)
        value['reference_observation'] = copy.deepcopy(reference_observation)
        value['control_observation'] = copy.deepcopy(control_observation)
        value['agent_mapped_pose'] = copy.deepcopy(agent_mapped_pose)
        value['route_progress'] = copy.deepcopy(route_progress)
        value['goal_association'] = goal_association
        if association_follow_call is not None:value['association_follow_call']=association_follow_call
        value.update(environment_epoch=environment_epoch,environment_fault=environment_fault)
        proposal=packet.get('proposal') or {}
        value['planning_status']=proposal.get('status')
        value['planning_reason']=proposal.get('reason')
        value['localization'] = None if localization is None else {k: copy.deepcopy(localization.get(k)) for k in
            ('stamp_s', 'session_id', 'generation', 'frame_id', 'health', 'source', 'position', 'quaternion_xyzw')}
        with self.lock:
            if environment_epoch!=self.environment_epoch:return
            previous = self.control
            if previous is not None and (
                    value['clock_domain'] != previous['clock_domain'] or value['stamp_s'] < previous['stamp_s'] or
                    self._local_identity(previous) is not None and
                    self._local_identity(value) != self._local_identity(previous)):
                self._clear_follow_observations()
            self.environment_fault=environment_fault
            if environment_fault is not None:
                value.update(planning_status='unavailable',planning_reason=environment_fault,
                             reference_observation=None,control_observation=None)
            if self.goal_evidence is not None:
                waypoints = (value['request'] or {}).get('route_waypoints')
                arrival_packet = packet
                if waypoints is not None and len((route_progress or {}).get('visits',[]))!=len(waypoints):
                    arrival_packet = dict(packet,recorded_goal_diagnostic=None)
                value['goal_observation'] = self.goal_evidence.update(arrival_packet,map_binding)
            self.control, self.updated_mono = value, time.monotonic()
            if self.seating is not None:
                self.seating.note_control(value)

    def publish_observation(self, record, image):
        if image is not None and len(image) > AGENT_IMAGE_MAX_BYTES:
            raise ValueError('Agent observation exceeds IPC budget')
        encoded = None if image is None else base64.b64encode(image).decode()
        snapshot = copy.deepcopy(record)
        with self.lock:
            if not self._environment_observation_current(snapshot):return
            self.observation, self.image = snapshot, encoded

    def follow_candidate(self,observation_id,candidate_binding):
        with self.lock:
            for record,image in reversed(self.follow_candidate_history):
                if (record.get('observation_id')==observation_id and
                        (record.get('follow_candidates') or {}).get('binding')==candidate_binding):
                    return copy.deepcopy(record),image
        return None

    def confirm_follow_reference(self, observation, reference, crop):
        with self.lock:
            if (not self._current_follow_observation(observation,max_age_s=math.inf) or
                    self._local_identity(self.control) != observation['local_identity'] or
                    (self.control.get('localization') or {}).get('health') != 0 or
                    observation.get('map_binding') != self.control.get('map_binding') or
                    self.updated_mono is None or time.monotonic() - self.updated_mono > .5):
                raise ValueError('follow_agent_observation_context_changed')
            if not any(record['observation_id']==reference['observation_id'] and
                       record['follow_candidates']['binding']==reference['candidate_binding']
                       for record,_ in self.follow_candidate_history):
                raise ValueError('follow_agent_observation_unavailable')
            reference_id = reference['reference_id']
            if reference_id not in self.follow_references and len(self.follow_references) == 8:
                scope = (reference['task_id'], reference['task_revision'])
                oldest = next((key for key, (saved, _) in self.follow_references.items()
                               if (saved['task_id'], saved['task_revision']) != scope), None)
                if oldest is None:
                    raise ValueError('follow_agent_saved_reference_capacity')
                del self.follow_references[oldest]
            self.follow_references[reference_id] = (copy.deepcopy(reference), crop)
            self.follow_references.move_to_end(reference_id)

    def saved_follow_crop(self, reference):
        with self.lock:
            entry = self.follow_references.get(reference['reference_id'])
            if entry is None:
                raise ValueError('follow_agent_saved_reference_unavailable')
            if reference != entry[0]:
                raise ValueError('follow_agent_reference_mismatch')
            return entry[1]

    def publish_follow(self, value):
        with self.lock:
            previous = self.follow or {}
            ended = previous.get('status') in ACTIVE_FOLLOW_STATES and value.get('status') not in ACTIVE_FOLLOW_STATES
            if previous.get('handle') != value.get('handle') or ended:
                self._clear_follow_observations()
            if ended and self.follow_view_handle == value.get('handle'):
                self.follow_view_handle = None
            self.follow=copy.deepcopy(value)

    def _clear_follow_observations(self):
        self.follow_frame = self.follow_candidate_frame = None
        self.follow_candidate_history.clear()
        self.follow_view_revision += 1

    def clear_follow_observations(self, *, stopped_call_id=None):
        with self.lock:
            self._clear_follow_observations()
            if stopped_call_id is not None and (self.follow_view_handle or {}).get('call_id') == stopped_call_id:
                self.follow_view_handle = None

    def reserve_follow_observations(self, handle):
        with self.lock:
            self._clear_follow_observations()
            self.follow_view_handle = copy.deepcopy(handle)

    @staticmethod
    def _local_identity(control):
        localization = control.get('localization')
        return None if localization is None else [localization.get(k) for k in ('session_id','generation','frame_id')]

    def _current_follow_observation(self, source, *, max_age_s=3.):
        if not self._environment_observation_current(source) or self.control is None:
            return False
        identity = self._local_identity(self.control)
        mapping = self.control.get('map_binding')
        return (source['clock_domain'] == self.control['clock_domain'] and
                0 <= self.control['stamp_s'] - source['stamp_s'] <= max_age_s and
                (identity is None or identity == source['local_identity']) and
                (mapping is None or mapping == source['map_binding']))

    def offer_follow_frame(self, frame, handle):
        """Keep only the newest raw initial-selection or active-task frame."""
        with self.lock:
            if not self._environment_observation_current(frame.source):
                return
            follow = self.follow or {}
            active = follow.get('status') in ACTIVE_FOLLOW_STATES
            if handle is None:
                if not active and self.follow_view_handle is None:
                    self.follow_candidate_frame = frame
            elif active and handle == follow.get('handle') == self.follow_view_handle:
                self.follow_frame = frame

    def _state_snapshot(self, observation, image, frame, with_image):
        if self.seating is not None and with_image and frame is None and observation is not None and image is not None:
            self.seating.preserve_displayed(observation['input_fingerprint'])
        return dict(status='waiting_for_control' if self.control is None else 'available', control=copy.deepcopy(self.control),
            observation=copy.deepcopy(observation), image_base64=image if with_image else None,
            follow_frame=copy.deepcopy(None if frame is None else frame.source),
            vehicle_context=copy.deepcopy(self.vehicle_context), follow=copy.deepcopy(self.follow),
            seating=None if self.seating is None else self.seating.snapshot(),
            seating_stop_since_s=None if self.seating is None else self.seating.stop_since(),
            local_skills=dict(follow=self.follow_enabled,seating=self.seating is not None,
                              follow_passage=self.follow_passage_enabled,
                              follow_passage_capable=self.follow_passage_capable,
                              restored_follow_ids=self.restored_follow_ids),
            received_age_s=None if self.updated_mono is None else max(0., time.monotonic()-self.updated_mono),
            scope='shadow_recommendation_not_execution', executable=False, execution_feedback=False)

    def snapshot(self, *, with_image=False, with_follow_candidates=False, known_observation=None):
        with self.lock:
            if with_follow_candidates:
                self.follow_candidates_requested_mono=time.monotonic()
            preview = False
            frame = self.follow_frame
            if frame is None and with_follow_candidates:
                frame = self.follow_candidate_frame
                preview = True
            if frame is not None and not self._current_follow_observation(frame.source):
                frame = None
            observation,image = self.observation,self.image
            if frame is None or not with_image:
                if frame is not None and frame.encoded is not None:
                    observation,image = frame.encoded
                if (not with_image and known_observation and observation is not None and
                        observation.get('input_fingerprint') == known_observation):
                    state = self._state_snapshot(None, None, frame, False)
                    state['unchanged_observation'] = known_observation
                    return state
                return self._state_snapshot(observation,image,frame,with_image)
            revision = self.follow_view_revision
        try:
            record,encoded = frame.materialize()
        except (ValueError,KeyError,TypeError,OSError) as error:
            with self.lock:
                state=self._state_snapshot(self.observation,self.image,None,True)
                state['follow_frame_error']=str(error)
                return state
        with self.lock:
            if revision != self.follow_view_revision or not self._current_follow_observation(frame.source):
                return self._state_snapshot(self.observation,self.image,None,True)
            if preview and (not self.follow_candidate_history or self.follow_candidate_history[-1][0] is not record):
                self.follow_candidate_history.append((record,encoded))
            return self._state_snapshot(record,encoded,frame,True)

    def follow_candidates_requested(self):
        with self.lock:
            return (self.follow_candidates_requested_mono is not None and
                    time.monotonic()-self.follow_candidates_requested_mono<=2.)


class GoalObservationEvidence:
    """Track fresh localization-based goal criteria, never hardware acceptance."""
    def __init__(self, *, max_gap_s=None):
        from navigation.control.tracking import load_config
        self.settings = load_config()
        self.max_gap_s = self.settings['observation_max_age_s']
        if max_gap_s is not None:
            self.max_gap_s = min(self.max_gap_s, max_gap_s)
        self.reset()

    def reset(self):
        self.key = self.since = self.last = None

    def update(self, packet, map_binding):
        from perception.environment.context import fingerprint
        request, feedback = packet.get('request'), packet.get('feedback') or {}
        diagnostic = packet.get('recorded_goal_diagnostic') or {}
        stamp = feedback.get('stamp_s')
        identity = feedback.get('local_identity')
        ok = (isinstance(request,dict) and feedback.get('status') == 'valid' and
              feedback.get('source') == 'causal_algorithm_poses_not_chassis_feedback' and
              diagnostic.get('request_binding') == fingerprint(request) and
              diagnostic.get('criteria_met') is True and diagnostic.get('stopped') is True and
              type(stamp) in (int,float) and math.isfinite(stamp) and
              type(packet.get('stamp_s')) in (int,float) and
              0 <= packet['stamp_s']-stamp <= self.settings['feedback_max_age_s'] and
              isinstance(identity,list) and len(identity) == 3 and
              (request.get('mode') != 'mapped' or bool((map_binding or {}).get('valid'))))
        if not ok:
            self.reset()
            return dict(status='unavailable_or_not_met',execution_feedback=False,physical_acceptance=False)
        key = fingerprint(dict(request=request,identity=identity,clock_domain=packet['clock_domain'],map_binding=map_binding))
        if key != self.key or self.last is not None and (stamp < self.last or stamp-self.last > self.max_gap_s):
            self.key,self.since = key,stamp
        self.last = stamp
        held = stamp-self.since
        return dict(status='criteria_held' if held >= self.settings['goal_dwell_s'] else 'holding',
                    held_s=held,feedback_stamp_s=stamp,clock_domain=packet['clock_domain'],
                    local_identity=copy.deepcopy(identity),request_binding=diagnostic['request_binding'],
                    task_id=request.get('task_id'),goal_revision=request.get('goal_revision'),
                    source=feedback['source'],execution_feedback=False,physical_acceptance=False)


def validate(kind,value,*,agent_parking=False):
    from navigation.planning.inputs import goal_request
    if not agent_parking and kind=='goal' and isinstance(value,dict) and 't3_parking' in value:
        raise ValueError('T3 parking requires a rechecked Agent proposal')
    if kind=='goal':return goal_request(value)
    if kind=='cancel':
        if (not isinstance(value,dict) or set(value)!={'task_id','goal_revision'} or not isinstance(value['task_id'],str) or
                type(value['goal_revision']) is not int or value['goal_revision']<0):raise ValueError('Invalid cancellation')
    elif kind=='override':
        if (not isinstance(value,dict) or set(value)!={'manual_override','emergency_stop'} or
                any(type(v) is not bool for v in value.values())):raise ValueError('Override values must be Boolean')
    else:raise ValueError('Only goal, cancel and override are supported')
    return copy.deepcopy(value)


def validate_agent_route(request, *, preview=False):
    if 'route_waypoints' not in request:
        return
    from navigation.planning.inputs import ordered_route_issue

    issue=ordered_route_issue(request)
    if issue:raise ValueError(issue)
    points=request['route_waypoints']
    context=request.get('route_context')
    if (not isinstance(context,dict) or set(context)!={'clock_domain','local_identity','map_binding'} or
            context['clock_domain']!='runtime_live' or not isinstance(context['local_identity'],list) or
            len(context['local_identity'])!=3 or not isinstance(context['map_binding'],dict) or
            context['map_binding'].get('valid') is not True or context['map_binding'].get('map_frame')!=request['frame_id'] or
            request.get('goal_behavior')!='stop'):
        raise ValueError('invalid_route_context_or_endpoint')
    if preview:
        index=request.get('route_index')
        if type(index) is not int or not 0<=index<len(points):
            raise ValueError('invalid_route_index')
    else:
        stamp=request.get('route_after_stamp_s')
        if type(stamp) not in (int,float) or not math.isfinite(stamp) or 'route_index' in request:
            raise ValueError('invalid_route_dispatch_stamp')


class CommandInbox:
    def __init__(self,path,safety,*,session=None,agent_execution=False,follow_enabled=False,follow_backend=None,
                 asset=None,geometry=None,metrics=None,pedestrian_policy=DEFAULT_PEDESTRIAN_POLICY,policy_epoch=0):
        self.policy=dict(mode=pedestrian_policy,epoch=policy_epoch,session=os.urandom(8).hex(),pending=None)
        self.metrics=metrics
        self.agent_state=AgentState()
        self.path=Path(path);self.safety=safety;self.session=session;self.pending=deque();self.lock=threading.Lock();self.done=False
        if agent_execution and (session is None or not session.live or not session.execute):
            raise ValueError('Agent execution requires an explicitly enabled live interactive session')
        self.agent_execution=agent_execution
        self.asset=asset
        self.geometry=geometry
        self.follow_enabled=follow_enabled
        self.follow_backend=follow_backend
        self.prewarm_follow=None
        self.agent_state.follow_enabled=follow_enabled
        self.follow_passage_site=getattr(asset,'follow_passage_site',None)
        self.agent_state.follow_passage_capable=bool(
            agent_execution and follow_enabled and follow_backend=='reid' and
            geometry is not None and not geometry.assumed)
        self.agent_state.follow_passage_enabled = self.agent_state.follow_passage_capable and self.follow_passage_site is not None
        self.agent_owner=None
        self.follow_observer=None
        self.manual_preview_owner=None
        self.direct_goal_owner=None
        self.direct_goal_revisions={}
        self.serial_goal=None
        self.retired_serial_goal_revisions={}
        self.initial_goal=None
        self.serial_link_epoch=0
        self.live_goal_revisions={}
        self.live_follow_calls=set()
        self.operator_rearm_required=False
        self.operator_cancel_arm_revision=None
        self.route_preempted=False
        if self.path.exists():raise FileExistsError(self.path)
        # Linux sockaddr_un limits the address length even before symlink
        # resolution. The CLI resolves this visible link to its private endpoint.
        self.temporary=tempfile.TemporaryDirectory(prefix='social-nav-command-') if len(os.fsencode(self.path))>=104 else None
        self.address=Path(self.temporary.name)/'command.sock' if self.temporary is not None else self.path
        self.socket=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
        try:self.socket.bind(str(self.address));self.address.chmod(0o600)
        except BaseException:
            self.socket.close()
            if self.temporary is not None:self.temporary.cleanup()
            raise
        if self.temporary is not None:self.path.symlink_to(self.address)
        self.socket.listen(2);self.socket.settimeout(.1)
        self.image_requests = queue.Queue(1)
        self.image_worker = threading.Thread(target=self._work_images,name='runtime-agent-images',daemon=True)
        self.image_worker.start()
        self.worker=threading.Thread(target=self._work,name='runtime-commands',daemon=True);self.worker.start()

    def offer(self,kind,value,*,direct_rviz=True):
        value=validate(kind,value,agent_parking=not direct_rviz)
        if kind=='goal':
            value=self._bind_passage_keepouts(value)
            if 't3_parking' in value:
                if getattr(self.session,'execute',False) or self.agent_state.seating is None:
                    raise ValueError('seating_shadow_unavailable')
                self.agent_state.seating.consume_parking(value)
        if kind=='goal' and 'route_waypoints' in value:
            raise ValueError('route_goal_requires_agent_owner')
        with self.lock:
            epoch = self._sync_serial_link_locked()
            if kind == 'goal' and epoch is not None and not epoch % 2:
                raise ValueError('chassis_serial_reconnecting')
            if len(self.pending)>=64:raise RuntimeError('Command inbox is full')
            if self.follow_observer is not None:
                if kind=='goal':
                    raise ValueError('follow_passage_observation_active')
                if kind=='override':
                    self.safety.command(kind,value)
                    if any(value.values()):
                        self._operator_cancel_locked(self.session.status().get('chassis') or {})
                    return value
                self._operator_cancel_locked(self.session.status().get('chassis') or {})
                return value
            if kind in ('goal', 'cancel') and getattr(self.session,'commissioning',None) is not None:
                if self.session.submit_commissioning_intent(kind, value):
                    self.session.note_command(kind,value)
                    self.pending.append((kind,value))
                return value
            direct=(direct_rviz and kind=='goal' and direct_rviz_goal(value) and
                    self.session is not None and self.session.live)
            if (kind == 'goal' and epoch is not None and not direct and
                    value['goal_revision'] <= self.retired_serial_goal_revisions.get(value['task_id'], -1)):
                raise ValueError('retired_serial_goal_revision')
            if direct:
                if self.direct_goal_owner == value:return
                if value['goal_revision']<=self.direct_goal_revisions.get(value['task_id'],-1):
                    raise ValueError('retired_or_superseded_rviz_goal_revision')
            owner=self.direct_goal_owner
            if (direct_rviz and kind=='cancel' and value['task_id'] in self.direct_goal_revisions and
                    (owner is None or owner['task_id']!=value['task_id'] or
                     value['goal_revision']<owner['goal_revision']) and
                    value['goal_revision']<=self.direct_goal_revisions[value['task_id']]):
                return
            if self.agent_owner and self.agent_owner.get('kind')=='follow':
                self.agent_state.clear_follow_observations(stopped_call_id=self.agent_owner['request_id'])
            self.agent_owner=None
            self.route_preempted=True
            if self.session is not None:self.session.note_command(kind,value)
            if kind == 'goal':
                self.initial_goal = None
                self._forward_goal(value, epoch)
                self.direct_goal_owner=value if direct else None
                self.serial_goal=value if epoch is not None and not direct else None
                if direct:self.direct_goal_revisions[value['task_id']]=value['goal_revision']
            else:
                if kind == 'cancel':
                    self._note_goal_cancel_locked(value, owner)
                elif any(value.values()):
                    self.initial_goal = None
                self.safety.command(kind,value)
            self.pending.append((kind,value))
        return value

    def queue_initial_goal(self, request):
        with self.lock:
            # A command can arrive before the control thread starts.
            if not self.route_preempted:
                self.initial_goal = self._bind_passage_keepouts(validate('goal', request))

    def _forward_goal(self, request, epoch, *, packet=None):
        link = {} if epoch is None else dict(serial_link_epoch=epoch)
        if packet is None:
            self.safety.command('goal', request, **link)
        else:
            self.safety.packet(packet, goal=request, **link)

    def _retire_serial_goal_locked(self, revision):
        goal = self.serial_goal
        task_id = goal['task_id']
        self.retired_serial_goal_revisions[task_id] = max(
            revision, self.retired_serial_goal_revisions.get(task_id, -1))
        self.serial_goal = None

    def _note_goal_cancel_locked(self, cancel, direct):
        def matches(goal):
            return (goal is not None and goal['task_id'] == cancel['task_id'] and
                    goal['goal_revision'] <= cancel['goal_revision'])

        if matches(getattr(self, 'initial_goal', None)):
            self.initial_goal = None
        if matches(getattr(self, 'serial_goal', None)):
            self._retire_serial_goal_locked(cancel['goal_revision'])
        task = cancel['task_id']
        if task in self.direct_goal_revisions:
            self.direct_goal_revisions[task] = max(self.direct_goal_revisions[task], cancel['goal_revision'])
            if matches(direct):
                self.direct_goal_owner = None

    def _bind_passage_keepouts(self, request):
        asset=getattr(self,'asset',None)
        if request['mode']!='mapped' or not getattr(asset,'passage_keepout_segments',()):
            return request
        if (request['map_snapshot_id'] != asset.manifest['snapshot_id'] or
                request['frame_id'] != asset.manifest['frame_id']):
            raise ValueError('map_keepout_segment_map_mismatch')
        segments = map_segments(request, asset)
        return dict(request, map_keepout_segments=[segment.tolist() for segment in segments])

    @staticmethod
    def _motion_available(owner,follow):
        return (owner.get('kind')=='follow' and owner.get('live') and not owner.get('held') and
                (follow.get('handle') or {}).get('call_id')==owner['request_id'] and
                follow.get('status') in ('running','searching') and
                (follow.get('passage') or {}).get('phase') not in ('stopping','ready','observing'))

    def _motion_status_locked(self):
        owner=self.agent_owner or {}
        if not owner:return None
        with self.agent_state.lock:
            if not self._motion_available(owner,self.agent_state.follow or {}):return None
            return dict(call_id=owner['request_id'],paused=bool(owner.get('motion_paused')))

    def _search_status_locked(self):
        owner=self.agent_owner or {}
        if (not self.agent_execution or self.follow_backend!='reid' or self.asset is None or
                owner.get('kind')!='follow' or not owner.get('live') or owner.get('held') or
                self.follow_observer is not None):
            return None
        with self.agent_state.lock:
            follow=self.agent_state.follow or {}
            if (follow.get('handle',{}).get('call_id')!=owner['request_id'] or
                    follow.get('status') not in ('running','searching') or 'search_pose' not in follow):
                return None
            return dict(follow['search_pose'],call_id=owner['request_id'])

    def follow_search_pose(self, value):
        from navigation.planning.regions import ramp_stop_conflict
        with self.lock:
            status=self._search_status_locked()
            if not status or value.get('call_id')!=status['call_id'] or 'pose' not in value:
                raise ValueError('当前没有可选搜索点的 OSNet 跟随任务。')
            pose=value['pose']
            if pose is not None:
                pose=validate('goal',pose)
                if (pose['mode']!='mapped' or len(pose['goal'])!=3 or
                        pose['frame_id']!=self.asset.manifest['frame_id'] or
                        pose['map_snapshot_id']!=self.asset.manifest['snapshot_id'] or
                        ramp_stop_conflict(pose['goal'],self.asset.ramp_polygons,self.geometry)):
                    raise ValueError('搜索点必须位于当前地图的非坡道区域。')
                pose=self._bind_passage_keepouts({k:pose[k] for k in ('goal','frame_id','map_snapshot_id','mode')})
            if len(self.pending)>=64:raise RuntimeError('Command inbox is full')
            self.pending.append(('follow_search_pose',dict(call_id=status['call_id'],pose=pose)))
            return dict(accepted=True,execution_feedback=False)

    def operator_cancel(self, value):
        if (value != {} or self.session is None or not self.session.live or not self.session.execute or
                self.session.commissioning is not None):
            raise ValueError('Operator cancel requires an ordinary live execution session')
        with self.lock:
            chassis=self.session.status().get('chassis') or {}
            self._operator_cancel_locked(chassis)
        return dict(accepted=True,execution_feedback=False)

    def _sync_serial_link_locked(self):
        epoch = getattr(self.safety, 'serial_link_epoch', None)
        if type(epoch) is not int:
            return None
        if epoch == getattr(self, 'serial_link_epoch', 0):
            return epoch
        self.serial_link_epoch = epoch
        if epoch > 1:
            self.initial_goal = None
            if (self.agent_owner is not None or self.direct_goal_owner is not None or
                    self.follow_observer is not None or getattr(self, 'serial_goal', None) is not None):
                self._operator_cancel_locked(self.session.status().get('chassis') or {})
        return epoch

    def _operator_cancel_locked(self, chassis):
        owner=self.agent_owner
        target=self.direct_goal_owner
        serial_goal = getattr(self, 'serial_goal', None)
        if serial_goal is not None:
            target = serial_goal
            self._retire_serial_goal_locked(serial_goal['goal_revision'])
        self.initial_goal = None
        follow_call=None
        observing=self.follow_observer
        if observing is not None:
            follow_call=observing['handle']['call_id']
            self.agent_state.clear_follow_observations(stopped_call_id=follow_call)
            target=observing['target']
            self.follow_observer=None
        if owner is not None:
            target=dict(task_id=owner.get('internal_task_id',owner['task_id']),
                        goal_revision=owner.get('internal_revision',owner['goal_revision']))
            if owner.get('kind')=='follow':
                follow_call=owner['request_id']
                self.agent_state.clear_follow_observations(stopped_call_id=follow_call)
        if target is not None:
            target={key:target[key] for key in ('task_id','goal_revision')}
        self.agent_owner=self.direct_goal_owner=None
        self.route_preempted=True
        self.operator_rearm_required=True
        revision=chassis.get('arm_revision')
        if type(revision) is int:
            self.operator_cancel_arm_revision=revision
        self.session.note_command('operator_cancel',{})
        if not self.pending or self.pending[-1][0]!='operator_cancel':
            self.pending.append(('operator_cancel',dict(target=target,follow_call=follow_call)))
        self.safety.command('operator_cancel',{})

    def release_idle_agent_execution(self, value):
        if (not self.agent_execution or self.session.commissioning is not None or not isinstance(value,dict) or
                set(value)!={'arm_revision','map_binding'} or type(value['arm_revision']) is not int):
            raise ValueError('Idle release requires a live Agent execution revision and map association')
        with self.lock:
            state=self.agent_state.snapshot()
            control=state.get('control') or {}
            chassis=self.session.status().get('chassis') or {}
            binding=control.get('map_binding') or {}
            age=state.get('received_age_s')
            if (self.agent_owner is not None or self.direct_goal_owner is not None or
                    self.follow_observer is not None or self.pending or
                    not self._live_chassis_ready(chassis) or value['arm_revision']!=chassis['arm_revision'] or
                    type(age) not in (int,float) or not 0 <= age <= .5 or
                    binding.get('valid') is not True or binding!=value['map_binding'] or
                    not self._idle_goal_stopped(control)):
                raise ValueError('idle_execution_release_unavailable')
            self._operator_cancel_locked(chassis)
        return dict(accepted=True,execution_feedback=False)

    def _live_chassis_ready(self, chassis):
        revision=chassis.get('arm_revision')
        # Cancel consumes one arm revision. Require newer feedback from a later arm.
        return (not self.operator_rearm_required and chassis.get('state')=='armed' and
                chassis.get('status_fresh') and type(revision) is int and
                (self.operator_cancel_arm_revision is None or revision>self.operator_cancel_arm_revision+1))

    def owns_direct_goal(self, request):
        if not direct_rviz_goal(request):return False
        with self.lock:
            return self.direct_goal_owner == request and self.agent_owner is None

    def owned_goal_context(self, request):
        if request is None or request.get('mode') != 'mapped':
            return None
        with self.lock:
            owner = self.agent_owner or {}
            if (not owner.get('held') and all(owner.get(k) == request[k]
                    for k in ('request_id', 'task_id', 'goal_revision'))):
                return owner.get('goal_context')

    def retire_direct_goal(self, request):
        """Order retirement before any replacement admitted by the inbox."""
        with self.lock:
            if request is None or self.direct_goal_owner != request or self.agent_owner is not None:
                return False
            self.safety.command('direct_goal_retire',request)
            self.direct_goal_owner=None
            return True

    def manual_preview(self, value):
        """Lease a display-only reference goal, never submit a safety or chassis command."""
        if self.session is None or not self.session.live or self.session.execute:
            raise ValueError('Manual preview requires a live session without hardware output')
        if (not isinstance(value,dict) or set(value)!={'owner','request'} or
                not isinstance(value['owner'],str) or not 1<=len(value['owner'])<=128):
            raise ValueError('Invalid manual preview envelope')
        owner=value['owner'];request=value['request']
        if request is not None:
            from navigation.planning.inputs import goal_request
            request=goal_request(request,allow_local_approach=True)
            validate_agent_route(request,preview=True)
            if (request.get('mode')!='mapped' or request['request_id'].split(':',1)[0]!=owner):
                raise ValueError('Manual preview must be a bound mapped goal')
            request=self._bind_passage_keepouts(request)
        now=time.monotonic()
        with self.lock:
            if (self.agent_owner or {}).get('manual') and request is not None:
                raise ValueError('Manual follow preview is active')
            old=self.manual_preview_owner
            if old is not None and old['expires_mono']<=now:old=self.manual_preview_owner=None
            if old is not None and old['owner']!=owner:
                raise ValueError('Manual preview owned by another session')
            self.manual_preview_owner=(None if request is None else
                dict(owner=owner,request=copy.deepcopy(request),expires_mono=now+3.))
        return dict(accepted=True,executable=False,execution_feedback=False)

    def manual_preview_snapshot(self):
        if self.session is None or not self.session.live or self.session.execute:return None
        with self.lock:
            return copy.deepcopy(self.manual_preview_snapshot_locked())

    def manual_preview_snapshot_locked(self):
        value=self.manual_preview_owner
        if value is not None and value['expires_mono']<=time.monotonic():
            self.manual_preview_owner=None
        return self.manual_preview_owner

    def follow_preview(self, handle, request):
        request=validate('goal',request)
        with self.lock:
            owner=self.agent_owner
            if (self.session is None or not self.session.live or self.session.execute or
                    not owner or not owner.get('manual') or owner['request_id']!=handle['call_id'] or
                    request['mode']!='mapped' or request['task_id']!=owner['internal_task_id'] or
                    request['request_id']!=owner['request_id'] or request['goal_revision']<owner['internal_revision'] or
                    time.monotonic()-owner['heartbeat_mono']>3.):
                raise ValueError('manual_follow_preview_ownership_lost')
            owner['internal_revision']=request['goal_revision']
            self.manual_preview_owner=dict(owner=handle['call_id'],request=copy.deepcopy(request),
                                           expires_mono=owner['heartbeat_mono']+3.)

    def agent_live(self, kind, value):
        """Admit only owned goal/cancel intents into the ordinary safety path."""
        if not self.agent_execution:
            raise ValueError('Agent execution is not enabled')
        holding=kind in ('hold','replan_hold')
        value=validate('cancel' if holding else kind,value,agent_parking=True)
        if kind=='goal':
            value=self._bind_passage_keepouts(value)
        with self.lock:
            epoch = self._sync_serial_link_locked()
            if len(self.pending)>=64:raise RuntimeError('Command inbox is full')
            state=self.agent_state.snapshot()
            control=state.get('control') or {}
            active=control.get('request')
            if kind=='goal':
                if epoch is not None and not epoch % 2:
                    raise ValueError('chassis_serial_reconnecting')
                if self.follow_observer is not None:
                    raise ValueError('follow_passage_observation_active')
                chassis=self.session.status().get('chassis') or {}
                if not self._live_chassis_ready(chassis):
                    raise ValueError('manual_arming_required')
                if value['goal_revision']<=self.live_goal_revisions.get(value['task_id'],-1):
                    raise ValueError('retired_or_superseded_agent_goal_revision')
                if state.get('received_age_s') is None or state['received_age_s']>.5 or not (control.get('map_binding') or {}).get('valid'):
                    raise ValueError('live_navigation_state_unavailable')
                if 'route_waypoints' in value:
                    from .control import route_context_matches
                    validate_agent_route(value)
                    if (not route_context_matches(value,control.get('agent_mapped_pose')) or
                            not 0<=control['stamp_s']-value['route_after_stamp_s']<=.5):
                        raise ValueError('agent_route_dispatch_context_changed')
                owner=self.agent_owner
                if owner is None:
                    if active is not None or getattr(self, 'serial_goal', None) is not None:
                        raise ValueError('another_goal_is_active')
                else:
                    evidence=control.get('goal_observation') or {}
                    held=owner.get('held') is True and self._held_goal_stopped(control,owner)
                    active_complete=(not owner.get('held') and isinstance(active,dict) and active.get('request_id')==owner['request_id'] and
                        evidence.get('status')=='criteria_held' and evidence.get('task_id')==owner['task_id'] and
                        evidence.get('goal_revision')==owner['goal_revision'])
                    if (chassis.get('arm_revision')!=owner['arm_revision'] or not (held or active_complete) or
                            value['task_id']!=owner['task_id'] or value['goal_revision']<=owner['goal_revision']):
                        raise ValueError('previous_agent_goal_not_completed_or_preempted')
                if value['mode']!='mapped':raise ValueError('Agent execution requires a mapped goal')
                if 't3_parking' in value:
                    if self.agent_state.seating is None:
                        raise ValueError('seating_observations_not_enabled')
                    self.agent_state.seating.consume_parking(value)
                goal_context = self._goal_context(control)
                self.agent_owner=dict(request_id=value['request_id'],task_id=value['task_id'],
                                      goal_revision=value['goal_revision'],arm_revision=chassis.get('arm_revision'),
                                      goal_context=goal_context)
                self.live_goal_revisions[value['task_id']]=value['goal_revision']
            else:
                owner=self.agent_owner
                if (owner is None or value['task_id']!=owner['task_id'] or
                        value['goal_revision']!=owner['goal_revision']):
                    raise ValueError('agent_goal_ownership_lost')
                if holding:
                    chassis=self.session.status().get('chassis') or {}
                    evidence=control.get('goal_observation') or {}
                    if (owner.get('held') or owner.get('kind')=='follow' or not self._live_chassis_ready(chassis) or
                            chassis.get('arm_revision')!=owner['arm_revision'] or
                            state.get('received_age_s') is None or not 0<=state['received_age_s']<=.5 or
                            not (control.get('map_binding') or {}).get('valid') or
                            not isinstance(active,dict) or active.get('request_id')!=owner['request_id']):
                        raise ValueError('agent_goal_not_ready_for_hold')
                    if kind=='hold' and (evidence.get('status')!='criteria_held' or evidence.get('task_id')!=owner['task_id'] or
                            evidence.get('goal_revision')!=owner['goal_revision']):
                        raise ValueError('agent_goal_not_ready_for_hold')
                    if kind=='replan_hold':
                        stamp=control.get('stamp_s')
                        if ('t3_parking' in active or active.get('goal_revision')!=owner['goal_revision'] or
                                active.get('task_id')!=owner['task_id'] or type(stamp) not in (int,float) or not math.isfinite(stamp)):
                            raise ValueError('live_navigation_state_unavailable')
                        owner['replan_stamp_s']=stamp
                    owner['held']=True
                else:self.agent_owner=None
            self.route_preempted=True
            command='cancel' if holding else kind
            self.session.note_command(command,value)
            if kind == 'goal':
                self.initial_goal = None
                self._forward_goal(value, epoch)
            else:
                self.safety.command('goal_hold' if holding else command,value)
            self.pending.append((command,value))
        reply=dict(accepted=True,scope='live_goal_intent',execution_feedback=False)
        reply.update({key:value[key] for key in SEGMENT_FIELDS if key in value})
        return reply

    def agent_live_retarget(self, value):
        """Replace an owned active goal without acquiring or changing its owner."""
        if not self.agent_execution or not isinstance(value,dict) or set(value)!={'previous_revision','goal'}:
            raise ValueError('Invalid Agent retarget request')
        request=self._bind_passage_keepouts(validate('goal',value['goal']))
        previous=value['previous_revision']
        with self.lock:
            epoch = self._sync_serial_link_locked()
            state=self.agent_state.snapshot();control=state.get('control') or {}
            active=control.get('request') or {};owner=self.agent_owner
            chassis=self.session.status().get('chassis') or {}
            if (epoch is not None and not epoch % 2 or
                    len(self.pending)>=64 or not owner or owner.get('kind')=='follow' or owner.get('held') or
                    'route_waypoints' in request or 'route_waypoints' in active or 't3_parking' in active or
                    type(previous) is not int or owner['goal_revision']!=previous or
                    active.get('request_id')!=owner['request_id'] or active.get('goal_revision')!=previous or
                    request['request_id']!=owner['request_id'] or request['task_id']!=owner['task_id'] or
                    request['goal_revision']!=previous+1 or request['mode']!='mapped' or
                    any(request.get(k)!=active.get(k) for k in ('frame_id','target_reference','map_snapshot_id',
                        'goal_behavior','map_keepout_circle',*SEGMENT_FIELDS)) or
                    chassis.get('state')!='armed' or not chassis.get('status_fresh') or
                    chassis.get('arm_revision')!=owner['arm_revision'] or
                    state.get('received_age_s') is None or state['received_age_s']>.5 or
                    not (control.get('map_binding') or {}).get('valid')):
                raise ValueError('agent_retarget_ownership_or_state_invalid')
            owner['goal_revision']=request['goal_revision']
            self.live_goal_revisions[request['task_id']]=request['goal_revision']
            self.route_preempted=True
            self.session.note_command('goal',request)
            self._forward_goal(request, epoch)
            self.pending.append(('goal',request))
        return dict(accepted=True,scope='live_goal_intent',execution_feedback=False)

    def agent_live_cancel_owned(self, value):
        if not self.agent_execution or not isinstance(value,dict) or set(value)!={'task_id','call_id'}:
            raise ValueError('Invalid owned cancellation')
        with self.lock:
            owner=self.agent_owner
            if (not owner or owner.get('kind')=='follow' or owner['task_id']!=value['task_id'] or
                    owner['request_id']!=value['call_id'] or len(self.pending)>=64):
                raise ValueError('agent_goal_ownership_lost')
            cancel=dict(task_id=owner['task_id'],goal_revision=owner['goal_revision'])
            self.agent_owner=None;self.route_preempted=True
            self.session.note_command('cancel',cancel);self.safety.command('cancel',cancel)
            self.pending.append(('cancel',cancel))
        return dict(accepted=True,scope='live_goal_intent',execution_feedback=False)

    def _follow_reference_crop(self, ref):
        from decision.agent.tools.observations import Observation
        from decision.vlm.t2.target import reference as build_reference

        candidate=self.agent_state.follow_candidate(ref.get('observation_id'),ref.get('candidate_binding'))
        if candidate is None:raise ValueError('follow_agent_observation_unavailable')
        record,encoded=candidate
        observation=Observation(record,base64.b64decode(encoded,validate=True))
        checked,_,crop=build_reference(observation,ref.get('candidate_id'),ref['description'],
            task_id=ref['task_id'],revision=ref['task_revision'],goal_id=ref['goal_id'])
        if checked!=ref:raise ValueError('follow_agent_reference_mismatch')
        return record,crop

    def agent_follow_reference_save(self, value):
        if not self.follow_enabled:raise ValueError('follow_candidates_not_enabled')
        if not isinstance(value,dict) or set(value)!={'reference'}:raise ValueError('Invalid follow reference save')
        ref=value['reference']
        if (not isinstance(ref,dict) or any(not isinstance(ref.get(k),str) or not 1<=len(ref[k])<=128
                for k in ('task_id','goal_id','reference_id')) or type(ref.get('task_revision')) is not int or
                ref['task_revision']<0 or not isinstance(ref.get('description'),str) or
                not 1<=len(ref['description'].strip())<=2048):
            raise ValueError('follow_agent_reference_invalid')
        reusable=self.follow_backend=='reid'
        if reusable:
            from decision.osnet.reid import ReidPolicy
            record,crop=self._follow_reference_crop(ref)
            box=ref['box'];policy=ReidPolicy()
            if (math.ceil(box[2])-math.floor(box[0]) < policy.min_box_width_px or
                    math.ceil(box[3])-math.floor(box[1]) < policy.min_box_height_px or len(crop)>1_500_000):
                raise ValueError('follow_agent_reference_crop_unusable')
            self.agent_state.confirm_follow_reference(record,ref,crop)
        return dict(accepted=True,reference_id=ref['reference_id'],reusable=reusable,
                    executable=False,execution_feedback=False)

    def agent_follow(self, kind, value, *, live, manual=False):
        """Reserve or stop one follow owner; ACK never means the robot moved."""
        if not self.follow_enabled:raise ValueError('follow_candidates_not_enabled')
        if manual and (live or self.session is None or not self.session.live or self.session.execute):
            raise ValueError('Manual following requires live observation without hardware output')
        if live and not self.agent_execution:raise ValueError('Agent execution is not enabled')
        if not live and self.session is not None and self.session.execute:
            raise ValueError('Agent shadow commands are disabled when hardware execution is enabled')
        if not isinstance(value,dict):raise ValueError('Invalid follow intent')
        with self.lock:
            if len(self.pending)>=64:raise RuntimeError('Command inbox is full')
            state=self.agent_state.snapshot();control=state.get('control') or {}
            if kind=='start':
                if set(value)!={'handle','intent'}:raise ValueError('Invalid follow start')
                handle,intent=value['handle'],value['intent']
                if (not isinstance(handle,dict) or not isinstance(intent,dict) or
                        not {'target_description','reference'}<=set(intent) or
                        set(intent)-{'target_description','reference','use_saved_reference','follow_passage'} or
                        'use_saved_reference' in intent and intent['use_saved_reference'] is not True or
                        not isinstance(intent['target_description'],str) or
                        not 1<=len(intent['target_description'].strip())<=2048 or
                        any(not isinstance(handle.get(k),str) or not handle[k] or len(handle[k])>128 for k in ('task_id','goal_id','call_id')) or
                        any(type(handle.get(k)) is not int or handle[k]<0 for k in ('plan_revision','goal_revision'))):
                    raise ValueError('follow_handle_or_intent_invalid')
                if self.follow_observer is not None:
                    raise ValueError('follow_passage_observation_active')
                if 'follow_passage' in intent:
                    passage=intent['follow_passage']
                    if (not live or not self.agent_state.follow_passage_enabled or not isinstance(passage,dict) or
                            set(passage)-{'target_id','exit_side'} or
                            passage.get('target_id')!=self.follow_passage_site.target_id or
                            'exit_side' in passage and passage['exit_side'] not in self.follow_passage_site.exit_sides):
                        raise ValueError('follow_passage_unavailable_or_invalid')
                    if handle['call_id'] in self.live_follow_calls:
                        raise ValueError('retired_or_superseded_follow_call')
                if live and handle['goal_revision']<=self.live_goal_revisions.get(handle['task_id'],-1):
                    raise ValueError('retired_or_superseded_agent_goal_revision')
                ref=intent['reference']
                use_saved=intent.get('use_saved_reference',False)
                if (not isinstance(ref,dict) or ref.get('task_id')!=handle['task_id'] or
                        ref.get('task_revision')!=handle['plan_revision'] or not use_saved and ref.get('goal_id')!=handle['goal_id'] or
                        ref.get('description')!=intent['target_description'].strip()):
                    raise ValueError('follow_agent_reference_invalid')
                if use_saved:
                    if self.follow_backend!='reid':raise ValueError('follow_agent_saved_reference_requires_reid')
                    if not isinstance(ref.get('reference_id'),str):raise ValueError('follow_agent_reference_invalid')
                    crop=self.agent_state.saved_follow_crop(ref)
                    if (ref['clock_domain']!=control.get('clock_domain') or
                            ref['stamp_s']>control.get('stamp_s',-1)):
                        raise ValueError('follow_agent_saved_reference_not_causal')
                    identity=AgentState._local_identity(control)
                    if (state.get('control') is None or control.get('environment_fault') is not None or
                            identity is None or any(part is None for part in identity) or
                            control['localization'].get('health')!=0):
                        raise ValueError('follow_agent_current_localization_unavailable')
                else:
                    record,crop=self._follow_reference_crop(ref)
                    if (record.get('clock_domain')!=control.get('clock_domain') or
                            record.get('map_binding')!=control.get('map_binding') or
                            type(record.get('stamp_s')) not in (int,float) or record['stamp_s']>control.get('stamp_s',-1)):
                        raise ValueError('follow_agent_observation_context_changed')
                chassis={} if not live else self.session.status().get('chassis') or {}
                if live and not self._live_chassis_ready(chassis):
                    raise ValueError('manual_arming_required')
                if (state.get('received_age_s') is None or state['received_age_s']>.5 or
                        live and not (control.get('map_binding') or {}).get('valid')):
                    raise ValueError('live_navigation_state_unavailable')
                owner=self.agent_owner
                if owner is None:
                    if control.get('request') is not None or getattr(self, 'serial_goal', None) is not None:
                        raise ValueError('another_goal_is_active')
                elif (not live or not owner.get('held') or not self._held_goal_stopped(control,owner) or
                      owner['task_id']!=handle['task_id'] or owner['goal_revision']>=handle['goal_revision'] or
                      owner.get('arm_revision')!=chassis.get('arm_revision')):
                    raise ValueError('previous_agent_goal_not_completed_or_preempted')
                if manual and self.manual_preview_snapshot_locked() is not None:
                    raise ValueError('Manual preview owned by another session')
                self.agent_state.reserve_follow_observations(handle)
                self.agent_owner=dict(kind='follow',manual=manual,request_id=handle['call_id'],task_id=handle['task_id'],
                    goal_revision=handle['goal_revision'],internal_task_id='follow:'+handle['call_id'],internal_revision=0,
                    arm_revision=chassis.get('arm_revision'),live=live,heartbeat_mono=time.monotonic())
                if live:
                    self.initial_goal = None
                    self.live_goal_revisions[handle['task_id']]=handle['goal_revision']
                    self.live_follow_calls.add(handle['call_id'])
                pending=dict(copy.deepcopy(value),reference_crop=crop)
                if live:pending['goal_context']=self._goal_context(control)
                if use_saved:
                    pending['reid_activation_scope']=(control['clock_domain'],tuple(identity))
                if manual:pending['manual']=True
                self.pending.append(('follow_start',pending))
            elif kind=='motion' and live:
                owner=self.agent_owner or {}
                follow=state.get('follow') or {}
                chassis=self.session.status().get('chassis') or {}
                if (set(value)!={'call_id','paused'} or type(value['paused']) is not bool or
                        not self._motion_available(owner,follow) or owner['request_id']!=value['call_id'] or
                        time.monotonic()-owner['heartbeat_mono']>3. or not self._live_chassis_ready(chassis) or
                        chassis.get('arm_revision')!=owner['arm_revision'] or
                        bool(owner.get('motion_paused'))==value['paused']):
                    raise ValueError('follow_motion_unavailable')
                if not value['paused'] and (not follow.get('motion_paused') or
                        state.get('received_age_s') is None or state['received_age_s']>.5 or
                        not (control.get('map_binding') or {}).get('valid') or not self._idle_goal_stopped(control)):
                    raise ValueError('请等待定位有效且轮椅停稳后再继续跟随')
                owner['motion_paused']=value['paused']
                if value['paused'] and owner['internal_revision']>0:
                    self.safety.command('goal_hold',dict(task_id=owner['internal_task_id'],
                                                        goal_revision=owner['internal_revision']))
            elif kind=='takeover' and live:
                self._follow_takeover_locked(value,state,control)
            elif kind=='resume' and live:
                self._follow_resume_locked(value,state,control)
            elif kind in ('finish','cancel','lost'):
                if (set(value)!=({'call_id','reason'} if kind=='lost' else {'call_id'}) or
                        not isinstance(value['call_id'],str) or kind=='lost' and
                        (not isinstance(value['reason'],str) or not value['reason'] or len(value['reason'])>128)):
                    raise ValueError('Invalid follow stop')
                observer=self.follow_observer
                if (kind=='cancel' and live and observer is not None and not observer.get('resumed') and
                        observer['handle']['call_id']==value['call_id']):
                    self.follow_observer=None
                    self.agent_state.clear_follow_observations(stopped_call_id=value['call_id'])
                    self.pending.append(('follow_stop',dict(call_id=value['call_id'],target=observer['target'],
                        reason=kind,lost=False,retained=False)))
                    return dict(accepted=True,scope='follow_intent',executable=False,execution_feedback=False)
                owner=self.agent_owner
                if (owner is None or owner.get('kind')!='follow' or owner['request_id']!=value['call_id'] or
                        owner.get('manual',False)!=manual or owner['live']!=live or
                        kind in ('finish','lost') and owner.get('held')):
                    raise ValueError('agent_goal_ownership_lost')
                chassis={} if not live else self.session.status().get('chassis') or {}
                hold=bool(kind in ('finish','lost') and live and chassis.get('state')=='armed' and
                    chassis.get('status_fresh') and chassis.get('arm_revision')==owner['arm_revision'] and
                    time.monotonic()-owner['heartbeat_mono']<=3.)
                target=self._follow_stop_locked(owner,hold=hold)
                self.pending.append(('follow_stop',dict(call_id=value['call_id'],target=target,
                    reason=value['reason'] if kind=='lost' else kind,lost=kind=='lost',retained=hold)))
            else:raise ValueError('Unknown follow intent')
            self.route_preempted=True
        return dict(accepted=True,scope='follow_intent',executable=False,execution_feedback=False)

    @staticmethod
    def _goal_context(control):
        mapped = control.get('agent_mapped_pose') or {}
        binding = mapped.get('map_binding') or {}
        goal_context = None
        if (binding.get('valid') is True and binding == control.get('map_binding') and
                all(binding.get(k) is not None for k in ('map_id', 'map_frame', 'map_revision', 'association_session'))
                and type(binding.get('association_generation')) is int):
            goal_context = {k: copy.deepcopy(mapped[k]) for k in ('clock_domain', 'local_identity', 'map_binding')}
        return goal_context

    @staticmethod
    def _passage_context(control):
        return (control.get('clock_domain'),AgentState._local_identity(control),control.get('map_binding'),
                control.get('environment_epoch'))

    def passage_stopped(self,state,control):
        mapped=control.get('agent_mapped_pose') or {}
        feedback=control.get('idle_feedback') or {}
        age=state.get('received_age_s')
        return (type(age) in (int,float) and 0<=age<=.5 and not control.get('environment_fault') and
                (control.get('map_binding') or {}).get('valid') is True and self._idle_goal_stopped(control) and
                mapped.get('source')=='current_localization_and_scene_association' and
                mapped.get('map_binding')==control['map_binding'] and mapped.get('clock_domain')==control['clock_domain'] and
                mapped.get('local_identity')==AgentState._local_identity(control) and
                mapped.get('stamp_s')==control['localization']['stamp_s']==feedback['stamp_s'] and
                'stationary_evidence' in feedback)

    def _follow_takeover_locked(self,value,state,control):
        from decision.agent.passage_site import passage_waiting_area, passage_waiting_pose

        owner=self.agent_owner
        follow=state.get('follow') or {}
        handle=follow.get('handle') or {}
        passage=follow.get('passage') or {}
        chassis=self.session.status().get('chassis') or {}
        # The Agent and control loop may observe the same joystick edge in either order.
        observer=self.follow_observer
        if (self._follow_observer_active(observer,time.monotonic()) and observer.get('joystick') and
                value==dict(call_id=observer['handle']['call_id'])):
            return
        joystick=(chassis.get('state')=='disarmed' and chassis.get('status_fresh') is True and
                  chassis.get('reason')=='joystick_takeover')
        if (set(value)!={'call_id'} or owner is None or owner.get('kind')!='follow' or owner.get('held') or
                owner['request_id']!=value['call_id'] or handle.get('call_id')!=value['call_id'] or
                time.monotonic()-owner['heartbeat_mono']>3. or
                not (joystick or self._live_chassis_ready(chassis)) or chassis.get('arm_revision')!=owner['arm_revision']):
            raise ValueError('follow_passage_takeover_unavailable')
        mapped=control.get('agent_mapped_pose') or {}
        if joystick:
            if (not self.agent_state.follow_passage_enabled or passage.get('phase') not in ('approach','stopping','ready')
                    or passage.get('target_id')!=self.follow_passage_site.target_id
                    or follow.get('status')!='running' or control.get('environment_fault')
                    or state.get('received_age_s') is None or not 0 <= state['received_age_s'] <= .5
                    or mapped.get('source')!='current_localization_and_scene_association'
                    or mapped.get('local_identity')!=AgentState._local_identity(control)
                    or mapped.get('clock_domain')!=control.get('clock_domain')
                    or not (mapped.get('map_binding') or {}).get('valid')
                    or mapped['map_binding']!=control.get('map_binding')
                    or not 0<=control['stamp_s']-mapped['stamp_s']<=.5):
                raise ValueError('follow_passage_takeover_unavailable')
        elif passage.get('phase')!='ready' or not self.passage_stopped(state,control):
            raise ValueError('follow_passage_takeover_observation_pending')
        if not 0<=control['stamp_s']-passage['stamp_s']<=.5:
            raise ValueError('follow_passage_takeover_observation_pending')
        pose=control['agent_mapped_pose']['pose']
        area=passage_waiting_area(self.follow_passage_site,pose,passage['exit_side'])
        if not passage_waiting_pose(self.follow_passage_site,area,pose,self.geometry,minimum_clearance_m=.20):
            raise ValueError('follow_passage_entry_pose_unavailable')
        exit_side=next(side for side in self.follow_passage_site.exit_sides if side!=area['current_side'])
        target=dict(task_id=owner['internal_task_id'],goal_revision=owner['internal_revision'])
        self.agent_owner=None
        self.operator_rearm_required=True
        self.operator_cancel_arm_revision=chassis['arm_revision']
        self.safety.command('operator_cancel',{})
        self.session.note_command('operator_cancel',{})
        self.follow_observer=dict(handle=copy.deepcopy(handle),target=target,context=self._passage_context(control),
            entry_pose=copy.deepcopy(pose),exit_side=exit_side,heartbeat_mono=time.monotonic(),joystick=joystick,
            release_stamp_s=mapped['stamp_s'],release_arm_revision=chassis['arm_revision'])
        self.pending.append(('follow_takeover',copy.deepcopy(self.follow_observer)))

    def _follow_resume_locked(self,value,state,control):
        from decision.agent.passage_site import passage_exit_reached

        observer=self.follow_observer
        handle=value.get('handle')
        follow=state.get('follow') or {}
        passage=follow.get('passage') or {}
        chassis=self.session.status().get('chassis') or {}
        if (set(value)!={'call_id','handle'} or not self._follow_observer_active(observer,time.monotonic()) or
                self.agent_owner is not None or
                self.direct_goal_owner is not None or not isinstance(handle,dict) or
                value['call_id']!=observer['handle']['call_id'] or
                follow.get('handle')!=observer['handle'] or passage.get('phase')!='observing'):
            raise ValueError('follow_passage_observation_ownership_lost')
        previous=observer['handle']
        if (any(handle.get(key)!=previous.get(key) for key in ('task_id','goal_id','plan_revision','task_goal_binding')) or
                type(handle.get('plan_revision')) is not int or
                not isinstance(handle.get('call_id'),str) or not 1<=len(handle['call_id'])<=128 or
                handle['call_id'] in self.live_follow_calls or type(handle.get('goal_revision')) is not int or
                handle['goal_revision']<=self.live_goal_revisions.get(previous['task_id'],-1)):
            raise ValueError('follow_passage_resume_needs_new_handle')
        if (not self._live_chassis_ready(chassis) or chassis['arm_revision']<=observer['release_arm_revision']+1 or
                observer['context']!=self._passage_context(control)):
            raise ValueError('follow_passage_context_or_new_arm_unavailable')
        exit_stop=passage.get('exit_stop_stamp_s')
        if (not self.passage_stopped(state,control) or type(exit_stop) not in (int,float) or
                passage.get('exit_stop_revision')!=chassis['arm_revision']-1 or
                not observer['release_stamp_s']<exit_stop<control['idle_feedback']['stamp_s']):
            raise ValueError('follow_passage_resume_observation_pending')
        if not passage_exit_reached(self.follow_passage_site,observer['entry_pose'],
                                    control['agent_mapped_pose']['pose'],self.geometry,
                                    exit_side=observer['exit_side']):
            raise ValueError('follow_passage_exit_pose_unavailable')
        observer['resumed']=True
        self.agent_state.reserve_follow_observations(handle)
        self.agent_owner=dict(kind='follow',request_id=handle['call_id'],task_id=handle['task_id'],
            goal_revision=handle['goal_revision'],internal_task_id='follow:'+handle['call_id'],internal_revision=0,
            arm_revision=chassis['arm_revision'],live=True,heartbeat_mono=time.monotonic())
        self.live_goal_revisions[handle['task_id']]=handle['goal_revision']
        self.live_follow_calls.add(handle['call_id'])
        self.pending.append(('follow_resume',dict(handle=copy.deepcopy(handle),observer=copy.deepcopy(observer),
                                                  goal_context=self._goal_context(control))))

    @staticmethod
    def _follow_observer_active(observer, now):
        return (observer is not None and not observer.get('resumed') and
                now-observer['heartbeat_mono']<=3.)

    def follow_observer_state(self,handle):
        """Tell control whether to observe or wait for its queued resume command."""
        with self.lock:
            observer=self.follow_observer
            if observer is None or observer['handle']!=handle:
                return None
            if observer.get('resumed'):
                return 'resuming'
            return 'observing' if self._follow_observer_active(observer,time.monotonic()) else None

    def retire_follow_observer(self,handle):
        with self.lock:
            if self.follow_observer is not None and self.follow_observer['handle']==handle:
                self.follow_observer=None
                self.agent_state.clear_follow_observations(stopped_call_id=handle['call_id'])

    def _follow_stop_locked(self, owner, *, hold):
        self.agent_state.clear_follow_observations(stopped_call_id=owner['request_id'])
        target=dict(task_id=owner['internal_task_id'],goal_revision=owner['internal_revision'])
        if owner.get('manual'):
            self.manual_preview_owner=None
        else:
            self.safety.command('goal_hold' if hold else 'cancel',target)
        if hold:owner['held']=True
        else:self.agent_owner=None
        return target

    def follow_goal(self, handle, request, *, packet=None):
        # Control and safety compare this exact issued request. Both have the
        # map's fixed passage segments, including when the goal is in odom.
        request=validate('goal',request)
        with self.lock:
            epoch = self._sync_serial_link_locked()
            if epoch is not None and not epoch % 2:return False
            owner=self.agent_owner
            if (owner is None or owner.get('manual') or owner.get('kind')!='follow' or owner.get('held') or
                    owner.get('motion_paused') or owner['request_id']!=handle['call_id'] or request['task_id']!=owner['internal_task_id'] or
                    request['request_id']!=owner['request_id'] or request['goal_revision']<owner['internal_revision'] or
                    time.monotonic()-owner['heartbeat_mono']>3.):
                return False
            if owner['live']:
                chassis=self.session.status().get('chassis') or {}
                if (chassis.get('state')!='armed' or not chassis.get('status_fresh') or
                        chassis.get('arm_revision')!=owner['arm_revision']):return False
            self._forward_goal(request, epoch, packet=packet)
            owner['internal_revision']=request['goal_revision']
            return True

    def follow_motion_paused(self,handle):
        with self.lock:
            owner=self.agent_owner or {}
            return owner.get('request_id')==handle['call_id'] and bool(owner.get('motion_paused'))

    def follow_owner_valid(self, handle):
        """Check ownership even when a follow task is waiting without a goal."""
        with self.lock:
            owner=self.agent_owner
            if (owner is None or owner.get('kind')!='follow' or owner.get('held') or
                    owner['request_id']!=handle.get('call_id') or
                    time.monotonic()-owner['heartbeat_mono']>3.):
                return False
            if owner['live']:
                chassis=self.session.status().get('chassis') or {}
                return (chassis.get('state')=='armed' and chassis.get('status_fresh') and
                        chassis.get('arm_revision')==owner['arm_revision'])
            return True

    def pause_follow(self, handle):
        """Stop this owner's current goal while keeping the task and arm state."""
        with self.lock:
            owner=self.agent_owner
            if (owner is None or owner.get('kind')!='follow' or owner.get('held') or
                    owner['request_id']!=handle.get('call_id') or
                    time.monotonic()-owner['heartbeat_mono']>3.):
                raise ValueError('follow_owner_or_heartbeat_lost')
            target=dict(task_id=owner['internal_task_id'],goal_revision=owner['internal_revision'])
            if owner.get('manual'):
                self.manual_preview_owner=None
            elif owner['internal_revision']>0 and not owner.get('motion_paused'):
                self.safety.command('goal_hold' if owner['live'] else 'cancel',target)
            return target

    def follow_failed(self, handle, *, recoverable=False):
        with self.lock:
            owner=self.agent_owner
            if owner is None or owner.get('kind')!='follow' or owner['request_id']!=handle['call_id'] or owner.get('held'):
                return None
            chassis={} if not owner['live'] else self.session.status().get('chassis') or {}
            hold=bool(recoverable and owner['live'] and chassis.get('state')=='armed' and chassis.get('status_fresh') and
                chassis.get('arm_revision')==owner['arm_revision'] and time.monotonic()-owner['heartbeat_mono']<=3.)
            joystick = (owner['live'] and chassis.get('state')=='disarmed' and chassis.get('status_fresh') is True
                        and chassis.get('reason')=='joystick_takeover' and chassis.get('arm_revision')==owner['arm_revision']
                        and time.monotonic()-owner['heartbeat_mono']<=3.)
            return dict(target=self._follow_stop_locked(owner,hold=hold),retained=hold,joystick=joystick)

    @staticmethod
    def _held_goal_stopped(control,owner):
        cancelled=control.get('cancelled_request') or {}
        return (cancelled.get('task_id')==owner.get('internal_task_id',owner['task_id']) and
                cancelled.get('goal_revision')==owner.get('internal_revision',owner['goal_revision']) and
                CommandInbox._idle_goal_stopped(control) and
                control['idle_feedback']['stamp_s']>owner.get('replan_stamp_s',-math.inf))

    @staticmethod
    def _idle_goal_stopped(control):
        from navigation.control.tracking import load_config
        from numbers import Real
        feedback=control.get('idle_feedback') or {}
        velocity=feedback.get('velocity')
        stamp=feedback.get('stamp_s');now=control.get('stamp_s')
        settings=load_config()
        return (control.get('request') is None and (control.get('localization') or {}).get('health')==0 and
            feedback.get('local_identity')==[(control.get('localization') or {}).get(k)
                                            for k in ('session_id','generation','frame_id')] and
            feedback.get('status')=='valid' and feedback.get('source')=='causal_algorithm_poses_not_chassis_feedback' and
            isinstance(stamp,Real) and isinstance(now,Real) and math.isfinite(stamp) and math.isfinite(now) and
            0<=now-stamp<=settings['feedback_max_age_s'] and isinstance(velocity,list) and len(velocity)==2 and
            all(isinstance(v,Real) and math.isfinite(v) for v in velocity) and
            abs(velocity[0])<=settings['stopped_linear_mps'] and abs(velocity[1])<=settings['stopped_angular_rps'])

    def route_command(self,kind,value):
        """A manual intent permanently preempts the optional recorded route."""
        value=validate(kind,value)
        with self.lock:
            if self.route_preempted or self._sync_serial_link_locked() is not None:return False
            self.safety.command(kind,value)
            return True

    def bag_shadow_goal(self, previous, request):
        """Keep a route revision behind any newer manual claim on the command inbox."""
        with self.lock:
            selected = self.session.bag_shadow.status()
            if request is not None and (not selected['enabled'] or selected['request_id'] != request['request_id']):
                request = None
            if request is not None and request != previous:
                self.safety.command('goal',validate('goal',request))
            elif request is None and previous is not None:
                self.safety.command('cancel',{k:previous[k] for k in ('task_id','goal_revision')})
            return request

    def request_policy(self, value):
        with self.lock:
            if (not isinstance(value,dict) or set(value)!={'mode','session','epoch'}
                    or value['mode'] not in PEDESTRIAN_POLICIES
                    or value['session']!=self.policy['session'] or type(value['epoch']) is not int
                    or value['epoch']!=self.policy['epoch']):
                raise ValueError('避让模式请求与当前会话或版本不符')
            mode=value['mode']
            if self.policy['pending'] not in (None,mode):
                raise ValueError('请等待前一次避让模式切换完成')
            if mode!=self.policy['mode'] and not self.policy['pending']:
                if len(self.pending)>=64:raise RuntimeError('Command inbox is full')
                self.policy['pending']=mode
                self.pending.append(('pedestrian_policy',mode))
            return dict(accepted=True,pedestrian_policy=dict(self.policy))

    def drain(self):
        with self.lock:
            epoch = self._sync_serial_link_locked()
            initial = getattr(self, 'initial_goal', None)
            if epoch == 1 and initial is not None:
                self.session.note_command('goal', initial)
                self._forward_goal(initial, epoch)
                self.serial_goal = initial
                self.initial_goal = None
                self.pending.append(('goal', initial))
            items = list(self.pending)
            self.pending.clear()
            return items

    def _send_agent_state(self, connection, *, live, with_image, with_follow_candidates, known_observation=None):
        with trace_slow(self.metrics, 'agent_snapshot'):
            state = self.agent_state.snapshot(with_image=with_image,with_follow_candidates=with_follow_candidates,
                                              known_observation=known_observation)
            if live:
                with self.lock:
                    state['agent_owner'] = copy.deepcopy(self.agent_owner)
                    state['operator_cancel_arm_revision'] = self.operator_cancel_arm_revision
                    observer=self.follow_observer
                    state['follow_passage_observer'] = (observer['handle']['call_id']
                        if self._follow_observer_active(observer,time.monotonic()) else None)
                    if state['follow_passage_observer'] and observer.get('joystick'):
                        state['joystick_passage_entry']=dict(pose=observer['entry_pose'],exit_side=observer['exit_side'])
                read = getattr(self.session, 'chassis_status', None)
                chassis = read() if read is not None else self.session.status().get('chassis')
                state.update(scope='live_observation',chassis=chassis)
        with trace_slow(self.metrics, 'agent_encode_send'):
            connection.send(state)

    def _work_images(self):
        while True:
            item = self.image_requests.get()
            if item is None:
                return
            connection,kind,value = item
            try:
                if kind=='agent_follow_reference_save':
                    connection.send(self.agent_follow_reference_save(value))
                elif kind in ('agent_seating_recheck','agent_seating_reselect'):
                    connection.send(self.agent_state.seating.recheck(value,footprint_rejected=kind=='agent_seating_reselect'))
                else:
                    self._send_agent_state(connection,live=kind=='agent_live_state',with_image=True,
                                           with_follow_candidates=value)
            except Exception as error:
                try:connection.send(dict(accepted=False,error=str(error),executable=False))
                except OSError:pass
            finally:
                connection.close()

    def _work(self):
        while not self.done:
            try:peer,_=self.socket.accept()
            except socket.timeout:continue
            except OSError:return
            connection=Connection(peer);peer.settimeout(.5)
            deferred = False
            try:
                request=connection.recv()
                if set(request)!={'kind','value'}:raise ValueError('Use kind and value')
                if request['kind'] in SESSION_COMMANDS:
                    if self.session is None:raise ValueError('Interactive session is not enabled')
                    if request['kind']=='seating_point':
                        worker=self.agent_state.seating
                        if worker is None:raise ValueError('未开启 T3')
                        value=dict(request['value'])
                        if value.get('action') in ('observe','park'):
                            from navigation.planning.regions import ramp_stop_conflict
                            pose=validate('goal',value['pose'])
                            if (pose['mode']!='mapped' or len(pose['goal'])!=3 or self.asset is None or
                                    pose['frame_id']!=self.asset.manifest['frame_id'] or
                                    pose['map_snapshot_id']!=self.asset.manifest['snapshot_id'] or
                                    ramp_stop_conflict(pose['goal'],self.asset.ramp_polygons,self.geometry)):
                                raise ValueError('请在当前地图非坡道区域选择 T3 位姿')
                            value['pose']=pose['goal']
                        reply=worker.set_point(value)
                    elif request['kind']=='follow_search_pose':
                        reply=self.follow_search_pose(request['value'])
                    elif request['kind']=='follow_motion':
                        reply=self.agent_follow('motion',request['value'],live=True)
                    elif request['kind']=='operator_cancel':
                        reply=self.operator_cancel(request['value'])
                    elif request['kind']=='arm':
                        with self.lock:
                            epoch = self._sync_serial_link_locked()
                            link = {} if epoch is None else dict(serial_link_epoch=epoch)
                            reply=self.session.handle('arm',request['value'],**link)
                            if reply.get('accepted') and not reply.get('unchanged') and request['value']['enabled']:
                                self.operator_rearm_required=False
                    elif request['kind']=='pedestrian_policy':
                        reply=self.request_policy(request['value'])
                    elif request['kind']=='shadow_navigation':
                        with self.lock:
                            value=request['value']
                            if isinstance(value,dict) and value.get('enabled') is True:
                                if len(self.pending)>=64:raise RuntimeError('Command inbox is full')
                                if (self.agent_owner is not None or self.follow_observer is not None or
                                        self.manual_preview_snapshot_locked() is not None):
                                    raise ValueError('Release the current Agent goal before enabling recorded-route planning')
                            reply=self.session.handle(request['kind'],request['value'])
                            if reply['enabled'] and reply['changed']:self.pending.append(('shadow_activate',None))
                    elif request['kind']=='commissioning_prepare':
                        with self.lock:
                            if len(self.pending)>=64:raise RuntimeError('Command inbox is full')
                            plan=self.session.prepare_commissioning(request['value'])
                            if plan is not None:
                                self.pending.append(('commissioning_prepare',plan))
                        reply=dict(accepted=True, execution_feedback=False)
                    else:
                        reply=self.session.handle(request['kind'],request['value'])
                        if request['kind']=='session_status':
                            with self.lock:
                                reply=dict(reply,pedestrian_policy=dict(self.policy))
                        if request['kind']=='session_status' and self.agent_execution:
                            with self.lock:
                                reply=dict(reply,follow_search=self._search_status_locked(),
                                           follow_motion=self._motion_status_locked())
                        if request['kind']=='session_status' and self.agent_state.seating is not None:
                            reply=dict(reply,seating_operator=self.agent_state.seating.panel())
                    connection.send(reply);continue
                if request['kind'] in ('agent_state','agent_live_state'):
                    live = request['kind']=='agent_live_state'
                    if live and not self.agent_execution:
                        raise ValueError('Agent execution is not enabled')
                    value=request['value']
                    if (not isinstance(value,dict) or not {'with_image'}<=set(value) or
                            set(value)-{'with_image','follow_call_id','with_follow_candidates','warm_follow','known_observation'} or
                            'known_observation' in value and (not isinstance(value['known_observation'], str) or
                                                              not 0 < len(value['known_observation']) <= 128) or
                            type(value.get('warm_follow',False)) is not bool or
                            type(value['with_image']) is not bool or
                            'with_follow_candidates' in value and type(value['with_follow_candidates']) is not bool or
                            'follow_call_id' in value and (not isinstance(value['follow_call_id'],str) or not value['follow_call_id'])):
                        raise ValueError('State query requires a Boolean with_image')
                    with self.lock:
                        now=time.monotonic()
                        if (self.agent_owner is not None and self.agent_owner.get('kind')=='follow' and self.agent_owner['live']==live and
                                value.get('follow_call_id')==self.agent_owner['request_id']):
                            self.agent_owner['heartbeat_mono']=now
                        observer=self.follow_observer
                        if (live and self._follow_observer_active(observer,now) and
                                value.get('follow_call_id')==observer['handle']['call_id']):
                            observer['heartbeat_mono']=now
                    candidates = value.get('with_follow_candidates',False)
                    if (candidates or value.get('warm_follow')) and self.prewarm_follow is not None:
                        self.prewarm_follow()
                    if value['with_image']:
                        try:
                            self.image_requests.put_nowait((connection,request['kind'],candidates))
                        except queue.Full:
                            pass
                        else:
                            deferred = True
                            continue
                    self._send_agent_state(connection,live=live,with_image=False,with_follow_candidates=candidates,
                                           known_observation=value.get('known_observation'))
                    continue
                if request['kind']=='agent_manual_preview':
                    connection.send(self.manual_preview(request['value']));continue
                if request['kind']=='agent_seating_operator':
                    if self.agent_state.seating is None:raise ValueError('seating_observations_not_enabled')
                    connection.send(self.agent_state.seating.configure_operator(request['value']));continue
                if request['kind']=='agent_seating_select':
                    if self.agent_state.seating is None:raise ValueError('seating_observations_not_enabled')
                    connection.send(self.agent_state.seating.select(request['value']));continue
                if request['kind'] in ('agent_seating_recheck','agent_seating_reselect'):
                    if self.agent_state.seating is None:raise ValueError('seating_observations_not_enabled')
                    try:self.image_requests.put_nowait((connection,request['kind'],request['value']))
                    except queue.Full:raise ValueError('seating_recheck_busy')
                    deferred=True;continue
                if request['kind']=='agent_seating_cancel':
                    if self.agent_state.seating is None:raise ValueError('seating_observations_not_enabled')
                    value=request['value']
                    if not isinstance(value,dict) or set(value)!={'selection_id'}:raise ValueError('Invalid seating cancel')
                    connection.send(self.agent_state.seating.cancel(value['selection_id']));continue
                if request['kind']=='agent_live_retarget':
                    connection.send(self.agent_live_retarget(request['value']));continue
                if request['kind']=='agent_live_cancel_owned':
                    connection.send(self.agent_live_cancel_owned(request['value']));continue
                if request['kind']=='agent_live_release_idle':
                    connection.send(self.release_idle_agent_execution(request['value']));continue
                if request['kind']=='agent_follow_reference_save':
                    if self.follow_backend!='reid':
                        connection.send(self.agent_follow_reference_save(request['value']));continue
                    try:self.image_requests.put_nowait((connection,request['kind'],request['value']))
                    except queue.Full:raise RuntimeError('Agent image inbox is full')
                    deferred=True;continue
                if request['kind'] in ('agent_live_follow_start','agent_live_follow_finish','agent_live_follow_cancel',
                                       'agent_live_follow_takeover','agent_live_follow_resume',
                                       'agent_manual_follow_start','agent_manual_follow_finish','agent_manual_follow_cancel','agent_manual_follow_lost',
                                       'agent_live_follow_lost','agent_shadow_follow_start','agent_shadow_follow_finish',
                                       'agent_shadow_follow_cancel','agent_shadow_follow_lost'):
                    parts=request['kind'].split('_')
                    connection.send(self.agent_follow(parts[-1],request['value'],live=parts[1]=='live',manual=parts[1]=='manual'));continue
                if request['kind'] in ('agent_live_goal','agent_live_cancel','agent_live_hold','agent_live_replan_hold'):
                    kind=request['kind'][len('agent_live_'):]
                    connection.send(self.agent_live(kind,request['value']));continue
                if request['kind'] in ('agent_shadow_goal','agent_shadow_cancel'):
                    if self.session is not None and self.session.execute:
                        raise ValueError('Agent shadow commands are disabled when hardware execution is enabled')
                    kind = 'goal' if request['kind']=='agent_shadow_goal' else 'cancel'
                    accepted=self.offer(kind,request['value'],direct_rviz=False)
                    reply=dict(accepted=True,executable=False,execution_feedback=False)
                    reply.update({key:accepted[key] for key in SEGMENT_FIELDS if key in accepted})
                    connection.send(reply);continue
                self.offer(request['kind'],request['value'])
                connection.send(dict(accepted=True,executable=False,execution_feedback=False))
            except Exception as error:
                try:connection.send(dict(accepted=False,error=str(error),executable=False))
                except OSError:pass
            finally:
                if not deferred:
                    connection.close()

    def close(self):
        from .export import drain_worker
        self.done=True;self.socket.close();self.worker.join(timeout=2)
        try:
            drain_worker(self.image_worker,self.image_requests,timeout=2.)
        finally:
            self.path.unlink(missing_ok=True)
            if self.temporary is not None:self.temporary.cleanup()


def send_request(path,kind,value,*,timeout=2.):
    """Submit one intent; the reply acknowledges receipt, never execution."""
    if kind not in SESSION_COMMANDS:value=validate(kind,value)
    elif not isinstance(value,dict):raise ValueError('Session commands require an object')
    if not 0<timeout<=10:raise ValueError('Command timeout must be in (0,10] seconds')
    return exchange_request(path,kind,value,timeout=timeout)


def main():
    p=argparse.ArgumentParser();p.add_argument('--socket',required=True);p.add_argument('--request',required=True);args=p.parse_args()
    request=json.loads(Path(args.request).read_text())
    print(json.dumps(send_request(args.socket,request['kind'],request['value']),ensure_ascii=False))


if __name__=='__main__':main()
