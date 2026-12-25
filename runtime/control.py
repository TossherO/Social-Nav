"""Clocked control scheduling beside perception, sharing sealed GPU observations."""
from collections import deque
import copy
import json
import math
import threading
import time


def agent_mapped_pose(scene, row, geometry, now, max_association_age_s, clock_domain):
    """Bind a fresh localization measurement to the current scene's map association."""
    import numpy as np
    from perception.mapping_localization.context import pose_matrix

    if scene is None or not isinstance(row, dict):
        return None
    record = scene.record
    prior = record.get('prior') or {}
    identity = [row.get(k) for k in ('session_id', 'generation', 'frame_id')]
    stamp, measured = row.get('stamp_s'), prior.get('measurement_stamp_s')
    if (row.get('health') != 0 or record.get('clock_domain') != clock_domain or
            record.get('localization', {}).get('status') != 'valid' or not prior.get('valid') or
            identity != [record.get(k) for k in ('session_id', 'generation', 'frame_id')] or
            identity != [prior.get(k) for k in ('local_session_id', 'local_generation', 'local_frame')] or
            any(type(v) not in (int, float) or not math.isfinite(v) for v in (stamp, measured, now)) or
            not 0 <= now-stamp <= .5 or not 0 <= stamp-measured or
            not 0 <= now-measured <= max_association_age_s):
        return None
    try:
        local = pose_matrix(row['position'], row['quaternion_xyzw'])
        pose = geometry.pose(np.asarray(prior['map_from_local']) @ local).tolist()
    except (ValueError, TypeError, KeyError, IndexError):
        return None
    binding = {k: copy.deepcopy(prior.get(k)) for k in
               ('valid', 'map_id', 'map_frame', 'map_revision', 'association_session', 'association_generation')}
    return dict(pose=pose, stamp_s=stamp, clock_domain=clock_domain, local_identity=identity,
                map_binding=binding, association_stamp_s=measured, source='current_localization_and_scene_association')


def route_context_matches(request, mapped):
    context = request.get('route_context')
    return mapped is not None and context is not None and all(mapped.get(k)==v for k,v in context.items())


class GoalAssociation:
    """Pause an owned map goal while a healthy local session reacquires its map."""

    RECOVERY_S = 2.
    SCENE_WAIT_S = .5

    def __init__(self, context):
        self.context = context
        self.lost_at = None
        self.lost_stamp = None
        self.pose_restored_at = None
        self.status = 'tracking'
        self.recovered = False

    def update(self, mapped, row, *, now, mono, environment_fault):
        from navigation.planning.inputs import same_association_lineage

        context = self.context
        identity = [row.get(k) for k in ('session_id', 'generation', 'frame_id')]
        if (self.status == 'failed' or identity != context['local_identity'] or row.get('health') != 0
                or not 0 <= now - row['stamp_s'] <= .5):
            self.status = 'failed'
            return self.status
        if self.lost_at is not None:
            # A recovered localization row can precede the first new map by
            # one or more scans. Never extend the wait for a missing pose.
            elapsed = mono - self.lost_at
            if row.get('status') != 'PRIOR_ASSOCIATED' or not row.get('has_map_pose'):
                self.pose_restored_at = None
                self.lost_stamp = max(self.lost_stamp, row['stamp_s'])
            elif self.pose_restored_at is None and elapsed < self.RECOVERY_S and row['stamp_s'] > self.lost_stamp:
                self.pose_restored_at = mono
            if elapsed >= self.RECOVERY_S and (
                    self.pose_restored_at is None or mono - self.pose_restored_at >= self.SCENE_WAIT_S):
                self.status = 'failed'
                return self.status
        if (row.get('status') != 'PRIOR_ASSOCIATED' or not row.get('has_map_pose')
                or mapped is None or environment_fault):
            if self.lost_at is None:
                self.lost_at = mono
                self.lost_stamp = row['stamp_s']
            self.status = 'waiting'
            return self.status
        before, after = context['map_binding'], mapped['map_binding']
        if (mapped['clock_domain'] != context['clock_domain'] or mapped['local_identity'] != identity or
                not same_association_lineage(before, after)):
            self.status = 'failed'
        elif self.lost_at is not None and mapped['association_stamp_s'] <= self.lost_stamp:
            return self.status
        elif self.lost_at is not None or after != before:
            self.context = dict(context, map_binding=after)
            self.lost_at = self.lost_stamp = None
            self.pose_restored_at = None
            self.status = 'tracking'
            self.recovered = True
            return 'recovered'
        return self.status


class RouteProgress:
    """Record consecutive visits from the current mapped localization for one live intent."""
    def __init__(self, request):
        from perception.environment.context import fingerprint

        self.request = request
        self.request_binding = fingerprint(request)
        self.context = request['route_context']
        self.map_bindings = [self.context['map_binding']]
        self.route = dict(waypoints=request['route_waypoints'],
                          checkpoint_waypoint_indices=request.get('route_checkpoint_indices',[]))
        self.visits = []

    @property
    def index(self):
        return min(len(self.visits),len(self.route['waypoints'])-1)

    @property
    def final_leg(self):
        return self.index==len(self.route['waypoints'])-1

    def observe(self, mapped, now, *, final_criteria=False):
        from decision.agent.core.route import record_route_visit

        if (mapped is None or any(mapped.get(k) != v for k, v in self.context.items())
                or self.final_leg != final_criteria or
                mapped['stamp_s']<=self.request['route_after_stamp_s']):
            return
        session_id,generation,frame_id = mapped['local_identity']
        state = dict(origin_pose=mapped['pose'],origin_stamp_s=mapped['stamp_s'],stamp_s=now,
            origin_frame_id=mapped['map_binding']['map_frame'],clock_domain=mapped['clock_domain'],
            session_id=session_id,generation=generation,frame_id=frame_id,map_binding=mapped['map_binding'],
            source='runtime_live_observer')
        record_route_visit(self.route,self.visits,None,state,self.index,.2 if self.index==0 or self.final_leg else .5)

    def resume(self, context):
        self.context = context
        binding = context['map_binding']
        if binding != self.map_bindings[-1]:
            self.map_bindings.append(binding)

    def snapshot(self):
        return dict(request_binding=self.request_binding, visits=self.visits,
                    context=self.context, map_bindings=self.map_bindings)


def manual_preview_path(reference, request):
    """Expose a bounded, identity-matched reference for task-level checking."""
    if not isinstance(reference,dict) or not isinstance(request,dict):return None
    result=reference.get('result')
    if not isinstance(result,dict) or result.get('frame_id')!=request.get('frame_id'):
        return None
    from navigation.planning.continuity import goal_binding
    if goal_binding(result.get('request',{}))!=goal_binding(request):return None
    path=result.get('path')
    if not isinstance(path,list) or not 2<=len(path)<=1024:return None
    try:
        from navigation.planning.footprint import base_path
        points=base_path(result)[:,:2].tolist()
        if not all(math.isfinite(x) and math.isfinite(y) for x,y in points):return None
        return points
    except (TypeError,ValueError,IndexError,KeyError):return None


class ControlLoop:
    def _reference_motion(self,scene):
        from navigation.planning.motion import estimate_motion
        return estimate_motion(list(self.rows),scene,self.controller.geometry,self.controller.motion)

    def __init__(self,reference,controller,batch,safety,pose_socket,commands,settings,scene_settings,metrics,record,*,asset=None,initial_goal=None,clock_domain='runtime_bag',display=None,route_replay=None,planning_recorder=None,session=None,follow_decision=None):
        self.reference,self.controller,self.batch,self.safety=reference,controller,batch,safety
        self.pose_socket,self.commands=pose_socket,commands;self.settings=settings;self.scene_settings=scene_settings
        self.metrics,self.record,self.asset=metrics,record,asset;self.request=initial_goal;self.clock_domain=clock_domain;self.display=display
        self.route_replay=route_replay
        self.planning_recorder=planning_recorder;self.offered_mono=None
        self.session=session;self.session_epoch=0;self.preview_token=None
        self.direct_goal_evidence=None
        if session is not None and session.live and session.commissioning is None:
            from .command import GoalObservationEvidence

            self.direct_goal_evidence=GoalObservationEvidence(max_gap_s=controller.settings['packet_timeout_s'])
        self.manual_preview_key=None
        self.lock=threading.Lock();self.pending=(None,None);self.rows=deque(maxlen=256)
        self.scene_ready=threading.Event()
        self.environment_epoch=0;self.environment_fault=None
        self.device=None;self.scene=None;self.done=threading.Event();self.error=None;self.count=0;self.clock=None
        self.cancelled_request=None
        self.follow_pending=None;self.follow=None
        self.follow_target=None
        self.last_follow_pair=None
        self.manual_follow=False
        self.follow_decision=follow_decision
        self.follow_passage=None
        if commands.follow_enabled:
            from .follow import FollowRunner
            self.follow=FollowRunner(reference.planning,controller.geometry)
        if initial_goal is not None:
            if type(getattr(safety, 'serial_link_epoch', None)) is int:
                self.commands.queue_initial_goal(initial_goal)
                self.request = None
            else:
                self.safety.command('goal', initial_goal)
        self.worker=threading.Thread(target=self._work,name='runtime-control',daemon=True);self.worker.start()

    def offer(self,scene,device):
        if (scene is None) != (device is None) or (scene is not None and device.metadata != scene.geometry.metadata):
            raise ValueError('Control/device observation mismatch')
        with self.lock:
            if self.follow is not None:
                try:self.follow.observe(scene)
                except (ValueError,KeyError,TypeError):self.follow.history.rows.clear()
            self.pending=(scene,device);self.offered_mono=time.monotonic()
            self.scene_ready.set()
            if scene is not None:self.environment_fault=None
            self.metrics.trace('control_scene_offer',scene_binding=None if scene is None else scene.record['input_fingerprint'],
                measurement_stamp_s=None if scene is None else scene.record['as_of'],offered_mono=self.offered_mono)

    def invalidate_environment(self,fault):
        with self.lock:
            self.environment_epoch+=1;self.environment_fault=fault.reason
            self.pending=(None,None);self.offered_mono=time.monotonic()
            self.scene_ready.set()
            if self.follow is not None:self.follow.history.rows.clear()
            self.commands.agent_state.invalidate_environment(fault,self.environment_epoch)

    def _take_environment(self, previous_epoch):
        with self.lock:
            self.scene,self.device=self.pending
            epoch,fault,offered=self.environment_epoch,self.environment_fault,self.offered_mono
        if epoch!=previous_epoch:
            self.reference.invalidate(fault or 'environment_changed')
            self.controller.clear()
            self.preview_token=None
            if self.direct_goal_evidence is not None:self.direct_goal_evidence.reset()
        return epoch,fault,offered

    def _preview_frozen(self, token, environment_epoch, request, *, shadow=False, review_epoch=None, row=None):
        """Publish the search raster only for the preview accepted by the bag session."""
        row=self.rows[-1] if row is None else row
        snapshot_id=None if self.scene is None else self.scene.geometry.metadata['snapshot_id']
        key=(token,snapshot_id,review_epoch,None if request is None else request['request_id'])
        if key==self.preview_token:
            return
        self.preview_token=key
        display_options=dict(row=row)
        if review_epoch is not None:
            display_options.update(grid=self.scene.geometry,review_epoch=review_epoch)
        if self.display is not None:
            self.display.frozen_basemap(True,**display_options)
        if request is None:
            self.session.clear_preview(token)
            return
        snapshot=None
        if self.scene is None:
            result=dict(scope='frozen_bag_observation',reason='observation_unavailable',executable=False)
        else:
            from navigation.planning.frozen import preview

            mapped=[]
            def capture(grid,local_from_map):
                mapped.append((grid,local_from_map))

            self.batch.bind(self.device)
            result=preview(request,self.scene,[r for r in self.rows if r['stamp_s']<=row['stamp_s']],self.controller.controller,
                self.reference.planning,asset=self.asset,dt=self.settings['control_period_s'],
                scope=request['source'] if shadow else 'frozen_bag_observation',
                on_mapped_grid=capture if self.display is not None and self.reference.display_enabled else None)
            if mapped:
                from navigation.planning.runtime import encode_display_map

                grid,local_from_map=mapped[0]
                snapshot=encode_display_map(grid,local_from_map,token,result['reference'])
            if self.display is not None:
                from perception.visualization.interactive import preview_geometry
                from perception.visualization.surface import navigation_grid

                grid=navigation_grid(self.scene.geometry,self.asset)
                result['display']=preview_geometry(result,grid,self.asset,self.display.buffer.settings)
        with self.lock, self.session.lock:
            if environment_epoch!=self.environment_epoch or not self.session.pause_requested:
                return
            if self.session.publish_preview(result,token):
                if snapshot is not None:
                    self.display.frozen_basemap(True,snapshot,**display_options)
                if shadow:
                    status='reference_ready' if result.get('reference_available') else 'unavailable'
                    reference_reason=result['reference']['result'].get('reason')
                    self.session.bag_shadow.note_result(request,status,reference_reason,proposal=result.get('proposal'))

    def _prepare_commissioning(self, plan):
        if self.request is not None:
            raise ValueError('Cannot replace a commissioning plan with an active goal')
        self.controller.prepare_commissioning(plan)
        self.cancelled_request = None
        self.reference.invalidate('commissioning_segment_changed')
        self.session.commissioning_command_applied('commissioning_prepare', plan)

    def _cancel_request(self, cancel):
        window = getattr(self.controller, 'commissioning', None)
        if window is not None and (cancel['task_id'] != window.plan.goal_id or cancel['goal_revision'] != 1):
            return
        if (self.request is not None and (cancel['task_id'] != self.request['task_id'] or
                cancel['goal_revision'] < self.request['goal_revision'])):
            return
        if self.request is not None:
            self.reference.cancel(self.request)
        self.request = None
        self.controller.clear()
        self.cancelled_request = cancel
        if window is not None:
            window.stop()
            self.session.commissioning_command_applied('cancel', cancel)

    def _retire_direct_goal(self, packet, evidence, *, stamp_mono, environment_epoch=None):
        from perception.environment.context import fingerprint

        request=packet['request']
        if (request is None or request!=self.request or evidence.get('status')!='criteria_held' or
                evidence.get('request_binding')!=fingerprint(request) or packet['reason']!='direct_goal_holding'):
            return False
        with self.lock:
            if environment_epoch is not None and environment_epoch!=self.environment_epoch:
                return False
            if not self.commands.retire_direct_goal(request):
                return False
        self.request=None
        self.reference.cancel(request)
        self.controller.clear()
        self.direct_goal_evidence.reset()
        completion={k:packet[k] for k in ('request','feedback','stamp_s','clock_domain','scene_binding')}
        completion.update(goal_observation=evidence,stamp_mono=stamp_mono)
        self.session.complete_direct_goal(completion)
        self.record('reference',dict(event='direct_goal_completed',**completion))
        return True

    def _work(self):
        try:
            import torch
            torch.cuda.set_device(0);stream=torch.cuda.Stream(priority=-1)
            next_tick=time.monotonic();last_tick=None;last_state=None
            previous_environment_epoch=0
            frozen_display=False
            bag_shadow=None if self.session is None else self.session.bag_shadow
            active_shadow_goal=None
            route_progress=None
            association_request=goal_association=follow_association=None
            checked_scene=None

            def check_follow_scene(scene, now, *, newly_paired=False):
                nonlocal checked_scene
                if not self.last_follow_pair or scene is None:
                    return
                fingerprint = scene.record['input_fingerprint']
                # An observation already checked against the previous packet
                # may still need checking against the pair produced by DWA.
                if newly_paired or fingerprint != checked_scene:
                    checked_scene = fingerprint
                    self._renew_supported_follow(scene, now)

            with torch.cuda.stream(stream):
                while not self.done.is_set():
                    while True:
                        try:packet=json.loads(self.pose_socket.recv(262144))
                        except BlockingIOError:break
                        row=packet['state'];self.clock=packet
                        if self.rows and (row['stamp_s']<=self.rows[-1]['stamp_s'] or
                            (row['session_id'],row['generation'])!=(self.rows[-1]['session_id'],self.rows[-1]['generation'])):
                            self.rows.clear();self.reference.invalidate('localization_reset')
                            self.controller.clear()
                            if self.direct_goal_evidence is not None:self.direct_goal_evidence.reset()
                        self.rows.append(row)
                    epoch=self.session_epoch
                    pause_requested=paused=False
                    source_ended=False
                    if self.session is not None:
                        with self.session.lock:
                            epoch=self.session.epoch
                            pause_requested,paused=self.session.pause_requested,self.session.paused
                            source_ended=self.session.source_ended
                            # A command offered after this read cannot accept the previous goal's preview.
                            token=self.session.command_generation
                    if epoch!=self.session_epoch:
                        self.session_epoch=epoch
                        self.commands.agent_state.clear_follow_observations()
                        if self.follow is not None:
                            handle=self.follow.handle or (self.follow_pending or {}).get('handle')
                            if handle is not None:
                                stop=self.commands.follow_failed(handle)
                                target=None if stop is None else stop['target']
                                self.commands.agent_state.publish_follow(dict(status='failed',handle=handle,
                                    reason='bag_pause_or_resume',cancelled_request=target))
                                if target is not None and self.request is not None and self.request['task_id']==target['task_id']:
                                    self.cancelled_request=target;self.request=None
                            with self.lock:self.follow.clear();self.follow.history.rows.clear()
                            if self.follow_decision is not None:self.follow_decision.stop()
                            self.follow_pending=None
                            self.follow_target=None
                            self._clear_follow_passage()
                        if self.request is not None:
                            self.safety.command('cancel',{k:self.request[k] for k in ('task_id','goal_revision')})
                        self.request=None;self.reference.invalidate('bag_pause_or_resume');self.controller.controller.clear()
                    for kind,value in self.commands.drain():
                        if kind in ('follow_start','follow_resume'):
                            context=value.get('goal_context')
                            follow_association=GoalAssociation(context) if context else None
                        if kind=='pedestrian_policy':
                            version=self.controller.controller.set_pedestrian_policy(value)
                            self.reference.set_policy_epoch(version)
                            self.last_follow_pair=None
                            self.safety.command(kind,version)
                            stamp=self.rows[-1]['stamp_s'] if self.rows else None
                            with self.commands.lock:
                                self.commands.policy.update(mode=value,epoch=version,pending=None,stamp_s=stamp)
                                event=dict(self.commands.policy)
                            self.record('reference',dict(event=kind,**event))
                        elif kind=='commissioning_prepare':
                            self._prepare_commissioning(value)
                        elif kind=='shadow_activate' and bag_shadow is not None and bag_shadow.status()['enabled']:
                            if self.request is not None:
                                cancel={k:self.request[k] for k in ('task_id','goal_revision')}
                                self.safety.command('cancel',cancel);self.reference.cancel(self.request)
                                self.cancelled_request=cancel;self.request=None;self.controller.controller.clear()
                        elif kind=='follow_start':
                            activation=None
                            if 'reid_activation_scope' in value:
                                from interfaces.runtime import source_stamp_ns

                                clock=self.clock
                                row=self.rows[-1] if self.rows else None
                                local_identity=None if row is None else tuple(row[key] for key in ('session_id','generation','frame_id'))
                                scope=(self.clock_domain,local_identity)
                                if (clock is None or row is None or row.get('health')!=0 or
                                        scope!=value['reid_activation_scope']):
                                    handle=value['handle']
                                    stop=self.commands.follow_failed(handle,recoverable=True)
                                    target=None if stop is None else stop['target']
                                    if target is not None:self.cancelled_request=target
                                    self.commands.agent_state.publish_follow(dict(status='failed' if target is not None else 'preempted',
                                        handle=handle,reason='follow_agent_current_localization_unavailable',cancelled_request=target))
                                    continue
                                start=clock['clock_s']+(time.monotonic()-clock['clock_mono'])*clock['clock_rate']
                                activation=(scope,max(source_stamp_ns(start),source_stamp_ns(row['stamp_s'],row.get('stamp_ns'))))
                            if bag_shadow is not None:bag_shadow.toggle(False,reason='manual_override')
                            self.follow_pending=value
                            self.follow_target=None
                            self.manual_follow=value.get('manual',False)
                            self.follow_passage=None
                            if 'follow_passage' in value['intent']:
                                from .follow_passage import FollowPassage
                                self.follow_passage=FollowPassage(self.commands.follow_passage_site,value)
                            if self.follow is not None:
                                with self.lock:
                                    if activation is not None:self.follow.clear()
                                    self.follow.handle=copy.deepcopy(value['handle'])
                                    if getattr(self.follow_decision,'backend',None)=='reid':
                                        self.follow.reid_reference_id=value['intent']['reference']['reference_id']
                                        self.follow.reid_activation=activation
                            if self.follow_decision is not None:
                                self.follow_decision.begin(value['handle'],value['intent']['target_description'],
                                    reference=value['intent']['reference'],crop=value['reference_crop'],
                                    reid_activation=activation)
                            self.commands.agent_state.publish_follow(dict(status='starting',handle=value['handle'],reason=None))
                        elif kind=='follow_search_pose':
                            handle=self.follow.handle
                            if handle and handle['call_id']==value['call_id'] and self.commands.follow_owner_valid(handle):
                                self.follow.set_search_pose(value['pose'])
                                self.record('reference',dict(event=kind,**value))
                        elif kind=='follow_takeover':
                            self._begin_follow_passage(value)
                        elif kind=='follow_resume':
                            self._resume_follow_passage(value)
                        elif kind=='follow_stop' or kind=='operator_cancel' and value['follow_call'] is not None:
                            self.follow_target=None
                            evidence=self.follow_context()['last'] if self.follow is not None else None
                            if self.follow is not None:
                                with self.lock:self.follow.clear()
                            if self.follow_decision is not None:self.follow_decision.stop()
                            self.follow_pending=None
                            self._clear_follow_passage()
                            operator_cancel=kind=='operator_cancel'
                            if operator_cancel:
                                target=self.request if self.request is not None else value['target']
                                if target is not None:
                                    self._cancel_request({key:target[key] for key in ('task_id','goal_revision')})
                            elif self.request is not None and self.request['task_id']==value['target']['task_id']:
                                self.reference.cancel(self.request);self.request=None;self.controller.controller.clear()
                            if not operator_cancel:self.cancelled_request=value['target']
                            old=self.commands.agent_state.snapshot().get('follow') or {}
                            self.commands.agent_state.publish_follow(dict(status=('preempted' if operator_cancel else
                                'failed' if value.get('lost') else 'stopped'),handle=old.get('handle'),
                                reason='operator_cancel' if operator_cancel else value['reason'],cancelled_request=value['target'],
                                last_evidence=evidence,recovery_available=bool(value.get('lost') and value.get('retained'))))
                        elif kind=='operator_cancel':
                            target=self.request if self.request is not None else value['target']
                            if target is not None:
                                self._cancel_request({key:target[key] for key in ('task_id','goal_revision')})
                        elif kind=='goal':
                            if self.follow is not None and (self.follow.handle is not None or self.follow_pending is not None):
                                old=self.commands.agent_state.snapshot().get('follow') or {}
                                with self.lock:self.follow.clear()
                                if self.follow_decision is not None:self.follow_decision.stop()
                                self.follow_pending=None
                                self.follow_target=None
                                self._clear_follow_passage()
                                self.commands.agent_state.publish_follow(dict(status='preempted',handle=old.get('handle'),reason='operator_goal'))
                            self.request=value;self.reference.invalidate('goal_changed');self.controller.clear()
                        elif kind=='cancel':
                            self._cancel_request(value)
                    freezing=pause_requested or paused
                    if freezing and active_shadow_goal is not None:
                        active_shadow_goal=self.commands.bag_shadow_goal(active_shadow_goal,None)
                        bag_shadow.suspend()
                    if freezing!=frozen_display:
                        frozen_display=freezing
                        if self.display is not None:
                            self.display.frozen_basemap(freezing)
                    if freezing:
                        if paused and pause_requested and self.rows:
                            previous_environment_epoch,environment_fault,_=self._take_environment(previous_environment_epoch)
                            row=self.rows[-1]
                            frozen=self.session.freeze_review(self.scene,self.device,row,epoch=epoch,
                                max_grid_age_s=self.reference.planning['max_geometry_age_s'],
                                max_association_age_s=self.reference.planning['max_association_age_s'])
                            if frozen is not None:
                                self.scene,self.device,row=frozen
                            shadow_request=None if bag_shadow is None or self.request is not None else bag_shadow.select(
                                self.scene if environment_fault is None else None,row,now=row['stamp_s'],
                                clock_domain=self.clock_domain,planning=self.reference.planning,source_ended=source_ended)
                            request=self.request or shadow_request
                            self.session.publish_observation(self.scene,row,goal_intent=request,token=token)
                            self._preview_frozen(token,previous_environment_epoch,request,shadow=shadow_request is not None,
                                                 review_epoch=epoch if frozen is not None else None,row=row)
                        elif self.preview_token is not None:
                            self.preview_token=None
                            if self.display is not None:
                                self.display.frozen_basemap(True,row=self.rows[-1] if self.rows else None)
                        self.done.wait(.01);continue
                    mono=time.monotonic()
                    if self.clock is None:self.done.wait(.005);continue
                    period=self.settings['control_period_s']
                    fresh=self.rows[-1]['stamp_s']!=last_state
                    earliest=mono if last_tick is None else last_tick+period*.8
                    self.scene_ready.clear()
                    if not (fresh and mono>=earliest) and mono<next_tick:
                        pending_scene=self.pending[0]
                        if self.last_follow_pair and pending_scene is not self.scene:
                            now=self.clock['clock_s']+(mono-self.clock['clock_mono'])*self.clock['clock_rate']
                            check_follow_scene(pending_scene, now)
                        self.scene_ready.wait(min(.005,next_tick-mono));continue
                    dt=period if last_tick is None else min(period,mono-last_tick)
                    last_tick=mono;last_state=self.rows[-1]['stamp_s']
                    # Wait for the next real measurement rather than calculating
                    # just before its arrival. A monotonic watchdog still emits
                    # unavailable proposals when the sensor pipeline stalls.
                    next_tick=mono+max(period,self.controller.motion['state_max_age_s'])
                    previous=self.scene
                    environment_epoch,environment_fault,offered_mono=self._take_environment(previous_environment_epoch)
                    if environment_epoch==previous_environment_epoch and previous is not None and self.scene is None:
                        self.reference.invalidate('localization_invalid')
                    previous_environment_epoch=environment_epoch
                    now=self.clock['clock_s']+(mono-self.clock['clock_mono'])*self.clock['clock_rate']
                    self.metrics.add('feedback_age_at_control',max(0.,now-self.rows[-1]['stamp_s']))
                    if self.route_replay is not None:
                        if self.commands.route_preempted:self.route_replay.disable('preempted_by_external_command')
                        action=self.route_replay.step(self.scene,self.rows[-1],now=now,clock_domain=self.clock_domain,
                            failure=self.reference.failure)
                        accepted=False
                        if action is not None:
                            kind,value=action;accepted=self.commands.route_command(kind,value)
                            if accepted:
                                if kind=='goal':
                                    self.request=value;self.reference.invalidate('route_goal_changed')
                                else:
                                    if self.request is not None:self.reference.cancel(self.request)
                                    self.cancelled_request=value;self.request=None
                                self.controller.controller.clear()
                        for event in self.route_replay.drain_events():
                            self.record('route',dict(event,command_kind=None if action is None else action[0],
                                command_accepted=accepted if action is not None else None))
                    if self.scene is not None:
                        self.batch.bind(self.device)
                    mapped_pose=agent_mapped_pose(self.scene,self.rows[-1],self.controller.geometry,now,
                        self.scene_settings['max_association_age_s'],self.clock_domain) if self.commands.agent_state.goal_evidence is not None else None
                    handle=self.follow.handle if self.follow is not None else None
                    if handle is not None:
                        association_request=handle
                        goal_association=follow_association
                        if self.follow_passage is not None and self.follow_passage.phase=='observing':
                            goal_association=None
                    elif association_request is not self.request:
                        association_request = self.request
                        context = self.commands.owned_goal_context(self.request)
                        goal_association = GoalAssociation(context) if context is not None else None
                    association_status = association_fault = None
                    if goal_association is not None:
                        prior_status = goal_association.status
                        prior_context = goal_association.context
                        association_status = goal_association.update(
                            mapped_pose, self.rows[-1], now=now, mono=mono, environment_fault=environment_fault)
                        if association_status in ('waiting', 'failed'):
                            association_fault = 'goal_association_' + association_status
                        if prior_status != goal_association.status or prior_context is not goal_association.context:
                            self.reference.invalidate('goal_association_' + association_status)
                            self.controller.clear()
                    if self.follow is not None:
                        if association_fault and handle is not None:
                            self._suspend_follow(handle,association_fault)
                        elif environment_fault is None:
                            if association_status=='recovered' and handle is not None:
                                self._recover_follow_support(now)
                            else:
                                check_follow_scene(self.scene, now)
                            self._update_follow(now)
                        elif self.follow_passage is not None:
                            self._fail_follow_passage(environment_fault)
                    preview=self.commands.manual_preview_snapshot() if self.session is not None else None
                    preview_request=None if preview is None or self.request is not None else preview['request']
                    if self.request is None or 'route_waypoints' not in self.request:
                        route_progress=None
                    elif route_progress is None or route_progress.request is not self.request:
                        route_progress=RouteProgress(self.request)
                    if route_progress is not None and association_status == 'recovered':
                        route_progress.resume(goal_association.context)
                    shadow_request=None if bag_shadow is None or self.request is not None or preview_request is not None else bag_shadow.select(
                        self.scene if environment_fault is None else None,self.rows[-1],now=now,
                        clock_domain=self.clock_domain,planning=self.reference.planning)
                    if bag_shadow is not None:
                        old_shadow_goal=active_shadow_goal
                        active_shadow_goal=shadow_request=self.commands.bag_shadow_goal(active_shadow_goal,shadow_request)
                        if old_shadow_goal != active_shadow_goal:
                            self.controller.controller.clear()
                    planning_request=self.request or preview_request or shadow_request
                    route_index=0
                    route_fault=association_fault
                    if planning_request is not None and 'route_waypoints' in planning_request:
                        too_early=route_progress is not None and now<planning_request['route_after_stamp_s']
                        route_context = (planning_request.get('route_context') if route_progress is None
                                         else route_progress.context)
                        matching = (mapped_pose is not None and route_context is not None and
                                    all(mapped_pose.get(k) == v for k, v in route_context.items()))
                        if route_fault is not None or too_early or not matching:
                            route_fault=route_fault or 'route_context_unavailable'
                            if self.reference.latest is not None:self.reference.invalidate(route_fault)
                        elif route_progress is not None:
                            route_progress.observe(mapped_pose,now)
                            route_index=route_progress.index
                        else:
                            route_index=planning_request['route_index']
                    if self.session is not None:
                        self.session.publish_observation(self.scene,self.rows[-1],goal_intent=self.request or shadow_request,
                            token=token,commissioning_clock=(now,mono) if environment_fault is None else None)
                    target=getattr(self,'follow_target',None)
                    follow_key=(target if target is not None and planning_request is not None and
                                planning_request['request_id']==target[0] and
                                planning_request.get('completion_policy')=='continuous' else None)
                    preview_key=None if preview_request is None else (preview['owner'],preview_request['request_id'],
                        preview_request['goal_revision'] if follow_key is None else follow_key)
                    if shadow_request is not None:preview_key=('bag-shadow',shadow_request['goal_revision'])
                    if self.request is None and preview_key!=self.manual_preview_key:
                        self.reference.invalidate('manual_preview_changed')
                    self.manual_preview_key=preview_key
                    status=None
                    tracing=self.metrics.trace_path is not None
                    if tracing:
                        query_mono=time.monotonic()
                        reference_updated=None
                    # A commissioning pulse has a fixed body velocity. Independent safety still
                    # certifies it against the current scene; no reference path is needed.
                    if (planning_request is not None and self.scene is not None and route_fault is None and
                            getattr(self.controller,'commissioning',None) is None):
                        with self.metrics.span('reference_update'):
                            self.reference.update(planning_request,self.scene,None,self.asset,now=now,
                                clock_rate=self.clock['clock_rate'],follow_key=follow_key,motion_source=self._reference_motion,
                                locked_follow_goal=planning_request.get('allow_follow_goal_adjustment') is False,
                                route_index=route_index)
                        if tracing:reference_updated=time.monotonic()
                        with self.metrics.span('reference_tick'):status=self.reference.tick(now=now,clock_domain=self.clock_domain)
                        self.record('reference',dict(event='status',as_of=now,reason=status['reason'],blocked=self.reference.blocked,
                            waiting=status['waiting'],start_evidence=status['start_evidence'],
                            request_id=planning_request['request_id'],source=planning_request.get('source'),
                            route_index=route_index if 'route_waypoints' in planning_request else None))
                    ready_request=None if status is None else status.get('request')
                    available_reference=None if status is None else status.get('result',self.reference.current)
                    display_request=ready_request or planning_request
                    control_request=self.request or shadow_request
                    if (control_request is not None and self.session is not None and
                            self.session.commissioning is not None and
                            not self.session.commissioning_request_current(control_request)):
                        control_request=None
                    if follow_key is not None and control_request is not None:
                        control_request=ready_request
                        if control_request is not None and not self.commands.follow_owner_valid(self.follow.handle):
                            self.reference.invalidate('follow_owner_lost_before_handover')
                            control_request=None
                    control_reference = available_reference if control_request is not None else None
                    if tracing:
                        ready_mono=time.monotonic()
                        reference_request=None if available_reference is None else available_reference['result']['request']
                    direct_goal=self.direct_goal_evidence is not None and self.commands.owns_direct_goal(control_request)
                    if follow_key is not None and control_request is not None and self.last_follow_pair:
                        from navigation.planning.continuity import follow_lease_extended
                        key, previous = self.last_follow_pair
                        # Publish new measured support as soon as the reference accepts
                        # it. Prediction and search still need their own DWA packet.
                        evidence=self.follow.last_evidence
                        if (key == follow_key and not (environment_fault or route_fault) and
                                evidence and evidence['scene_binding']==self.scene.record['input_fingerprint'] and
                                tuple(evidence['identity'])==key[1] and evidence['lifecycle_generation']==key[2] and
                                follow_lease_extended(previous, control_request) and
                                now < previous['valid_until_s']):
                            self.commands.follow_goal(self.follow.handle, control_request)
                    if tracing:control_cpu=time.thread_time();control_begin=time.monotonic()
                    with self.metrics.span('dwa_control'):
                        packet=self.controller.step(control_request,self.scene,list(self.rows),control_reference,
                            now=now,clock_domain=self.clock_domain,dt=dt,reason=environment_fault or route_fault,
                            goal_diagnostic=shadow_request is None and (route_progress is None or route_progress.final_leg),
                            hold_goal=direct_goal)
                    if tracing:control_compute_end=time.monotonic();control_cpu_ms=1000*(time.thread_time()-control_cpu)
                    paired=False
                    if follow_key is not None and control_request is not None:
                        paired=self.commands.follow_goal(self.follow.handle,control_request,packet=packet)
                        if paired:
                            if (self.follow_passage is not None and self.follow_passage.phase=='resume_guard' and
                                    control_request.get('map_keepout_segments') and not packet['reason']):
                                self.follow_passage.resume_goal_issued=True
                        else:
                            self.reference.invalidate('follow_owner_lost_before_handover')
                            control_reference=None
                            packet=self.controller.step(None,self.scene,list(self.rows),None,now=now,
                                clock_domain=self.clock_domain,dt=dt,reason='follow_owner_lost_before_handover')
                    self.last_follow_pair=(follow_key,control_request) if paired and not packet['reason'] else None
                    # A map can arrive during planning or DWA. Check it before
                    # recording/display work, without changing the packet's goal.
                    incoming=self.pending[0]
                    if self.last_follow_pair and incoming is not None and incoming is not self.scene:
                        check_follow_scene(incoming, now+(time.monotonic()-mono)*self.clock['clock_rate'],
                                           newly_paired=True)
                    route_evidence=None
                    if route_progress is not None and route_fault is None:
                        diagnostic=packet.get('recorded_goal_diagnostic') or {}
                        feedback=packet.get('feedback') or {}
                        if (diagnostic.get('criteria_met') is True and diagnostic.get('stopped') is True and
                                feedback.get('stamp_s')==mapped_pose['stamp_s']):
                            route_progress.observe(mapped_pose,now,final_criteria=True)
                        route_evidence=route_progress.snapshot()
                    if shadow_request is not None:
                        bag_shadow.note_result(shadow_request,status['status'],status['reason'],
                            proposal=packet.get('proposal'),control_reason=packet.get('reason'))
                    control_observation=self.reference.note_control(packet)
                    if not paired:self.safety.packet(packet)
                    self.record('control',packet);self.count+=1
                    if tracing:
                        r=None if self.scene is None else self.scene.record
                        self.metrics.trace('control_cycle',sequence_id=packet['sequence_id'],now=now,
                            control_started_mono=mono,scene_offered_mono=offered_mono,
                            packet_binding=packet.get('packet_binding'),reference_updated_mono=reference_updated,
                            controller_started_mono=control_begin,controller_ended_mono=control_compute_end,
                            controller_wall_ms=1000*(control_compute_end-control_begin),
                            controller_thread_cpu_ms=control_cpu_ms,
                            request_remaining_ms=None if not control_request or 'valid_until_s' not in control_request else
                                1000*(control_request['valid_until_s']-now-(time.monotonic()-mono)*self.clock['clock_rate']),
                            reference_epoch=self.reference.epoch,
                            goal_key=None if planning_request is None else [planning_request[k] for k in ('task_id','request_id','goal_revision')],
                            reference_goal_key=None if reference_request is None else [reference_request[k] for k in ('task_id','request_id','goal_revision')],
                            goal_checked_mono=query_mono,reference_checked_mono=ready_mono,
                            scene_binding=None if r is None else r['input_fingerprint'],
                            measurement_stamp_s=None if r is None else r['as_of'],
                            association_stamp_s=None if r is None else r['prior'].get('measurement_stamp_s'),
                            association_valid=False if r is None else r['prior'].get('valid',False),
                            proposal_reason=(packet.get('proposal') or {}).get('reason'),
                            proposal_status=(packet.get('proposal') or {}).get('status'))
                    if self.planning_recorder is not None:
                        r=None if self.scene is None else self.scene.record
                        measured=None if r is None else r['prior'].get('measurement_stamp_s')
                        failure=(packet.get('proposal') or {}).get('reason')
                        capture_required=bool(status and status.get('reason')=='start_footprint_not_free') or failure in (
                            'current_footprint_not_free','certification_time_budget_exceeded','certification_work_budget_exceeded')
                        if self.scene is not None:
                            ground=self.scene.geometry.metadata.get('ground_tracking',{})
                            capture_required|=bool(ground.get('history_suspended') or ground.get('reference_pending'))
                        self.planning_recorder.submit(packet,self.scene,control_reference,
                            self.controller.controller.result,self.reference.worker.job,self.reference.last_reply,dt=dt,
                            capture_required=capture_required,
                            preview_reference=available_reference if preview_request is not None else None,
                            timing=dict(control_started_mono=mono,scene_offered_mono=offered_mono,
                                scene_age_s=None if r is None else now-r['as_of'],
                                association_age_s=None if measured is None else now-measured,
                                feedback_age_s=None if not packet.get('feedback') or packet['feedback']['stamp_s'] is None else now-packet['feedback']['stamp_s']))
                    prior=None if self.scene is None else self.scene.record['prior']
                    binding=None if prior is None else {k:prior.get(k) for k in
                        ('valid','map_id','map_frame','map_revision','association_session','association_generation')}
                    if direct_goal:
                        evidence=self.direct_goal_evidence.update(packet,binding)
                        if self._retire_direct_goal(packet,evidence,stamp_mono=mono,environment_epoch=environment_epoch):
                            status=available_reference=display_request=control_observation=None
                    elif self.direct_goal_evidence is not None:
                        self.direct_goal_evidence.reset()
                    idle_feedback=None
                    recording_goal=self.session is not None and self.session.record_goal_enabled
                    if self.request is None and self.scene is not None and (self.commands.agent_state.goal_evidence is not None or recording_goal):
                        from navigation.control.shadow import observed_feedback
                        idle_feedback=observed_feedback(list(self.rows),self.scene,self.controller.geometry,self.controller.motion,now=now)
                    if recording_goal:
                        self.session.publish_goal_recording(packet,self.cancelled_request,idle_feedback,
                            status,environment_fault,self.rows[-1],stamp_mono=mono)
                    preview_status=None
                    reference_observation=None if status is None else status.get('planning_observation')
                    if preview is not None:
                        preview_status=dict(owner=preview['owner'],request_id=preview['request']['request_id'],
                            status=('blocked_by_observation_goal' if self.request is not None else
                                    'waiting_for_observation' if status is None else status['status']),
                            reason=('another_goal_active' if self.request is not None else
                                    environment_fault or route_fault or 'observation_unavailable' if status is None else status.get('reason')),
                            reference_stamp_s=None if available_reference is None or self.request is not None
                                              else available_reference['as_of'],executable=False)
                        if self.request is None:
                            preview_status['goal']=preview['request']['goal']
                            preview_status['goal_revision']=preview['request']['goal_revision']
                            preview_status['route_index']=preview['request'].get('route_index')
                            preview_status['planning_observation']=reference_observation
                            preview_status['reference_path']=manual_preview_path(available_reference,display_request)
                            preview_status['reference_frame']=preview['request']['frame_id']
                            if preview_status['reference_path'] is not None:
                                preview_status['path_result_binding']=available_reference['result'].get('result_binding')
                    if self.request is None or environment_fault is not None:
                        control_observation=None
                    self.commands.agent_state.publish_control(packet,self.rows[-1],map_binding=binding,
                        cancelled_request=self.cancelled_request,idle_feedback=idle_feedback,manual_preview=preview_status,
                        reference_observation=reference_observation if self.request is not None else None,
                        control_observation=control_observation,
                        agent_mapped_pose=mapped_pose,environment_epoch=environment_epoch,environment_fault=environment_fault,
                        route_progress=route_evidence,association_follow_call=handle['call_id'] if handle else None,
                        goal_association=(
                            'recovered' if association_status=='tracking' and goal_association.recovered else association_status))
                    if self.display is not None:
                        self.display.navigation(self.controller.controller.result,available_reference,
                            display_request,self.scene,self.rows[-1],packet,
                            self.reference.reason if status is None else status['reason'],now=now,clock_domain=self.clock_domain,
                            clock_rate=self.clock['clock_rate'],clock_mono=mono,
                            search_map=self.reference.display_map if status is not None else None,
                            goal_hint=planning_request if follow_key is not None else None,
                            route_visited_count=None if route_evidence is None else len(route_evidence['visits']))
                    for event in self.reference.drain_events():self.record('reference',event)
        except Exception as error:self.error=type(error).__name__+': '+str(error)

    def follow_context(self):
        with self.lock:
            local=self.follow is not None and getattr(getattr(self,'follow_decision',None),'backend',None)=='reid'
            last=None if self.follow is None else (
                self.follow.reid_last_evidence if local else self.follow.last_evidence)
            context=dict(last=copy.deepcopy(last))
            if local:context.update(self.follow.reid_context())
            passage=getattr(self,'follow_passage',None)
            if passage is not None and passage.guard_active:
                context['reid_stable']=False
                if passage.phase=='observing' and passage.continuous:
                    person=passage.person
                    context.update(reid_track=[person['identity'],person['lifecycle_generation']],
                                   reid_camera_stamp_ns=passage.camera_stamp_ns)
            return context

    def _clear_follow_passage(self):
        passage=getattr(self,'follow_passage',None)
        if passage is not None and passage.observer is not None:
            self.commands.retire_follow_observer(passage.observer['handle'])
        self.follow_passage=None

    def _fail_follow_passage(self,reason):
        passage=self.follow_passage
        handle=self.follow.handle
        if handle is None:
            return
        stop=self.commands.follow_failed(handle)
        target=None if stop is None else stop['target']
        if self.request is not None and self.request['request_id']==handle['call_id']:
            self.reference.cancel(self.request)
            self.request=None
        self.reference.invalidate('follow_passage_retired')
        self.controller.clear()
        self.follow_target=self.follow_pending=None
        last=self.follow_context()['last']
        self._clear_follow_passage()
        self.follow_decision.stop()
        with self.lock:
            self.follow.clear()
        if target is not None:
            self.cancelled_request=target
        self.commands.agent_state.publish_follow(dict(status='failed',handle=handle,reason=reason,
            passage=passage.status(None),cancelled_request=target,last_evidence=last,recovery_available=False))

    def _begin_follow_passage(self,observer):
        passage=self.follow_passage
        handle=observer['handle']
        # The inbox checked readiness before revoking the owner. An in-flight
        # control tick can still leave the local phase at stopping.
        if (passage is None or self.follow.handle!=handle or
                not (passage.phase in ('stopping','ready') or observer.get('joystick') and passage.phase=='approach')):
            self.commands.retire_follow_observer(handle)
            return
        target=observer['target']
        if self.request is not None and self.request['request_id']==handle['call_id']:
            self.reference.cancel(self.request)
            self.request=None
        self.reference.invalidate('follow_passage_takeover')
        self.controller.clear()
        self.cancelled_request=target
        self.follow_target=self.follow_pending=None
        self.follow_decision.stop()
        with self.lock:
            passage.begin_observation(observer,self.follow)
            self.follow.clear()
            self.follow.handle=handle
        reference=passage.intent['reference']
        from interfaces.runtime import source_stamp_ns
        scope=(observer['context'][0],tuple(observer['context'][1]))
        activation=(scope,source_stamp_ns(observer['release_stamp_s']))
        self.follow_decision.begin(handle,passage.intent['target_description'],reference=reference,
                                   crop=passage.crop,reid_activation=activation)
        self.commands.agent_state.publish_follow(dict(status='observing_passage',handle=handle,reason=None,
            passage=passage.status(observer['release_stamp_s'])))

    def _follow_passage_mapped(self,now):
        from navigation.planning.inputs import association_status
        if (self.scene is None or not self.rows or
                association_status(self.scene,self.asset,self.reference.planning,now=now)):
            return None
        geometry=self.controller.geometry
        return agent_mapped_pose(self.scene,self.rows[-1],geometry,now,
                                 self.reference.planning['max_association_age_s'],self.clock_domain)

    def _resume_follow_passage(self,value):
        from interfaces.runtime import source_stamp_ns

        passage=self.follow_passage
        handle=value['handle']
        observer=value['observer']
        self.commands.retire_follow_observer(observer['handle'])
        if passage is None or passage.phase!='observing' or self.follow.handle!=observer['handle']:
            self.commands.follow_failed(handle)
            return
        with self.lock:
            self.follow.handle=handle
        clock=self.clock
        now=clock['clock_s']+(time.monotonic()-clock['clock_mono'])*clock['clock_rate']
        mapped=self._follow_passage_mapped(now)
        if (mapped is None or observer['context']!=(self.clock_domain,mapped['local_identity'],
                mapped['map_binding'],self.environment_epoch) or
                not passage.exit_reached(mapped,self.controller.geometry) or not self.commands.follow_owner_valid(handle)):
            self._fail_follow_passage('follow_passage_exit_context_changed')
            return
        with self.lock:
            passage.verify_measured(self.follow,self.scene,now)
            direct=passage.direct_reference(handle)
            measured=passage.measured_resume()
            passage.phase='resume_guard'
            passage.observer=None
        self.follow_decision.stop()
        reference=passage.intent['reference']
        activation=((self.clock_domain,tuple(mapped['local_identity'])),source_stamp_ns(now))
        with self.lock:
            continuing=direct is not None or measured is not None
            if continuing:
                try:
                    if direct is not None:
                        self.follow.resume_reid_passage(handle,direct,self.scene,now=now)
                    else:
                        self.follow.resume_measured_passage(handle,measured,self.scene,now=now)
                except (ValueError,KeyError,TypeError):
                    self.follow.clear()
                    self.follow.handle=handle
                    passage.lose_continuity()
                    continuing=False
            self.follow.reid_reference_id=reference['reference_id']
            self.follow.reid_activation=activation
        self.follow_decision.begin(handle,passage.intent['target_description'],reference=reference,
                                   crop=passage.crop,reid_activation=activation)
        self.follow_pending=None if continuing else dict(handle=handle,intent=passage.intent)
        self.commands.agent_state.publish_follow(dict(status='starting',handle=handle,reason=None,
            passage=passage.status(now),same_track_resume=continuing))

    def _passage_takeover_pending(self, handle):
        # Either process may observe the joystick edge first. The inbox checks
        # the chassis, task ownership and map pose before switching to observation.
        if self.commands.follow_observer_state(handle)=='observing':
            return True
        try:
            self.commands.agent_follow('takeover',dict(call_id=handle['call_id']),live=True)
        except (ValueError,RuntimeError):
            return False
        return True

    def _update_follow_passage_idle(self,passage,handle,worker,now):
        from decision.agent.passage_site import passage_waiting_area, passage_waiting_pose

        waiting_to_stop=passage.phase in ('stopping','ready')
        if waiting_to_stop:
            if not self.commands.follow_owner_valid(handle):
                if self._passage_takeover_pending(handle):
                    return
                raise ValueError('follow_passage_owner_lost')
        else:
            observer_state=self.commands.follow_observer_state(handle)
            if observer_state=='resuming':
                return
            if observer_state!='observing':
                raise ValueError('follow_passage_observer_heartbeat_lost')

        state=self.commands.agent_state.snapshot()
        control=state.get('control') or {}
        mapped=self._follow_passage_mapped(now)
        if waiting_to_stop:
            outcome=worker.poll()
            if outcome is not None and outcome.get('local') is not None:
                with self.lock:
                    try:
                        action=self.follow.apply_reid(handle,outcome['local'],self.scene,now=now)
                    except (ValueError,KeyError,TypeError):
                        self.follow.reid_camera_state='awaiting_image'
                    else:
                        if action.get('operation') in ('wait','stop'):
                            self.follow.reid_camera_state='awaiting_image'
            passage.phase='stopping'
            if mapped is not None and self.commands.passage_stopped(state,control):
                pose=mapped['pose']
                area=passage_waiting_area(passage.site,pose,passage.exit_side)
                if passage_waiting_pose(passage.site,area,pose,self.controller.geometry,minimum_clearance_m=.20):
                    passage.phase='ready'
            self.commands.agent_state.publish_follow(dict(status='running',handle=handle,reason='follow_passage_waiting',
                passage=passage.status(now)))
            return
        observer=passage.observer
        clock,local_identity,map_binding,environment_epoch=observer['context']
        row=self.rows[-1] if self.rows else None
        if (self.clock_domain!=clock or self.environment_epoch!=environment_epoch or
                row is not None and [row.get(k) for k in ('session_id','generation','frame_id')]!=local_identity):
            raise ValueError('follow_passage_observation_context_changed')
        prior=(self.scene.record.get('prior') or {}) if self.scene is not None else {}
        if prior.get('valid') and any(prior.get(k)!=v for k,v in map_binding.items()):
            raise ValueError('follow_passage_observation_context_changed')
        chassis=self.session.status().get('chassis') or {}
        if (chassis.get('reason') in ('emergency_stop','manual_override') or
                chassis.get('state') in ('fault','latched')):
            raise ValueError('follow_passage_chassis_interrupted')
        if mapped is None:
            with self.lock:
                passage.lose_continuity()
                passage.exit_stop_stamp_s=None
                passage.exit_stop_revision=None
            worker.poll()
            self.commands.agent_state.publish_follow(dict(status='observing_passage',handle=handle,
                reason='follow_passage_observation_unavailable',passage=passage.status(now)))
            return
        if (mapped['local_identity'],mapped['map_binding'])!=(local_identity,map_binding):
            raise ValueError('follow_passage_observation_context_changed')
        observing_exit=passage.exit_reached(mapped,self.controller.geometry)
        revision=chassis.get('arm_revision')
        if (not observing_exit or not chassis.get('status_fresh') or type(revision) is not int or
                chassis.get('state')=='disarmed' or passage.exit_stop_revision is None or
                revision!=passage.exit_stop_revision+1):
            passage.exit_stop_stamp_s=passage.exit_stop_revision=None
        if (observing_exit and chassis.get('state')=='disarmed' and chassis.get('status_fresh') and
                type(revision) is int and revision>observer['release_arm_revision'] and
                self.commands.passage_stopped(state,control) and
                passage.exit_reached(control['agent_mapped_pose'],self.controller.geometry)):
            passage.exit_stop_stamp_s=control['idle_feedback']['stamp_s']
            passage.exit_stop_revision=revision
        with self.lock:
            passage.verify_measured(self.follow,self.scene,now)
            outcome=worker.poll()
            if outcome is not None:
                try:
                    if outcome.get('error') or outcome['handle']!=handle:
                        raise ValueError('follow_passage_observation_unavailable')
                    passage.accept_observation(outcome['local'],self.follow,self.scene,now)
                except (ValueError,KeyError,TypeError):
                    passage.lose_continuity()
        self.commands.agent_state.publish_follow(dict(status='observing_passage',handle=handle,reason=None,
            passage=passage.status(now)))

    def _follow_inputs(self, scene):
        import numpy as np
        from navigation.planning.inputs import association_status, navigation_grid
        if scene is None or self.asset is None or association_status(scene,self.asset,self.reference.planning):
            raise ValueError('follow_search_map_unavailable')
        record=scene.record
        local=np.asarray(record['localization']['world_from_lidar'],dtype=float)
        transform=np.asarray(record['prior']['map_from_local'],dtype=float)
        geometry=self.controller.controller.geometry.base
        return dict(stamp_s=record['as_of'],clock_domain=record['clock_domain'],scene=scene,
            geometry=geometry,global_grid=navigation_grid(self.asset),local_pose=geometry.pose(local),
            pose=geometry.pose(transform@local))

    def _pause_follow(self, handle):
        self.follow_target=None
        target=self.commands.pause_follow(handle)
        self.follow.revision_floor=max(self.follow.revision_floor,target['goal_revision'])
        passage=getattr(self,'follow_passage',None)
        if passage is not None:
            passage.retire_motion(target['goal_revision'])
        if self.request is not None and self.request.get('request_id')==handle['call_id']:
            self.reference.cancel(self.request);self.request=None;self.controller.controller.clear()
        self.cancelled_request=target

    def _renew_supported_follow(self, scene, now):
        """Bridge only a still-active, unchanged target between two DWA ticks."""
        from navigation.planning.inputs import association_status, scene_status
        key,previous=self.last_follow_pair
        follow=self.follow
        policy=follow.policy
        last=follow.last_evidence
        if (self.follow_target!=key or policy is None or not last or not self.request or
                'valid_until_s' not in self.request or not follow.handle or follow.handle['call_id']!=key[0] or
                follow.reid_intent!='tracking_3d' or follow.reid_motion_paused or follow.reid_track_lost or
                follow.reid_track_conflict or follow.reid_camera_state=='conflict' or
                key[1:]!=(policy.target,policy.tracked_generation) or
                len(previous['goal'])!=2 or previous['valid_until_s']<=now):
            return
        if (dict(previous,valid_until_s=self.request['valid_until_s'])!=self.request and
                not self.reference.retains_follow_goal(previous,self.request,key,now)):
            return
        cfg=follow.planning
        with self.lock:
            if self.pending[0] is not scene or self.environment_fault or not follow.history.rows:return
            row=follow.history.rows[-1]
            if row['scene_binding']!=scene.record['input_fingerprint']:return
            try:
                if scene_status(scene,now,self.clock_domain,cfg,check_navigation=False):return
                if self.asset is not None and (self.rows[-1].get('status')!='PRIOR_ASSOCIATED' or
                        association_status(scene,self.asset,cfg,now=now) or row['map_identity']!=follow.reid_map_identity):
                    return
                _,stamp=follow._check_reid_track(policy.track_scene_binding,policy.target,
                    policy.tracked_generation,scene,now=now,continuing=True)
            except (ValueError,KeyError,TypeError):
                return
            if (stamp is None or stamp<=last['stamp_s'] or
                    math.dist(last['position_xy_m'],row['observations'][policy.target][0])>=policy.update_distance):
                return
        deadline=min(scene.record['as_of']+cfg['max_geometry_age_s'],
                     stamp+min(cfg['people']['max_observation_age_s'],cfg['people']['max_track_age_s']))
        if deadline>previous['valid_until_s']:
            renewed=dict(previous,valid_until_s=deadline)
            if self.commands.follow_goal(follow.handle,renewed):
                self.last_follow_pair=(key,renewed)
                if self.metrics.trace_path is not None:
                    self.metrics.trace('follow_renewed',measurement_stamp_s=scene.record['as_of'],
                        old_remaining_ms=1000*(previous['valid_until_s']-now),
                        goal_revision=previous['goal_revision'],pending_revision=self.request['goal_revision'])

    def _suspend_follow(self, handle, reason):
        self.last_follow_pair=None
        try:
            self._hold_follow_motion(handle)
        except ValueError:
            # Ownership already changed. Never pause the new owner's request.
            return
        self.commands.agent_state.publish_follow(dict(status='searching',handle=handle,reason=reason))

    def _recover_follow_support(self, now):
        """Keep a verified OSNet track, never the cancelled movement command."""
        from interfaces.runtime import source_stamp_ns
        follow=self.follow
        if self.follow_decision.backend=='reid' and self.follow_passage is None:
            with self.lock:
                if follow.can_resume_track(self.scene,now):
                    return
        handle,reference=follow.handle,follow.reid_reference_id
        self._suspend_follow(handle,'follow_reacquiring')
        floor=follow.revision_floor
        if self.follow_passage is not None:
            self.follow_passage.local_goal_binding=self.follow_passage.mapped_goal=None
        self.follow_decision.interrupt_reid()
        with self.lock:
            follow.clear()
            follow.history.rows.clear()
            follow.handle,follow.reid_reference_id,follow.revision_floor=handle,reference,floor
            follow.reid_activation=((self.clock_domain,tuple(self.rows[-1][k] for k in
                ('session_id','generation','frame_id'))),source_stamp_ns(now))
            follow.reid_stamp_ns=follow.reid_activation[1]

    def _hold_follow_motion(self, handle):
        if getattr(self,'follow_target',None) is not None or (self.request is not None and
                                               self.request.get('request_id')==handle['call_id']):
            self._pause_follow(handle)
            self.follow.reid_motion_paused=True

    def _update_follow(self, now):
        worker=getattr(self,'follow_decision',None)
        pending=self.follow_pending
        handle=pending['handle'] if pending is not None else self.follow.handle
        if handle is None:return
        local=getattr(worker,'backend',None)=='reid'
        search_reason=None
        try:
            passage=getattr(self,'follow_passage',None)
            if passage is not None and passage.phase in ('stopping','ready','observing'):
                self._update_follow_passage_idle(passage,handle,worker,now)
                return
            if not self.commands.follow_owner_valid(handle):
                if passage is not None and passage.phase=='approach' and self._passage_takeover_pending(handle):
                    return
                raise ValueError('follow_owner_arming_or_agent_heartbeat_lost')
            if worker is None:raise ValueError('follow_t2_worker_unavailable')
            paused=self.commands.follow_motion_paused(handle)
            if paused or self.follow.search_started and self.follow.reid_motion_paused:
                self._hold_follow_motion(handle)
            mapped=None
            if passage is not None and passage.phase!='completed':
                mapped=self._follow_passage_mapped(now)
                passage.update_proximity(mapped,self.controller.geometry)
            outcome=worker.poll()
            action=None
            track_was_lost=self.follow.reid_track_lost
            previous_conflict=self.follow.reid_track_conflict
            if outcome is not None:
                if outcome.get('handle')!=handle:raise ValueError('follow_t2_handle_changed')
                if outcome.get('transient'):
                    search_reason=outcome.get('reason',outcome['error'])
                    self.record('reference',dict(event='follow_t2_input_unavailable',reason=search_reason))
                    outcome=None
                elif outcome.get('error'):raise ValueError('follow_t2_'+outcome.get('reason',outcome['error']))
            if outcome is not None and local:
                evidence=outcome['local'];source=evidence['source']
                self.record('reference',dict(event='follow_t2_result',backend='reid',request_binding=evidence['binding'],
                    source_stamp_s=source['stamp_s'],rgb_stamp_ns=source['rgb_stamp_ns'],
                    scene_binding=source['scene_binding'],candidate_binding=source['binding'],
                    reid_model=evidence.get('reid_model'),reid_model_sha256=evidence['reid_model_sha256'],
                    selection=evidence['decision'],camera_state=evidence['camera_state'],timing=outcome['timing']))
                try:
                    with self.lock:action=self.follow.apply_reid(handle,evidence,self.scene,now=now)
                except (ValueError,KeyError,TypeError) as error:
                    search_reason=str(error)
                    if search_reason not in ('follow_reid_source_invalid_or_expired','follow_reid_source_history_unavailable'):
                        action=dict(operation='wait',reason=search_reason)
                        worker.interrupt_reid()
                    self.record('reference',dict(event='follow_t2_rejected',reason=search_reason,
                        request_binding=evidence['binding'],source_stamp_s=source['stamp_s'],apply_stamp_s=now))
                self.metrics.trace('t2_result_applied',measurement_stamp_s=source['stamp_s'],
                                   apply_stamp_s=now,accepted=search_reason is None,reason=search_reason)
            elif outcome is not None:
                result=outcome['result'];prepared=outcome['prepared']
                self.record('reference',dict(event='follow_t2_result',request_binding=prepared['binding'],
                    backend=result.get('backend','dspark'),
                    transport_request_binding=result.get('transport_request_binding'),
                    source_stamp_s=prepared['source_stamp_s'],raw_content=result.get('raw_content'),
                    selection=result.get('selection'),
                    clock_domain=prepared['clock_domain'],scene_binding=prepared['scene_binding'],
                    window_binding=prepared['window_binding'],observation_binding=prepared['observation_binding'],
                    choices=copy.deepcopy(prepared['choices']),images=copy.deepcopy(outcome['window']['images']),
                    status=result.get('status'),reported_status=result.get('reported_status'),
                    result_request_binding=result.get('request_binding'),
                    reason=result.get('reason'),timing=result.get('timing')))
                try:
                    if result.get('status')=='complete':
                        with self.lock:
                            action=self.follow.apply_t2(handle,prepared,result,outcome['window'],self.scene,now=now)
                    else:
                        search_reason=result.get('reason','follow_t2_result_unavailable')
                        self.follow.reid_pending_visual=None
                except ValueError as error:
                    self.follow.reid_pending_visual=None
                    self.metrics.trace('t2_result_applied',measurement_stamp_s=prepared['source_stamp_s'],
                                       apply_stamp_s=now,accepted=False,reason=str(error))
                    self.record('reference',dict(event='follow_t2_rejected',reason=str(error),
                        request_binding=prepared['binding'],source_stamp_s=prepared['source_stamp_s'],apply_stamp_s=now,
                        current_scene_stamp_s=None if self.scene is None else self.scene.record['as_of']))
                else:
                    self.metrics.trace('t2_result_applied',measurement_stamp_s=prepared['source_stamp_s'],
                                       apply_stamp_s=now,accepted=search_reason is None,reason=search_reason)
            if action is None or action['operation']=='continue':
                action=None
                if self.follow.policy is not None:
                    with self.lock:
                        action=self.follow.update_reid(self.scene,now=now)
            if local and (not track_was_lost and self.follow.reid_track_lost or
                          previous_conflict is None and self.follow.reid_track_conflict is not None):
                worker.interrupt_reid()
            if (passage is not None and passage.guard_active and action is not None and
                    (action.get('phase')=='manual_search' or
                     action.get('phase')=='approaching_last_goal' and passage.phase!='resume_guard')):
                action=dict(operation='wait',reason='follow_passage_waiting')
            if action is not None and action['operation']=='plan':
                self.follow_pending=None
                request=action['request']
                if not paused and passage is not None and passage.guard_active:
                    if mapped is None:
                        request=None
                    else:
                        from navigation.planning.inputs import navigation_grid
                        request=passage.guard(request,self.scene,self.asset,self.controller.geometry,mapped,
                                              navigation_grid(self.asset))
                    if request is None:
                        self._hold_follow_motion(handle)
                        self.commands.agent_state.publish_follow(dict(status='running',handle=handle,
                            reason='follow_passage_waiting',passage=passage.status(now)))
                        return
                target=(handle['call_id'],tuple(action['target_identity']),action.get('target_generation'))
                if passage is not None:
                    request=passage.bind_motion(request,self.follow.revision_floor)
                    self.follow.revision_floor=max(self.follow.revision_floor,request['goal_revision'])
                if not paused:
                    self.follow_target=target
                    if getattr(self,'manual_follow',False):
                        self._publish_follow_preview(handle,request)
                    else:
                        self.request=request
                status=dict(status='running',handle=handle,target_identity=action['target_identity'],
                            target_generation=action.get('target_generation'),reason=action.get('reason'))
                if local:
                    status['visual_stamp_ns']=self.follow.reid_last_evidence['rgb_stamp_ns']
                    status['search_pose']=self.follow.search_status()
                else:
                    reference=self.follow.reference
                    status['vlm_confirmation']=dict(call_id=handle['call_id'],
                        target_identity=reference['track']['identity'],
                        target_generation=reference['track']['lifecycle_generation'],
                        **{key:reference[key] for key in ('scene_binding','rgb_stamp_ns',
                                                        'rgb_pixel_sha256','t2_request_binding')})
                status['phase']=action.get('phase')
                if action.get('target_motion') is not None:
                    motion=status['target_motion']=action['target_motion']
                    if motion['stopped'] and passage is None and getattr(self.reference,'current',None) is not None:
                        endpoint=self.reference.adjusted_follow_endpoint(request,target,self.scene,self.asset,now)
                        if endpoint is not None:
                            pose=self.follow.geometry.pose(self.scene.record['localization']['world_from_lidar'])
                            motion['adjusted_goal_distance_m']=math.dist(pose[:2],endpoint)
                            motion['goal_adjustment_m']=math.dist(request['goal'][:2],endpoint)
                if passage is not None:status['passage']=passage.status(now)
                if paused:status.update(motion_paused=True,reason='follow_motion_paused')
                self.commands.agent_state.publish_follow(status)
                if not local and outcome is not None:
                    worker.publish_confirmed_vlm(outcome,status['vlm_confirmation'])
                return
            if action is not None:
                search_reason=action.get('reason')
                if self.metrics.trace_path is not None:
                    self.metrics.trace('follow_hold',reason=search_reason,now=now,
                        measurement_stamp_s=None if self.scene is None else self.scene.record['as_of'])
                self._hold_follow_motion(handle)
            status='starting' if pending is not None else 'searching'
            report=dict(status=status,handle=handle,reason=search_reason,last_evidence=self.follow_context()['last'])
            if local and self.follow.request is not None:
                report['search_pose']=self.follow.search_status()
                if report['search_pose']['state']=='active':
                    report['search_pose']['state']='paused'
            if passage is not None:report['passage']=passage.status(now)
            if paused:report.update(motion_paused=True,reason='follow_motion_paused')
            self.commands.agent_state.publish_follow(report)
        except (ValueError,KeyError,TypeError) as error:
            if getattr(self,'follow_passage',None) is not None:
                self._fail_follow_passage(str(error))
                return
            self.follow_target=None
            reason=str(error)
            stop=self.commands.follow_failed(handle,recoverable=True)
            target=None if stop is None else stop['target']
            last_evidence=self.follow_context()['last']
            if self.request is not None and self.request.get('request_id')==handle['call_id']:
                self.reference.cancel(self.request);self.request=None;self.controller.controller.clear()
            if target is not None:self.cancelled_request=target
            if worker is not None:worker.stop()
            with self.lock:self.follow.clear()
            self.follow_pending=None
            self.commands.agent_state.publish_follow(dict(status='failed' if target is not None else 'preempted',
                handle=handle,reason=reason,cancelled_request=target,last_evidence=last_evidence,
                joystick_stamp_s=now if stop and stop.get('joystick') else None,
                recovery_available=False))

    def _publish_follow_preview(self,handle,request):
        import numpy as np
        inputs=self._follow_inputs(self.scene)
        scene=self.scene.record
        target=request['goal']
        if request['mode']=='local':
            if request['frame_id']!=scene['frame_id'] or request.get('local_identity')!=[scene[k] for k in ('session_id','generation','frame_id')]:
                raise ValueError('follow_preview_localization_changed')
            matrix=np.asarray(scene['prior']['map_from_local'])
            xy=(matrix @ [target[0],target[1],0.,1.])[:2].tolist()
            target=xy if len(target)==2 else xy+[target[2]+math.atan2(matrix[1,0],matrix[0,0])]
        preview=dict(request,mode='mapped',frame_id=inputs['global_grid'].metadata['frame_id'],
                     map_snapshot_id=self.asset.manifest['snapshot_id'],goal=target)
        self.commands.follow_preview(handle,preview)
        return preview

    def close(self):
        self.done.set();self.worker.join(timeout=10)
        if self.worker.is_alive():raise RuntimeError('Control loop did not stop')
        if self.error:raise RuntimeError('Control loop failed: '+self.error)
        return self.count
