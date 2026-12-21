"""Control-thread follow orchestration; it never commands a chassis directly."""
import copy
import math
from collections import deque

from navigation.tasks import FollowTrackHistory, TaskPolicy


def target_motion(rows, identity, generation, visual_stamp_s, now, max_gap_s, *, through=None):
    """Count measured intervals only, allowing short same-track prediction gaps."""
    if not rows or visual_stamp_s is None or not 0 <= now-visual_stamp_s <= 3.:
        return None
    key=tuple(identity)
    latest=rows[-1] if through is None else through
    end=latest['people_stamp_s']
    if end is None or not 0 <= now-end < max_gap_s:
        return None
    samples=[]
    interrupted=False
    for row in reversed(rows):
        if not samples and row is not latest:continue
        stamp=row['people_stamp_s']
        track=row['tracks'].get(key)
        if (stamp is None or end-stamp>2. or row['map_identity']!=latest['map_identity'] or
                not track or track[0]!=generation):
            break
        if track[1]=='predicted' and samples:
            interrupted=True
            continue
        if track[1]!='observed' or key not in row['observations']:break
        if samples:
            gap=samples[-1][0]-stamp
            if gap<0 or gap>max_gap_s:break
            if gap==0:continue
        xy,velocity=row['observations'][key]
        if velocity is None or not all(math.isfinite(x) for x in (*xy,*velocity)):break
        samples.append((stamp,xy,math.hypot(*velocity),interrupted))
        interrupted=False
    if len(samples)<2:return None
    _,current,speed,_=samples[0]
    still=0.
    previous=end
    for stamp,xy,v,interrupted in samples:
        if v>.20 or math.dist(xy,current)>.18:break
        if not interrupted:still+=previous-stamp
        previous=stamp
    return dict(target_identity=list(key),target_generation=generation,stamp_s=end,
                visual_stamp_s=visual_stamp_s,window_s=end-samples[-1][0],speed_mps=speed,
                displacement_m=math.dist(current,samples[-1][1]),stationary_s=still,stopped=still>=1.5-1e-9)


class FollowRunner:
    def __init__(self, planning, geometry):
        self.planning,self.geometry=planning,geometry
        self.history=FollowTrackHistory(planning)
        self.trace=deque(maxlen=30)
        self.policy=None
        self.clear()

    @property
    def search_started(self):
        return self.reid_intent=='manual_search'

    def set_search_pose(self, pose):
        """A single operator hint lives only for this follow and one loss episode."""
        if self.search_started:
            self.reid_motion_paused=True
        self.search_pose=pose

    def search_status(self):
        if self.search_pose is None:
            return dict(state='cancelled' if self.search_started else 'empty')
        return dict(state='active' if self.search_started else 'standby',goal=self.search_pose['goal'])

    def observe(self, scene):
        if scene is None:
            self.history.rows.clear()
        else:
            self.history.add(scene)

    def start(self, handle, reference, scene, *, now, visual_hold_s=None):
        if self.policy is not None:raise ValueError('follow_already_active')
        if (not isinstance(handle,dict) or not isinstance(reference,dict) or
                handle.get('task_id')!=reference.get('task_id') or
                handle.get('plan_revision')!=reference.get('task_revision') or
                handle.get('goal_id')!=reference.get('goal_id') or
                not isinstance(handle.get('call_id'),str) or not handle['call_id']):
            raise ValueError('follow_handle_reference_mismatch')
        if scene is None:raise ValueError('follow_scene_unavailable')
        policy=TaskPolicy(handle['task_id'],'follow',self.planning,self.geometry,occlusion_hold_s=visual_hold_s)
        policy.revision=self.revision_floor
        result=policy.start_continuous_follow(reference,scene,self.history,now=now)
        if result['operation']!='plan':raise ValueError(result['reason'])
        self.policy,self.handle,self.reference=policy,copy.deepcopy(handle),copy.deepcopy(reference)
        return self._translate(result,scene)

    def update(self, scene, *, now):
        if self.policy is None:return None
        if self.t2_active and not 0<=now-self.policy.last_visual<=self.policy.hold_s:
            self.policy.cancel()
            return dict(operation='stop',reason='follow_visual_confirmation_expired')
        if self.occluded_since is not None and now-self.occluded_since>self.policy.hold_s:
            self.policy.cancel()
            return dict(operation='stop',reason='follow_visual_occlusion_expired')
        if scene is None:
            self.policy.cancel()
            return dict(operation='stop',reason='follow_scene_unavailable')
        try:result=self.policy.update(scene,now=now,history=self.history)
        except (ValueError,KeyError,TypeError):
            self.policy.cancel()
            return dict(operation='stop',reason='follow_input_invalid')
        return self._translate(result,scene)

    def visual(self, value, scene, *, now):
        if self.policy is None or scene is None:raise ValueError('follow_not_active')
        if (value.get('identity')!=list(self.policy.target or ()) or value.get('state') not in ('visible','occluded')):
            raise ValueError('follow_visual_identity_mismatch')
        rows=list(self.history.rows)
        source=next((row for row in rows if row['scene_binding']==value.get('scene_binding')),None)
        rgb=value.get('rgb_stamp_s')
        if (source is None or type(rgb) not in (int,float) or
                not 0<=source['stamp_s']-rgb<=.15 or not 0<=now-rgb<=30.):
            raise ValueError('follow_visual_source_unavailable')
        self.history.continue_from(source['scene_binding'],self.policy.target,self.policy.tracked_generation,scene)
        if rgb<=self.policy.last_visual:raise ValueError('follow_visual_result_out_of_order')
        current=next((row for row in reversed(rows)
                      if row['scene_binding']==scene.record['input_fingerprint']),None)
        current_track=None if current is None else current['tracks'].get(self.policy.target)
        if (value['state']=='occluded' and current_track is not None and
                current_track[0]==self.policy.tracked_generation and current_track[1]=='observed' and
                current_track[2]>source['stamp_s'] and
                0<=now-self.policy.last_visual<=self.policy.hold_s):
            # This is not a fresh visual confirmation. Keep the prior deadline;
            # request a new visual judgment against the current image.
            return 'superseded'
        if value['state']=='visible':
            if self.occluded_since is not None and rgb<=self.occluded_since:raise ValueError('follow_visual_result_out_of_order')
            self.occluded_since=None;self.policy.last_visual=rgb
        elif self.occluded_since is None:
            self.occluded_since=rgb
        return 'accepted'

    def retarget(self, reference, scene, *, now, max_age_s=2.):
        """Switch only to a source-bound, continuously supported visual selection."""
        if self.policy is None or scene is None:raise ValueError('follow_not_active')
        if (not isinstance(reference,dict) or reference.get('task_id')!=self.handle['task_id'] or
                reference.get('task_revision')!=self.handle['plan_revision'] or
                reference.get('goal_id')!=self.handle['goal_id']):
            raise ValueError('follow_handle_reference_mismatch')
        rgb=reference.get('rgb_stamp_s')
        previous_rgb=self.policy.last_visual
        if (type(rgb) not in (int,float) or not 0<=now-rgb<=max_age_s or
                previous_rgb is not None and rgb<=previous_rgb):
            raise ValueError('follow_visual_result_expired_or_out_of_order')
        key,generation=self.history.validate(reference,scene,now=now)
        changed=self.policy.apply_validated_follow_reference(
            reference,key,generation,scene,self.history,reacquired=self.reid_track_lost)
        self.reference=copy.deepcopy(reference)
        self.occluded_since=None
        if changed:
            self.request=self.last_evidence=None
            self.trace.clear()

    def apply_t2(self, handle, prepared, result, window, scene, *, now, deadline_s=None):
        """Apply a VLM identity or visibility assessment to the current follow task."""
        from decision.vlm.t2.online import selected_reference
        from decision.vlm.t2.schema import parse_selection
        from decision.vlm.project_config import load_config
        from perception.environment.context import fingerprint
        from decision.vlm.annotation.rules import digest
        if deadline_s is None:deadline_s=load_config()['tasks']['follow']['decision_deadline_s']
        if (scene is None or not isinstance(handle,dict) or prepared.get('task')!=handle or
                prepared.get('binding')!=fingerprint({k:v for k,v in prepared.items() if k!='binding'}) or
                result.get('status')!='complete' or result.get('request_binding')!=prepared['binding'] or
                parse_selection(result.get('raw_content'),prepared.get('choices',{}))!=result.get('selection') or
                result.get('choice')!=prepared.get('choices',{}).get(result.get('selection')) or
                window.get('input_fingerprint')!=prepared.get('window_binding') or
                digest({k:v for k,v in window.items() if k!='input_fingerprint'})!=window.get('input_fingerprint') or
                window.get('scene',{}).get('input_fingerprint')!=prepared.get('scene_binding') or
                window.get('clock_domain')!=scene.record['clock_domain'] or
                not 0<=now-prepared.get('source_stamp_s',float('inf'))<=deadline_s):
            raise ValueError('follow_t2_result_invalid_or_expired')
        if self.handle is not None and self.handle!=handle:
            raise ValueError('follow_t2_handle_changed')
        observed_scene=window['scene']
        if [observed_scene[key] for key in ('session_id','generation','frame_id')]!=[
                scene.record[key] for key in ('session_id','generation','frame_id')]:
            raise ValueError('follow_t2_observation_context_changed')
        rgb_stamp=window['sources'][-1]['rgb_input']['rgb_stamp_ns']
        if self.reid_stamp_ns is not None and rgb_stamp<=self.reid_stamp_ns:
            return dict(operation='continue',reason='follow_t2_source_not_new')
        choice=result['choice']
        if choice['kind']=='person':
            ref=selected_reference(prepared,result,window,task_id=handle['task_id'],
                                   revision=handle['plan_revision'],goal_id=handle['goal_id'])
            track=ref['track']
            key=tuple(track['identity'])
            generation=track['lifecycle_generation']
            if self.policy is not None:
                self._current_reid_support(scene,now=now)
                if not self.reid_track_lost and (key,generation)!=(self.policy.target,self.policy.tracked_generation):
                    self.reid_stamp_ns=rgb_stamp
                    return self.update_reid(scene,now=now)
            map_identity,_=self._check_reid_track(ref['scene_binding'],key,generation,scene,now=now)
            row=next(row for row in self.history.rows if row['scene_binding']==ref['scene_binding'])
            if self.policy is not None and self.reid_track_lost:
                pending=self.reid_pending_visual
                continuous=False
                if (pending is not None and pending[:2]==(key,generation) and
                        0<prepared['source_stamp_s']-pending[2]<=deadline_s):
                    try:
                        self._check_reid_track(pending[3],key,generation,scene,now=now)
                    except ValueError:
                        pass
                    else:
                        continuous=True
                if not continuous:
                    self.reid_pending_visual=(key,generation,prepared['source_stamp_s'],ref['scene_binding'])
                    self.reid_stamp_ns=rgb_stamp
                    return self.update_reid(scene,now=now)
            if self.policy is None:
                self.start(handle,ref,scene,now=now)
            else:
                self.retarget(ref,scene,now=now,max_age_s=deadline_s)
            self.t2_active=True
            self.reid_track_lost=False
            self._accept_measured_reid(ref,map_identity,*row['observations'][key])
        elif choice['kind']=='observation':
            self.reid_pending_visual=None
            modes={'wait':'conflict','visual_only':'visual_only','lost':'unseen'}
            candidate=choice['candidate']['kind']
            if candidate not in modes:raise ValueError('follow_t2_observation_invalid')
            self.reid_camera_state=modes[candidate]
            if candidate=='visual_only':self.reid_camera_stamp_ns=rgb_stamp
        else:
            raise ValueError('follow_t2_choice_invalid')
        self.reid_stamp_ns=rgb_stamp
        if self.policy is None:return dict(operation='wait',reason='follow_t2_awaiting_confirmed_track')
        return self.update_reid(scene,now=now)

    def apply_reid(self, handle, evidence, scene, *, now):
        """Apply local evidence through the same 3D continuity and task policy checks."""
        from perception.environment.context import fingerprint
        from interfaces.runtime import source_stamp_ns
        from .follow_reid import bound, fresh_source, VISUAL_HOLD_S

        reference_id=evidence['reference_id']
        if (scene is None or not bound(evidence) or evidence['task']!=handle or
                self.handle!=handle or not isinstance(reference_id,str) or self.reid_reference_id!=reference_id):
            raise ValueError('follow_reid_task_evidence_invalid')
        source=evidence['source'];decision=evidence['decision']
        fresh_source(source,scene,self.history,now)
        stamp_ns=source['rgb_stamp_ns']
        if decision['rgb_stamp_ns']!=stamp_ns:
            raise ValueError('follow_reid_decision_source_mismatch')
        activation=self.reid_activation
        if activation is not None:
            scope=(source['clock_domain'],tuple(source['local_identity']))
            if scope!=activation[0] or stamp_ns<=activation[1]:
                return dict(operation='wait',reason='follow_reid_awaiting_new_source')
        if self.reid_stamp_ns is not None and stamp_ns<=self.reid_stamp_ns:
            return dict(operation='continue',reason='follow_reid_source_not_new')
        state=decision['status']
        if state in ('same','recovered'):
            item=next((item for item in source['candidates'] if item['id']==decision['candidate_id']),None)
            track=None if item is None else item['track']
            if (track is None or source['association_status']!='complete' or track['identity']!=decision['identity'] or
                    track['lifecycle_generation']!=decision['lifecycle_generation']):
                raise ValueError('follow_reid_person_evidence_invalid')
            key=tuple(track['identity'])
            generation=track['lifecycle_generation']
            same_track=self.policy is not None and (key,generation)==(self.policy.target,self.policy.tracked_generation)
            if self.policy is not None:
                lost=self.reid_track_lost
                self._current_reid_support(scene,now=now)
                if self.reid_track_lost and not lost:
                    self.reid_stamp_ns=stamp_ns
                    return self.update_reid(scene,now=now)
                if not same_track and not self.reid_track_lost:
                    self.reid_stamp_ns=stamp_ns
                    return self.update_reid(scene,now=now)
            if (not same_track or self.reid_track_lost) and (
                    state!='recovered' or
                    type(decision.get('confirmation_count')) is not int or
                    decision['confirmation_count']<2):
                raise ValueError('follow_reid_initial_confirmation_unavailable')
            if activation is not None and source_stamp_ns(track['support_stamp_s'])<=activation[1]:
                raise ValueError('follow_reid_initial_confirmation_unavailable')
            reference=dict(task_id=handle['task_id'],task_revision=handle['plan_revision'],goal_id=handle['goal_id'],
                track=track,reid_evidence_binding=evidence['binding'],
                **{key:source[key] for key in ('stamp_s','rgb_stamp_s','rgb_stamp_ns','clock_domain','local_identity','scene_binding')})
            reference['reference_id']=fingerprint(reference)
            self.reid_camera_stamp_ns=stamp_ns
            self.reid_camera_box=item['box']
            self.reid_camera_state='visual'
            self.reid_stamp_ns=stamp_ns
            try:
                map_identity,_=self._check_reid_track(source['scene_binding'],key,generation,scene,now=now)
            except ValueError as error:
                if self.policy is None:raise
                if str(error)=='follow_reid_track_position_inconsistent':
                    self.reid_track_conflict=str(error)
                return self.update_reid(scene,now=now)
            row=next(row for row in self.history.rows if row['scene_binding']==source['scene_binding'])
            position,velocity=row['observations'][key]
            if self.policy is None:
                self.start(handle,reference,scene,now=now,visual_hold_s=VISUAL_HOLD_S)
            else:
                self.retarget(reference,scene,now=now,max_age_s=VISUAL_HOLD_S)
            self.t2_active=True
            self.reid_track_lost=False
            self._accept_measured_reid(reference,map_identity,position,velocity)
            self.reid_stable_stamp_ns=stamp_ns if decision.get('stable_visual') else None
        elif state=='unconfirmed':
            if decision['reason']=='source_not_new':return dict(operation='continue',reason='follow_reid_source_not_new')
            camera_state=evidence['camera_state']
            if camera_state not in ('out_of_view','detector_dropout','visual_recheck','visual_only','conflict','unseen'):
                raise ValueError('follow_reid_camera_evidence_invalid')
            if camera_state=='visual_only':
                best=next((item for item in source['candidates'] if item['id']==decision['best_candidate_id']),None)
                if best is None or decision['reason'] not in ('appearance_without_track','awaiting_confirmation'):
                    raise ValueError('follow_reid_visual_only_evidence_invalid')
                self.reid_camera_box=best['box']
            if camera_state=='out_of_view':
                self.reid_camera_box=None
            if camera_state in ('out_of_view','visual_only','visual_recheck'):
                self.reid_camera_stamp_ns=stamp_ns
            self.reid_camera_state=camera_state
            if decision['reason']=='persistent_identity_conflict' and self.policy is not None and (
                    evidence.get('camera_track')==[list(self.policy.target),self.policy.tracked_generation]):
                self.reid_track_lost=True
                self.reid_track_conflict='follow_reid_identity_conflict'
        else:
            raise ValueError('follow_reid_decision_invalid')
        self.reid_stamp_ns=stamp_ns
        if self.policy is None:return dict(operation='wait',reason=decision['reason'])
        return self.update_reid(scene,now=now)

    def _accept_measured_reid(self,reference,map_identity,position,velocity):
        from perception.environment.context import fingerprint

        track=reference['track']
        stamp_ns=reference['rgb_stamp_ns']
        last=dict(identity=track['identity'],lifecycle_generation=track['lifecycle_generation'],
            stamp_s=track['support_stamp_s'],rgb_stamp_s=reference['rgb_stamp_s'],
            rgb_stamp_ns=stamp_ns,clock_domain=reference['clock_domain'],local_identity=reference['local_identity'],
            scene_binding=reference['scene_binding'],people_fingerprint=track['people_fingerprint'],
            position_xy_m=position,velocity_xy_mps=velocity)
        last['binding']=fingerprint(last)
        self.reid_last_evidence=copy.deepcopy(last)
        self.reid_track_conflict=self.reid_pending_visual=None
        self.reid_camera_stamp_ns=stamp_ns
        self.reid_camera_state='visual'
        self.reid_map_identity=map_identity

    def resume_reid_passage(self,handle,reference,scene,*,now):
        """Start a new motion policy from the verified person, with an empty goal trail."""
        from .follow_reid import VISUAL_HOLD_S

        key,generation=self.history.validate(reference,scene,now=now)
        binding=reference['scene_binding']
        map_identity,_=self._check_reid_track(binding,key,generation,scene,now=now)
        row=next(row for row in self.history.rows if row['scene_binding']==binding)
        position,velocity=row['observations'][key]
        self.start(handle,reference,scene,now=now,visual_hold_s=VISUAL_HOLD_S)
        self.t2_active=True
        self.reid_stamp_ns=reference['rgb_stamp_ns']
        self._accept_measured_reid(reference,map_identity,position,velocity)

    def resume_measured_passage(self,handle,proof,scene,*,now):
        """Continue an out-of-view track using its measured trail and original visual evidence."""
        from .follow_reid import VISUAL_HOLD_S, bound

        visual=proof['last_visual']
        stamp=proof['camera_stamp_ns']
        if (not bound(proof) or not bound(visual) or proof['camera_state']!='out_of_view' or
                not 0<=now-stamp/1_000_000_000<VISUAL_HOLD_S):
            raise ValueError('follow_passage_measured_resume_expired')
        target,generation=tuple(visual['identity']),visual['lifecycle_generation']
        map_identity,_=self._check_reid_track(proof['scene_binding'],target,generation,scene,now=now)
        policy=TaskPolicy(handle['task_id'],'follow',self.planning,self.geometry,occlusion_hold_s=VISUAL_HOLD_S)
        result=policy.start_measured_follow(scene,self.history,target=target,generation=generation,
                                            binding=proof['binding'],now=now)
        if result['operation']!='plan':
            raise ValueError(result['reason'])
        policy.last_visual=visual['rgb_stamp_s']
        self.handle,self.policy=copy.deepcopy(handle),policy
        self.t2_active=True
        self.reid_map_identity=map_identity
        self.reid_last_evidence=copy.deepcopy(visual)
        self.reid_stamp_ns=self.reid_camera_stamp_ns=stamp
        self.reid_camera_state='out_of_view'

    def reid_context(self):
        track=None if self.policy is None or self.policy.target is None else [
            list(self.policy.target),self.policy.tracked_generation]
        return dict(reid_track=track,reid_camera_box=copy.deepcopy(self.reid_camera_box),
                    reid_stable=(self.reid_camera_state=='visual' and self.reid_stable_stamp_ns is not None
                                 and self.reid_stable_stamp_ns==self.reid_camera_stamp_ns
                                 and not self.reid_track_lost and not self.reid_track_conflict),
                    reid_camera_stamp_ns=self.reid_camera_stamp_ns,reid_track_lost=self.reid_track_lost,
                    reid_last_position=None if self.last_evidence is None else self.last_evidence['position_xy_m'])

    def _check_reid_track(self,binding,key,generation,scene,*,now,continuing=False):
        from decision.osnet.reid import ReidPolicy

        limits=ReidPolicy()
        map_identity=self.reid_map_identity if self.policy is not None else None
        segment=self.history.check_measured(binding,key,generation,scene,
            position_slack_m=limits.position_slack_m,max_speed_mps=limits.max_person_speed_mps,
            continuing=continuing)
        for row in segment:
            if row['map_identity'] is None:continue
            if map_identity is not None and row['map_identity']!=map_identity:
                raise ValueError('follow_reid_map_changed')
            map_identity=row['map_identity']
        support_stamp=segment[-1]['people_stamp_s']
        if not 0<=now-support_stamp<self.planning['people']['max_observation_age_s']:
            raise ValueError('follow_reid_track_support_expired')
        if key not in segment[-1]['observations']:
            if not 0<=now-segment[0]['people_stamp_s']<self.planning['people']['max_track_age_s']:
                raise ValueError('follow_reid_track_support_expired')
            return map_identity,None
        return map_identity,support_stamp

    def can_resume_track(self, scene, now):
        """A map wait may interrupt motion without interrupting measured tracking."""
        policy=self.policy
        if (scene is None or not self.reid_map_identity or not self.last_evidence or
                policy is None or not policy.target or self.reid_intent!='tracking_3d' or
                self.reid_track_lost or self.reid_track_conflict or self.reid_camera_state=='conflict'):
            return False
        try:
            _,stamp=self._check_reid_track(policy.track_scene_binding,policy.target,
                policy.tracked_generation,scene,now=now,continuing=True)
            return stamp is not None and stamp>self.last_evidence['stamp_s']
        except (ValueError,KeyError,TypeError):
            return False

    def _current_reid_support(self, scene, *, now):
        if self.reid_track_lost:
            return None
        policy=self.policy
        try:
            self.reid_map_identity,support_stamp=self._check_reid_track(
                policy.track_scene_binding,policy.target,policy.tracked_generation,scene,now=now,continuing=True)
        except ValueError as error:
            self.reid_track_lost=True
            if str(error)=='follow_reid_track_position_inconsistent':
                self.reid_track_conflict=str(error)
            return None
        return support_stamp

    def update_reid(self, scene, *, now):
        """Use continuous 3D support or finish the last checked stand-off goal."""
        from navigation.planning.inputs import scene_status
        from navigation.tasks import identity
        from .follow_reid import VISUAL_HOLD_S

        policy=self.policy
        last=self.reid_last_evidence
        if scene is None or policy is None or last is None:
            return dict(operation='wait',reason='follow_reid_measured_support_unavailable')
        record=scene.record
        if identity(scene)!=last['local_identity'] or record['clock_domain']!=last['clock_domain']:
            self.reid_track_lost=True
            return dict(operation='wait',reason='follow_reid_scene_unavailable')
        issue=scene_status(scene,now,record['clock_domain'],self.planning,check_navigation=False)
        if issue:
            # Stop motion on a stale scene. The next fresh scene must still
            # prove every intervening track sample from the last accepted one.
            if issue!='geometry_future_or_stale' or now<record['as_of']:
                self.reid_track_lost=True
            return dict(operation='wait',reason='follow_reid_scene_unavailable')
        # The producer can enqueue a later scene while control owns this one.
        latest=next((row for row in reversed(self.history.rows)
                     if row['scene_binding']==record['input_fingerprint']),None)
        if (latest is None or
                self.reid_map_identity is not None and latest['map_identity']!=self.reid_map_identity):
            self.reid_track_lost=True
            return dict(operation='wait',reason='follow_reid_map_or_history_changed')
        if (policy.target in latest['tracks'] and not self.reid_track_lost and
                now-latest['people_stamp_s']>=self.planning['people']['max_observation_age_s']):
            return dict(operation='wait',reason='follow_reid_track_support_expired')
        support_stamp=self._current_reid_support(scene,now=now)
        if support_stamp is not None:
            action=self._translate(policy.update(scene,now=now,history=self.history),scene)
            if action['operation']=='plan':
                if self.search_started:
                    self.search_pose=None
                action['request']['valid_until_s']=min(action['request']['valid_until_s'],
                    support_stamp+self.planning['people']['max_observation_age_s'])
                if (self.reid_camera_state!='conflict' and self.reid_track_conflict is None and
                        tuple(last['identity'])==policy.target and last['lifecycle_generation']==policy.tracked_generation):
                    action['target_motion']=target_motion(self.history.rows,policy.target,policy.tracked_generation,
                        last['rgb_stamp_s'],now,self.planning['people']['max_observation_age_s'],through=latest)
                    if action['target_motion'] is not None:
                        pose=self.geometry.pose(record['localization']['world_from_lidar'])
                        person=latest['observations'][policy.target][0]
                        action['target_motion'].update(
                            follow_goal_distance_m=math.dist(pose[:2],action['request']['goal'][:2]),
                            person_distance_m=math.dist(pose[:2],person),
                            follow_distance_m=policy.distance)
                return self._reid_motion(action,'tracking_3d')
            return action
        if self.reid_track_conflict is None and self.reid_camera_state=='conflict':
            self.reid_track_lost=True
            self.reid_track_conflict='follow_reid_pedestrian_occlusion'
        if self.reid_track_conflict is not None:
            return dict(operation='wait',reason=self.reid_track_conflict)
        if self.request is None:
            return dict(operation='wait',reason='follow_reid_no_previous_goal')
        if not self.reid_track_lost:
            # Keep the measured anchor and revision. Never project a predicted
            # position into a new goal or count it as evidence of a stopped person.
            request=dict(self.request,valid_until_s=min(record['as_of']+self.planning['max_geometry_age_s'],
                latest['tracks'][policy.target][2]+self.planning['people']['max_track_age_s']))
            return dict(operation='plan',request=request,target_identity=list(policy.target),
                        target_generation=policy.tracked_generation,phase='holding_prediction',
                        reason='follow_reid_holding_prediction')
        visual=self.reid_camera_state in ('visual','visual_only','visual_recheck') and (
            self.reid_camera_stamp_ns is not None and 0<=now-self.reid_camera_stamp_ns/1e9<VISUAL_HOLD_S)
        if self.search_started and (self.search_pose is None or visual):
            return dict(operation='wait',reason='follow_search_cancelled' if self.search_pose is None
                        else 'follow_search_waiting_for_track')
        # The fixed request uses a fresh navigation lease, without refreshing person evidence.
        request=dict(self.request,valid_until_s=record['as_of']+self.planning['max_geometry_age_s'])
        if self.reid_intent=='tracking_3d':
            # The measured 3D track can outlive the last visual confirmation.
            measured = self.last_evidence
            if (measured is None or measured['identity'] != last['identity'] or
                    measured['lifecycle_generation'] != last['lifecycle_generation'] or
                    measured['stamp_s'] < last['stamp_s']):
                measured = last
            x, y = request['goal'][:2]
            px, py = measured['position_xy_m']
            distance=math.hypot(px - x, py - y)
            if distance > 1e-6:
                request['goal'] = [x, y, math.atan2(py - y, px - x)]
                request['follow_face_distance_m']=distance
            request['allow_follow_goal_adjustment']='follow_face_distance_m' in request
        action=dict(operation='plan',request=request,target_identity=last['identity'],
                    target_generation=last['lifecycle_generation'])
        if not visual and self.search_pose is not None:
            # Keep the last measured stand-off request separate from the operator's pose.
            request.pop('follow_face_distance_m',None)
            request['allow_follow_goal_adjustment']=False
            action=self._reid_motion(action,'manual_search')
            action['request'].update(self.search_pose)
            action['request']['manual_follow_search']=True
            return action
        return self._reid_motion(action,'holding_visual_goal' if visual else 'approaching_last_goal')

    def _reid_motion(self, action, phase):
        request=action['request']
        # Visual-only and total loss share one fixed endpoint. A pause
        # preserves the last intent so cancelling a search never backtracks.
        intent=phase if phase in ('tracking_3d','manual_search') else 'fixed'
        if self.reid_motion_paused or (self.reid_intent is not None and intent!=self.reid_intent):
            revision=max(self.revision_floor,self.policy.revision)+1
            self.policy.revision=self.revision_floor=request['goal_revision']=revision
            if self.policy.request is not None:self.policy.request['goal_revision']=revision
            self.reid_motion_paused=False
        self.reid_intent=intent
        self.request=copy.deepcopy(request)
        return dict(action,reason='follow_reid_'+phase,phase=phase)

    def _translate(self, result, scene):
        if result['operation']!='plan':return result
        from navigation.planning.people import PeopleModel,stable_identity
        from perception.environment.context import fingerprint
        model=PeopleModel(scene,self.planning['people']);data=scene.record['people']['data']
        key=tuple(result['target_identity'])
        raw=next((t for t in data['tracks'] if stable_identity(data,t)==key),None)
        if (raw is not None and raw.get('state')=='observed' and raw.get('confirmed') and key in model.ids and
                abs(data['stamp_s']-raw['last_observed_stamp_s'])<=1e-6):
            track=model.tracks[model.ids.index(key)]
            if not self.trace or self.trace[-1]['stamp_s']!=raw['last_observed_stamp_s']:
                self.trace.append(dict(stamp_s=raw['last_observed_stamp_s'],position_xy_m=track['xy'].tolist()))
            evidence=dict(identity=list(key),lifecycle_generation=raw['lifecycle_generation'],
                stamp_s=raw['last_observed_stamp_s'],clock_domain=scene.record['clock_domain'],
                local_identity=[scene.record[k] for k in ('session_id','generation','frame_id')],
                scene_binding=scene.record['input_fingerprint'],people_fingerprint=data['input_fingerprint'],
                position_xy_m=track['xy'].tolist(),velocity_xy_mps=None if track['velocity'] is None else track['velocity'].tolist(),
                recent_trace=copy.deepcopy(list(self.trace)))
            evidence['binding']=fingerprint(evidence);self.last_evidence=evidence
        request=copy.deepcopy(result['request'])
        # The changing local goal owns a separate internal revision namespace;
        # the agent's stable handle remains valid for cancellation and feedback.
        request['task_id']='follow:'+self.handle['call_id']
        request['request_id']=self.handle['call_id']
        self.request=request
        self.revision_floor=max(self.revision_floor,request['goal_revision'])
        return dict(operation='plan',request=copy.deepcopy(request),target_identity=result['target_identity'],
                    target_generation=self.policy.tracked_generation)

    def clear(self):
        if self.policy is not None:self.policy.cancel()
        self.policy=self.handle=self.reference=self.request=self.occluded_since=self.last_evidence=None
        self.t2_active=False
        self.reid_reference_id=self.reid_stamp_ns=None
        self.reid_activation=None
        self.reid_last_evidence=None
        self.reid_stable_stamp_ns=None
        self.reid_camera_stamp_ns=self.reid_camera_state=self.reid_camera_box=None
        self.reid_motion_paused=self.reid_track_lost=False
        self.reid_intent=None
        self.reid_track_conflict=self.reid_pending_visual=None
        self.reid_map_identity=None
        self.revision_floor=0
        self.search_pose=None
        self.trace.clear()
