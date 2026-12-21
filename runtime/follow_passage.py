"""Guard T2 requests and observe the person while the operator crosses a passage."""
import copy
import math

from decision.agent.passage_site import (
    passage_exit_reached, passage_follow_keepout, passage_follow_near,
    passage_follow_resume_goal_allowed, passage_follow_waiting_goal, passage_waiting_area, passage_waiting_pose,
)
from decision.osnet.reid import ReidPolicy
from navigation.planning.continuity import goal_binding
from perception.environment.context import fingerprint
from .follow_reid import VISUAL_HOLD_S, bound, fresh_source


class FollowPassage:
    def __init__(self, site, value):
        self.site=site
        self.intent=copy.deepcopy(value['intent'])
        self.crop=value['reference_crop']
        self.phase='approach'
        self.entry_side=None
        self.exit_side=self.intent['follow_passage'].get('exit_side')
        self.waiting_goal=None
        self.observer=None
        self.person=None
        self.measured_scene_binding=None
        self.camera_stamp_ns=None
        self.camera_state=None
        self.continuous=False
        self.confirmed=None
        self.exit_stop_stamp_s=None
        self.exit_stop_revision=None
        self.resume_goal_issued=False
        self.nearby=False
        self.local_goal_binding=None
        self.mapped_goal=None
        self.motion_binding=None
        self.motion_revision=0

    @property
    def guard_active(self):
        return (self.phase in ('stopping','ready','observing','resume_guard') or
                self.phase=='approach' and (self.nearby or self.waiting_goal is not None))

    def update_proximity(self,mapped,geometry):
        if mapped is None:
            return
        self.nearby=passage_follow_near(self.site,mapped['pose'],geometry)
        if self.phase=='approach' and not self.guard_active:
            self.entry_side=None
            self.exit_side=self.intent['follow_passage'].get('exit_side')

    def status(self, stamp):
        return dict(phase=self.phase,target_id=self.site.target_id,exit_side=self.exit_side,
            reference_id=self.intent['reference']['reference_id'],stamp_s=stamp,
            identity_continuous=self.continuous,exit_stop_stamp_s=self.exit_stop_stamp_s,
            exit_stop_revision=self.exit_stop_revision)

    def guard(self, request, scene, asset, geometry, mapped, grid):
        import numpy as np

        pose=mapped['pose']
        if not self.guard_active:
            return request
        if self.phase=='resume_guard' and self.resume_goal_issued and not self.nearby:
            self.phase='completed'
            return request
        incoming=goal_binding(request)
        if incoming!=self.local_goal_binding:
            from navigation.planning.planner import se2
            desired=np.asarray(request['goal'],dtype=float)
            world=np.asarray(scene.record['localization']['world_from_lidar'],dtype=float)
            local=geometry.pose(world)
            scene_map=geometry.pose(np.asarray(scene.record['prior']['map_from_local'],dtype=float) @ world)
            transform=se2(scene_map) @ np.linalg.inv(se2(local))
            goal=(transform @ [desired[0],desired[1],1.])[:2].tolist()
            if len(desired)==3:
                goal.append(float(desired[2])+math.atan2(transform[1,0],transform[0,0]))
            self.local_goal_binding=incoming
            self.mapped_goal=goal
        goal=self.mapped_goal
        if self.phase=='resume_guard':
            side=self.exit_side
            if not passage_follow_resume_goal_allowed(self.site,pose,goal,geometry,exit_side=side):
                return None
        else:
            if self.entry_side is None:
                area=passage_waiting_area(self.site,pose,self.exit_side)
                if area['status']!='available':
                    raise ValueError(area['reason'])
                self.entry_side=area['current_side']
                self.exit_side=next(side for side in self.site.exit_sides if side!=self.entry_side)
            side=self.entry_side
            checked=passage_follow_waiting_goal(self.site,pose,goal,geometry,entry_side=side)
            if checked is None:
                return None
            if checked!=goal and self.waiting_goal is None:
                self.waiting_goal=checked
            if self.waiting_goal is not None:
                goal=self.waiting_goal
                area=passage_waiting_area(self.site,pose,self.exit_side)
                # Once the person leads to the strip, any valid approach
                # pose suffices. The control loop must still prove a stop.
                if (area.get('current_side')==side and
                        passage_waiting_pose(self.site,area,pose,geometry)):
                    self.phase='stopping'
                    return None
        segment=passage_follow_keepout(self.site,side,grid.metadata,padding_m=geometry.radius)
        if self.waiting_goal is not None:
            # The projected waiting pose no longer encodes the person's position.
            request=dict(request)
            request.pop('follow_face_distance_m',None)
        return dict(request,mode='mapped',goal=goal,frame_id=grid.metadata['frame_id'],
                    map_snapshot_id=asset.manifest['snapshot_id'],map_keepout_segments=[segment],
                    allow_follow_goal_adjustment=self.waiting_goal is not None or
                        request.get('allow_follow_goal_adjustment',True))

    def bind_motion(self, request, revision_floor):
        # A moving person's revisions do not move the latched waiting point.
        content=goal_binding(dict(request,goal_revision=0) if self.waiting_goal is not None else request)
        if content!=self.motion_binding:
            self.motion_revision=max(self.motion_revision+1,revision_floor,request['goal_revision'])
            self.motion_binding=content
        return dict(request,goal_revision=self.motion_revision)

    def retire_motion(self, revision):
        self.motion_revision=max(self.motion_revision,revision)
        self.motion_binding=None

    def begin_observation(self, observer, runner):
        self.phase='observing'
        self.exit_side=observer.get('exit_side',self.exit_side)
        self.waiting_goal=None
        self.local_goal_binding=self.mapped_goal=self.motion_binding=None
        self.motion_revision=0
        self.observer=observer
        self.person=copy.deepcopy(runner.reid_last_evidence)
        self.measured_scene_binding=None if self.person is None else self.person['scene_binding']
        self.camera_stamp_ns=runner.reid_camera_stamp_ns
        self.camera_state=runner.reid_camera_state
        self.continuous=(self.person is not None and self.camera_state in ('visual','out_of_view'))

    def lose_continuity(self):
        self.continuous=False
        self.confirmed=None

    def verify_measured(self, runner, scene, now):
        if not self.continuous:
            return
        try:
            if (self.camera_stamp_ns is None or
                    not 0<=now-self.camera_stamp_ns/1_000_000_000<VISUAL_HOLD_S):
                raise ValueError('follow_passage_camera_expired')
            limits=ReidPolicy()
            segment=runner.history.check_measured(self.measured_scene_binding,tuple(self.person['identity']),
                self.person['lifecycle_generation'],scene,position_slack_m=limits.position_slack_m,
                max_speed_mps=limits.max_person_speed_mps,passage=True)
            mapping=segment[0]['map_identity']
            if (mapping is None or any(row['map_identity']!=mapping for row in segment) or
                    not 0<=now-segment[-1]['people_stamp_s']<runner.planning['people']['max_observation_age_s']):
                raise ValueError('follow_passage_measured_support_unavailable')
            self.measured_scene_binding=segment[-1]['scene_binding']
        except (ValueError,KeyError,TypeError):
            self.lose_continuity()

    def accept_observation(self, evidence, runner, scene, now):
        if not self.continuous:
            return
        source=evidence['source']
        decision=evidence['decision']
        stamp=source['rgb_stamp_ns']
        if (not bound(evidence) or evidence['task']!=self.observer['handle'] or
                evidence['reference_id']!=self.intent['reference']['reference_id'] or
                decision['rgb_stamp_ns']!=stamp or source['association_status']!='complete'):
            raise ValueError('follow_passage_person_evidence_invalid')
        fresh_source(source,scene,runner.history,now)
        if stamp<=self.camera_stamp_ns or decision['reason']=='source_not_new':
            return
        if not 0<(stamp-self.camera_stamp_ns)/1_000_000_000<VISUAL_HOLD_S:
            self.lose_continuity()
            return
        key=self.person['identity'],self.person['lifecycle_generation']
        selected=next((item for item in source['candidates'] if item['id']==decision['candidate_id']),None)
        track=None if selected is None else selected['track']
        if (decision['status'] in ('same','recovered') and evidence.get('camera_state')=='visual' and track is not None and
                (decision['identity'],decision['lifecycle_generation'])==key and
                (track['identity'],track['lifecycle_generation'])==key):
            self.camera_state='visual'
            self.confirmed=copy.deepcopy(evidence)
        elif (decision['status']=='unconfirmed' and
              evidence.get('camera_state') in ('out_of_view','visual_recheck') and
              evidence.get('camera_track')==list(key)):
            self.camera_state=evidence['camera_state']
            self.confirmed=None
        else:
            self.lose_continuity()
            return
        self.camera_stamp_ns=stamp

    def measured_resume(self):
        if not self.continuous or self.camera_state!='out_of_view':
            return None
        proof=dict(last_visual=self.person,scene_binding=self.measured_scene_binding,
                   camera_stamp_ns=self.camera_stamp_ns,camera_state=self.camera_state)
        proof['binding']=fingerprint(proof)
        return proof

    def exit_reached(self, mapped, geometry):
        return passage_exit_reached(self.site,self.observer['entry_pose'],mapped['pose'],geometry,
                                    exit_side=self.exit_side)

    def direct_reference(self, handle):
        if not self.continuous or self.camera_state!='visual' or self.confirmed is None:
            return None
        evidence=self.confirmed
        source=evidence['source']
        selected=next(item for item in source['candidates'] if item['id']==evidence['decision']['candidate_id'])
        reference=dict(task_id=handle['task_id'],task_revision=handle['plan_revision'],goal_id=handle['goal_id'],
            track=selected['track'],reid_evidence_binding=evidence['binding'],
            **{key:source[key] for key in ('stamp_s','rgb_stamp_s','rgb_stamp_ns','clock_domain','local_identity','scene_binding')})
        reference['reference_id']=fingerprint(reference)
        return reference
