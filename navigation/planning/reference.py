"""One bounded asynchronous curvature reference; never a timed control plan."""
import copy
from collections import deque
from pathlib import Path
import time
import numpy as np
import yaml
from perception.environment.context import fingerprint
from perception.environment.free_memory import LAYER as CONFIRMED_FREE_LAYER
from perception.environment.layers import GridSnapshot
from perception.environment.obstacle_memory import EXPIRY_LAYER
from .continuity import context_binding,check_reference,goal_binding,local_goal,reference_validation_stamp
from .inputs import (
    PLANNING_CONFIG_PATH, association_status, navigation_grid, request_status, scene_status,
)
from .footprint import compact_poses,footprint_status,swept_check,wrap,goal_geometry
from .map_keepout import local_segments, map_segments, sweep_hits_segments
from .mapped_footprint import FootprintView
from .people import PeopleModel, STOP_CONFIRM_S, observed_slow
from perception.environment.footprint_evidence import prepare_footprint_evidence
from perception.environment.person_objects import observed_objects
from perception.environment.navigation import navigation_geometry, planar_projection_allowed
from .overlay import (
    add_unsupported_people_contact, current_contact, flat_navigation, mapped_people_background,
    native_reference_overlay_cells, projected_unresolved_obstacles, reference_overlay_cells,
)
from .rolling import (
    eligible, next_target, overlap_index, path_distance, released_cells, relevant_releases,
    required_score_gain, retain_released_cells, splice_matches,
)
from navigation.safety.config import load_safety_config
from .runtime import Worker


def planning_observation(request, record, *, source, status, reason, max_age_s, final_endpoint=None, **details):
    """A compact outcome tied to the source geometry and exact planning request."""
    prior=record['prior']
    return dict(source=source,status=status,reason=reason,request_id=request['request_id'],
        task_id=request['task_id'],goal_revision=request['goal_revision'],goal_binding=goal_binding(request),
        target=copy.deepcopy(request['goal']),frame_id=request['frame_id'],
        final_endpoint=request.get('goal_behavior','pass_through')=='stop' if final_endpoint is None else final_endpoint,
        segment_id=request.get('route_segment_id'),source_stamp_s=record['as_of'],
        source_stamp_ns=record.get('stamp_ns'),valid_until_s=record['as_of']+max_age_s,
        scene_binding=record['input_fingerprint'],observation_id=record['observation_id'],
        clock_domain=record['clock_domain'],local_identity=[record[k] for k in ('session_id','generation','frame_id')],
        map_binding={k:prior.get(k) for k in ('valid','map_id','map_frame','map_revision',
            'association_session','association_generation')},**details)


UNKNOWN_GOAL_REASONS=('goal_unknown','goal_footprint_unknown')


def blockage_kind(result, request):
    """Recognize completed negative searches and explicit occupied footprints."""
    if result['status']!='no_path':
        return None
    reason=result['reason']
    if reason in ('goal_occupied','goal_footprint_occupied'):
        return 'destination_occupied' if request.get('goal_behavior')=='stop' else 'route_blocked'
    if reason in ('start_footprint_occupied','returned_path_occupied'):
        return 'route_blocked'
    if reason=='returned_path_no_curvature_route':
        attempts=result.get('search_attempts') or []
        if attempts and attempts[-1].get('reason') in ('no_curvature_route','disconnected_search_region'):
            return 'route_blocked'
    return None


def control_planning_observation(packet, scene, max_age_s):
    """Classify one complete control outcome in its original measurement frame."""
    request=packet.get('request')
    if request is None or scene is None or packet.get('reason'):
        return None
    record=scene.record
    if (packet.get('scene_binding')!=record['input_fingerprint'] or
            packet.get('clock_domain')!=record['clock_domain'] or
            not 0<=packet['stamp_s']-record['as_of']<=max_age_s or
            (packet.get('feedback') or {}).get('status')!='valid'):
        return None
    proposal=packet.get('proposal') or {}
    reason=proposal.get('reason')
    rejects={k for k,v in (proposal.get('rejections') or {}).items() if v}
    conflict=proposal.get('pedestrian_conflict')
    if conflict is not None and (not isinstance(conflict,dict) or type(conflict.get('blocking')) is not bool):
        return None
    complete=proposal.get('unattempted_candidates')==0
    status,kind='unknown',None
    if proposal.get('reference_replan_required'):
        kind='reference_join_failed'
    elif (conflict and conflict['blocking']) or proposal.get('yielding_to_person') or (complete and (reason in ('predicted_people_collision','retained_people_collision') or
            reason=='no_admissible_velocity' and rejects and rejects<={'predicted_people_collision','retained_people_collision'})):
        kind='waiting_for_person'
    elif reason=='no_admissible_velocity' and complete and rejects:
        if rejects=={'sweep_occupied'}:kind='local_control_blocked'
        elif rejects<={'coarse_obstacle_or_unknown','sweep_occupied','sweep_unknown'}:kind='passage_unconfirmed'
    elif proposal.get('status')=='candidate':
        v,w=proposal.get('velocity') or (0.,0.)
        if abs(v)>=.03 or abs(w)>=.05:status='clear'
    return planning_observation(request,record,source='dwa',status=status,reason=reason or kind,
                                max_age_s=max_age_s,kind=kind)


def blocked_position(result, request):
    reason=result['reason']
    if reason in ('goal_occupied','goal_footprint_occupied'):
        return list(request['goal'][:2])
    if (reason=='returned_path_occupied' and
            result.get('reference_search_frame',result.get('frame_id'))==request['frame_id']):
        pose=(result.get('footprint_check') or {}).get('failed_pose')
        if pose is not None:
            return list(pose[:2])
    return None


def load_config(path=None):
    """Read the planning reference section or an explicit standalone reference override."""
    document = yaml.safe_load(Path(path or PLANNING_CONFIG_PATH).read_text())
    if not isinstance(document, dict):
        raise ValueError('Invalid reference budgets')
    settings = document.get('reference', document)
    if not isinstance(settings, dict) or any(
            type(v) not in (int,float) or not np.isfinite(v) or v<=0 for v in settings.values()):
        raise ValueError('Invalid reference budgets')
    fields = {'person_blockage_confirm_s', 'person_progress_ratio', 'person_search_interval_s'}
    actual = {key for key in settings if key.startswith('person_')}
    if actual != fields:
        raise ValueError(f'Invalid reference pedestrian settings (missing or unknown): {sorted(fields ^ actual)}')
    if settings['revalidate_s']>=settings['max_age_s']:raise ValueError('Reference refresh must precede expiry')
    if ('rolling_horizon_m' in settings and
            (settings['rolling_horizon_m']<=2*settings['rolling_overlap_m'] or
             settings['rolling_search_s']>=settings['timeout_s'] or settings['rolling_reselect_gain_fraction']>=1.)):
        raise ValueError('Invalid rolling reference distance or search budget')
    return settings


def planning_config(planning,settings=None):
    value=copy.deepcopy(planning);settings=load_config() if settings is None else settings
    value['algorithm']='hybrid_astar';value['local_replanning']['enabled']=False
    value['pose_search']['goal_approach_straight_m']=settings['terminal_straight_m']
    value['reference']=copy.deepcopy(settings)
    return value


class ReferenceRuntime:
    def __init__(self,planning,motion,geometry,settings=None,*,worker_factory=Worker):
        self.motion=motion;self.geometry=geometry.motion_frame;self.settings=copy.deepcopy(settings) if settings is not None else load_config()
        self._base_geometry=self.geometry
        self.policy_epoch=0
        self._clear_yield()
        self.planning=planning_config(planning,self.settings)
        self.worker=worker_factory(self.planning,geometry)
        self.events=deque(maxlen=512);self.sequence=0;self.epoch=0;self.context=None
        self.latest=None;self.current=None;self.reference=None;self.reason='waiting_for_observation'
        self.cancelled={};self.last_sent=-np.inf;self.next_retry=-np.inf;self.blocked=False;self.need_replan=False
        self.profile_search = False
        self.diagnostics=False;self.last_reply=None;self.start_evidence=None
        self.failure=None
        self.planning_observation=None
        self.start_status=None
        self.start_occupied_stamp_s=None
        self.display_enabled=False
        self.display_subscribed=None
        self._display_reference_map=None
        self._display_failure_map=None
        self.retry_after_observation=None
        self.control_blocked_since=None
        self.person_progress=deque()
        self.person_search_due=False
        self.person_search_mono=-np.inf
        self.blockage_key=None
        self.last_blockage_stamp=None
        self.force_new_route_after=None
        self.path_cursor=None
        self.missed_overlap=None
        self.failed_blockage_search=None
        self.inflight_blockage_search=None
        self.blockage_comparison=None
        self.follow_key=None
        self.follow_revision=-1
        self.pending_motion=None
        self.rolling_attempt=0
        self.corridor_retry_stamp=None
        self.rolling_release=None
        self.rolling_inflight_release=None
        self.last_reselection=-np.inf
        self.rolling_cost_attempt=None
        self.safety_settings=load_safety_config(navigation_execution=True)

    def _clear_yield(self):
        """Discard the wait deadline together with its non-executable route."""
        self.yield_until = -np.inf
        self.yield_reference = None
        self.yield_identity = None
        self.yield_observed = None
        self.yield_stopped_since = None

    def _crossing_change(self, scene, now):
        """Follow the same crosser while the withdrawn route cannot run DWA."""
        if not self.yield_identity:
            return None
        people=PeopleModel.for_scene(scene,self.planning['people'])
        try:
            i=people.ids.index(self.yield_identity)
        except ValueError:
            self.yield_stopped_since=None
            return None
        track=people.tracks[i]
        stamp=track['last_observed']
        age=people.config['max_observation_age_s']
        if track['velocity'] is None or not 0<=now-stamp<=age:
            self.yield_stopped_since=None
            return None
        if self.yield_observed is not None:
            if stamp<=self.yield_observed:
                return None
            if stamp-self.yield_observed>age:
                self.yield_stopped_since=None
        self.yield_observed=stamp
        from .rollout import project_progress
        path=self._remaining_path(self.yield_reference,scene,scene.record['frame_id'])
        positions,_=people.positions([people.origin,now,now+people.config['hard_horizon_s']])
        projection=project_progress(positions[:,i],path)
        if projection is None:
            self.yield_stopped_since=None
            return None
        source,current,future=projection[1]
        width=np.max(abs(self.geometry.footprint[:,1]))+track['radius']+self.planning['safety_margin_m']
        if source<width and current<width and observed_slow(track,now,age):
            if self.yield_stopped_since is None:
                self.yield_stopped_since=stamp
            if stamp-self.yield_stopped_since>=STOP_CONFIRM_S-1e-8 and future<width:
                return 'stopped'
        else:
            self.yield_stopped_since=None
            if source>=width and current>=source and future>current:
                return 'cleared'
        return None

    def _review_yield(self,scene,now,issue):
        """A stop unlocks replanning. Only fresh clear geometry can restore a path."""
        if issue not in (None,'reference_obstructed_by_new_observation'):
            self._clear_yield()
            return
        change=self._crossing_change(scene,now)
        if change=='stopped':
            self._event('crossing_stopped',as_of=scene.record['as_of'],observed_s=self.yield_observed)
            self._clear_yield()
            return
        if issue or self.start_status!='free' or (now<self.yield_until and change!='cleared'):
            return
        candidate=self.yield_reference
        check_reference(candidate,self.latest['request'],scene,self.latest['asset'],self.settings['max_age_s'])
        self.reference=self.current=self._update_envelope(candidate,
            revalidation=dict(as_of=scene.record['as_of'],scene=scene.record['input_fingerprint']))
        self._clear_yield()
        self.need_replan=False
        self.reason=None
        self._event('reference_resumed',as_of=scene.record['as_of'])

    def set_policy_epoch(self, epoch):
        if epoch != self.policy_epoch:
            self.policy_epoch = epoch
            self._clear_yield()
            self.person_progress.clear()
            self.person_search_due = False
            if self.blockage_key and self.blockage_key[1]=='waiting_for_person':
                self.blockage_key=self.control_blocked_since=self.last_blockage_stamp=None
                self.failed_blockage_search=None
                self.next_retry=-np.inf

    def _person_blockage(self, conflict, stamp, key):
        """Use net motion over distinct observations, not a count of zero commands."""
        history=self.person_progress
        if not conflict:
            history.clear()
            return (self.control_blocked_since is not None and self.blockage_key==key[0]
                    and stamp-self.control_blocked_since>=self.settings['person_blockage_confirm_s']-1e-8)
        if not conflict['allow_detour']:
            history.clear()
            return False
        anchor=np.asarray(conflict['position'])
        period=self.settings['person_blockage_confirm_s']
        if history and (history[-1][1]!=key or stamp-history[-1][0] > min(period,self.planning['max_geometry_age_s'])
                        or np.linalg.norm(history[-1][2]-anchor)>self.geometry.radius):
            history.clear()
        if not history or stamp>history[-1][0]:
            history.append((stamp,key,anchor,conflict['progress_m'],conflict['reference_speed_mps']))
        while len(history)>2 and stamp-history[1][0]>=period-1e-8:
            history.popleft()
        if stamp-history[0][0]<period-1e-8:
            return False
        expected=sum((b[0]-a[0])*a[4] for a,b in zip(history,list(history)[1:]))
        ratio=(history[-1][3]-history[0][3])/expected if expected>1e-6 else 1.
        return ratio < self.settings['person_progress_ratio']

    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def close(self):self.worker.stop()
    def _event(self,event,**fields):self.events.append(dict(event=event,epoch=self.epoch,monotonic_s=time.monotonic(),**fields))
    def drain_events(self):
        rows=list(self.events);self.events.clear();return rows

    @property
    def display_map(self):
        """Snapshot for the current displayed reference or the exact pending goal failure."""
        if not self.display_enabled or self.latest is None:return None
        if self.current is not None:
            snapshot=self._display_reference_map
        elif (self._display_failure_map is not None and self.failure is not None and
                self.failure['goal_binding']==goal_binding(self.latest['request']) and
                0<=self.latest['scene'].record['as_of']-self.failure['as_of']<=self.settings['max_age_s']):
            snapshot=self._display_failure_map
        else:
            snapshot=None
        return None if snapshot is None else dict(snapshot)

    def invalidate(self,reason):
        if reason=='localization_reset' and self.latest is not None:
            req=self.latest['request'];self.cancelled[req['task_id']]=req['goal_revision']
        self.epoch+=1;self.latest=self.current=self.reference=None;self.context=None
        self._clear_yield()
        self.follow_key=None;self.follow_revision=-1
        self.reason=reason;self.blocked=False;self.need_replan=False;self.last_sent=self.next_retry=-np.inf
        self.failure=None
        self.planning_observation=None
        self.start_status=None
        self.start_occupied_stamp_s=None
        self._display_reference_map=self._display_failure_map=None
        self.retry_after_observation=None
        self.control_blocked_since=None
        self.person_progress=deque()
        self.person_search_due=False
        self.person_search_mono=-np.inf
        self.blockage_key=None
        self.last_blockage_stamp=None
        self.force_new_route_after=None
        self.path_cursor=None
        self.missed_overlap=None
        self.failed_blockage_search=None
        self.inflight_blockage_search=None
        self.blockage_comparison=None
        self.pending_motion=None
        self.rolling_attempt=0
        self.corridor_retry_stamp=None
        self.rolling_release=None
        self.rolling_inflight_release=None
        self.last_reselection=-np.inf
        self.rolling_cost_attempt=None
        if self.worker.job is not None:self.worker.restart()
        self.start_evidence=None
        self._event('invalidated',reason=reason)

    def _map_from_local(self,scene):
        from .planner import se2
        record=scene.record
        world=np.asarray(record['localization']['world_from_lidar'])
        matrix=np.asarray(record['prior']['map_from_local'])
        key = self.geometry, world.tobytes(), matrix.tobytes(), world.dtype, matrix.dtype, world.shape, matrix.shape
        if getattr(self, '_transform_key', None) != key:
            self._transform = se2(self.geometry.pose(matrix@world)) @ np.linalg.inv(se2(self.geometry.pose(world)))
            self._transform.flags.writeable = False
            self._transform_key = key
        return self._transform

    def _path_in_frame(self,result,scene,frame):
        poses=np.asarray(result['path'])
        if result['frame_id']==frame:return poses
        from .planner import transform_poses
        map_from_local=self._map_from_local(scene)
        transform=np.linalg.inv(map_from_local) if frame==scene.record['frame_id'] else map_from_local
        return transform_poses(poses,transform)

    def _overlap_confirmed(self, poses, index, scene):
        """A rolling splice must still connect to the measured, ordered edge."""
        from .planner import transform_poses
        from .rollout import verified_translation_tail
        local = self.geometry.pose(scene.record['localization']['world_from_lidar'])
        measured = transform_poses([local], self._map_from_local(scene))[0]
        # A turn in place may have no translation edge. Do not project onto
        # another, nearer section of a loop to infer progress.
        return ((np.linalg.norm(measured[:2]-poses[index,:2]) <= .25 and
                 abs(wrap(measured[2]-poses[index,2])) <= .4) or
                verified_translation_tail(poses, index, measured) is not None)

    def _remaining_path(self,envelope,scene,frame):
        poses=self._path_in_frame(envelope['result'],scene,frame)
        if self.path_cursor and self.path_cursor[0]==envelope['binding']:
            from .planner import transform_poses
            from .rollout import verified_translation_tail
            pose=self.geometry.pose(scene.record['localization']['world_from_lidar'])
            if frame!=scene.record['frame_id']:
                pose=transform_poses([pose],self._map_from_local(scene))[0]
            index=self.path_cursor[1]
            tail=verified_translation_tail(poses,index,pose)
            return poses[index:] if tail is None else tail
        return poses

    def _new_geometry_issue(self,envelope,scene,asset,now,*,grid=None,poses=None,prefix=False):
        result=envelope['result']
        try:
            keepouts=map_segments(result['request'],asset)
        except ValueError:
            return 'reference_unconfirmed_by_new_observation'
        if keepouts and association_status(scene,asset,self.planning,now=now):
            return 'reference_unconfirmed_by_new_observation'
        if not prefix and scene.record['input_fingerprint']==result['input_binding']['scene']:
            return None
        frame=result.get('reference_search_frame',result['frame_id'])
        expiry=scene.geometry.layers.get(EXPIRY_LAYER)
        if grid is None:
            grid=navigation_geometry(scene,now=now,asset=asset,check_asset=True,include_confirmed_free=True)
        mapped=frame!=scene.record['frame_id']
        if mapped and (association_status(scene,asset,self.planning) or
                       not planar_projection_allowed(np.asarray(scene.record['prior']['map_from_local']))):
            return 'reference_unconfirmed_by_new_observation'
        poses=self._remaining_path(envelope,scene,frame) if poses is None else poses
        # Recheck local-frame paths against the fixed lines after a new association.
        if keepouts and result['frame_id']==scene.record['frame_id']:
            from .motion import interpolate_se2
            from .planner import transform_poses
            mapped_poses=poses if mapped else transform_poses(poses,self._map_from_local(scene))
            try:
                dense,padding=interpolate_se2(mapped_poses,grid.metadata['resolution'],
                                              self.planning['max_path_samples'])
            except ValueError:
                return 'reference_unconfirmed_by_new_observation'
            if sweep_hits_segments(keepouts,self.geometry,dense,self.planning['safety_margin_m']+padding):
                return 'reference_obstructed_by_map_keepout'
        if not mapped:
            local_approach=result['request'].get('use_local_approach') is True
            if not local_approach:
                people=PeopleModel.for_scene(scene,self.planning['people'])
                grid,_,_=people.navigation_grid(scene,include_confirmed_free=True)
            status=self._check_grid_evidence(poses,grid,include_unknown=local_approach,expiry=expiry)
        else:
            status=self._mapped_evidence_status(result,scene,asset,navigation_grid(asset),poses,grid,
                                                prefix=prefix)
        if prefix:
            return status
        if status=='occupied':
            return 'reference_obstructed_by_new_observation'
        if status!='free':
            return 'reference_unconfirmed_by_new_observation'
        return None

    def _mapped_evidence_status(self,result,scene,asset,prior,poses,contact,*,prefix=False):
        from perception.environment.free_memory import remembered_free

        transform=np.linalg.inv(self._map_from_local(scene))
        extent=self.geometry.radius+self.planning['safety_margin_m']+prior.metadata['resolution']
        bounds=(poses[:,:2].min(axis=0)-extent,poses[:,:2].max(axis=0)+extent)
        flat=flat_navigation(scene.geometry)
        background=None
        if ('follow_last_evidence_binding' not in result['request'] and 'people_detour' not in result and
                scene.geometry.metadata.get('person_objects')):
            people=PeopleModel.for_scene(scene,self.planning['people'])
            if people.delegated:
                local,_,_=people.navigation_grid(scene,include_confirmed_free=True)
                background=mapped_people_background(people,contact,local)
        local=contact if background is None else background
        native=native_reference_overlay_cells(prior,local,scene.geometry,transform,
            people_contact=contact if background is not None else None,bounds=bounds)
        if native is None:
            raw=scene.geometry.layers['occupancy']
            dates=remembered_free(scene,asset=asset)
            if dates is not None:
                raw=np.where((raw==-1)&np.isfinite(dates),0,raw)
            local=current_contact(local,scene.geometry)
            y,x,points,hit,free,_=reference_overlay_cells(prior,local,raw,transform,bounds=bounds)
            if background is not None and len(x):
                add_unsupported_people_contact(prior,local,contact,raw,transform,y,x,points,hit,free)
            pending=projected_unresolved_obstacles(prior,local,transform,points,scene.geometry)
            cleared = np.zeros(len(x), bool)
        else:
            y,x,hit,free,pending,_,cleared=native
        old=prior.layers['occupancy'][y,x]
        static_unknown=np.flatnonzero((old==-1)&~free&~hit)
        origin=np.asarray(local.metadata['origin_xy'])
        end=origin+np.asarray(local.metadata['shape'][::-1])*local.metadata['resolution']
        resolution=prior.metadata['resolution']
        if native is None:
            unknown_points=points[static_unknown]
        else:
            centres=np.c_[x[static_unknown]+.5,y[static_unknown]+.5]*resolution+prior.metadata['origin_xy']
            unknown_points=centres@transform[:2,:2].T+transform[:2,2]
        half=resolution/2*np.abs(transform[:2,:2]).sum(axis=1)
        covered=((unknown_points-half>=origin-1e-9)&(unknown_points+half<=end+1e-9)).all(axis=1)
        # The map evidence crop can extend beyond the local view. Only require
        # renewed support for static unknown cells fully covered by the local view.
        unknown=pending.copy()
        unknown[static_unknown[covered]]=True
        if flat:
            hit|=(old==100)&~cleared
        affected=hit|unknown
        if not affected.any():
            return dict(status='free') if prefix else 'free'
        x,y=x[affected],y[affected]
        lower=np.array([x.min(),y.min()])
        upper=np.array([x.max(),y.max()])
        cells=np.zeros((upper-lower+1)[::-1],np.int8)
        cells[y-lower[1],x-lower[0]]=np.where(hit[affected],100,-1)
        m=prior.metadata
        evidence=GridSnapshot(dict(m,shape=list(cells.shape),
            origin_xy=(np.asarray(m['origin_xy'])+lower*m['resolution']).tolist()),dict(occupancy=cells))
        return self._check_grid_evidence(poses,evidence,include_unknown=True,prefix=prefix)

    def _reference_inside_work_extent(self,envelope,scene,asset):
        result=envelope['result']
        # A continuous local-frame reference is reprojected by later map associations.
        if (result['request']['mode']!='local' or getattr(asset,'navigation_window',None) is None or
                result.get('reference_search_frame')!=asset.snapshot.metadata['frame_id']):
            return True
        from .planner import path_within_work_extent
        grid=navigation_grid(asset)
        poses=self._remaining_path(envelope,scene,grid.metadata['frame_id'])
        return path_within_work_extent(grid,self.geometry,poses,self.planning['safety_margin_m'],
                                       self.planning['max_path_samples'])

    def _check_grid_evidence(self,poses,grid,*,include_unknown=False,expiry=None,prefix=False):
        cells=grid.layers['occupancy']
        margin=self.planning['safety_margin_m']
        bounds=self.geometry.radius+margin
        resolution=grid.metadata['resolution']
        origin=np.asarray(grid.metadata['origin_xy'])
        lower=np.floor((poses[:,:2].min(axis=0)-bounds-origin)/resolution).astype(int)-1
        upper=np.floor((poses[:,:2].max(axis=0)+bounds-origin)/resolution).astype(int)+2
        lo=np.maximum(lower,0)
        hi=np.minimum(upper,cells.shape[::-1])
        if (lo>=hi).any():return dict(status='free') if prefix else 'free'
        region=np.s_[lo[1]:hi[1],lo[0]:hi[0]]
        selected=cells[region]
        if not include_unknown:
            selected=np.maximum(selected,0)
        if expiry is not None and expiry[region].any():
            selected=np.where((cells[region]==-1)&expiry[region],np.int8(-1),selected)
        if not selected.any():return dict(status='free') if prefix else 'free'
        # An exclusion-only recheck can ignore areas outside this evidence raster.
        shape=upper-lower
        if np.prod(shape,dtype=np.float64)>self.planning['max_cells']:
            return dict(status='budget_exceeded') if prefix else 'budget_exceeded'
        exclusions=np.zeros(shape[::-1],np.int8)
        x,y=lo-lower
        exclusions[y:y+selected.shape[0],x:x+selected.shape[1]]=selected
        snapshot=GridSnapshot(dict(grid.metadata,shape=list(exclusions.shape),
            origin_xy=(origin+lower*resolution).tolist()),dict(occupancy=exclusions))
        check=swept_check(snapshot,self.geometry,poses if prefix else compact_poses(poses),margin,
                          self.planning['max_path_samples'],prefix=prefix)
        return check if prefix else check['status']

    def cancel(self,request=None):
        req=request or (None if self.latest is None else self.latest['request'])
        if req is not None:self.cancelled[req['task_id']]=req['goal_revision']
        self.invalidate('cancel')

    def _cursor(self,envelope):
        return self.path_cursor[1] if self.path_cursor and self.path_cursor[0]==envelope['binding'] else 0

    def _blockage_search_evidence(self,item,previous=None):
        """Record nearby physical evidence without retaining a scene lease."""
        scene=item['scene']
        grid=scene.geometry
        pose=self.geometry.pose(scene.record['localization']['world_from_lidar'])
        res=grid.metadata['resolution']
        origin=np.asarray(grid.metadata['origin_xy'])
        extent=self.settings.get('rolling_horizon_m',5.)+self.geometry.radius
        if previous is None:
            centre=np.floor((pose[:2]-origin)/res)
            reach=int(np.ceil(extent/res))
            lower=origin+(centre-reach)*res
            upper=origin+(centre+reach+1)*res
        else:
            lower,upper=previous['bounds']
        corner=np.rint((lower-origin)/res).astype(int)
        finish=np.rint((upper-origin)/res).astype(int)
        aligned=np.allclose(origin+np.array([corner,finish])*res,[lower,upper],atol=1e-7,rtol=0.)
        source=grid.layers['occupancy']
        lo=np.maximum(0,corner)
        hi=np.minimum(source.shape[::-1],finish)
        cells=None
        if aligned and np.prod(finish-corner,dtype=np.float64)<=self.planning['max_cells']:
            cells=np.full((finish-corner)[::-1],255,np.uint8)
            if np.all(lo<hi):
                x,y=(lo-corner)
                w,h=hi-lo
                region=np.s_[lo[1]:hi[1],lo[0]:hi[0]]
                raw=source[region]
                fused=grid.layers.get('navigation_occupancy',source)[region]
                # Use the verified scene layers directly. Pack the evidence
                # relevant to search without rebuilding the full contact grid.
                evidence=((raw==0).astype(np.uint8) | ((raw==100)<<1) |
                          ((fused==0)<<2) | ((fused==100)<<3)).astype(np.uint8)
                pending=grid.layers.get(EXPIRY_LAYER)
                if pending is not None:
                    evidence|=(pending[region]<<4).astype(np.uint8)
                confirmed=grid.layers.get(CONFIRMED_FREE_LAYER)
                if confirmed is not None:
                    evidence|=(np.isfinite(confirmed[region])<<5).astype(np.uint8)
                cells[y:y+h,x:x+w]=evidence
        people=PeopleModel.for_scene(scene,self.planning['people'])
        tracks={}
        for track in people.tracks:
            xy=track['xy']
            if np.all((xy>=lower)&(xy<=upper)):
                velocity=track['velocity']
                tracks[track['identity']]=np.r_[xy,[np.nan,np.nan] if velocity is None else velocity]
        for contact in people.observed_objects:
            xy=np.asarray(contact['xy'])
            if np.all((xy>=lower)&(xy<=upper)):
                # Contact without owned motion still changes the search grid.
                tracks[('contact',*contact['identity'])]=np.r_[xy,contact['radius_m'],contact.get('current_only',False)]
        reference=self.reference
        corridor=None if reference is None else reference['result']['result_binding']
        return dict(pose=pose,bounds=(lower,upper),resolution=res,cells=cells,tracks=tracks,
                    people_status=people.status,corridor=corridor,kind=self.blockage_key)

    @staticmethod
    def _same_blockage_search(previous,current):
        moved=np.linalg.norm(previous['pose'][:2]-current['pose'][:2])>=max(.15,current['resolution'])
        turned=abs(wrap(previous['pose'][2]-current['pose'][2]))>=.2
        if (moved or turned or current['cells'] is None or
                any(previous[key]!=current[key] for key in ('kind','corridor','people_status','resolution')) or
                not np.array_equal(previous['cells'],current['cells'])):
            return False
        old,new=previous['tracks'],current['tracks']
        return (old.keys()==new.keys() and all(np.allclose(old[key],new[key],rtol=0.,atol=.15,
                equal_nan=True) for key in old))

    def _blockage_search_changed(self,item):
        previous=self.failed_blockage_search
        current=self.reference
        key=(item['scene'].record['input_fingerprint'],self.blockage_key,
             None if current is None else current['result']['result_binding'])
        if key!=self.blockage_comparison:
            if not self._same_blockage_search(previous,self._blockage_search_evidence(item,previous)):
                return True
            self.blockage_comparison=key
        return False

    def _reselection(self,item,mono,*,allow_clearance):
        interval=self.settings.get('rolling_reselect_interval_s')
        if (interval is None or self.current is None or self.start_status!='free' or
                mono-self.last_reselection<interval):
            return None
        scene=item['scene']
        active=self.current['result']
        index=item['route_index']
        if (active.get('rolling_stage')=='stopping_prefix' or
                active.get('rolling_route_index')!=index or active.get('rolling_plan_index')!=index):
            return None
        poses=np.asarray(active['path'])
        cursor=self._cursor(self.current)
        if cursor>=len(poses)-1:
            return None
        # A shortcut starts at the measured pose. Ordinary continuation
        # still overlaps the old path, but that would preserve a stale turn.
        tail=poses[cursor:]
        length=path_distance(tail)
        if length <= self.settings['rolling_overlap_m']:
            return None
        extra=length-np.linalg.norm(tail[-1,:2]-tail[0,:2])
        clearance_cost=(active.get('path_quality') or {}).get('clearance_cost_m',0.)
        # Ignore map churn along a route that is already straight and open.
        # Turns in place contribute time even when they add no distance.
        edges=np.diff(tail,axis=0)
        pivots=np.linalg.norm(edges[:,:2],axis=1)<1e-7
        turn_time=abs(wrap(edges[pivots,2])).sum()/self.motion['max_angular_rps']
        overhead=extra+turn_time*self.motion['max_forward_mps']
        gain=required_score_gain(self.settings,length)
        if overhead+clearance_cost<gain:
            return None
        # A track can leave without causing any occupied-to-free transition.
        attempted=self.rolling_cost_attempt==active['result_binding']
        # Coalesce successive releases on an already compared path. A
        # genuinely new route, blockage or continuation need not wait.
        if attempted and mono-self.last_reselection<2*interval:
            return None
        geometry_due=(not attempted and
            scene.record['as_of']-self.current['as_of']>=interval and
            (overhead>=gain or allow_clearance))
        if not geometry_due and self.rolling_release is None:
            return None
        if not self._overlap_confirmed(poses,cursor,scene):
            return None
        stamp=None
        released=None
        if self.rolling_release is not None:
            transform=self._map_from_local(scene)
            points=self.rolling_release
            mapped=points[:,:2]@transform[:2,:2].T+transform[:2,2]
            relevant=relevant_releases(mapped,tail,self.geometry.radius)
            if relevant.any():
                released=points[relevant]
                stamp=float(released[:,2].max())
            else:
                self.rolling_release=None
        if stamp is None and not geometry_due:
            return None
        rolling=dict(route_index=index,source_result=active['result_binding'],
            reselect=dict(finish=poses[-1].tolist(),endpoint=active['rolling_endpoint'],
                reaches_waypoint=active['rolling_reaches_waypoint'],old_suffix=tail.tolist(),
                old_length_m=length,release_as_of=stamp,
                trigger='released_cell' if stamp is not None else 'route_cost'))
        return rolling,released

    def _update_releases(self,previous,scene):
        stamp=scene.record['as_of']
        released=released_cells(previous.geometry,scene.geometry)
        retained=self.rolling_release
        if retained is not None:
            retained=retain_released_cells(scene.geometry,retained,min_stamp=stamp-self.settings['max_age_s'])
        # A newly released cell was blocked in the previous view. Retained
        # cells were already free there, so each current cell has one entry.
        if len(released):
            latest=np.c_[released,np.full(len(released),stamp)]
            retained=latest if retained is None else np.vstack([retained,latest])
        self.rolling_release=retained if retained is not None and len(retained) else None

    def _corridor_changed(self,item):
        # Include releases during an outstanding search, but never wake it
        # twice with the same observation or for unknown/remote cells.
        cells=self.rolling_release
        if cells is None or self.corridor_retry_stamp is None:
            return False
        points=cells[cells[:,2]>self.corridor_retry_stamp,:2]
        if not len(points):
            return False
        scene=item['scene']
        target,_=next_target(item['request'],item['route_index'])
        transform=self._map_from_local(scene)
        end=transform[:2,:2].T@(target[:2]-transform[:2,2])
        start=self.geometry.pose(scene.record['localization']['world_from_lidar'])[:2]
        direction=end-start
        horizon=self.settings['rolling_horizon_m']
        end=start+direction*min(1.,horizon/max(1e-6,np.linalg.norm(direction)))
        return relevant_releases(points,np.array([start,end]),self.geometry.radius).any()

    def _update_envelope(self,envelope,**fields):
        updated=dict(envelope,**fields)
        updated.pop('binding')
        updated['binding']=fingerprint(updated)
        self.path_cursor=updated['binding'],self._cursor(envelope)
        return updated

    def _revise_rolling_envelope(self,envelope,**changes):
        """Change the checked horizon or leg without refreshing its source time."""
        result=dict(envelope['result'],**changes)
        result.pop('result_binding')
        result['result_binding']=fingerprint(result)
        return self._update_envelope(envelope,result=result)

    def _trim_rolling(self,envelope,scene,asset,now,grid,contact):
        """Retain the portion strictly preceding new collision or unknown evidence."""
        from navigation.safety.guard import predicted_trajectory, _symmetric_motion
        from .motion import interpolate_se2, motion_uncertainty_margin, reference_start_motion
        from .planner import transform_poses

        result=envelope['result']
        if 'rolling_route_index' not in result:
            return None,'not_rolling'
        frame=result['frame_id']
        remaining=self._remaining_path(envelope,scene,frame)
        check=self._new_geometry_issue(envelope,scene,asset,now,grid=grid,poses=remaining,prefix=True)
        if not isinstance(check,dict) or check.get('last_valid_pose') is None:
            return None,'no_verified_prefix'
        cursor=self._cursor(envelope)
        source=np.asarray(result['path'])
        end=cursor+check.get('failed_segment',0)
        if end<=cursor or end>=len(source):
            return None,'no_remaining_prefix'
        pose=self.geometry.pose(scene.record['localization']['world_from_lidar'])
        item=self.latest
        state=item['motion_source'](scene) if item['motion_source'] else item['state']
        measured=reference_start_motion(state,scene,self.motion)
        if measured is None:
            return None,'braking_feedback_unavailable'
        age=now-measured['stamp_s']
        settings=self.safety_settings
        if not 0<=age<=settings['feedback_max_age_s']:
            return None,'braking_feedback_stale'
        nominal=np.asarray(measured['velocity_and_stopping_travel'][:2])
        raw=np.asarray(state.get('velocity_raw',nominal),float)
        if raw.shape==(3,):raw=raw[[0,2]]
        pending=self.pending_motion if self.pending_motion is not None else nominal
        velocities=np.unique([nominal,raw],axis=0)
        targets=np.unique([nominal,pending],axis=0)
        def body_travel(poses):
            delta=np.diff(poses,axis=0)
            return float((np.linalg.norm(delta[:,:2],axis=1)+self.geometry.radius*abs(wrap(delta[:,2]))).sum())
        distance=body_travel(remaining[:end-cursor+1])
        response=settings['braking_response_s']+settings['prediction_s']
        symmetric=_symmetric_motion(self.motion,(settings['reference_linear_rate_mps2'],
                                                 settings['reference_angular_rate_rps2']))
        try:
            keepouts=local_segments(result['request'],scene,asset,self.geometry,self.planning,now=now)
        except ValueError:
            return None,'braking_keepout_unavailable'
        for model in (self.motion,symmetric):
            for velocity in velocities:
                for target in targets:
                    # Use the response-inclusive signed twist, including any
                    # pending reversal, and independently check the full body.
                    feedback=dict(pose=pose,velocity=velocity)
                    path=predicted_trajectory(feedback,[0.,0.],model,settings,pending=target,
                        observation_age_s=age,braking_motion=model,response_s=response)
                    points,error=interpolate_se2(path[:,1:],grid.metadata['resolution'],settings['max_sweep_samples'])
                    travel=body_travel(points)
                    margin=self.planning['safety_margin_m']+error+motion_uncertainty_margin(state,self.geometry,path[-1,0])
                    if travel+grid.metadata['resolution']>=distance:
                        return None,'prefix_shorter_than_stopping_travel'
                    if sweep_hits_segments(keepouts,self.geometry,points,margin):
                        return None,'braking_sweep_hits_keepout'
                    if swept_check(grid,self.geometry,points,margin,self.planning['max_path_samples'],
                                   prefix=False,polygon_check=contact.check)['status']!='free':
                        return None,'braking_sweep_not_free'
                    map_points=transform_poses(points,self._map_from_local(scene))
                    if self._mapped_evidence_status(result,scene,asset,navigation_grid(asset),map_points,grid)!='free':
                        return None,'mapped_braking_sweep_not_free'
        path=source[:end+1].tolist()
        waypoint_index=result.get('rolling_prefetched_waypoint_index')
        return self._revise_rolling_envelope(envelope,
            path=path,rolling_final=False,rolling_final_pending=False,rolling_reaches_waypoint=False,
            rolling_prefetched_waypoint_index=waypoint_index if waypoint_index is not None and waypoint_index<=end else None,
            rolling_plan_index=result['rolling_route_index'],
            rolling_endpoint=source[end].tolist(),rolling_stage='stopping_prefix',
            footprint_check=dict(status='free',scope='retained_prefix_with_current_exclusion_and_braking_sweeps'),
            current_local_path=dict(poses=transform_poses(source[:end+1],np.linalg.inv(self._map_from_local(scene))).tolist(),
                                    frame_id=scene.record['frame_id'],valid=False,complete=False,executable=False,
                                    source='rolling_stopping_prefix'),
            path_length_m=path_distance(source[:end+1]),
            rolling_splice=dict(source_result=result['result_binding'],source_path_start_index=0,shared_pose_count=len(path)),
            rolling_conflict=dict(source_observation=scene.record['input_fingerprint'],
                                  source_as_of=scene.record['as_of'],check=check)),None

    def update(self,request,scene,state,asset=None,*,now,clock_rate=1.,follow_key=None,locked_follow_goal=False,
               motion_source=None,route_index=0,**unused):
        try:
            if self.latest is not None:
                previous=self.latest['scene'].record
                same_lifecycle=all(scene.record[k]==previous[k] for k in ('session_id','generation','frame_id','clock_domain'))
                if same_lifecycle and scene.record['as_of']<previous['as_of']:
                    previous_request=self.latest['request']
                    if (request['request_id']!=previous_request['request_id'] or
                            goal_binding(request)!=goal_binding(previous_request)):
                        self.invalidate('observation_out_of_order')
                    return False
            self.geometry=goal_geometry(self._base_geometry,request)
            self.start_evidence=None
            self.start_status=None
            if not np.isfinite(clock_rate) or clock_rate<=0:raise ValueError('Invalid planning source clock rate')
            if request.get('algorithm','hybrid_astar')!='hybrid_astar':raise ValueError('direct_control_requires_curvature_reference')
            if request['goal_revision']<=self.cancelled.get(request['task_id'],-1):raise ValueError('cancelled_goal_revision')
            clock=scene.record['clock_domain']
            reason=request_status(request,scene,now,clock) or scene_status(scene,now,clock,self.planning,check_navigation=False)
            if (reason=='geometry_future_or_stale' and self.latest is not None and
                    self.latest['scene'] is scene and self.latest['request']==request):
                # The control loop can poll the same scan between sensor updates.
                # tick checks its age; keep the goal identity and cached path for recovery.
                self.current=None
                self._display_failure_map=None
                self.planning_observation=None
                self.reason=reason
                return False
            if reason:raise ValueError(reason)
            rolling=follow_key is None and eligible(request,self.settings)
            if rolling:next_target(request,route_index)
            grid = scene.verify_navigation(now=now, asset=asset, check_asset=True, include_confirmed_free=True)
            endpoint=None
            if (request['mode']=='mapped' or request.get('completion_policy')=='continuous') and (
                    not association_status(scene,asset,self.planning)):
                endpoint=local_goal(request,scene,self.geometry,asset,self.planning)
            # Follow revisions are a replaceable pending goal within a single
            # owner/track and map context. Results still bind to exact goals.
            scope=dict(request,goal=[],goal_revision=0) if follow_key is not None else request
            if follow_key is not None and request['mode']=='local':
                # Fixed vs moving is an endpoint constraint. Keep the worker
                # context, but still check the exact request on every handover.
                scope.pop('allow_follow_goal_adjustment',None)
                scope.pop('follow_face_distance_m',None)
            context=context_binding(scope,scene,asset)
            new_request_id=self.latest is not None and request['request_id']!=self.latest['request']['request_id']
            if self.context is not None and (context!=self.context or follow_key!=self.follow_key or new_request_id):
                self.invalidate('context_changed')
            self.context=context
            self.follow_key=follow_key
            if follow_key is not None and (self.latest is None or
                    goal_binding(request)!=goal_binding(self.latest['request'])):
                if self.failure is not None:
                    self.failure=None;self.next_retry=-np.inf
                    self._display_failure_map=None
                self.planning_observation=None
                self._event('follow_goal_pending',goal_revision=request['goal_revision'],
                            goal=request['goal'],as_of=scene.record['as_of'])
            new_scene=self.latest is None or self.latest['scene'] is not scene
            previous_scene=self.latest['scene'] if self.latest is not None else None
            if rolling and self.latest is not None and route_index!=self.latest['route_index']:
                self._clear_yield()
                if route_index<self.latest['route_index']:raise ValueError('route_progress_regressed')
                self.planning_observation=None
                self.failure=None
                self.failed_blockage_search=None
                self.missed_overlap=None
                self.rolling_attempt=0
                self.corridor_retry_stamp=None
                self.rolling_release=None
                self.rolling_cost_attempt=None
                previous_scene=None
                self.need_replan=True
                self.next_retry=-np.inf
                self.retry_after_observation=None
                if (self.reference is not None and route_index==self.latest['route_index']+1 and
                        self.reference['result'].get('rolling_plan_index')==route_index):
                    current=self.reference
                    previous=current['result']
                    self.reference=self.current=self._revise_rolling_envelope(current,rolling_route_index=route_index,
                        rolling_final=previous['rolling_final_pending'],rolling_final_pending=False,
                        rolling_prefetched_waypoint_index=None,
                        rolling_splice=dict(source_result=previous['result_binding'],source_path_start_index=0,
                                            shared_pose_count=len(previous['path'])))
                    self.need_replan=False
            self.latest=dict(request=copy.deepcopy(request),scene=scene,asset=asset,context=context,
                state=state,motion_source=motion_source,received_mono=time.monotonic(),
                clock_rate=clock_rate,locked_follow_goal=locked_follow_goal,route_index=route_index,rolling=rolling)
            pose=self.geometry.pose(scene.record['localization']['world_from_lidar'])
            evidence=prepare_footprint_evidence(scene,asset)
            contact=FootprintView(grid,scene.geometry,evidence,observed_objects(scene.geometry) if evidence else ())
            start_status=footprint_status(grid,self.geometry,pose,self.planning['safety_margin_m'],polygon_check=contact.check)
            self.start_status=start_status
            if ((locked_follow_goal or 'follow_face_distance_m' in request) and
                    follow_key is not None and endpoint is not None and len(endpoint)==3
                    and (self.reference is None or self.failure)):
                free=footprint_status(grid,self.geometry,endpoint,self.planning['safety_margin_m'])=='free'
                self.latest['endpoint_free']=free
                failure=self.failure
                if (new_scene and failure and failure['reason'] in (
                        'goal_occupied','goal_footprint_occupied','goal_unknown','goal_footprint_unknown')
                        and failure['goal_binding']==goal_binding(request) and scene.record['as_of']>failure['as_of']):
                    # Only a transition wakes the worker. Local and merged maps can disagree.
                    if free and failure.get('endpoint_free') is False:
                        self.next_retry=-np.inf
                    failure['endpoint_free']=free
            if (rolling and 'rolling_reselect_interval_s' in self.settings and previous_scene is not None and
                    scene.record['as_of']>previous_scene.record['as_of'] and
                    (self.reference is not None or self.worker.job is not None or self.rolling_release is not None or
                     self.corridor_retry_stamp is not None)):
                self._update_releases(previous_scene,scene)
            can_use_static=(request['mode']=='mapped' or request.get('completion_policy')=='continuous') and (
                not association_status(scene,asset,self.planning))
            # The worker still checks the whole start footprint on the mapped
            # reference grid. Only the local execution checks require fresh
            # local free evidence under the entire vehicle.
            self.blocked=start_status!='free' and not (can_use_static and start_status=='unknown')
            if start_status=='occupied':
                self.start_occupied_stamp_s=scene.record['as_of']
            if self.diagnostics or start_status=='occupied':
                from .footprint import footprint_details
                self.start_evidence=footprint_details(grid,self.geometry,pose,self.planning['safety_margin_m'],
                    source_snapshot=scene.geometry if start_status=='occupied' else None)
                self.start_evidence.update(status=start_status,pose=pose.tolist(),scene_binding=scene.record['input_fingerprint'],
                    frame_id=grid.metadata['frame_id'],source_stamp_s=scene.record['as_of'])
            if self.blocked:
                self.reason='start_footprint_not_free'
            elif self.reason not in ('reference_obstructed_by_new_observation',
                                     'reference_unconfirmed_by_new_observation'):
                self.reason=None
            # An interrupted crossing keeps only a non-executable candidate.
            # Recheck the entire remaining route on a fresh scan before reuse.
            if self.blocked or now>=self.yield_until+self.planning['max_geometry_age_s']:
                self._clear_yield()
            candidate=self.reference or self.yield_reference
            if new_scene and candidate is not None:
                previous_validation=reference_validation_stamp(candidate)
                validation_gap=scene.record['as_of']-previous_validation
                issue=('reference_future_or_stale' if rolling and validation_gap>self.settings['max_age_s']
                       else self._new_geometry_issue(candidate,scene,asset,now,grid=grid))
                if issue is None and not self._reference_inside_work_extent(candidate,scene,asset):
                    issue='reference_outside_work_extent'
                if self.yield_reference is None and issue is not None:
                    if self.blocked or not rolling or validation_gap>self.settings['max_age_s']:
                        kept=None
                        trim_reason=('start_footprint_not_free' if self.blocked else
                                     'reference_future_or_stale' if rolling else 'not_rolling')
                    elif (issue=='reference_obstructed_by_new_observation' and now<self.yield_until
                            and self.worker.job is None and not self.need_replan):
                        self.yield_reference=candidate
                        kept,trim_reason=None,'yielding_at_crossing'
                    else:
                        kept,trim_reason=self._trim_rolling(self.reference,scene,asset,now,grid,contact)
                    self._event('reference_withdrawn' if kept is None else 'rolling_prefix_retained',
                                reason=issue,prefix_rejection=trim_reason,as_of=scene.record['as_of'],
                                reference_binding=self.reference['binding'])
                    self.reference=self.current=kept
                    self.planning_observation=None
                    self._display_reference_map=None
                    self.reason=issue
                    self.need_replan=True
                    self.next_retry=-np.inf
                if self.yield_reference is not None:
                    self._review_yield(scene,now,issue)
                elif (issue is None and rolling and start_status=='free' and
                      validation_gap>=self.settings['revalidate_s']):
                    record=scene.record
                    self.reference=self.current=self._update_envelope(self.reference,
                        revalidation=dict(as_of=record['as_of'],scene=record['input_fingerprint']))
                    if (self.planning_observation or {}).get('status')=='clear':
                        result=self.reference['result']
                        self.planning_observation=planning_observation(request,record,source='reference',
                            status='clear',reason=None,max_age_s=self.settings['max_age_s'],
                            result_binding=result['result_binding'],route_index=route_index,
                            final_endpoint=bool(result['rolling_final'] and request.get('goal_behavior')=='stop'))
                    self._event('reference_revalidated',as_of=record['as_of'],
                                reference_binding=self.reference['binding'])
            self._event('observation',as_of=scene.record['as_of'],scene=scene.record['input_fingerprint'])
            return True
        except (ValueError,KeyError,TypeError) as error:
            if self.context is not None:
                self.invalidate(str(error))
            else:
                self.reason=str(error)
            return False

    def note_control(self,packet):
        """Only distinct, goal-matched source scans can establish sustained blockage."""
        if self.latest is None:return None
        observed=control_planning_observation(packet,self.latest['scene'],self.planning['max_geometry_age_s'])
        if observed is None:return None
        expected=self.current['result']['request'] if self.current and self.follow_key else self.latest['request']
        if observed['goal_binding']!=goal_binding(expected) or observed['request_id']!=expected['request_id']:
            return None
        proposal=packet['proposal']
        pending=np.asarray(proposal.get('velocity'),float)
        if pending.shape==(2,) and np.isfinite(pending).all():
            self.pending_motion=pending
        reference_binding=proposal.get('reference_binding')
        if reference_binding and (self.reference is None or self.reference['binding']!=reference_binding):
            return None
        if self.reference and proposal.get('reference_binding')==self.reference['binding']:
            if (self.latest['rolling'] and proposal.get('status')=='candidate'
                    and proposal.get('policy_epoch')==self.policy_epoch):
                interaction=(proposal.get('pedestrian_policy')=='interaction' and
                             self.planning['people']['comfort']>0.)
                conflict=proposal.get('pedestrian_conflict') or {}
                until=conflict.get('yield_until_s')
                if (interaction and conflict.get('strategy') in ('yield','wait') and
                        type(until) in (float,int) and np.isfinite(until)):
                    self.yield_until=min(until,packet['stamp_s']+self.planning['people']['horizon_s'])
                    identity=conflict.get('interaction_identity')
                    self.yield_identity=tuple(identity) if isinstance(identity,(tuple,list)) and len(identity)==3 else None
                    stamp=conflict.get('yield_observed_s')
                    since=conflict.get('stopped_since_s')
                    self.yield_observed=stamp if type(stamp) in (int,float) and stamp<=packet['stamp_s'] else None
                    self.yield_stopped_since=(since if self.yield_observed is not None and type(since) in (int,float)
                                              and 0<=stamp-since<STOP_CONFIRM_S else None)
                elif conflict.get('strategy') or not interaction:
                    self._clear_yield()
            index=proposal.get('verified_path_index')
            if type(index) is int and 0<=index<len(self.reference['result']['path']):
                if proposal.get('reference_join')=='timed_people_detour':
                    index=max(index,self._cursor(self.reference))
                self.path_cursor=self.reference['binding'],index
        kind=observed['kind']
        if kind=='reference_join_failed':
            if self.reference and proposal.get('reference_binding')==self.reference['binding']:
                self.force_new_route_after=self.sequence
                self.reference=self.current=self._display_reference_map=None
                self.need_replan=True
                self.next_retry=-np.inf
                self.reason=proposal.get('reason') or kind
        if kind!='waiting_for_person':
            self.person_progress.clear()
            self.person_search_due=False
        if kind not in ('local_control_blocked','waiting_for_person','passage_unconfirmed'):
            self.blockage_key=self.control_blocked_since=self.last_blockage_stamp=None
            return observed
        stamp=observed['source_stamp_s']
        key=(observed['goal_binding'],kind)
        if kind=='waiting_for_person':
            conflict=proposal.get('pedestrian_conflict')
            self.person_search_due=self._person_blockage(
                conflict,stamp,(key,reference_binding,(conflict or {}).get('section')))
            observed['person_search_due']=self.person_search_due
        if self.blockage_key!=key or self.last_blockage_stamp is None or (
                stamp-self.last_blockage_stamp>self.planning['max_geometry_age_s']):
            self.blockage_key=key
            self.control_blocked_since=self.last_blockage_stamp=stamp
        if stamp>self.last_blockage_stamp:
            self.last_blockage_stamp=stamp
            if (kind!='waiting_for_person' and
                    stamp-self.control_blocked_since>=self.settings['control_blockage_confirm_s']):
                self.need_replan=True
        if kind=='local_control_blocked' and stamp-self.control_blocked_since>=self.settings['control_blockage_confirm_s']:
            observed['status']='blocked'
        return observed

    def tick(self,*,now,clock_domain):
        mono=time.monotonic()
        if self.latest is not None:
            reason=request_status(self.latest['request'],self.latest['scene'],now,clock_domain)
            if reason:
                self.invalidate(reason)
        response=self.worker.poll()
        if response is not None:
            job,reply=response
            submitted_blockage=self.inflight_blockage_search
            self.inflight_blockage_search=None
            submitted_release=self.rolling_inflight_release
            self.rolling_inflight_release=None
            transient_input=False
            rolling=job.get('rolling')
            reselect=None if rolling is None else rolling.get('reselect')
            if self.diagnostics:
                self.last_reply=(job,{key:value for key,value in reply.items() if key!='display_map'})
            fields=dict(role='reference',job_id=job['job_id'],as_of=job['scene'].record['as_of'],
                goal_revision=job['request']['goal_revision'],
                elapsed_ms=(mono-job['sent_mono'])*1000,compute_ms=reply['compute_s']*1000)
            if 'cpu_s' in reply:
                fields['worker_process_cpu_ms']=reply['cpu_s']*1000
            if reselect is not None:
                fields.update(reselection_trigger=reselect.get('trigger'),release_as_of=reselect.get('release_as_of'))
            envelope=reply.get('result')
            result=envelope.get('result') if isinstance(envelope,dict) else None
            if isinstance(result,dict):
                fields['result_status']=result.get('status');fields['result_reason']=result.get('reason')
                fields['search_attempts']=result.get('search_attempts',[])
                if 'follow_goal_adjustment' in result:
                    fields['follow_goal_adjustment']=result['follow_goal_adjustment']
                if 'reference_search_frame' in result:
                    fields['reference_search_frame']=result['reference_search_frame']
                if 'rolling_stage' in result:
                    fields['rolling_stage']=result['rolling_stage']
                    fields['rolling_plan_index']=result['rolling_plan_index']
            try:
                same_context=(self.latest is not None and job['epoch']==self.epoch and job['context']==self.context)
                previous_observation=self.planning_observation
                if same_context and rolling is not None and rolling['route_index']!=self.latest['route_index']:
                    transient_input=True
                    raise ValueError('superseded_route_progress')
                if reselect is None and same_context and job['request']['request_id']==self.latest['request']['request_id']:
                    self.planning_observation=None
                if (reselect is None and self._display_failure_map is not None and same_context and
                        goal_binding(job['request'])==goal_binding(self.latest['request'])):
                    self._display_failure_map=None
                if reply['error']:raise ValueError(reply['error'])
                if not same_context:raise ValueError('superseded_context')
                if reselect is not None and (self.reference is None or self.need_replan or self.start_status!='free' or
                        now-reference_validation_stamp(self.reference)>self.settings['max_age_s']):
                    raise ValueError('rolling_reselection_source_unavailable')
                if job.get('policy_epoch', self.policy_epoch)!=self.policy_epoch:
                    transient_input=True
                    raise ValueError('superseded_pedestrian_policy')
                if job.get('people_detour') and (
                        not self.person_search_due or
                        self.blockage_key!=(goal_binding(job['request']),'waiting_for_person') or
                        self.last_blockage_stamp is None or
                        not 0<=self.latest['scene'].record['as_of']-self.last_blockage_stamp<=self.planning['max_geometry_age_s']):
                    transient_input=True
                    raise ValueError('people_blockage_cleared')
                if self.force_new_route_after is not None and job['job_id']<=self.force_new_route_after:
                    transient_input=True
                    raise ValueError('reference_predates_failed_join')
                if (self.start_occupied_stamp_s is not None and
                        job['scene'].record['as_of']<=self.start_occupied_stamp_s):
                    transient_input=True
                    raise ValueError('reference_predates_occupied_start')
                requested=self.latest['request'] if self.follow_key is None else job['request']
                check_reference(envelope,requested,self.latest['scene'],self.latest['asset'],self.settings['max_age_s'],require_path=False)
                if rolling is not None and now-envelope['as_of']>self.settings['max_age_s']:
                    transient_input=True
                    raise ValueError('reference_future_or_stale')
                requested_goal=goal_binding(requested)
                superseded=requested_goal!=goal_binding(self.latest['request'])
                if (job['request']['request_id']!=requested['request_id'] or
                        result['request'].get('request_id')!=requested['request_id'] or
                        result['request_binding']!=fingerprint(job['request']) or
                        result['input_binding']['scene']!=job['scene'].record['input_fingerprint'] or
                        envelope['as_of']!=job['scene'].record['as_of']):
                    raise ValueError('reference_source_mismatch')
                splice=None
                if 'off_prefix' in job:
                    active=self.reference
                    if (active is None or
                            (active['result']['result_binding'],self._cursor(active))!=job['off_prefix'] or
                            self._overlap_confirmed(np.asarray(active['result']['path']),
                                                    self._cursor(active),self.latest['scene'])):
                        transient_input=True
                        raise ValueError('rolling_backup_superseded')
                if rolling is not None and 'prefix' in rolling:
                    active=self.reference
                    if active is None or active['result']['result_binding']!=rolling['source_result']:
                        transient_input=True
                        raise ValueError('rolling_source_reference_changed')
                    current_index=self._cursor(active)
                    shared_end=rolling['prefix_start']+len(rolling['prefix'])-1
                    if not rolling['prefix_start']<=current_index<shared_end:
                        transient_input=True
                        raise ValueError('rolling_overlap_passed')
                    old = np.asarray(active['result']['path'])
                    if not self._overlap_confirmed(old, current_index, self.latest['scene']):
                        if reselect is None and active['result'].get('rolling_stage')=='stopping_prefix':
                            self.missed_overlap=(rolling['source_result'],current_index)
                        transient_input=True
                        raise ValueError('rolling_overlap_progress_unconfirmed')
                    if result.get('status')=='path_found':
                        splice=result.get('rolling_splice')
                        poses=np.asarray(result['path'])
                        if (splice is None or splice['source_result']!=rolling['source_result'] or
                                splice['source_path_start_index']!=rolling['prefix_start'] or
                                splice['shared_pose_count']!=len(rolling['prefix']) or
                                not np.array_equal(poses[:len(rolling['prefix'])],rolling['prefix']) or
                                not splice_matches(poses[:len(rolling['prefix'])],poses[len(rolling['prefix'])-1:],
                                                   waypoint='target_index' in rolling)):
                            transient_input=True
                            raise ValueError('rolling_overlap_mismatch')
                        splice_cursor=current_index-rolling['prefix_start']
                if reselect is not None:
                    active=self.reference
                    if (active is None or active['result']['result_binding']!=rolling['source_result'] or
                            self.latest['route_index']!=rolling['route_index']):
                        raise ValueError('rolling_source_reference_changed')
                    if result['status']!='path_found' or result.get('conditional_reference'):
                        raise ValueError(result['reason'] or 'rolling_reselection_unconfirmed')
                    poses=np.asarray(result['path'])
                    # The controller may have advanced several short edges.
                    if not self._overlap_confirmed(poses,0,self.latest['scene']):
                        raise ValueError('rolling_reselection_start_changed')
                    finish=np.asarray(reselect['finish'])
                    if (result['rolling_plan_index']!=rolling['route_index'] or
                            result['rolling_route_index']!=rolling['route_index'] or
                            result['rolling_endpoint']!=reselect['endpoint'] or
                            any(result[key]!=active['result'][key] for key in (
                                'rolling_reaches_waypoint','rolling_final','rolling_final_pending')) or
                            np.linalg.norm(poses[-1,:2]-finish[:2])>1e-5 or
                            abs(wrap(poses[-1,2]-finish[2]))>1e-5):
                        raise ValueError('rolling_reselection_endpoint_changed')
                    comparison=result.get('rolling_reselection_score')
                    if comparison is None:
                        raise ValueError('rolling_reselection_score_unavailable')
                    if (comparison['source_result']!=rolling['source_result'] or
                            comparison['scene_binding']!=job['scene'].record['input_fingerprint']):
                        raise ValueError('rolling_reselection_score_source_mismatch')
                    old_score=comparison['old']['path_score_m']
                    new_score=comparison['new']['path_score_m']
                    if any(type(value) not in (int,float) or not np.isfinite(value) or value<0.
                           for value in (old_score,new_score)):
                        raise ValueError('rolling_reselection_score_unavailable')
                    new_length=path_distance(poses)
                    gain=old_score-new_score
                    minimum=required_score_gain(self.settings,old_score)
                    fields.update(reselection_score_gain_m=gain,
                        reselection_length_gain_m=reselect['old_length_m']-new_length)
                    if gain<minimum:
                        raise ValueError('rolling_reselection_insufficient_gain')
                    # An optional shortcut must not abandon a usable bypass
                    # for a route that is still blocked in the latest scene.
                    latest=self.latest['scene']
                    people=PeopleModel.for_scene(latest,self.planning['people'])
                    frame=latest.record['frame_id']
                    path=self._path_in_frame(result,latest,frame)
                    margin=self.planning['safety_margin_m']
                    if (people.blocking_circles(path,self.geometry,margin,now) and
                            not people.blocking_circles(self._remaining_path(active,latest,frame),
                                                        self.geometry,margin,now)):
                        self.rolling_cost_attempt=None
                        raise ValueError('rolling_reselection_person_blocked')
                snapshot=reply.get('display_map') if self.display_enabled and job.get('display_enabled') else None
                if snapshot is not None and (not isinstance(snapshot,dict) or
                        snapshot.get('job_id')!=job['job_id'] or snapshot.get('reference_binding')!=envelope['binding'] or
                        snapshot.get('goal_binding')!=requested_goal or snapshot.get('stamp_s')!=envelope['as_of'] or
                        snapshot.get('frame_id')!=result.get('reference_search_frame')):
                    snapshot=None
                if result['status']!='path_found' or len(result.get('path',[]))<2:
                    if superseded:
                        transient_input=True
                        raise ValueError('pending_follow_goal_changed')
                    if result.get('reason') in ('navigation_prior_future_or_stale','geometry_future_or_stale'):
                        transient_input=True;self.failure=None;self.planning_observation=None
                        raise ValueError(result['reason'])
                    if job.get('people_detour') and self.reference is not None:
                        # The temporary search included the person's current footprint. Its negative
                        # outcome does not invalidate a corridor on the underlying measured map.
                        self.need_replan=False
                        self.planning_observation=planning_observation(requested,job['scene'].record,
                            source='reference',status='unknown',reason='waiting_for_person',
                            max_age_s=self.settings['max_age_s'],kind='waiting_for_person')
                        raise ValueError('waiting_for_person')
                    retained=rolling is not None and self.reference is not None
                    if rolling is not None and result['reason'] in (
                            'rolling_search_region_disconnected','rolling_scene_corridor_unavailable',
                            'returned_path_search_budget_exceeded','returned_path_no_curvature_route'):
                        if not retained or self.reference['result'].get('rolling_stage')=='stopping_prefix':
                            self.corridor_retry_stamp=job['scene'].record['as_of']
                    current_target=rolling is not None and 'target_index' not in rolling
                    current_goal_occupied=current_target and result['reason'] in ('goal_occupied','goal_footprint_occupied')
                    # A failed lookahead is not a stall while a usable leg remains.
                    unconfirmed=(current_target and result['reason'] in UNKNOWN_GOAL_REASONS and
                        (not retained or (not self.reference['result'].get('rolling_final') and
                         path_distance(self._remaining_path(self.reference,self.latest['scene'],
                            self.reference['result']['frame_id']))<=self.settings['rolling_overlap_m'])))
                    if retained and not (current_goal_occupied or unconfirmed):
                        self.planning_observation=previous_observation
                        self.rolling_attempt+=1
                        self.need_replan=True
                        raise ValueError(result['reason'])
                    # A negative result withdraws the path for that goal. A
                    # compatible active path may still work up to its endpoint
                    # while a different pending follow goal is unreachable.
                    active=self.reference
                    if not retained and (result['status']=='no_path' or 'follow_last_evidence_binding' in requested) and (self.follow_key is None or active is None or
                            goal_binding(active['result']['request'])==goal_binding(requested)):
                        if (active is not None and job['scene'].record['input_fingerprint']!=
                                self.latest['scene'].record['input_fingerprint']):
                            # The active path has already been checked against the newer scene.
                            # Retry on the normal failure budget without replacing that evidence.
                            self.planning_observation=previous_observation
                            raise ValueError('negative_reference_from_older_observation')
                        self.reference=self.current=None
                        self._display_reference_map=None
                    if retained:
                        self.need_replan=True
                    else:
                        self.failure=dict(request_binding=fingerprint(job['request']),reason=result['reason'],
                            endpoint_free=job.get('endpoint_free'),
                            goal_binding=goal_binding(job['request']),
                            as_of=job['scene'].record['as_of'],job_id=job['job_id'])
                    kind='route_blocked' if unconfirmed else blockage_kind(result,requested)
                    details={}
                    if rolling is not None:
                        target,terminal=next_target(requested,rolling['route_index'])
                        details.update(route_index=rolling['route_index'],final_endpoint=bool(
                            terminal and requested.get('goal_behavior')=='stop'))
                        if kind=='destination_occupied' and not terminal:kind='route_blocked'
                    if rolling is not None:self.rolling_attempt+=1
                    self.planning_observation=planning_observation(requested,job['scene'].record,
                        source='reference',status='blocked' if kind else 'unknown',reason=result['reason'],
                        max_age_s=self.settings['max_age_s'],kind=kind,result_binding=result['result_binding'],**details)
                    position=blocked_position(result,requested) if kind else None
                    if rolling is not None and kind and (current_goal_occupied or unconfirmed):
                        position=target[:2].tolist()
                    if position is not None:
                        self.planning_observation['blocked_position']=position
                    self._display_failure_map=snapshot
                    raise ValueError('reference_has_no_path')
                if submitted_release is not None:
                    latest_scene=self.latest['scene']
                    if (latest_scene.record['input_fingerprint']!=job['scene'].record['input_fingerprint'] and
                            not len(retain_released_cells(latest_scene.geometry,submitted_release,
                                min_stamp=latest_scene.record['as_of']-self.settings['max_age_s']))):
                        raise ValueError('rolling_reselection_release_unconfirmed')
                issue=self._new_geometry_issue(envelope,self.latest['scene'],self.latest['asset'],now,
                    poses=None if splice is None else poses[splice_cursor:])
                if issue is not None:
                    transient_input=True
                    raise ValueError(issue)
                if not self._reference_inside_work_extent(envelope,self.latest['scene'],self.latest['asset']):
                    transient_input=True
                    raise ValueError('reference_outside_work_extent')
                if self.follow_key is not None:
                    if not self._compatible_follow(requested,self.latest):
                        transient_input=True
                        raise ValueError('pending_follow_goal_changed')
                    self.follow_revision=requested['goal_revision']
                self.reference=self.current=reply['result'];self.need_replan=False;self.failure=None;self.retry_after_observation=None
                # A fresh search already saw earlier releases. Keep changes
                # during the query, and keep all evidence for a reused prefix.
                if rolling is not None and splice is None and self.rolling_release is not None:
                    cells=self.rolling_release
                    newer=cells[:,2]>envelope['as_of']
                    self.rolling_release=cells[newer] if newer.any() else None
                self._clear_yield()
                self.missed_overlap=None
                self.failed_blockage_search=None
                if job.get('people_detour'):
                    self.person_progress.clear()
                    self.person_search_due=False
                    self.blockage_key=self.control_blocked_since=self.last_blockage_stamp=None
                if splice is not None:self.path_cursor=envelope['binding'],splice_cursor
                if rolling is not None:self.rolling_attempt=0
                if reselect is not None:self.rolling_cost_attempt=result['result_binding']
                self.force_new_route_after=None
                self._display_reference_map=snapshot;self._display_failure_map=None
                details={} if rolling is None else dict(route_index=rolling['route_index'],
                    final_endpoint=bool(result.get('rolling_final') and requested.get('goal_behavior')=='stop'))
                self.planning_observation=planning_observation(requested,job['scene'].record,
                    source='reference',status='clear',reason=None,max_age_s=self.settings['max_age_s'],
                    result_binding=result['result_binding'],**details)
                self._event('reference_ready',**fields)
            except (ValueError,KeyError,TypeError) as error:
                if reselect is not None:
                    self._event('reselection_discarded',reason=str(error),**fields)
                else:
                    self.reason=str(error)
                    freshness_failure=(same_context and self.reason in
                        ('navigation_prior_future_or_stale','geometry_future_or_stale'))
                    if freshness_failure:
                        transient_input=True
                        # The input used to recheck a successful path can be old
                        # too. Wait for a newer scene and skip the failure backoff.
                        self.last_sent=-np.inf
                        retry_stamp=self.latest['scene'].record['as_of']
                    else:
                        retry_stamp=job['scene'].record['as_of']
                    self.retry_after_observation=retry_stamp if transient_input and self.reason!='superseded_route_progress' else None
                    delay=self.settings['failure_retry_s']
                    # A stopping prefix alone cannot justify another fast cycle
                    # of near, expanded and detour searches in a blocked corridor.
                    if rolling is not None and (self.rolling_attempt<=2 or
                            (self.reference is not None and self.corridor_retry_stamp is None)):
                        delay=self.settings['rolling_retry_s']
                    if (same_context and submitted_blockage is not None and self.reference is not None and
                            not (self.reason=='rolling_overlap_progress_unconfirmed' and self.missed_overlap is not None) and
                            self.reason in ('waiting_for_person','rolling_splice_unconfirmed',
                                            'rolling_overlap_progress_unconfirmed')):
                        self.failed_blockage_search=submitted_blockage
                        self.blockage_comparison=None
                        delay=self.settings['failure_retry_s']
                        transient_input=False
                    self.next_retry=mono if transient_input else mono+delay
                    self._event('discarded',reason=str(error),transient_input=transient_input,
                        retry_after_s=max(0.,max(self.next_retry,self.last_sent+self._retry_period())-mono),**fields)
        if self.worker.job is not None and mono-self.worker.job['sent_mono']>self.settings['timeout_s']:
            optional=(self.worker.job.get('rolling') or {}).get('reselect') is not None
            self.worker.restart();self._event('timeout',role='reference',reselection=optional)
            self.rolling_inflight_release=None
            self.inflight_blockage_search=None
            if not optional:
                self.reason='reference_timeout'
                self._display_failure_map=None
                self.planning_observation=None
                self.next_retry=mono+self.settings['failure_retry_s']
        if not self.worker.ready and mono-self.worker.started>self.settings['startup_timeout_s']:
            self.worker.restart();self.reason='reference_worker_startup_timeout'
        if self.latest is None:return self.status(now=now,clock_domain=clock_domain)
        item=self.latest;scene=item['scene'];r=scene.record
        reason=scene_status(scene,now,clock_domain,self.planning)
        if reason or mono-item['received_mono']>self.planning['max_geometry_age_s']:
            self.current=None;self.reason=reason or 'observation_wall_stale'
            self._display_failure_map=None
            self.planning_observation=None
            self.start_status=None
            return self.status(now=now,clock_domain=clock_domain)
        if self.blocked and self.start_status=='occupied':
            self.reference=self.current=self.planning_observation=None
            self._display_reference_map=self._display_failure_map=None
            self.reason='start_footprint_not_free'
            return self.status(now=now,clock_domain=clock_domain)
        # A transient input outage must not permanently hide a retained valid
        # reference. Restore only after checking the original source time and
        # current task/map identity; DWA still certifies the current geometry.
        if self.reference is not None:
            try:
                accepted=self.reference['result']['request'] if self.follow_key is not None else item['request']
                if self.follow_key is not None and not self._compatible_follow(accepted,item,retained=self.reference):
                    self.reference=None
                    self._display_reference_map=None
                    raise ValueError('reference_follow_goal_changed')
                check_reference(self.reference,accepted,scene,item['asset'],self.settings['max_age_s'])
                if item['rolling'] and now-reference_validation_stamp(self.reference)>self.settings['max_age_s']:
                    raise ValueError('reference_future_or_stale')
                self.current=self.reference
            except (ValueError,KeyError,TypeError) as error:
                self.current=None;self.reason=str(error)
        expired=self.current is None or (not item['rolling'] and
            r['as_of']-self.current['as_of']>=self.settings['revalidate_s'])
        new_follow_goal=(self.follow_key is not None and self.current is not None and
                         goal_binding(self.current['result']['request'])!=goal_binding(item['request']))
        if new_follow_goal:
            previous=self.current['result']['request']
            latest=item['request']
            # The current path already passed identity, direction and geometry
            # checks. Let small changes accumulate while its endpoint is distant.
            if (len(previous['goal'])==len(latest['goal'])==2 and previous['mode']==latest['mode']
                    and not self.current['result'].get('follow_goal_adjustment')
                    and goal_binding(dict(previous,goal=latest['goal'],goal_revision=latest['goal_revision']))==goal_binding(latest)):
                distance=np.linalg.norm(np.subtract(previous['goal'],latest['goal']))
                pose=np.asarray(r['localization']['world_from_lidar'])
                if previous['mode']=='mapped':
                    pose=np.asarray(r['prior']['map_from_local'])@pose
                remaining=np.linalg.norm(np.subtract(previous['goal'],self.geometry.pose(pose)[:2]))
                new_follow_goal=(distance>self.settings['follow_goal_delta_m']*.5 or remaining<=2*self.geometry.radius)
        rolling=None
        rolling_due=False
        reselect=None
        released=None
        if self.failed_blockage_search is not None and (mono>=self.next_retry or self._blockage_search_changed(item)):
            self.failed_blockage_search=None
            self.next_retry=-np.inf
        if item['rolling'] and mono<self.next_retry and self._corridor_changed(item):
            self.next_retry=-np.inf
        if self.yield_reference is not None and now>=self.yield_until+self.planning['max_geometry_age_s']:
            self._clear_yield()
        ready=(self.yield_reference is None and not self.blocked and self.worker.ready and self.worker.job is None and
               mono-self.last_sent>=self._retry_period() and mono>=self.next_retry and
               (self.retry_after_observation is None or r['as_of']>self.retry_after_observation))
        if item['rolling']:
            rolling=dict(route_index=item['route_index'],expand=self.rolling_attempt%3>0,
                         detour=self.rolling_attempt%3==2)
            if self.current is not None:
                active=self.current['result']
                if (active.get('rolling_route_index')==item['route_index'] and
                        active.get('rolling_plan_index')==item['route_index'] and not active.get('rolling_final')):
                    poses=np.asarray(active['path'])
                    cursor=self._cursor(self.current)
                    remaining=self._remaining_path(self.current,scene,active['frame_id'])
                    length=path_distance(remaining)
                    reaches=active.get('rolling_reaches_waypoint',True)
                    _,semantic_final=next_target(item['request'],item['route_index'])
                    prepare_waypoint=reaches and not semantic_final
                    rolling_due=(not reaches or prepare_waypoint) and length<=self.settings['rolling_horizon_m']+.1
                    # Preserve a checked overlap ahead, retrying from the
                    # measured start when the interface is already too close.
                    anchor=(len(poses)-1 if prepare_waypoint and cursor<len(poses)-1 else
                            overlap_index(poses,cursor,self.settings['rolling_overlap_m'],self.settings['rolling_overlap_m'])
                            if not reaches else None)
                    if anchor is not None:
                        start=max(0,cursor-1)
                        rolling.update(prefix=poses[start:anchor+1].tolist(),prefix_start=start,
                                       verified_path_index=cursor,source_result=active['result_binding'])
                        if prepare_waypoint:rolling['target_index']=item['route_index']+1
                    elif length>2*self.settings['rolling_overlap_m']:
                        # Wait for another usable join when the remaining path
                        # still provides room to move. Genuine blockage can replan.
                        rolling_due=False
            if (ready and not rolling_due and not expired and not self.need_replan and
                    self.force_new_route_after is None and 'target_index' not in rolling):
                opportunity=self._reselection(item,mono,allow_clearance=self.blockage_key is None)
                if opportunity is not None:
                    reselect,released=opportunity
        waiting_for_person=(self.reference is not None and
            self.blockage_key==(goal_binding(item['request']),'waiting_for_person') and
            self.last_blockage_stamp is not None and
            0<=r['as_of']-self.last_blockage_stamp<=self.planning['max_geometry_age_s'] and
            self.person_search_due and item['request']['mode']=='mapped' and
            item['request'].get('completion_policy','goal')=='goal' and
            not item['request'].get('use_local_approach') and
            not any(k in item['request'] for k in ('follow_last_evidence_binding','search_bounds',
                                                    'route_target','route_goal_selection')) and
            mono-self.person_search_mono>=self.settings['person_search_interval_s'] and
            self.last_blockage_stamp-self.control_blocked_since>=self.settings['person_blockage_confirm_s']-1e-8)
        if ready and (expired or self.need_replan or new_follow_goal or rolling_due or reselect is not None
                      or waiting_for_person):
            self.sequence+=1
            job=dict(job_id=self.sequence,epoch=self.epoch,context=self.context,request=item['request'],scene=scene,
                asset=item['asset'],sent_mono=mono,now=now,clock_rate=item['clock_rate'])
            if self.diagnostics or self.profile_search:job['profile_search']=True
            if 'endpoint_free' in item:job['endpoint_free']=item['endpoint_free']
            if waiting_for_person and rolling is not None:
                # A blockage search has to be free to leave the old prefix.
                # Start again toward the current waypoint.
                rolling=dict(route_index=item['route_index'],expand=True,detour=self.rolling_attempt%3==2)
                reselect=None
            if reselect is not None:
                rolling=reselect
            from .motion import reference_start_motion
            state=item['motion_source'](scene) if item.get('motion_source') else item.get('state')
            motion=reference_start_motion(state,scene,self.motion)
            if motion is not None:job['start_motion']=motion
            # Let a moving vehicle rejoin on the first try. If that splice
            # failed at the same cursor, prepare a replacement on a new scan.
            restart_from_pose = (reselect is None and rolling is not None and 'prefix' in rolling
                and self.current['result'].get('rolling_stage') == 'stopping_prefix'
                and motion is not None and (not any(motion['velocity_and_stopping_travel'][:2])
                    or self.missed_overlap==(rolling['source_result'],cursor))
                and not self._overlap_confirmed(poses, cursor, scene))
            if restart_from_pose:
                # Even a stopped vehicle can rejoin while the replacement is in flight.
                job['off_prefix']=(rolling['source_result'],cursor)
                rolling = dict(route_index=item['route_index'], expand=rolling['expand'], detour=rolling['detour'])
            if rolling is not None:
                job['rolling']=rolling
            if restart_from_pose or self.force_new_route_after is not None or reselect is not None:
                job['fresh_route']=True
            elif self.reference and self.path_cursor and self.path_cursor[0]==self.reference['binding']:
                job['verified_reference_cursor']=dict(result_binding=self.reference['result']['result_binding'],
                                                       path_index=self.path_cursor[1])
            if reselect is None and waiting_for_person:
                self.person_search_mono=mono
                job['policy_epoch']=self.policy_epoch
                prior=self.reference['result']
                index=self.path_cursor[1] if self.path_cursor and self.path_cursor[0]==self.reference['binding'] else 0
                job['people_detour']=dict(path=prior['path'][index:],frame_id=prior['frame_id'],
                    minimum_gain_s=self.settings['rolling_reselect_gain_m']/self.motion['max_forward_mps'],
                    linear_mps=self.motion['max_forward_mps'],reverse_mps=self.motion['max_reverse_mps'],
                    angular_rps=self.motion['max_angular_rps'])
            if self.display_enabled and (self.display_subscribed is None or self.display_subscribed()):
                job['display_enabled']=True
            if reselect is None and (job.get('people_detour') or (rolling is not None and 'prefix' in rolling)):
                self.inflight_blockage_search=self._blockage_search_evidence(item)
            if reselect is not None:
                job['policy_epoch']=self.policy_epoch
            self.worker.send(job);self.last_sent=mono;self.retry_after_observation=None
            self.corridor_retry_stamp=None
            if reselect is not None:
                self.rolling_release=None
                self.rolling_inflight_release=released
                self.rolling_cost_attempt=reselect['source_result']
                self.last_reselection=mono
            self._event('submitted',role='reference',job_id=self.sequence,as_of=r['as_of'],
                        goal_revision=item['request']['goal_revision'],
                        rolling_stage=None if rolling is None else 'reselection' if reselect is not None else
                        'continuation' if 'prefix' in rolling else 'near')
        return self.status(now=now,clock_domain=clock_domain)

    def _retry_period(self):
        if self.latest is not None and self.latest.get('rolling'):
            return self.settings['rolling_retry_s']
        if (self.follow_key is not None or self.force_new_route_after is not None or
                self.reason in ('reference_obstructed_by_new_observation','reference_unconfirmed_by_new_observation')):
            return min(self.settings['retry_s'],self.settings['follow_retry_s'])
        return self.settings['retry_s']

    def retains_follow_goal(self,issued,pending,follow_key,now):
        """Only bridge the exact waypoint already selected while a replacement is pending."""
        if (self.follow_key!=follow_key or self.blocked or self.current is None or
                self.latest is None or self.latest['request']!=pending or
                len(pending['goal'])!=2 or len(issued['goal'])!=2 or
                issued.get('completion_policy')!='continuous' or pending.get('completion_policy')!='continuous' or
                issued['goal_revision']>=pending['goal_revision'] or
                not 0<=now-reference_validation_stamp(self.current)<=self.settings['max_age_s']):
            return False
        selected=self.current['result']['request']
        if dict(selected,valid_until_s=issued['valid_until_s'])!=issued:return False
        try:
            return self._compatible_follow(selected,self.latest,retained=self.current)
        except (ValueError,KeyError,TypeError):
            return False

    def adjusted_follow_endpoint(self,request,follow_key,scene,asset,now):
        """Only expose a current alternative for this exact person and goal."""
        ref=self.current
        if ref is None or follow_key!=self.follow_key or self.blocked:return None
        selected=(ref['result'].get('follow_goal_adjustment') or {}).get('selected_goal')
        if (selected is None or request['mode']!='local' or
                not 0<=now-ref['as_of']<=self.settings['max_age_s']):return None
        try:
            check_reference(ref,request,scene,asset,self.settings['max_age_s'])
        except (ValueError,KeyError,TypeError):
            return None
        return selected

    def _compatible_follow(self,request,item,*,retained=None):
        latest=item['request']
        if request['goal_revision']<self.follow_revision:return False
        if goal_binding(request)==goal_binding(latest):return True
        if request.get('manual_follow_search') or latest.get('manual_follow_search'):return False
        fixed=(item.get('locked_follow_goal') and len(latest['goal'])==3 or
               request.get('allow_follow_goal_adjustment') is False and len(request['goal'])==3 or
               'follow_face_distance_m' in request or 'follow_face_distance_m' in latest)
        if fixed and (retained is None or request['mode']!='local' or
                       request['goal'][:2]!=latest['goal'][:2] or
                       retained['result'].get('follow_goal_adjustment')):
            return False
        scene,asset=item['scene'],item['asset']
        a=local_goal(request,scene,self.geometry,asset,self.planning)[:2]
        b=local_goal(latest,scene,self.geometry,asset,self.planning)[:2]
        base=self.geometry.pose(scene.record['localization']['world_from_lidar'])[:2]
        if fixed:
            # Only bridge the common approach while the new endpoint is
            # planned. Never use an older final turn or a late worker reply.
            return bool(np.linalg.norm(b-base)>self.geometry.radius and
                        np.linalg.norm(retained['result']['path'][-1][:2]-b)<1e-5)
        return bool(np.linalg.norm(a-b)<=self.settings['follow_goal_delta_m'] and (a-base)@(b-base)>=0.)

    def status(self,*,now,clock_domain):
        request=None
        evidence=None
        if self.latest is not None:
            active=self.latest['request'];record=self.latest['scene'].record
            observed=self.planning_observation
            if (record['clock_domain']==clock_domain and
                    self.reason not in ('geometry_future_or_stale','observation_wall_stale') and not self.blocked):
                if (observed is not None and observed['request_id']==active['request_id'] and
                        observed['goal_binding']==goal_binding(active) and
                        observed['source_stamp_s']<=now<=observed['valid_until_s'] and
                        (observed['status']!='clear' or self.current is not None)):
                    evidence=observed
            elif (self.start_status=='occupied' and self.reason=='start_footprint_not_free' and
                    record['clock_domain']==clock_domain and
                    0<=now-record['as_of']<=self.planning['max_geometry_age_s']):
                evidence=planning_observation(active,record,source='reference',status='blocked',
                    reason='start_footprint_occupied',max_age_s=self.planning['max_geometry_age_s'],
                    kind='route_blocked')
        if self.current is not None and self.follow_key is not None:
            # Refresh only the tracking lease from the current verified track.
            # The original path, goal and observation timestamps stay intact.
            request=dict(self.current['result']['request'],valid_until_s=self.latest['request']['valid_until_s'])
        return dict(status='reference_ready' if self.current is not None else 'unavailable',reason=None if self.current is not None else self.reason or 'waiting_for_background_reference',
            result=self.current,request=request,executable=False,task_completed=False,event_overflow=0,start_evidence=self.start_evidence,
            planning_observation=evidence,
            waiting=dict(worker_ready=self.worker.ready,busy=self.worker.job is not None,blocked=self.blocked,
                retry_remaining_s=max(0.,self.next_retry-time.monotonic()),epoch=self.epoch))
