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
from .footprint import compact_poses,footprint_status,swept_check,wrap
from .map_keepout import local_segments, map_segments, sweep_hits_segments
from .mapped_footprint import FootprintView
from perception.environment.footprint_evidence import prepare_footprint_evidence
from perception.environment.person_objects import observed_objects
from perception.environment.navigation import navigation_geometry
from .overlay import (
    add_unsupported_people_contact, current_contact, flat_navigation, mapped_people_background,
    native_reference_overlay_cells, projected_unresolved_obstacles, reference_overlay_cells,
)
from .rolling import (
    eligible, next_target, overlap_index, path_distance, released_cells, relevant_releases, reselection_anchor,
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
    complete=proposal.get('unattempted_candidates')==0
    status,kind='unknown',None
    if proposal.get('reference_replan_required'):
        kind='reference_join_failed'
    elif proposal.get('yielding_to_person') or (complete and (reason=='predicted_people_collision' or
            reason=='no_admissible_velocity' and rejects=={'predicted_people_collision'})):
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


def load_config(path=None, *, planning_path=None):
    """Read the planning reference section or an explicit standalone reference override."""
    document = yaml.safe_load(Path(path or planning_path or PLANNING_CONFIG_PATH).read_text())
    if not isinstance(document, dict):
        raise ValueError('Invalid reference budgets')
    if not path and planning_path and 'reference' not in document:
        document = yaml.safe_load(PLANNING_CONFIG_PATH.read_text())
    settings = document.get('reference', document) if path else document['reference']
    if not isinstance(settings, dict) or any(
            type(v) not in (int,float) or not np.isfinite(v) or v<=0 for v in settings.values()):
        raise ValueError('Invalid reference budgets')
    if path or planning_path:
        defaults=yaml.safe_load(PLANNING_CONFIG_PATH.read_text())['reference']
        settings={**{key:value for key,value in defaults.items() if key.startswith('rolling_')},**settings}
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
        self.motion=motion;self.geometry=geometry;self.settings=copy.deepcopy(settings) if settings is not None else load_config()
        if 'control_blockage_confirm_s' not in self.settings:
            self.settings['control_blockage_confirm_s']=load_config()['control_blockage_confirm_s']
        self.planning=planning_config(planning,self.settings)
        self.worker=worker_factory(self.planning,geometry)
        self.events=deque(maxlen=512);self.sequence=0;self.epoch=0;self.context=None
        self.latest=None;self.current=None;self.reference=None;self.reason='waiting_for_observation'
        self.cancelled={};self.last_sent=-np.inf;self.next_retry=-np.inf;self.blocked=False;self.need_replan=False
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
        self.blockage_key=None
        self.last_blockage_stamp=None
        self.force_new_route_after=None
        self.path_cursor=None
        self.failed_blockage_search=None
        self.inflight_blockage_search=None
        self.blockage_comparison=None
        self.side_guidance=None
        self.suspended_side_reference=None
        self.side_occlusion_check=None
        self.follow_key=None
        self.follow_revision=-1
        self.pending_motion=None
        self.rolling_attempt=0
        self.rolling_release=None
        self.rolling_inflight_release=None
        self.last_reselection=-np.inf
        self.rolling_clearance_attempt=None
        self.safety_settings=load_safety_config(navigation_execution=True)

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
        self.follow_key=None;self.follow_revision=-1
        self.reason=reason;self.blocked=False;self.need_replan=False;self.last_sent=self.next_retry=-np.inf
        self.failure=None
        self.planning_observation=None
        self.start_status=None
        self.start_occupied_stamp_s=None
        self._display_reference_map=self._display_failure_map=None
        self.retry_after_observation=None
        self.control_blocked_since=None
        self.blockage_key=None
        self.last_blockage_stamp=None
        self.force_new_route_after=None
        self.path_cursor=None
        self.failed_blockage_search=None
        self.inflight_blockage_search=None
        self.blockage_comparison=None
        self.side_guidance=None
        self.suspended_side_reference=None
        self.side_occlusion_check=None
        self.pending_motion=None
        self.rolling_attempt=0
        self.rolling_release=None
        self.rolling_inflight_release=None
        self.last_reselection=-np.inf
        self.rolling_clearance_attempt=None
        if self.worker.job is not None:self.worker.restart()
        self.start_evidence=None
        self._event('invalidated',reason=reason)

    def _map_from_local(self,scene):
        from .planner import se2
        record=scene.record
        world=np.asarray(record['localization']['world_from_lidar'])
        matrix=np.asarray(record['prior']['map_from_local'])
        return se2(self.geometry.pose(matrix@world))@np.linalg.inv(se2(self.geometry.pose(world)))

    def _path_in_frame(self,result,scene,frame):
        poses=np.asarray(result['path'])
        if result['frame_id']==frame:return poses
        from .planner import transform_poses
        map_from_local=self._map_from_local(scene)
        transform=np.linalg.inv(map_from_local) if frame==scene.record['frame_id'] else map_from_local
        return transform_poses(poses,transform)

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
                       scene.record['prior']['map_from_local'][2][2]<np.cos(.15)):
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
                from .people import PeopleModel
                people=PeopleModel(scene,self.planning['people'])
                grid,_,_=people.navigation_grid(scene,include_confirmed_free=True)
            status=self._check_grid_evidence(poses,grid,include_unknown=local_approach,expiry=expiry)
        else:
            status=self._mapped_evidence_status(result,scene,asset,navigation_grid(asset),poses,grid,prefix=prefix)
        if prefix:
            return status
        if status=='occupied':
            return 'reference_obstructed_by_new_observation'
        if status!='free':
            return 'reference_unconfirmed_by_new_observation'
        return None

    def _mapped_evidence_status(self,result,scene,asset,prior,poses,contact,*,prefix=False,person_objects=None):
        from perception.environment.free_memory import remembered_free
        from .people import PeopleModel

        transform=np.linalg.inv(self._map_from_local(scene))
        extent=self.geometry.radius+self.planning['safety_margin_m']+prior.metadata['resolution']
        bounds=(poses[:,:2].min(axis=0)-extent,poses[:,:2].max(axis=0)+extent)
        background=None
        if (person_objects is None and 'follow_last_evidence_binding' not in result['request'] and 'people_detour' not in result and
                scene.geometry.metadata.get('person_objects')):
            people=PeopleModel(scene,self.planning['people'])
            if people.delegated:
                local,_,_=people.navigation_grid(scene,include_confirmed_free=True)
                background=mapped_people_background(people,contact,local)
        local=contact if background is None else background
        flat=flat_navigation(scene.geometry)
        flat_prior=asset.flat_prior if flat else None
        native=native_reference_overlay_cells(prior,local,scene.geometry,transform,
            people_contact=contact if background is not None else None,flat_prior=flat_prior,bounds=bounds,
            person_objects=person_objects)
        if native is None:
            raw=scene.geometry.layers['occupancy']
            dates=remembered_free(scene,asset=asset)
            if dates is not None:
                raw=np.where((raw==-1)&np.isfinite(dates),0,raw)
            local=current_contact(local,scene.geometry)
            y,x,points,hit,free,_=reference_overlay_cells(prior,local,raw,transform,bounds=bounds)
            if background is not None and len(x):
                add_unsupported_people_contact(prior,local,contact,raw,transform,y,x,points,hit,free)
            pending=projected_unresolved_obstacles(prior,local,transform,y,x,points,scene.geometry,
                                                  flat_prior=flat_prior)
        else:
            y,x,hit,free,pending,_=native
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
            hit|=old==100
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

    def _side_guidance_active(self,scene):
        guidance=self.side_guidance
        return (guidance is not None and self.reference is not None and
                guidance['result_binding']==self.reference['result']['result_binding'] and
                0<=scene.record['as_of']-guidance['as_of']<=self.planning['max_geometry_age_s'])

    def _restore_side_reference(self,scene,asset,now,grid):
        """Restore a clipped corridor only after fresh evidence clears the old suffix."""
        original,guidance=self.suspended_side_reference
        active=self.reference
        if (active is None or now-reference_validation_stamp(original)>self.settings['max_age_s'] or
                scene.record['as_of']<=max(guidance['as_of'],reference_validation_stamp(original))):
            self.suspended_side_reference=None
            return False
        if self.start_status!='free':
            return False
        cursor=self._cursor(active)
        result=original['result']
        try:
            check_reference(original,self.latest['request'],scene,asset,self.settings['max_age_s'])
        except ValueError:
            self.suspended_side_reference=None
            return False
        # The controller saw the checked stopping prefix. Describe the
        # exact shared poses so it can retain its previous action.
        trimmed=active['result']
        if trimmed.get('rolling_stage')!='stopping_prefix' or result['path'][:len(trimmed['path'])]!=trimmed['path']:
            self.suspended_side_reference=None
            return False
        frame=result.get('reference_search_frame',result['frame_id'])
        remaining=self._path_in_frame(result,scene,frame)[cursor:]
        if (self._new_geometry_issue(original,scene,asset,now,grid=grid,poses=remaining) is not None or
                not self._reference_inside_work_extent(original,scene,asset)):
            return False
        original=self._revise_rolling_envelope(original,rolling_splice=dict(
            source_result=trimmed['result_binding'],source_path_start_index=0,shared_pose_count=len(trimmed['path'])))
        record=scene.record
        self.reference=self.current=self._update_envelope(original,
            revalidation=dict(as_of=record['as_of'],scene=record['input_fingerprint']))
        self.path_cursor=self.reference['binding'],cursor
        self.suspended_side_reference=None
        self.planning_observation=None
        self.need_replan=False
        self.rolling_attempt=0
        self.failed_blockage_search=None
        self.next_retry=-np.inf
        self._event('side_reference_restored',as_of=record['as_of'],reference_binding=self.reference['binding'])
        return True

    def _side_occlusion_pending(self,item,now):
        """Briefly defer replacing a safely clipped route during loss of one track."""
        if self.suspended_side_reference is None or self.reference is None or self.start_status!='free':
            return False
        from perception.environment.person_objects import circle_view
        original,guidance=self.suspended_side_reference
        scene,asset=item['scene'],item['asset']
        if now-guidance['as_of']>=min(self.settings['control_blockage_confirm_s'],self.planning['people']['max_track_age_s']):
            return False
        key=(scene.record['input_fingerprint'],self.reference['result']['result_binding'],self._cursor(self.reference))
        if self.side_occlusion_check is not None and self.side_occlusion_check[0]==key:
            return self.side_occlusion_check[1]
        contacts=observed_objects(scene.geometry)
        identity=guidance['identity']
        if not any(tuple(obj['identity'])==identity and obj.get('current_only',False) for obj in contacts):
            return False
        background=navigation_geometry(scene,now=now,asset=asset,check_asset=True,
            include_people=False,include_confirmed_free=True)
        other_contacts=[obj for obj in contacts if tuple(obj['identity'])!=identity]
        grid=circle_view(background,other_contacts)
        result=original['result']
        poses=np.asarray(result['path'][self._cursor(self.reference):])
        # Only the observed person's fallback contact can justify waiting.
        # The published stopping prefix and all control checks keep that contact.
        pending=self._mapped_evidence_status(result,scene,asset,navigation_grid(asset),poses,grid,
                                             person_objects=other_contacts)=='free'
        self.side_occlusion_check=key,pending
        return pending

    def _blockage_search_evidence(self,item,previous=None):
        """Record nearby physical evidence without retaining a scene lease."""
        from .people import PeopleModel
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
        people=PeopleModel(scene,self.planning['people'])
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
        minimum_gain=self.settings['rolling_reselect_gain_m']
        clearance_cost=(active.get('path_quality') or {}).get('clearance_cost_m',0.)
        # Use the accepted worker result to decide whether to look again.
        # The next worker compares both suffixes on its own current map.
        clearance_due=(allow_clearance and self.rolling_clearance_attempt!=active['result_binding'] and
            clearance_cost>=minimum_gain and
            scene.record['as_of']-self.current['as_of']>=interval)
        if self.rolling_release is None and not clearance_due:
            return None
        poses=np.asarray(active['path'])
        cursor=self._cursor(self.current)
        anchor=reselection_anchor(poses,cursor,self.settings['rolling_overlap_m']/2)
        if anchor is None or anchor>=len(poses)-1:
            return None
        tail=poses[anchor:]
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
        if stamp is None and not clearance_due:
            return None
        first=max(0,cursor-1)
        rolling=dict(route_index=index,prefix=poses[first:anchor+1].tolist(),prefix_start=first,
            verified_path_index=cursor,source_result=active['result_binding'],reselect=dict(
                finish=poses[-1].tolist(),endpoint=active['rolling_endpoint'],
                reaches_waypoint=active['rolling_reaches_waypoint'],old_suffix=tail.tolist(),
                old_length_m=path_distance(tail),release_as_of=stamp,
                trigger='released_cell' if stamp is not None else 'sustained_clearance_cost'))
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

    def _trim_rolling(self,envelope,scene,asset,now,grid):
        """Retain the portion strictly preceding new collision or unknown evidence."""
        from navigation.safety.guard import predicted_trajectory, _symmetric_motion
        from .motion import interpolate_se2, motion_uncertainty_margin, reference_start_motion
        from .planner import transform_poses

        result=envelope['result']
        if 'rolling_route_index' not in result:
            return None
        frame=result['frame_id']
        remaining=self._remaining_path(envelope,scene,frame)
        check=self._new_geometry_issue(envelope,scene,asset,now,grid=grid,poses=remaining,prefix=True)
        if not isinstance(check,dict) or check.get('last_valid_pose') is None:
            return None
        cursor=self._cursor(envelope)
        source=np.asarray(result['path'])
        end=cursor+check.get('failed_segment',0)
        if end<=cursor or end>=len(source):
            return None
        pose=self.geometry.pose(scene.record['localization']['world_from_lidar'])
        evidence=prepare_footprint_evidence(scene,asset)
        contact=FootprintView(grid,scene.geometry,evidence,observed_objects(scene.geometry) if evidence else ())
        item=self.latest
        state=item['motion_source'](scene) if item['motion_source'] else item['state']
        measured=reference_start_motion(state,scene,self.motion)
        if measured is None:
            return None
        age=now-measured['stamp_s']
        settings=self.safety_settings
        if not 0<=age<=settings['feedback_max_age_s']:
            return None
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
            return None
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
                    if (travel+grid.metadata['resolution']>=distance or
                            sweep_hits_segments(keepouts,self.geometry,points,margin) or
                            swept_check(grid,self.geometry,points,margin,self.planning['max_path_samples'],
                                        prefix=False,polygon_check=contact.check)['status']!='free'):
                        return None
                    map_points=transform_poses(points,self._map_from_local(scene))
                    if self._mapped_evidence_status(result,scene,asset,navigation_grid(asset),map_points,grid)!='free':
                        return None
        path=source[:end+1].tolist()
        return self._revise_rolling_envelope(envelope,
            path=path,rolling_final=False,rolling_final_pending=False,rolling_reaches_waypoint=False,
            rolling_plan_index=result['rolling_route_index'],
            rolling_endpoint=source[end].tolist(),rolling_stage='stopping_prefix',
            footprint_check=dict(status='free',scope='retained_prefix_with_current_exclusion_and_braking_sweeps'),
            current_local_path=dict(poses=transform_poses(source[:end+1],np.linalg.inv(self._map_from_local(scene))).tolist(),
                                    frame_id=scene.record['frame_id'],valid=False,complete=False,executable=False,
                                    source='rolling_stopping_prefix'),
            path_length_m=path_distance(source[:end+1]),
            rolling_splice=dict(source_result=result['result_binding'],source_path_start_index=0,shared_pose_count=len(path)),
            rolling_conflict=dict(source_observation=scene.record['input_fingerprint'],
                                  source_as_of=scene.record['as_of'],check=check))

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
            scene.verify()
            if (request['mode']=='mapped' or request.get('completion_policy')=='continuous') and (
                    not association_status(scene,asset,self.planning)):
                local_goal(request,scene,self.geometry,asset,self.planning)
            # Follow revisions are a replaceable pending goal within a single
            # owner/track and map context. Results still bind to exact goals.
            scope=dict(request,goal=[],goal_revision=0) if follow_key is not None else request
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
                if route_index<self.latest['route_index']:raise ValueError('route_progress_regressed')
                self.planning_observation=None
                self.failure=None
                self.failed_blockage_search=None
                self.side_guidance=None
                self.suspended_side_reference=None
                self.rolling_attempt=0
                self.rolling_release=None
                self.rolling_clearance_attempt=None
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
                        rolling_splice=dict(source_result=previous['result_binding'],source_path_start_index=0,
                                            shared_pose_count=len(previous['path'])))
                    self.need_replan=False
            self.latest=dict(request=copy.deepcopy(request),scene=scene,asset=asset,context=context,
                state=state,motion_source=motion_source,received_mono=time.monotonic(),
                clock_rate=clock_rate,locked_follow_goal=locked_follow_goal,route_index=route_index,rolling=rolling)
            pose=self.geometry.pose(scene.record['localization']['world_from_lidar'])
            grid=navigation_geometry(scene,now=now,asset=asset,check_asset=True,include_confirmed_free=True)
            evidence=prepare_footprint_evidence(scene,asset)
            contact=FootprintView(grid,scene.geometry,evidence,observed_objects(scene.geometry) if evidence else ())
            start_status=footprint_status(grid,self.geometry,pose,self.planning['safety_margin_m'],polygon_check=contact.check)
            self.start_status=start_status
            if (rolling and 'rolling_reselect_interval_s' in self.settings and previous_scene is not None and
                    scene.record['as_of']>previous_scene.record['as_of'] and
                    (self.reference is not None or self.worker.job is not None or self.rolling_release is not None)):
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
            restored=(new_scene and self.suspended_side_reference is not None and
                self._restore_side_reference(scene,asset,now,grid))
            if new_scene and self.reference is not None and not restored:
                previous_validation=reference_validation_stamp(self.reference)
                validation_gap=scene.record['as_of']-previous_validation
                issue=('reference_future_or_stale' if rolling and validation_gap>self.settings['max_age_s']
                       else self._new_geometry_issue(self.reference,scene,asset,now,grid=grid))
                if issue is None and not self._reference_inside_work_extent(self.reference,scene,asset):
                    issue='reference_outside_work_extent'
                if issue is not None:
                    kept=None if self.blocked or not rolling or validation_gap>self.settings['max_age_s'] else (
                        self._trim_rolling(self.reference,scene,asset,now,grid))
                    if (kept is not None and self._side_guidance_active(scene) and
                            issue in ('reference_obstructed_by_new_observation','reference_unconfirmed_by_new_observation')):
                        self.suspended_side_reference=self.reference,self.side_guidance
                    elif kept is None:
                        self.suspended_side_reference=None
                    self._event('reference_withdrawn' if kept is None else 'rolling_prefix_retained',
                                reason=issue,as_of=scene.record['as_of'],
                                reference_binding=self.reference['binding'])
                    self.reference=self.current=kept
                    self.planning_observation=None
                    self._display_reference_map=None
                    self.reason=issue
                    self.need_replan=True
                    self.next_retry=-np.inf
                elif (rolling and start_status=='free' and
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
            index=proposal.get('verified_path_index')
            if type(index) is int and 0<=index<len(self.reference['result']['path']):
                self.path_cursor=self.reference['binding'],index
            detour=proposal.get('pedestrian_detour') or {}
            rejoin=detour.get('rejoin_pose')
            identity=detour.get('person_identity')
            self.side_guidance=None
            if (detour.get('status') in ('selected','active') and isinstance(rejoin,list) and len(rejoin)==3 and
                    all(type(value) in (int,float) and np.isfinite(value) for value in rejoin)):
                self.side_guidance=dict(result_binding=self.reference['result']['result_binding'],
                    as_of=observed['source_stamp_s'],identity=tuple(identity) if isinstance(identity,list) else None)
        kind=observed['kind']
        if kind=='reference_join_failed':
            if self.reference and proposal.get('reference_binding')==self.reference['binding']:
                self.force_new_route_after=self.sequence
                self.reference=self.current=self._display_reference_map=None
                self.side_guidance=self.suspended_side_reference=None
                self.need_replan=True
                self.next_retry=-np.inf
                self.reason=proposal.get('reason') or kind
        if kind not in ('local_control_blocked','waiting_for_person','passage_unconfirmed'):
            self.blockage_key=self.control_blocked_since=self.last_blockage_stamp=None
            return observed
        stamp=observed['source_stamp_s']
        key=(observed['goal_binding'],kind)
        if self.blockage_key!=key or self.last_blockage_stamp is None or (
                stamp-self.last_blockage_stamp>self.planning['max_geometry_age_s']):
            self.blockage_key=key
            self.control_blocked_since=self.last_blockage_stamp=stamp
        if stamp>self.last_blockage_stamp:
            self.last_blockage_stamp=stamp
            if stamp-self.control_blocked_since>=self.settings['control_blockage_confirm_s']:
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
            if reselect is not None:
                fields.update(reselection_trigger=reselect.get('trigger'),release_as_of=reselect.get('release_as_of'))
            envelope=reply.get('result')
            result=envelope.get('result') if isinstance(envelope,dict) else None
            if isinstance(result,dict):
                fields['result_status']=result.get('status');fields['result_reason']=result.get('reason')
                fields['planning_timing_ms']=result.get('timing_ms',{})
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
                if (rolling is not None and
                        ((not job.get('urgent_rolling') and self._side_guidance_active(self.latest['scene'])) or
                         self._side_occlusion_pending(self.latest,now))):
                    self.planning_observation=previous_observation
                    raise ValueError('side_reference_continuation_deferred')
                if reselect is not None and (self.reference is None or self.need_replan or self.start_status!='free' or
                        now-reference_validation_stamp(self.reference)>self.settings['max_age_s']):
                    raise ValueError('rolling_reselection_source_unavailable')
                if job.get('people_detour') and self.blockage_key!=(goal_binding(job['request']),'waiting_for_person'):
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
                    current_pose=self.geometry.pose(self.latest['scene'].record['localization']['world_from_lidar'])
                    from .planner import transform_poses
                    measured=transform_poses([current_pose],self._map_from_local(self.latest['scene']))[0]
                    old=np.asarray(active['result']['path'])
                    # Do not infer ordering from a nearest point on a looping
                    # route. The measured pose must still be near the verified
                    # edge or its immediate continuation, before the splice.
                    from .rollout import verified_translation_tail
                    verify=verified_translation_tail(old,current_index,measured)
                    if verify is None and (np.linalg.norm(measured[:2]-old[current_index,:2])>.25 or
                            abs((measured[2]-old[current_index,2]+np.pi)%(2*np.pi)-np.pi)>.4):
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
                    if (result['status']!='path_found' or splice is None or result.get('conditional_reference')):
                        raise ValueError(result['reason'] or 'rolling_reselection_unconfirmed')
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
                    new_length=path_distance(poses[len(rolling['prefix'])-1:])
                    gain=old_score-new_score
                    minimum=required_score_gain(self.settings,old_score)
                    fields.update(reselection_score_gain_m=gain,
                        reselection_length_gain_m=reselect['old_length_m']-new_length)
                    if gain<minimum:
                        raise ValueError('rolling_reselection_insufficient_gain')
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
                    if job.get('people_detour') and self.reference is not None and result.get('reason') in (
                            'waiting_for_person','returned_path_no_curvature_route','returned_path_occupied'):
                        # The temporary search included the person's current footprint. Its negative
                        # outcome does not invalidate a corridor on the underlying measured map.
                        self.need_replan=False
                        self.planning_observation=planning_observation(requested,job['scene'].record,
                            source='reference',status='unknown',reason='waiting_for_person',
                            max_age_s=self.settings['max_age_s'],kind='waiting_for_person')
                        raise ValueError('waiting_for_person')
                    retained=rolling is not None and self.reference is not None
                    current_goal_occupied=(rolling is not None and 'target_index' not in rolling and
                        result['reason'] in ('goal_occupied','goal_footprint_occupied'))
                    if retained and not current_goal_occupied:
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
                            goal_binding=goal_binding(job['request']),
                            as_of=job['scene'].record['as_of'],job_id=job['job_id'])
                    kind=blockage_kind(result,requested)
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
                    if rolling is not None and kind and result['reason'] in ('goal_occupied','goal_footprint_occupied'):
                        position=target[:2].tolist()
                    if position is not None:
                        self.planning_observation['blocked_position']=position
                    self._display_failure_map=snapshot
                    raise ValueError('reference_has_no_path')
                issue=self._new_geometry_issue(envelope,self.latest['scene'],self.latest['asset'],now,
                    poses=None if splice is None else poses[splice_cursor:])
                if issue is not None:
                    transient_input=True
                    raise ValueError(issue)
                if submitted_release is not None:
                    latest_scene=self.latest['scene']
                    if (latest_scene.record['input_fingerprint']!=job['scene'].record['input_fingerprint'] and
                            not len(retain_released_cells(latest_scene.geometry,submitted_release,
                                min_stamp=latest_scene.record['as_of']-self.settings['max_age_s']))):
                        raise ValueError('rolling_reselection_release_unconfirmed')
                if not self._reference_inside_work_extent(envelope,self.latest['scene'],self.latest['asset']):
                    transient_input=True
                    raise ValueError('reference_outside_work_extent')
                if self.follow_key is not None:
                    if not self._compatible_follow(requested,self.latest):
                        transient_input=True
                        raise ValueError('pending_follow_goal_changed')
                    self.follow_revision=requested['goal_revision']
                self.reference=self.current=reply['result'];self.need_replan=False;self.failure=None;self.retry_after_observation=None
                self.failed_blockage_search=None
                self.side_guidance=self.suspended_side_reference=None
                if splice is not None:self.path_cursor=envelope['binding'],splice_cursor
                if rolling is not None:self.rolling_attempt=0
                if reselect is not None:self.rolling_clearance_attempt=result['result_binding']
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
                    if rolling is not None:
                        delay=self.settings['rolling_retry_s'] if self.reference is not None or self.rolling_attempt<=2 else delay
                    if (same_context and submitted_blockage is not None and self.reference is not None and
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
                if self.follow_key is not None and not self._compatible_follow(accepted,item):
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
        rolling=None
        rolling_due=False
        reselect=None
        released=None
        side_active=self._side_guidance_active(scene)
        if self.failed_blockage_search is not None and (mono>=self.next_retry or self._blockage_search_changed(item)):
            self.failed_blockage_search=None
            self.next_retry=-np.inf
        ready=(not self.blocked and self.worker.ready and self.worker.job is None and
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
            if (ready and not expired and not self.need_replan and not side_active and
                    self.force_new_route_after is None and 'target_index' not in rolling):
                opportunity=self._reselection(item,mono,allow_clearance=not rolling_due and self.blockage_key is None)
                if opportunity is not None:
                    reselect,released=opportunity
        if (ready and (expired or self.need_replan or new_follow_goal or (rolling_due and not side_active) or reselect is not None)
                and not self._side_occlusion_pending(item,now)):
            self.sequence+=1
            job=dict(job_id=self.sequence,epoch=self.epoch,context=self.context,request=item['request'],scene=scene,
                asset=item['asset'],sent_mono=mono,now=now,clock_rate=item['clock_rate'])
            if reselect is not None:
                rolling=reselect
            if rolling is not None:
                job['rolling']=rolling
                job['urgent_rolling']=expired or self.need_replan
            from .motion import reference_start_motion
            state=item['motion_source'](scene) if item.get('motion_source') else item.get('state')
            motion=reference_start_motion(state,scene,self.motion)
            if motion is not None:job['start_motion']=motion
            if self.force_new_route_after is not None:
                job['fresh_route']=True
            elif self.reference and self.path_cursor and self.path_cursor[0]==self.reference['binding']:
                job['verified_reference_cursor']=dict(result_binding=self.reference['result']['result_binding'],
                                                       path_index=self.path_cursor[1])
            if (reselect is None and self.reference and
                    self.blockage_key==(goal_binding(item['request']),'waiting_for_person') and
                    self.last_blockage_stamp is not None and
                    0<=r['as_of']-self.last_blockage_stamp<=self.planning['max_geometry_age_s'] and
                    self.last_blockage_stamp-self.control_blocked_since>=self.settings['control_blockage_confirm_s']):
                prior=self.reference['result']
                index=self.path_cursor[1] if self.path_cursor and self.path_cursor[0]==self.reference['binding'] else 0
                job['people_detour']=dict(path=prior['path'][index:],frame_id=prior['frame_id'],
                    wait_s=self.last_blockage_stamp-self.control_blocked_since,
                    linear_mps=self.motion['max_forward_mps'],reverse_mps=self.motion['max_reverse_mps'],
                    angular_rps=self.motion['max_angular_rps'])
            if self.display_enabled and (self.display_subscribed is None or self.display_subscribed()):
                job['display_enabled']=True
            if reselect is None and (job.get('people_detour') or (rolling is not None and 'prefix' in rolling)):
                self.inflight_blockage_search=self._blockage_search_evidence(item)
            self.worker.send(job);self.last_sent=mono;self.retry_after_observation=None
            if reselect is not None:
                self.rolling_release=None
                self.rolling_inflight_release=released
                self.rolling_clearance_attempt=reselect['source_result']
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

    def _compatible_follow(self,request,item):
        latest=item['request']
        if request['goal_revision']<self.follow_revision:return False
        if goal_binding(request)==goal_binding(latest):return True
        if item.get('locked_follow_goal'):return False
        scene,asset=item['scene'],item['asset']
        a=local_goal(request,scene,self.geometry,asset,self.planning)[:2]
        b=local_goal(latest,scene,self.geometry,asset,self.planning)[:2]
        base=self.geometry.pose(scene.record['localization']['world_from_lidar'])[:2]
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
