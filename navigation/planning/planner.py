"""Geometric reference routes, current local validation, and result acceptance."""
import copy
from collections import deque
import time
import numpy as np
from perception.environment.context import fingerprint
from perception.environment.changes import PriorRevisions, reference_grid
from perception.environment.layers import GridSnapshot
from perception.environment.navigation import navigation_geometry
from .backend import GlobalPlanner
from .footprint import footprint_status, footprint_details, goal_obstruction, path_poses, swept_check, wrap, goal_geometry
from .mapped_footprint import FootprintView
from .map_keepout import SEGMENT_FIELDS, map_segments, request_segments, segment_cells
from perception.environment.footprint_evidence import prepare_footprint_evidence
from .inputs import (association_status, scene_status, cell_of, validate_grid, request_status,
                     validate_map_keepout_circle, navigation_grid, navigation_binding, outside)
from .curvature import docking_paths,docking_time,motion_valid,reference_tails,terminal_arc
from .rollout import distinct_reference_indices,project_action,project_progress,reference_actions,shared_suffix,verified_translation_tail
from .rolling import (MappedGuide, cropped_occupancy, eligible, guide_heading,
                      next_target, required_score_gain, splice_matches, through_corner)


def se2(pose):
    x, y, yaw = pose; c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, x], [s, c, y], [0., 0., 1.]])


def transform_poses(poses, transform):
    result = np.asarray(poses).copy()
    result[:, :2] = result[:, :2] @ transform[:2, :2].T+transform[:2, 2]
    result[:, 2] += np.arctan2(transform[1, 0], transform[0, 0])
    return result


def compare_person_detour(people, geometry, start, original, alternative, settings, *, rolling_segment=False):
    """Compare feasible arrival times at a common route station."""
    remaining=people.config['horizon_s']-(people.as_of-people.origin)
    horizon=min(remaining,people.config['horizon_s'])
    if horizon<=0 or not people.tracks:return None
    if np.array_equal(original,alternative):return None
    if rolling_segment:
        # Compare progress to the same corridor station. A short rolling result
        # must not gain credit for simply omitting the rest of the old route.
        projection=project_progress(alternative[-1:,:2],original)
        if projection is None or projection[1][0]>geometry.radius:
            return None
        arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(original[:,:2],axis=0),axis=1))]
        station=projection[0][0]
        index=int(np.searchsorted(arc,station,side='right'))
        if station<=0.:
            return None
        if 0<index<len(original):
            pose=original[index-1].copy()
            edge=original[index]-pose
            edge[2]=wrap(edge[2])
            pose+=edge*((station-arc[index-1])/(arc[index]-arc[index-1]))
            original=np.vstack((original[:index],pose))
    times=np.linspace(0,horizon,max(2,int(np.ceil(horizon/people.config['sample_s']))+1))
    def schedule(path):
        poses,directions,cuts=reference_actions(path)
        if len(directions):
            edge,_,_,projected=project_action(start,poses[:cuts[1]+1],directions[0])
            poses=np.vstack((start,projected,poses[edge+1:]))
        else:
            poses=np.vstack((start,poses))
        poses[:,2]=np.unwrap(poses[:,2])
        delta=np.diff(poses,axis=0)
        lengths=np.linalg.norm(delta[:,:2],axis=1)
        heading=(poses[1:,2]+poses[:-1,2])/2
        reverse=(delta[:,0]*np.cos(heading)+delta[:,1]*np.sin(heading))<0
        seconds=np.maximum(lengths/np.where(reverse,settings['reverse_mps'],settings['linear_mps']),
                           abs(delta[:,2])/settings['angular_rps'])
        return np.r_[0.,np.cumsum(seconds)],poses

    def passage(path):
        eta, poses = schedule(path)
        def sampled(delay):
            return np.stack([np.interp(times-delay,eta,axis) for axis in poses.T],axis=1)
        route = sampled(0.)
        gaps = people.clearance(route, times, geometry, start_time=people.as_of)
        conflict = np.flatnonzero(gaps <= 0.)
        wait = 0.
        feasible = not len(conflict)
        if not feasible:
            first = conflict[0]
            held = np.broadcast_to(route[first], route.shape)
            free = people.clearance(held, times, geometry, start_time=people.as_of) > 0.
            exits = np.flatnonzero(free & (times > times[first]))
            if len(exits):
                wait = float(times[exits[0]] - times[first] + people.config['sample_s'])
                feasible = bool(wait < horizon and np.all(people.clearance(
                    sampled(wait),times,geometry,start_time=people.as_of) > 0.))
        return dict(travel_s=float(eta[-1]), delay_s=wait, feasible=feasible,
                    arrival_s=float(eta[-1]+wait) if feasible else None)

    hold = passage(original)
    bypass = passage(alternative)
    gain = settings.get('minimum_gain_s',0.)
    prefer = bypass['feasible'] and (not hold['feasible'] or hold['arrival_s'] - bypass['arrival_s'] > gain)
    return dict(wait=hold,detour=bypass,horizon_s=horizon,
                minimum_gain_s=gain,prefer_detour=prefer)


def mapped_endpoint_reason(grid, geometry, start, goal, margin):
    for name, pose in (('start',start),('goal',goal)):
        if outside(grid,pose[:2]):return name+'_outside'
        if len(pose)==3 and outside(grid,geometry.polygon(pose),clearance=margin):
            return name+'_footprint_outside'
        if len(pose)==2:
            polygon=geometry.footprint
            sides=np.cross(polygon,np.roll(polygon,-1,axis=0))
            if ((sides>0).all() or (sides<0).all()) and outside(
                    grid,pose,clearance=geometry.inscribed_radius+margin):
                return name+'_footprint_outside'
    return None


def limit_local_grid(local, mapped, map_from_local):
    """Constrain a mapped approach in the local planning raster."""
    cells=local.layers['occupancy']
    metadata=local.metadata
    resolution=metadata['resolution']
    origin=np.asarray(metadata['origin_xy'])
    rotation=map_from_local[:2,:2]
    translation=map_from_local[:2,2]
    bounds=mapped.metadata
    lower=np.asarray(bounds['origin_xy'])
    upper=lower+np.asarray(bounds['shape'][::-1])*bounds['resolution']
    corners=origin+np.array([[0,0],[1,0],[0,1],[1,1]])*np.asarray(cells.shape[::-1])*resolution
    corners=corners@rotation.T+translation
    tolerance=1e-10
    contained=((corners>=lower-tolerance)&(corners<=upper+tolerance)).all()
    if contained:return local
    excluded=np.zeros(cells.shape,bool)
    x=(np.arange(cells.shape[1])+.5)*resolution+origin[0]
    y=(np.arange(cells.shape[0])+.5)*resolution+origin[1]
    for axis,(dx,dy) in enumerate(rotation):
        centres=dx*x+dy*y[:,None]+translation[axis]
        half_extent=resolution/2*(abs(dx)+abs(dy))
        excluded|=(centres-half_extent<lower[axis]-tolerance)|(centres+half_extent>upper[axis]+tolerance)
    clipped=cells.copy();clipped[excluded]=100;clipped.flags.writeable=False
    lineage=dict(source_snapshot_id=metadata['snapshot_id'],work_snapshot_id=bounds['snapshot_id'],
                 map_from_local=map_from_local.tolist())
    return GridSnapshot(dict(metadata,snapshot_id='work_limited_local:'+fingerprint(lineage),
                             work_extent=lineage),dict(local.layers,occupancy=clipped))


def path_within_work_extent(grid,geometry,poses,margin,max_samples):
    """Check swept bodies against the fixed exterior, independently of local evidence."""
    if not outside(grid,poses[:,:2],clearance=geometry.radius+margin):return True
    empty=np.broadcast_to(np.int8(0),grid.metadata['shape'])
    extent=GridSnapshot(grid.metadata,dict(occupancy=empty))
    return swept_check(extent,geometry,poses,margin,max_samples,prefix=False)['status']=='free'


def goal_cell_issue(grid,geometry,goal,margin):
    x,y=cell_of(grid,goal[:2]);height,width=grid.layers['occupancy'].shape
    if not (0<=x<width and 0<=y<height):return 'goal_outside'
    value=grid.layers['occupancy'][y,x]
    if value!=0:return 'goal_unknown' if value==-1 else 'goal_occupied'
    obstruction=goal_obstruction(grid,geometry,goal,margin) if len(goal)==2 else None
    return None if obstruction is None else 'goal_footprint_'+obstruction


def follow_goal_alternatives(grid,geometry,start,goal,margin,*,barriers=(),face_distance=None):
    """Nearby endpoints on the vehicle side of the desired following point."""
    delta=goal[:2]-start[:2];distance=np.linalg.norm(delta)
    if distance<=.25 and face_distance is None:return []
    facing=np.array([np.cos(goal[2]),np.sin(goal[2])]) if face_distance is not None else None
    direction=delta/distance if distance>.25 else facing
    lateral=np.array([-direction[1],direction[0]])
    offsets=sorted(((back,side) for back in (0.,.2,.4,.6,.8) for side in (0.,.2,-.2,.4,-.4,.6,-.6,.8,-.8)
                    if 0<np.hypot(back,side)<=.8 and (face_distance is not None or distance-back>=.25)),
                   key=lambda offset:np.hypot(*offset))
    # A projected waiting point already includes the body radius and
    # stand-off. Only slide along the entry edge or retreat from it.
    normals=[]
    for a,b in barriers:
        normal=np.array([a[1]-b[1],b[0]-a[0]])
        if (goal[:2]-a)@normal<0:normal=-normal
        if (start[:2]-a)@normal<=0:return []
        normals.append(normal)
    choices=[]
    for back,side in offsets:
        point=goal[:2]-back*direction+side*lateral
        if any((point-goal[:2])@normal < -1e-9 for normal in normals):continue
        if goal_cell_issue(grid,geometry,point,margin):continue
        dx,dy=point-start[:2]
        yaw=np.arctan2(dy,dx)
        if facing is not None:
            relative=goal[:2]+face_distance*facing-point
            if np.linalg.norm(relative)<face_distance-1e-6:continue
            yaw=np.arctan2(relative[1],relative[0])
        if any(footprint_status(grid,geometry,[*point,yaw+offset],margin)=='free'
               for offset in ((0.,) if facing is not None else (0.,-.35,.35))):
            # Evaluate spatially distinct alternatives rather than adjacent
            # cells with essentially the same approach.
            if all(np.linalg.norm(point-other[:2])>=.24 for other in choices):
                choices.append(point if facing is None else np.array([*point,yaw]))
                if len(choices)==3:break
    return choices


class Planner:
    def __init__(self, config, geometry, backend=None, *, require_actual_start=False,retain_reference_prefix=False):
        self.config, self.geometry = copy.deepcopy(config), geometry.motion_frame
        self._base_geometry = self.geometry
        self.backend = backend
        self.require_actual_start = require_actual_start
        self.retain_reference_prefix=retain_reference_prefix
        self.profile_search = False
        self._terminal_settings=None
        self._local_planner=None
        self.reset()

    def _footprint_backend(self):
        if self._pose_backend is None:
            from .backend import FootprintSearch
            settings=self.config['pose_search']
            self._pose_backend=FootprintSearch(settings.get('native_library',self.config['native_library']),
                                               cache_heuristic=settings.get('cache_heuristic',True))
        self._pose_backend.profile = self.profile_search
        return self._pose_backend

    def _reselection_bound(self, grid, suffix):
        """Score the old suffix on current evidence before building the whole floor's costs."""
        from .backend import DEFAULT_COMFORT_CLEARANCE_M
        from .pose_grid import PoseGrid
        policy=self.config['motion_constraints']
        if not all(k in policy for k in ('max_forward_mps','max_reverse_mps','max_angular_rps')):
            return None   # Older frozen jobs can still run the full comparison.
        forward=policy['max_forward_mps']
        fastest=max(forward,policy['max_reverse_mps']) if policy['allow_reverse'] else forward
        delta=suffix[-1]-suffix[0]
        # Translation and rotation may overlap. Even with no obstacles a new
        # route must cover the chord and attain this exact final orientation.
        lower=forward*max(np.hypot(*delta[:2])/fastest,abs(wrap(delta[2]))/policy['max_angular_rps'])
        comfort=self.config['pose_search'].get('comfort_clearance_m',DEFAULT_COMFORT_CLEARANCE_M)
        padding=self.geometry.radius+self.config['safety_margin_m']+comfort+2*grid.metadata['resolution']
        crop,_=cropped_occupancy(grid,suffix[:,:2],padding)
        old=PoseGrid(crop,self.geometry,self.config,backend=self._footprint_backend()).score_detail(suffix)
        return dict(old_score_m=old['path_score_m'],lower_bound_m=float(lower),
                    required_gain_m=required_score_gain(self.config['reference'],old['path_score_m']))

    def reset(self):
        """Start with empty map, search and reference caches, including after a replay seek."""
        self._cost_binding,self._costs,self._clearance=None,None,None
        self._cost_window = None
        self._mapped_cost_input=None
        self._reference_work=None
        self._pose_binding,self._pose_grid=None,None
        self._pose_backend=None
        self._prior_revisions=PriorRevisions()
        self._prior_clock_domain=None
        self._previous_reference=None
        self._rolling_guide=MappedGuide(self)
        if self._local_planner is not None:self._local_planner.reset()

    def observe(self, scene, asset, *, now, clock_domain, bounds=None,geometry_only=False):
        """Update prior corrections without a goal/search; invalid joins do not mutate history."""
        scene.verify()
        reason=scene_status(scene,now,clock_domain,self.config) or association_status(scene,asset,self.config)
        if reason:raise ValueError(reason)
        from perception.environment.free_memory import remembered_free
        self._reference_work=None
        return self._revise_prior(scene,navigation_grid(asset),remembered_free(scene,asset=asset,now=now),
                                  bounds=bounds,geometry_only=geometry_only)

    def _revise_prior(self,scene,source,confirmed_free,*,bounds=None,geometry_only=True):
        record=scene.record
        from .overlay import flat_navigation
        if flat_navigation(scene.geometry):
            # The flat mapper owns all temporary evidence. Keep static walls even when an old
            # asset labelled a small occupied component as a conditional planning obstacle.
            if self._prior_revisions.last is not None:
                self._prior_revisions.reset()
            layers={k:v for k,v in source.layers.items() if k!='conditional_obstacle'}
            revision=dict(status='fixed_flat_asset',source_snapshot_id=source.metadata['snapshot_id'],
                          free_corrections=0,source_occupancy_immutable=True)
            return GridSnapshot(dict(source.metadata,prior_revision=revision),layers)
        if self._prior_clock_domain!=record['clock_domain']:
            self._prior_revisions.reset()
            self._prior_clock_domain=record['clock_domain']
        return self._prior_revisions.apply(source,scene.geometry,record['prior'],
            scene_binding=record['input_fingerprint'],bounds=bounds,overlay_current=False,
            geometry_only=geometry_only,confirmed_free=confirmed_free)

    def _mapped_reference(self, scene, asset, contact, local_from_map, keepout_cells, follow_last_position,
                          people_background=None):
        from perception.environment.free_memory import remembered_free
        from .overlay import apply_map_keepout,reference_overlay
        source=navigation_grid(asset)
        r=scene.record
        key=(asset.manifest['snapshot_id'],asset.manifest['layers_sha256'],r['input_fingerprint'],
            source.metadata['frame_id'],source.metadata['resolution'],tuple(source.metadata['origin_xy']),
            tuple(source.metadata['shape']),tuple(keepout_cells),follow_last_position,people_background is not None)
        cached=self._reference_work
        if cached is not None and cached[0] is source and cached[1]==key:
            return cached[2:],True
        self._reference_work=None
        if self._prior_revisions.last is not None and scene.geometry.metadata['stamp_s']<self._prior_revisions.last:
            self._mapped_cost_input=None
        revised=self._revise_prior(scene,source,remembered_free(scene,asset=asset))
        measured,overlay=reference_overlay(revised,contact if people_background is None else people_background,
            scene.geometry.layers['occupancy'],local_from_map,scene,asset=asset,
            people_contact=contact if people_background is not None else None)
        measured=apply_map_keepout(measured,keepout_cells)
        search=measured if follow_last_position else reference_grid(measured,geometry_only=True)
        # These snapshots contain only derived/static arrays, never a view into
        # the shared observation slot that the worker releases after each job.
        self._reference_work=(source,key,measured,search,overlay)
        return (measured,search,overlay),False

    def query(self, request, *, scene=None, asset=None, now=None, clock_domain=None,
              on_mapped_grid=None, people_detour=None, verified_reference_cursor=None, start_motion=None,
              rolling=None):
        begin = time.perf_counter()
        request = copy.deepcopy(request)
        geometry = goal_geometry(self._base_geometry, request)
        if geometry is not self.geometry:
            self.geometry = geometry
            self._local_planner = None
            self.reset()
        result = dict(status='invalid_input', reason=None, executable=False, current_path_valid=False,
            request=request, request_binding=fingerprint(request), path=[], frame_id=request.get('frame_id'),
            geometry_assumed=self.geometry.assumed, geometry_source=self.geometry.source,
            reference_point='base_link', generated_at_unix_s=time.time(), timing_ms={})
        if geometry.base is not geometry:
            result.update(reference_point='motion_center',motion_center_xy_m=geometry.base.motion_center_xy_m.tolist())
        binding = dict(scene=None if scene is None else scene.record['input_fingerprint'],
            static_map=None if asset is None else dict(snapshot_id=asset.manifest['snapshot_id'],
                 layers_sha256=asset.manifest['layers_sha256']))
        if scene is not None:
            binding.update(observation_id=scene.record['observation_id'], as_of=scene.record['as_of'],
                clock_domain=scene.record['clock_domain'], local_session=scene.record['session_id'],
                local_generation=scene.record['generation'], association=scene.record['prior'])
        result['input_binding'] = binding
        try:
            if start_motion is not None:
                if scene is None or start_motion['scene_binding']!=binding['scene']:
                    raise ValueError('Reference start motion has a different source scene')
                binding['start_motion']=copy.deepcopy(start_motion)
            if asset is not None and (request.get('mode') in ('static','mapped') or
                                      request.get('completion_policy')=='continuous' or
                                      getattr(asset,'passage_keepout_segments',None)):
                binding['navigation_grid']=navigation_binding(asset)
            self._query(request, scene, asset, now, clock_domain, result, on_mapped_grid,
                        people_detour, verified_reference_cursor, rolling)
        except (ValueError, KeyError, TypeError) as error:
            result.update(status='invalid_input', reason=str(error), path=[], current_path_valid=False)
        except (OSError, RuntimeError) as error:
            result.update(status='unavailable', reason=str(error), path=[], current_path_valid=False)
        if result.get('reference_continuity',{}).get('start_is_actual') is False:
            result.update(current_path_valid=False,global_reference_only=True)
            if result.get('current_local_path'):
                result['current_local_path'].update(valid=False,reason='requires_actual_start_motion_join')
        result['timing_ms']['total'] = (time.perf_counter()-begin)*1000
        result['result_binding'] = fingerprint(result)
        if scene is not None and result['status']=='path_found' and not (rolling or {}).get('reselect'):
            from .continuity import context_binding
            continuity=result.get('reference_continuity',{})
            self._previous_reference=dict(context=context_binding(request,scene,asset),path=result['path'],
                source_result=result['result_binding'],origin_result=continuity.get('origin_result',result['result_binding']),
                origin_as_of=continuity.get('origin_as_of',result['input_binding']['as_of']),
                verified_as_of=result['input_binding']['as_of'])
        return result

    def _query(self, r, scene, asset, now, clock, out, on_mapped_grid, people_detour,
               verified_reference_cursor, rolling):
        if scene is not None: scene.verify()
        for key in ('request_id', 'task_id', 'frame_id'):
            if not isinstance(r[key], str) or not r[key]: raise ValueError('Missing '+key)
        if type(r['goal_revision']) is not int or r['goal_revision'] < 0: raise ValueError('Invalid goal_revision')
        if r.get('target_reference') != 'base_link': raise ValueError('Goal reference must explicitly be base_link')
        mode = r['mode']
        circle = r.get('map_keepout_circle')
        if 'map_keepout_circle' in r:
            validate_map_keepout_circle(circle)
        segments = map_segments(r, asset)
        follow_last_position='follow_last_evidence_binding' in r
        mapped_local=False;work_grid=None
        local_approach=r.get('use_local_approach') is True
        if mode not in ('static', 'mapped', 'local'): raise ValueError('Unknown planning mode')
        goal = np.asarray(r['goal'], dtype=float)
        if goal.shape not in [(2,), (3,)] or not np.isfinite(goal).all(): raise ValueError('Invalid goal')
        if local_approach and (mode!='mapped' or len(goal)!=3 or r.get('goal_behavior')!='stop'):
            raise ValueError('Local approach requires a mapped stopping pose with heading')
        selection=r.get('route_goal_selection');search_budget=None
        if selection is not None:
            search_budget=selection['search_budget_s'];detour_limit=selection['max_path_length_m']
            if (not r.get('route_binding') or not r.get('route_segment_id') or
                    type(search_budget) not in (int,float) or not np.isfinite(search_budget) or
                    not 0<search_budget<=self.config['pose_search']['max_search_s'] or
                    detour_limit is not None and (type(detour_limit) not in (int,float) or
                        not np.isfinite(detour_limit) or detour_limit<=0)):
                raise ValueError('Invalid route candidate budget')
        algorithm = r.get('algorithm', self.config['algorithm'])
        if algorithm not in ('dijkstra', 'astar','hybrid_astar'): raise ValueError('Unknown algorithm')
        out['algorithm'] = algorithm
        rolling_settings=self.config.get('reference',{})
        rolling=(rolling if algorithm=='hybrid_astar' and eligible(r,rolling_settings) else None)
        reselect=None if rolling is None else rolling.get('reselect')
        if rolling is None and 'route_waypoints' in r:
            raise ValueError('ordered_route_requires_mapped_rolling_planning')
        if rolling is not None:
            plan_index=rolling.get('target_index',rolling['route_index'])
            semantic_goal,semantic_final=next_target(r,plan_index)
        if mode == 'static':
            if asset is None: raise ValueError('Static query needs an explicit static map')
            grid = work_grid = navigation_grid(asset)
            start = np.asarray(r['start'], dtype=float)
            if start.shape != (3,) or not np.isfinite(start).all(): raise ValueError('Static start must be [x,y,yaw]')
            start = self.geometry.from_base(start)
            out['start_source'] = 'explicit_static_diagnostic'
        else:
            if scene is None: raise ValueError('Local/mapped query needs a complete scene')
            from .people import PeopleModel
            people=PeopleModel(scene,self.config['people'])
            local_grid,_,dynamic=people.navigation_grid(scene,include_confirmed_free=True)
            out['dynamic_geometry']=dynamic
            reason = scene_status(scene, now, clock, self.config) or request_status(r,scene,now,clock)
            if reason:
                out.update(status='unavailable', reason=reason); return
            local_pose = self.geometry.pose(scene.record['localization']['world_from_lidar'])
            contact_grid=navigation_geometry(scene,now=now,asset=asset,check_asset=True,include_confirmed_free=True)
            out['navigation_geometry']=scene.geometry.metadata.get('navigation_fusion')
            evidence=prepare_footprint_evidence(scene,asset)
            contact=FootprintView(contact_grid,scene.geometry,evidence,people.observed_objects)
            out['local_start_footprint'] = footprint_status(contact_grid, self.geometry, local_pose,
                self.config['safety_margin_m'], polygon_check=contact.check)
            out['local_start_evidence']=footprint_details(contact_grid,self.geometry,local_pose,self.config['safety_margin_m'])
            if 'start' in r: raise ValueError('Scene start is derived from localization, not overridden')
            out['start_source'] = 'observation_localization_and_vehicle_reference'
            mapped_local=(mode=='local' and r.get('completion_policy')=='continuous' and
                          asset is not None and not association_status(scene,asset,self.config))
            if mode == 'mapped' or mapped_local:
                reason = association_status(scene, asset, self.config, now=now if segments else None)
                if reason:
                    out.update(status='unavailable', reason=reason, goal_state='paused'); return
                grid = work_grid = navigation_grid(asset)
                transform = np.asarray(scene.record['prior']['map_from_local'])
                start = self.geometry.pose(transform @ np.asarray(scene.record['localization']['world_from_lidar']))
                if local_approach:
                    if r['frame_id']!=grid.metadata['frame_id'] or r.get('map_snapshot_id')!=asset.manifest['snapshot_id']:
                        raise ValueError('Goal static map identity mismatch')
                    map_from_local = se2(start) @ np.linalg.inv(se2(local_pose))
                    global_start = start
                    goal = transform_poses([goal],np.linalg.inv(map_from_local))[0]
                    grid, start, mode = contact_grid, local_pose, 'local'
                if mapped_local:
                    map_from_local=se2(start)@np.linalg.inv(se2(local_pose))
                    goal=transform_poses([[*goal[:2],goal[2] if len(goal)==3 else 0.]],map_from_local)[0,:len(goal)]
                    mode='mapped'
            else:
                grid = local_grid; start = local_pose
        # Requests and map annotations refer to base_link. A rolling prefix
        # and its replacement suffix already use the integration origin.
        goal = self.geometry.goal_from_base(goal, start[2])
        if rolling is not None:
            semantic_goal = self.geometry.goal_from_base(semantic_goal, start[2])
        if not local_approach and r['frame_id'] != (scene.record['frame_id'] if mapped_local else grid.metadata['frame_id']):
            raise ValueError('Goal frame does not match planning frame')
        if mode in ('static', 'mapped') and not mapped_local and r.get('map_snapshot_id') != asset.manifest['snapshot_id']:
            raise ValueError('Goal static map identity mismatch')
        has_work_extent=work_grid is not None and getattr(asset,'navigation_window',None) is not None
        if has_work_extent:
            reason=mapped_endpoint_reason(work_grid,self.geometry,global_start if local_approach else start,
                self.geometry.from_base(np.asarray(r['goal'],float)) if local_approach else goal,self.config['safety_margin_m'])
            if reason:
                display_start=global_start if local_approach else local_pose if mapped_local else start
                out.update(status='no_path',reason=reason,grid_snapshot_id=work_grid.metadata['snapshot_id'],
                           start=display_start.tolist(),goal=r['goal'])
                return
        if local_approach and has_work_extent:
            grid=limit_local_grid(grid,work_grid,map_from_local)
        # Request keepouts remain occupied even when the lidar sees free space there.
        keepout_cells = ()
        if circle is not None or segments:
            from perception.environment.person_objects import circle_indices
            from .overlay import apply_map_keepout
            centre = None if circle is None else circle['center_xy_m']
            if mode=='local':
                reason = association_status(scene,asset,self.config,now=now if segments else None)
                if reason:
                    out.update(status='unavailable',reason=reason);return
                world = np.asarray(scene.record['localization']['world_from_lidar'])
                mapped_pose = self.geometry.pose(np.asarray(scene.record['prior']['map_from_local'])@world)
                local_from_map = se2(local_pose) @ np.linalg.inv(se2(mapped_pose))
                if centre is not None:
                    centre = (local_from_map @ [*centre,1.])[:2]
                segments = tuple(segment @ local_from_map[:2,:2].T + local_from_map[:2,2]
                                 for segment in segments)
            occupied = set() if circle is None else set(circle_indices(grid,centre,circle['radius_m']).tolist())
            for segment in segments:
                occupied.update(segment_cells(grid,segment))
            keepout_cells = sorted(occupied)
            out['map_keepout_cells'] = len(keepout_cells)
            if mode!='mapped':
                grid = apply_map_keepout(grid,keepout_cells)
        validate_grid(grid)
        measured_grid=grid
        if mode=='mapped':
            local_from_map=se2(local_pose)@np.linalg.inv(se2(start))
            background=None
            if not follow_last_position:
                from .overlay import mapped_people_background
                background=mapped_people_background(people,contact_grid,local_grid)
            (measured_grid,grid,overlay),reused=self._mapped_reference(
                scene,asset,contact_grid,local_from_map,keepout_cells,follow_last_position,background)
            if people_detour is not None:
                if not people.tracks:
                    out.update(status='unavailable',reason='waiting_for_person')
                    return
                from perception.environment.person_objects import circle_view
                positions,radii=people.positions([now])
                map_from_local=np.linalg.inv(local_from_map)
                centres=positions[0]@map_from_local[:2,:2].T+map_from_local[:2,2]
                old_path=np.asarray(people_detour['path'])
                if people_detour['frame_id']==scene.record['frame_id']:
                    old_path=transform_poses(old_path,map_from_local)
                projection=project_progress(centres,old_path)
                widths=np.max(np.abs(self.geometry.footprint[:,1]))+radii[0]
                clearance=self.config['safety_margin_m']
                close=(projection[1]<widths+clearance if projection is not None
                       else np.zeros(len(centres),bool))
                # Add only persistent blockers. Crossing tracks still participate
                # in the timed comparison and every local safety check.
                fresh=np.array([0 <= now-track['last_observed'] <= people.config['max_observation_age_s']
                                for track in people.tracks])
                if projection is not None:
                    future=centres+people.config['hard_horizon_s']*(people.velocity@map_from_local[:2,:2].T)
                    close &= project_progress(future, old_path)[1] < widths+clearance
                close &= fresh
                if not close.any():
                    out.update(status='unavailable',reason='waiting_for_person')
                    return
                grid=circle_view(grid,[dict(xy=centres[i],radius_m=radii[0,i])
                                       for i in np.flatnonzero(close)])
            out['prior_revision']=copy.deepcopy(measured_grid.metadata['prior_revision'])
            out['reference_overlay']=copy.deepcopy(overlay)
            out['reference_work_reused']=reused
            out['reference_search_frame']=grid.metadata['frame_id']
            if on_mapped_grid is not None:
                on_mapped_grid(grid,local_from_map)
            if follow_last_position and out['reference_overlay']['status']!='valid':
                out.update(status='unavailable',reason='follow_last_position_projection_unavailable');return
        elif mode=='static' and not follow_last_position:
            grid=reference_grid(grid,geometry_only=True)
        manual_free_cells = getattr(asset, 'manual_free_cells', None) if mode in ('static','mapped') else 0
        if manual_free_cells is None:
            manual = work_grid.layers.get('manual_edit')
            manual_free_cells = (int(np.count_nonzero(manual & (work_grid.layers['occupancy']==0)))
                                 if manual is not None else 0)
        out['manual_free_present'] = manual_free_cells > 0
        out['unobserved_free_assumed']=(grid.metadata.get('free_assumption')=='no_filtered_endpoint_in_cell' or
                                        out['manual_free_present'])
        out['reference_policy']=grid.metadata.get('reference_policy',
            'unobserved_cells_assumed_free' if out['unobserved_free_assumed'] else 'observed_free_only')
        out.update(start=start.tolist(), goal=goal.tolist(), frame_id=grid.metadata['frame_id'],
                   grid_snapshot_id=grid.metadata['snapshot_id'], conservative_radius_m=self.geometry.radius,
                   safety_margin_m=self.config['safety_margin_m'])
        if mapped_local:
            out.update(start=local_pose.tolist(),goal=r['goal'],frame_id=r['frame_id'])
        if local_approach:
            out.update(start=global_start.tolist(),goal=r['goal'],frame_id=r['frame_id'],
                       reference_search_frame=grid.metadata['frame_id'],reference_policy='local_navigation_approach')
        physical_start=start
        prefix=None
        if rolling is not None:
            prefix=rolling.get('prefix')
            if prefix is not None:
                prefix=np.asarray(prefix,float)
                start=prefix[-1]
            goal=semantic_goal
            if outside(work_grid,goal[:2]):
                out.update(status='no_path',reason='route_waypoint_outside');return
        face_distance=r.get('follow_face_distance_m')
        endpoints=[('start',start)]
        if len(goal)==3 and face_distance is None:endpoints.append(('goal',goal))
        for label, pose in endpoints:
            status = footprint_status(grid, self.geometry, pose, self.config['safety_margin_m'])
            if status != 'free':
                out.update(status='unavailable' if status=='unknown' else 'no_path',
                           reason=label+'_footprint_'+status,needs_observation=status=='unknown'); return
        # A shorter search horizon must not conceal an occupied requested
        # waypoint. Report its evidence even if a prefix towards it is free.
        issue=goal_cell_issue(grid,self.geometry,goal,self.config['safety_margin_m'])
        if face_distance is not None and not issue:
            status=footprint_status(grid,self.geometry,goal,self.config['safety_margin_m'])
            if status!='free':issue='goal_footprint_'+status
        alternatives=[]
        if issue:
            if issue.startswith('goal_footprint_'):
                method='oriented_footprint' if face_distance is not None else 'orientation_invariant_inner_disk'
                out['goal_evidence']=dict(method=method,status=issue[len('goal_footprint_'):])
            if (algorithm=='hybrid_astar' and self.config['search_geometry']=='footprint' and
                    r.get('completion_policy')=='continuous' and r.get('allow_follow_goal_adjustment', True) and
                    ((len(goal)==2 and issue in ('goal_occupied','goal_footprint_occupied')) or
                     (face_distance is not None and issue in ('goal_occupied','goal_footprint_occupied',
                                                              'goal_unknown','goal_footprint_unknown')))):
                barriers=request_segments(r) if r.get('allow_follow_goal_adjustment') is True and r['mode']!='local' else ()
                alternatives=follow_goal_alternatives(grid,self.geometry,start,goal,self.config['safety_margin_m'],
                                                     barriers=barriers,face_distance=face_distance)
                out['follow_goal_adjustment']=dict(original_blockage=issue,candidate_count=len(alternatives))
            if not alternatives:
                unknown=issue.endswith('unknown')
                out.update(status='unavailable' if unknown else 'no_path',reason=issue)
                if issue!='goal_outside':out['needs_observation']=unknown
                return
            goal=alternatives[0]
        old_suffix=None
        if reselect is not None:
            finish=np.asarray(reselect['finish'],float)
            if finish.shape!=(3,) or not np.isfinite(finish).all():
                raise ValueError('invalid_rolling_reselection_finish')
            old_suffix=np.asarray(reselect.get('old_suffix'),float)
            if (old_suffix.ndim!=2 or old_suffix.shape[1]!=3 or
                    not 2<=len(old_suffix)<=self.config['max_path_samples'] or
                    not np.isfinite(old_suffix).all() or not np.allclose(old_suffix[-1],finish,rtol=0,atol=1e-6)):
                out.update(status='unavailable',reason='rolling_reselection_suffix_unavailable')
                return
            # Only the new route must begin at the measured pose. Estimate
            # remaining cost on the old route without assuming that the robot
            # still coincides with it or projecting to a later action.
            old_suffix,actions,cuts=reference_actions(old_suffix)
            if prefix is not None or not len(actions):
                out.update(status='unavailable',reason='rolling_reselection_suffix_unavailable')
                return
            edge,fraction,_,projected=project_action(start,old_suffix[:cuts[1]+1],actions[0],
                upper=self.config['reference']['rolling_overlap_m'])
            old_suffix=old_suffix[edge:].copy()
            if fraction>=1.-1e-7:
                old_suffix=old_suffix[1:]
            elif fraction>0.:
                old_suffix[0]=projected
            if len(old_suffix)<2:
                out.update(status='unavailable',reason='rolling_reselection_insufficient_gain')
                return
            bound=self._reselection_bound(grid,old_suffix)
            if bound is not None and bound['old_score_m']-bound['lower_bound_m']+1e-6<bound['required_gain_m']:
                out.update(status='unavailable',reason='rolling_reselection_insufficient_gain',
                           rolling_stage='reselection',rolling_plan_index=plan_index,rolling_score_bound=bound)
                return
        # Continuous T2 requests usually change before a floor-wide distance
        # field pays off. Keep the full overlay for sweeps and detour fallback.
        full_grid=grid
        if (mode=='mapped' and r.get('completion_policy')=='continuous' and r['task_id'].startswith('follow:')
                and rolling is None and algorithm=='hybrid_astar' and
                self.config['search_geometry']=='footprint' and self.config['pose_search']['enabled']
                and not alternatives and not r.get('manual_follow_search') and people_detour is None
                and grid.layers['occupancy'].size<=self.config['max_cells']
                and 'rolling_crop_padding_m' in rolling_settings):
            crop,window=cropped_occupancy(grid,np.asarray([start[:2],goal[:2]]),
                rolling_settings['rolling_crop_padding_m']+self.geometry.radius)
            if crop.layers['occupancy'].size*2<grid.layers['occupancy'].size:
                if 'conditional_obstacle' in grid.layers:
                    crop.layers['conditional_obstacle']=np.ascontiguousarray(grid.layers['conditional_obstacle'][window])
                grid=crop
                out['follow_search_shape']=list(grid.layers['occupancy'].shape)
        radius=self.geometry.radius if self.config['search_geometry']=='circle' else self.geometry.inscribed_radius
        cost_parameters=(radius,self.config['max_cells'],self.config['safety_margin_m'],
            self.config.get('clearance_cost_gain',1.),self.config['clearance_cost_scale_m'],
            self.config.get('conditional_obstacle_cost'))
        mapped_cost_input=None
        if mode=='mapped':
            scene_record=scene.record
            association=scene_record['prior']
            context=(asset.manifest['snapshot_id'],asset.manifest['layers_sha256'],
                scene_record['clock_domain'],scene_record['session_id'],scene_record['generation'],
                association.get('association_session'),association.get('association_generation'),
                association.get('map_revision'),grid.metadata['frame_id'],
                grid.metadata['resolution'],tuple(grid.metadata['origin_xy']),tuple(grid.metadata['shape']),
                cost_parameters)
            cells=grid.layers['occupancy']
            conditional=grid.layers.get('conditional_obstacle')
            old=self._mapped_cost_input
            # Compare both exact raster inputs. Observation fingerprints bind
            # the result even when its newly projected geometry costs the same.
            reused=False
            if old is not None:
                old_source,old_context,old_stamp,old_cells,old_conditional=old
                reused=(work_grid is old_source and context==old_context and scene_record['as_of']>=old_stamp and
                    (cells is old_cells or (cells.dtype==old_cells.dtype and np.array_equal(cells,old_cells))) and
                    (conditional is old_conditional or (conditional is not None and old_conditional is not None
                        and conditional.dtype==old_conditional.dtype and np.array_equal(conditional,old_conditional))))
            cost_binding=self._cost_binding if reused else object()
            mapped_cost_input=(work_grid,context,scene_record['as_of'],cells,conditional)
        else:
            cost_binding = (grid.metadata['snapshot_id'], fingerprint(grid.metadata),
                out['input_binding']['scene'] if mode == 'local' else fingerprint(out['input_binding']['static_map']),
                cost_parameters, fingerprint(out['input_binding'].get('navigation_grid')),
                None if not local_approach else fingerprint(map_from_local.tolist()))
        from .costmap import build_costmap
        # One cache entry. A full field can answer any subset, never the reverse.
        previous_cost_binding = self._cost_binding
        out['costmap_reused'] = False
        def fields(window=None):
            cached = cost_binding == self._cost_binding
            if not cached or (self._cost_window is not None and self._cost_window != window):
                self._costs, self._clearance = build_costmap(
                    grid, radius, self.config, return_clearance=True, window=window)
                self._cost_binding, self._cost_window = cost_binding, window
            elif previous_cost_binding == cost_binding:
                out['costmap_reused'] = True
            self._mapped_cost_input = mapped_cost_input
            if window is not None and self._cost_window is None:
                return np.ascontiguousarray(self._costs[window]), np.ascontiguousarray(self._clearance[window])
            return self._costs, self._clearance

        def full_costs():
            return fields()[0]

        search_grid=grid
        preferred_yaw=None
        if rolling is not None:
            from .continuity import context_binding
            from .overlay import apply_map_keepout
            horizon=rolling_settings['rolling_horizon_m']
            key=(context_binding(r,scene,asset),plan_index)
            guide_goal=semantic_goal if reselect is None else finish
            guide_grid=apply_map_keepout(work_grid,keepout_cells)
            static_key = (tuple(keepout_cells), cost_parameters, asset.manifest['layers_sha256'])
            live_guide_requested=rolling.get('detour',False)
            guide,arc,reused=self._rolling_guide.target(guide_grid,full_costs,
                start,guide_goal,key,horizon,source=work_grid,cost_key=static_key,
                detour=live_guide_requested,reselect=reselect is not None)
            if guide is None:
                live=rolling.get('detour') or reselect is not None
                out.update(status='unavailable' if live else 'no_path',
                           reason='rolling_scene_corridor_unavailable' if live else 'rolling_static_corridor_unavailable')
                return
            out['rolling_guide_reused']=reused
            margin=self.config['safety_margin_m']
            if reselect is not None:
                # Compare the same remaining route interval, including its finish pose.
                goal,distance=guide_goal,arc[-1]
                reaches_target=reselect['reaches_waypoint']
                state=footprint_status(grid,self.geometry,goal,margin)
                if state!='free':
                    out.update(status='unavailable',reason='rolling_reselection_finish_'+state)
                    return
            else:
                distance=min(horizon,arc[-1])
                distances=np.unique(np.minimum(arc[-1],np.array([horizon,horizon+0.5,horizon-0.5,horizon-1.0])))
                for length in [distance]+[value for value in distances if value!=distance]:
                    if length<=1e-6 and length<arc[-1]-1e-6:continue
                    reaches_target=length>=arc[-1]-1e-6
                    endpoint=semantic_goal if reaches_target else np.array([
                        np.interp(length,arc,guide[:,axis]) for axis in (0,1)])
                    issue=goal_cell_issue(grid,self.geometry,endpoint,margin)
                    if issue is None and len(endpoint)==3:
                        state=footprint_status(grid,self.geometry,endpoint,margin)
                        issue=None if state=='free' else 'goal_footprint_'+state
                    if issue is None:
                        goal,distance=endpoint,length
                        break
                    if reaches_target:
                        out['rolling_target_issue']=issue
                else:
                    issue=out.get('rolling_target_issue','rolling_endpoint_unconfirmed')
                    out.update(status='no_path' if issue.endswith('occupied') else 'unavailable',reason=issue)
                    return
            final_target=bool(reaches_target and semantic_final)
            if reselect is None and not final_target and len(goal)==2:
                lookahead=rolling_settings['rolling_overlap_m']
                if reaches_target:
                    next_goal,_=next_target(r,plan_index+1)
                    outgoing=self._rolling_guide.outgoing_heading(grid,full_costs(),goal,next_goal,lookahead)
                    preferred_yaw,shift=through_corner(guide,arc,outgoing,lookahead)
                    if (shift is not None and plan_index>0 and plan_index not in r.get('route_checkpoint_indices',())
                            and not rolling.get('expand') and not rolling.get('detour')
                            and np.linalg.norm(next_goal[:2]-goal)>=lookahead):
                        rounded=goal+shift
                        if (not outside(grid,rounded) and goal_cell_issue(grid,self.geometry,rounded,margin) is None
                                and footprint_status(grid,self.geometry,[*rounded,preferred_yaw],margin)=='free'):
                            goal=rounded
                else:
                    preferred_yaw=guide_heading(guide,arc,distance,lookahead)
                    # The static guide can end beside a live obstacle where
                    # the base centre fits but the body cannot face along the
                    # corridor. Prefer a confirmed endpoint on the live guide.
                    if (not live_guide_requested and preferred_yaw is not None and
                            footprint_status(grid,self.geometry,[*goal,preferred_yaw],margin)!='free'):
                        live_guide,live_arc,_=self._rolling_guide.target(guide_grid,full_costs,
                            start,guide_goal,key,horizon,source=work_grid,cost_key=static_key,detour=True)
                        if live_guide is not None and live_arc[-1]>horizon+1e-6:
                            endpoint=np.array([np.interp(horizon,live_arc,coordinate)
                                               for coordinate in live_guide.T])
                            yaw=guide_heading(live_guide,live_arc,horizon,lookahead)
                            if (yaw is not None
                                    and footprint_status(grid,self.geometry,[*endpoint,yaw],margin)=='free'):
                                guide,arc,goal,distance,preferred_yaw=live_guide,live_arc,endpoint,horizon,yaw
                                out['rolling_guide_reused']=False
                if preferred_yaw is not None:
                    out['rolling_preferred_yaw_rad']=preferred_yaw
            out.update(rolling_final=final_target and plan_index==rolling['route_index'],
                       rolling_final_pending=final_target and plan_index!=rolling['route_index'],
                       rolling_plan_index=plan_index,rolling_route_index=rolling['route_index'],
                       rolling_reaches_waypoint=bool(reaches_target),
                       rolling_endpoint=goal.tolist() if reselect is None else reselect['endpoint'],
                       rolling_stage='reselection' if reselect is not None else 'continuation' if prefix is not None else 'near')
            extent=np.vstack([guide[arc<=distance],goal[:2]])
            if old_suffix is not None:
                extent=np.vstack([extent,old_suffix[:,:2]])
            padding=rolling_settings['rolling_crop_padding_m']+self.geometry.radius
            padding*=2 if rolling.get('expand') else 1
            search_grid, window = cropped_occupancy(grid, extent, padding)
            search_costs, search_clearance = fields(window)
            out['rolling_search_shape']=list(search_costs.shape)
            search_budget=min(rolling_settings['rolling_search_s'],self.config['pose_search']['max_search_s'])
        else:
            search_costs, search_clearance = fields()
        out['proposal_radius_m']=self.geometry.radius if self.config['search_geometry']=='circle' else self.geometry.inscribed_radius
        costs = self._costs if self._cost_window is None else None
        if costs is None:
            out['rolling_searchable_cells'] = int(np.count_nonzero(search_costs < 253))
        else:
            out['searchable_cells'] = int(np.count_nonzero(costs < 253))
        s, g = cell_of(grid, start[:2]), cell_of(grid, goal[:2])
        cropped_follow=grid is not full_grid
        grid=full_grid
        poses=None;attempts=[]
        previous=self._previous_reference
        if rolling is None and scene is not None and previous is not None and self.config['local_replanning']['reuse_free_reference']:
            from .continuity import context_binding
            if previous['context']==context_binding(r,scene,asset) and previous['verified_as_of']<=scene.record['as_of']:
                previous_path=previous['path']
                if mapped_local:previous_path=transform_poses(previous_path,map_from_local)
                if local_approach:previous_path=transform_poses(previous_path,np.linalg.inv(map_from_local))
                remaining=previous_path
                cursor=verified_reference_cursor or {}
                if (self.retain_reference_prefix and cursor.get('result_binding')==previous['source_result'] and
                        type(cursor.get('path_index')) is int):
                    indices=distinct_reference_indices(previous['path'])
                    _,_,cuts=reference_actions(previous['path'])
                    index=cursor['path_index']
                    if index in indices[:-1]:
                        tail=verified_translation_tail(previous_path,index,start)
                        if tail is not None:remaining=tail
                        elif index in indices[cuts[:-1]]:remaining=previous_path[index:]
                tails=reference_tails(remaining,start,self.config['motion_constraints'],
                    preserve_start=self.retain_reference_prefix or not self.require_actual_start) if (
                    np.linalg.norm(np.asarray(previous_path[-1])[:2]-goal[:2])<=1e-6) else ()
                for candidate in tails:
                    actual_start=bool(np.linalg.norm(candidate[0,:2]-start[:2])<1e-6 and abs(wrap(candidate[0,2]-start[2]))<1e-6)
                    if self.require_actual_start and not (actual_start or self.retain_reference_prefix):continue
                    if not motion_valid(candidate,self.config['motion_constraints']):continue
                    if swept_check(grid,self.geometry,candidate,self.config['safety_margin_m']+.002,
                            self.config['max_path_samples'],prefix=False)['status']=='free':
                        poses=candidate
                        source_path,_,_=reference_actions(previous_path)
                        retained_path,_,_=reference_actions(candidate)
                        retained=shared_suffix(source_path,retained_path)
                        out['reference_continuity']=dict(source_result=previous['source_result'],
                            origin_result=previous['origin_result'],origin_as_of=previous['origin_as_of'],
                            verified_as_of=out['input_binding']['as_of'],
                            current_scene_binding=out['input_binding']['scene'],
                            start_is_actual=actual_start,
                            source_path_start_index=len(source_path)-retained,
                            retained_path_start_index=len(retained_path)-retained,
                            method='retained_route_tail_and_full_current_grid_sweep')
                        break
        out['search_geometry']=self.config['search_geometry']
        blocked=None if costs is None else next((name for name,cell in [('start',s),('goal',g)] if costs[cell[1],cell[0]]>=253),None)
        if poses is None and blocked is None and algorithm!='hybrid_astar':
            if self.backend is None: self.backend = GlobalPlanner(self.config['native_library'])
            cells, _ = self.backend.search(costs, s, g, algorithm)
            if len(cells):
                xy=(cells+.5)*grid.metadata['resolution']+grid.metadata['origin_xy']
                xy=np.vstack((start[:2],xy,goal[:2]))
                poses=path_poses(xy,start[2],goal[2] if len(goal)==3 else None)
            else:attempts.append(dict(backend='noetic_'+algorithm,reason='search_or_traceback_failed'))
        elif poses is None and blocked is not None:attempts.append(dict(backend='search_endpoint',reason=blocked+'_search_circle_blocked'))
        check=(swept_check(grid,self.geometry,poses,self.config['safety_margin_m'],self.config['max_path_samples'],prefix=False)
               if poses is not None else dict(status='not_generated'))
        if poses is not None and not motion_valid(poses,self.config['motion_constraints']):
            check=dict(status='curvature_reference_required')
        out['search_backend']='revalidated_curvature_reference' if poses is not None and 'reference_continuity' in out else 'noetic_'+algorithm
        if (check['status']!='free' and
                self.config['search_geometry']=='footprint' and self.config['pose_search']['enabled']):
            from .pose_grid import PoseGrid
            attempts.append(dict(backend=out['search_backend'],footprint_check=check))
            out.pop('reference_continuity',None)
            pose_settings=self.config
            if rolling is not None and not (out['rolling_final'] or out['rolling_final_pending']):
                pose_settings=dict(pose_settings,pose_search=dict(pose_settings['pose_search'],goal_approach_straight_m=0.))
            pose_binding=(cost_binding,mode,None if rolling is None else
                (tuple(search_grid.metadata['origin_xy']),tuple(search_costs.shape),final_target))
            reused=pose_binding==self._pose_binding
            if not reused:
                self._pose_grid=PoseGrid(search_grid,self.geometry,pose_settings,costs=search_costs,clearance=search_clearance,
                    local=mode=='local',backend=self._footprint_backend())
                self._pose_binding=pose_binding
            limit=min(.18,self.config['pose_search']['max_search_s']) if alternatives else search_budget
            motion=out['input_binding'].get('start_motion')
            score_inputs={'start_motion':motion['velocity_and_stopping_travel']} if motion and prefix is None else {}
            if preferred_yaw is not None:
                score_inputs['preferred_yaw']=preferred_yaw
            for endpoint in alternatives or [goal]:
                candidate,detail=self._pose_grid.search(start,endpoint,
                    max_search_s=min(.04,limit or self.config['pose_search']['max_search_s']) if cropped_follow else limit,
                    **score_inputs)
                if cropped_follow and candidate is None:
                    attempts.append(dict(backend='follow_crop',**detail))
                    wide=PoseGrid(grid,self.geometry,pose_settings,backend=self._footprint_backend())
                    candidate,detail=wide.search(start,endpoint,max_search_s=limit,**score_inputs)
                    reused=False
                detail['geometry_cache_reused']=reused
                attempts.append(dict(backend='bounded_curvature_hybrid_astar',**detail))
                goal=endpoint
                poses=candidate
                check=(swept_check(grid,self.geometry,poses,self.config['safety_margin_m'],self.config['max_path_samples'],prefix=False)
                       if poses is not None else dict(status='search_budget_exceeded' if '_budget' in str(detail.get('reason'))
                           else 'no_curvature_route'))
                if not alternatives or check['status']=='free':break
                poses=None
            quality=None
            # Compare only final stop poses, keeping the verified prefix and
            # any mandatory waypoint or detour intact.
            policy=self.config['motion_constraints']
            docking=(check['status']=='free' and people_detour is None and
                    mode=='mapped' and len(goal)==3 and r.get('goal_behavior')=='stop'
                    and (r.get('manual_follow_search') or (rolling is not None and out['rolling_final']
                         and 'route_waypoints' not in r and 'route_target' not in r)))
            compare_pivots=(docking and len(r['goal'])==3 and policy.get('allow_in_place_rotation') and
                            'max_acceleration_mps2' in policy and 'max_angular_acceleration_rps2' in policy)

            def score_path(path):
                detail=self._pose_grid.score_detail(path,**score_inputs)
                if compare_pivots:
                    # Use the same time model when comparing a replacement with
                    # the active suffix, or a later reselect can undo the choice.
                    seconds=float(docking_time(path,policy))
                    detail['path_score_m']+=policy['max_forward_mps']*(seconds-detail['motion_time_s'])
                    detail['motion_time_s']=seconds
                return detail

            if docking and prefix is None and np.linalg.norm(np.subtract(goal[:2],start[:2]))<=self.geometry.radius:
                from navigation.control.tracking import load_config as tracking_config,goal_tolerances
                if self._terminal_settings is None:self._terminal_settings=tracking_config()
                tolerances=goal_tolerances(r,self._terminal_settings)
                arc=terminal_arc(start,goal,*tolerances,policy)
                if (compare_pivots and np.linalg.norm(goal[:2]-start[:2]) <= .9*tolerances[0]
                        and abs(wrap(goal[2]-start[2])) > tolerances[1]):
                    # Rotating about the measured center already reaches the
                    # requested position. Avoid a tiny translation between spins.
                    arc=np.array([start,[*start[:2],goal[2]]])
                if arc is not None and motion_valid(arc,self.config['motion_constraints']):
                    quality=score_path(poses)
                    arc_quality=score_path(arc)
                    if arc_quality['path_score_m']<quality['path_score_m']-1e-6:
                        audit=swept_check(grid,self.geometry,arc,self.config['safety_margin_m'],
                                          self.config['max_path_samples'],prefix=False)
                        if audit['status']=='free':
                            poses,check,quality=arc,audit,arc_quality
                            out['terminal_arc']=True
            if (compare_pivots and not out.get('terminal_arc') and
                    (abs(wrap(goal[2]-start[2]))>np.pi/2 or len(reference_actions(poses)[2])>2)):
                quality=quality or score_path(poses)
                for path in docking_paths(start,goal,policy):
                    if prefix is not None and not splice_matches(prefix,path):continue
                    if len(path)>self.config['max_path_samples'] or not motion_valid(path,policy):continue
                    detail=score_path(path)
                    if detail['path_score_m']>=quality['path_score_m']-1e-6:continue
                    audit=swept_check(grid,self.geometry,path,self.config['safety_margin_m'],
                                      self.config['max_path_samples'],prefix=False)
                    if audit['status']=='free':
                        poses,check,quality=path,audit,detail
            out['search_backend']='bounded_curvature_hybrid_astar'
        out['search_attempts']=attempts
        out['footprint_check'] = check
        if check['status'] != 'free':
            uncertain=check['status'] in ('unknown','uncertified_clearance','budget_exceeded','search_budget_exceeded')
            out.update(status='unavailable' if uncertain else 'no_path',
                       reason='returned_path_'+check['status']); return
        if rolling is not None and out['search_backend']=='bounded_curvature_hybrid_astar':
            out['path_quality']=quality or score_path(poses)
            if old_suffix is not None:
                out['rolling_reselection_score']=dict(source_result=rolling['source_result'],
                    scene_binding=scene.record['input_fingerprint'],
                    old=score_path(old_suffix),new=out['path_quality'])
        if prefix is not None:
            if not splice_matches(prefix,poses,waypoint=plan_index!=rolling['route_index']):
                out.update(status='unavailable',reason='rolling_splice_motion_mismatch');return
            poses=np.vstack([prefix,poses[1:]])
            first=rolling['verified_path_index']-rolling['prefix_start']
            check=swept_check(grid,self.geometry,poses[first:],self.config['safety_margin_m'],
                              self.config['max_path_samples'],prefix=False)
            if check['status']!='free' or not motion_valid(poses[first:],self.config['motion_constraints']):
                out.update(status='unavailable',reason='rolling_splice_unconfirmed');return
            out['rolling_splice']=dict(source_result=rolling['source_result'],
                source_path_start_index=rolling['prefix_start'],shared_pose_count=len(prefix))
            if plan_index == rolling['route_index'] + 1:
                out['rolling_prefetched_waypoint_index'] = len(prefix) - 1
            out['footprint_check']=check
        if rolling is not None:
            # Native direct connections compact long straight edges. Retain
            # distinct walking-distance anchors for a later overlapping solve.
            dense=[poses[0]]
            unchanged=0 if prefix is None else len(prefix)-1
            for index,(a,b) in enumerate(zip(poses[:-1],poses[1:])):
                delta=b-a
                delta[2]=wrap(delta[2])
                length=np.linalg.norm(delta[:2])
                if index>=unchanged and abs(delta[2])<1e-10 and length>.25:
                    count=int(np.ceil(length/.25))
                    dense.extend(a+delta*i/count for i in range(1,count))
                dense.append(b)
            poses=np.asarray(dense)
        if mode=='mapped' and people_detour is not None:
            old=np.asarray(people_detour['path'],float)
            if people_detour['frame_id']==grid.metadata['frame_id']:
                old=transform_poses(old,local_from_map)
            elif people_detour['frame_id']!=scene.record['frame_id']:
                raise ValueError('Unexpected frame for people detour')
            comparison=compare_person_detour(people,self.geometry,local_pose,old,
                transform_poses(poses,local_from_map),people_detour,
                rolling_segment=rolling is not None and not out['rolling_reaches_waypoint'])
            out['people_detour']=comparison
            if not comparison or not comparison['prefer_detour']:
                out.update(status='unavailable',reason='waiting_for_person');return
        if local_approach and has_work_extent and not path_within_work_extent(
                work_grid,self.geometry,transform_poses(poses,map_from_local),self.config['safety_margin_m'],
                self.config['max_path_samples']):
            out.update(status='no_path',reason='returned_path_outside_work_extent')
            return
        out.update(status='path_found', reason=None, path=poses.tolist(), current_path_valid=True,
                   path_length_m=float(np.linalg.norm(np.diff(poses[:,:2],axis=0),axis=1).sum()))
        if alternatives:
            endpoint=(transform_poses([[*goal[:2],0.]],local_from_map)[0,:2] if mapped_local else goal[:2])
            out['follow_goal_adjustment']['selected_goal']=endpoint.tolist()
        if mode=='static' and out['unobserved_free_assumed']:
            out.update(current_path_valid=False,global_reference_only=True,needs_observation=True)
        if selection is not None and selection['max_path_length_m'] is not None and out['path_length_m']>selection['max_path_length_m']:
            out.update(status='no_path',reason='route_candidate_detour',path=[],current_path_valid=False)
            return
        if grid is not measured_grid:
            audit=swept_check(measured_grid,self.geometry,poses,self.config['safety_margin_m'],
                              self.config['max_path_samples'],prefix=False)
            out['conditional_reference']=audit['status']!='free'
            out['historical_occupancy_check']=audit
            out['footprint_check']['scope']='conditional_global_reference'
            if out['conditional_reference']:
                out.update(current_path_valid=False,global_reference_only=True,needs_observation=True)
        if mode == 'mapped':
            # A planar navigation reference anchored at the same current base pose.
            # No cross-grid interpolation or 3D motion feasibility is implied.
            local_from_map = se2(local_pose) @ np.linalg.inv(se2(physical_start))
            local_poses = transform_poses(poses, local_from_map)
            if mapped_local:out['path']=local_poses.tolist()
            local_view=FootprintView(local_grid,scene.geometry,evidence,dynamic.get('fallback_circles', ()))
            local_check = swept_check(local_grid, self.geometry, local_poses,
                self.config['safety_margin_m'], self.config['max_path_samples'], polygon_check=local_view.check)
            out['local_check'] = local_check
            out['local_check']['projection'] = 'SE2_at_current_base_pose'
            if local_check['status'] == 'free':
                prefix = local_poses.tolist()
            elif local_check.get('last_valid_pose') is not None:
                prefix = local_poses[:local_check['failed_segment']+1].tolist()+[local_check['last_valid_pose']]
            else:
                prefix = []
            out['current_local_path'] = dict(frame_id=scene.record['frame_id'], poses=prefix,
                complete=local_check['status'] == 'free', executable=False,
                valid=local_check['status']=='free' or local_check['valid_distance_m']>1e-6,
                source='static_reference_prefix')
            out['current_path_valid'] = local_check['status'] == 'free'
            out['needs_observation']=local_check['status'] in ('unknown','outside')
            out['global_reference_only'] = not out['current_path_valid']
            local_settings=self.config['local_replanning']
            if (local_settings['enabled'] and not follow_last_position and out['local_start_footprint']=='free'
                    and local_check['status']!='free' and local_check['valid_distance_m']<local_settings['lookahead_m']):
                remaining=local_settings['lookahead_m'];travel=0.;target=None
                for a,b in zip(local_poses[:-1],local_poses[1:]):
                    length=float(np.linalg.norm(b[:2]-a[:2]))
                    if length<1e-10:continue
                    fraction=min(1.,remaining/length)
                    target=np.r_[a[:2]+fraction*(b[:2]-a[:2]),a[2]+fraction*wrap(b[2]-a[2])]
                    travel+=fraction*length;remaining-=fraction*length
                    if remaining<=1e-8:break
                if target is not None:
                    if self._local_planner is None:self._local_planner=Planner(self.config,self.geometry)
                    total_length=float(np.linalg.norm(np.diff(local_poses[:,:2],axis=0),axis=1).sum())
                    # A reference heading is a hint, not a requested terminal
                    # orientation. Preserve hard yaw only at the actual goal.
                    target_base=self.geometry.to_base(target)
                    child_goal=(self.geometry.to_base(np.r_[target[:2],local_poses[-1,2]]).tolist()
                                if len(r['goal'])==3 and travel>=total_length-1e-8 else target_base[:2].tolist())
                    child=dict(request_id=r['request_id']+':local-reference',
                        task_id=r['task_id']+':local-reference:'+scene.record['observation_id'],goal_revision=0,
                        mode='local',frame_id=scene.record['frame_id'],target_reference='base_link',goal=child_goal,
                        parent_request_binding=out['request_binding'],parent_scene_binding=out['input_binding']['scene'],
                        reference_path_fingerprint=fingerprint(poses.tolist()),reference_distance_m=travel,
                        reference_heading_rad=float(target[2]),
                        association_binding=fingerprint(scene.record['prior']))
                    if circle is not None:
                        child['map_keepout_circle'] = circle
                    if any(field in r for field in SEGMENT_FIELDS):
                        child.update({field:r[field] for field in SEGMENT_FIELDS if field in r},
                                     map_snapshot_id=r['map_snapshot_id'])
                    local=self._local_planner.query(child,scene=scene,asset=asset,now=now,clock_domain=clock)
                    out['local_replan']=local
                    if local['status']=='path_found' and (not has_work_extent or path_within_work_extent(
                            work_grid,self.geometry,transform_poses(local['path'],np.linalg.inv(local_from_map)),
                            self.config['safety_margin_m'],self.config['max_path_samples'])):
                        out['current_local_path'].update(poses=local['path'],valid=True,source='local_replan',
                            reference_goal=child_goal,reference_distance_m=travel)
        else:
            out['local_check'] = dict(status='not_applicable' if mode == 'static' else 'free')
            if local_approach:
                out['path'] = transform_poses(out['path'],map_from_local).tolist()


class PlanningSession:
    """Serial owner of one query; call begin/invalidate/accept on that owner."""
    def __init__(self):
        self.epoch = 0; self.current = None; self.latest = None
        self.local_identity = None; self.blocked_goal = None; self.goal_revisions = {}; self.goals = {}
        self.observation_stamp = None; self.retired = deque(maxlen=32)

    def invalidate(self, reason):
        self.epoch += 1; self.current = None; self.latest = None
        if reason == 'seek':
            self.local_identity = None; self.observation_stamp = None; self.blocked_goal = None
            self.retired.clear(); self.goals.clear(); self.goal_revisions.clear()
        return dict(status='unavailable', reason=reason, executable=False)

    def begin(self, request, scene=None, asset=None):
        self.invalidate('new_query')
        key = (request['task_id'], request['goal_revision'])
        previous = self.goal_revisions.get(request['task_id'], -1)
        if key[1] < previous: raise ValueError('Goal revision is older than the latest accepted request')
        goal = fingerprint(dict({k:request.get(k) for k in ('goal', 'frame_id', 'target_reference', 'mode',
            'map_snapshot_id','motion_intent','allow_follow_goal_adjustment','manual_follow_search','follow_face_distance_m',*SEGMENT_FIELDS)},
            goal_behavior=request.get('goal_behavior','pass_through')))
        if key in self.goals and self.goals[key] != goal: raise ValueError('Changed goal requires a new goal revision')
        if scene is not None:
            r = scene.record; identity = (r['session_id'], r['generation'], r['frame_id'])
            if identity in self.retired or (identity == self.local_identity and self.observation_stamp is not None
                                            and r['as_of'] < self.observation_stamp):
                raise ValueError('Out-of-order observation requires an explicit replay seek')
            if self.local_identity is not None and identity != self.local_identity and key[1] <= previous:
                self.blocked_goal = key
            if self.local_identity is not None and identity != self.local_identity: self.retired.append(self.local_identity)
            self.local_identity = identity
            self.observation_stamp = r['as_of']
        if key == self.blocked_goal: raise ValueError('Localization reset requires an explicit new goal revision')
        self.goal_revisions[key[0]] = key[1]
        self.goals[key] = goal
        map_binding = None if asset is None else dict(snapshot_id=asset.manifest['snapshot_id'], layers_sha256=asset.manifest['layers_sha256'])
        uses_work_grid=(request.get('mode') in ('static','mapped') or request.get('completion_policy')=='continuous' or
                        getattr(asset,'passage_keepout_segments',None))
        self.latest = (self.epoch, fingerprint(request), None if scene is None else scene.record['input_fingerprint'],
                       fingerprint(map_binding), fingerprint(navigation_binding(asset) if uses_work_grid else None))
        return self.latest

    def accept(self, ticket, result):
        if (ticket != self.latest or ticket[1] != result['request_binding'] or ticket[2] != result['input_binding']['scene']
                or ticket[3] != fingerprint(result['input_binding']['static_map'])
                or ticket[4] != fingerprint(result['input_binding'].get('navigation_grid'))
                or result.get('result_binding') != fingerprint({k:v for k,v in result.items() if k != 'result_binding'})):
            return False
        self.current = result if result['status'] == 'path_found' and result['current_path_valid'] else None
        return True
