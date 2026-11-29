"""Bounded velocity sampling with causal inputs and finite-horizon checks.

Uses the dynamic-window formulation of Fox/Burgard/Thrun (1997) and ROS Noetic
sampling/early rejection semantics; no ROS plugin, optimizer or second tracker.
"""
import copy
import hashlib
from pathlib import Path
import time
import numpy as np
from perception.environment.context import fingerprint
from perception.environment.navigation import navigation_geometry
from navigation.kinematics import (advance,bound_target,minimum_turning_radius,motion_rates,velocity_step,
    turning_residual,ramp_path,stopping_time,stopping_travel,velocity_window,sample_trajectory)
from navigation.planning.continuity import check_reference,local_goal,context_binding
from navigation.planning.collision import SweepChecker,CertificationBudget
from navigation.planning.curvature import motion_valid,reconnect_paths
from navigation.planning.footprint import footprint_status,wrap
from navigation.planning.inputs import scene_status,request_status,validate_grid
from navigation.planning.motion import interpolate_se2,motion_uncertainty_margin
from navigation.planning.people import PeopleModel,footprint_risk,social_groups
from navigation.planning.rollout import distinct_reference_indices,project_action,reference_actions,segments,project_progress,shared_suffix
from navigation.planning.planner import se2,transform_poses
from .config import load_control_section
from .tracking import feedback_valid,load_config as tracking_config


def load_config(path=None):
    settings=load_control_section('dwa',path)
    if path is not None:
        for key,value in load_control_section('dwa').items():
            if key.startswith('people_'):settings.setdefault(key,value)
    from navigation.safety.config import load_safety_config
    shared=load_safety_config()
    for name in ('prediction_s','sample_s'):
        if name in settings and settings[name]!=shared[name]:
            raise ValueError('DWA prediction settings must match safety config: '+name)
        settings[name]=shared[name]
    if any(type(v) not in (int,float) or not np.isfinite(v) or v<=0 for v in settings.values()):
        raise ValueError('Invalid DWA configuration')
    if any(type(settings[k]) is not int for k in ('linear_samples','angular_samples','max_candidates','certification_max_checks')):
        raise ValueError('DWA sample counts must be integers')
    if settings['linear_samples']*(settings['angular_samples']+1)+7>settings['max_candidates'] or settings['max_candidates']>64:
        raise ValueError('DWA candidate budget exceeded')
    if settings['certification_budget_s']>settings['max_compute_s']:
        raise ValueError('Certification budget exceeds the whole control computation budget')
    ratio=settings['people_risk_horizon_s']/settings['people_risk_sample_s']
    if settings['people_risk_horizon_s']<settings['prediction_s'] or not 1<=round(ratio)<=32 or abs(ratio-round(ratio))>1e-8:
        raise ValueError('Invalid DWA people scoring timeline')
    return settings


def _record_sweep(statistics, check, phase, elapsed):
    statistics[phase + '_sweep_ms'] += elapsed * 1000
    for key, value in check.get('timing_ms', {}).items():
        statistics[key + '_ms'] += value
    statistics['cpu_fallbacks'] += int(check.get('adaptive_fallback', False))
    for key in ('reused_segments', 'gpu_refinement_batches', 'gpu_refinement_enclosures'):
        statistics[key] += check.get(key, 0)


class DwaController:
    def __init__(self,planning,motion,geometry,*,asset=None,settings=None,device_batch=None,execution=False):
        self.device_batch=device_batch
        self.diagnostics=False
        self.planning=copy.deepcopy(planning);self.motion=copy.deepcopy(motion);self.geometry=geometry;self.asset=asset
        self.settings=copy.deepcopy(settings) if settings is not None else load_config();self.goal_settings=tracking_config()
        if 'people_risk_horizon_s' not in self.settings:
            self.settings.update({key:value for key,value in load_config().items() if key.startswith('people_')})
        from navigation.safety.config import load_safety_config
        self.safety_settings=load_safety_config()
        for name in ('prediction_s','sample_s'):
            if self.settings.get(name)!=self.safety_settings[name]:
                raise ValueError('DWA prediction settings must match safety config: '+name)
        self.sweep=SweepChecker(motion.get('collision_backend','cpu'),motion.get('collision_library'))
        self.sweep.metrics=None if device_batch is None else device_batch.metrics
        sources=[Path(__file__),Path(__file__).parents[1]/'kinematics.py',Path(__file__).parents[1]/'safety/guard.py',
            Path(__file__).parents[1]/'planning/collision.py',Path(__file__).parents[1]/'planning/footprint.py',
            Path(__file__).parents[1]/'planning/curvature.py',Path(__file__).parents[1]/'planning/rollout.py',
            Path(__file__).parents[1]/'planning/people.py']
        if self.sweep.backend=='cuda':sources.append(Path(self.sweep.library))
        if device_batch is not None:sources.extend([Path(__file__).with_name('device.py'),Path(device_batch.library)])
        self.backend_binding={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
        self.configuration_binding=fingerprint([self.planning,self.motion,self.settings,self.goal_settings,self.safety_settings,
            geometry.footprint.tolist(),geometry.base_from_lidar.tolist(),self.backend_binding])
        self.sweep.warmup();self.clear()

    def clear(self):
        self.previous=None;self.result=None;self._scene=None;self._scene_binding=None;self._people=None
        self._path_key=None;self._route=None;self._route_pose=None;self._progress=0.;self._section=0
        self._terminal_yaw=False

    def _adopt_route(self,reference):
        result=reference['result'];path,direction,cuts=reference_actions(result['path'])
        if not len(direction):raise ValueError('empty_reference')
        if np.any(abs(direction)==2) and not self.motion.get('allow_in_place_rotation',False):
            raise ValueError('reference_requires_rotation')
        if not self.motion['allow_reverse'] and np.any(direction==-1):raise ValueError('reference_requires_reverse')
        context=reference['context_binding'];continuity=result.get('reference_continuity') or {}
        source=result['result_binding'];origin=continuity.get('origin_result',source)
        section=0;progress=0.;adoption='new_route'
        if self._route is not None:
            old_context,old_source,old_origin,old_as_of,old,old_directions,old_cuts=self._route
            if (context==old_context and old_as_of<=reference['as_of'] and
                    (continuity.get('source_result')==old_source or continuity.get('origin_result')==old_origin)):
                count=shared_suffix(old,path)
                old_start,new_start=len(old)-count,len(path)-count
                lo,hi=old_cuts[self._section:self._section+2]
                endpoint=hi-old_start+new_start
                matches=np.flatnonzero(cuts[1:]==endpoint)
                if not len(matches) or old_start>hi:
                    raise ValueError('reference_join_unfinished_action')
                section=int(matches[0]);start=cuts[section];action=direction[start]
                if (action!=old_directions[lo] or max(lo,old_start)-old_start+new_start<start or
                        abs(action)==2 and (lo<old_start or lo-old_start+new_start!=start)):
                    raise ValueError('reference_join_unfinished_action')
                if abs(action)==1 and old_start<hi:
                    anchor=max(lo,old_start)
                    old_arc=np.linalg.norm(np.diff(old[lo:anchor+1,:2],axis=0),axis=1).sum()
                    new_arc=np.linalg.norm(np.diff(path[start:anchor-old_start+new_start+1,:2],axis=0),axis=1).sum()
                    progress=max(0.,self._progress-old_arc+new_arc)
                elif abs(action)==2:progress=self._progress
                adoption='retained_route'
            elif context!=old_context:self.previous=None
        self._section=section;self._progress=progress
        if adoption=='new_route':self._terminal_yaw=False
        self._route=(context,source,origin,reference['as_of'],path,direction,cuts)
        self._path_key=reference['binding']
        return adoption

    def _reference_join(self,start,initial,raw_velocity,path,action,projection,certify,check_pose):
        i,fraction,_,target=projection
        tolerance=self.goal_settings['goal_position_tolerance_m']
        distance=np.linalg.norm(start[:2]-target[:2]);angle=abs(wrap(start[2]-target[2]))
        if abs(action)==2 and distance<=tolerance and angle<=self.goal_settings['goal_yaw_tolerance_rad']:
            if distance<1e-6:return path,action,'on_reference'
            shifted=path.copy();shifted[:,:2]=start[:2]
            remaining=np.vstack([start,shifted[i+1:]])
            state=certify(remaining)
            if state=='free':return shifted,action,'recertified_rotation'
            raise ValueError('reference_join_rotation_'+state)
        if abs(action)==1 and distance<1e-6 and angle<1e-6:return path,action,'on_reference'
        start_state=check_pose(start)
        if start_state!='free':raise ValueError('reference_join_'+start_state)
        endpoint_states={}

        def endpoint_state(endpoint):
            key=tuple(endpoint)
            if key not in endpoint_states:endpoint_states[key]=check_pose(endpoint)
            return endpoint_states[key]

        failure='no_short_connection'
        if abs(action)==1 and distance<=.25 and angle<=.4:
            # A nearby reference remains guidance for trajectories integrated
            # from the measured pose and velocity. Certify the projection gap
            # as well, without inserting a high-curvature correction for noise.
            state=endpoint_state(target)
            if state=='free':state=certify(np.vstack([start,target]))
            if state=='free':return path,action,'recertified_projection'
            failure=state
        if distance>.6:raise ValueError('reference_join_outside_short_connection')
        # The connector stays in the translation direction already required by
        # this action. A pivot uses a temporary translation ending at its anchor.
        choices=[]
        if abs(action)==2:
            choices.append((path[0],path[1:],1))
            if self.motion['allow_reverse']:choices.append((path[0],path[1:],-1))
        else:
            choices.append((target,path[i+1+int(fraction>=1.-1e-8):],action))
            choices.extend((path[j],path[j+1:],action) for j in range(i+1,min(i+5,len(path)))
                           if np.linalg.norm(path[j,:2]-target[:2])<=.6)
        attempts=0
        skipped_alternates=False
        checked_shapes=set()
        for endpoint,tail,gear in choices:
            if min(initial[0]*gear,raw_velocity[0]*gear)<-self.goal_settings['stopped_linear_mps']:
                if failure=='no_short_connection':failure='opposite_measured_motion'
                continue
            state=endpoint_state(endpoint)
            if state!='free':
                if failure!='unknown':failure=state
                continue
            endpoint_attempts=0
            for connector in reconnect_paths(start,endpoint,self.motion,.8,reverse=gear<0):
                shape=np.round(connector,6)
                shape[:,2]=np.round(wrap(connector[:,2]),6)
                key=tuple(shape.flat)
                if key in checked_shapes:continue
                checked_shapes.add(key)
                if not motion_valid(connector,self.motion):continue
                if attempts==4:raise ValueError('reference_join_short_connection_candidates_exhausted')
                if endpoint_attempts==2:
                    skipped_alternates=True
                    break
                attempts+=1
                endpoint_attempts+=1
                state=certify(np.vstack([connector,tail]) if abs(action)==2 else connector)
                if state=='free':
                    if abs(action)==2:return connector,gear,'rotation_anchor_connection'
                    return np.vstack([connector,tail]),gear,'translation_connection'
                if failure!='unknown':failure=state
        if skipped_alternates:raise ValueError('reference_join_short_connection_candidates_exhausted')
        raise ValueError('reference_join_'+failure)

    def _model(self,scene):
        binding=scene.record['input_fingerprint']
        if self._scene is not scene or self._scene_binding!=binding:
            self._scene,self._scene_binding,self._people=scene,binding,PeopleModel(scene,self.planning['people'])
        return self._people

    def _coarse_clear(self,points,grid):
        """Definite collision rejection only; success still needs a full sweep."""
        poses=points[:,1:];c,s=np.cos(poses[:,2]),np.sin(poses[:,2]);fp=self.geometry.footprint
        xy=np.empty((len(poses),len(fp),2))
        xy[:,:,0]=poses[:,0,None]+c[:,None]*fp[:,0]-s[:,None]*fp[:,1]
        xy[:,:,1]=poses[:,1,None]+s[:,None]*fp[:,0]+c[:,None]*fp[:,1]
        ij=np.floor((xy-grid.metadata['origin_xy'])/grid.metadata['resolution']).astype(int)
        shape=np.array(grid.layers['occupancy'].shape)[::-1]
        return bool((ij>=0).all() and (ij<shape).all() and not np.any(grid.layers['occupancy'][ij[:,:,1],ij[:,:,0]]!=0))

    def risk_times(self):
        duration=self.settings['people_risk_horizon_s']
        return np.linspace(0.,duration,round(duration/self.settings['people_risk_sample_s'])+1)

    def _risk_forecast(self,points,terminal,target,path,arc,start_progress,end_progress,grid,times):
        """Continue a candidate for soft scoring within the current reference action."""
        near_time=points[-1,0]
        near_end=points[-1,1:]
        near=times<=near_time
        poses=np.empty((len(times),3));poses[near],_=sample_trajectory(points,times[near])
        elapsed=times[~near]-near_time
        remaining=arc[-1]-end_progress
        cfg=self.settings
        if remaining>self.goal_settings['goal_position_tolerance_m'] and abs(target[0])>1e-8 and terminal[0]*target[0]>0.:
            projected=np.r_[end_progress,np.minimum(arc[-1],end_progress+abs(terminal[0])*elapsed)]
            ref=np.column_stack([np.interp(projected,arc,column) for column in
                (path[:,0],path[:,1],np.unwrap(path[:,2]))])
            error=near_end-ref[0];error[2]=wrap(error[2])
            fade=np.maximum(0.,1.-(projected[1:]-end_progress)/cfg['lookahead_m'])
            extension=ref[1:]+fade[:,None]*error
            if (np.linalg.norm(error[:2])<=cfg['people_risk_join_distance_m'] and abs(error[2])<=cfg['people_risk_join_yaw_rad'] and
                    -.2<=end_progress-start_progress<=np.linalg.norm(np.diff(points[:,1:3],axis=0),axis=1).sum()+cfg['people_risk_join_distance_m'] and
                    self._coarse_clear(np.c_[times[~near],extension],grid)):
                poses[~near]=extension
                return poses,0.
        # A full stop scales both rates together. Integrate that common scale
        # along the fixed-curvature arc and hold the resulting pose at rest.
        brake_time=float(stopping_time(terminal,self.motion))
        moving=np.minimum(elapsed,brake_time)
        poses[~near]=advance(near_end,terminal,moving*(1.-.5*moving/max(brake_time,1e-15)))
        waiting=max(0.,times[-1]-near_time-brake_time) if remaining>self.goal_settings['goal_position_tolerance_m'] else 0.
        return poses,waiting

    def command(self,request,scene,feedback,reference,*,now,clock_domain,dt=.1,pending=None):
        began=time.perf_counter();self.result=None;timing={};budget=None;certification_start=None;join_budget_failed=False
        results=[]
        certification=dict(prediction_sweep_ms=0.,reference_join_sweep_ms=0.,people_ms=0.,enclosures_ms=0.,cpu_fallback_ms=0.,
            cpu_fallbacks=0,reused_segments=0,gpu_refinement_batches=0,gpu_refinement_enclosures=0)
        out=dict(status='unavailable',reason=None,velocity=[0.,0.],control_mode='dwa',executable=False,
            request_binding=fingerprint(request),scene_binding=scene.record['input_fingerprint'])
        try:
            if not 0<dt<=.2:raise ValueError('invalid_control_period')
            reason=scene_status(scene,now,clock_domain,self.planning) or request_status(request,scene,now,clock_domain)
            if reason:raise ValueError(reason)
            if request.get('goal_behavior','pass_through') not in ('stop','pass_through'):raise ValueError('invalid_goal_behavior')
            if request.get('motion_intent','forward_preferred')!='forward_preferred':raise ValueError('reverse_or_unknown_intent_not_supported')
            if not feedback_valid(feedback,scene,now,clock_domain,self.goal_settings['feedback_max_age_s']):
                raise ValueError('feedback_invalid')
            scene.verify();validate_grid(scene.geometry)
            if reference is None:raise ValueError('waiting_for_background_reference')
            check_reference(reference,request,scene,self.asset,self.settings['reference_max_age_s'])
            out['reference_binding']=reference['binding']
            model=self._model(scene)
            if model.status=='invalid' or model.status=='missing' and model.config['required']:raise ValueError(model.reason)
            velocity=np.asarray(feedback['velocity'],float);age=now-feedback['stamp_s']
            raw_velocity=np.asarray(feedback.get('velocity_raw',velocity),float)
            if raw_velocity.shape!=(2,) or not np.isfinite(raw_velocity).all():
                raise ValueError('raw_feedback_invalid')
            reverse=self.motion['max_reverse_mps']*self.motion['max_initial_profile_ratio'] if self.motion['allow_reverse'] else self.motion['reverse_tolerance_mps']
            if (velocity[0]<-reverse or
                    velocity[0]>self.motion['max_forward_mps']*self.motion['max_initial_profile_ratio'] or
                    abs(velocity[1])>self.motion['max_angular_rps']*self.motion['max_initial_profile_ratio'] or
                    turning_residual(velocity,self.motion)<-1e-7):raise ValueError('feedback_outside_motion_model')
            contact_grid=navigation_geometry(scene,now=now,asset=self.asset,check_asset=True)
            out['navigation_geometry']=scene.geometry.metadata.get('navigation_fusion')
            if footprint_status(contact_grid,self.geometry,feedback['pose'],self.planning['safety_margin_m'])!='free':
                raise ValueError('current_footprint_not_free')
            grid,binding,dynamic=model.navigation_grid(scene);groups,_=social_groups(request,scene,model)
            timing['inputs_reference']=(time.perf_counter()-began)*1000;stage=time.perf_counter()
            actual_pending=velocity if pending is None else np.asarray(pending,float)
            aged,initial=ramp_path(feedback['pose'],velocity,actual_pending,self.motion,age,self.settings['sample_s'],timed=True)
            start=aged[-1,1:]
            changed=reference['binding']!=self._path_key
            adoption=self._adopt_route(reference) if changed else 'same_reference'
            path,direction,cuts=self._route[-3:]
            if request['mode']=='mapped':
                world=np.asarray(scene.record['localization']['world_from_lidar'])
                path=transform_poses(path,se2(self.geometry.pose(world))@np.linalg.inv(se2(self.geometry.pose(np.asarray(scene.record['prior']['map_from_local'])@world))))
            adjusted=(reference['result'].get('follow_goal_adjustment') or {}).get('selected_goal') is not None
            terminal=path[-1,:2].copy() if adjusted else None
            lo,hi=cuts[self._section:self._section+2];action=direction[lo]
            if adoption=='new_route' or self._route_pose is None:
                traveled=max(0.,now-reference['as_of'])*self.motion['max_forward_mps']
            else:traveled=np.linalg.norm(start[:2]-self._route_pose)
            self._route_pose=start[:2].copy()
            window=min(self.settings['path_window_m'],.25+traveled)
            projection=project_action(start,path[lo:hi+1],action,
                lower=max(0.,self._progress-.2),upper=self._progress+window)
            pos_tol=self.goal_settings['goal_position_tolerance_m'];yaw_tol=self.goal_settings['goal_yaw_tolerance_rad']
            cusp=path[hi];projected=projection[3]
            length=(np.sum(abs(wrap(np.diff(path[lo:hi+1,2])))) if abs(action)==2 else
                    np.linalg.norm(np.diff(path[lo:hi+1,:2],axis=0),axis=1).sum())
            stop_tolerance=yaw_tol if abs(action)==2 else pos_tol
            if (hi<len(direction) and projection[2]>=max(length/2,length-stop_tolerance) and
                    np.linalg.norm(start[:2]-cusp[:2])<=pos_tol and abs(wrap(start[2]-cusp[2]))<=yaw_tol and
                    max(abs(velocity[0]),abs(raw_velocity[0]),abs(initial[0]))<=self.goal_settings['stopped_linear_mps'] and
                    max(abs(velocity[1]),abs(raw_velocity[1]),abs(initial[1]))<=self.goal_settings['stopped_angular_rps']):
                self._section+=1;self._progress=0.
                lo,hi=cuts[self._section:self._section+2];action=direction[lo]
                projection=project_action(start,path[lo:hi+1],action,upper=window)
                projected=projection[3];changed=True
            path=path[lo:hi+1];cusp_stop=hi<len(direction)

            def ensure_budget():
                nonlocal budget,certification_start
                if budget is None:
                    certification_start=time.perf_counter()
                    budget=CertificationBudget(min(began+self.settings['max_compute_s'],
                        certification_start+self.settings['certification_budget_s']),self.settings['certification_max_checks'])

            def sweep(poses,margin,phase):
                started=time.perf_counter()
                check=self.sweep.check(grid,self.geometry,poses,margin,self.safety_settings['max_sweep_samples'],binding=binding,budget=budget)
                _record_sweep(certification, check, phase, time.perf_counter() - started)
                if not budget.check():raise ValueError(budget.reason)
                return check

            join_margin=self.planning['safety_margin_m']+motion_uncertainty_margin(feedback,self.geometry,self.settings['prediction_s'])

            def certify_join(candidate):
                nonlocal join_budget_failed
                ensure_budget()
                try:
                    dense,padding=interpolate_se2(candidate,grid.metadata['resolution'],self.safety_settings['max_sweep_samples'])
                    return sweep(dense,join_margin+padding,'reference_join')['status']
                except ValueError as error:
                    join_budget_failed=budget.reason is not None or str(error)=='trajectory_sampling_budget_exceeded'
                    raise

            def join_pose_status(pose):
                return footprint_status(grid,self.geometry,pose,join_margin)

            separation=np.linalg.norm(start[:2]-projected[:2]);heading=abs(wrap(start[2]-projected[2]))
            joined='on_reference';drive_action=action
            out.update(reference_adoption=adoption,reference_join_distance_m=float(separation),
                reference_join_yaw_error_rad=float(heading))
            if (abs(action)==1 and not cusp_stop and request.get('goal_behavior')=='stop' and
                    np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1).sum()-projection[2]<=2*self.settings['lookahead_m']):
                terminal_distance=np.linalg.norm(start[:2]-path[-1,:2])
                turn=wrap(path[-1,2]-start[2])
                terminal_yaw_tol=yaw_tol/2 if self._terminal_yaw else yaw_tol
                if (len(request['goal'])==3 and terminal_distance<=pos_tol and abs(turn)>terminal_yaw_tol and
                        max(abs(velocity[0]),abs(raw_velocity[0]),abs(initial[0]))<=self.goal_settings['stopped_linear_mps']):
                    if not self.motion.get('allow_in_place_rotation',False):raise ValueError('reference_join_terminal_offset')
                    pivot=np.vstack([start,[*start[:2],start[2]+turn]])
                    status=certify_join(pivot)
                    if status!='free':raise ValueError('reference_join_terminal_rotation_'+status)
                    self._terminal_yaw=True
                    path=pivot;drive_action=2 if turn>0 else -2;joined='recertified_terminal_rotation'
                elif separation>pos_tol*2/3 and terminal_distance<=2*self.settings['lookahead_m']:
                    raise ValueError('reference_join_terminal_offset')
            if joined=='on_reference' and (changed or abs(action)==2 or separation>pos_tol or heading>.4):
                path,drive_action,joined=self._reference_join(start,initial,raw_velocity,path,action,projection,certify_join,join_pose_status)
            rotation_mode=abs(drive_action)==2
            gear=0 if rotation_mode else int(drive_action)
            cusp_stop=cusp_stop or joined=='rotation_anchor_connection'
            if joined!='rotation_anchor_connection':self._progress=max(self._progress,projection[2])
            out['reference_join']=joined
            out['reference_motion']=dict(direction=gear,section=self._section,stop_at_cusp=bool(cusp_stop))
            if rotation_mode:out['reference_motion']['rotation']=True
            prepared=segments(path)
            if not rotation_mode and not len(prepared[2]):raise ValueError('empty_reference')
            goal=terminal if adjusted else local_goal(request,scene,self.geometry,self.asset,self.planning)
            stop=request.get('goal_behavior','pass_through')=='stop'
            minimum=self.motion.get('minimum_command_speeds')
            reachable_low,reachable_high=velocity_window(initial,self.motion,dt)
            braking_lookahead=self.safety_settings.get('braking_response_s',0.)+dt
            stop_travel=stopping_travel([initial,raw_velocity],self.motion,braking_lookahead)
            approach_brake=False
            round_turn_to_zero=False
            if rotation_mode:
                progress=0.;arc=np.zeros(len(path));speed=0.
                error=wrap(path[-1,2]-start[2])
                tolerance=self.goal_settings['goal_yaw_tolerance_rad']
                if joined=='recertified_terminal_rotation':tolerance/=2
                remaining=max(0.,abs(error)-tolerance/2)
                limit=min(self.motion['max_angular_rps'],remaining/self.settings['goal_approach_time_s'])
                if minimum and abs(error)>tolerance:
                    limit=max(limit,minimum['angular_rps'])
                approach_brake=abs(error)<=tolerance+np.max(np.sign(error)*stop_travel[:,1])
                target_w=np.sign(error)*limit
                low=np.array([0.,max(-limit,reachable_low[1])])
                high=np.array([0.,min(limit,reachable_high[1])])
                choices=[np.zeros(2)];speed_limits=dict(angular_approach=float(limit))
                # Arrive at the pivot and brake translation before rotating.
                if abs(initial[0])<=self.goal_settings['stopped_linear_mps']:
                    if high[1]>=low[1]:
                        choices.extend(np.array([0.,w]) for w in np.linspace(low[1],high[1],self.settings['angular_samples']))
                        choices.append(np.array([0.,np.clip(target_w,low[1],high[1])]))
                    elif abs(initial[1])>limit:
                        choices.append(np.array([0.,np.copysign(limit,initial[1])]))
                    if minimum and limit>=minimum['angular_rps']:
                        choices.append(np.array([0.,np.sign(error)*minimum['angular_rps']]))
            else:
                _,_,length,arc=prepared
                progress=0. if joined.endswith('_connection') else projection[2]
                target_s=min(arc[-1],progress+self.settings['lookahead_m'])
                target=np.array([np.interp(target_s,arc,path[:,k]) for k in range(2)])
                if len(goal)==3 and not cusp_stop:
                    target+=gear*max(0.,progress+self.settings['lookahead_m']-arc[-1])*np.array([np.cos(goal[2]),np.sin(goal[2])])
                error=target-start[:2];bearing=wrap(np.arctan2(error[1],error[0])-start[2])
                curvature=2*np.sin(bearing)/max(.2,np.linalg.norm(error))
                radius=minimum_turning_radius(self.motion)
                if radius is not None:curvature=np.clip(curvature,-1/radius,1/radius)
                speed_limit=self.motion['max_forward_mps'] if gear>0 else self.motion['max_reverse_mps']
                speed=min(speed_limit,self.motion['max_angular_rps']/max(abs(curvature),1e-9))
                speed_limits=dict(pursuit=float(speed))
                distance_left=max(arc[-1]-progress,np.linalg.norm(start[:2]-path[-1,:2]))
                if stop or cusp_stop:
                    tolerance=self.goal_settings['goal_position_tolerance_m']
                    remaining=max(0.,distance_left-tolerance/2)
                    approach_limit=remaining/self.settings['goal_approach_time_s']
                    if minimum and distance_left>tolerance:
                        floor=minimum['forward_mps'] if gear>0 else minimum['reverse_mps']
                        approach_limit=max(approach_limit,floor)
                    approach_brake=distance_left<=tolerance+np.max(gear*stop_travel[:,0])
                    speed=min(speed,approach_limit)
                    speed_limits['goal_approach']=float(speed)
                curve=abs(wrap(np.diff(path[:,2])))/np.maximum(np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1),1e-9)
                if len(curve)==len(length):
                    curve_speed=np.minimum(speed_limit,self.motion['max_angular_rps']*.8/np.maximum(curve,1e-9))
                    near=(arc[1:]>=progress)&(arc[:-1]<=progress+self.settings['lookahead_m'])
                    _,forward_brake,_,reverse_brake,_,_=motion_rates(self.motion)
                    brake_rate=forward_brake if gear>0 else reverse_brake
                    response=brake_rate*braking_lookahead
                    distance_to_curve=np.maximum(0.,arc[:-1]-progress)
                    # Allow the current speed to fall to each turn's cap before
                    # entry, including travel while braking has yet to take effect.
                    approach_speed=np.maximum(curve_speed,
                        np.sqrt(response**2+curve_speed**2+2.*brake_rate*distance_to_curve)-response)
                    speed=min(speed,float(np.min(np.where(near,approach_speed,np.inf))))
                    speed_limits['path_curvature']=float(speed)
                    if not model.tracks and np.all(curve[near]<1e-7):
                        # Unneeded steering on a straight can turn small pose
                        # errors into larger lateral errors during the response.
                        round_turn_to_zero=separation<=pos_tol/4 and heading<=yaw_tol/4
                        if minimum and heading<=yaw_tol:
                            floor=minimum['forward_mps'] if gear>0 else minimum['reverse_mps']
                            tracking_speed=max(abs(initial[0]),min(speed,floor))
                            round_turn_to_zero|=abs(tracking_speed*curvature)<minimum['angular_rps']/2
                angular_limit=self.motion['max_angular_rps']
                low=np.maximum([0. if gear>0 else -speed,-angular_limit],reachable_low)
                high=np.minimum([speed if gear>0 else 0.,angular_limit],reachable_high)
                # A zero target is a braking action, not an instantaneous zero state.
                choices=[np.zeros(2)]
                if initial[0]*gear>=0 and np.all(high>=low):
                    choices.extend([np.array([v,w]) for v in np.linspace(low[0],high[0],self.settings['linear_samples'])
                        for w in np.linspace(low[1],high[1],self.settings['angular_samples'])])
                    choices.extend([np.clip([gear*speed,gear*speed*curvature],low,high),np.clip(initial if self.previous is None else self.previous,low,high)])
                    if minimum or round_turn_to_zero:
                        # Zero is a braking target for angular velocity, not an
                        # assertion that the vehicle's current yaw rate is zero.
                        choices.extend(np.array([v,0.]) for v in np.linspace(low[0],high[0],self.settings['linear_samples']))
                    if minimum:
                        floor=minimum['forward_mps'] if gear>0 else minimum['reverse_mps']
                        if speed>=floor:
                            choices.append(np.array([gear*floor,0.]))
                        turn_sign=np.sign(gear*curvature)
                        if turn_sign:
                            for target_v in (gear*floor,low[0],high[0]):
                                if abs(target_v)>=floor and abs(target_v)<=speed:
                                    choices.append(np.array([target_v,turn_sign*minimum['angular_rps']]))
                elif initial[0]*gear>=0 and (initial[0]*gear>speed or abs(initial[1])>angular_limit):
                    # A bounded actuator target for speed recovery. The measured
                    # overspeed is never clipped or replaced by this target state.
                    recovery_v=gear*min(speed,abs(initial[0]))
                    choices.append(bound_target([recovery_v,initial[1]],self.motion))
                    if minimum or round_turn_to_zero:
                        choices.append(np.array([recovery_v,0.]))
                tangent_error=wrap(projected[2]-start[2])
                if (minimum and self.motion.get('allow_in_place_rotation',False) and not round_turn_to_zero and
                        max(abs(initial[0]),abs(raw_velocity[0]))<=self.goal_settings['stopped_linear_mps'] and
                        abs(tangent_error)>yaw_tol/2):
                    # Recover the tangent from rest when applying the smallest
                    # translation would move away from a turn's reference.
                    choices.append(np.array([0.,np.copysign(minimum['angular_rps'],tangent_error)]))
            choices=np.unique(np.round(choices,12),axis=0)
            if minimum:
                v,w=choices[:,0],choices[:,1]
                valid_v=(np.abs(v)<1e-9)|(v>=minimum['forward_mps']-1e-9)|(v<=-minimum['reverse_mps']+1e-9)
                valid_w=(np.abs(w)<1e-9)|(np.abs(w)>=minimum['angular_rps']-1e-9)
                choices=choices[valid_v & valid_w]
            if round_turn_to_zero:choices=choices[np.abs(choices[:,1])<1e-9]
            choices=choices[np.asarray(turning_residual(choices,self.motion))>=-1e-9]
            if self.diagnostics:
                out['sampling']=dict(initial=initial.tolist(),observation_velocity=velocity.tolist(),dt=dt,
                    speed_limits=speed_limits,speed=float(speed),low=low.tolist(),high=high.tolist(),
                    empty_window=bool(np.any(high<low)),choices=choices.tolist())
            at_goal=(stop and not cusp_stop and joined!='recertified_terminal_rotation' and
                     (rotation_mode or arc[-1]-progress<=self.goal_settings['goal_position_tolerance_m']) and
                     np.linalg.norm(start[:2]-goal[:2])<=self.goal_settings['goal_position_tolerance_m'] and
                     (len(goal)==2 or abs(wrap(start[2]-goal[2]))<=self.goal_settings['goal_yaw_tolerance_rad']))
            if at_goal or approach_brake:
                # Keep zero as a target while the endpoint or nominal braking
                # trigger applies; this does not assert physical arrival.
                choices=np.zeros((1,2))
            out['approach_brake']=bool(approach_brake)
            if minimum:
                out['minimum_command_blocked']=bool(not at_goal and not approach_brake and not np.any(np.abs(choices)>1e-9))
            if len(choices)>self.settings['max_candidates']:raise ValueError('candidate_budget_exceeded')
            risk_time=self.risk_times()
            baseline={}
            if self.device_batch is None:
                # Shared current-state propagation; candidate arrays remain bounded.
                n=max(2,int(np.ceil(self.settings['prediction_s']/self.settings['sample_s'])))
                step=self.settings['prediction_s']/n;poses=np.empty((n+1,len(choices),3));poses[0]=start
                current=np.broadcast_to(initial,(len(choices),2)).copy()
                for i in range(n):
                    after=velocity_step(current,choices,self.motion,step)
                    poses[i+1]=advance(poses[i],(current+after)/2,step);current=after
                timing['candidate_generation']=(time.perf_counter()-stage)*1000;stage=time.perf_counter()
                results=[];rejects={};forecasts=[];social=[];waiting=[]
                for j,desired in enumerate(choices):
                    points=np.c_[np.arange(n+1)*step,poses[:,j]]
                    reason=None if self._coarse_clear(points,grid) else 'coarse_obstacle_or_unknown'
                    if reason:
                        rejects[reason]=rejects.get(reason,0)+1;continue
                    if rotation_mode:
                        projected=np.zeros(len(points));offset=np.linalg.norm(points[:,1:3]-path[0,:2],axis=1)
                    else:projected,offset,total=project_progress(points[:,1:3],path,prepared)
                    end=points[-1,1:]
                    ref_yaw=path[-1,2] if rotation_mode else np.interp(projected[-1],arc,np.unwrap(path[:,2]))
                    heading=wrap(ref_yaw-end[2])
                    score=(self.settings['path_weight']*float(np.mean(offset)+offset[-1])-
                        self.settings['progress_weight']*float(projected[-1]-progress)+self.settings['heading_weight']*abs(heading)+
                        self.settings['change_weight']*float(np.linalg.norm(desired-(initial if self.previous is None else self.previous))))
                    # Use supplied clearance only as a soft preference, never a certificate.
                    if 'clearance' in grid.layers:
                        ij=np.floor((end[:2]-grid.metadata['origin_xy'])/grid.metadata['resolution']).astype(int)
                        if 0<=ij[1]<grid.layers['clearance'].shape[0] and 0<=ij[0]<grid.layers['clearance'].shape[1]:
                            c=grid.layers['clearance'][ij[1],ij[0]]
                            if np.isfinite(c):score+=self.settings['clearance_weight']/max(.1,float(c))
                    if model.tracks:
                        future,wait=self._risk_forecast(points,current[j],desired,path,arc,progress,projected[-1],grid,risk_time)
                        forecasts.append(future);waiting.append(wait)
                        social.append(model.social_cost(points,groups,start_time=now))
                    results.append((score,j,points))
                if forecasts:
                    peak,mean=footprint_risk(forecasts,risk_time,*model.risk_inputs(now+risk_time,self.geometry))
                    social=np.asarray(social)+self.settings['people_risk_peak_weight']*peak+self.settings['people_risk_mean_weight']*mean
                    wait_cost=self.settings['people_wait_weight']*np.asarray(waiting)
                    baseline={j:float(score+wait) for (score,j,_),wait in zip(results,wait_cost)}
                    results=[(baseline[j]+float(cost),j,points) for (_,j,points),cost in zip(results,social)]
                timing['ranking']=(time.perf_counter()-stage)*1000;stage=time.perf_counter()
            else:
                results,rejected,baseline=self.device_batch.evaluate(self,scene,model,groups,grid,dynamic,choices,start,initial,
                    path,prepared,progress,now=now)
                rejects={'coarse_obstacle_or_unknown':rejected} if rejected else {}
                timing['candidate_generation_and_ranking']=(time.perf_counter()-stage)*1000
                stage=time.perf_counter()
                if self.sweep.backend=='cuda':self.sweep.bind_device(grid,self.device_batch.navigation_occupancy,binding=binding)
            chosen=None;certified=0
            ensure_budget()

            def people_check(points,margin,start_time,**options):
                if not budget.check():raise ValueError(budget.reason)
                started=time.perf_counter()
                try:result=model.check(points,self.geometry,margin,start_time=start_time,**options)
                finally:certification['people_ms']+=(time.perf_counter()-started)*1000
                if not budget.check():raise ValueError(budget.reason)
                return result

            counts = dict(candidate_count=len(choices), ranked_candidates=len(results), rejections=rejects,
                          valid_candidates=0, certification_attempts=0, unattempted_candidates=len(results),
                          selection_stopped_early=False)
            out.update(counts)
            if self.diagnostics:
                out['sampling']['scores']=[dict(index=int(j),cost=float(score),without_people=float(baseline.get(j,score)))
                    for score,j,_ in results]
            rejected_indices=set()
            if not budget.check():raise ValueError(budget.reason)
            for item in sorted(results,key=lambda x:x[0]):
                if not budget.check():raise ValueError(budget.reason)
                _,j,points=item;certified+=1
                out['certification_attempts']=certified
                if points is None:points=self.device_batch.trajectory(j)
                dense,err=interpolate_se2(points[:,1:],grid.metadata['resolution'],self.safety_settings['max_sweep_samples'])
                margin=self.planning['safety_margin_m']+err+motion_uncertainty_margin(feedback,self.geometry,self.settings['prediction_s'])
                check=sweep(dense,margin,'prediction')
                reason=None if check['status']=='free' else 'sweep_'+check['status']
                prediction=None
                if reason is None:
                    prediction=people_check(points,margin+dynamic.get('projection_margin_m',0.),start_time=now,
                        hard_until=model.config.get('hard_horizon_s'))
                    if not prediction['valid']:reason=prediction['reason']
                if not budget.check():raise ValueError(budget.reason)
                if reason:
                    rejects[reason]=rejects.get(reason,0)+1;rejected_indices.add(j)
                else:chosen=(item[0],j,points,prediction);break
            timing['certification']=(time.perf_counter()-stage)*1000
            counts.update(valid_candidates=int(chosen is not None), certification_attempts=certified,
                          unattempted_candidates=len(results)-certified,
                          selection_stopped_early=chosen is not None and certified<len(results))
            out.update(counts)
            if chosen is None:
                reason='predicted_people_collision' if results and rejects.get('predicted_people_collision')==len(results) else 'no_admissible_velocity'
                raise ValueError(reason)
            _,j,points,prediction=chosen;desired=choices[j];self.previous=desired.copy()
            yielded=False
            if baseline and not np.any(np.abs(desired)>1e-9):
                unblocked=min((k for k in baseline if k not in rejected_indices),key=baseline.__getitem__)
                yielded=bool(np.any(np.abs(choices[unblocked])>1e-9) and baseline[unblocked]<baseline[j]-1e-9)
            # Prediction starts now; input_binding separately retains both source times.
            points[:,0]+=age
            result=dict(status='control_ready',reason=None,control_mode='dwa',request=copy.deepcopy(request),request_binding=fingerprint(request),
                configuration_binding=self.configuration_binding,context_binding=context_binding(request,scene,self.asset),
                input_binding=dict(scene=scene.record['input_fingerprint'],as_of=feedback['stamp_s'],geometry_as_of=scene.record['as_of'],
                    frame_id=scene.record['frame_id'],clock_domain=clock_domain,feedback_source_binding=feedback.get('source_binding',fingerprint(feedback))),
                local_goal=dict(pose=goal.tolist(),actual_goal=not adjusted,goal_behavior=request.get('goal_behavior','pass_through')),
                trajectory=dict(points=points.tolist(),frame_id=scene.record['frame_id'],initialization='dwa',people_check=prediction,
                    candidate_velocity=dict(linear_x_mps=float(desired[0]),angular_z_rps=float(desired[1]),executable=False)),
                reference_binding=reference['binding'],
                **counts,
                timing_ms=dict(timing),executable=False,task_completed=False)
            result['certification']=dict(certification,**budget.summary())
            if yielded:result['yielding_to_person']=True
            result['result_binding']=fingerprint(result)
            if not budget.check():raise ValueError(budget.reason)
            self.result=result
            out.update(status='candidate',reason=None,velocity=desired.tolist(),trajectory_as_of=feedback['stamp_s'],
                trajectory_binding=result['result_binding'],source_scene_binding=scene.record['input_fingerprint'],
                reference_binding=reference['binding'],reference_as_of=reference['as_of'],continuation=False)
            if yielded:out['yielding_to_person']=True
            out['verified_path_index']=int(distinct_reference_indices(reference['result']['path'])[lo])
        except (ValueError,KeyError,TypeError,RuntimeError) as error:
            out.update(reason=str(error),velocity=[0.,0.],valid_candidates=0);self.previous=None
            if join_budget_failed or str(error).startswith('reference_join_'):
                out.update(reference_replan_required=True,reference_binding=reference['binding'])
        if budget is not None:
            out['unattempted_candidates']=len(results)-out.get('certification_attempts',0)
            timing['certification']=(time.perf_counter()-certification_start)*1000
            out['certification']=dict(certification,**budget.summary())
        out['compute_ms']=(time.perf_counter()-began)*1000
        out['timing_ms']=dict(timing)
        return out
