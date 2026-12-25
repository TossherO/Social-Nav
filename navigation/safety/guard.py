"""Independent simulation/shadow gate with finite-horizon motion checks."""
import time
import numpy as np
from perception.environment.context import fingerprint
from navigation.control.commissioning import expanded_commissioning_axes
from navigation.control.vehicle import EXECUTION_REVERSE_SPEED_FIELD
from navigation.control.speed_zones import ramp_limit
from navigation.kinematics import DIRECTIONAL_RATE_AXES,motion_rates,stopping_time,turning_residual
from navigation.kinematics import append_ramp, integration_rates, warm_kinematics
from navigation.planning.motion import interpolate_se2,motion_uncertainty_margin,warm_interpolation
from navigation.planning.continuity import follow_lease_extended,local_goal
from navigation.planning.people import PeopleModel
from navigation.planning.inputs import association_status,load_config,request_status,scene_status
from navigation.planning.near_people import NearPeopleMemory
from navigation.planning.map_keepout import local_segments,sweep_hits_segments
from navigation.planning.collision import CertificationBudget,SweepChecker
from navigation.planning.footprint import footprint_status,warm_polygon_status,goal_geometry,swept_check
from navigation.planning.mapped_footprint import FootprintView,parking_margin_grid
from perception.environment.footprint_evidence import prepare_footprint_evidence
from perception.environment.person_objects import observed_objects
from perception.environment.navigation import navigation_geometry
from .config import load_safety_config


def _symmetric_motion(motion, rates):
    model = {key: value for key, value in motion.items() if key not in DIRECTIONAL_RATE_AXES}
    model['max_acceleration_mps2'], model['max_angular_acceleration_rps2'] = rates
    return model


def predicted_trajectory(feedback, desired, motion, settings, *, pending=None, observation_age_s=0.,
                         acceleration_limits=None, braking_limits=None, braking_motion=None, response_s=0.):
    """Roll out from the feedback timestamp and optionally model braking to rest."""
    if braking_limits is not None:
        if braking_motion is not None:raise ValueError('Specify one braking model')
        braking_motion=_symmetric_motion(motion,braking_limits)
    velocity=np.asarray(feedback['velocity'],float)
    pending=velocity if pending is None else pending
    step=settings['sample_s']
    prediction_s=settings['prediction_s']
    if response_s:
        # An earlier zero request does not prove that braking has started.
        if not np.any(pending):
            pending=velocity
        # If zero is selected now, its response starts now. Otherwise the
        # selected command remains in effect until the modeled cutoff at the
        # end of the command phase, and can still accelerate during response.
        if np.any(desired):
            prediction_s+=response_s
        else:
            prediction_s=response_s
            desired=pending
    prediction_step=min(step,prediction_s/2)
    aged = max(1, int(np.ceil(observation_age_s / step)))
    future = max(1, int(np.ceil(prediction_s / prediction_step)))
    last = aged + future
    capacity = last + 1 if braking_motion is None else settings['max_sweep_samples']
    if last >= capacity:
        raise ValueError('trajectory_sampling_budget_exceeded')
    limits = integration_rates(motion, acceleration_limits)
    points = np.empty((capacity, 4))
    points[0, 0], points[0, 1:] = 0., feedback['pose']
    initial = append_ramp(points, 0, aged, observation_age_s, velocity, pending, limits)
    final = append_ramp(points, aged, future, prediction_s, initial, desired, limits)
    if braking_motion is not None:
        duration = float(stopping_time(final, braking_motion))
        if not np.isfinite(duration) or last + np.ceil(duration / step) >= capacity:
            raise ValueError('trajectory_sampling_budget_exceeded')
        if duration > 0.:
            count = int(np.ceil(duration / step))
            append_ramp(points, last, count, duration, final, (0., 0.), integration_rates(braking_motion))
            last += count
    points = points[:last + 1]
    return points[np.r_[True, np.diff(points[:, 0]) > 1e-10]]


class LocalSafety:
    def __init__(self,geometry,motion,margin,*,settings=None,people_settings=None,simulation=False,shadow=False,
                 execution=False,asset=None,commissioning=None,planning=None):
        if sum(map(bool,(simulation,shadow,execution)))!=1:raise ValueError('Choose one explicit safety mode')
        if commissioning is not None and not execution:raise ValueError('Commissioning requires live safety checks')
        if execution and (geometry.assumed or motion.get('parameters_assumed',True)):
            raise ValueError('Execution requires measured vehicle geometry and motion')
        if execution:
            longitudinal=motion.get('execution_max_longitudinal_speed_mps')
            reverse=motion.get(EXECUTION_REVERSE_SPEED_FIELD,longitudinal)
            for value,minimum in ((longitudinal,motion['max_forward_mps']),
                                (reverse,motion['max_reverse_mps']),
                                (motion.get('execution_max_angular_rps'),motion['max_angular_rps'])):
                if type(value) not in (int,float) or not np.isfinite(value) or value<minimum:
                    raise ValueError('Execution requires explicit feedback speed bounds covering commands')
        self.execution=execution
        self.shadow=shadow
        self.asset=asset
        self.commissioning=commissioning
        navigation_execution = execution and commissioning is None
        self.expanded_axes=expanded_commissioning_axes(motion,None if commissioning is None else commissioning.target)
        geometry=geometry.motion_frame
        self.geometry=geometry;self.motion=motion;self.margin=margin
        speed_profile=motion.get('commissioning_baseline',motion) if commissioning is not None else motion
        ratio=motion.get('max_initial_profile_ratio',1.)
        forward=speed_profile['max_forward_mps']
        reverse=speed_profile['max_reverse_mps'] if motion['allow_reverse'] else 0.
        angular=speed_profile['max_angular_rps']
        high=speed_profile['execution_max_longitudinal_speed_mps'] if execution else 0.
        low=-speed_profile.get(EXECUTION_REVERSE_SPEED_FIELD,high) if execution else 0.
        angular_limit=speed_profile.get('execution_max_angular_rps')
        if self.expanded_axes[0]:
            linear=commissioning.target[0]
            # Pose estimates are signed, so only the requested direction expands.
            if linear>0.:forward=high=linear
            else:reverse,low=-linear,linear
        if self.expanded_axes[1]:
            angular=angular_limit=abs(commissioning.target[1])
        self.model_speed_bounds=(-reverse*ratio,forward*ratio,angular*ratio)
        if execution:
            self.execution_speed_bounds=(low,high,angular_limit)
        self.settings=load_safety_config(navigation_execution=navigation_execution)
        if settings is not None:self.settings.update(settings)
        if any(not np.isfinite(v) or v<=0 for v in self.settings.values()):raise ValueError('Invalid safety setting')
        self.reference_rates = (motion['max_acceleration_mps2'], motion['max_angular_acceleration_rps2'])
        self.reference_motion = motion
        self.braking_motion = motion if navigation_execution or any(self.expanded_axes) else None
        self.braking_response_s = self.settings.get('braking_response_s', 0.) if navigation_execution else 0.
        if DIRECTIONAL_RATE_AXES.keys() & motion.keys():
            self.reference_rates = (self.settings['reference_linear_rate_mps2'],
                                    self.settings['reference_angular_rate_rps2'])
            self.reference_motion = _symmetric_motion(motion, self.reference_rates)
            if any(self.expanded_axes):
                linear_reference, angular_reference = self.reference_rates
                _, forward_brake, _, reverse_brake, _, angular_brake = motion_rates(motion)
                self.braking_motion = dict(self.reference_motion,
                    max_forward_deceleration_mps2=min(linear_reference,forward_brake),
                    max_reverse_deceleration_mps2=min(linear_reference,reverse_brake),
                    max_angular_deceleration_rps2=min(angular_reference,angular_brake))
        self.last_target=np.zeros(2)
        self.planning=load_config() if planning is None else planning
        self.people_settings=self.planning['people'] if people_settings is None else people_settings
        self._people_cache=None
        self._near_people=NearPeopleMemory(geometry,motion,self.people_settings)
        self.sweep=SweepChecker(motion.get('collision_backend','cpu'),motion.get('collision_library'))
        warm_kinematics(self.motion)
        warm_interpolation()
        warm_polygon_status()
        if shadow:self.sweep.warmup()

    def _people(self,scene):
        # Called only after scene verification, including on cache hits. An ID alone
        # cannot certify unchanged source bytes or a changed prediction policy.
        binding=(scene.record['input_fingerprint'],fingerprint(self.people_settings))
        cached=self._people_cache
        if cached is None or cached[0] is not scene or cached[1]!=binding:
            cached=(scene,binding,PeopleModel(scene,self.people_settings))
            self._people_cache=cached
        return cached[2]

    def observe_people(self,scene,*,now,clock_domain):
        """Accumulate verified occupancy evidence even without a motion proposal."""
        if scene_status(scene,now,clock_domain,self.planning):
            return None
        scene.verify()
        return self._near_people.observe(scene,self._people(scene),now=now)

    def gate(self,proposal,request,scene,feedback,*,now,clock_domain,dt,emergency_stop=False,manual_override=False,
             pending=None,source_request=None):
        began=time.perf_counter()
        result=dict(velocity=[0.,0.],state='braking',reason=None,executable=False,scope='execution_check' if self.execution else 'shadow_safety' if self.shadow else 'simulation_safety',
            request_binding=fingerprint(request),scene_binding=scene.record['input_fingerprint'])
        # Deliberately independent of the controller's validity function.
        r=scene.record
        retained=None;observation_error=None
        try:
            retained=self.observe_people(scene,now=now,clock_domain=clock_domain)
        except (ValueError,KeyError,TypeError) as error:
            observation_error=error
        if retained is not None and retained.records:
            result['near_people']=retained.summary()
        try:
            invalid=(feedback is None or feedback.get('status')!='valid' or not feedback.get('source') or
                feedback.get('local_identity')!=[r['session_id'],r['generation'],r['frame_id']] or
                feedback.get('clock_domain')!=clock_domain or np.shape(feedback.get('velocity'))!=(2,) or
                np.shape(feedback.get('pose'))!=(3,) or not np.isfinite(feedback['pose']).all() or
                not np.isfinite(feedback['velocity']).all() or not 0<dt<=.2 or
                not 0<=now-feedback.get('stamp_s',-np.inf)<=self.settings['feedback_max_age_s'])
        except (ValueError,TypeError):invalid=True
        if invalid:
            self.last_target=np.zeros(2)
            return dict(result,reason='feedback_invalid',state='stop_request')
        if self.geometry.base is not self.geometry:
            feedback=dict(feedback,pose=self.geometry.from_base(feedback['pose']).tolist())
        velocity=np.asarray(feedback['velocity'])
        tolerance=1e-9 if self.commissioning is not None else 0.
        low,high,angular=self.model_speed_bounds
        if (not low-tolerance<=velocity[0]<=high+tolerance or
                abs(velocity[1])>angular+tolerance or
                turning_residual(velocity,self.motion)<-1e-7):
            self.last_target=np.zeros(2)
            return dict(result,reason='feedback_outside_motion_model',state='stop_request')
        if self.execution:
            low,high,angular=self.execution_speed_bounds
            if not low-tolerance<=velocity[0]<=high+tolerance or abs(velocity[1])>angular+tolerance:
                self.last_target=np.zeros(2)
                return dict(result,reason='feedback_exceeds_execution_speed_bound',state='stop_request')
        reason=None;desired=np.zeros(2)
        if emergency_stop:reason='emergency_stop'
        elif manual_override:reason='manual_override'
        elif request_status(request,scene,now,clock_domain):reason=request_status(request,scene,now,clock_domain)
        elif (clock_domain!=r['clock_domain'] or r['localization']['status']!='valid' or r['geometry']['status']!='valid' or
                not 0<=now-r['as_of']<=self.planning['max_geometry_age_s']):reason='observation_invalid_or_stale'
        elif proposal is None or proposal.get('status')!='candidate':reason='planner_unavailable'
        elif self.commissioning is None and proposal.get('control_mode')!='dwa':reason='unsupported_control_mode'
        elif self.commissioning is not None:
            from navigation.control.commissioning import CONTROL_MODE
            if (proposal.get('control_mode')!=CONTROL_MODE or not self.commissioning.matches(request,scene) or
                    not self.commissioning.allows(proposal.get('velocity'))):
                reason='commissioning_target_invalid'
        if not reason and source_request is not None and not follow_lease_extended(source_request,request):
            reason='proposal_binding_or_age_invalid'
        if not reason and (proposal.get('request_binding')!=fingerprint(source_request if source_request is not None else request) or proposal.get('scene_binding')!=r['input_fingerprint'] or
                not 0<=now-proposal.get('trajectory_as_of',-np.inf)<=self.settings['max_input_age_s']):reason='proposal_binding_or_age_invalid'
        if not reason:
            desired=np.asarray(proposal.get('velocity'),float)
            if desired.shape!=(2,) or not np.isfinite(desired).all():desired=np.zeros(2);reason='invalid_velocity'
        if reason:desired=np.zeros(2)
        reverse=self.motion['max_reverse_mps'] if self.motion['allow_reverse'] else 0.
        desired=np.clip(desired,[-reverse,-self.motion['max_angular_rps']],
            [self.motion['max_forward_mps'],self.motion['max_angular_rps']])
        if not reason and turning_residual(desired,self.motion)<-1e-7:
            reason='turning_radius_violation'
        if reason:
            self.last_target=np.zeros(2)
            return dict(result,reason=reason,state='stop_request')
        try:
            if observation_error is not None:raise observation_error
            from navigation.planning.inputs import validate_grid
            check_map_first = self.commissioning is not None or 'follow_last_evidence_binding' in request
            if check_map_first:
                scene.verify()
            else:
                contact_grid=scene.verify_navigation(now=now,asset=self.asset,check_asset=True)
            validate_grid(scene.geometry)
            if self.commissioning is not None:
                from navigation.control.commissioning import map_status
                reason=map_status(scene,self.asset,now)
                if reason:
                    self.last_target=np.zeros(2)
                    return dict(result,reason=reason,state='stop_request')
            if 'follow_last_evidence_binding' in request:
                if (association_status(scene,self.asset,self.planning,now=now) or
                        request.get('map_snapshot_id')!=self.asset.manifest['snapshot_id'] or
                        request['frame_id']!=self.asset.snapshot.metadata['frame_id']):
                    self.last_target=np.zeros(2)
                    return dict(result,reason='follow_last_position_map_invalid',state='stop_request')
            if check_map_first:
                contact_grid=navigation_geometry(scene,now=now,asset=self.asset,check_asset=True)
            evidence=prepare_footprint_evidence(scene,self.asset)
            body=goal_geometry(self.geometry,request)
            padding=None
            if body is not self.geometry:
                if association_status(scene,self.asset,self.planning,now=now):
                    raise ValueError('parking_map_unavailable')
                goal=local_goal(request,scene,self.geometry,self.asset,self.planning)
                padding=parking_margin_grid(contact_grid,self.geometry,body,request,goal,scene.geometry)
        except (ValueError,KeyError,TypeError) as error:
            self.last_target=np.zeros(2)
            reason=str(error)
            if reason!='navigation_prior_future_or_stale':reason='scene_binding_invalid'
            return dict(result,reason=reason,state='stop_request')
        if getattr(self.asset,'ramp_polygons',()):
            try:
                # Recheck the actual wire target against the newest pose. The
                # authorization cannot outlive this feedback's freshness window.
                cruise=self.settings['ramp_speed_mps']
                distance,cap,_=ramp_limit(self.asset,scene,self.geometry,feedback['pose'],self.motion,
                    self.planning,now,self.settings['feedback_max_age_s'],cruise)
                result['ramp_speed']=dict(footprint_clearance_m=distance,command_limit_mps=cap,
                    observed_linear_mps=float(velocity[0]),association_valid_until_s=
                    scene.record['prior']['measurement_stamp_s']+self.planning['max_association_age_s'])
                if abs(desired[0])>cap+1e-9:
                    raise ValueError('ramp_command_speed_exceeded')
            except (ValueError,KeyError,TypeError) as error:
                self.last_target=np.zeros(2)
                return dict(result,state='stop_request',reason=str(error))
        # Account for feedback age before predicting the selected target.
        # A shadow recommendation was never sent to an actuator; propagate
        # feedback age using observed velocity instead of an imagined command.
        if pending is None:
            pending=velocity if self.shadow else self.last_target
        people=self._people(scene);requested=desired.copy();attempts=[]
        grid,grid_binding,dynamic=people.navigation_grid(scene)
        result['dynamic_geometry']=dict(dynamic)
        # Never erase current contact by moving a person into a predicted future.
        result['navigation_geometry']=scene.geometry.metadata.get('navigation_fusion')
        contact=FootprintView(contact_grid,scene.geometry,evidence,observed_objects(scene.geometry) if evidence else ())
        current=footprint_status(contact_grid,body,feedback['pose'],self.margin,polygon_check=contact.check)
        if current=='free' and padding is not None:
            current=footprint_status(padding,self.geometry,feedback['pose'],self.margin)
        if current!='free':
            self.last_target=np.zeros(2)
            return dict(result,state='stop_request',reason='motion_sweep_'+current)
        age=now-feedback['stamp_s']
        braking_motion=self.braking_motion
        acceleration_limits=None
        if self.commissioning is not None:
            acceleration_limits=np.maximum(self.commissioning.rates,self.reference_rates)
        try:
            reference=predicted_trajectory(feedback,desired,self.reference_motion,self.settings,pending=pending,
                        observation_age_s=age,acceleration_limits=acceleration_limits,braking_motion=braking_motion)
            paths=[('reference_rates',reference)]
            if self.reference_motion is not self.motion and self.commissioning is None:
                nominal=predicted_trajectory(feedback,desired,self.motion,self.settings,pending=pending,
                            observation_age_s=age,braking_motion=braking_motion)
                # Slower linear acceleration and faster turning trace different arcs.
                if not np.array_equal(reference,nominal):paths.append(('directional_rates',nominal))
            if self.braking_response_s and any(np.any(value) for value in (velocity,pending,desired)):
                response=predicted_trajectory(feedback,desired,self.motion,self.settings,pending=pending,
                    observation_age_s=age,braking_motion=braking_motion,response_s=self.braking_response_s)
                if not any(np.array_equal(points,response) for _,points in paths):paths.append(('braking_response',response))
        except ValueError as error:
            self.last_target=np.zeros(2)
            return dict(result,state='stop_request',reason=str(error))
        prediction_start=feedback['stamp_s']
        budget=CertificationBudget(began+dt,self.settings['max_sweep_samples'])
        prediction_view=FootprintView(grid,scene.geometry,evidence,dynamic.get('fallback_circles', ()))
        try:
            keepout=local_segments(request,scene,self.asset,self.geometry,self.planning,now=now)
            if keepout or padding is not None:
                result['map_keepout_valid_until_s']=(r['prior']['measurement_stamp_s']+
                    self.planning['max_association_age_s'])
        except (ValueError,KeyError,TypeError) as error:
            self.last_target=np.zeros(2)
            return dict(result,state='stop_request',reason=str(error))
        for prediction_model,points in paths:
            display_points=points.copy()
            display_points[:,1:]=self.geometry.to_base(points[:,1:])
            result['motion_sweep']=dict(points=display_points.tolist(),frame_id=r['frame_id'],prediction_start_s=float(prediction_start),
                feedback_stamp_s=feedback['stamp_s'],scope='hypothetical_not_executed',prediction_model=prediction_model)
            try:
                uncertainty=motion_uncertainty_margin(feedback,self.geometry,float(points[-1,0]))
                result['motion_uncertainty_margin_m']=uncertainty
                dense,error=interpolate_se2(points[:,1:],scene.geometry.metadata['resolution'],self.settings['max_sweep_samples'])
            except (ValueError, KeyError, TypeError) as error:
                self.last_target=np.zeros(2)
                return dict(result,state='stop_request',reason=str(error))
            if sweep_hits_segments(keepout,self.geometry,dense,self.margin+error+uncertainty):
                self.last_target=np.zeros(2)
                return dict(result,state='stop_request',reason='motion_sweep_map_keepout_segment')
            if request.get('search_bounds') is not None:
                from navigation.search import bounds_status
                try:
                    reason=bounds_status(request,scene,self.asset,self.planning,dense,
                                         margin=error+uncertainty,geometry=self.geometry)
                except (ValueError,KeyError,TypeError):reason='follow_search_bounds_invalid'
                if reason:
                    self.last_target=np.zeros(2)
                    return dict(result,reason=reason,state='stop_request')
            check=self.sweep.check(grid,body,dense,self.margin+error+uncertainty,self.settings['max_sweep_samples'],
                binding=grid_binding,budget=budget,polygon_check=prediction_view.check)
            if check['status']=='free' and padding is not None:
                check=swept_check(padding,self.geometry,dense,self.margin+error+uncertainty,
                                  self.settings['max_sweep_samples'],prefix=False,budget=budget)
            reason='motion_sweep_'+check['status'] if check['status']!='free' else None
            # A delegated track still covers the extended sweep until the model stops.
            # Otherwise the configured hard horizon starts at this check's now.
            people_horizon=(float(points[-1,0]) if braking_motion is not None else
                            age+people.config['hard_horizon_s'])
            prediction=None if reason else people.check(points,self.geometry,self.margin+uncertainty,
                start_time=prediction_start,hard_until=people_horizon)
            if prediction is not None and not prediction['valid']:reason=prediction['reason']
            if not reason and retained is not None and retained.records:
                memory_check=retained.check(points,self.geometry,self.margin+uncertainty)
                prediction['retained_people']=memory_check
                if not memory_check['valid']:reason=memory_check['reason']
            if not budget.check():reason='motion_'+budget.reason
            if reason:break
        result['certification']=budget.summary()
        attempts.append(dict(scale=1.,reason=reason,minimum_clearance_m=None if prediction is None else prediction.get('minimum_clearance_m')))
        result.update(check=check,people_check=prediction,velocity_filter=dict(requested_velocity=requested.tolist(),
            selected_scale=1. if reason is None else None,attempts=attempts))
        if reason is None:
            self.last_target=desired.copy()
            return dict(result,state='allowed',reason=None,velocity=desired.tolist(),trajectory_binding=proposal['trajectory_binding'])
        self.last_target=np.zeros(2)
        return dict(result,reason=reason,state='stop_request')
