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
from perception.environment.footprint_evidence import prepare_footprint_evidence
from perception.environment.navigation import navigation_geometry
from perception.environment.person_objects import observed_objects
from navigation.kinematics import (advance,bound_target,minimum_turning_radius,motion_rates,velocity_step,
    turning_residual,ramp_path,stopping_time,stopping_travel,velocity_window)
from navigation.planning.continuity import check_reference,local_goal,context_binding
from navigation.planning.collision import SweepChecker,CertificationBudget
from navigation.planning.curvature import motion_valid,reconnect_paths
from navigation.planning.footprint import footprint_status,swept_check,wrap
from navigation.planning.inputs import navigation_grid,scene_status,request_status,validate_grid
from navigation.planning.map_keepout import local_segments,sweep_hits_segments
from navigation.planning.mapped_footprint import FootprintView
from navigation.planning.motion import interpolate_se2,motion_uncertainty_margin
from navigation.planning.near_people import NearPeopleMemory
from navigation.planning.people import PeopleModel,social_groups
from navigation.planning.rollout import (distinct_reference_indices,project_action,reference_actions,
    segments,project_progress,shared_suffix,warm_progress_projection)
from navigation.planning.planner import se2,transform_poses
from .config import load_control_section
from .people_trajectory import Pace, PeopleTrajectories, short_social_cost
from .speed_zones import ramp_limit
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


def _record_sweep(statistics, check):
    statistics['cpu_fallbacks'] += int(check.get('adaptive_fallback', False))
    for key in ('reused_segments', 'gpu_refinement_batches', 'gpu_refinement_enclosures'):
        statistics[key] += check.get(key, 0)


def _steering_continuity_cost(choices, previous, curvature, dt, settings):
    """Cost of interrupting the part of a turn still requested by this reference."""
    previous_speed, previous_yaw_rate = previous
    direction = np.sign(previous_yaw_rate)
    speed = np.where(choices[:, 0] * previous_speed > 0., choices[:, 0], 0.)
    requested_turn = np.clip(direction * curvature * speed, 0., abs(previous_yaw_rate))
    continued_turn = np.maximum(direction * choices[:, 1], 0.)
    missing_turn = np.maximum(requested_turn - continued_turn, 0.)
    # Limit the preference to one tick of previous heading change. Braking
    # has zero linear speed, so a stop or yield receives no extra cost.
    missed_angle = np.minimum(settings['prediction_s'] * missing_turn, dt * abs(previous_yaw_rate))
    return settings['heading_weight'] * missed_angle


def _restart_distance(exit_speed, cruise_speed, acceleration, duration):
    """Progress lost while ramping from the rollout's exit speed back to cruise."""
    deficit = np.maximum(0., cruise_speed - exit_speed)
    ramp = np.minimum(duration, deficit / acceleration)
    return ramp * (deficit - .5 * acceleration * ramp)


def _action_length(path, action):
    if abs(action) == 2:
        return float(np.sum(abs(wrap(np.diff(path[:, 2])))))
    return float(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1).sum())


def _turn_entry(arc, curvature, progress, speed, initial_yaw, motion, horizon, dt, yaw_tolerance):
    """Find the first finite bend and a speed that leaves room to build yaw rate."""
    start = np.searchsorted(arc[1:], progress, side='right')
    if speed <= 0. or start == len(curvature):
        return None
    upcoming = curvature[start:]
    directions = np.where(abs(upcoming) >= 1e-7, np.sign(upcoming), 0.)
    edges = np.r_[start, start + np.flatnonzero(np.diff(directions)) + 1, len(curvature)]
    # A short arc with negligible total heading change needs no buildup to
    # its steady angular speed. Ordinary path tracking still scores it.
    for first, end in zip(edges[:-1], edges[1:]):
        direction = directions[first - start]
        if not direction:
            continue
        lengths = np.diff(arc[first:end + 1])
        lengths[0] -= max(0., progress - arc[first])
        if abs(np.dot(curvature[first:end], lengths)) > yaw_tolerance:
            break
    else:
        return None
    entry = max(0., arc[first] - progress)
    span = arc[end] - max(progress, arc[first])
    # Short bends can end before reaching their steady angular velocity.
    # For long bends use the near part to assess the entry transition.
    depth = min(span, speed * horizon) / 2.
    curve_end = min(arc[end], max(progress, arc[first]) + 2. * depth)
    lengths = np.maximum(0., np.minimum(arc[first + 1:end + 1], curve_end) -
                         np.maximum(arc[first:end], progress))
    turn = np.dot(curvature[first:end], lengths) / lengths.sum()
    _, _, _, _, angular_accel, angular_brake = motion_rates(motion)
    oriented_yaw = direction * initial_yaw
    reversal_time = max(0., -oriented_yaw) / angular_brake
    build_time = (abs(turn) * speed - max(0., oriented_yaw)) / angular_accel
    if build_time <= 0. or speed * (dt + reversal_time + build_time) <= entry + depth:
        return None
    # Positive root of v * (delay + (|k|*v - aligned_yaw)/a) = entry + depth.
    quadratic = abs(turn) / angular_accel
    linear = dt + reversal_time - max(0., oriented_yaw) / angular_accel
    distance = entry + depth
    cap = (-linear + np.sqrt(linear * linear + 4. * quadratic * distance)) / (2. * quadratic)
    return turn, float(cap), entry, span, reversal_time + build_time


def _turn_entry_cost(start, initial, choices, motion, path, prepared, curvature,
                     progress, transition, cruise_speed, minimum_speed, gear, settings):
    """Price continued tracking through the bend after the command prediction."""
    _, cap, entry, span, build_time = transition
    origins, deltas, lengths, arc = prepared
    horizon = settings['prediction_s']
    count = max(2, int(np.ceil(horizon / settings['sample_s'])))
    step = horizon / count
    # Observe the buildup for at least one additional prediction horizon.
    # Limit the preview to the time needed for the finite remaining bend.
    speed = max(abs(initial[0]), np.max(abs(choices[:, 0])), cruise_speed)
    preview = np.clip(min(build_time, (entry + span) / speed), horizon, 2. * horizon)
    steps = min(2 * count, int(np.ceil(preview / step)))
    # Keep projection on the part of this action reachable during the preview.
    first = max(0, np.searchsorted(arc, progress - settings['lookahead_m'], side='right') - 1)
    last = min(len(lengths), np.searchsorted(arc, progress + speed * (count + steps) * step + settings['lookahead_m']))
    local_segments = (origins[first:last], deltas[first:last], lengths[first:last], arc[first:last + 1])
    yaw = np.unwrap(path[:, 2])
    pose = np.broadcast_to(start, (len(choices), 3)).copy()
    rates = np.broadcast_to(initial, choices.shape)
    target = choices
    curve_end = progress + entry + span
    turn_speed = min(cruise_speed, max(minimum_speed, cap))
    costs = np.zeros(len(choices))
    for i in range(count + steps):
        if i >= count:
            # Compare a brake and a moving command over the same time. Both
            # resume tracking this action after the initial command horizon.
            index = np.minimum(np.searchsorted(arc[1:], distance, side='right'), len(curvature) - 1)
            error = wrap(np.interp(distance, arc, yaw) - pose[:, 2])
            desired_yaw = curvature[index] * abs(rates[:, 0]) + error / horizon
            speed = np.where(distance < curve_end, turn_speed, cruise_speed)
            target = bound_target(np.c_[gear * speed, np.where(distance < arc[-1], desired_yaw, 0.)], motion)
        after = velocity_step(rates, target, motion, step)
        average = (rates + after) / 2.
        pose = advance(pose, average, step)
        rates = after
        if i < count - 1:
            continue
        distance, offset, _ = project_progress(pose[:, :2], path, local_segments)
        if i == count - 1:
            preview_start = distance.copy()
        if i >= count:
            ref_yaw = np.interp(distance, arc, yaw)
            costs += settings['path_weight'] * offset + settings['heading_weight'] * abs(wrap(pose[:, 2] - ref_yaw))
    return costs / steps - settings['progress_weight'] * (distance - preview_start)


def _terminal_rollout(start, velocity, targets, motion, duration, sample, response=0.):
    """Predict command motion and the pose reached after a full stop."""
    count=max(2,int(np.ceil(duration/sample)))
    steps=np.full(count,duration/count)
    if response:
        response_count=int(np.ceil(response/sample))
        steps=np.r_[steps,np.full(response_count,response/response_count)]
    poses=np.empty((len(steps)+1,len(targets),3));poses[0]=start
    rates=np.empty((len(steps)+1,*targets.shape));rates[0]=velocity
    travel=np.zeros(len(targets))
    for i,step in enumerate(steps):
        rates[i+1]=velocity_step(rates[i],targets,motion,step)
        average=(rates[i]+rates[i+1])/2
        poses[i+1]=advance(poses[i],average,step)
        travel+=abs(average[:,0])*step
    brake=stopping_time(rates[-1],motion)
    stop_poses=advance(poses[-1],rates[-1],brake/2)
    return stop_poses,travel+abs(rates[-1,:,0])*brake/2,poses,rates,np.r_[0.,np.cumsum(steps)]


def _angular_stop_limit(error, tolerance, motion, response):
    """Limit a yaw target by the remaining angle and braking response."""
    remaining = max(0., abs(error) - tolerance)
    if not remaining:
        return 0.
    floor = motion.get('minimum_command_speeds', {}).get('angular_rps', 0.)
    deceleration = motion_rates(motion)[-1]
    # response * w + w**2 / (2 * deceleration) <= remaining
    lag = response * deceleration
    braking_limit = np.sqrt(lag**2 + 2 * deceleration * remaining) - lag
    return min(motion['max_angular_rps'], max(floor, braking_limit))


def _rotation_targets(error, tolerance, velocity, motion, horizon, response, *, stopped_angular=None):
    """Sample effective actuator targets that can brake inside the remaining turn."""
    direction = np.sign(error)
    floor = motion.get('minimum_command_speeds', {}).get('angular_rps', 0.)
    acceleration = motion_rates(motion)[-2]
    limit = _angular_stop_limit(error, tolerance, motion, response)
    directed = direction * velocity[1]
    if limit == 0. or not floor:
        return limit, []
    if directed < -(stopped_angular or 0.):
        return limit, [np.array([0., direction * floor])]
    # The already supported startup target is the base of the command window;
    # the rollout still accelerates from the observed rate.
    target = min(limit, max(directed, floor) + acceleration * horizon)
    # Once the vehicle is rotating in the intended direction, also try the
    # braking-limited setpoint. The rollout still starts at the signed rate.
    established_turn=stopped_angular is not None and directed>stopped_angular
    rates = dict.fromkeys((floor, min(target, max(directed, floor)), target,
                           limit if established_turn else target))
    return limit, [np.array([0., direction * rate]) for rate in rates]


def _lidar_person_distance(pose, person, lidar_offset):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    sensor = pose[:2] + np.array([[c, -s], [s, c]]) @ lidar_offset
    return np.linalg.norm(person - sensor)


def _visibility_brake_is_better(turn, ordinary, start, initial, pending, motion, settings, response,
                                dt, person, lidar_offset, reference_yaw, max_yaw):
    """Compare the same response, command duration and complete stop for each target."""
    sample = settings['sample_s']
    waiting, rate = ramp_path(start, initial, pending, motion, response, sample)
    extra_distance = .5 * motion_rates(motion)[1] * dt**2

    def stopped(target, duration):
        ramped, after = ramp_path(waiting[-1], rate, target, motion, duration, sample)
        brake, _ = ramp_path(ramped[-1], after, [0., 0.], motion, float(stopping_time(after, motion)), sample)
        path = np.vstack((ramped, brake[1:]))
        distance = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1).sum()
        return path[-1], distance

    for duration in (dt, settings['prediction_s']):
        proposed, distance = stopped(turn, duration)
        baseline, baseline_distance = stopped(ordinary, duration)
        if (distance > baseline_distance + extra_distance + 1e-8 or
                _lidar_person_distance(proposed, person, lidar_offset) <=
                _lidar_person_distance(baseline, person, lidar_offset) + 1e-5):
            return False
        if abs(wrap(proposed[2] - reference_yaw)) > max_yaw:
            return False
    return True


def _rotation_continuation_cost(choices, error, tolerance, initial, motion, settings, stopped_angular):
    """Credit angular progress beyond the first rollout, up to the stopping region."""
    direction = np.sign(error)
    directed = direction * initial[1]
    targets = direction * choices[:, 1]
    accelerating = (choices[:, 0] == 0.) & (targets > max(0., directed)) & (directed >= -stopped_angular)
    *_, acceleration, deceleration = motion_rates(motion)
    horizon = settings['prediction_s']
    reversal_time = max(0., -directed) / deceleration
    aligned_rate = max(0., directed)

    def advance_angle(duration, rates):
        forward = max(0., duration - reversal_time)
        deficit = np.maximum(0., rates - aligned_rate)
        ramp = np.minimum(forward, deficit / acceleration)
        return rates * forward - ramp * (deficit - .5 * acceleration * ramp)

    first = advance_angle(horizon, targets)
    remaining = np.maximum(0., abs(error) - tolerance - first)
    gain = np.minimum(remaining, advance_angle(2 * horizon, targets) - first)
    floor = motion.get('minimum_command_speeds', {}).get('angular_rps', 0.)
    ordinary_target = max(floor, aligned_rate) + acceleration * horizon
    if targets.max() > ordinary_target + 1e-9:
        # Credit only the additional progress beyond the ordinary setpoint.
        # The longer comparison does not extend the certified rollout.
        duration = horizon + reversal_time + (targets.max() - aligned_rate) / acceleration
        ordinary = advance_angle(duration, np.minimum(targets, ordinary_target))
        extra_gain = np.maximum(0., advance_angle(duration, targets) - ordinary)
        gain += np.minimum(remaining - gain, extra_gain)
    return -settings['heading_weight'] * np.where(accelerating, gain, 0.)


class DwaController:
    def __init__(self,planning,motion,geometry,*,asset=None,settings=None,device_batch=None):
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
        sources=[Path(__file__),Path(__file__).with_name('speed_zones.py'),
            Path(__file__).with_name('people_trajectory.py'),
            Path(__file__).parents[1]/'kinematics.py',Path(__file__).parents[1]/'safety/guard.py',
            Path(__file__).parents[1]/'planning/map_keepout.py',
            Path(__file__).parents[1]/'planning/collision.py',Path(__file__).parents[1]/'planning/footprint.py',
            Path(__file__).parents[1]/'planning/mapped_footprint.py',
            Path(__file__).parents[2]/'perception/environment/footprint_evidence.py',
            Path(__file__).parents[1]/'planning/curvature.py',Path(__file__).parents[1]/'planning/rollout.py',
            Path(__file__).parents[1]/'planning/people.py',
            Path(__file__).parents[1]/'planning/near_people.py',
            Path(__file__).parents[1]/'planning/rolling.py']
        if self.sweep.backend=='cuda':sources.append(Path(self.sweep.library))
        if device_batch is not None:
            sources.append(Path(__file__).with_name('device.py'))
            if device_batch.ranking_enabled:sources.append(Path(device_batch.library))
        self.backend_binding={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
        self.configuration_binding=fingerprint([self.planning,self.motion,self.settings,self.goal_settings,self.safety_settings,
            geometry.footprint.tolist(),geometry.base_from_lidar.tolist(),self.backend_binding,
            [np.asarray(p).tolist() for p in getattr(asset,'ramp_polygons',())]])
        self._near_people=NearPeopleMemory(geometry,motion,self.planning['people'])
        self.sweep.warmup();warm_progress_projection();self.clear()

    def clear(self,*,keep_progress=False):
        self.previous=None;self.result=None;self._scene=None;self._scene_binding=None;self._people=None
        if not keep_progress:
            self._path_key=None;self._route=None;self._route_pose=None;self._progress=0.;self._section=0
            self._section_prefix=0.
        self._linear_brake_key=None
        self._terminal_yaw=False
        self._cusp_yaw=False
        self._cusp_stalled=False
        self._people_plan=None
        # A historical heading for one yielding action. Each new candidate
        # still needs a fresh track, valid reference and both motion checks.
        self._lidar_view_hold=None

    def _adopt_route(self,reference):
        result=reference['result'];path,direction,cuts=reference_actions(result['path'])
        if not len(direction):raise ValueError('empty_reference')
        if np.any(abs(direction)==2) and not self.motion.get('allow_in_place_rotation',False):
            raise ValueError('reference_requires_rotation')
        if not self.motion['allow_reverse'] and np.any(direction==-1):raise ValueError('reference_requires_reverse')
        context=reference['context_binding'];continuity=result.get('reference_continuity') or {}
        source=result['result_binding'];origin=continuity.get('origin_result',source)
        section=0;progress=0.;prefix=0.;adoption='new_route'
        if self._route is not None:
            old_context,old_source,old_origin,old_as_of,old,old_directions,old_cuts=self._route
            splice=result.get('rolling_splice') or {}
            if context==old_context and old_as_of<=reference['as_of'] and splice.get('source_result')==old_source:
                raw_start=splice['source_path_start_index']
                raw_end=raw_start+splice['shared_pose_count']
                first,last=np.searchsorted(self._route_indices,[raw_start,raw_end])
                count=last-first
                lo,hi=old_cuts[self._section:self._section+2]
                anchor=max(lo,first)
                if (count<2 or count>len(path) or anchor>=min(hi,last-1) or
                        not np.array_equal(old[first:last],path[:count])):
                    raise ValueError('reference_join_unfinished_action')
                new_anchor=anchor-first
                section=int(np.searchsorted(cuts,new_anchor,side='right')-1)
                new_lo=cuts[section]
                action=old_directions[lo]
                if direction[new_anchor]!=action or (abs(action)==2 and (anchor!=lo or new_anchor!=new_lo)):
                    raise ValueError('reference_join_unfinished_action')
                removed=_action_length(old[lo:anchor+1],action)-_action_length(path[new_lo:new_anchor+1],action)
                progress=max(0.,self._progress-removed)
                if self._progress>_action_length(old[lo:min(hi,last-1)+1],action)+1e-6:
                    raise ValueError('reference_join_unfinished_action')
                prefix=max(0.,self._section_prefix+removed)
                adoption='retained_route'
            elif (context==old_context and old_as_of<=reference['as_of'] and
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
                    old_arc=_action_length(old[lo:anchor+1],action)
                    new_arc=_action_length(path[start:anchor-old_start+new_start+1],action)
                    progress=max(0.,self._progress-old_arc+new_arc)
                    # Keep the original action's progress threshold when a
                    # refresh removes the translation already traversed.
                    prefix=max(0.,self._section_prefix+old_arc-new_arc)
                elif abs(action)==2:progress=self._progress
                adoption='retained_route'
            elif context==old_context and old_as_of<=reference['as_of'] and np.array_equal(old,path):
                section,progress,prefix=self._section,self._progress,self._section_prefix
                adoption='retained_route'
            elif context!=old_context:
                self.previous=None
                self._terminal_yaw=False
        self._section=section;self._progress=progress;self._section_prefix=prefix
        if adoption=='new_route':self._cusp_yaw=False
        self._route=(context,source,origin,reference['as_of'],path,direction,cuts)
        self._route_indices=distinct_reference_indices(result['path'])
        self._path_key=(context,source)
        return adoption

    def _reference_join(self,start,initial,raw_velocity,path,action,projection,certify,check_pose,*,terminal=False,
                        rotation_rejoin=False):
        i,fraction,_,target=projection
        tolerance=self.goal_settings['goal_position_tolerance_m']
        distance=np.linalg.norm(start[:2]-target[:2]);angle=abs(wrap(start[2]-target[2]))
        rotation_distance=.25 if rotation_rejoin else tolerance
        rotation_angle=.4 if rotation_rejoin else self.goal_settings['goal_yaw_tolerance_rad']
        if abs(action)==2 and distance<=rotation_distance and angle<=rotation_angle:
            if distance<1e-6:return path,action,'on_reference'
            shifted=path.copy();shifted[:,:2]=start[:2]
            remaining=np.vstack([start,shifted[i+1:]])
            state=certify(remaining)
            if state=='free':return shifted,action,'recertified_rotation'
            raise ValueError('reference_join_rotation_'+state)
        if rotation_rejoin and abs(action)==2:
            raise ValueError('reference_join_rotation_outside_local_range')
        if abs(action)==1 and distance<1e-6 and angle<1e-6:return path,action,'on_reference'
        start_state=check_pose(start)
        if start_state!='free':raise ValueError('reference_join_'+start_state)
        endpoint_states={}

        def endpoint_state(endpoint):
            key=tuple(endpoint)
            if key not in endpoint_states:endpoint_states[key]=check_pose(endpoint)
            return endpoint_states[key]

        failure='no_short_connection'
        projection_limit=tolerance if terminal else .25
        if abs(action)==1 and distance<=projection_limit and angle<=.4:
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
            if terminal and len(choices)>1:
                # Use the same bounded endpoints and prefer one that can be
                # reached without packing both heading corrections into a short chord.
                endpoints=np.array([endpoint for endpoint,_,_ in choices])
                chord=endpoints[:,:2]-start[:2]
                bearing=np.arctan2(chord[:,1],chord[:,0])+(np.pi if action<0 else 0.)
                turn=np.maximum(abs(wrap(bearing-start[2])),abs(wrap(endpoints[:,2]-bearing)))
                order=np.argsort(turn/np.maximum(np.linalg.norm(chord,axis=1),1e-9),kind='stable')
                choices=[choices[j] for j in order]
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

    def observe_people(self,scene,*,now,clock_domain):
        reason=scene_status(scene,now,clock_domain,self.planning)
        if reason:raise ValueError(reason)
        scene.verify();validate_grid(scene.geometry)
        model=self._model(scene)
        if model.status=='invalid' or model.status=='missing' and model.config['required']:raise ValueError(model.reason)
        return model,self._near_people.observe(scene,model,now=now)

    def _coarse_free_poses(self,poses,grid,footprint=None):
        """Screen one or more courses; free probes still need a full sweep."""
        x,y,yaw=np.moveaxis(poses,-1,0)
        c,s=np.cos(yaw[...,None]),np.sin(yaw[...,None])
        fp=self.geometry.footprint if footprint is None else footprint
        origin_x,origin_y=grid.metadata['origin_xy']
        resolution=grid.metadata['resolution']
        col=np.floor((x[...,None]+c*fp[:,0]-s*fp[:,1]-origin_x)/resolution).astype(int)
        row=np.floor((y[...,None]+s*fp[:,0]+c*fp[:,1]-origin_y)/resolution).astype(int)
        cells=grid.layers['occupancy']
        rows,cols=cells.shape
        in_grid=(col>=0)&(col<cols)&(row>=0)&(row<rows)
        free=np.zeros_like(in_grid)
        free[in_grid]=cells[row[in_grid],col[in_grid]]==0
        return free.all(axis=-1)

    def risk_times(self, duration=None):
        horizon=self.settings['people_risk_horizon_s']
        sample=self.settings['people_risk_sample_s']
        intervals=round(horizon/sample)
        if duration is not None:
            horizon=min(horizon,max(self.settings['prediction_s'],duration))
            intervals=min(intervals,int(np.ceil(horizon/sample-1e-9)))
        return np.linspace(0.,horizon,intervals+1)

    def _terminal_approach_targets(self,start,initial,choices,goal,gear,distance):
        """Pair existing linear targets with a heading correction reachable by the prediction."""
        pos_tol=self.goal_settings['goal_position_tolerance_m']
        yaw_tol=self.goal_settings['goal_yaw_tolerance_rad']
        error=wrap(goal[2]-start[2])
        moving=choices[gear*choices[:,0]>0.,0]
        if not len(moving) or abs(error)<=yaw_tol:return np.empty((0,2))
        horizon=self.settings['prediction_s']
        values=np.unique([moving.min(),moving.max()])
        time_left=np.clip((distance-pos_tol)/abs(values),horizon,max(horizon,self.settings['goal_approach_time_s']))
        floor=self.motion.get('minimum_command_speeds',{}).get('angular_rps',0.)
        angular=np.sign(error)*np.maximum(floor,(abs(error)-yaw_tol/2)/time_left)
        targets=bound_target(np.c_[values,angular],self.motion)
        steps=max(2,int(np.ceil(horizon/self.settings['sample_s'])))
        reached=np.broadcast_to(initial,targets.shape)
        for _ in range(steps):
            reached=velocity_step(reached,targets,self.motion,horizon/steps)
        angles=np.minimum(abs(targets[:,1]),np.sign(error)*reached[:,1])
        return np.c_[values,np.sign(error)*angles][angles>max(1e-9,floor-1e-9)]

    def _terminal_braking(self,start,initial,raw,goal,dt,braking_lookahead,stop_travel):
        """Keep a heading correction only if it preserves the positional stop."""
        error=wrap(goal[2]-start[2])
        yaw_tol=self.goal_settings['goal_yaw_tolerance_rad']
        if abs(error)<=yaw_tol:return np.zeros((1,2)),{},np.zeros(1)
        minimum=self.motion.get('minimum_command_speeds',{}).get('angular_rps',0.)
        limit=_angular_stop_limit(error,yaw_tol,self.motion,braking_lookahead)
        _,_,_,_,angular_up,angular_down=motion_rates(self.motion)
        # Include reachable targets as well as the minimum the actuator accepts.
        directed=initial[1]*np.sign(error)
        reachable=directed+dt*(angular_down if directed<0 else angular_up)
        angles=np.unique([0.,minimum,np.clip(reachable,minimum,limit),limit])
        choices=np.c_[np.zeros(len(angles)),np.sign(error)*angles]
        duration=self.settings['prediction_s']
        response=self.safety_settings.get('braking_response_s',0.)
        step=self.settings['sample_s']
        args=(choices,self.motion,duration,step,response)
        ends,travel,poses,rates,times=_terminal_rollout(start,initial,*args)
        raw_ends,raw_travel,_,raw_rates,_=_terminal_rollout(start,raw,*args)
        steering_error=abs(wrap(ends[:,2]-goal[2]))
        # A different angular target can slow translation's coupled ramp.
        # Use the same response-inclusive braking envelope as the position
        # trigger for each measured velocity. All targets still brake v to zero.
        stop_envelope=abs(stop_travel[:,0])
        allowed=(travel<=stop_envelope[0]+1e-9)&(raw_travel<=stop_envelope[1]+1e-9)
        for history in (rates,raw_rates):
            # Steering during a stop cannot consume the longitudinal deceleration.
            linear=abs(history[:,:,0])
            allowed &= np.all(linear<=linear[:,:1]+1e-9,axis=0)
        for stopped_poses in (ends,raw_ends):
            position_error=np.linalg.norm(stopped_poses[:,:2]-goal[:2],axis=1)
            allowed &= position_error<=max(self.goal_settings['goal_position_tolerance_m'],position_error[0])+1e-9
        allowed &= steering_error<steering_error[0]-1e-9
        accepted=np.r_[0,np.flatnonzero(allowed)]
        extended={}
        for index,j in enumerate(accepted[1:],1):
            points=np.c_[times,poses[:,j]]
            brake=float(stopping_time(rates[-1,j],self.motion))
            if brake:
                braking,_=ramp_path(poses[-1,j],rates[-1,j],[0.,0.],self.motion,brake,step,timed=True)
                braking[:,0]+=times[-1]
                points=np.vstack([points,braking[1:]])
            extended[index]=points
        return choices[accepted],extended,steering_error[accepted]

    def command(self,request,scene,feedback,reference,*,now,clock_domain,dt=.1,pending=None):
        began=time.perf_counter();self.result=None;budget=None;join_budget_failed=False
        results=[]
        certification=dict(cpu_fallbacks=0,reused_segments=0,gpu_refinement_batches=0,gpu_refinement_enclosures=0)
        out=dict(status='unavailable',reason=None,velocity=[0.,0.],control_mode='dwa',executable=False,
            request_binding=fingerprint(request),scene_binding=scene.record['input_fingerprint'])
        try:
            if not 0<dt<=.2:raise ValueError('invalid_control_period')
            model,near_people=self.observe_people(scene,now=now,clock_domain=clock_domain)
            risk_model=near_people.ranking_model(model)
            if near_people.records:out['near_people']=near_people.summary()
            reason=request_status(request,scene,now,clock_domain)
            if reason:raise ValueError(reason)
            if request.get('goal_behavior','pass_through') not in ('stop','pass_through'):raise ValueError('invalid_goal_behavior')
            if request.get('motion_intent','forward_preferred')!='forward_preferred':raise ValueError('reverse_or_unknown_intent_not_supported')
            if not feedback_valid(feedback,scene,now,clock_domain,self.goal_settings['feedback_max_age_s']):
                raise ValueError('feedback_invalid')
            if reference is None:raise ValueError('waiting_for_background_reference')
            check_reference(reference,request,scene,self.asset,self.settings['reference_max_age_s'])
            out['reference_binding']=reference['binding']
            velocity=np.asarray(feedback['velocity'],float);age=now-feedback['stamp_s']
            raw_velocity=np.asarray(feedback.get('velocity_raw',velocity),float)
            if raw_velocity.shape!=(2,) or not np.isfinite(raw_velocity).all():
                raise ValueError('raw_feedback_invalid')
            # Preserve a signed observation even when the pose estimator
            # published zero under its stationary noise envelope.
            signed_stationary=(velocity[0]==0. and raw_velocity[0]!=0. and bool(feedback.get('stationary_evidence')))
            measured=raw_velocity if signed_stationary or (raw_velocity[0]<velocity[0] and raw_velocity[0]<0.) else velocity
            reverse=self.motion['max_reverse_mps']*self.motion['max_initial_profile_ratio'] if self.motion['allow_reverse'] else self.motion['reverse_tolerance_mps']
            if (measured[0]<-reverse or
                    max(measured[0],velocity[0])>self.motion['max_forward_mps']*self.motion['max_initial_profile_ratio'] or
                    max(abs(measured[1]),abs(velocity[1]))>self.motion['max_angular_rps']*self.motion['max_initial_profile_ratio'] or
                    min(turning_residual(measured,self.motion),turning_residual(velocity,self.motion))<-1e-7):
                raise ValueError('feedback_outside_motion_model')
            contact_grid=navigation_geometry(scene,now=now,asset=self.asset,check_asset=True)
            out['navigation_geometry']=scene.geometry.metadata.get('navigation_fusion')
            evidence=prepare_footprint_evidence(scene,self.asset)
            contact=FootprintView(contact_grid,scene.geometry,evidence,observed_objects(scene.geometry) if evidence else ())
            if footprint_status(contact_grid,self.geometry,feedback['pose'],self.planning['safety_margin_m'],
                                polygon_check=contact.check)!='free':
                raise ValueError('current_footprint_not_free')
            grid,binding,dynamic=model.navigation_grid(scene);groups,_=social_groups(request,scene,model)
            prediction_view=FootprintView(grid,scene.geometry,evidence,dynamic.get('fallback_circles', ()))
            keepout = local_segments(request,scene,self.asset,self.geometry,self.planning,now=now)
            actual_pending=measured if pending is None else np.asarray(pending,float)
            aged,initial=ramp_path(feedback['pose'],measured,actual_pending,self.motion,age,self.settings['sample_s'],timed=True)
            if keepout:
                margin=self.planning['safety_margin_m']+motion_uncertainty_margin(feedback,self.geometry,age)
                if sweep_hits_segments(keepout,self.geometry,aged[:,1:],margin):
                    raise ValueError('motion_sweep_map_keepout_segment')
            start=aged[-1,1:]
            ramp=ramp_limit(self.asset,scene,self.geometry,feedback['pose'],self.motion,self.planning,now,
                age+max(dt,self.safety_settings['feedback_max_age_s'])+self.safety_settings['braking_response_s'],
                self.safety_settings['ramp_speed_mps'])
            if ramp is not None:
                out['ramp_speed']=dict(footprint_clearance_m=ramp[0],command_limit_mps=ramp[1],
                                       observed_linear_mps=float(velocity[0]))

            def ensure_budget():
                nonlocal budget
                if budget is None:
                    certification_start=time.perf_counter()
                    budget=CertificationBudget(min(began+self.settings['max_compute_s'],
                        certification_start+self.settings['certification_budget_s']),self.settings['certification_max_checks'])

            def sweep(poses,margin,*,cpu_only=False):
                search_issue=None
                if request.get('search_bounds') is not None:
                    from navigation.search import bounds_status
                    search_issue=bounds_status(request,scene,self.asset,self.planning,poses,
                        margin=max(0.,margin-self.planning['safety_margin_m']),geometry=self.geometry)
                if search_issue:
                    check=dict(status='outside_search_bounds',reason=search_issue)
                elif sweep_hits_segments(keepout,self.geometry,poses,margin):
                    check=dict(status='occupied')
                elif cpu_only:
                    check=swept_check(grid,self.geometry,poses,margin,self.safety_settings['max_sweep_samples'],
                        prefix=False,budget=budget,polygon_check=prediction_view.check)
                else:
                    check=self.sweep.check(grid,self.geometry,poses,margin,self.safety_settings['max_sweep_samples'],
                        binding=binding,budget=budget,polygon_check=prediction_view.check)
                _record_sweep(certification, check)
                if not budget.check():raise ValueError(budget.reason)
                return check

            changed=(reference['context_binding'],reference['result']['result_binding'])!=self._path_key
            adoption=self._adopt_route(reference) if changed else 'same_reference'
            path,direction,cuts=self._route[-3:]
            if request['mode']=='mapped':
                world=np.asarray(scene.record['localization']['world_from_lidar'])
                map_transform=se2(self.geometry.pose(world))@np.linalg.inv(se2(self.geometry.pose(np.asarray(scene.record['prior']['map_from_local'])@world)))
                path=transform_poses(path,map_transform)
            final_section=reference['result'].get('rolling_final',True)
            adjusted=(reference['result'].get('follow_goal_adjustment') or {}).get('selected_goal') is not None
            terminal=path[-1,:2].copy() if adjusted or not final_section else None
            section,section_progress,section_prefix=self._section,self._progress,self._section_prefix
            lo,hi=cuts[section:section+2];action=direction[lo]
            section_path=path[lo:hi+1]
            if adoption=='new_route' or self._route_pose is None:
                traveled=max(0.,now-reference['as_of'])*self.motion['max_forward_mps']
            else:traveled=np.linalg.norm(start[:2]-self._route_pose)
            self._route_pose=start[:2].copy()
            window=min(self.settings['path_window_m'],.25+traveled)
            projection=project_action(start,section_path,action,
                lower=max(0.,section_progress-.2),upper=section_progress+window)
            pos_tol=self.goal_settings['goal_position_tolerance_m'];yaw_tol=self.goal_settings['goal_yaw_tolerance_rad']
            cusp=path[hi];projected=projection[3]
            action_length=_action_length(section_path,action)
            stop_tolerance=yaw_tol if abs(action)==2 else pos_tol
            reverse_evidence=feedback.get('reverse_motion_evidence') is True
            forward_evidence=feedback.get('forward_motion_evidence') is True
            recent_direction=feedback.get('recent_longitudinal_direction')
            observed_translation=reverse_evidence or forward_evidence
            linear_stopped=max(abs(velocity[0]),abs(raw_velocity[0]),abs(initial[0]))<=self.goal_settings['stopped_linear_mps']
            stopped=(linear_stopped and
                     max(abs(velocity[1]),abs(raw_velocity[1]),abs(initial[1]))<=self.goal_settings['stopped_angular_rps'])
            cusp_distance=np.linalg.norm(start[:2]-cusp[:2])
            at_cusp=(hi<len(direction) and cusp_distance<=pos_tol and
                projection[2]>=max((action_length-section_prefix)/2,action_length-stop_tolerance))
            cusp_turn=wrap(cusp[2]-start[2])
            cusp_linear_ready=linear_stopped and not observed_translation and (pending is None or actual_pending[0]==0.)
            cusp_yaw_ready=abs(cusp_turn)<=yaw_tol and (pending is None or actual_pending[1]==0.)
            continuous_rotation=abs(action)==2 and hi<len(direction) and direction[hi]==action
            settled=(stopped and cusp_linear_ready and
                (bool(feedback.get('stationary_evidence')) or not (np.any(velocity) or np.any(raw_velocity))))
            braking_lookahead=self.safety_settings['braking_response_s']+dt
            stop_travel=stopping_travel([initial,raw_velocity],self.motion,braking_lookahead)
            next_projection=None
            section_handoff=False
            waypoint=reference['result'].get('rolling_prefetched_waypoint_index')
            if hi<len(direction) and not continuous_rotation:
                next_end=cuts[section+2]
                strict_waypoint=waypoint is not None and self._route_indices[lo]<=waypoint<=self._route_indices[next_end]
                next_rotation=abs(direction[hi])==2
                # Keep the original anchor for a terminal rotation or an explicit waypoint.
                strict_anchor=strict_waypoint or (next_rotation and not np.any(np.abs(direction[next_end:])==1))
                handoff_span=pos_tol if strict_anchor else .25  # Same local corridor used to rejoin a translation.
                stop_distance=abs(stop_travel[0,0])
                if (cusp_distance<=handoff_span+stop_distance and
                        projection[2]>=max(action_length/2.,action_length-handoff_span-stop_distance)):
                    ready=settled and (pending is None or actual_pending[1]==0.)
                    handoff_pose=start if ready else advance(start,stop_travel[0],1.)
                    outgoing=path[hi:next_end+1]
                    next_projection=project_action(handoff_pose,outgoing,direction[hi],upper=handoff_span)
                    join_distance=np.linalg.norm(handoff_pose[:2]-next_projection[3][:2])
                    section_handoff=(ready and cusp_distance<=handoff_span and
                        (not strict_anchor or at_cusp and cusp_yaw_ready) and join_distance<=handoff_span)
                    out['section_handoff']=dict(status='checking' if section_handoff else 'preparing',
                        next_section=section+1, next_direction=int(direction[hi]),
                        join_distance_m=float(join_distance))
            needs_cusp_yaw=abs(cusp_turn)>yaw_tol
            enter_alignment=at_cusp and cusp_linear_ready and needs_cusp_yaw
            keep_alignment=self._cusp_yaw and cusp_distance<=1.25*pos_tol and (at_cusp or needs_cusp_yaw)
            align_cusp=(hi<len(direction) and abs(action)==1 and self.motion.get('allow_in_place_rotation',False)
                and (enter_alignment or keep_alignment))
            advanced=section_handoff or (at_cusp and cusp_linear_ready and (
                (cusp_yaw_ready and stopped) or (continuous_rotation and abs(cusp_turn)<=yaw_tol)))
            if advanced:
                section+=1;section_progress=section_prefix=0.
                align_cusp=False
                lo,hi=cuts[section:section+2];action=direction[lo]
                section_path=path[lo:hi+1]
                action_length=_action_length(section_path,action)
                stop_tolerance=yaw_tol if abs(action)==2 else pos_tol
                projection=(next_projection if section_handoff else
                            project_action(start,section_path,action,upper=window))
                projected=projection[3];changed=True
                cusp_turn=wrap(path[hi,2]-start[2])
                at_cusp=(hi<len(direction) and np.linalg.norm(start[:2]-path[hi,:2])<=pos_tol and
                    projection[2]>=max(action_length/2,action_length-stop_tolerance))
            path=section_path;cusp_stop=hi<len(direction)
            linear_brake_key=None if advanced else self._linear_brake_key
            terminal_yaw=self._terminal_yaw
            rotation_continuation=0.
            if abs(action)==2:
                end=hi
                while end<len(direction) and direction[end]==action:
                    end+=1
                rotation_continuation=float(np.sum(np.abs(wrap(np.diff(self._route[-3][hi:end+1,2])))))
            # Brake inside the middle of a genuinely short action. A trimmed
            # action keeps the length it had before the verified prefix was cut.
            cusp_tolerance=min(stop_tolerance,(action_length+section_prefix)/2)
            short_cusp=cusp_stop and cusp_tolerance<stop_tolerance
            join_margin=self.planning['safety_margin_m']+motion_uncertainty_margin(feedback,self.geometry,self.settings['prediction_s'])
            base_projection=projection
            progress_weight=self.settings['progress_weight']
            def certify_join(candidate):
                nonlocal join_budget_failed
                ensure_budget()
                try:
                    dense,padding=interpolate_se2(candidate,grid.metadata['resolution'],self.safety_settings['max_sweep_samples'])
                    # A single interval can use the exact host sweep without waiting for CUDA.
                    cpu_only=self.sweep.backend=='cuda' and len(dense)==2
                    return sweep(dense,join_margin+padding,cpu_only=cpu_only)['status']
                except ValueError as error:
                    join_budget_failed=budget.reason is not None or str(error)=='trajectory_sampling_budget_exceeded'
                    raise

            def join_pose_status(pose):
                return footprint_status(grid,self.geometry,pose,join_margin,polygon_check=prediction_view.check)

            separation=np.linalg.norm(start[:2]-projected[:2]);heading=abs(wrap(start[2]-projected[2]))
            people_key=(reference['context_binding'],section)
            previous_pace=None
            previous_people_target=None
            previous_plan=self._people_plan
            same_plan=(previous_plan is not None and previous_plan[0]==people_key and adoption!='new_route'
                and not advanced and 0.<=now-previous_plan[4]<=2.*dt+1e-9)
            bypassing=(same_plan and abs(action)==1 and heading<np.pi/2 and separation<=previous_plan[2]+pos_tol)
            if same_plan and (pending is None or np.allclose(actual_pending,previous_plan[3],rtol=0.,atol=1e-9)):
                previous_pace=previous_plan[1]
                previous_people_target=previous_plan[3]
            joined='on_reference';drive_action=action;terminal_join=False
            out.update(reference_adoption=adoption,reference_join_distance_m=float(separation),
                reference_join_yaw_error_rad=float(heading))
            if align_cusp:
                pivot=np.vstack([start,[*start[:2],start[2]+cusp_turn]])
                status=certify_join(pivot)
                if status!='free':raise ValueError('reference_join_cusp_rotation_'+status)
                path=pivot;drive_action=2 if cusp_turn>0 else -2;joined='recertified_cusp_rotation'
            terminal_section=(projection is base_projection and final_section and abs(action)==1 and not cusp_stop and
                request.get('goal_behavior')=='stop' and
                np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1).sum()-projection[2]<=2*self.settings['lookahead_m'])
            if terminal_section:
                terminal_distance=np.linalg.norm(start[:2]-path[-1,:2])
                turn=wrap(path[-1,2]-start[2])
                # Keep the selected pivot through centimetre-scale pose drift.
                # Once aligned, release it if position still needs correction.
                keep_pivot=(terminal_yaw and terminal_distance<=1.25*pos_tol and
                    (abs(turn)>yaw_tol/2 or terminal_distance<=pos_tol))
                enter_pivot=(len(request['goal'])==3 and terminal_distance<=pos_tol and
                    abs(turn)>yaw_tol and linear_stopped)
                terminal_yaw=keep_pivot or enter_pivot
                if terminal_yaw:
                    if not self.motion.get('allow_in_place_rotation',False):raise ValueError('reference_join_terminal_offset')
                    pivot=np.vstack([start,[*start[:2],start[2]+turn]])
                    status=certify_join(pivot)
                    if status!='free':raise ValueError('reference_join_terminal_rotation_'+status)
                    path=pivot;drive_action=2 if turn>0 else -2;joined='recertified_terminal_rotation'
                else:
                    # Recheck a small terminal deviation as guidance. Beyond
                    # the arrival radius, require a feasible same-gear connector.
                    terminal_join=separation>pos_tol*2/3 and terminal_distance<=2*self.settings['lookahead_m']
            else:
                terminal_yaw=False
            if joined=='on_reference' and bypassing and not terminal_join and (separation>pos_tol or heading>.4):
                joined='timed_people_detour'
            if joined=='on_reference' and (terminal_join or changed or abs(action)==2 or separation>pos_tol or heading>.4):
                rotation_rejoin=(abs(action)==2 and lo>0 and np.any(np.abs(direction[hi:])==1) and
                    not (waypoint is not None and self._route_indices[lo]<=waypoint<=self._route_indices[hi]))
                path,drive_action,joined=self._reference_join(start,initial,raw_velocity,path,action,projection,
                    certify_join,join_pose_status,terminal=terminal_join,rotation_rejoin=rotation_rejoin)
            rotation_mode=abs(drive_action)==2
            gear=0 if rotation_mode else int(drive_action)
            cusp_stop=cusp_stop or joined=='rotation_anchor_connection'
            verified_index=lo
            if abs(action)==1 and joined in ('on_reference','recertified_projection'):
                measured_pose=feedback['pose']
                edge,_,_,foot=base_projection if age==0 else project_action(measured_pose,section_path,action,
                    lower=max(0.,section_progress-.2),upper=base_projection[2])
                if np.linalg.norm(foot[:2]-measured_pose[:2])<=.25 and abs(wrap(foot[2]-measured_pose[2]))<=.4:
                    verified_index+=edge
            if joined!='rotation_anchor_connection':section_progress=max(section_progress,base_projection[2])
            out['reference_join']=joined
            out['reference_motion']=dict(direction=gear,section=section,
                                         stop_at_cusp=bool(cusp_stop and not rotation_continuation))
            if rotation_mode:out['reference_motion']['rotation']=True
            prepared=segments(path)
            if not rotation_mode and not len(prepared[2]):raise ValueError('empty_reference')
            goal=terminal if terminal is not None else local_goal(request,scene,self.geometry,self.asset,self.planning)
            # A rolling reference can always run out before its successor arrives.
            # Brake at its checked horizon. Only the actual task endpoint carries terminal yaw.
            stop=not final_section or request.get('goal_behavior','pass_through')=='stop'
            minimum=self.motion.get('minimum_command_speeds')
            reachable_low,reachable_high=velocity_window(initial,self.motion,dt)
            approach_brake=False
            round_turn_to_zero=False
            prediction_target=None
            prediction_angles=None
            prediction_targets=[]
            transition=None
            turn_targets=[]
            bounded_drift=None
            rotation_scoring=None
            scoring_path=path
            tangent_targets=[]
            horizon=self.settings['prediction_s']
            if rotation_mode:
                linear_brake_key=None
                progress=0.;arc=np.zeros(len(path));speed=0.
                error=wrap(path[-1,2]-start[2])
                if abs(action)==2 and abs(drive_action)==2:
                    error+=np.sign(action)*rotation_continuation
                    if rotation_continuation:
                        # Rank toward a heading beyond the projection boundary,
                        # while keeping the signed distance to the real stop.
                        scoring_path=path.copy()
                        scoring_path[-1,2]=start[2]+np.clip(error,-np.pi/2,np.pi/2)
                tolerance=cusp_tolerance if cusp_stop and abs(action)==2 else yaw_tol
                if joined in ('recertified_terminal_rotation','recertified_cusp_rotation'):tolerance/=2
                stopped_angular=self.goal_settings['stopped_angular_rps']
                limit,angular_targets=_rotation_targets(error,tolerance,initial,self.motion,horizon,braking_lookahead,
                    stopped_angular=stopped_angular)
                rotation_scoring=(error,tolerance) if angular_targets else None
                approach_brake=abs(error)<=tolerance+np.max(np.sign(error)*stop_travel[:,1])
                target_w=np.sign(error)*limit
                low=np.array([0.,max(-limit,reachable_low[1])])
                high=np.array([0.,min(limit,reachable_high[1])])
                choices=[np.zeros(2)];speed_limits=dict(angular_approach=float(limit))
                # Starting a pivot still requires translation to stop. During
                # an established pivot, bounded longitudinal drift can retain
                # zero-linear targets; the rollout includes that measured drift.
                translation_pending=pending is not None and actual_pending[0]!=0.
                continuing_pivot=(self.previous is not None and self.previous[0]==0. and
                    self.previous[1]*error>0. and np.sign(error)*initial[1]>stopped_angular)
                if linear_stopped and not translation_pending and (not observed_translation or continuing_pivot):
                    if high[1]>=low[1]:
                        choices.extend(np.array([0.,w]) for w in np.linspace(low[1],high[1],self.settings['angular_samples']))
                        choices.append(np.array([0.,np.clip(target_w,low[1],high[1])]))
                    elif abs(initial[1])>limit:
                        choices.append(np.array([0.,np.copysign(limit,initial[1])]))
                    choices.extend(angular_targets)
            else:
                _,_,length,arc=prepared
                progress=0. if joined.endswith('_connection') else projection[2]
                target_s=min(arc[-1],progress+self.settings['lookahead_m'])
                target=np.array([np.interp(target_s,arc,path[:,k]) for k in range(2)])
                if len(goal)==3 and not cusp_stop:
                    target+=gear*max(0.,progress+self.settings['lookahead_m']-arc[-1])*np.array([np.cos(goal[2]),np.sin(goal[2])])
                error=target-start[:2];bearing=wrap(np.arctan2(error[1],error[0])-start[2])
                curvature=2*np.sin(bearing)/max(.2,np.linalg.norm(error))
                if abs(curvature)<1e-9:curvature=0.
                radius=minimum_turning_radius(self.motion)
                if radius is not None:curvature=np.clip(curvature,-1/radius,1/radius)
                measured_speed=min(gear*initial[0],gear*velocity[0],gear*raw_velocity[0])
                opposite_evidence=reverse_evidence if gear>0 else forward_evidence
                opposite_pending=pending is not None and gear*actual_pending[0]<0.
                direction_blocked=measured_speed<0. or opposite_evidence or opposite_pending
                # Reverse evidence can describe a past excursion. Require
                # current longitudinal agreement before increasing speed.
                motion_confirmed=(not direction_blocked and measured_speed>self.goal_settings['stopped_linear_mps'] and
                    (forward_evidence if gear>0 else reverse_evidence))
                minimum_speed=minimum['forward_mps' if gear>0 else 'reverse_mps'] if minimum else 0.
                speed_limit=self.motion['max_forward_mps'] if gear>0 else self.motion['max_reverse_mps']
                if ramp is not None:
                    speed_limit=min(speed_limit,ramp[1])
                travel=np.diff(path[:,:2],axis=0)
                signed_curve=wrap(np.diff(path[:,2]))/np.maximum(np.linalg.norm(travel,axis=1),1e-9)
                curve=abs(signed_curve)
                speed=min(speed_limit,self.motion['max_angular_rps']/max(abs(curvature),1e-9))
                speed_limits=dict(pursuit=float(speed))
                distance_left=max(arc[-1]-progress,np.linalg.norm(start[:2]-path[-1,:2]))
                forward_rate,forward_brake,reverse_rate,reverse_brake,_,angular_brake=motion_rates(self.motion)
                accel_rate,brake_rate=(forward_rate,forward_brake) if gear>0 else (reverse_rate,reverse_brake)
                if stop or cusp_stop:
                    tolerance=cusp_tolerance if cusp_stop and abs(action)==1 else pos_tol
                    target_offset=tolerance/2 if cusp_stop else tolerance
                    remaining=max(0.,distance_left-target_offset)
                    lag=brake_rate*braking_lookahead
                    angular_stop_time=max(abs(initial[1]),abs(raw_velocity[1]))/angular_brake
                    approach_limit=min(np.sqrt(lag**2+2.*brake_rate*remaining)-lag,
                                       remaining/(braking_lookahead+angular_stop_time/2))
                    if minimum and distance_left>tolerance:
                        approach_limit=max(approach_limit,minimum_speed)
                    # Match the stop across reference refreshes in its source frame.
                    endpoint=tuple(np.round(self._route[-3][hi],6))
                    brake_key=(reference['context_binding'],gear,cusp_stop,endpoint)
                    # As speed falls the predicted stopping distance shrinks.
                    # Finish braking before allowing another minimum-speed start.
                    if settled:
                        approach_brake=distance_left<=tolerance
                    else:
                        # Aim inside the cusp tolerance so a conservative
                        # stopping estimate does not strand the car outside it.
                        brake_distance=target_offset+np.max(gear*stop_travel[:,0])
                        # An undershooting same-gear approach can continue at
                        # crawl speed once its remaining brake travel is too short.
                        can_resume_approach=(final_section and not cusp_stop and minimum_speed>0.
                            and motion_confirmed and max(gear*initial[0],gear*raw_velocity[0])<=minimum_speed
                            and distance_left>brake_distance+minimum_speed*dt)
                        approach_brake=((linear_brake_key==brake_key and not can_resume_approach) or
                            distance_left<=max(tolerance,brake_distance))
                    linear_brake_key=brake_key if approach_brake else None
                    speed=min(speed,approach_limit)
                    speed_limits['goal_approach']=float(speed)
                else:
                    linear_brake_key=None
                curved_reference=False
                if len(curve)==len(length):
                    curve_speed=np.minimum(speed_limit,self.motion['max_angular_rps']*.8/np.maximum(curve,1e-9))
                    near=(arc[1:]>=progress)&(arc[:-1]<=progress+self.settings['lookahead_m'])
                    response=brake_rate*braking_lookahead
                    distance_to_curve=np.maximum(0.,arc[:-1]-progress)
                    # Allow the current speed to fall to each turn's cap before
                    # entry, including travel while braking has yet to take effect.
                    approach_speed=np.maximum(curve_speed,
                        np.sqrt(response**2+curve_speed**2+2.*brake_rate*distance_to_curve)-response)
                    speed=min(speed,float(np.min(np.where(near,approach_speed,np.inf))))
                    speed_limits['path_curvature']=float(speed)
                    curved_reference=bool(np.any(curve[near]>=1e-7))
                    # Below the actuator's minimum speed, keep the paired
                    # launch correction while the vehicle is still ramping up.
                    below_start_speed=abs(initial[0])<minimum_speed
                    if not curved_reference and not (motion_confirmed and below_start_speed):
                        # Unneeded steering on a straight can turn small pose
                        # errors into larger lateral errors during the response.
                        round_turn_to_zero=separation<=pos_tol/4 and heading<=yaw_tol/4
                        if minimum and heading<=yaw_tol:
                            tracking_speed=max(abs(initial[0]),min(speed,minimum_speed))
                            round_turn_to_zero|=abs(tracking_speed*curvature)<minimum['angular_rps']/2
                if (stop and final_section and not cusp_stop and not approach_brake and
                        distance_left>pos_tol and 0.<speed<minimum_speed<=speed_limit):
                    speed=minimum_speed
                    speed_limits['terminal_minimum_command']=float(speed)
                ramp_start = self.safety_settings['ramp_start_forward_mps'] if ramp is not None else 0.
                if (ramp is not None and ramp[2] and gear > 0
                        and minimum_speed < ramp_start <= speed
                        and abs(velocity[0]) < ramp_start and not approach_brake):
                    minimum = dict(minimum or dict(reverse_mps=0., angular_rps=0.), forward_mps=ramp_start)
                    minimum_speed = ramp_start
                    out['ramp_speed']['start_minimum_mps'] = ramp_start
                angular_limit=self.motion['max_angular_rps']
                low=np.maximum([0. if gear>0 else -speed,-angular_limit],reachable_low)
                high=np.minimum([speed if gear>0 else 0.,angular_limit],reachable_high)
                # A zero target is a braking action, not an instantaneous zero state.
                choices=[np.zeros(2)]
                if direction_blocked:
                    stationary=bool(feedback.get('stationary_evidence'))
                    # Short-window progress can support a minimum target. It
                    # alone cannot establish motion against the requested gear.
                    start_supported=(recent_direction==gear or
                        (feedback.get('forward_start_evidence') is True if gear>0 else stationary and velocity[0]==0.) or
                        (section_handoff and stationary))
                    drift=feedback.get('progress_before_bounded_drift') or {}
                    continue_after_drift=(drift.get('direction')==gear and adoption!='new_route' and not advanced and
                        ((self.previous is not None and gear*self.previous[0]>0.) or
                         (pending is not None and gear*actual_pending[0]>0.)) and
                        not ((stop or cusp_stop) and distance_left<=self.settings['lookahead_m']))
                    # Retain the signed initial velocity and evaluate only the
                    # minimum translation target when the speed sign is uncertain.
                    matching_motion=(recent_direction==gear or (recent_direction!=-gear and pending is not None
                        and actual_pending[0]*gear>0. and start_supported))
                    continuing_translation=(not at_cusp and (continue_after_drift or (linear_stopped and matching_motion)))
                    if minimum and measured_speed<0. and not opposite_pending and speed>=minimum_speed:
                        ordinary_start=(not opposite_evidence and (stopped or continuing_translation)
                                        and (start_supported or continue_after_drift))
                        if ordinary_start:
                            choices.append(np.array([gear*minimum_speed,0.]))
                            if continue_after_drift:
                                bounded_drift=drift
                            # A bounded excursion may continue the same bend
                            # while the rollout still starts at the signed speed.
                            turn_sign=np.sign(gear*curvature)
                            prior_turn=actual_pending[1] if pending is not None else (
                                self.previous[1] if self.previous is not None else 0.)
                            continuing_turn=continue_after_drift and prior_turn*turn_sign>0.
                            if (stationary or continuing_turn) and turn_sign:
                                choices.append(np.array([gear*minimum_speed,turn_sign*minimum['angular_rps']]))
                        elif (gear>0 and request.get('completion_policy')=='continuous' and
                                not (at_cusp or cusp_stop or approach_brake)):
                            reverse_travel=feedback.get('bounded_reverse_travel_m',0.)
                            if 0.<reverse_travel<=self.goal_settings['follow_restart_reverse_span_m']:
                                # Compare a minimum forward target with braking.
                                # The rollout starts with the measured reverse velocity.
                                choices.append(np.array([minimum_speed,0.]))
                                out['follow_restart_reverse_travel_m']=reverse_travel
                elif initial[0]*gear>=0 and np.all(high>=low):
                    choices.extend([np.array([v,w]) for v in np.linspace(low[0],high[0],self.settings['linear_samples'])
                        for w in np.linspace(low[1],high[1],self.settings['angular_samples'])])
                    choices.extend([np.clip([gear*speed,gear*speed*curvature],low,high),np.clip(initial if self.previous is None else self.previous,low,high)])
                    if minimum or round_turn_to_zero:
                        # Zero is a braking target for angular velocity, not an
                        # assertion that the vehicle's current yaw rate is zero.
                        choices.extend(np.array([v,0.]) for v in np.linspace(low[0],high[0],self.settings['linear_samples']))
                    if minimum:
                        if speed>=minimum_speed:
                            choices.append(np.array([gear*minimum_speed,0.]))
                        turn_sign=np.sign(gear*curvature)
                        if turn_sign:
                            for target_v in (gear*minimum_speed,low[0],high[0]):
                                if abs(target_v)>=minimum_speed and abs(target_v)<=speed:
                                    choices.append(np.array([target_v,turn_sign*minimum['angular_rps']]))
                elif initial[0]*gear>=0 and (initial[0]*gear>speed or abs(initial[1])>angular_limit):
                    # A bounded actuator target for speed recovery. The measured
                    # overspeed is never clipped or replaced by this target state.
                    recovery_v=gear*min(speed,abs(initial[0]))
                    choices.append(bound_target([recovery_v,initial[1]],self.motion))
                    if minimum or round_turn_to_zero:
                        choices.append(np.array([recovery_v,0.]))
                tangent_error=wrap(projected[2]-start[2])
                # A tangent correction commands zero translation and can
                # brake small opposing drift during the certified rollout.
                tangent_ready=(bounded_drift is None and not observed_translation and
                    not (pending is not None and actual_pending[0]!=0.))
                if (tangent_ready and minimum and
                        self.motion.get('allow_in_place_rotation',False) and not round_turn_to_zero and
                        linear_stopped and abs(tangent_error)>yaw_tol/2):
                    tolerance=yaw_tol/2
                    if abs(tangent_error)>tolerance+np.max(np.sign(tangent_error)*stop_travel[:,1]):
                        _,tangent_targets=_rotation_targets(tangent_error,tolerance,initial,self.motion,
                            horizon,braking_lookahead)
                        # A tangent correction is optional during translation.
                        # Compare moving and pivoting on the same horizon.
                        if not direction_blocked and speed>=minimum_speed:
                            turn_targets.extend(
                                np.array([gear*minimum_speed,pivot[1]]) for pivot in tangent_targets
                                if turning_residual([gear*minimum_speed,pivot[1]],self.motion)>=-1e-9)
                if (minimum and not direction_blocked and self.previous is not None
                        and minimum_speed<=gear*self.previous[0]<=min(speed,max(minimum_speed,gear*initial[0]))
                        and not round_turn_to_zero and self.previous[1]!=0.
                        and self.previous[1] * (self.previous[0]*curvature+tangent_error/horizon)>0.):
                    # Keep an effective moving start in the candidate set even
                    # when the one-tick window can't reproduce its yaw target.
                    turn_targets.append(self.previous.copy())
                # On a speed-controlled chassis the command is a setpoint.
                # The rollout, not the command sampling step, limits its achieved acceleration.
                settled_start=linear_stopped and bool(feedback.get('stationary_evidence'))
                same_direction_target=(pending is not None and gear*actual_pending[0]>0.)
                continuing_start=(minimum is not None and curved_reference and not (advanced or at_cusp) and
                    adoption!='new_route' and self.previous is not None and gear*self.previous[0]>0. and
                    (recent_direction==gear or (gear>0 and feedback.get('forward_start_evidence') is True)))
                response_ready=(motion_confirmed or (minimum and not direction_blocked and
                                (settled_start or same_direction_target or continuing_start)))
                if response_ready and not approach_brake:
                    far_speed=min(speed,max(minimum_speed,measured_speed+accel_rate*horizon))
                    prediction_target=float(gear*far_speed)
                    # Keep the nearer command available if the longer target's sweep fails.
                    near_speed=min(speed,measured_speed+accel_rate*min(horizon,2*dt))
                    minimum_w=minimum['angular_rps'] if minimum else 0.
                    reachable_speed=max(minimum_speed,gear*initial[0]-brake_rate*horizon)
                    steps=max(2,int(np.ceil(horizon/self.settings['sample_s'])))
                    # Keep looking into the next bend while a stop is still
                    # beyond this rollout and its physical braking distance.
                    preview_distance=pos_tol+float(np.max(gear*stop_travel[:,0]))+abs(initial[0])*horizon
                    if len(curve)==len(length) and not ((stop or cusp_stop) and distance_left<=preview_distance):
                        transition=_turn_entry(arc,signed_curve,progress,far_speed,initial[1],self.motion,
                            horizon,dt,yaw_tol/2.)
                    preview_end=min(arc[-1],progress+far_speed*horizon)
                    ahead_turn=0.
                    unwrapped_yaw=None
                    if curved_reference and preview_end>progress and not ((stop or cusp_stop) and distance_left<=preview_distance):
                        unwrapped_yaw=np.unwrap(path[:,2])
                        ahead_turn=float(np.diff(np.interp([progress,preview_end],arc,unwrapped_yaw))[0])/(preview_end-progress)
                    if transition is not None:
                        turn,entry_speed,*_=transition
                        slower=max(minimum_speed,entry_speed)
                        steady=max(slower,min(far_speed,gear*initial[0]))
                        # Compare braking for the requested turn with keeping
                        # speed while the actuators start building yaw rate.
                        for target_speed in dict.fromkeys((slower,(slower+steady)/2.,steady)):
                            if target_speed<=0. or target_speed>speed:continue
                            target=bound_target([gear*target_speed,np.copysign(max(minimum_w,abs(turn)*target_speed),turn)],self.motion)
                            if abs(target[1])>=minimum_w-1e-9:
                                turn_targets.append(np.round(target,12))
                    for target_speed in dict.fromkeys((far_speed,near_speed)):
                        if target_speed<=0. or target_speed<reachable_speed-1e-9:continue
                        target_v=gear*target_speed
                        # Propagate angular extremes at this linear target using
                        # the same coupled rates and reversal as the rollout.
                        limit=min(angular_limit,target_speed/radius) if radius is not None else angular_limit
                        bounds=np.array([[target_v,-limit],[target_v,limit]])
                        extremes=np.broadcast_to(initial,bounds.shape)
                        for _ in range(steps):
                            extremes=velocity_step(extremes,bounds,self.motion,horizon/steps)
                        lower=max(-limit,extremes[0,1]);upper=min(limit,extremes[1,1])
                        if lower>upper:continue
                        if target_speed==far_speed:prediction_angles=[float(lower),float(upper)]
                        turn=target_v*curvature
                        if ahead_turn*turn>=0. and abs(ahead_turn*target_speed)>abs(turn) and not round_turn_to_zero:
                            turn=ahead_turn*target_speed
                        # The predicted rate may still be below the first effective
                        # nonzero setpoint. Retain that command while the rollout
                        # checks the slower, physically reachable response.
                        turns=[]
                        if lower-1e-9<=0.<=upper+1e-9:turns.append(0.)
                        if not round_turn_to_zero and lower<=-minimum_w+1e-9:
                            turns.append(np.clip(turn,lower,min(-minimum_w,upper)))
                        if not round_turn_to_zero and upper>=minimum_w-1e-9:
                            turns.append(np.clip(turn,max(minimum_w,lower),upper))
                        if (minimum_w and not round_turn_to_zero and turn*initial[1]>=0.
                                and abs(turn)>=minimum_w/2 and limit>=minimum_w
                                and all(w*turn<=0. for w in turns)):
                            turns.append(np.copysign(minimum_w,turn))
                        if turns:
                            angular=min(turns,key=lambda choice:abs(choice-turn))
                            # On a bend also evaluate the smallest reachable turn in
                            # the requested direction when zero is closer to pursuit.
                            if angular==0. and curved_reference:
                                angular=min((w for w in turns if w*turn>1e-9),
                                    key=lambda choice:abs(choice-turn),default=angular)
                            prediction_targets.append(np.round([target_v,angular],12))
                            if angular!=0. and 0. in turns:prediction_targets.append(np.round([target_v,0.],12))
                        if unwrapped_yaw is not None and not round_turn_to_zero and motion_confirmed:
                            # Try correcting the present yaw lag while still
                            # moving. Using only curvature times speed leaves
                            # the minimum-speed sample with the tightest turn.
                            end=min(arc[-1],progress+target_speed*horizon)
                            yaw_error=wrap(np.interp(end,arc,unwrapped_yaw)-start[2])
                            correction=bound_target([target_v,np.clip(yaw_error/horizon,-limit,limit)],self.motion)
                            if abs(correction[1])>=minimum_w and abs(correction[1]-turn)>1e-9:
                                prediction_targets.insert(0,np.round(correction,12))
            choices=np.unique(np.round(choices,12),axis=0)
            if minimum:
                v,w=choices[:,0],choices[:,1]
                valid_v=(np.abs(v)<1e-9)|(v>=minimum['forward_mps']-1e-9)|(v<=-minimum['reverse_mps']+1e-9)
                valid_w=(np.abs(w)<1e-9)|(np.abs(w)>=minimum['angular_rps']-1e-9)
                choices=choices[valid_v & valid_w]
            if round_turn_to_zero:choices=choices[np.abs(choices[:,1])<1e-9]
            choices=choices[np.asarray(turning_residual(choices,self.motion))>=-1e-9]
            for target in tangent_targets+turn_targets+prediction_targets:
                if len(choices)>=self.settings['max_candidates']:break
                choices=np.unique(np.vstack([choices,target]),axis=0)
            at_goal=(stop and not cusp_stop and joined!='recertified_terminal_rotation' and
                     (rotation_mode or arc[-1]-progress<=pos_tol) and
                     np.linalg.norm(start[:2]-goal[:2])<=pos_tol and
                     (len(goal)==2 or abs(wrap(start[2]-goal[2]))<=yaw_tol))
            if at_goal or approach_brake:
                # Keep zero as a target while the endpoint or nominal braking
                # trigger applies; this does not assert physical arrival.
                choices=np.zeros((1,2))
            terminal_pose=(stop and not cusp_stop and not rotation_mode and len(goal)==3 and
                distance_left<=self.settings['lookahead_m'] and not at_goal and not direction_blocked)
            terminal_braking={}
            terminal_heading_error=None
            if terminal_pose:
                if approach_brake and self.motion.get('allow_in_place_rotation',False):
                    choices,terminal_braking,terminal_heading_error=self._terminal_braking(
                        start,initial,raw_velocity,goal,dt,braking_lookahead,stop_travel)
                elif not (approach_brake or round_turn_to_zero):
                    for target in self._terminal_approach_targets(start,initial,choices,goal,gear,distance_left):
                        if len(choices)>=self.settings['max_candidates']:break
                        choices=np.unique(np.vstack([choices,np.round(target,12)]),axis=0)
            if ramp is not None:
                # Covers the extra turn/terminal samples appended after the ordinary window.
                # The special terminal braking candidates all command zero longitudinal speed.
                choices=choices[np.abs(choices[:,0])<=ramp[1]+1e-10]
                if 'start_minimum_mps' in out['ramp_speed']:
                    forward = choices[:,0]
                    choices = choices[(forward <= 1e-9) | (forward >= ramp_start-1e-9)]
            risk_time=self.risk_times()
            if terminal_section and not rotation_mode and speed>0.:
                distance=max(0.,distance_left-pos_tol/2.)
                acceleration_lag=max(0.,speed-gear*initial[0])/(2.*accel_rate)
                risk_time=self.risk_times(distance/speed+acceleration_lag+braking_lookahead+speed/brake_rate)
            timed=None
            offset_needed=False
            if (gear and ramp is None and not (direction_blocked or approach_brake or at_goal) and speed>0. and
                    (risk_model.tracks or bypassing) and np.any(choices[:,0]*gear>0.)):
                duration=min(risk_time[-1],risk_model.config['horizon_s']-(now-risk_model.origin)) if risk_model.tracks else risk_time[-1]
                local_risk_time=self.risk_times(duration)
                if local_risk_time[-1]<=duration+1e-9:
                    profile=PeopleTrajectories(path,progress,start,initial,gear,speed,stop or cusp_stop,self.motion,
                        self.settings,pos_tol,braking_lookahead,local_risk_time[-1])
                    active=False
                    if risk_model.tracks:
                        active,offset_needed,interaction_pace=profile.interaction(
                            risk_model,groups,self.geometry,join_margin,now,dt)
                        if interaction_pace is not None:
                            profile.speed=min(speed,max(minimum_speed,interaction_pace))
                            speed_limits['observed_person_approach']=float(profile.speed)
                    elif bypassing:
                        profile.speed=min(speed,max(minimum_speed,abs(initial[0])))
                        previous_pace=None
                        previous_people_target=None
                    if active or (bypassing and (separation>pos_tol or heading>yaw_tol)):
                        risk_time=local_risk_time
                        timed=profile
            span=0.
            view_turn = view_key = None
            holding_view = False
            near_range = self.motion.get('person_detection_typical_near_m')
            if (near_range is not None and gear > 0 and ramp is None and
                    not (cusp_stop or terminal_section or approach_brake or at_goal or direction_blocked) and
                    request.get('completion_policy', 'goal') == 'goal' and
                    not request.get('use_local_approach', False) and
                    not any(key in request for key in ('follow_last_evidence_binding', 'search_bounds',
                                                       'route_target', 'route_goal_selection', 'route_waypoints')) and
                    self.motion.get('allow_in_place_rotation', False) and minimum and len(model.tracks) == 1):
                track = model.tracks[0]
                person = track['xy']
                if (track['last_observed'] == model.origin and track.get('state') in (None, 'observed') and
                        0. <= now-model.origin <= model.config['max_observation_age_s'] and
                        track['velocity'] is not None and np.linalg.norm(track['velocity']) *
                        self.settings['people_risk_horizon_s'] <= model.planning_clearance_m):
                    view_key = (reference['context_binding'], track['identity'])
                    previous_view = self._lidar_view_hold
                    continuing_view = previous_view is not None and previous_view[0] == view_key
                    reference_yaw = previous_view[1] if continuing_view else projected[2]
                    forward = np.array([np.cos(reference_yaw), np.sin(reference_yaw)])
                    lateral = np.dot(person-start[:2], [-forward[1], forward[0]])
                    polygon = self.geometry.footprint
                    max_yaw = 1.5 * yaw_tol
                    if (np.dot(person-start[:2], forward) > 0. and
                            polygon[:, 1].min()-track['radius'] < lateral < polygon[:, 1].max()+track['radius'] and
                            abs(wrap(start[2]-reference_yaw)) < max_yaw):
                        lidar_offset = self.geometry.base_from_lidar[:2, 3]
                        stop_pose = advance(start, stop_travel[0], 1.)
                        reference_range = _lidar_person_distance(np.r_[stop_pose[:2], reference_yaw], person, lidar_offset)
                        current_range = _lidar_person_distance(stop_pose, person, lidar_offset)
                        directed_turn = max((-max_yaw, max_yaw), key=lambda offset: _lidar_person_distance(
                            np.r_[stop_pose[:2], reference_yaw+offset], person, lidar_offset))
                        target_yaw = reference_yaw + directed_turn
                        target_range = _lidar_person_distance(np.r_[stop_pose[:2], target_yaw], person, lidar_offset)
                        holding_view = continuing_view and reference_range < near_range and (
                            (current_range > reference_range and linear_stopped and
                             abs(wrap(stop_pose[2]-reference_yaw)) > yaw_tol/2) or
                            (actual_pending[0] == 0. and max(actual_pending[1]*directed_turn,
                                                            initial[1]*directed_turn) > 0.))
                        if (current_range < near_range and target_range > current_range and
                                wrap(target_yaw-stop_pose[2])*directed_turn > 0.):
                            target = np.array([0., np.copysign(minimum['angular_rps'], directed_turn)])
                            if turning_residual(target, self.motion) >= -1e-9:
                                view_turn = target
            if timed is not None:
                close_to_waypoint=False
                if waypoint is not None and self._route_indices[lo]<=waypoint<=self._route_indices[hi]:
                    prefix_end=int(np.searchsorted(self._route_indices,waypoint,side='right'))-lo
                    waypoint_distance=_action_length(section_path[:prefix_end],action)-base_projection[2]
                    close_to_waypoint=waypoint_distance<=self.geometry.radius+self.settings['lookahead_m']
                permit_offset=(offset_needed and not cusp_stop and not close_to_waypoint and ramp is None and
                    distance_left>self.settings['lookahead_m'] and request.get('completion_policy','goal')=='goal'
                    and not request.get('use_local_approach',False)
                    and not any(key in request for key in ('follow_last_evidence_binding','route_target',
                                                          'route_goal_selection','search_bounds')))
                if permit_offset:
                    span=float(np.max(abs(self.geometry.footprint[:,1]))+model.config['body_radius_m']
                               +join_margin+model.planning_clearance_m)
                pivot=bool(self.motion.get('allow_in_place_rotation',False) and tangent_ready and linear_stopped)
                alignment_targets=[]
                if (self.motion.get('allow_in_place_rotation',False) and not (cusp_stop or terminal_section)
                        and abs(tangent_error)>yaw_tol and not offset_needed):
                    _,alignment_targets=_rotation_targets(tangent_error,yaw_tol/2.,initial,self.motion,
                        horizon,braking_lookahead)
                paces,choices=timed.candidates(minimum_speed,span,previous_pace,previous_people_target,
                                                choices,self.settings['max_candidates'],pivot,alignment_targets,
                                                retained_geometry=bool(near_people.records),
                                                previous_elapsed=0. if previous_pace is None else now-previous_plan[4])
                out['trajectory_ranking']='shared_timed_people_cpu'
            view_index = None
            if view_turn is not None and len(choices) < self.settings['max_candidates']:
                view_index = len(choices)
                choices = np.vstack((choices, view_turn))
                if timed is not None:
                    paces.append(Pace(0., 0.))
            if self.diagnostics:
                out['sampling']=dict(initial=initial.tolist(),observation_velocity=velocity.tolist(),dt=dt,
                    speed_limits=speed_limits,speed=float(speed),low=low.tolist(),high=high.tolist(),
                    empty_window=bool(np.any(high<low)),choices=choices.tolist(),
                    forward_reachable_high_mps=float(reachable_high[0]),
                    forward_target_max_mps=prediction_target if gear>0 else None,
                    forward_target_angular_range_rps=prediction_angles if gear>0 else None,
                    reverse_reachable_low_mps=float(reachable_low[0]),
                    reverse_target_min_mps=prediction_target if gear<0 else None,
                    reverse_target_angular_range_rps=prediction_angles if gear<0 else None)
            out['approach_brake']=bool(approach_brake)
            if minimum:
                out['minimum_command_blocked']=bool(not at_goal and not approach_brake and not np.any(np.abs(choices)>1e-9))
            if len(choices)>self.settings['max_candidates']:raise ValueError('candidate_budget_exceeded')
            if self.diagnostics:out['sampling']['people_risk_horizon_s']=float(risk_time[-1])
            candidate_speed=max(abs(initial[0]),np.max(abs(choices[:,0]),initial=0.))
            reach=max(candidate_speed,speed if timed is not None else 0.)*(
                risk_time[-1] if timed is not None else self.settings['prediction_s'])
            screening_grid=prediction_view.coarse_grid(start[:2],self.geometry.radius+reach)
            baseline={}
            short_people=None
            if timed is None and risk_model.tracks and (groups or rotation_mode or ramp is not None or not np.any(choices[:,0])):
                end=now+self.settings['prediction_s']
                if end-risk_model.origin<=risk_model.config['horizon_s']:
                    nearby=risk_model.near_path(start[None,:2],now,end,self.geometry.radius+reach,include_risk=True)
                    if nearby.tracks or groups:
                        short_people=nearby
            if timed is not None:
                _, courses, exit_rates=timed.roll(paces,choices)
                near=timed.near_steps+1
                continuation_clear=np.zeros(len(courses),bool)
                nearby_clear=self._coarse_free_poses(courses[:,:near],screening_grid).all(axis=1)
                nearby_candidates=np.flatnonzero(nearby_clear).tolist()
                resolution=grid.metadata['resolution']
                footprint=self.geometry.footprint
                edge=np.roll(footprint,-1,axis=0)-footprint
                divisions=max(1,int(np.ceil(max(np.linalg.norm(edge,axis=1))/resolution)))
                boundary=(footprint[:,None,:]+edge[:,None,:]*np.linspace(0.,1.,divisions,endpoint=False)[None,:,None])
                probes=np.vstack((boundary.reshape(-1,2),np.mean(footprint,axis=0)))
                wall_cost=np.zeros(len(courses))
                for j in nearby_candidates:
                    dense,error=interpolate_se2(courses[j,near-1:],resolution,self.safety_settings['max_sweep_samples'])
                    continuation_clear[j]=(self._coarse_free_poses(dense,grid,probes).all()
                        and not sweep_hits_segments(keepout,self.geometry,dense,join_margin+error))
                if span>0. and timed.detour_bounds is not None and continuation_clear.any():
                    # Probe a narrow margin outside each oriented body edge, using
                    # the existing occupancy map instead of deriving a distance map.
                    orientation=np.sign(np.sum(footprint[:,0]*edge[:,1]-footprint[:,1]*edge[:,0]))
                    normal=orientation*np.c_[edge[:,1],-edge[:,0]]/np.linalg.norm(edge,axis=1)[:,None]
                    margin=max(join_margin,resolution)+resolution
                    border=(boundary+margin*normal[:,None,:]).reshape(-1,2)
                    clear=self._coarse_free_poses(courses[continuation_clear],screening_grid,border)
                    wall_cost[continuation_clear]=self.settings['clearance_weight']/margin * (1.-clear.mean(axis=1))
                rejected=len(courses)-len(nearby_candidates)
                rejects={'coarse_obstacle_or_unknown':rejected} if rejected else {}
                results=[]
                if nearby_candidates:
                    # Keep the same track selection and score only the surviving courses.
                    ranking_people=risk_model.near_path(courses[:,:,:2].reshape(-1,2),now,now+risk_time[-1],
                                                       self.geometry.radius,include_risk=True)
                    selection=nearby_candidates if rejected else slice(None)
                    ranked_paces=[paces[j] for j in nearby_candidates] if rejected else paces
                    scores,clear_scores=timed.scores(ranked_paces,choices[selection],courses[selection],
                        ranking_people,model,groups,self.geometry,now,
                        join_margin+dynamic.get('projection_margin_m',0.),previous_pace,
                        initial if self.previous is None else self.previous,continuation_clear[selection])
                    for j,score,clear_score in zip(nearby_candidates,scores,clear_scores):
                        points=np.c_[timed.time[:near],courses[j,:near]]
                        penalty=wall_cost[j] if continuation_clear[j] else 6.
                        results.append((float(score)+penalty,j,points))
                        baseline[j]=float(clear_score)+penalty
                if self.device_batch is not None:
                    self.device_batch.prepare_geometry(scene,grid,dynamic)
            elif self.device_batch is None or not self.device_batch.ranking_enabled or short_people is not None:
                # Shared current-state propagation; candidate arrays remain bounded.
                n=max(2,int(np.ceil(self.settings['prediction_s']/self.settings['sample_s'])))
                step=self.settings['prediction_s']/n;poses=np.empty((n+1,len(choices),3));poses[0]=start
                current=np.broadcast_to(initial,(len(choices),2)).copy()
                for i in range(n):
                    after=velocity_step(current,choices,self.motion,step)
                    poses[i+1]=advance(poses[i],(current+after)/2,step);current=after
                exit_rates=current
                times=np.linspace(0.,self.settings['prediction_s'],n+1)
                results=[];rejects={}
                clearance=screening_grid.layers.get('clearance')
                courses=poses.transpose(1,0,2)
                clear=self._coarse_free_poses(courses,screening_grid).all(axis=1)
                nearby_candidates=np.flatnonzero(clear).tolist()
                if nearby_candidates:
                    selection=nearby_candidates if len(nearby_candidates)<len(choices) else slice(None)
                    feasible=courses[selection]
                    xy=feasible[:,:,:2]
                    speed_change=choices[selection]-(initial if self.previous is None else self.previous)
                    if rotation_mode:
                        end_progress=0.
                        offset=np.linalg.norm(xy-path[0,:2],axis=2)
                        ref_yaw=scoring_path[-1,2]
                    else:
                        projected,offset,_=project_progress(xy.reshape(-1,2),path,prepared)
                        end_progress=projected.reshape(xy.shape[:2])[:,-1]
                        offset=offset.reshape(xy.shape[:2])
                        ref_yaw=np.interp(end_progress,arc,np.unwrap(path[:,2]))
                    ends=feasible[:,-1]
                    heading_error=wrap(ref_yaw-ends[:,2])
                    scores=(self.settings['path_weight']*(offset.mean(axis=1)+offset[:,-1])-
                        progress_weight*(end_progress-progress)+self.settings['heading_weight']*abs(heading_error)+
                        self.settings['change_weight']*np.linalg.norm(speed_change,axis=1))
                    # Use supplied clearance only as a soft preference, never a certificate.
                    if clearance is not None:
                        x,y=np.floor((ends[:,:2]-grid.metadata['origin_xy'])/grid.metadata['resolution']).astype(int).T
                        inside=np.flatnonzero((0<=y)&(y<clearance.shape[0])&(0<=x)&(x<clearance.shape[1]))
                        distances=clearance[y[inside],x[inside]].astype(float)
                        finite=np.isfinite(distances)
                        scores[inside[finite]]+=self.settings['clearance_weight']/np.maximum(.1,distances[finite])
                    results=[(float(score),j,np.c_[times,courses[j]]) for j,score in zip(nearby_candidates,scores)]
                rejected=len(choices)-len(results)
                if rejected:rejects['coarse_obstacle_or_unknown']=rejected
                if short_people is not None and results:
                    selection=nearby_candidates if rejected else slice(None)
                    scores=short_social_cost(courses[selection],times,model,short_people,groups,self.geometry,now)
                    baseline={j:score for score,j,_ in results}
                    results=[(score+cost,j,points) for (score,j,points),cost in zip(results,scores)]
                    out['trajectory_ranking']='shared_short_people_cpu'
                if self.device_batch is not None:
                    self.device_batch.prepare_geometry(scene,grid,dynamic)
            else:
                exit_rates=None
                results,rejected=self.device_batch.evaluate(self,scene,grid,dynamic,choices,start,initial,
                    scoring_path,prepared,progress,
                    screening_grid=screening_grid if screening_grid is not grid else None)
                rejects={'coarse_obstacle_or_unknown':rejected} if rejected else {}
            if self.device_batch is not None and self.sweep.backend=='cuda':
                self.sweep.bind_device(grid,self.device_batch.navigation_occupancy,binding=binding)
            extra_cost=np.zeros(len(choices))
            if rotation_scoring is not None and len(choices)>1:
                error,tolerance=rotation_scoring
                extra_cost+=_rotation_continuation_cost(choices,error,tolerance,initial,self.motion,self.settings,
                    stopped_angular)
            turn_cost=None
            if timed is None and transition is not None and not (at_goal or approach_brake) and len(choices)>1:
                turn_cost=_turn_entry_cost(start,initial,choices,self.motion,path,prepared,signed_curve,
                    progress,transition,far_speed,minimum_speed,gear,self.settings)
                extra_cost+=turn_cost
            steering_cost = None
            if (gear!=0 and (timed is None or transition is not None) and self.previous is not None and
                    gear*self.previous[0]>0. and self.previous[1]!=0.):
                steering_cost = _steering_continuity_cost(choices, self.previous, curvature, dt, self.settings)
                extra_cost+=steering_cost
            if terminal_pose and len(choices)>1:
                if terminal_heading_error is None:
                    if timed is not None:
                        ends=advance(courses[:,near-1],exit_rates,stopping_time(exit_rates,self.motion)/2)
                    elif exit_rates is not None:
                        ends=advance(poses[-1],current,stopping_time(current,self.motion)/2)
                    else:
                        ends,_,_,rates,_=_terminal_rollout(start,initial,choices,self.motion,
                            self.settings['prediction_s'],self.settings['sample_s'])
                        exit_rates=rates[-1]
                    terminal_heading_error=abs(wrap(ends[:,2]-goal[2]))
                lookahead=self.settings['lookahead_m']
                weight=np.clip((lookahead-distance_left)/max(lookahead-pos_tol,1e-9),0.,1.)
                extra_cost+=self.settings['heading_weight']*weight*terminal_heading_error
            restart_cost=None
            if timed is None and gear and not (at_goal or approach_brake) and np.ptp(choices[:,0])>0 and speed>0.:
                # A short rollout ends before a stopped wheelchair can regain
                # cruising speed. Charge only the lost progress over one more
                # horizon and only as far as this action still needs to travel.
                horizon=self.settings['prediction_s']
                reserve=max(0.,distance_left-pos_tol) if stop or cusp_stop else distance_left
                continuation=min(horizon,reserve/speed-horizon)
                if continuation>0.:
                    if exit_rates is None:
                        # GPU ranking leaves trajectories on the device. Only
                        # the bounded velocity ramp is needed on the host.
                        steps=max(2,int(np.ceil(horizon/self.settings['sample_s'])))
                        exit_rates=np.broadcast_to(initial,choices.shape)
                        for _ in range(steps):
                            exit_rates=velocity_step(exit_rates,choices,self.motion,horizon/steps)
                    along=np.maximum(0.,gear*exit_rates[:,0])*max(0.,np.cos(heading))
                    # Once rolling at the actuator's minimum effective speed,
                    # ordinary path and people scores decide how fast to go.
                    loss=_restart_distance(along,speed,accel_rate,continuation)
                    if minimum_speed:
                        loss=np.maximum(0.,loss-_restart_distance(minimum_speed,speed,accel_rate,continuation))
                    restart_cost=progress_weight*loss
                    extra_cost+=restart_cost
            results=[(score+float(extra_cost[j]),j,points) for score,j,points in results]
            for j in baseline:
                baseline[j]+=float(extra_cost[j])
            if timed is not None:
                best={}
                for item in sorted(results,key=lambda entry:entry[0]):
                    index = item[1]
                    key = (index == view_index, *choices[index])
                    best.setdefault(key, item)
                results=list(best.values())
                baseline={j:baseline[j] for _,j,_ in results}
            chosen=None;certified=0
            ensure_budget()

            def people_check(points,margin,start_time,**options):
                if not budget.check():raise ValueError(budget.reason)
                result=model.check(points,self.geometry,margin,start_time=start_time,**options)
                if not budget.check():raise ValueError(budget.reason)
                return result

            counts = dict(candidate_count=len(choices), ranked_candidates=len(results), rejections=rejects,
                          valid_candidates=0, certification_attempts=0, unattempted_candidates=len(results),
                          selection_stopped_early=False)
            out.update(counts)
            if self.diagnostics:
                out['sampling']['scores']=[dict(index=int(j),cost=float(score),without_people=float(baseline.get(j,score)),
                    steering_continuity_cost=float(steering_cost[j]) if steering_cost is not None else 0.,
                    turn_entry_cost=float(turn_cost[j]) if turn_cost is not None else 0.,
                    restart_progress_cost=float(restart_cost[j]) if restart_cost is not None else 0.)
                    for score,j,_ in results]
            rejected_indices=set()
            person_rejected_motion=False
            if not budget.check():raise ValueError(budget.reason)
            ordered = sorted(results, key=lambda item: item[0])
            view_candidate = None
            if view_index is not None:
                view_candidate = next((item for item in ordered if item[1] == view_index), None)
                if view_candidate is not None:
                    ordered = [item for item in ordered if item is not view_candidate]
            if holding_view:
                wait = next((item for item in ordered if not np.any(choices[item[1]])), None)
                if wait is not None:
                    ordered = [wait, *(item for item in ordered if item is not wait)]
            if view_candidate is not None:
                brake_speed = max(0., raw_velocity[0] - .5 * motion_rates(self.motion)[1] * dt)
                index = next((i for i, (_, k, _) in enumerate(ordered) if choices[k][0] <= brake_speed), None)
                if index is not None and _visibility_brake_is_better(view_turn, choices[ordered[index][1]], start,
                        initial, actual_pending, self.motion, self.settings, self.safety_settings['braking_response_s'],
                        dt, person, lidar_offset, reference_yaw, max_yaw):
                    ordered.insert(index, view_candidate)
            for item in ordered:
                if not budget.check():raise ValueError(budget.reason)
                _,j,points=item;certified+=1
                out['certification_attempts']=certified
                if points is None:points=self.device_batch.trajectory(j)
                extended=terminal_braking.get(j)
                checked_points=points if extended is None else extended
                dense,err=interpolate_se2(checked_points[:,1:],grid.metadata['resolution'],self.safety_settings['max_sweep_samples'])
                margin=self.planning['safety_margin_m']+err+motion_uncertainty_margin(feedback,self.geometry,float(checked_points[-1,0]))
                check=sweep(dense,margin)
                reason=None if check['status']=='free' else check.get('reason','sweep_'+check['status'])
                prediction=None
                if reason is None:
                    person_points=checked_points
                    if extended is None and risk_model.tracks:
                        # Price and certify braking from an attainable state.
                        # This keeps near-term speed choices useful to the
                        # independently checked execution stopping sweep.
                        rate=exit_rates[j] if exit_rates is not None else initial
                        if exit_rates is None:
                            for interval in np.diff(points[:,0]):
                                rate=velocity_step(rate,choices[j],self.motion,interval)
                        brake_time=float(stopping_time(rate,self.motion))
                        if brake_time>1e-8:
                            brake,_=ramp_path(points[-1,1:],rate,[0.,0.],self.motion,brake_time,
                                              self.settings['sample_s'],timed=True)
                            brake[:,0]+=points[-1,0]
                            person_points=np.vstack((points,brake[1:]))
                    prediction=people_check(person_points,margin+dynamic.get('projection_margin_m',0.),start_time=now,
                        hard_until=float(person_points[-1,0]) if model.tracks else model.config.get('hard_horizon_s'))
                    if not prediction['valid']:reason=prediction['reason']
                    if reason is None and near_people.records:
                        approach=np.vstack((aged,np.c_[person_points[1:,0]+age,person_points[1:,1:]])) if age>0. else person_points
                        retained=near_people.check(approach,self.geometry,self.planning['safety_margin_m']+err
                            +motion_uncertainty_margin(feedback,self.geometry,float(approach[-1,0])))
                        prediction['retained_people']=retained
                        if not retained['valid']:reason=retained['reason']
                if not budget.check():raise ValueError(budget.reason)
                if reason:
                    rejects[reason]=rejects.get(reason,0)+1;rejected_indices.add(j)
                    if reason in ('predicted_people_collision','retained_people_collision') and np.any(choices[j]):
                        person_rejected_motion=True
                else:chosen=(item[0],j,points,prediction);break
            counts.update(valid_candidates=int(chosen is not None), certification_attempts=certified,
                          unattempted_candidates=len(results)-certified,
                          selection_stopped_early=chosen is not None and certified<len(results))
            out.update(counts)
            if chosen is None:
                reason='no_admissible_velocity'
                for person_reason in ('predicted_people_collision','retained_people_collision'):
                    if results and rejects.get(person_reason)==len(results):reason=person_reason
                raise ValueError(reason)
            _,j,points,prediction=chosen;desired=choices[j]
            view_action = None
            if view_candidate is not None and j == view_candidate[1]:
                view_action = 'brake_and_turn'
            elif holding_view and not np.any(desired):
                view_action = 'hold_position'
            yielded=bool(person_rejected_motion and not np.any(desired))
            if not yielded and baseline and not np.any(np.abs(desired)>1e-9):
                unblocked=min((k for k in baseline if k not in rejected_indices),key=baseline.__getitem__)
                yielded=bool(np.any(np.abs(choices[unblocked])>1e-9) and baseline[unblocked]<baseline[j]-1e-9)
            # Replan a temporary connector that keeps ranking a stop first.
            # For translation with usable moving candidates, start the search
            # during deceleration if there is no active pedestrian scoring.
            same_action=adoption!='new_route' and not advanced
            replan_during_braking=(joined=='translation_connection' and timed is None and short_people is None and
                                   not holding_view and bool(np.any(choices[:,0])))
            if (joined in ('translation_connection','rotation_anchor_connection') and same_action and
                    (stopped or replan_during_braking) and
                    not (at_goal or approach_brake or yielded or rejects) and not np.any(desired) and
                    self.previous is not None and not np.any(self.previous)):
                raise ValueError('reference_join_stalled_at_rest')
            cusp_needs_motion = ((short_cusp and not at_cusp) or (at_cusp and abs(cusp_turn) > yaw_tol)
                or (cusp_stop and out.get('section_handoff',{}).get('status')=='preparing'))
            cusp_stalled = (cusp_needs_motion and settled and not (yielded or rejects) and
                (pending is None or actual_pending[1]==0.) and not np.any(desired))
            if cusp_stalled and self._cusp_stalled and same_action:
                raise ValueError('reference_join_cusp_stalled_at_rest')
            self._cusp_stalled=cusp_stalled
            self.previous=desired.copy()
            # Prediction starts now; input_binding separately retains both source times.
            points[:,0]+=age
            result=dict(status='control_ready',reason=None,control_mode='dwa',request=copy.deepcopy(request),request_binding=fingerprint(request),
                configuration_binding=self.configuration_binding,context_binding=context_binding(request,scene,self.asset),
                input_binding=dict(scene=scene.record['input_fingerprint'],as_of=feedback['stamp_s'],geometry_as_of=scene.record['as_of'],
                    frame_id=scene.record['frame_id'],clock_domain=clock_domain,feedback_source_binding=feedback.get('source_binding',fingerprint(feedback))),
                local_goal=dict(pose=goal.tolist(),actual_goal=final_section and not adjusted,
                    goal_behavior=request.get('goal_behavior','pass_through')),
                trajectory=dict(points=points.tolist(),frame_id=scene.record['frame_id'],initialization='dwa',people_check=prediction,
                    candidate_velocity=dict(linear_x_mps=float(desired[0]),angular_z_rps=float(desired[1]),executable=False)),
                reference_binding=reference['binding'],
                **counts,
                timing_ms=dict(total=(time.perf_counter()-began)*1000),executable=False,task_completed=False)
            result['certification']=dict(certification,**budget.summary())
            if bounded_drift is not None:
                result['progress_before_bounded_drift']=bounded_drift
                out['progress_before_bounded_drift']=bounded_drift
            if yielded:result['yielding_to_person']=True
            if view_action is not None:
                result['person_observation_action'] = view_action
                out['person_observation_action'] = view_action
            if timed is not None:
                pace=paces[j]
                selection=dict(offset_m=pace.offset_m,speed_mps=pace.speed_mps,horizon_s=float(risk_time[-1]),
                               ranking='shared_timed_people_cpu',continuation_screen_clear=bool(continuation_clear[j]),
                               initial_turn_s=pace.turn_s)
                result['people_trajectory']=selection
                out['people_trajectory']=selection
            result['result_binding']=fingerprint(result)
            if not budget.check():raise ValueError(budget.reason)
            if view_action == 'brake_and_turn':
                self._lidar_view_hold = view_key, reference_yaw
            elif view_action != 'hold_position':
                self._lidar_view_hold = None
            # A rejected join or sweep must not move the route cursor.
            self._section,self._progress,self._section_prefix=section,section_progress,section_prefix
            self._cusp_yaw=align_cusp
            self._linear_brake_key,self._terminal_yaw=linear_brake_key,terminal_yaw
            retained_span=self._people_plan[2] if bypassing and separation>pos_tol else 0.
            selected_span=1.5*span if timed is not None and paces[j].offset_m!=0. else 0.
            self._people_plan=(people_key,paces[j],max(selected_span,retained_span),desired.copy(),now) if timed is not None else None
            if section_handoff:
                out['section_handoff']['status']='joined'
            self.result=result
            out.update(status='candidate',reason=None,velocity=desired.tolist(),trajectory_as_of=feedback['stamp_s'],
                trajectory_binding=result['result_binding'],source_scene_binding=scene.record['input_fingerprint'],
                reference_binding=reference['binding'],reference_as_of=reference['as_of'],continuation=False)
            if yielded:out['yielding_to_person']=True
            out['verified_path_index']=int(self._route_indices[verified_index])
        except (ValueError,KeyError,TypeError,RuntimeError) as error:
            out.update(reason=str(error),velocity=[0.,0.],valid_candidates=0);self.previous=None
            self._people_plan=None
            self._cusp_stalled=False
            if join_budget_failed or str(error).startswith('reference_join_'):
                out.update(reference_replan_required=True,reference_binding=reference['binding'])
        if budget is not None:
            out['unattempted_candidates']=len(results)-out.get('certification_attempts',0)
            out['certification']=dict(certification,**budget.summary())
        out['compute_ms']=(time.perf_counter()-began)*1000
        return out
