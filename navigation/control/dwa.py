"""Bounded velocity sampling with causal inputs and finite-horizon checks.

Uses the dynamic-window formulation of Fox/Burgard/Thrun (1997) and ROS Noetic
sampling/early rejection semantics; no ROS plugin, optimizer or second tracker.
"""
import copy
from dataclasses import replace
import hashlib
from pathlib import Path
import time
import numpy as np
from numba import njit
from perception.environment.context import fingerprint
from perception.environment.footprint_evidence import prepare_footprint_evidence
from navigation import DEFAULT_PEDESTRIAN_POLICY, PEDESTRIAN_POLICIES
from navigation.kinematics import (advance,bound_target,minimum_turning_radius,motion_rates,velocity_step,
    turning_residual,ramp_path,stopping_time,stopping_travel,velocity_window,constant_targets,warm_kinematics)
from navigation.planning.continuity import check_reference,local_goal,context_binding
from navigation.planning.collision import SweepChecker,CertificationBudget
from navigation.planning.curvature import motion_valid,reconnect_paths
from navigation.planning.footprint import footprint_status,swept_check,wrap,goal_geometry
from navigation.planning.inputs import scene_status,request_status,validate_grid
from navigation.planning.map_keepout import local_segments,sweep_hits_segments
from navigation.planning.mapped_footprint import FootprintView
from navigation.planning.motion import interpolate_courses,interpolate_se2,motion_uncertainty_margin,warm_interpolation
from navigation.planning.near_people import NearPeopleMemory
from navigation.safety.guard import predicted_trajectory
from navigation.planning.people import PeopleModel,social_groups
from navigation.planning.rollout import (distinct_reference_indices,project_action,reference_actions,
    segments,project_progress,shared_suffix,warm_progress_projection)
from navigation.planning.planner import se2,transform_poses
from .config import load_control_section
from .transit import Transit, warm_transit
from .speed_zones import ramp_limit
from .tracking import feedback_valid, fixed_follow_stop, goal_tolerances, load_config as tracking_config


def _validate_settings(settings, shared):
    fields = {'motion_horizon_s', 'people_risk_horizon_s', 'transit_turn_min_gain',
              'transit_scale_m', 'transit_decay_s', 'transit_risk_weight'}
    actual = {key for key in settings if key.startswith(('motion_', 'people_', 'transit_'))}
    if actual != fields:
        raise ValueError(f'Invalid DWA pedestrian settings (missing or unknown): {sorted(fields ^ actual)}')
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
    if any(not shared['prediction_s'] <= settings[key] <= 6.
           for key in ('motion_horizon_s', 'people_risk_horizon_s')):
        raise ValueError('DWA motion and pedestrian risk horizons must be between prediction_s and 6 s')
    return settings


def load_config(path=None):
    from navigation.safety.config import load_safety_config
    return _validate_settings(load_control_section('dwa', path), load_safety_config())


def _timed_points(times, courses):
    """Pack surviving trajectories as [candidate, sample, (t, x, y, yaw)]."""
    points = np.empty((*courses.shape[:2], 4))
    points[:, :, 0] = times
    points[:, :, 1:] = courses
    return points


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
                     progress, transition, cruise_speed, minimum_speed, gear, settings, *, exit_state=None):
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
    if exit_state is None:
        # Device ranking keeps the prefix on the GPU.
        pose = np.broadcast_to(start, (len(choices), 3))
        rates = np.broadcast_to(initial, choices.shape)
        for _ in range(count):
            after = velocity_step(rates, choices, motion, step)
            pose = advance(pose, (rates + after) / 2., step)
            rates = after
    else:
        pose, rates = exit_state
    distance, _, _ = project_progress(pose[:, :2], path, local_segments)
    preview_start = distance
    ref_yaw = np.interp(distance, arc, yaw)
    curve_end = progress + entry + span
    turn_speed = min(cruise_speed, max(minimum_speed, cap))
    costs = np.zeros(len(choices))
    for _ in range(steps):
        index = np.minimum(np.searchsorted(arc[1:], distance, side='right'), len(curvature) - 1)
        error = wrap(ref_yaw - pose[:, 2])
        desired_yaw = curvature[index] * abs(rates[:, 0]) + error / horizon
        speed = np.where(distance < curve_end, turn_speed, cruise_speed)
        target = bound_target(np.c_[gear * speed, np.where(distance < arc[-1], desired_yaw, 0.)], motion)
        after = velocity_step(rates, target, motion, step)
        pose = advance(pose, (rates + after) / 2., step)
        rates = after
        distance, offset, _ = project_progress(pose[:, :2], path, local_segments)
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
    poses, rates, travel = constant_targets(start, velocity, targets, steps, motion)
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
    # A startup ramp can make every nonzero target indistinguishable over
    # two short rollouts. Compare through buildup, bounded by the stop angle.
    buildup = reversal_time + max(0., targets.max() - aligned_rate) / acceleration
    duration = horizon + max(horizon, buildup)
    gain = np.minimum(remaining, advance_angle(duration, targets) - first)
    return -settings['heading_weight'] * np.where(accelerating, gain, 0.)


@njit(cache=True, nogil=True)
def _probe_grid(poses, probes, x0, y0, resolution, cells, c, s):
    rows, cols = cells.shape
    mask = np.ones(len(poses), np.bool_)
    for i in range(len(poses)):
        for j in range(len(probes)):
            x, y = probes[j, 0], probes[j, 1]
            u = int(np.floor((poses[i, 0] + c[i] * x - s[i] * y - x0) / resolution))
            v = int(np.floor((poses[i, 1] + s[i] * x + c[i] * y - y0) / resolution))
            if not (0 <= u < cols and 0 <= v < rows) or cells[v, u] != 0:
                mask[i] = False
                break
    return mask


class DwaController:
    def __init__(self,planning,motion,geometry,*,asset=None,settings=None,device_batch=None):
        geometry=geometry.motion_frame
        self.device_batch=device_batch
        self.diagnostics=False
        self.planning=copy.deepcopy(planning);self.motion=copy.deepcopy(motion);self.geometry=geometry;self.asset=asset
        self.goal_settings=tracking_config()
        self.pedestrian_policy = DEFAULT_PEDESTRIAN_POLICY
        self.policy_epoch = 0
        from navigation.safety.config import load_safety_config
        self.safety_settings=load_safety_config()
        self.execution_settings=load_safety_config(navigation_execution=True)
        self.settings = _validate_settings(
            load_control_section('dwa') if settings is None else copy.deepcopy(settings), self.safety_settings)
        self.sweep=SweepChecker(motion.get('collision_backend','cpu'),motion.get('collision_library'))
        self.sweep.metrics=None if device_batch is None else device_batch.metrics
        sources=[Path(__file__),Path(__file__).with_name('speed_zones.py'),
            Path(__file__).with_name('transit.py'),Path(__file__).with_name('interaction.py'),
            Path(__file__).parents[1]/'kinematics.py',Path(__file__).parents[1]/'safety/guard.py',
            Path(__file__).parents[1]/'planning/map_keepout.py',
            Path(__file__).parents[1]/'planning/collision.py',Path(__file__).parents[1]/'planning/footprint.py',
            Path(__file__).parents[1]/'planning/mapped_footprint.py',
            Path(__file__).parents[2]/'perception/environment/footprint_evidence.py',
            Path(__file__).parents[1]/'planning/curvature.py',Path(__file__).parents[1]/'planning/rollout.py',
            Path(__file__).parents[1]/'planning/motion.py',
            Path(__file__).parents[1]/'planning/people.py',
            Path(__file__).parents[1]/'planning/near_people.py',
            Path(__file__).parents[1]/'planning/rolling.py']
        if self.sweep.backend=='cuda':sources.append(Path(self.sweep.library))
        if device_batch is not None:
            sources.append(Path(__file__).with_name('device.py'))
            if device_batch.ranking_enabled:sources.append(Path(device_batch.library))
        self.backend_binding={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
        self.configuration_binding=fingerprint([self.planning,self.motion,self.settings,self.goal_settings,self.safety_settings,self.execution_settings,
            geometry.footprint.tolist(),geometry.base_from_lidar.tolist(),self.backend_binding,
            [np.asarray(p).tolist() for p in getattr(asset,'ramp_polygons',())]])
        self._near_people=NearPeopleMemory(geometry,motion,self.planning['people'])
        self._probe_key = None
        warm_kinematics(self.motion)
        warm_interpolation()
        warm_transit(self.motion, self.settings)
        for cells in (np.zeros((2, 2), np.int8), np.zeros((2, 4), np.int8)[:, ::2]):
            cells.flags.writeable = False
            _probe_grid(np.zeros((1, 3)), np.zeros((1, 2)), 0., 0., .1, cells, np.ones(1), np.zeros(1))
        self.sweep.warmup();warm_progress_projection();self.clear()

    def clear(self,*,keep_progress=False):
        self.previous=None;self.result=None
        if not keep_progress:
            self._path_key=None;self._route=None;self._route_pose=None;self._progress=0.;self._section=0
            self._section_prefix=0.
        self._linear_brake_key=None
        self._terminal_yaw=False
        self._cusp_yaw=False
        self._cusp_stalled=False
        self._people_plan=None
        self._encounter=None

    def set_pedestrian_policy(self, mode):
        if mode not in PEDESTRIAN_POLICIES:
            raise ValueError('invalid_pedestrian_policy')
        if self.pedestrian_policy != mode:
            self.pedestrian_policy = mode
            self.policy_epoch += 1
            self._people_plan = None
            self._encounter = None
        return self.policy_epoch

    def _adopt_route(self,reference):
        result=reference['result']
        if not np.array_equal(result.get('motion_center_xy_m',[0.,0.]), self.geometry.base.motion_center_xy_m):
            raise ValueError('reference_motion_center_mismatch')
        path,direction,cuts=reference_actions(result['path'])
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
        # A verified splice may discard completed sections and renumber
        # the current one. Carry only memory for that same action.
        if adoption=='retained_route' and section!=self._section:
            key=(context,self._section)
            if self._encounter and self._encounter[0]==key:
                self._encounter=((context,section),self._encounter[1])
            if self._people_plan and self._people_plan[0]==key:
                self._people_plan=((context,section),*self._people_plan[1:])
        self._section=section;self._progress=progress;self._section_prefix=prefix
        if adoption=='new_route':self._cusp_yaw=False
        self._route=(context,source,origin,reference['as_of'],path,direction,cuts)
        self._route_indices=distinct_reference_indices(result['path'])
        self._path_key=(context,source)
        return adoption

    def _reference_join(self,start,initial,raw_velocity,path,action,projection,certify,check_pose,*,terminal=False,
                        rotation_rejoin=False, continuing=False):
        i,fraction,_,target=projection
        tolerance=self.goal_settings['goal_position_tolerance_m']
        distance=np.linalg.norm(start[:2]-target[:2]);angle=abs(wrap(start[2]-target[2]))
        rotation_distance=.25 if rotation_rejoin else tolerance
        rotation_angle=.4 if rotation_rejoin else self.goal_settings['goal_yaw_tolerance_rad']
        if abs(action)==2 and distance<=rotation_distance and angle<=rotation_angle:
            if distance<1e-6:return path,action,'on_reference'
            shifted=path.copy();shifted[:,:2]=start[:2]
            # Include the projected heading so a small entry error cannot
            # reverse the certified sweep across the +/- pi boundary.
            remaining=np.vstack([start,[*start[:2],target[2]],shifted[i+1:]])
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
        if continuing and abs(action)==1 and initial[0]*action>0:
            # Keep an established translation across a small lateral excursion
            # within the existing heading cone. Always sweep the full gap.
            lookahead=self.settings['lookahead_m']
            moving_limit=max(.25,min(.35,lookahead*np.sin(.4)))
            # Tighten over the outer half of the terminal section. A hard
            # step here can create a one-tick, high-curvature connector.
            if terminal:
                remaining=np.linalg.norm(path[-1,:2]-target[:2])
                blend=np.clip(remaining/lookahead-1.,0.,1.)
                projection_limit=tolerance+blend*(moving_limit-tolerance)
            else:
                projection_limit=moving_limit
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
        return PeopleModel.for_scene(scene, self.planning['people'])

    def observe_people(self,scene,*,now,clock_domain):
        reason=scene_status(scene,now,clock_domain,self.planning,check_navigation=False)
        if reason:raise ValueError(reason)
        contact = scene.verify_navigation(now=now, asset=self.asset, check_asset=True)
        validate_grid(scene.geometry)
        model=self._model(scene)
        if model.status=='invalid' or model.status=='missing' and model.config['required']:raise ValueError(model.reason)
        return model, self._near_people.observe(scene,model,now=now), contact

    def _coarse_free_poses(self,poses,grid,footprint=None):
        """Screen one or more courses; free probes still need a full sweep."""
        p = np.ascontiguousarray(poses, dtype=float).reshape(-1, 3)
        fp = self.geometry.footprint if footprint is None else footprint
        cells = grid.layers['occupancy'].view()
        cells.flags.writeable = False
        mask = _probe_grid(p, fp.copy(), *map(float, grid.metadata['origin_xy']),
                           float(grid.metadata['resolution']), cells, np.cos(p[:, 2]), np.sin(p[:, 2]))
        return mask.reshape(poses.shape[:-1])

    def _course_probes(self, footprint, resolution, margin):
        key = footprint.tobytes(), resolution, margin
        if key != self._probe_key:
            edge = np.roll(footprint, -1, axis=0) - footprint
            length = np.linalg.norm(edge, axis=1)
            divisions = max(1, int(np.ceil(max(length) / resolution)))
            boundary = footprint[:, None, :] + edge[:, None, :] * np.linspace(0., 1., divisions, endpoint=False)[None, :, None]
            probes = np.vstack((boundary.reshape(-1, 2), np.mean(footprint, axis=0)))
            orientation = np.sign(np.sum(footprint[:, 0] * edge[:, 1] - footprint[:, 1] * edge[:, 0]))
            normal = orientation * np.c_[edge[:, 1], -edge[:, 0]] / length[:, None]
            border = (boundary + margin * normal[:, None, :]).reshape(-1, 2)
            self._probes = probes, border
            self._probe_key = key
        return self._probes

    def _terminal_approach_targets(self,start,initial,choices,goal,gear,distance,response,pos_tol,yaw_tol):
        """Pair existing linear targets with a heading correction reachable by the prediction."""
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
        # A short rollout can end before the actuator even reaches its minimum.
        # Offer a sustainable setpoint but simulate acceleration from measured speed.
        if floor and np.sign(error)*initial[1]>=0. and abs(error)>yaw_tol:
            limit=_angular_stop_limit(error,yaw_tol,self.motion,response)
            launch=min(limit,max(floor,abs(initial[1]))+motion_rates(self.motion)[-2]*horizon)
            angles=np.minimum(limit,np.maximum(angles,np.minimum(abs(targets[:,1]),launch)))
        return np.c_[values,np.sign(error)*angles][angles>max(1e-9,floor-1e-9)]

    def _terminal_braking(self,start,initial,raw,goal,dt,braking_lookahead,stop_travel,pos_tol,yaw_tol):
        """Keep a heading correction only if it preserves the positional stop."""
        error=wrap(goal[2]-start[2])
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
        base_goal=self.geometry.to_base(goal)
        for stopped_poses in (ends,raw_ends):
            position_error=np.linalg.norm(self.geometry.to_base(stopped_poses)[:,:2]-base_goal[:2],axis=1)
            allowed &= position_error<=max(pos_tol,position_error[0])+1e-9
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

    def command(self, request, scene, feedback, reference, *, now, clock_domain, dt=.1, pending=None):
        """Run one control period. Route progress changes only after certification."""
        return _ControlStep(self, request, scene, feedback, reference, now, clock_domain, dt, pending).run()


class _ControlStep:
    """Scratch state shared by the stages of a single DWA decision."""

    def __init__(self, controller, request, scene, feedback, reference, now, clock_domain, dt, pending):
        self.began = time.perf_counter()
        self.controller = controller
        self.motion, self.geometry = controller.motion, goal_geometry(controller.geometry,request)
        self.settings = controller.settings
        self.planning = controller.planning
        self.goal_settings, self.safety_settings = controller.goal_settings, controller.safety_settings
        self.request, self.scene, self.feedback, self.reference = request, scene, feedback, reference
        self.now, self.clock_domain, self.dt, self.pending = now, clock_domain, dt, pending
        self.budget = None
        self.pending_encounter = None
        self.join_budget_failed = False
        self.results = []
        self.certification = dict(cpu_fallbacks=0, reused_segments=0, gpu_refinement_batches=0, gpu_refinement_enclosures=0)
        self.out = dict(
            status='unavailable',
            reason=None,
            velocity=[0.0, 0.0],
            control_mode='dwa',
            executable=False,
            request_binding=fingerprint(request),
            scene_binding=scene.record['input_fingerprint'],
        )

    def run(self):
        self.controller.result = None
        try:
            self.prepare()
            self.project_route()
            self.join_reference()

            self.sample_motion()
            self.filter_targets()
            self.add_people_candidates()

            self.rollout()
            self.score()
            selected = self.certify()
            self.commit(*selected)
        except (ValueError, KeyError, TypeError, RuntimeError) as error:
            self.out.update(reason=str(error), velocity=[0.0, 0.0], valid_candidates=0)
            self.controller.previous = None
            self.controller._people_plan = None
            self.controller._encounter = None
            self.controller._cusp_stalled = False
            if self.join_budget_failed or str(error).startswith('reference_join_'):
                self.out.update(reference_replan_required=True, reference_binding=self.reference['binding'])
        if self.budget is not None:
            self.out['unattempted_candidates'] = len(self.results) - self.out.get('certification_attempts', 0)
            self.out['certification'] = dict(self.certification, **self.budget.summary())
        self.out['compute_ms'] = (time.perf_counter() - self.began) * 1000
        return self.out

    def ensure_budget(self):
        if self.budget is None:
            certification_start = time.perf_counter()
            self.budget = CertificationBudget(
                min(self.began + self.settings['max_compute_s'], certification_start + self.settings['certification_budget_s']),
                self.settings['certification_max_checks'],
            )

    def sweep(self, poses, margin, *, cpu_only=False):
        search_issue = None
        if self.request.get('search_bounds') is not None:
            from navigation.search import bounds_status

            search_issue = bounds_status(
                self.request,
                self.scene,
                self.controller.asset,
                self.planning,
                poses,
                margin=max(0.0, margin - self.planning['safety_margin_m']),
                geometry=self.geometry,
            )
        if search_issue:
            check = dict(status='outside_search_bounds', reason=search_issue)
        elif sweep_hits_segments(self.keepout, self.geometry, poses, margin):
            check = dict(status='occupied')
        elif cpu_only:
            check = swept_check(
                self.grid,
                self.geometry,
                poses,
                margin,
                self.safety_settings['max_sweep_samples'],
                prefix=False,
                budget=self.budget,
                polygon_check=self.prediction_view.check,
            )
        else:
            check = self.controller.sweep.check(
                self.grid,
                self.geometry,
                poses,
                margin,
                self.safety_settings['max_sweep_samples'],
                binding=self.binding,
                budget=self.budget,
                polygon_check=self.prediction_view.check,
            )
        _record_sweep(self.certification, check)
        if not self.budget.check():
            raise ValueError(self.budget.reason)
        return check

    def prepare(self):
        if not 0 < self.dt <= 0.2:
            raise ValueError('invalid_control_period')
        self.model, self.near_people, contact_grid = self.controller.observe_people(self.scene, now=self.now, clock_domain=self.clock_domain)
        self.pedestrians = self.near_people.ranking_model(self.model)
        if self.near_people.records:
            self.out['near_people'] = self.near_people.summary()
        reason = request_status(self.request, self.scene, self.now, self.clock_domain)
        if reason:
            raise ValueError(reason)
        if self.request.get('goal_behavior', 'pass_through') not in ('stop', 'pass_through'):
            raise ValueError('invalid_goal_behavior')
        if self.request.get('motion_intent', 'forward_preferred') != 'forward_preferred':
            raise ValueError('reverse_or_unknown_intent_not_supported')
        if not feedback_valid(self.feedback, self.scene, self.now, self.clock_domain, self.goal_settings['feedback_max_age_s']):
            raise ValueError('feedback_invalid')
        if self.geometry.base is not self.geometry:
            self.feedback = dict(self.feedback, pose=self.geometry.from_base(self.feedback['pose']).tolist(),
                                 source_binding=self.feedback.get('source_binding') or fingerprint(self.feedback))
        if self.reference is None:
            raise ValueError('waiting_for_background_reference')
        check_reference(self.reference, self.request, self.scene, self.controller.asset, self.settings['reference_max_age_s'])
        self.out['reference_binding'] = self.reference['binding']
        self.velocity = np.asarray(self.feedback['velocity'], float)
        self.age = self.now - self.feedback['stamp_s']
        self.raw_velocity = np.asarray(self.feedback.get('velocity_raw', self.velocity), float)
        if self.raw_velocity.shape != (2,) or not np.isfinite(self.raw_velocity).all():
            raise ValueError('raw_feedback_invalid')
        # Preserve a signed observation even when the pose estimator
        # published zero under its stationary noise envelope.
        signed_stationary = (
            self.velocity[0] == 0.0 and self.raw_velocity[0] != 0.0 and bool(self.feedback.get('stationary_evidence'))
        )
        measured = (
            self.raw_velocity
            if signed_stationary or (self.raw_velocity[0] < self.velocity[0] and self.raw_velocity[0] < 0.0)
            else self.velocity
        )
        reverse = (
            self.motion['max_reverse_mps'] * self.motion['max_initial_profile_ratio']
            if self.motion['allow_reverse']
            else self.motion['reverse_tolerance_mps']
        )
        if (
            measured[0] < -reverse
            or max(measured[0], self.velocity[0]) > self.motion['max_forward_mps'] * self.motion['max_initial_profile_ratio']
            or max(abs(measured[1]), abs(self.velocity[1]))
            > self.motion['max_angular_rps'] * self.motion['max_initial_profile_ratio']
            or min(turning_residual(measured, self.motion), turning_residual(self.velocity, self.motion)) < -1e-7
        ):
            raise ValueError('feedback_outside_motion_model')
        self.out['navigation_geometry'] = self.scene.geometry.metadata.get('navigation_fusion')
        evidence = prepare_footprint_evidence(self.scene, self.controller.asset)
        contact = FootprintView(contact_grid, self.scene.geometry, evidence, self.model.observed_objects if evidence else ())
        if (
            footprint_status(
                contact_grid, self.geometry, self.feedback['pose'], self.planning['safety_margin_m'], polygon_check=contact.check
            )
            != 'free'
        ):
            raise ValueError('current_footprint_not_free')
        self.grid, self.binding, self.dynamic = self.model.navigation_grid(self.scene)
        self.groups, _ = social_groups(self.request, self.scene, self.model)
        self.prediction_view = FootprintView(self.grid, self.scene.geometry, evidence, self.dynamic.get('fallback_circles', ()))
        self.keepout = local_segments(self.request, self.scene, self.controller.asset, self.geometry, self.planning, now=self.now)
        self.actual_pending = measured if self.pending is None else np.asarray(self.pending, float)
        self.aged, self.initial = ramp_path(
            self.feedback['pose'], measured, self.actual_pending, self.motion, self.age, self.settings['sample_s'], timed=True
        )
        if self.keepout:
            margin = self.planning['safety_margin_m'] + motion_uncertainty_margin(self.feedback, self.geometry, self.age)
            if sweep_hits_segments(self.keepout, self.geometry, self.aged[:, 1:], margin):
                raise ValueError('motion_sweep_map_keepout_segment')
        self.start = self.aged[-1, 1:]
        self.ramp = ramp_limit(
            self.controller.asset,
            self.scene,
            self.geometry,
            self.feedback['pose'],
            self.motion,
            self.planning,
            self.now,
            self.age + max(self.dt, self.safety_settings['feedback_max_age_s']) + self.safety_settings['braking_response_s'],
            self.safety_settings['ramp_speed_mps'],
        )
        self.ramp_active = False
        if self.ramp is not None:
            # Do not suppress pedestrian maneuvers elsewhere on a map containing a ramp.
            self.ramp_active = self.ramp[0] <= 1e-9 or self.ramp[1] < max(
                self.motion['max_forward_mps'], self.motion['max_reverse_mps'] if self.motion['allow_reverse'] else 0.
            )
            self.out['ramp_speed'] = dict(
                active=self.ramp_active,
                footprint_clearance_m=self.ramp[0], command_limit_mps=self.ramp[1], observed_linear_mps=float(self.velocity[0])
            )

    def project_route(self):
        self.changed = (self.reference['context_binding'], self.reference['result']['result_binding']) != self.controller._path_key
        self.adoption = self.controller._adopt_route(self.reference) if self.changed else 'same_reference'
        self.path, self.direction, cuts = self.controller._route[-3:]
        if self.request['mode'] == 'mapped':
            world = np.asarray(self.scene.record['localization']['world_from_lidar'])
            map_transform = se2(self.geometry.pose(world)) @ np.linalg.inv(
                se2(self.geometry.pose(np.asarray(self.scene.record['prior']['map_from_local']) @ world))
            )
            self.path = transform_poses(self.path, map_transform)
        self.final_section = self.reference['result'].get('rolling_final', True)
        self.adjusted = (self.reference['result'].get('follow_goal_adjustment') or {}).get('selected_goal') is not None
        terminal_axes = 3 if self.final_section and 'follow_face_distance_m' in self.request else 2
        self.terminal = self.path[-1, :terminal_axes].copy() if self.adjusted or not self.final_section else None
        self.goal = (self.terminal if self.terminal is not None else
                     local_goal(self.request, self.scene, self.geometry, self.controller.asset, self.planning))
        self.base_goal = self.geometry.to_base(self.goal if len(self.goal) == 3 else
                                               np.r_[self.goal, self.start[2]])[:len(self.goal)]
        self.base_distance = np.linalg.norm(self.geometry.to_base(self.start)[:2] - self.base_goal[:2])
        self.section, self.section_progress, self.section_prefix = (
            self.controller._section,
            self.controller._progress,
            self.controller._section_prefix,
        )
        self.lo, self.hi = cuts[self.section : self.section + 2]
        self.action = self.direction[self.lo]
        self.section_path = self.path[self.lo : self.hi + 1]
        if self.adoption == 'new_route' or self.controller._route_pose is None:
            traveled = max(0.0, self.now - self.reference['as_of']) * self.motion['max_forward_mps']
        else:
            traveled = np.linalg.norm(self.start[:2] - self.controller._route_pose)
        self.controller._route_pose = self.start[:2].copy()
        window = min(self.settings['path_window_m'], 0.25 + traveled)
        self.projection = project_action(
            self.start,
            self.section_path,
            self.action,
            lower=max(0.0, self.section_progress - 0.2),
            upper=self.section_progress + window,
        )
        self.pos_tol = self.goal_settings['goal_position_tolerance_m']
        self.yaw_tol = self.goal_settings['goal_yaw_tolerance_rad']
        cusp = self.path[self.hi]
        self.projected = self.projection[3]
        action_length = _action_length(self.section_path, self.action)
        stop_tolerance = self.yaw_tol if abs(self.action) == 2 else self.pos_tol
        self.reverse_evidence = self.feedback.get('reverse_motion_evidence') is True
        self.forward_evidence = self.feedback.get('forward_motion_evidence') is True
        self.recent_direction = self.feedback.get('recent_longitudinal_direction')
        self.observed_translation = self.reverse_evidence or self.forward_evidence
        self.linear_stopped = (
            max(abs(self.velocity[0]), abs(self.raw_velocity[0]), abs(self.initial[0])) <= self.goal_settings['stopped_linear_mps']
        )
        self.stopped = (
            self.linear_stopped
            and max(abs(self.velocity[1]), abs(self.raw_velocity[1]), abs(self.initial[1]))
            <= self.goal_settings['stopped_angular_rps']
        )
        cusp_distance = np.linalg.norm(self.start[:2] - cusp[:2])
        self.at_cusp = (
            self.hi < len(self.direction)
            and cusp_distance <= self.pos_tol
            and self.projection[2] >= max((action_length - self.section_prefix) / 2, action_length - stop_tolerance)
        )
        self.cusp_turn = wrap(cusp[2] - self.start[2])
        cusp_linear_ready = (
            self.linear_stopped and not self.observed_translation and (self.pending is None or self.actual_pending[0] == 0.0)
        )
        cusp_yaw_ready = abs(self.cusp_turn) <= self.yaw_tol and (self.pending is None or self.actual_pending[1] == 0.0)
        continuous_rotation = abs(self.action) == 2 and self.hi < len(self.direction) and self.direction[self.hi] == self.action
        self.settled = (
            self.stopped
            and cusp_linear_ready
            and (bool(self.feedback.get('stationary_evidence')) or not (np.any(self.velocity) or np.any(self.raw_velocity)))
        )
        self.braking_lookahead = self.safety_settings['braking_response_s'] + self.dt
        self.stop_travel = stopping_travel([self.initial, self.raw_velocity], self.motion, self.braking_lookahead)
        # A zero-linear command brakes residual translation during the turn.
        # Bound that travel separately from the stricter gear-change stop.
        self.pivot_ready = (
            (self.pending is None or self.actual_pending[0] == 0.)
            and np.max(abs(self.stop_travel[:, 0])) <= self.pos_tol
        )
        next_projection = None
        align_outgoing = False
        self.section_handoff = False
        self.waypoint = self.reference['result'].get('rolling_prefetched_waypoint_index')
        if self.hi < len(self.direction) and not continuous_rotation:
            next_end = cuts[self.section + 2]
            strict_waypoint = (
                self.waypoint is not None
                and self.controller._route_indices[self.lo] <= self.waypoint <= self.controller._route_indices[next_end]
            )
            next_rotation = abs(self.direction[self.hi]) == 2
            # Keep the original anchor for a terminal rotation or an explicit waypoint.
            strict_anchor = strict_waypoint or (next_rotation and not np.any(np.abs(self.direction[next_end:]) == 1))
            handoff_span = self.pos_tol if strict_anchor else 0.25  # Same local corridor used to rejoin a translation.
            stop_distance = abs(self.stop_travel[0, 0])
            # A rolling splice may trim most of the incoming action. Measure
            # its midpoint on the original action, not on the remaining stub.
            midpoint = max(0., (action_length - self.section_prefix) / 2.)
            if cusp_distance <= handoff_span + stop_distance and self.projection[2] >= max(
                midpoint, action_length - handoff_span - stop_distance
            ):
                ready = self.settled and (self.pending is None or self.actual_pending[1] == 0.0)
                handoff_pose = self.start if ready else advance(self.start, self.stop_travel[0], 1.0)
                outgoing = self.path[self.hi : next_end + 1]
                next_projection = project_action(handoff_pose, outgoing, self.direction[self.hi], upper=handoff_span)
                join_distance = np.linalg.norm(handoff_pose[:2] - next_projection[3][:2])
                # A stopped gear change can rejoin the outgoing tangent here.
                # Don't commit to a tiny translation connector across a large
                # heading gap, or drive back to an arbitrary turning point.
                if (not strict_anchor and not next_rotation and abs(self.action) == 1
                        and self.pivot_ready and cusp_distance <= handoff_span
                        and join_distance <= handoff_span and self.motion.get('allow_in_place_rotation', False)):
                    outgoing_turn = wrap(next_projection[3][2] - self.start[2])
                    align_outgoing = abs(outgoing_turn) > .4 or (self.controller._cusp_yaw and not ready)
                    if align_outgoing:
                        self.cusp_turn = outgoing_turn
                self.section_handoff = (
                    ready
                    and not align_outgoing
                    and cusp_distance <= handoff_span
                    and (not strict_anchor or self.at_cusp and cusp_yaw_ready)
                    and join_distance <= handoff_span
                )
                self.out['section_handoff'] = dict(
                    status='checking' if self.section_handoff else 'preparing',
                    next_section=self.section + 1,
                    next_direction=int(self.direction[self.hi]),
                    join_distance_m=float(join_distance),
                )
        needs_cusp_yaw = abs(self.cusp_turn) > self.yaw_tol
        entering_rotation = self.at_cusp and abs(self.action) == 1 and abs(self.direction[self.hi]) == 2
        enter_alignment = self.at_cusp and (self.pivot_ready if entering_rotation else cusp_linear_ready) and needs_cusp_yaw
        keep_alignment = self.controller._cusp_yaw and cusp_distance <= 1.25 * self.pos_tol and (self.at_cusp or needs_cusp_yaw)
        self.align_cusp = (
            self.hi < len(self.direction)
            and abs(self.action) == 1
            and self.motion.get('allow_in_place_rotation', False)
            and (align_outgoing or enter_alignment or keep_alignment)
        )
        self.advanced = self.section_handoff
        if self.at_cusp and abs(self.cusp_turn) <= self.yaw_tol:
            if continuous_rotation or entering_rotation:
                self.advanced |= self.pivot_ready
            elif abs(self.action) == 2 and abs(self.direction[self.hi]) == 1:
                # Start the next translation while yaw settles only if braking
                # still leaves the chair aligned with the outgoing tangent.
                self.advanced |= cusp_linear_ready and (
                    self.pending is None or self.actual_pending[1] == 0.
                ) and np.max(abs(self.cusp_turn - self.stop_travel[:, 1])) <= self.yaw_tol
            else:
                self.advanced |= cusp_linear_ready and cusp_yaw_ready and self.stopped
        if self.advanced:
            self.section += 1
            self.section_progress = self.section_prefix = 0.0
            self.align_cusp = False
            self.lo, self.hi = cuts[self.section : self.section + 2]
            self.action = self.direction[self.lo]
            self.section_path = self.path[self.lo : self.hi + 1]
            action_length = _action_length(self.section_path, self.action)
            stop_tolerance = self.yaw_tol if abs(self.action) == 2 else self.pos_tol
            self.projection = (
                next_projection
                if self.section_handoff
                else project_action(self.start, self.section_path, self.action, upper=window)
            )
            self.projected = self.projection[3]
            self.changed = True
            self.cusp_turn = wrap(self.path[self.hi, 2] - self.start[2])
            self.at_cusp = (
                self.hi < len(self.direction)
                and np.linalg.norm(self.start[:2] - self.path[self.hi, :2]) <= self.pos_tol
                and self.projection[2] >= max(action_length / 2, action_length - stop_tolerance)
            )
        self.path = self.section_path
        self.cusp_stop = self.hi < len(self.direction)
        self.linear_brake_key = None if self.advanced else self.controller._linear_brake_key
        self.terminal_yaw = self.controller._terminal_yaw
        self.rotation_continuation = 0.0
        if abs(self.action) == 2:
            self.rotation_remaining = action_length - self.projection[2]
            end = self.hi
            while end < len(self.direction) and self.direction[end] == self.action:
                end += 1
            self.rotation_continuation = float(np.sum(np.abs(wrap(np.diff(self.controller._route[-3][self.hi : end + 1, 2])))))
        # Brake inside the middle of a genuinely short action. A trimmed
        # action keeps the length it had before the verified prefix was cut.
        self.cusp_tolerance = min(stop_tolerance, (action_length + self.section_prefix) / 2)
        self.short_cusp = self.cusp_stop and self.cusp_tolerance < stop_tolerance
        self.join_margin = self.planning['safety_margin_m'] + motion_uncertainty_margin(
            self.feedback, self.geometry, self.settings['prediction_s']
        )
        self.base_projection = self.projection
        self.progress_weight = self.settings['progress_weight']

    def join_reference(self):
        def certify_join(candidate):
            self.ensure_budget()
            try:
                dense, padding = interpolate_se2(
                    candidate, self.grid.metadata['resolution'], self.safety_settings['max_sweep_samples']
                )
                # A single interval can use the exact host sweep without waiting for CUDA.
                cpu_only = self.controller.sweep.backend == 'cuda' and len(dense) == 2
                return self.sweep(dense, self.join_margin + padding, cpu_only=cpu_only)['status']
            except ValueError as error:
                self.join_budget_failed = self.budget.reason is not None or str(error) == 'trajectory_sampling_budget_exceeded'
                raise

        def join_pose_status(pose):
            return footprint_status(self.grid, self.geometry, pose, self.join_margin, polygon_check=self.prediction_view.check)

        self.separation = np.linalg.norm(self.start[:2] - self.projected[:2])
        self.heading = abs(wrap(self.start[2] - self.projected[2]))
        self.people_key = (self.reference['context_binding'], self.section)
        last = self.controller._people_plan
        self.bypassing = (
            last is not None and last[0] == self.people_key and not self.advanced
            and self.adoption != 'new_route' and self.action == 1
            and 0. <= self.now - last[2] <= 2. * self.dt + 1e-9
            and self.heading < np.pi / 2 and self.separation <= last[1] + self.pos_tol
        )
        self.joined = 'on_reference'
        self.drive_action = self.action
        terminal_join = False
        self.out.update(
            reference_adoption=self.adoption,
            reference_join_distance_m=float(self.separation),
            reference_join_yaw_error_rad=float(self.heading),
        )
        def terminal_pivot(turn, reason):
            if turn and not self.motion.get('allow_in_place_rotation', False):
                raise ValueError('reference_join_terminal_offset')
            pivot = np.vstack([self.start, [*self.start[:2], self.start[2] + turn]])
            status = certify_join(pivot)
            if status != 'free':
                raise ValueError('reference_join_terminal_rotation_' + status)
            self.path = pivot
            self.drive_action = 2 if turn >= 0 else -2
            self.joined = reason

        # Inside the lost-person stop radius, don't trace a final gear change
        # just to reach the exact XY. Certify the pivot at the measured pose.
        follow_stop = self.final_section and fixed_follow_stop(self.request)
        inside_stop = False
        if follow_stop:
            limits = goal_tolerances(self.request, self.goal_settings)
            inside_stop = self.base_distance <= limits[0]
            # Intermediate gear changes retain their own precise stop constraints.
            if inside_stop or not self.cusp_stop:
                self.pos_tol, self.yaw_tol = limits
        # Once the final translation has reached its anchor, its tangent is
        # no longer a goal. Check the turn from the measured pose directly.
        final_pivot = (
            self.final_section and self.align_cusp and self.pivot_ready
            and len(self.goal) == 3 and self.request.get('goal_behavior') == 'stop'
            and self.waypoint is None and not self.adjusted
            and np.all(abs(self.direction[self.hi:]) == 2)
            and (self.at_cusp or self.terminal_yaw)
            and np.linalg.norm(self.start[:2] - self.goal[:2]) <= self.pos_tol * (1.25 if self.terminal_yaw else 1.)
        )
        if inside_stop or final_pivot:
            self.cusp_stop = False
            self.rotation_continuation = 0.
            goal = self.goal
            turn = wrap(goal[2] - self.start[2]) if len(goal) == 3 else 0.
            terminal_pivot(0. if abs(turn) <= self.yaw_tol else turn,
                           'follow_stop_rotation' if inside_stop else 'recertified_terminal_rotation')
        elif self.align_cusp:
            pivot = np.vstack([self.start, [*self.start[:2], self.start[2] + self.cusp_turn]])
            status = certify_join(pivot)
            if status != 'free':
                raise ValueError('reference_join_cusp_rotation_' + status)
            self.path = pivot
            self.drive_action = 2 if self.cusp_turn > 0 else -2
            self.joined = 'recertified_cusp_rotation'
        self.terminal_section = (
            not (inside_stop or final_pivot) and self.projection is self.base_projection
            and self.final_section
            and abs(self.action) == 1
            and not self.cusp_stop
            and self.request.get('goal_behavior') == 'stop'
            and np.linalg.norm(np.diff(self.path[:, :2], axis=0), axis=1).sum() - self.projection[2]
            <= 2 * self.settings['lookahead_m']
        )
        if self.terminal_section:
            terminal_distance = np.linalg.norm(self.start[:2] - self.goal[:2])
            turn = wrap(self.goal[2] - self.start[2]) if len(self.goal)==3 else 0.
            # Keep the selected pivot through centimetre-scale pose drift.
            # Once aligned, release it if position still needs correction.
            keep_pivot = (
                self.terminal_yaw
                and terminal_distance <= 1.25 * self.pos_tol
                and (abs(turn) > self.yaw_tol or self.base_distance <= self.pos_tol)
            )
            enter_pivot = (
                len(self.request['goal']) == 3
                and terminal_distance <= self.pos_tol
                and abs(turn) > self.yaw_tol
                and self.pivot_ready
            )
            self.terminal_yaw = keep_pivot or enter_pivot
            if self.terminal_yaw:
                terminal_pivot(turn, 'recertified_terminal_rotation')
            else:
                # Recheck the projection gap as the terminal tolerance tightens.
                terminal_join = self.separation > self.pos_tol * 2 / 3 and terminal_distance <= 2 * self.settings['lookahead_m']
        else:
            self.terminal_yaw = final_pivot
        if (
            self.joined == 'on_reference'
            and self.bypassing
            and not terminal_join
            and (self.separation > self.pos_tol or self.heading > 0.4)
        ):
            self.joined = 'timed_people_detour'
        if self.joined == 'on_reference' and (
            terminal_join or self.changed or abs(self.action) == 2 or self.separation > self.pos_tol or self.heading > 0.4
        ):
            rotation_rejoin = (
                abs(self.action) == 2
                and self.lo > 0
                and np.any(np.abs(self.direction[self.hi :]) == 1)
                and not (
                    self.waypoint is not None
                    and self.controller._route_indices[self.lo] <= self.waypoint <= self.controller._route_indices[self.hi]
                )
            )
            self.path, self.drive_action, self.joined = self.controller._reference_join(
                self.start,
                self.initial,
                self.raw_velocity,
                self.path,
                self.action,
                self.projection,
                certify_join,
                join_pose_status,
                terminal=terminal_join,
                rotation_rejoin=rotation_rejoin,
                continuing=(self.adoption != 'new_route' and not self.advanced and not self.cusp_stop
                            and self.controller.previous is not None and self.controller.previous[0]*self.action > 0),
            )
        self.rotation_mode = abs(self.drive_action) == 2
        self.gear = 0 if self.rotation_mode else int(self.drive_action)
        self.cusp_stop = self.cusp_stop or self.joined == 'rotation_anchor_connection'
        self.verified_index = self.lo
        if abs(self.action) == 1 and self.joined in ('on_reference', 'recertified_projection', 'timed_people_detour'):
            measured_pose = self.feedback['pose']
            edge, _, _, foot = (
                self.base_projection
                if self.age == 0
                else project_action(
                    measured_pose,
                    self.section_path,
                    self.action,
                    lower=max(0.0, self.section_progress - 0.2),
                    upper=self.base_projection[2],
                )
            )
            if np.linalg.norm(foot[:2] - measured_pose[:2]) <= 0.25 and abs(wrap(foot[2] - measured_pose[2])) <= 0.4:
                self.verified_index += edge
            elif self.joined == 'timed_people_detour':
                # Outside the projection corridor keep the last verified edge.
                self.verified_index = None
        if self.joined != 'rotation_anchor_connection':
            self.section_progress = max(self.section_progress, self.base_projection[2])
        self.out['reference_join'] = self.joined
        self.out['reference_motion'] = dict(
            direction=self.gear, section=self.section, stop_at_cusp=bool(self.cusp_stop and not self.rotation_continuation)
        )
        if self.rotation_mode:
            self.out['reference_motion']['rotation'] = True
        self.prepared = segments(self.path)
        if not self.rotation_mode and not len(self.prepared[2]):
            raise ValueError('empty_reference')
        # A rolling reference can always run out before its successor arrives.
        # Brake at its checked horizon. Only the actual task endpoint carries terminal yaw.
        self.stop = not self.final_section or self.request.get('goal_behavior', 'pass_through') == 'stop'

    def sample_motion(self):
        self.minimum = self.motion.get('minimum_command_speeds')
        self.reachable_low, self.reachable_high = velocity_window(self.initial, self.motion, self.dt)
        self.approach_brake = False
        self.round_turn_to_zero = False
        self.prediction_target = None
        self.prediction_angles = None
        self.prediction_targets = []
        self.transition = None
        self.turn_targets = []
        self.bounded_drift = None
        self.rotation_scoring = None
        self.scoring_path = self.path
        self.tangent_targets = []
        self.horizon = self.settings['prediction_s']
        if self.rotation_mode:
            self.linear_brake_key = None
            self.progress = 0.0
            self.arc = np.zeros(len(self.path))
            self.speed = 0.0
            error = wrap(self.path[-1, 2] - self.start[2])
            if abs(self.action) == 2 and abs(self.drive_action) == 2:
                # Follow the certified direction even if the entry yaw error
                # pushes the full turn slightly beyond pi.
                error = wrap(self.projected[2] - self.start[2]) + np.sign(self.action) * (
                    self.rotation_remaining + self.rotation_continuation
                )
                if self.rotation_continuation or abs(error) > np.pi / 2:
                    # Rank toward a heading beyond the projection boundary,
                    # while keeping the signed distance to the real stop.
                    self.scoring_path = self.path.copy()
                    self.scoring_path[-1, 2] = self.start[2] + np.clip(error, -np.pi / 2, np.pi / 2)
            tolerance = self.cusp_tolerance if self.cusp_stop and abs(self.action) == 2 and not self.rotation_continuation else self.yaw_tol
            if self.joined in ('recertified_terminal_rotation', 'recertified_cusp_rotation'):
                tolerance /= 2
            self.stopped_angular = self.goal_settings['stopped_angular_rps']
            limit, angular_targets = _rotation_targets(
                error,
                tolerance,
                self.initial,
                self.motion,
                self.horizon,
                self.braking_lookahead,
                stopped_angular=self.stopped_angular,
            )
            self.rotation_scoring = (error, tolerance) if angular_targets else None
            # The speed envelope aims at the near edge of the yaw tolerance.
            # Track its decreasing setpoint before braking to a full stop.
            stopping_angle = np.max(np.sign(error) * self.stop_travel[:, 1])
            self.approach_brake = abs(error) <= max(tolerance, tolerance / 2 + stopping_angle)
            target_w = np.sign(error) * limit
            self.low = np.array([0.0, max(-limit, self.reachable_low[1])])
            self.high = np.array([0.0, min(limit, self.reachable_high[1])])
            self.choices = [np.zeros(2)]
            self.speed_limits = dict(angular_approach=float(limit))
            if self.pivot_ready:
                if self.high[1] >= self.low[1]:
                    self.choices.extend(
                        np.array([0.0, w]) for w in np.linspace(self.low[1], self.high[1], self.settings['angular_samples'])
                    )
                    self.choices.append(np.array([0.0, np.clip(target_w, self.low[1], self.high[1])]))
                elif abs(self.initial[1]) > limit:
                    self.choices.append(np.array([0.0, np.copysign(limit, self.initial[1])]))
                self.choices.extend(angular_targets)
        else:
            self.translation_limits()
            self.translation_window()
            self.pursuit_targets()

    def translation_limits(self):
        _, _, self.length, self.arc = self.prepared
        self.progress = 0.0 if self.joined.endswith('_connection') else self.projection[2]
        target_s = min(self.arc[-1], self.progress + self.settings['lookahead_m'])
        target = np.array([np.interp(target_s, self.arc, self.path[:, k]) for k in range(2)])
        if len(self.goal) == 3 and not self.cusp_stop:
            target += (
                self.gear
                * max(0.0, self.progress + self.settings['lookahead_m'] - self.arc[-1])
                * np.array([np.cos(self.goal[2]), np.sin(self.goal[2])])
            )
        error = target - self.start[:2]
        bearing = wrap(np.arctan2(error[1], error[0]) - self.start[2])
        self.curvature = 2 * np.sin(bearing) / max(0.2, np.linalg.norm(error))
        if abs(self.curvature) < 1e-9:
            self.curvature = 0.0
        self.radius = minimum_turning_radius(self.motion)
        if self.radius is not None:
            self.curvature = np.clip(self.curvature, -1 / self.radius, 1 / self.radius)
        self.measured_speed = min(self.gear * self.initial[0], self.gear * self.velocity[0], self.gear * self.raw_velocity[0])
        self.opposite_evidence = self.reverse_evidence if self.gear > 0 else self.forward_evidence
        self.opposite_pending = self.pending is not None and self.gear * self.actual_pending[0] < 0.0
        self.direction_blocked = self.measured_speed < 0.0 or self.opposite_evidence or self.opposite_pending
        # Reverse evidence can describe a past excursion. Require
        # current longitudinal agreement before increasing speed.
        self.motion_confirmed = (
            not self.direction_blocked
            and self.measured_speed > self.goal_settings['stopped_linear_mps']
            and (self.forward_evidence if self.gear > 0 else self.reverse_evidence)
        )
        self.minimum_speed = self.minimum['forward_mps' if self.gear > 0 else 'reverse_mps'] if self.minimum else 0.0
        speed_limit = self.motion['max_forward_mps'] if self.gear > 0 else self.motion['max_reverse_mps']
        if self.ramp is not None:
            speed_limit = min(speed_limit, self.ramp[1])
        travel = np.diff(self.path[:, :2], axis=0)
        self.signed_curve = wrap(np.diff(self.path[:, 2])) / np.maximum(np.linalg.norm(travel, axis=1), 1e-9)
        self.speed = speed_limit
        self.speed_limits = dict(translation=float(self.speed))
        self.distance_left = max(self.arc[-1] - self.progress, np.linalg.norm(self.start[:2] - self.path[-1, :2]))
        if self.final_section and self.stop and not self.cusp_stop:
            # When aligned, arrival and braking must use the same physical point.
            # Before a final pivot keep targeting its anchor in the motion frame.
            aligned = len(self.goal) == 2 or abs(wrap(self.start[2] - self.goal[2])) <= self.yaw_tol
            if aligned:
                self.distance_left = max(self.arc[-1] - self.progress, self.base_distance)
            elif self.reference['result'].get('terminal_arc'):
                self.distance_left = max(self.distance_left, np.linalg.norm(self.start[:2] - self.goal[:2]))
        forward_rate, forward_brake, reverse_rate, reverse_brake, _, angular_brake = motion_rates(self.motion)
        self.accel_rate, self.brake_rate = (forward_rate, forward_brake) if self.gear > 0 else (reverse_rate, reverse_brake)
        if self.stop or self.cusp_stop:
            tolerance = self.cusp_tolerance if self.cusp_stop and abs(self.action) == 1 else self.pos_tol
            target_offset = tolerance if self.minimum_speed > 0 and not self.cusp_stop else tolerance / 2
            remaining = max(0.0, self.distance_left - target_offset)
            lag = self.brake_rate * self.braking_lookahead
            angular_stop_time = max(abs(self.initial[1]), abs(self.raw_velocity[1])) / angular_brake
            approach_limit = min(
                np.sqrt(lag**2 + 2.0 * self.brake_rate * remaining) - lag,
                remaining / (self.braking_lookahead + angular_stop_time / 2),
                self.minimum_speed + remaining / self.settings['goal_approach_time_s'],
            )
            if self.minimum and self.distance_left > tolerance:
                approach_limit = max(approach_limit, self.minimum_speed)
            # Match the stop across reference refreshes in its source frame.
            endpoint = tuple(np.round(self.controller._route[-3][self.hi], 6))
            brake_key = (self.reference['context_binding'], self.gear, self.cusp_stop, endpoint)
            # As speed falls the predicted stopping distance shrinks.
            # Finish braking before allowing another minimum-speed start.
            if self.settled:
                self.approach_brake = self.distance_left <= tolerance
            else:
                # A wider acceptance circle can absorb one extra crawl cycle.
                extra = max(0., tolerance - self.goal_settings['goal_position_tolerance_m'])
                inset = self.minimum_speed * self.safety_settings['braking_response_s'] + min(extra, self.minimum_speed * self.dt)
                if self.reference['result'].get('terminal_arc') and not self.cusp_stop:
                    # The endpoint's lateral offset consumes part of the radius.
                    offset = np.linalg.norm(self.goal[:2] - self.path[-1, :2])
                    target_offset = min(target_offset, np.sqrt(max(0., tolerance**2 - offset**2)))
                stop_offset = max(tolerance / 2, target_offset - inset)
                brake_distance = stop_offset + np.max(self.gear * self.stop_travel[:, 0])
                # An undershooting same-gear approach can continue at
                # crawl speed once its remaining brake travel is too short.
                can_resume_approach = (
                    self.final_section
                    and not self.cusp_stop
                    and self.minimum_speed > 0.0
                    and self.motion_confirmed
                    and max(self.gear * self.initial[0], self.gear * self.raw_velocity[0]) <= self.minimum_speed
                    and self.distance_left > brake_distance + self.minimum_speed * self.dt
                )
                self.approach_brake = (self.linear_brake_key == brake_key and not can_resume_approach) or self.distance_left <= max(
                    tolerance, brake_distance
                )
            self.linear_brake_key = brake_key if self.approach_brake else None
            self.speed = min(self.speed, approach_limit)
            self.speed_limits['goal_approach'] = float(self.speed)
        else:
            self.linear_brake_key = None
        self.curved_reference = False
        if len(self.signed_curve) == len(self.length):
            near = (self.arc[1:] >= self.progress) & (self.arc[:-1] <= self.progress + self.settings['lookahead_m'])
            self.curved_reference = bool(np.any(abs(self.signed_curve[near]) >= 1e-7))
            # Below the actuator's minimum speed, keep the paired
            # launch correction while the vehicle is still ramping up.
            below_start_speed = abs(self.initial[0]) < self.minimum_speed
            if not self.curved_reference and not (self.motion_confirmed and below_start_speed):
                # Unneeded steering on a straight can turn small pose
                # errors into larger lateral errors during the response.
                self.round_turn_to_zero = self.separation <= self.pos_tol / 4 and self.heading <= self.yaw_tol / 4
                if self.minimum and self.heading <= self.yaw_tol:
                    tracking_speed = max(abs(self.initial[0]), min(self.speed, self.minimum_speed))
                    self.round_turn_to_zero |= abs(tracking_speed * self.curvature) < self.minimum['angular_rps'] / 2
        self.ramp_start = self.safety_settings['ramp_start_forward_mps'] if self.ramp is not None else 0.0
        if (
            self.ramp is not None
            and self.ramp[2]
            and self.gear > 0
            and self.minimum_speed < self.ramp_start <= self.speed
            and abs(self.velocity[0]) < self.ramp_start
            and not self.approach_brake
        ):
            self.minimum = dict(self.minimum or dict(reverse_mps=0.0, angular_rps=0.0), forward_mps=self.ramp_start)
            self.minimum_speed = self.ramp_start
            self.out['ramp_speed']['start_minimum_mps'] = self.ramp_start
        self.angular_limit = self.motion['max_angular_rps']
        self.low = np.maximum([0.0 if self.gear > 0 else -self.speed, -self.angular_limit], self.reachable_low)
        self.high = np.minimum([self.speed if self.gear > 0 else 0.0, self.angular_limit], self.reachable_high)

    def translation_window(self):
        # A zero target is a braking action, not an instantaneous zero state.
        self.choices = [np.zeros(2)]
        if self.direction_blocked:
            stationary = bool(self.feedback.get('stationary_evidence'))
            # Short-window progress can support a minimum target. It
            # alone cannot establish motion against the requested gear.
            start_supported = (
                self.recent_direction == self.gear
                or (
                    self.feedback.get('forward_start_evidence') is True if self.gear > 0 else stationary and self.velocity[0] == 0.0
                )
                or (self.section_handoff and stationary)
            )
            drift = self.feedback.get('progress_before_bounded_drift') or {}
            continue_after_drift = (
                drift.get('direction') == self.gear
                and self.adoption != 'new_route'
                and not self.advanced
                and (
                    (self.controller.previous is not None and self.gear * self.controller.previous[0] > 0.0)
                    or (self.pending is not None and self.gear * self.actual_pending[0] > 0.0)
                )
                and not ((self.stop or self.cusp_stop) and self.distance_left <= self.settings['lookahead_m'])
            )
            # Retain the signed initial velocity and evaluate only the
            # minimum translation target when the speed sign is uncertain.
            matching_motion = self.recent_direction == self.gear or (
                self.recent_direction != -self.gear
                and self.pending is not None
                and self.actual_pending[0] * self.gear > 0.0
                and start_supported
            )
            continuing_translation = not self.at_cusp and (continue_after_drift or (self.linear_stopped and matching_motion))
            if self.minimum and self.measured_speed < 0.0 and not self.opposite_pending and self.speed >= self.minimum_speed:
                ordinary_start = (
                    not self.opposite_evidence
                    and (self.stopped or continuing_translation)
                    and (start_supported or continue_after_drift)
                )
                if ordinary_start:
                    self.choices.append(np.array([self.gear * self.minimum_speed, 0.0]))
                    if continue_after_drift:
                        self.bounded_drift = drift
                    # A bounded excursion may continue the same bend
                    # while the rollout still starts at the signed speed.
                    turn_sign = np.sign(self.gear * self.curvature)
                    prior_turn = (
                        self.actual_pending[1]
                        if self.pending is not None
                        else (self.controller.previous[1] if self.controller.previous is not None else 0.0)
                    )
                    continuing_turn = continue_after_drift and prior_turn * turn_sign > 0.0
                    if (stationary or continuing_turn) and turn_sign:
                        self.choices.append(np.array([self.gear * self.minimum_speed, turn_sign * self.minimum['angular_rps']]))
                elif (
                    self.gear > 0
                    and (self.request.get('completion_policy') == 'continuous' or (
                        self.adoption != 'new_route' and not self.advanced and not self.section_handoff
                        and self.distance_left > self.settings['lookahead_m']
                        and (self.actual_pending[0] > 0.0 or
                             (self.controller.previous is not None and self.controller.previous[0] > 0.0))
                    ))
                    and not (self.at_cusp or self.cusp_stop or self.approach_brake)
                ):
                    reverse_travel = self.feedback.get('bounded_reverse_travel_m', 0.0)
                    if 0.0 < reverse_travel <= self.goal_settings['follow_restart_reverse_span_m']:
                        # Compare a minimum forward target with braking.
                        # The rollout starts with the measured reverse velocity.
                        self.choices.append(np.array([self.minimum_speed, 0.0]))
                        self.out['follow_restart_reverse_travel_m'] = reverse_travel
        elif self.initial[0] * self.gear >= 0 and np.all(self.high >= self.low):
            self.choices.extend(
                [
                    np.array([v, w])
                    for v in np.linspace(self.low[0], self.high[0], self.settings['linear_samples'])
                    for w in np.linspace(self.low[1], self.high[1], self.settings['angular_samples'])
                ]
            )
            self.choices.extend(
                [
                    np.clip([self.gear * self.speed, self.gear * self.speed * self.curvature], self.low, self.high),
                    np.clip(self.initial if self.controller.previous is None else self.controller.previous, self.low, self.high),
                ]
            )
            if self.minimum or self.round_turn_to_zero:
                # Zero is a braking target for angular velocity, not an
                # assertion that the vehicle's current yaw rate is zero.
                self.choices.extend(
                    np.array([v, 0.0]) for v in np.linspace(self.low[0], self.high[0], self.settings['linear_samples'])
                )
            if self.minimum:
                if self.speed >= self.minimum_speed:
                    self.choices.append(np.array([self.gear * self.minimum_speed, 0.0]))
                turn_sign = np.sign(self.gear * self.curvature)
                if turn_sign:
                    for target_v in (self.gear * self.minimum_speed, self.low[0], self.high[0]):
                        if abs(target_v) >= self.minimum_speed and abs(target_v) <= self.speed:
                            self.choices.append(np.array([target_v, turn_sign * self.minimum['angular_rps']]))
        elif self.initial[0] * self.gear >= 0 and (
            self.initial[0] * self.gear > self.speed or abs(self.initial[1]) > self.angular_limit
        ):
            # A bounded actuator target for speed recovery. The measured
            # overspeed is never clipped or replaced by this target state.
            recovery_v = self.gear * min(self.speed, abs(self.initial[0]))
            self.choices.append(bound_target([recovery_v, self.initial[1]], self.motion))
            if self.minimum or self.round_turn_to_zero:
                self.choices.append(np.array([recovery_v, 0.0]))
        self.tangent_error = wrap(self.projected[2] - self.start[2])
        # A tangent correction commands zero translation and can
        # brake small opposing drift during the certified rollout.
        self.tangent_ready = (
            self.bounded_drift is None
            and not self.observed_translation
            and not (self.pending is not None and self.actual_pending[0] != 0.0)
        )
        if (
            self.tangent_ready
            and self.minimum
            and self.motion.get('allow_in_place_rotation', False)
            and not self.round_turn_to_zero
            and self.linear_stopped
            and abs(self.tangent_error) > self.yaw_tol / 2
        ):
            tolerance = self.yaw_tol / 2
            if abs(self.tangent_error) > tolerance + np.max(np.sign(self.tangent_error) * self.stop_travel[:, 1]):
                _, self.tangent_targets = _rotation_targets(
                    self.tangent_error, tolerance, self.initial, self.motion, self.horizon, self.braking_lookahead
                )
                # A tangent correction is optional during translation.
                # Compare moving and pivoting on the same horizon.
                if not self.direction_blocked and self.speed >= self.minimum_speed:
                    self.turn_targets.extend(
                        np.array([self.gear * self.minimum_speed, pivot[1]])
                        for pivot in self.tangent_targets
                        if turning_residual([self.gear * self.minimum_speed, pivot[1]], self.motion) >= -1e-9
                    )
        if (
            self.minimum
            and not self.direction_blocked
            and self.controller.previous is not None
            and self.minimum_speed
            <= self.gear * self.controller.previous[0]
            <= min(self.speed, max(self.minimum_speed, self.gear * self.initial[0]))
            and not self.round_turn_to_zero
            and self.controller.previous[1] != 0.0
            and self.controller.previous[1] * (self.controller.previous[0] * self.curvature + self.tangent_error / self.horizon)
            > 0.0
        ):
            # Keep an effective moving start in the candidate set even
            # when the one-tick window can't reproduce its yaw target.
            self.turn_targets.append(self.controller.previous.copy())

    def pursuit_targets(self):
        # On a speed-controlled chassis the command is a setpoint.
        # The rollout, not the command sampling step, limits its achieved acceleration.
        settled_start = self.linear_stopped and bool(self.feedback.get('stationary_evidence'))
        same_direction_target = self.pending is not None and self.gear * self.actual_pending[0] > 0.0
        continuing_start = (
            self.minimum is not None
            and self.curved_reference
            and not (self.advanced or self.at_cusp)
            and self.adoption != 'new_route'
            and self.controller.previous is not None
            and self.gear * self.controller.previous[0] > 0.0
            and (self.recent_direction == self.gear or (self.gear > 0 and self.feedback.get('forward_start_evidence') is True))
        )
        response_ready = self.motion_confirmed or (
            self.minimum and not self.direction_blocked and (settled_start or same_direction_target or continuing_start)
        )
        if response_ready and not self.approach_brake:
            self.far_speed = min(self.speed, max(self.minimum_speed, self.measured_speed + self.accel_rate * self.horizon))
            self.prediction_target = float(self.gear * self.far_speed)
            # Keep the nearer command available if the longer target's sweep fails.
            near_speed = min(self.speed, self.measured_speed + self.accel_rate * min(self.horizon, 2 * self.dt))
            minimum_w = self.minimum['angular_rps'] if self.minimum else 0.0
            reachable_speed = max(self.minimum_speed, self.gear * self.initial[0] - self.brake_rate * self.horizon)
            steps = max(2, int(np.ceil(self.horizon / self.settings['sample_s'])))
            # Keep looking into the next bend while a stop is still
            # beyond this rollout and its physical braking distance.
            # At rest a nonzero command still launches at the minimum setpoint.
            # Do not extrapolate an extra cruising bend past the stop.
            preview_distance = (
                self.pos_tol + float(np.max(self.gear * self.stop_travel[:, 0]))
                + max(abs(self.initial[0]), self.minimum_speed) * self.horizon
            )
            if len(self.signed_curve) == len(self.length) and not (
                (self.stop or self.cusp_stop) and self.distance_left <= preview_distance
            ):
                self.transition = _turn_entry(
                    self.arc,
                    self.signed_curve,
                    self.progress,
                    self.far_speed,
                    self.initial[1],
                    self.motion,
                    self.horizon,
                    self.dt,
                    self.yaw_tol / 2.0,
                )
            preview_end = min(self.arc[-1], self.progress + self.far_speed * self.horizon)
            ahead_turn = 0.0
            unwrapped_yaw = None
            if (
                self.curved_reference
                and preview_end > self.progress
                and not ((self.stop or self.cusp_stop) and self.distance_left <= preview_distance)
            ):
                unwrapped_yaw = np.unwrap(self.path[:, 2])
                ahead_turn = float(np.diff(np.interp([self.progress, preview_end], self.arc, unwrapped_yaw))[0]) / (
                    preview_end - self.progress
                )
            if self.transition is not None:
                turn, entry_speed, *_ = self.transition
                slower = max(self.minimum_speed, entry_speed)
                steady = max(slower, min(self.far_speed, self.gear * self.initial[0]))
                # Compare braking for the requested turn with keeping
                # speed while the actuators start building yaw rate.
                for target_speed in dict.fromkeys((slower, (slower + steady) / 2.0, steady)):
                    if target_speed <= 0.0 or target_speed > self.speed:
                        continue
                    target = bound_target(
                        [self.gear * target_speed, np.copysign(max(minimum_w, abs(turn) * target_speed), turn)], self.motion
                    )
                    if abs(target[1]) >= minimum_w - 1e-9:
                        self.turn_targets.append(np.round(target, 12))
            for target_speed in dict.fromkeys((self.far_speed, near_speed)):
                if target_speed <= 0.0 or target_speed < reachable_speed - 1e-9:
                    continue
                target_v = self.gear * target_speed
                # Propagate angular extremes at this linear target using
                # the same coupled rates and reversal as the rollout.
                limit = min(self.angular_limit, target_speed / self.radius) if self.radius is not None else self.angular_limit
                bounds = np.array([[target_v, -limit], [target_v, limit]])
                extremes = np.broadcast_to(self.initial, bounds.shape)
                for _ in range(steps):
                    extremes = velocity_step(extremes, bounds, self.motion, self.horizon / steps)
                lower = max(-limit, extremes[0, 1])
                upper = min(limit, extremes[1, 1])
                if lower > upper:
                    continue
                if self.controller.diagnostics and target_speed == self.far_speed:
                    self.prediction_angles = [float(lower), float(upper)]
                turn = target_v * self.curvature
                if ahead_turn * turn >= 0.0 and abs(ahead_turn * target_speed) > abs(turn) and not self.round_turn_to_zero:
                    turn = ahead_turn * target_speed
                # The predicted rate may still be below the first effective
                # nonzero setpoint. Retain that command while the rollout
                # checks the slower, physically reachable response.
                turns = []
                if lower - 1e-9 <= 0.0 <= upper + 1e-9:
                    turns.append(0.0)
                if not self.round_turn_to_zero and lower <= -minimum_w + 1e-9:
                    turns.append(np.clip(turn, lower, min(-minimum_w, upper)))
                if not self.round_turn_to_zero and upper >= minimum_w - 1e-9:
                    turns.append(np.clip(turn, max(minimum_w, lower), upper))
                if (
                    minimum_w
                    and not self.round_turn_to_zero
                    and turn * self.initial[1] >= 0.0
                    and abs(turn) >= minimum_w / 2
                    and limit >= minimum_w
                    and all(w * turn <= 0.0 for w in turns)
                ):
                    turns.append(np.copysign(minimum_w, turn))
                if turns:
                    angular = min(turns, key=lambda choice: abs(choice - turn))
                    # On a bend also evaluate the smallest reachable turn in
                    # the requested direction when zero is closer to pursuit.
                    if angular == 0.0 and self.curved_reference:
                        angular = min((w for w in turns if w * turn > 1e-9), key=lambda choice: abs(choice - turn), default=angular)
                    self.prediction_targets.append(np.round([target_v, angular], 12))
                    if angular != 0.0 and 0.0 in turns:
                        self.prediction_targets.append(np.round([target_v, 0.0], 12))
                if unwrapped_yaw is not None and not self.round_turn_to_zero and self.motion_confirmed:
                    # Try correcting the present yaw lag while still
                    # moving. Using only curvature times speed leaves
                    # the minimum-speed sample with the tightest turn.
                    end = min(self.arc[-1], self.progress + target_speed * self.horizon)
                    yaw_error = wrap(np.interp(end, self.arc, unwrapped_yaw) - self.start[2])
                    correction = bound_target([target_v, np.clip(yaw_error / self.horizon, -limit, limit)], self.motion)
                    if abs(correction[1]) >= minimum_w and abs(correction[1] - turn) > 1e-9:
                        self.prediction_targets.insert(0, np.round(correction, 12))

    def limit_rolling_yaw(self, start=0):
        """Bound setpoint buildup before rollout. Braking to zero remains available."""
        targets = self.choices[start:]
        moving = (targets[:, 0] != 0.) & (targets[:, 1] != 0.)
        if not np.any(moving):
            return
        accel = motion_rates(self.motion)[-2]
        floor = self.minimum['angular_rps'] if self.minimum else 0.
        sign = np.sign(targets[moving, 1])
        actual = np.maximum(0., sign * self.initial[1])
        # The live controller sees its last proposal, not the serial target.
        # Use it only for continuity, never in place of measured motion.
        previous = self.actual_pending if self.pending is not None else self.controller.previous
        lead = actual if previous is None else np.maximum(actual, sign * previous[1])
        limit = np.maximum(floor, np.minimum(lead + accel * self.dt, actual + accel * self.horizon))
        targets[moving, 1] = sign * np.minimum(abs(targets[moving, 1]), np.round(limit, 12))
        if self.timed is None:
            self.choices = np.unique(self.choices, axis=0)

    def allows_offset(self):
        if (self.gear != 1 or self.cusp_stop or self.ramp_active or self.terminal_section
                or self.reference['result'].get('rolling_stage') == 'stopping_prefix'
                or self.distance_left <= self.settings['lookahead_m']
                or self.request.get('completion_policy', 'goal') != 'goal'
                or self.request.get('use_local_approach', False)
                or any(key in self.request for key in
                       ('follow_last_evidence_binding', 'search_bounds', 'route_target', 'route_goal_selection'))):
            return False
        indices = self.controller._route_indices
        if self.waypoint is not None and indices[self.lo] <= self.waypoint <= indices[self.hi]:
            end = int(np.searchsorted(indices, self.waypoint, side='right')) - self.lo
            distance = _action_length(self.section_path[:end], self.action) - self.base_projection[2]
            return distance > self.geometry.radius + self.settings['lookahead_m']
        return True

    def filter_targets(self):
        self.choices = np.unique(np.round(self.choices, 12), axis=0)
        if self.minimum:
            v, w = self.choices[:, 0], self.choices[:, 1]
            valid_v = (np.abs(v) < 1e-9) | (v >= self.minimum['forward_mps'] - 1e-9) | (v <= -self.minimum['reverse_mps'] + 1e-9)
            valid_w = (np.abs(w) < 1e-9) | (np.abs(w) >= self.minimum['angular_rps'] - 1e-9)
            self.choices = self.choices[valid_v & valid_w]
        if self.round_turn_to_zero:
            self.choices = self.choices[np.abs(self.choices[:, 1]) < 1e-9]
        self.choices = self.choices[np.asarray(turning_residual(self.choices, self.motion)) >= -1e-9]
        self.can_offset = self.allows_offset()
        extra = self.tangent_targets + self.turn_targets + self.prediction_targets
        maximum = self.settings['max_candidates']
        if self.can_offset:
            # Reserve a pair per offset. Only thin the uniform yaw grid, before
            # adding the dedicated bend, tangent and prediction targets.
            maximum -= 2 * (self.settings['angular_samples'] // 2)
            if len(self.choices) + len(extra) > maximum:
                v, w = self.choices.T
                interior = ((v[:-2] == v[1:-1]) & (v[1:-1] == v[2:]) & (w[:-2] * w[2:] > 0.)
                            & (abs(np.diff(w, n=2)) < 1e-10))
                self.choices = np.delete(self.choices, np.flatnonzero(interior) + 1, axis=0)
        for target in extra:
            if len(self.choices) >= maximum:
                break
            self.choices = np.unique(np.vstack([self.choices, target]), axis=0)
        self.at_goal = (
            self.stop
            and not self.cusp_stop
            and self.joined != 'recertified_terminal_rotation'
            and (self.rotation_mode or self.arc[-1] - self.progress <= self.pos_tol)
            and self.base_distance <= self.pos_tol
            and (len(self.goal) == 2 or abs(wrap(self.start[2] - self.goal[2])) <= self.yaw_tol)
        )
        if self.at_goal or self.approach_brake:
            # Keep zero as a target while the endpoint or nominal braking
            # trigger applies; this does not assert physical arrival.
            self.choices = np.zeros((1, 2))
        self.terminal_pose = (
            self.stop
            and not self.cusp_stop
            and not self.rotation_mode
            and len(self.goal) == 3
            and self.distance_left <= self.settings['lookahead_m']
            and not self.at_goal
            and not self.direction_blocked
        )
        self.terminal_braking = {}
        self.terminal_heading_error = None
        if self.terminal_pose:
            if self.approach_brake and self.motion.get('allow_in_place_rotation', False):
                self.choices, self.terminal_braking, self.terminal_heading_error = self.controller._terminal_braking(
                    self.start, self.initial, self.raw_velocity, self.goal, self.dt, self.braking_lookahead, self.stop_travel,
                    self.pos_tol, self.yaw_tol
                )
            elif not (self.approach_brake or self.round_turn_to_zero):
                for target in self.controller._terminal_approach_targets(
                    self.start, self.initial, self.choices, self.goal, self.gear, self.distance_left, self.braking_lookahead,
                    self.pos_tol, self.yaw_tol
                ):
                    if len(self.choices) >= self.settings['max_candidates']:
                        break
                    self.choices = np.unique(np.vstack([self.choices, np.round(target, 12)]), axis=0)
        if self.ramp is not None:
            # Covers the extra turn/terminal samples appended after the ordinary window.
            # The special terminal braking candidates all command zero longitudinal speed.
            self.choices = self.choices[np.abs(self.choices[:, 0]) <= self.ramp[1] + 1e-10]
            if 'start_minimum_mps' in self.out['ramp_speed']:
                forward = self.choices[:, 0]
                self.choices = self.choices[(forward <= 1e-9) | (forward >= self.ramp_start - 1e-9)]

    def add_people_candidates(self):
        yaw_limited = 0
        policy = self.controller.pedestrian_policy
        self.out.update(pedestrian_policy=policy, policy_epoch=self.controller.policy_epoch)
        self.timed = None
        if (
            self.gear
            and not (self.direction_blocked or self.approach_brake or self.at_goal)
            and abs(self.action) != 2
            and self.speed > 0.
            and np.any(self.choices[:, 0] * self.gear > 0.0)
        ):
            # Do not project progress past a pass-through waypoint.
            duration = min(self.settings['motion_horizon_s'], max(self.horizon, self.distance_left / self.speed))
            if self.pedestrians.tracks:
                remaining = self.pedestrians.config['horizon_s'] - (self.now - self.pedestrians.origin)
                duration = min(duration, remaining)
            if duration >= self.horizon:
                profile = Transit(
                    self.path, self.progress, self.start, self.initial, self.gear,
                    self.speed, self.stop or self.cusp_stop, self.motion, self.settings,
                    self.pos_tol, self.braking_lookahead, duration,
                )
                # Count equal reachable turns once before allocating offsets.
                if self.can_offset:
                    self.limit_rolling_yaw()
                    yaw_limited = len(self.choices)
                if self.transition is not None:
                    profile.cruise_limit = max(self.minimum_speed, self.transition[1])
                memory = self.controller._encounter
                prior = (memory[1] if memory and memory[0] == self.people_key
                         and self.adoption != 'new_route' and not self.advanced else None)
                profile.prepare(self.pedestrians, self.geometry, self.join_margin, self.now,
                                self.can_offset, self.controller.previous, interaction=policy == 'interaction',
                                encounter=prior)
                plan = profile.encounter
                if plan and plan.stop_confirmed:
                    profile.encounter = self._stopped_crossing(profile, plan)
                elif plan and plan.oncoming and self._passing_side_narrows(profile, plan):
                    profile.encounter = None
                    profile.closing = None
                # An isolated measurement may lack velocity. Remember the
                # passing side, never issue an old pace or count a gap as
                # evidence that a moving person has stopped.
                if (prior and not plan and self.can_offset and self.gear == 1
                        and policy == 'interaction' and self.model.comfort > 0.
                        and 0. <= self.now - prior.observed <= self.model.config['max_observation_age_s']
                        and any(t['velocity'] is None and t['identity'] == prior.identity
                                for t in self.model.tracks)):
                    self.pending_encounter = replace(prior, stopped_since=None)
                self.timed = profile
                self.paces, self.choices = profile.candidates(
                    self.minimum_speed, self.choices, self.settings['max_candidates'])
                self.out['trajectory_ranking'] = policy
                if profile.conflict is not None:
                    profile.conflict.update(progress_m=float(self.progress), section=int(self.section))
                    self.out['pedestrian_conflict'] = profile.conflict
        self.finish_sampling(yaw_limited)

    def _stopped_crossing(self, profile, plan):
        # Probe both shoulders beside the pedestrian before preferring a turn.
        # Even an open shoulder still needs the full trajectory and brake checks.
        pose = profile._route(profile.progress + plan.along)
        lateral = np.array([plan.side, -plan.side]) * (plan.spacing - profile.radius) + plan.lateral
        poses = np.tile(pose, (2, 1))
        poses[:, :2] += lateral[:, None] * [-np.sin(pose[2]), np.cos(pose[2])]
        behind, ahead = self.controller._coarse_free_poses(poses, self.grid)
        if behind:
            return plan
        if ahead:
            return replace(plan, side=-plan.side)
        return replace(plan, pace=0., clear=self.horizon + profile.response)

    def _passing_side_narrows(self, profile, plan):
        # Defer the lateral approach to a meeting beyond a narrow opening
        # until the front will enter it under actuator lag. These probes
        # inform preference only. All courses still require a full check.
        front = self.geometry.footprint[:, 0].max() + self.braking_lookahead * max(0., self.initial[0])
        meeting = plan.arrival * self.speed
        if meeting <= front:
            return False
        steps = int(np.ceil((meeting - front) / self.grid.metadata['resolution']))
        samples = profile._route(profile.progress + np.linspace(front, meeting, steps + 1))
        probes = np.array([[0., plan.side * plan.spacing]])
        free = self.controller._coarse_free_poses(samples, self.grid, probes)
        return free[0] and free[-1] and not free.all()

    def finish_sampling(self, yaw_limited):
        lookahead = self.settings['lookahead_m']
        self.position_stop = (self.timed is not None and self.terminal_section
                              and len(self.goal) == 2 and self.distance_left <= lookahead)
        if self.terminal_pose or self.position_stop:
            self.goal_weight = np.clip((lookahead - self.distance_left) / max(lookahead - self.pos_tol, 1e-9), 0., 1.)
        if self.gear and not self.approach_brake:
            self.limit_rolling_yaw(yaw_limited)
        if self.controller.diagnostics:
            self.out['sampling'] = dict(
                initial=self.initial.tolist(),
                observation_velocity=self.velocity.tolist(),
                dt=self.dt,
                speed_limits=self.speed_limits,
                motion_horizon_s=float(self.timed.time[-1]) if self.timed is not None else self.horizon,
                people_risk_horizon_s=float(self.timed.risk_time[-1]) if self.timed is not None else None,
                speed=float(self.speed),
                low=self.low.tolist(),
                high=self.high.tolist(),
                empty_window=bool(np.any(self.high < self.low)),
                choices=self.choices.tolist(),
                forward_reachable_high_mps=float(self.reachable_high[0]),
                forward_target_max_mps=self.prediction_target if self.gear > 0 else None,
                forward_target_angular_range_rps=self.prediction_angles if self.gear > 0 else None,
                reverse_reachable_low_mps=float(self.reachable_low[0]),
                reverse_target_min_mps=self.prediction_target if self.gear < 0 else None,
                reverse_target_angular_range_rps=self.prediction_angles if self.gear < 0 else None,
            )
        self.out['approach_brake'] = bool(self.approach_brake)
        if self.minimum:
            self.out['minimum_command_blocked'] = bool(
                not self.at_goal and not self.approach_brake and not np.any(np.abs(self.choices) > 1e-9)
            )
        if len(self.choices) > self.settings['max_candidates']:
            raise ValueError('candidate_budget_exceeded')

    def rollout(self):
        candidate_speed = max(abs(self.initial[0]), np.max(abs(self.choices[:, 0]), initial=0.0))
        reach = max(candidate_speed, self.speed if self.timed is not None else 0.0) * (
            self.timed.time[-1] if self.timed is not None else self.horizon
        )
        screening_grid = self.prediction_view.coarse_grid(self.start[:2], self.geometry.radius + reach)
        batch = self.controller.device_batch
        if self.timed is None and not self.groups and batch is not None and batch.ranking_enabled:
            self.exit_rates = None
            self.results, rejected = batch.evaluate(
                self.controller,
                self.scene,
                self.grid,
                self.dynamic,
                self.choices,
                self.start,
                self.initial,
                self.scoring_path,
                self.prepared,
                self.progress,
                screening_grid=screening_grid if screening_grid is not self.grid else None,
            )
            self.rejects = {'coarse_obstacle_or_unknown': rejected} if rejected else {}
        else:
            if self.timed is not None:
                self._rank_people_courses(screening_grid)
            else:
                self._rank_short_courses(screening_grid)
            if batch is not None:
                batch.prepare_geometry(self.scene, self.grid, self.dynamic)
        if batch is not None and self.controller.sweep.backend == 'cuda':
            self.controller.sweep.bind_device(self.grid, batch.navigation_occupancy, binding=self.binding)

    def _rank_people_courses(self, screening_grid):
        """Rank full interactions, retaining only the near prefix for certification."""
        _, courses, self.exit_rates = self.timed.roll(self.paces, self.choices)
        near = self.timed.near_steps + 1
        self.exit_poses = courses[:, near - 1]
        self.continuation_clear = np.zeros(len(courses), bool)
        nearby_clear = self.controller._coarse_free_poses(courses[:, : near], screening_grid, self.geometry.footprint).all(axis=1)
        nearby_candidates = np.flatnonzero(nearby_clear).tolist()
        resolution = self.grid.metadata['resolution']
        margin = max(self.join_margin, resolution) + resolution
        probes, border = self.controller._course_probes(self.geometry.footprint, resolution, margin)
        wall_cost = np.zeros(len(courses))
        if nearby_candidates:
            dense, offsets, errors = interpolate_courses(
                courses[nearby_candidates, near - 1 :], resolution, self.safety_settings['max_sweep_samples']
            )
            clear = np.logical_and.reduceat(self.controller._coarse_free_poses(dense, self.grid, probes), offsets[:-1])
            if self.keepout:
                for k in np.flatnonzero(clear):
                    clear[k] = not sweep_hits_segments(
                        self.keepout, self.geometry, dense[offsets[k] : offsets[k + 1]], self.join_margin + errors[k]
                    )
            self.continuation_clear[nearby_candidates] = clear
        if self.timed.lanes and self.continuation_clear.any():
            clear = self.controller._coarse_free_poses(courses[self.continuation_clear], screening_grid, border)
            wall_cost[self.continuation_clear] = self.settings['clearance_weight'] / margin * (1.0 - clear.mean(axis=1))
        rejected = len(courses) - len(nearby_candidates)
        self.rejects = {'coarse_obstacle_or_unknown': rejected} if rejected else {}
        if nearby_candidates:
            selected = np.asarray(nearby_candidates)
            feasible = courses[selected]
            group = np.zeros(len(selected))
            if self.groups:
                group[:] = [self.model.group_cost(np.c_[self.timed.time, p], self.groups, start_time=self.now)
                            for p in feasible]
            args = self.choices[selected], self.continuation_clear[selected], wall_cost[selected], group
            tangent_weight = 1.
            if self.position_stop:
                remaining = max(0., self.distance_left - self.pos_tol)
                tangent_weight = min(1., remaining / (self.speed * self.horizon))
            costs, gaps = self.timed.scores(feasible, selected, *args, tangent_weight=tangent_weight)
            self.gaps = dict(zip(nearby_candidates, gaps)) if gaps is not None else {}
            trajectories = _timed_points(self.timed.time[:near], feasible[:, :near])
            self.results = [(float(costs[i]), nearby_candidates[i], trajectories[i]) for i in range(len(selected))]

    def _rank_short_courses(self, screening_grid):
        """Rank constant command targets with optional short-range social cost."""
        # Shared current-state propagation; candidate arrays remain bounded.
        n = max(2, int(np.ceil(self.settings['prediction_s'] / self.settings['sample_s'])))
        step = self.settings['prediction_s'] / n
        poses, rates, _ = constant_targets(self.start, self.initial, self.choices, np.full(n, step), self.motion)
        self.exit_poses, self.exit_rates = poses[-1], rates[-1]
        times = np.linspace(0.0, self.settings['prediction_s'], n + 1)
        self.rejects = {}
        clearance = screening_grid.layers.get('clearance')
        courses = poses.transpose(1, 0, 2)
        clear = self.controller._coarse_free_poses(courses, screening_grid, self.geometry.footprint).all(axis=1)
        nearby_candidates = np.flatnonzero(clear).tolist()
        if nearby_candidates:
            selection = nearby_candidates if len(nearby_candidates) < len(self.choices) else slice(None)
            feasible = courses[selection]
            xy = feasible[:, :, :2]
            speed_change = self.choices[selection] - (
                self.initial if self.controller.previous is None else self.controller.previous
            )
            if self.rotation_mode:
                end_progress = 0.0
                offset = np.linalg.norm(xy - self.path[0, :2], axis=2)
                ref_yaw = self.scoring_path[-1, 2]
            else:
                projected, offset, _ = project_progress(xy.reshape(-1, 2), self.path, self.prepared)
                end_progress = projected.reshape(xy.shape[:2])[:, -1]
                offset = offset.reshape(xy.shape[:2])
                ref_yaw = np.interp(end_progress, self.arc, np.unwrap(self.path[:, 2]))
            ends = feasible[:, -1]
            heading_error = wrap(ref_yaw - ends[:, 2])
            scores = (
                self.settings['path_weight'] * (offset.mean(axis=1) + offset[:, -1])
                - self.progress_weight * (end_progress - self.progress)
                + self.settings['heading_weight'] * abs(heading_error)
                + self.settings['change_weight'] * np.linalg.norm(speed_change, axis=1)
            )
            # Use supplied clearance only as a soft preference, never a certificate.
            if clearance is not None:
                x, y = (
                    np.floor((ends[:, :2] - self.grid.metadata['origin_xy']) / self.grid.metadata['resolution']).astype(int).T
                )
                inside = np.flatnonzero((0 <= y) & (y < clearance.shape[0]) & (0 <= x) & (x < clearance.shape[1]))
                distances = clearance[y[inside], x[inside]].astype(float)
                finite = np.isfinite(distances)
                scores[inside[finite]] += self.settings['clearance_weight'] / np.maximum(0.1, distances[finite])
            trajectories = _timed_points(times, feasible)
            self.results = [(float(score), j, points) for j, score, points in zip(nearby_candidates, scores, trajectories)]
        rejected = len(self.choices) - len(self.results)
        if rejected:
            self.rejects['coarse_obstacle_or_unknown'] = rejected
        if self.groups:
            self.results = [(score + self.model.group_cost(points, self.groups, start_time=self.now), j, points)
                            for score, j, points in self.results]

    def score(self):
        extra_cost = np.zeros(len(self.choices))
        if self.rotation_scoring is not None and len(self.choices) > 1:
            error, tolerance = self.rotation_scoring
            extra_cost += _rotation_continuation_cost(
                self.choices, error, tolerance, self.initial, self.motion, self.settings, self.stopped_angular
            )
        self.turn_cost = None
        if (
            self.transition is not None
            and not (self.at_goal or self.approach_brake)
            and len(self.choices) > 1
        ):
            self.turn_cost = _turn_entry_cost(
                self.start,
                self.initial,
                self.choices,
                self.motion,
                self.path,
                self.prepared,
                self.signed_curve,
                self.progress,
                self.transition,
                self.far_speed,
                self.minimum_speed,
                self.gear,
                self.settings,
                exit_state=(self.exit_poses, self.exit_rates) if self.exit_rates is not None else None,
            )
            extra_cost += self.turn_cost
        self.steering_cost = None
        self.unwind_cost = None
        if (self.gear and not self.terminal_pose
                and abs(self.initial[1]) > self.goal_settings['stopped_angular_rps']):
            # Compare the heading after unwinding with the tangent where
            # the vehicle will be then, not the tangent under it now.
            yaw = self.initial[1]
            brake_time = abs(yaw) / motion_rates(self.motion)[-1]
            travel = abs(self.initial[0]) * (self.braking_lookahead + brake_time)
            tangent = np.interp(self.progress + travel, self.arc, np.unwrap(self.path[:, 2]))
            remaining = np.sign(yaw) * wrap(tangent - self.start[2])
            excess = abs(yaw) * (self.braking_lookahead + brake_time / 2.) - remaining
            if excess > 0.:
                continued = np.maximum(0., np.sign(yaw) * self.choices[:, 1])
                # The same excess heading also displaces a rolling vehicle
                # sideways while the next correction takes effect.
                angle = np.minimum(excess, continued * self.horizon)
                offset = abs(self.initial[0]) * self.braking_lookahead * np.sin(np.minimum(angle, np.pi / 2))
                self.unwind_cost = self.settings['heading_weight'] * angle + self.settings['path_weight'] * offset
                extra_cost += self.unwind_cost
        if (
            self.gear != 0
            and self.unwind_cost is None
            and self.controller.previous is not None
            and self.gear * self.controller.previous[0] > 0.0
            and self.controller.previous[1] != 0.0
        ):
            self.steering_cost = _steering_continuity_cost(
                self.choices, self.controller.previous, self.curvature, self.dt, self.settings
            )
            extra_cost += self.steering_cost
        if (self.terminal_pose or self.position_stop) and len(self.choices) > 1:
            if self.terminal_heading_error is None:
                if self.exit_rates is not None:
                    ends = advance(self.exit_poses, self.exit_rates, stopping_time(self.exit_rates, self.motion) / 2)
                else:
                    ends, _, _, rates, _ = _terminal_rollout(
                        self.start,
                        self.initial,
                        self.choices,
                        self.motion,
                        self.settings['prediction_s'],
                        self.settings['sample_s'],
                    )
                    self.exit_rates = rates[-1]
                if self.terminal_pose:
                    self.terminal_heading_error = abs(wrap(ends[:, 2] - self.goal[2]))
            if self.terminal_pose:
                extra_cost += self.settings['heading_weight'] * self.goal_weight * self.terminal_heading_error
            if not self.approach_brake:
                # Score actual progress towards the requested pose, not just its
                # projection on a short bend. Do not reward crossing the stop radius.
                remaining = np.maximum(0., np.linalg.norm(self.geometry.to_base(ends)[:, :2] - self.base_goal[:2], axis=1) - self.pos_tol)
                extra_cost += self.goal_weight * self.progress_weight * (remaining - remaining.min())
        self.restart_cost = None
        if (
            self.timed is None
            and self.gear
            and not (self.at_goal or self.approach_brake)
            and np.ptp(self.choices[:, 0]) > 0
            and self.speed > 0.0
        ):
            # A short rollout ends before a stopped wheelchair can regain
            # cruising speed. Charge only the lost progress over one more
            # horizon and only as far as this action still needs to travel.
            reserve = max(0.0, self.distance_left - self.pos_tol) if self.stop or self.cusp_stop else self.distance_left
            continuation = min(self.horizon, reserve / self.speed - self.horizon)
            if continuation > 0.0:
                if self.exit_rates is None:
                    # GPU ranking leaves trajectories on the device. Only
                    # the bounded velocity ramp is needed on the host.
                    steps = max(2, int(np.ceil(self.horizon / self.settings['sample_s'])))
                    self.exit_rates = np.broadcast_to(self.initial, self.choices.shape)
                    for _ in range(steps):
                        self.exit_rates = velocity_step(self.exit_rates, self.choices, self.motion, self.horizon / steps)
                along = np.maximum(0.0, self.gear * self.exit_rates[:, 0]) * max(0.0, np.cos(self.heading))
                # Price the progress lost after slowing to a crawl as well as
                # stopping. Do not reward carrying excess speed into a bend.
                cruise = self.speed
                if self.transition is not None:
                    cruise = min(cruise, max(self.minimum_speed, self.transition[1]))
                loss = _restart_distance(along, cruise, self.accel_rate, continuation)
                self.restart_cost = self.progress_weight * loss
                extra_cost += self.restart_cost
        self.results = [(score + float(extra_cost[j]), j, points) for score, j, points in self.results]
        if self.timed is not None:
            self.results.sort(key=lambda item: item[0])
            best = {}
            for item in self.results:
                best.setdefault(tuple(self.choices[item[1]]), item)
            self.results = list(best.values())
            self._prefer_straight()

    def _prefer_straight(self):
        """Break near ties before starting a turn. Keep every alternative for certification."""
        if (len(self.results) < 2 or self.timed.centres is not None or self.groups
                or self.transition is not None or self.terminal_pose or self.position_stop
                or self.initial[0] <= 0. or abs(self.initial[1]) > self.goal_settings['stopped_angular_rps']
                or (self.controller.previous is not None and self.controller.previous[1] != 0.)
                or (self.pending is not None and self.actual_pending[1] != 0.)):
            return
        best_cost, best, _ = self.results[0]
        speed, turn = self.choices[best]
        if speed <= 0. or turn == 0.:
            return
        for i in range(1, len(self.results)):
            cost, j, _ = self.results[i]
            if cost - best_cost >= self.settings['transit_turn_min_gain']:
                break
            v, w = self.choices[j]
            if w == 0. and abs(v - speed) <= 1e-6 and self.continuation_clear[j]:
                self.results.insert(0, self.results.pop(i))
                break

    def braking_clearance(self, target):
        """Check the execution stop on this scene before committing to a velocity."""
        settings = self.controller.execution_settings
        path = predicted_trajectory(
            self.feedback, target, self.motion, settings, pending=self.actual_pending,
            observation_age_s=self.age, braking_motion=self.motion, response_s=settings['braking_response_s'],
        )
        dense, err = interpolate_se2(path[:, 1:], self.grid.metadata['resolution'], settings['max_sweep_samples'])
        margin = self.planning['safety_margin_m'] + err + motion_uncertainty_margin(
            self.feedback, self.geometry, float(path[-1, 0])
        )
        return self.sweep(dense, margin)['status']

    def certify(self):
        chosen = None
        certified = 0
        self.ensure_budget()

        self.counts = dict(
            candidate_count=len(self.choices),
            ranked_candidates=len(self.results),
            rejections=self.rejects,
            ranked_forward_candidates=sum(1 for _, j, _ in self.results if self.choices[j, 0] > 0.0),
            valid_candidates=0,
            certification_attempts=0,
            unattempted_candidates=len(self.results),
            selection_stopped_early=False,
        )
        self.out.update(self.counts)
        if self.controller.diagnostics:
            self.out['sampling']['scores'] = [
                dict(
                    index=int(j),
                    cost=float(score),
                    **(self.timed.score_details(j, score) if self.timed is not None else {}),
                    steering_continuity_cost=float(self.steering_cost[j]) if self.steering_cost is not None else 0.0,
                    unwind_cost=float(self.unwind_cost[j]) if self.unwind_cost is not None else 0.0,
                    turn_entry_cost=float(self.turn_cost[j]) if self.turn_cost is not None else 0.0,
                    restart_progress_cost=float(self.restart_cost[j]) if self.restart_cost is not None else 0.0,
                )
                for score, j, _ in self.results
            ]
        person_rejected_motion = False
        if not self.budget.check():
            raise ValueError(self.budget.reason)
        ordered = self.results if self.timed is not None else sorted(self.results, key=lambda item: item[0])
        for item in ordered:
            if not self.budget.check():
                raise ValueError(self.budget.reason)
            _, j, points = item
            certified += 1
            self.out['certification_attempts'] = certified
            if points is None:
                points = self.controller.device_batch.trajectory(j)
            extended = self.terminal_braking.get(j)
            checked_points = points if extended is None else extended
            dense, err = interpolate_se2(
                checked_points[:, 1:], self.grid.metadata['resolution'], self.safety_settings['max_sweep_samples']
            )
            margin = (
                self.planning['safety_margin_m']
                + err
                + motion_uncertainty_margin(self.feedback, self.geometry, float(checked_points[-1, 0]))
            )
            check = self.sweep(dense, margin)
            reason = None if check['status'] == 'free' else check.get('reason', 'sweep_' + check['status'])
            if reason is None and np.any(self.choices[j]):
                status = self.braking_clearance(self.choices[j])
                if status != 'free':
                    reason = 'braking_sweep_' + status
            self.prediction = None
            if reason is None:
                person_points = checked_points
                if extended is None and self.pedestrians.tracks:
                    # Price and certify braking from an attainable state.
                    # This keeps near-term speed choices useful to the
                    # independently checked execution stopping sweep.
                    rate = self.exit_rates[j] if self.exit_rates is not None else self.initial
                    if self.exit_rates is None:
                        for interval in np.diff(points[:, 0]):
                            rate = velocity_step(rate, self.choices[j], self.motion, interval)
                    brake_time = float(stopping_time(rate, self.motion))
                    if brake_time > 1e-8:
                        brake, _ = ramp_path(
                            points[-1, 1:], rate, [0.0, 0.0], self.motion, brake_time, self.settings['sample_s'], timed=True
                        )
                        brake[:, 0] += points[-1, 0]
                        person_points = np.vstack((points, brake[1:]))
                # Check the entire candidate, including its braking tail.
                if not self.budget.check():
                    raise ValueError(self.budget.reason)
                self.prediction = self.model.check(
                    person_points,
                    self.controller.geometry,
                    margin,
                    start_time=self.now,
                )
                if not self.budget.check():
                    raise ValueError(self.budget.reason)
                if not self.prediction['valid']:
                    reason = self.prediction['reason']
                if reason is None and self.near_people.records:
                    approach = (
                        np.vstack((self.aged, np.c_[person_points[1:, 0] + self.age, person_points[1:, 1:]]))
                        if self.age > 0.0
                        else person_points
                    )
                    retained = self.near_people.check(
                        approach,
                        self.controller.geometry,
                        self.planning['safety_margin_m']
                        + err
                        + motion_uncertainty_margin(self.feedback, self.geometry, float(approach[-1, 0])),
                    )
                    self.prediction['retained_people'] = retained
                    if not retained['valid']:
                        reason = retained['reason']
            if not self.budget.check():
                raise ValueError(self.budget.reason)
            if reason:
                self.out.setdefault("first_reject_reason", reason)
                self.rejects[reason] = self.rejects.get(reason, 0) + 1
                if reason in ('predicted_people_collision', 'retained_people_collision') and np.any(self.choices[j]):
                    person_rejected_motion = True
            else:
                chosen = (item[0], j, points, self.prediction)
                break
        self.counts.update(
            valid_candidates=int(chosen is not None),
            certification_attempts=certified,
            unattempted_candidates=len(self.results) - certified,
            selection_stopped_early=chosen is not None and certified < len(self.results),
        )
        self.out.update(self.counts)
        if chosen is None:
            reason = 'no_admissible_velocity'
            for person_reason in ('predicted_people_collision', 'retained_people_collision'):
                if self.results and self.rejects.get(person_reason) == len(self.results):
                    reason = person_reason
            raise ValueError(reason)
        score, j, points, self.prediction = chosen
        if self.timed is not None and self.out.get('pedestrian_conflict'):
            self.out['pedestrian_conflict'].update(self.timed.score_details(j, score))
        self.desired = self.choices[j]
        conflict = self.out.get('pedestrian_conflict')
        self.person_blocking = bool(person_rejected_motion or (conflict and conflict['blocking']))
        self.yielded = self.person_blocking and not np.any(self.desired)
        return j, points

    def commit(self, j, points):
        # Replan a temporary connector that keeps ranking a stop first.
        # For translation with usable moving candidates, start the search
        # during deceleration unless a person actually blocks motion.
        same_action = self.adoption != 'new_route' and not self.advanced
        replan_during_braking = (
            self.joined == 'translation_connection'
            and not self.person_blocking
            and bool(np.any(self.choices[:, 0]))
        )
        terminal_stall = (
            self.terminal_pose and self.settled and not self.person_blocking
            and self.distance_left > self.pos_tol and np.any(self.choices[:, 0])
        )
        if (
            (self.joined in ('translation_connection', 'rotation_anchor_connection') or terminal_stall)
            and same_action
            and (self.stopped or replan_during_braking)
            and not (self.at_goal or self.approach_brake or self.yielded or self.rejects)
            and not np.any(self.desired)
            and self.controller.previous is not None
            and not np.any(self.controller.previous)
        ):
            raise ValueError('reference_join_stalled_at_rest')
        # A projection can reach the end of its line with lateral error
        # still outside the stop radius. Rejoin from the measured pose.
        missed_anchor = (
            self.gear != 0 and (self.stop or self.cusp_stop)
            and self.arc[-1] - self.progress <= self.pos_tol < self.distance_left
        )
        missed_after_turn = (
            self.rotation_mode and self.final_section and self.stop and not self.cusp_stop
            and len(self.goal) == 3 and abs(wrap(self.start[2] - self.goal[2])) <= self.yaw_tol
            and self.base_distance > self.pos_tol and not self.person_blocking
        )
        cusp_needs_motion = (
            missed_anchor or missed_after_turn
            or (self.cusp_stop and self.out.get('minimum_command_blocked') and not self.at_cusp)
            or (self.short_cusp and not self.at_cusp)
            or (self.at_cusp and abs(self.cusp_turn) > self.yaw_tol)
            or (self.cusp_stop and self.out.get('section_handoff', {}).get('status') == 'preparing')
        )
        cusp_stalled = (
            cusp_needs_motion
            and self.settled
            and not (self.yielded or self.rejects)
            and (self.pending is None or self.actual_pending[1] == 0.0)
            and not np.any(self.desired)
        )
        if cusp_stalled and self.controller._cusp_stalled and same_action:
            raise ValueError('reference_join_cusp_stalled_at_rest')
        self.controller._cusp_stalled = cusp_stalled
        self.controller.previous = self.desired.copy()
        # Prediction starts now; input_binding separately retains both source times.
        points[:, 0] += self.age
        points[:, 1:4] = self.geometry.to_base(points[:, 1:4])
        result = dict(
            status='control_ready',
            reason=None,
            control_mode='dwa',
            request=copy.deepcopy(self.request),
            request_binding=self.out['request_binding'],
            configuration_binding=self.controller.configuration_binding,
            context_binding=context_binding(self.request, self.scene, self.controller.asset),
            input_binding=dict(
                scene=self.scene.record['input_fingerprint'],
                as_of=self.feedback['stamp_s'],
                geometry_as_of=self.scene.record['as_of'],
                frame_id=self.scene.record['frame_id'],
                clock_domain=self.clock_domain,
                feedback_source_binding=self.feedback['source_binding'] if 'source_binding' in self.feedback else fingerprint(self.feedback),
            ),
            local_goal=dict(
                pose=self.base_goal.tolist(),
                actual_goal=self.final_section and not self.adjusted,
                goal_behavior=self.request.get('goal_behavior', 'pass_through'),
            ),
            trajectory=dict(
                points=points.tolist(),
                frame_id=self.scene.record['frame_id'],
                initialization='dwa',
                people_check=self.prediction,
                candidate_velocity=dict(
                    linear_x_mps=float(self.desired[0]), angular_z_rps=float(self.desired[1]), executable=False
                ),
            ),
            reference_binding=self.reference['binding'],
            **self.counts,
            timing_ms=dict(total=(time.perf_counter() - self.began) * 1000),
            executable=False,
            task_completed=False,
        )
        result['certification'] = dict(self.certification, **self.budget.summary())
        if self.bounded_drift is not None:
            result['progress_before_bounded_drift'] = self.bounded_drift
            self.out['progress_before_bounded_drift'] = self.bounded_drift
        if self.yielded:
            result['yielding_to_person'] = True
        if self.out.get('pedestrian_conflict'):
            pace = self.paces[j]
            plan = self.timed.encounter
            if plan:
                conflict = self.out['pedestrian_conflict']
                if not self.desired[0]:
                    strategy = 'wait'
                elif plan.clear > 0. and abs(pace.offset_m) < self.pos_tol:
                    strategy = 'yield'
                elif abs(pace.offset_m) > self.pos_tol:
                    strategy = 'left' if pace.offset_m > 0. else 'right'
                else:
                    strategy = 'pass'
                conflict['strategy'] = strategy
                if plan.stop_confirmed:
                    # A turn from rest advances the nose before the path cursor.
                    # Keep the background search available if local motion stalls.
                    v, w = self.initial
                    angle = self.start[2] - self.projected[2]
                    nose = v * np.sin(angle) + self.geometry.footprint[:, 0].max() * w * np.cos(angle)
                    if self.desired[0] > 0. and plan.side * nose > 0.:
                        conflict['allow_detour'] = False
                elif strategy in ('yield', 'wait') and plan.clear > 0.:
                    conflict['allow_detour'] = False
                    # A lost detection can briefly turn the same crossing into
                    # a grid obstruction. Never extend this on coasting alone.
                    conflict['yield_until_s'] = float(min(self.now + plan.clear,
                                                           plan.observed + self.timed.time[-1] + self.timed.response))
                    conflict['yield_observed_s'] = plan.observed
                    conflict['stopped_since_s'] = plan.stopped_since
            self.out['pedestrian_conflict'].update(
                action=('offset' if pace.offset_m else 'adjust_speed' if self.desired[0]
                        else 'realign' if self.desired[1] else 'wait'),
                offset_m=float(pace.offset_m), speed_mps=float(abs(self.desired[0])),
                gap_m=float(self.gaps[j]), continuation_clear=bool(self.continuation_clear[j]),
            )
            result['pedestrian_conflict'] = dict(self.out['pedestrian_conflict'])
        result['result_binding'] = fingerprint(result)
        if not self.budget.check():
            raise ValueError(self.budget.reason)
        # A rejected join or sweep must not move the route cursor.
        self.controller._section, self.controller._progress, self.controller._section_prefix = (
            self.section,
            self.section_progress,
            self.section_prefix,
        )
        self.controller._cusp_yaw = self.align_cusp
        self.controller._linear_brake_key, self.controller._terminal_yaw = self.linear_brake_key, self.terminal_yaw
        # Keep the route tangent through a verified realignment. Dropping
        # it here would turn the next local join into a new approach heading.
        previous = self.controller._people_plan
        memory = self.timed.encounter if self.timed is not None else None
        memory = memory or self.pending_encounter
        self.controller._encounter = (self.people_key, memory) if memory else None
        self.controller._people_plan = None
        if self.timed is not None and self.paces[j].offset_m:
            self.controller._people_plan = (self.people_key, self.timed.max_offset_m, self.now)
        elif self.bypassing and self.timed is not None and (self.heading > self.yaw_tol or self.separation > self.pos_tol):
            self.controller._people_plan = (*previous[:2], self.now)
        if self.section_handoff:
            self.out['section_handoff']['status'] = 'joined'
        self.controller.result = result
        self.out.update(
            status='candidate',
            reason=None,
            velocity=self.desired.tolist(),
            trajectory_as_of=self.feedback['stamp_s'],
            trajectory_binding=result['result_binding'],
            source_scene_binding=self.scene.record['input_fingerprint'],
            reference_binding=self.reference['binding'],
            reference_as_of=self.reference['as_of'],
            continuation=False,
        )
        if self.yielded:
            self.out['yielding_to_person'] = True
        if self.verified_index is not None:
            self.out['verified_path_index'] = int(self.controller._route_indices[self.verified_index])
