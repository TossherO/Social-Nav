"""Compare timed forward corridors before joining them to the reference action."""
from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from navigation.kinematics import (
    advance, minimum_turning_radius, motion_rates, ramp_path, sample_trajectory, stopping_time, velocity_step,
)
from .collision import CertificationBudget, SweepChecker
from .footprint import polygon_status, wrap
from .map_keepout import sweep_hits_segments
from .motion import interpolate_se2
from .people import footprint_risk
from .rolling import cropped_occupancy
from .rollout import project_action, segments


# Bound optional corridor search independently of DWA's final certification.
_COMPARISON_BUDGET_S = .025
_MAX_MAP_SAMPLES = 350
_MAX_CROP_CELLS = 250000
_PATH_STEP_M = .12
_TIME_STEP_S = .25
# Maximum first and second derivatives of the unit quintic lateral ramp.
_RAMP_SLOPE = 1.875
_RAMP_CURVATURE = 10./np.sqrt(3.)


def _pose_at(path, arc, distance):
    return np.stack([np.interp(distance, arc, column) for column in
                     (path[:, 0], path[:, 1], np.unwrap(path[:, 2]))], axis=-1)


def _smoothstep(value):
    u = np.clip(value, 0., 1.)
    return u**3 * (10. + u * (-15. + 6. * u))


def _geometry_candidate(path, arc, start, past, end, offset, ramp):
    # Match the original tangent at both ends of the lateral ramp.
    s = np.linspace(start, end, int(np.ceil((end-start)/_PATH_STEP_M))+1)
    base = _pose_at(path, arc, s)
    lateral = offset * _smoothstep((s-start)/ramp) * (1.-_smoothstep((s-past)/(end-past)))
    normal = np.c_[-np.sin(base[:, 2]), np.cos(base[:, 2])]
    xy = base[:, :2]+lateral[:, None]*normal
    yaw = np.arctan2(*np.gradient(xy, s, axis=0)[:, ::-1].T)
    yaw[[0, -1]] = base[[0, -1], 2]
    return np.c_[xy, yaw], s


def _rejoined_path(maneuver, reference, arc, end):
    # Skip coincident knots to keep all segments valid for CPU and CUDA.
    suffix = np.searchsorted(arc, end+1e-7, side='right')
    return np.vstack((maneuver, reference[suffix:])), suffix


def detour_curve_speed(signed_curve, length, motion):
    """Reserve angular acceleration for the curvature changes of a side shift."""
    _, _, _, _, acceleration, braking = motion_rates(motion)
    spacing = .5*(length[:-1]+length[1:])
    curvature_rate = abs(np.diff(signed_curve))/spacing
    pair_speed = np.sqrt(.65*min(acceleration, braking)/np.maximum(curvature_rate, 1e-8))
    return np.minimum(np.r_[np.inf, pair_speed], np.r_[pair_speed, np.inf])


def _timed_poses(path, start, initial, times, motion, *, speed=None, track=False):
    """Time a corridor under curvature and forward acceleration limits."""
    if len(path)==2:
        # A terminal edge can begin and end at rest. Its interior still has
        # attainable nonzero speed under the acceleration and braking limits.
        middle = (path[0]+path[1])/2
        middle[2] = path[0, 2]+wrap(path[1, 2]-path[0, 2])/2
        path = np.vstack((path[0], middle, path[1]))
    _, _, edge, arc = segments(path)
    signed = wrap(np.diff(path[:, 2]))/edge
    curve = np.r_[abs(signed), 0.]
    top = motion['max_forward_mps'] if speed is None else speed
    limit = np.minimum.reduce((np.full(len(path), top),
        .8*motion['max_angular_rps']/np.maximum(curve, 1e-8),
        np.r_[detour_curve_speed(signed, edge, motion), top]))
    accel, brake, *_ = motion_rates(motion)
    # Enforce the speed at upcoming bends before entering them.
    v2 = limit**2
    v2[-1] = 0.
    for k in range(len(edge)-1, -1, -1):
        v2[k] = min(v2[k], v2[k+1]+2*brake*edge[k])
    v2[0] = max(0., initial[0])**2
    for k, distance in enumerate(edge):
        v2[k+1] = max(v2[k]-2*brake*distance, min(v2[k+1], v2[k]+2*accel*distance))
    rates = np.sqrt(v2)
    duration = 2*edge/np.maximum(.01, rates[:-1]+rates[1:])
    schedule = np.r_[0., np.cumsum(duration)]
    interval = np.clip(np.searchsorted(schedule, times, side='right')-1, 0, len(edge)-1)
    elapsed = np.minimum(times-schedule[interval], duration[interval])
    acceleration = (rates[interval+1]-rates[interval])/duration[interval]
    distances = arc[interval]+elapsed*(rates[interval]+.5*acceleration*elapsed)
    poses = _pose_at(path, arc, distances)
    if track:
        # Check the launch using the same bounded twist propagation as DWA,
        # including a measured heading/angular rate at the start of the ramp.
        pose, rate, progress = start.copy(), initial.copy(), 0.
        for i, dt in enumerate(np.diff(times), 1):
            if times[i] > 1.0:break
            target = _pose_at(path, arc, min(arc[-1], progress+.8))
            delta = target[:2]-pose[:2]
            bearing = wrap(np.arctan2(delta[1], delta[0])-pose[2])
            curvature = 2*np.sin(bearing)/max(.2, np.linalg.norm(delta))
            radius = minimum_turning_radius(motion)
            if radius is not None:
                curvature = np.clip(curvature, -1/radius, 1/radius)
            v = min(top, np.interp(progress, arc, limit),
                    motion['max_angular_rps']/max(1e-8, abs(curvature)))
            after = velocity_step(rate, [v, v*curvature], motion, dt)
            pose = advance(pose, (rate+after)/2, dt)
            rate = after
            progress = project_action(pose, path, 1, lower=progress, upper=progress+top*dt+.1)[2]
            error = pose-poses[i]
            error[2] = wrap(error[2])
            blend = np.maximum(0., 1.-(distances[i:]-distances[i])/.8)
            poses[i:] += blend[:, None]*error
    poses[0] = start
    return poses, float(schedule[-1]), distances


@dataclass
class _ActiveDetour:
    context: tuple
    source: str
    person: tuple
    side: int
    path: np.ndarray
    progress: float = 0.
    validation: tuple | None = None
    last_person_xy: np.ndarray | None = None
    last_person_observed_s: float | None = None
    blocked_since: float | None = None
    blocked_reason: tuple | None = None


@dataclass
class _Option:
    path: np.ndarray
    timed: np.ndarray
    speed: float
    arrival: float | None
    progress: np.ndarray
    offset: float = 0.
    end: float | None = None
    guidance: np.ndarray | None = None
    forecast_path: np.ndarray | None = None
    braking: np.ndarray | None = None
    peak: float = 0.
    mean: float = 0.
    score: float = 0.

    @property
    def side(self):
        return int(np.sign(self.offset))

    @property
    def kind(self):
        if self.side:
            return 'side'
        return 'brake' if self.braking is not None else 'reference'


class PedestrianDetour:
    def __init__(self, settings, planning, motion, geometry, max_samples):
        self.lookahead = settings.get('interaction_horizon_s', 4.8)
        self.max_evidence_age = settings.get('max_evidence_age_s', .65)
        if (type(self.lookahead) not in (int, float) or
                not 3.<=self.lookahead<=6. or type(self.max_evidence_age) not in (int, float) or
                not 0.<self.max_evidence_age<=planning['people']['max_track_age_s']):
            raise ValueError('Invalid pedestrian detour settings')
        self.planning, self.motion, self.geometry = planning, motion, geometry
        self.sweep, self.max_samples = SweepChecker(), max_samples
        self.static_sweep = SweepChecker()
        self.active = None

    def _map_crop(self, grid, span, margin):
        padding = self.geometry.radius+margin+2*grid.metadata['resolution']
        try:
            cropped, _ = cropped_occupancy(grid, span[:, :2], padding, max_cells=_MAX_CROP_CELLS)
        except ValueError:
            return None
        return cropped

    def _map_check(self, path, grid, binding, margin, budget, *, sweep=None, polygon_check=polygon_status,
                   map_keepout_segments=()):
        limit = min(_MAX_MAP_SAMPLES, self.max_samples)
        try:
            dense, padding = interpolate_se2(path, grid.metadata['resolution'], limit)
        except ValueError:
            return 'geometry_sampling_budget'
        if sweep_hits_segments(map_keepout_segments, self.geometry, dense, margin+padding):
            return 'map_keepout_segment'
        checker = self.sweep if sweep is None else sweep
        status = checker.check(grid, self.geometry, dense, margin+padding, limit,
                               binding=binding, budget=budget, polygon_check=polygon_check)['status']
        return status if budget.check() else budget.reason

    def select(self, path, projection, start, initial, *, model, grid, binding, now, context,
               source, retained, map_transform, prior, margin, deadline, stopping_prefix=False,
               polygon_check=None, map_keepout_segments=()):
        """Return guidance only, with its original forward action endpoint unchanged."""
        began = time.perf_counter()
        budget = CertificationBudget(min(deadline, began+_COMPARISON_BUDGET_S), _MAX_MAP_SAMPLES)
        details = dict(status='retain', reason=None, side=None, candidates=[])
        check_key = (binding, map_transform.tobytes(), source,
                     tuple(segment.tobytes() for segment in map_keepout_segments))

        def result(reason, guidance=None, projected=None, *, status='retain'):
            details.update(status=status, reason=reason, compute_ms=(time.perf_counter()-began)*1000)
            return guidance, projected, details

        def blocked(reason, *, evidence=None):
            evidence = model.as_of if evidence is None else evidence
            if active.blocked_since is None or (reason, details.get('conflicting_identity'))!=active.blocked_reason:
                active.blocked_since = evidence
                active.blocked_reason = reason, details.get('conflicting_identity')
            details['request_replan'] = (evidence-active.blocked_since >=
                                         min(.7, model.config['max_track_age_s']))
            return result(reason, status='blocked')

        def endpoint_tail(poses, position):
            i, ratio, _, pose = position
            return np.vstack([pose, poses[i+1+int(ratio>=1.-1e-8):]])

        def local_polygon_check(_cropped, polygon, padding):
            # The native footprint evidence is tied to the full local snapshot.
            return polygon_check(grid, polygon, padding)

        local_check = polygon_status if polygon_check is None else local_polygon_check
        clearance = self.planning['safety_margin_m']+margin

        if self.active is None and not model.tracks:
            return result('no_people')
        _, _, _, arc = segments(path)
        from .planner import transform_poses
        active = self.active
        if active is not None and (active.context != context or (active.source != source and not retained)):
            self.active = active = None
        if active is not None:
            detour = transform_poses(active.path, map_transform)
            _, _, base_end, rejoin = project_action(detour[-1], path, 1)
            reconnect = (np.linalg.norm(rejoin[:2]-detour[-1, :2])<=1e-5 and
                         abs(wrap(rejoin[2]-detour[-1, 2]))<=1e-5)
            if not reconnect:
                if stopping_prefix and (retained or active.source==source):
                    active.source = source
                    details.update(side=active.side, person_identity=list(active.person))
                    return blocked('reference_prefix_pending')
                self.active = None
                return result('reference_changed')
            if (projection[2]>=base_end-.12 and np.linalg.norm(start[:2]-projection[3][:2])<=.09 and
                    abs(wrap(start[2]-projection[3][2]))<=.2):
                self.active = None
                return result('rejoined', status='completed')
            active.source = source
            guidance, _ = _rejoined_path(detour, path, arc, base_end)
            position = project_action(start, guidance, 1, lower=max(0., active.progress-.2),
                                      upper=active.progress+.45)
            active.progress = max(active.progress, position[2])
            details['side'] = active.side
            details['person_identity'] = list(active.person)
            if np.linalg.norm(start[:2]-position[3][:2])>.27 or abs(wrap(start[2]-position[3][2]))>.50:
                self.active = None
                return result('tracking_error')
            if (active.validation is None or active.validation[0]!=check_key or
                    active.validation[1]<clearance):
                # Only revalidate the part we inserted. The live reference
                # scheduler owns everything after the unchanged rejoin pose.
                remaining_detour = endpoint_tail(detour, position) if position[0]<len(detour)-1 else detour[-1:]
                if len(remaining_detour)>1:
                    cropped = self._map_crop(grid, remaining_detour, clearance)
                    state = ('geometry_extent' if cropped is None else
                             self._map_check(remaining_detour, cropped, binding, clearance, budget,
                                             polygon_check=local_check, map_keepout_segments=map_keepout_segments))
                    if state!='free':
                        return blocked('remaining_'+state)
                active.validation = check_key, clearance
            # A missed track cannot make a committed pass immediately free.
            # After the back of the chair clears the last observed centre, the
            # checked rejoin remains useful even if the track has left view.
            fresh = False
            if active.person in model.ids:
                person_index = model.ids.index(active.person)
                observed = model.tracks[person_index]['last_observed']
                fresh = now-observed <= self.max_evidence_age
                if fresh and (active.last_person_observed_s is None or observed > active.last_person_observed_s):
                    active.last_person_xy = model.positions([observed])[0][0, person_index]
                    active.last_person_observed_s = observed
            if (not fresh and active.last_person_xy is not None and
                    (start[:2]-active.last_person_xy)@np.array([np.cos(rejoin[2]), np.sin(rejoin[2])])
                    < self.geometry.radius+model.config['body_radius_m']):
                return blocked('person_observation_missing')
            details.update(rejoin_progress_m=base_end, rejoin_pose=active.path[-1].tolist())
            horizon = self._horizon(model, now)
            if horizon > model.config['sample_s'] and model.tracks and budget.check():
                times = self._times(horizon)
                remaining = self._path_span(guidance, segments(guidance)[3], position[2], initial, horizon)
                if remaining is not None:
                    # Recompute the speed tradeoff using the original time stamps
                    # and every relevant pedestrian, including new arrivals.
                    forecasts = list(self._time_options(remaining, start, initial, times, track=True))
                    nominal = self._body_check(forecasts[0], model, times, now, margin)
                    ranked = self._rank(forecasts, model, times, now)
                    motion_available = False
                    for option in ranked:
                        if not budget.check():
                            break
                        check = nominal if option is forecasts[0] else self._body_check(option, model, times, now, margin)
                        if check['valid']:
                            motion_available = budget.check()
                            details['track_checked_side'] = motion_available and fresh and option.speed > 0.
                            details.pop('conflicting_identity', None)
                            if fresh and option.speed < self.motion['max_forward_mps']:
                                details['speed_limit_mps'] = option.speed
                            break
                        details['conflicting_identity'] = check.get('critical_identity')
                    conflict = details.get('conflicting_identity')
                    if budget.check() and not motion_available and conflict is not None:
                        details.pop('rejoin_pose')
                        sample = model.tracks[model.ids.index(tuple(conflict))]['last_observed']
                        return blocked('person_conflict_on_selected_side', evidence=sample)
            details.setdefault('track_checked_side', False)
            active.blocked_since = None
            active.blocked_reason = None
            return result('validated', guidance, position, status='active')

        if not model.tracks:
            return result('no_people')
        current = projection[2]
        if (np.linalg.norm(start[:2]-projection[3][:2])>.15 or abs(wrap(start[2]-projection[3][2]))>.22 or
                initial[0]<-.01):
            return result('outside_entry_tolerance')
        horizon = self._horizon(model, now)
        details['observation_age_s'] = now-model.origin
        if horizon < 2*model.config['sample_s'] or arc[-1]-current < _PATH_STEP_M:
            return result('insufficient_reference')
        details['interaction_horizon_s'] = horizon
        times = self._times(horizon)
        base = self._path_span(path, arc, current, initial, horizon)
        reach = max(initial[0], self.motion['max_forward_mps'])*horizon
        # Bound the candidate centres by the reachable reference run and the
        # greatest lateral ramp it could contain. Keep the entire soft kernel
        # support, as a distant-looking track can still enter the corridor.
        lateral = (reach+self.geometry.radius)/_RAMP_SLOPE
        full_model = model
        model = model.near_path(np.vstack((start[:2], base[:, :2])), now, now+horizon,
                                self.geometry.radius+margin+lateral, include_risk=True)
        details['comparison_tracks'] = len(model.tracks)
        if not model.tracks:
            return result('people_outside_corridor')
        options = list(self._time_options(base, start, initial, times))
        direct = options[0]
        direct_check = model.check(np.c_[times, direct.timed], self.geometry, margin=margin, start_time=now)
        critical = direct_check.get('critical_identity')
        if critical is None:
            return result(direct_check['reason'] or 'no_people')
        index = model.ids.index(tuple(critical))
        encounter = direct_check['critical_relative_time_s']
        details.update(person_identity=critical, conflict_time_s=encounter)
        options.append(self._brake_option(base, start, initial, times))
        fresh = now-model.tracks[index]['last_observed'] <= self.max_evidence_age
        if fresh and model.known[index]:
            options.extend(self._side_options(path, arc, current, direct, times, encounter, model, index,
                                               start, initial, now))
        if not budget.check():
            return result(budget.reason)
        ranked = self._rank(options, model, times, now)
        map_inverse = np.linalg.inv(map_transform)
        held = full_model.stationary()
        geometry_checks = {}
        for option in ranked:
            if not budget.check():
                return result(budget.reason)
            entry = dict(kind=option.kind, risk_peak=option.peak, risk_mean=option.mean,
                         progress_m=float(option.progress[-1]), arrival_s=option.arrival, speed_mps=option.speed,
                         score=option.score, valid=False)
            details['candidates'].append(entry)
            if option.side:
                entry.update(side=option.side, shift_m=abs(option.offset))
                previous = geometry_checks.get(id(option.path))
                if previous is not None:
                    entry.update(previous)
                    continue
            check = direct_check if option is direct else self._body_check(option, full_model, times, now, margin)
            entry['person_gap_m'] = check['minimum_clearance_m']
            if not check['valid']:
                entry.update(reason=check['reason'], conflicting_identity=check.get('critical_identity'))
                continue
            if not option.side:
                entry['valid'] = True
                if option.speed < direct.speed:
                    details['speed_limit_mps'] = option.speed
                    return result('yield_to_stop' if option.braking is not None else 'yield_at_lower_speed')
                return result('direct_clear')
            tracked, _, _ = _timed_poses(option.forecast_path, start, initial, times, self.motion,
                                          speed=option.speed, track=True)
            check = self._body_check(option, full_model, times, now, margin, poses=tracked)
            if not check['valid']:
                entry.update(reason='launch_person_conflict', conflicting_identity=check.get('critical_identity'))
                continue
            rejoin_people = held.near_path(option.path[:, :2], now, now, self.geometry.radius+margin)
            if rejoin_people.tracks:
                # Occupants with no measured motion cannot be timed out of the
                # remainder of the proposed path past the interaction window.
                shape_times = np.linspace(0., horizon, len(option.path))
                proof = rejoin_people.check(np.c_[shape_times, option.path], self.geometry, margin=margin, start_time=now)
                if not proof['valid']:
                    entry.update(reason='occupied_rejoin_corridor', conflicting_identity=proof.get('critical_identity'))
                    geometry_checks[id(option.path)] = dict(reason=entry['reason'],
                                                            conflicting_identity=entry['conflicting_identity'])
                    continue
            candidate_map = transform_poses(option.path, map_inverse)
            for poses, cells, checker, label, check_polygon, keepouts in (
                    (option.path, grid, self.sweep, '', local_check, map_keepout_segments),
                    (candidate_map, prior, self.static_sweep, 'static_', polygon_status, ())):
                cropped = self._map_crop(cells, poses, clearance)
                state = ('geometry_extent' if cropped is None else
                         self._map_check(poses, cropped, binding, clearance, budget,
                                         sweep=checker, polygon_check=check_polygon, map_keepout_segments=keepouts))
                if state != 'free':
                    entry['reason'] = label+state
                    geometry_checks[id(option.path)] = dict(reason=entry['reason'])
                    break
            else:
                entry['valid'] = True
                observed = model.tracks[index]['last_observed']
                self.active = _ActiveDetour(context, source, tuple(critical), option.side, candidate_map,
                    validation=(check_key, clearance),
                    last_person_xy=model.positions([observed])[0][0, index], last_person_observed_s=observed)
                details.update(side=option.side, rejoin_progress_m=option.end, rejoin_pose=candidate_map[-1].tolist(),
                               track_checked_side=True)
                if option.speed < direct.speed:
                    details['speed_limit_mps'] = option.speed
                guidance = option.guidance
                return result('selected', guidance, project_action(start, guidance, 1, upper=.4), status='selected')
        if not fresh:
            return result('person_coasting')
        if not model.known[index]:
            return result('person_velocity_unknown')
        return result('no_feasible_corridor')

    def _horizon(self, model, now):
        return min(self.lookahead, model.config['horizon_s']-(now-model.origin)-1e-6)

    @staticmethod
    def _times(horizon):
        return np.linspace(0., horizon, int(np.ceil(horizon/_TIME_STEP_S))+1)

    def _forecast_extent(self, arc, begin, initial, horizon):
        top = max(self.motion['max_forward_mps'], initial[0])
        _, brake, *_ = motion_rates(self.motion)
        return np.searchsorted(arc, begin+top*horizon+top**2/(2*brake), side='right')+1

    def _path_span(self, path, arc, begin, initial, horizon):
        if arc[-1]-begin < 1e-6:
            return None
        # Reuse existing knots to preserve bends and exact endpoint order.
        suffix = np.searchsorted(arc, begin+1e-7, side='right')
        end = self._forecast_extent(arc, begin, initial, horizon)
        return np.vstack((_pose_at(path, arc, begin), path[suffix:end]))

    def _time_options(self, path, start, initial, times, *, reference_arc=None, track=False, side=False):
        top = self.motion['max_forward_mps']
        minimum = (self.motion.get('minimum_command_speeds') or {}).get('forward_mps', top/4)
        # Include intermediate speed caps so the robot can slow before an
        # encounter and accelerate again when the live distribution moves away.
        caps = np.linspace(top, minimum, 4)
        if side:
            # Side-shift geometry can already constrain travel more than a
            # speed cap. Give the nominal shape two distinct slower profiles.
            caps = caps[[0, 2, 3]]
        arc = segments(path)[3]
        last_timed = None
        for speed in caps:
            timed, arrival, distances = _timed_poses(path, start, initial, times, self.motion, speed=speed,
                                                     track=track)
            if last_timed is not None and np.max(abs(timed-last_timed))<1e-6:
                continue
            last_timed = timed
            progress = distances if reference_arc is None else np.interp(distances, arc, reference_arc)
            yield _Option(path, timed, float(speed), arrival, progress)
    def _brake_option(self, path, start, initial, times):
        # Zero is a command target. Preserve both measured rates through
        # braking into a hold. A later observation establishes any restart.
        stop = min(times[-1], float(stopping_time(initial, self.motion)))
        braking = np.array([[0., *start]])
        if stop > 0.:
            braking, _ = ramp_path(start, initial, [0., 0.], self.motion, stop, timed=True)
        stopped = braking[-1, 1:]
        braking_arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(braking[:, 1:3], axis=0), axis=1))]
        travel = braking_arc[-1]
        progress = project_action(stopped, path, 1, upper=travel)[2]
        held_progress = np.interp(times, braking[:, 0], braking_arc)*progress/max(travel, 1e-8)
        if stop < times[-1]:
            braking = np.vstack((braking, [times[-1], *stopped]))
        timed, _ = sample_trajectory(braking, times)
        return _Option(path, timed, 0., None, held_progress, braking=braking)

    def _side_options(self, path, arc, current, direct, times, encounter, model, index, start, initial, now):
        top = self.motion['max_forward_mps']
        radius = minimum_turning_radius(self.motion)
        person = model.positions([now+encounter])[0][0, index]
        encounter_arc = project_action([*person, start[2]], path, 1,
            lower=current, upper=min(arc[-1], current+direct.progress[-1]+self.geometry.radius))[2]
        longitudinal = max(encounter_arc-current, np.interp(encounter, times, direct.progress))
        # Begin returning after the measured body and the robot's rear have
        # cleared. Relative motion determines where the encounter occurs.
        clearance = self.geometry.radius+model.radii[index]
        ramp = min(longitudinal, max(direct.progress[-1]/2., longitudinal-clearance/2.))
        let_go = current+longitudinal+clearance
        end = min(arc[-1], let_go+ramp)
        returning = end-let_go
        if min(ramp, returning) < 2*_PATH_STEP_M:
            return
        # A forward quintic may not exceed the vehicle's turn rate for the
        # candidate travel speed or the specified radius. Bound its tangent to
        # stay inside the forward sector of the action even on a tight turn.
        minimum = (self.motion.get('minimum_command_speeds') or {}).get('forward_mps', top/4)
        kinematics = .8*self.motion['max_angular_rps']/max(minimum, top/2.)
        if radius is not None:
            kinematics = min(kinematics, 1./radius)
        width = min(kinematics*min(ramp, returning)**2/_RAMP_CURVATURE, min(ramp, returning)/_RAMP_SLOPE)
        for fraction in (1/3, 2/3, 1.):
            for side in (-1, 1):
                offset = side*width*fraction
                candidate, reference_arc = _geometry_candidate(path, arc, current, let_go, end, offset, ramp)
                edge = np.diff(candidate[:, :2], axis=0)
                lengths = np.linalg.norm(edge, axis=1)
                heading = wrap(np.diff(candidate[:, 2]))
                if (lengths.min() < 1e-7 or
                        np.any(np.sum(edge*np.c_[np.cos(candidate[:-1, 2]), np.sin(candidate[:-1, 2])], axis=1)<=0.) or
                        radius is not None and np.max(abs(heading)/lengths)>1./radius):
                    continue
                achievable = np.minimum(.8*self.motion['max_angular_rps']/np.maximum(abs(heading)/lengths, 1e-8),
                                        detour_curve_speed(heading/lengths, lengths, self.motion))
                if achievable.min() < minimum:
                    continue
                guidance, suffix = _rejoined_path(candidate, path, arc, end)
                forecast_end = max(len(candidate), self._forecast_extent(arc, current, initial, times[-1])-suffix+
                                   len(candidate))
                forecast = guidance[:forecast_end]
                reference_arc = np.r_[reference_arc, arc[suffix:suffix+len(forecast)-len(candidate)]]-current
                for option in self._time_options(forecast, start, initial, times, reference_arc=reference_arc,
                                                 side=True):
                    option.path = candidate
                    option.offset = offset
                    option.end = end
                    option.guidance = guidance
                    option.forecast_path = forecast
                    yield option

    def _body_check(self, option, model, times, now, margin, *, poses=None):
        if option.braking is not None:
            nearby = model.near_path(option.braking[:, 1:3], now, now+times[-1], self.geometry.radius+margin)
            return nearby.check(option.braking, self.geometry, margin=margin, start_time=now)
        poses = option.timed if poses is None else poses
        nearby = model.near_path(poses[:, :2], now, now+times[-1], self.geometry.radius+margin)
        return nearby.check(np.c_[times, poses], self.geometry, margin=margin, start_time=now)

    def _rank(self, options, model, times, now):
        options = list(options)
        poses = np.asarray([option.timed for option in options])
        peaks, means = footprint_risk(poses, times, *model.risk_inputs(now+times, self.geometry))
        # Compare progress against the distance this reference can still
        # provide. A short terminal segment can finish within the risk
        # horizon, so its useful progress would otherwise be discounted.
        reach = min(self.motion['max_forward_mps']*times[-1], segments(options[0].path)[3][-1])
        for option, peak, mean in zip(options, peaks, means):
            option.peak = float(peak)
            option.mean = float(mean)
            # Progress is expressed on the original reference. Changes in
            # heading and lateral position penalize unnecessary maneuvers.
            yaw_change = np.abs(wrap(np.diff(option.path[:, 2]))).sum()
            # An initial steering ramp can make progress later in the same
            # window. Retain that benefit when comparing with straight creep.
            option.score = float(.7*peak+mean-1.65*option.progress[-1]/reach+
                                 .22*abs(option.offset)/reach+.1*yaw_change)
        # A hold with no evidence of a released corridor is a fallback. The
        # short-horizon controller can still brake on any moving corridor.
        return sorted(options, key=lambda option: (option.braking is not None, option.score))
