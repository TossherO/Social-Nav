"""Bounded, shared time-domain ranking for local pedestrian interactions."""

from dataclasses import dataclass

import numpy as np

from navigation.kinematics import advance, bound_target, motion_rates, velocity_step
from navigation.planning.footprint import wrap
from navigation.planning.people import footprint_distances, footprint_risk
from navigation.planning.rollout import project_progress, segments


@dataclass(frozen=True)
class Pace:
    offset_m: float
    speed_mps: float
    turn_s: float = 0.


class PeopleTrajectories:
    """First hold a velocity setpoint, then follow the same offset at bounded rates."""

    def __init__(self, path, progress, start, initial, gear, speed, stop, motion, settings,
                 goal_tolerance, response, duration):
        a, delta, length, arc = segments(path)
        travel = duration * max(speed, abs(initial[0]))
        first = max(0, int(np.searchsorted(arc, progress - settings['lookahead_m'])) - 1)
        last = min(len(length), int(np.searchsorted(arc, progress + travel + 2 * settings['lookahead_m'])))
        self.path = path[first:last + 1]
        self.arc = arc[first:last + 1] - arc[first]
        self.prepared = a[first:last], delta[first:last], length[first:last], self.arc
        self.progress = progress - arc[first]
        self.stop = stop and last == len(length)
        self.headings = np.unwrap(self.path[:, 2])
        self.start, self.initial, self.gear, self.speed = start, initial, gear, speed
        self.motion, self.settings = motion, settings
        self.goal_tolerance, self.response = goal_tolerance, response
        self.detour_bounds = None
        self.crossing = False
        _, forward_brake, _, reverse_brake, _, _ = motion_rates(motion)
        self.brake = forward_brake if gear > 0 else reverse_brake
        minimum = motion.get('minimum_command_speeds', {})
        self.min_v = minimum.get('forward_mps' if gear > 0 else 'reverse_mps', 0.)
        self.min_w = minimum.get('angular_rps', 0.)
        horizon = settings['prediction_s']
        self.near_steps = max(2, int(np.ceil(horizon / settings['sample_s'])))
        tail_steps = int(np.ceil((duration - horizon) / settings['people_risk_sample_s'] - 1e-9))
        self.time = np.r_[np.linspace(0., horizon, self.near_steps + 1),
                          np.linspace(horizon, duration, tail_steps + 1)[1:]]

    def _target(self, poses, progress, offsets, speeds):
        lookahead = self.settings['lookahead_m']
        remaining = self.arc[-1] - progress
        goal_s = np.minimum(self.arc[-1], progress + lookahead)
        x, y = (np.interp(goal_s, self.arc, self.path[:, axis]) for axis in (0, 1))
        heading = np.interp(goal_s, self.arc, self.headings)
        if self.stop:
            offsets = offsets * np.clip((remaining - lookahead / 2.) / lookahead, 0., 1.)
            lag = self.brake * self.response
            cap = np.sqrt(lag**2 + 2. * self.brake * np.maximum(remaining - self.goal_tolerance, 0.)) - lag
            speeds = np.minimum(speeds, np.where(remaining > self.goal_tolerance,
                                                 np.maximum(self.min_v, cap), 0.))
        else:
            extra = np.maximum(0., lookahead - remaining) * self.gear
            x = x + np.cos(heading) * extra
            y = y + np.sin(heading) * extra
        dx = x - np.sin(heading) * offsets - poses[:, 0]
        dy = y + np.cos(heading) * offsets - poses[:, 1]
        bearing = wrap(np.arctan2(dy, dx) - poses[:, 2])
        curvature = 2. * self.gear * np.sin(bearing) / np.maximum(lookahead / 2., np.hypot(dx, dy))
        turn = curvature * speeds
        turn = np.where(abs(turn) >= self.min_w / 2., np.copysign(np.maximum(abs(turn), self.min_w), turn), 0.)
        targets = bound_target(np.c_[self.gear * speeds, turn], self.motion)
        targets[:, 1] = np.where(abs(targets[:, 1]) >= self.min_w - 1e-9, targets[:, 1], 0.)
        return targets

    def roll(self, paces, first_targets=None):
        offsets, speeds = np.asarray([(pace.offset_m, pace.speed_mps) for pace in paces]).T
        turns = np.array([pace.turn_s for pace in paces])
        count = len(paces)
        poses = np.empty((count, len(self.time), 3))
        poses[:, 0] = self.start
        rates = np.broadcast_to(self.initial, (count, 2))
        progress = np.full(count, self.progress)
        if first_targets is None:
            first_targets = self._target(poses[:, 0], progress, offsets, speeds)
        near_rates = rates
        travel = np.zeros(count)
        near_step = self.settings['prediction_s'] / self.near_steps
        for i, step in enumerate(np.diff(self.time)):
            if i < self.near_steps:
                step = near_step
            if i < self.near_steps:
                target = first_targets
            else:
                target = self._target(poses[:, i], progress, offsets, speeds)
                target = np.where((self.time[i] < turns)[:,None],first_targets,target)
            next_rates = velocity_step(rates, target, self.motion, step)
            average = (rates + next_rates) / 2.
            poses[:, i + 1] = advance(poses[:, i], average, step)
            travel += abs(average[:, 0]) * step
            rates = next_rates
            if i + 1 == self.near_steps:
                near_rates = rates
            if i + 1 >= self.near_steps:
                progress, _, _ = project_progress(poses[:, i + 1, :2], self.path, self.prepared)
                progress = np.clip(progress, self.progress - travel, self.progress + travel)
        return first_targets, poses, near_rates

    def _crossing_tracks(self, nominal, people, now):
        centres, _ = people.positions(now + self.time)
        closest = np.argmin(np.linalg.norm(centres - nominal[:, None, :2], axis=-1), axis=0)
        yaw = nominal[closest, 2]
        tangent = np.c_[np.cos(yaw), np.sin(yaw)]
        normal = np.c_[-tangent[:, 1], tangent[:, 0]]
        lateral = np.abs(np.sum(people.velocity * normal, axis=1))
        longitudinal = np.abs(np.sum(people.velocity * tangent, axis=1))
        return people.known & (lateral > longitudinal) & (lateral * self.time[-1] > people.planning_clearance_m)

    def interaction(self, model, groups, geometry, margin, now, cycle_s):
        """The central pace and a previously selected detour use the same rollout."""
        self.detour_bounds = None
        self.crossing = False
        _, poses, _ = self.roll([Pace(0., self.speed)])
        nominal = poses[0]
        points = np.c_[self.time, nominal]
        group_conflict = bool(groups and
            model.group_cost(points, groups, start_time=now) >= .1 * self.time[-1] * model.config['group_cost'])
        pad = geometry.radius + margin + model.planning_clearance_m
        nearby = model.near_path(nominal[:, :2], now, now + self.time[-1], pad)
        if nearby.tracks:
            needed_clearance = margin + model.planning_clearance_m
            check = nearby.check(points, geometry, needed_clearance, start_time=now)
            if not check['valid']:
                # A transverse flow can clear the current lane with time.
                # Side candidates are useful for a sustained obstruction,
                # such as an approaching, slow or stopped person in that lane.
                crosses = self._crossing_tracks(nominal, nearby, now)
                sustained = nearby._subset(~crosses)
                offset_needed = not crosses.any() or bool(sustained.tracks and not sustained.check(
                    points, geometry, needed_clearance, start_time=now)['valid'])
                self.crossing = len(model.tracks) == 1 and not groups and bool(crosses[0])
                pace_limit = None
                if offset_needed:
                    # The static side envelope is meaningful when track motion
                    # over the rollout fits inside the added passing clearance.
                    displacement = np.linalg.norm(nearby.velocity, axis=1) * self.time[-1]
                    if np.all(nearby.known & (displacement <= model.planning_clearance_m)):
                        span = np.max(abs(geometry.footprint[:, 1])) + model.config['body_radius_m'] + needed_clearance
                        corridor = model.near_path(nominal[:, :2], now, now + self.time[-1], pad + 1.5 * span)
                        # A neighboring person can rule out the compact route
                        # even when that person never approaches the reference.
                        if len(corridor.tracks) == 1:
                            self.detour_bounds = self._detour_bounds(nominal, sustained, geometry, needed_clearance, now)
                    # A side maneuver can be revised on later observations
                    # while a stop from the current posture still has time.
                    # Reserve the next control period inside the near horizon.
                    heading = self.gear * np.array([np.cos(self.start[2]), np.sin(self.start[2])])
                    incoming = model._subset(model.known & (
                        (model.velocity @ heading) * self.time[-1] < -model.planning_clearance_m))
                    if incoming.tracks:
                        _, brake, _ = self.roll([Pace(0., 0.)])
                        near_horizon = self.settings['prediction_s']
                        recovery_window = min(self.time[-1], 3. * near_horizon)
                        if incoming.check(np.c_[self.time, brake[0]], geometry, margin,
                                start_time=now, hard_until=recovery_window)['valid']:
                            pace_limit = self.brake * max(0., near_horizon - cycle_s)
                return True, offset_needed, pace_limit
        risk_people = model.near_path(nominal[:, :2], now, now + self.time[-1], pad, include_risk=True)
        peak, _ = risk_people.risk(nominal, self.time, geometry, start_time=now)
        if peak >= .35 and len(model.tracks) == len(risk_people.tracks) == 1 and not groups:
            self.crossing = bool(self._crossing_tracks(nominal, risk_people, now)[0])
        speed_limit = None
        if risk_people.tracks:
            adjacent = risk_people._subset(~risk_people.known | (
                np.linalg.norm(risk_people.velocity, axis=1) * self.time[-1] < model.planning_clearance_m))
            uncertain, _ = adjacent.risk(nominal, self.time, geometry, start_time=now)
            if uncertain >= .20:
                # Leave enough brake travel for an observed neighbor whose
                # direction of motion is still unclear. Keep their CV estimate
                # and express the uncertainty in the vehicle's approach pace.
                lag = self.brake * self.response
                speed_limit = np.sqrt(lag**2 + 2. * self.brake * model.planning_clearance_m) - lag
        return group_conflict or peak >= .35 or speed_limit is not None, False, speed_limit

    def _detour_bounds(self, nominal, people, geometry, margin, now):
        """Find side offsets at the predicted encounters with the centre course."""
        centres, radii = people.positions(now + self.time)
        conflicts = footprint_distances(nominal, centres, geometry) <= radii + margin
        if not conflicts.any():
            return None
        xy = centres[conflicts]
        progress, _, _ = project_progress(xy, self.path, self.prepared)
        yaw = np.interp(progress, self.arc, self.headings)
        ref_xy = np.stack([np.interp(progress, self.arc, self.path[:, axis]) for axis in (0, 1)], axis=-1)
        lateral = np.sum((xy - ref_xy) * np.c_[-np.sin(yaw), np.cos(yaw)], axis=-1)
        lower, upper = geometry.footprint[:, 1].min(), geometry.footprint[:, 1].max()
        padding = radii[conflicts] + margin
        return min(0., np.min(lateral - upper - padding)), max(0., np.max(lateral - lower + padding))

    def candidates(self, minimum, span, previous, previous_target, ordinary, max_candidates, pivot,
                   alignment_targets, retained_geometry=False, previous_elapsed=0.):
        paces = [Pace(0., 0.)]
        speeds = np.unique(np.clip([self.speed, .67 * self.speed, .34 * self.speed,
                                    self.gear * self.initial[0]], minimum, self.speed))
        paces.extend(Pace(0., float(speed)) for speed in speeds if speed > 0.)
        if span > 0.:
            slow = speeds[1] if retained_geometry and len(speeds)>1 else speeds[len(speeds)//2]
            lanes = np.broadcast_to(np.array([span / 3., 2. * span / 3., span, 1.5 * span])[:, None], (4, 2)).copy()
            if self.detour_bounds is not None:
                needed = np.abs(self.detour_bounds)
                compact = (needed > lanes[0]) & (needed < lanes[2])
                closest = np.where(needed < (lanes[1] + lanes[2]) / 2., 1, 2)
                side = np.flatnonzero(compact)
                lanes[closest[side], side] = needed[side]
            lanes *= [-1., 1.]
            for offset in lanes.ravel():
                paces.extend(Pace(float(offset), float(speed)) for speed in (speeds[-1], slow)
                             if speed > 0.)
        count = len(paces)
        targets = self._target(np.broadcast_to(self.start, (count, 3)), np.full(count, self.progress),
                               np.array([pace.offset_m for pace in paces]),
                               np.array([pace.speed_mps for pace in paces]))
        first_limit = min(self.speed, np.max(abs(ordinary[:, 0]), initial=0.))
        targets[:, 0] = self.gear * np.minimum(abs(targets[:, 0]), first_limit)
        targets = bound_target(targets, self.motion)
        targets[:, 1] = np.where(abs(targets[:, 1]) >= self.min_w - 1e-9, targets[:, 1], 0.)
        if retained_geometry:
            # A short move towards a useful viewpoint can end at rest in
            # verified geometry even when no full-speed continuation is clear.
            moving = [i for i,pace in enumerate(paces) if pace.offset_m==0. and pace.speed_mps>0.]
            for i in moving[:2]:
                paces.append(Pace(0.,0.))
                targets = np.vstack((targets,targets[i]))
        for target in alignment_targets:
            paces.append(Pace(0., 0.))
            targets = np.vstack((targets, target))
        if pivot and span > 0.:
            yaw_rate = min(self.motion['max_angular_rps'],
                           max(self.min_w, motion_rates(self.motion)[4] * self.settings['prediction_s']))
            ref_yaw = np.interp(self.progress, self.arc, self.headings)
            ref_xy = np.array([np.interp(self.progress, self.arc, self.path[:, axis]) for axis in (0, 1)])
            offset = np.dot(self.start[:2] - ref_xy, [-np.sin(ref_yaw), np.cos(ref_yaw)])
            for sign in (-1., 1.):
                for lane in (offset, np.clip(offset + sign * self.gear * span / 3., -1.5 * span, 1.5 * span)):
                    paces.append(Pace(float(lane), float(speeds[len(speeds)//2])))
                    targets = np.vstack((targets, [0., sign * yaw_rate]))
                if retained_geometry:
                    lane=sign*self.gear*span
                    aim=ref_yaw+self.gear*np.arctan2(lane-offset,self.settings['lookahead_m'])
                    error=wrap(aim-self.start[2])
                    angular_rate=motion_rates(self.motion)[4]
                    hold=min(self.time[-1]/2.,np.sqrt(2.*abs(error)/angular_rate))
                    if hold>self.settings['prediction_s']:
                        rate=min(self.motion['max_angular_rps'],max(self.min_w,angular_rate*hold))
                        paces.append(Pace(float(lane),float(speeds[len(speeds)//2]),float(hold)))
                        targets=np.vstack((targets,[0.,np.copysign(rate,error)]))
        if (previous is not None and (span > 0. or previous.offset_m == 0.)
                and (pivot or previous_target[0] != 0. or previous_target[1] == 0.)):
            pace = Pace(previous.offset_m,min(previous.speed_mps,self.speed),max(0.,previous.turn_s-previous_elapsed))
            paces.append(pace)
            target = previous_target.copy()
            target[0] = self.gear * min(abs(target[0]), first_limit)
            if abs(target[0]) < minimum and target[0] != 0.:
                target[:] = 0.
            target = bound_target(target, self.motion)
            if abs(target[1]) < self.min_w - 1e-9:
                target[1] = 0.
            targets = np.vstack((targets, target))
        # Retain the ordinary generator's reachable commands, prioritizing the
        # reference's requested steering rather than arbitrary setpoint order.
        nominal = self._target(self.start[None], np.array([self.progress]), np.zeros(1),
                               np.array([self.speed]))[0]
        ordered = sorted(ordinary.tolist(), key=lambda cmd: np.linalg.norm(cmd - nominal))
        existing = {(pace, *target) for pace, target in zip(paces, targets)}
        limit = min(max_candidates, len(paces) + 2 * self.settings['linear_samples'])
        for v, w in ordered:
            if abs(v) > first_limit + 1e-9:
                continue
            pace = Pace(0., self.speed if v * self.gear > 0. else 0.)
            if (pace, v, w) in existing:
                continue
            paces.append(pace)
            targets = np.vstack((targets, [v, w]))
            if len(paces) >= limit:
                break
        return paces[:max_candidates], targets[:max_candidates]

    def scores(self, paces, targets, poses, model, group_model, groups, geometry, now, margin, previous, prior_target,
               continuation_clear):
        settings = self.settings
        count = len(poses)
        projected, offset, _ = project_progress(poses[:, :, :2].reshape(-1, 2), self.path, self.prepared)
        projected = projected.reshape(count, -1)
        offset = offset.reshape(count, -1)
        ref_yaw = np.interp(projected, self.arc, self.headings)
        heading_error = abs(wrap(ref_yaw - poses[:, :, 2]))
        end = np.where(continuation_clear, projected[:, -1], projected[:, self.near_steps])
        travel = np.cumsum(np.linalg.norm(np.diff(poses[:, :, :2], axis=1), axis=-1), axis=1)
        reach = np.where(continuation_clear, travel[:, -1], travel[:, self.near_steps - 1])
        gained = np.clip(end - self.progress, -reach, reach)
        baseline = (
            -settings['progress_weight'] * gained
            + settings['path_weight'] * (.15 * offset.mean(axis=1) + .025 * offset[:, -1])
            + settings['heading_weight'] * (heading_error.mean(axis=1) + .25 * heading_error[:, -1])
            + settings['change_weight'] * np.linalg.norm(targets - prior_target, axis=1)
        )
        if self.crossing:
            # Compare speeds on the centre course before favouring extra steering.
            centre_targets = self._target(poses[:, 0], np.full(count, self.progress),
                                          np.zeros(count), abs(targets[:, 0]))
            baseline += settings['heading_weight'] * abs(targets[:, 1] - centre_targets[:, 1])
        measured = model._subset(np.array([not track.get('geometry_only') for track in model.tracks], dtype=bool))
        fields, polygons = measured.risk_inputs(now + self.time, geometry)
        peak, mean = footprint_risk(poses, self.time, fields, polygons)
        cost = 2. * (peak + mean)
        if model.tracks:
            cost += _timed_conflicts(poses, self.time, model, now, geometry, margin)
        side = np.sign([pace.offset_m for pace in paces])
        if self.detour_bounds is not None and side.any():
            ref_xy = np.stack([np.interp(projected, self.arc, self.path[:, axis]) for axis in (0, 1)], axis=-1)
            normal = np.stack((-np.sin(ref_yaw), np.cos(ref_yaw)), axis=-1)
            lateral = np.sum((poses[:, :, :2] - ref_xy) * normal, axis=-1)
            lo, hi = self.detour_bounds
            limit = np.where(side < 0., -lo, hi)
            excess = np.maximum(0., side[:, None] * lateral - limit[:, None])
            cost += settings['path_weight'] * (.15 * excess.mean(axis=1) + .25 * excess.max(axis=1))
        if groups:
            cost += [group_model.group_cost(np.c_[self.time, points], groups, start_time=now) for points in poses]
        if previous is not None and previous.offset_m:
            # Keep the side through small numerical changes and penalize
            # crossing back across the path while the interaction persists.
            offset_choices = np.array([pace.offset_m for pace in paces])
            cost += .3 * abs(offset_choices - previous.offset_m)
        return baseline + cost, baseline


def short_social_cost(poses, times, model, risk_people, groups, geometry, now):
    """Score the same near command when terminal, turn, or ramp constraints limit the search."""
    fields, polygons = risk_people.risk_inputs(now + times, geometry)
    peak, mean = footprint_risk(poses, times, fields, polygons)
    cost = 2. * (peak + mean)
    if groups:
        cost += [model.group_cost(np.c_[times, points], groups, start_time=now) for points in poses]
    return cost


def _timed_conflicts(poses, times, model, now, geometry, margin):
    """Prioritize predictive separation using all current CV tracks and bounded motion."""
    centre, radius = model.positions(now + times)
    distance = footprint_distances(poses, centre, geometry)
    clearance = np.min(distance - radius - margin, axis=-1)
    conflict = clearance <= 0.
    first = np.min(np.where(conflict, times, np.inf), axis=1)
    urgency = np.maximum(0., times[-1] - first) / times[-1]
    return np.any(conflict, axis=1) * 4. + 4. * urgency + np.sum(np.maximum(0., -clearance), axis=1)
