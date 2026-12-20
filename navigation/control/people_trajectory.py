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

    MAX_OFFSET_FACTOR = 1.5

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
        self.detour_span = 0.
        self.detour_bounds = None
        self.crossing = False
        self.follow_approach = False
        self.meeting = None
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

    def meeting_candidate(self, people, geometry, now, yaw_tolerance, *, continuing=False):
        """Try a short move with a stopping tail, relative to one approaching track."""
        if (self.gear != 1 or not self.motion.get('allow_in_place_rotation')
                or len(people.tracks) != 1 or not people.known[0]):
            return None
        velocity = people.velocity[0]
        speed = np.linalg.norm(velocity)
        clearance = people.planning_clearance_m
        horizon = self.settings['prediction_s']
        if speed * (2 * horizon) <= clearance:
            return None
        delta = people.positions(now)[0][0, 0] - self.start[:2]
        axis = -velocity / speed
        ahead = delta @ axis
        reach = (self.motion['max_forward_mps'] + speed) * self.time[-1]
        if not 0. < ahead < reach:
            return None
        lateral = axis[0] * delta[1] - axis[1] * delta[0]
        angle = wrap(self.start[2] - np.arctan2(axis[1], axis[0]))
        half = np.max(abs(geometry.footprint[:, 1]))
        radius = people.radii[0]
        span = half + radius + clearance
        age = now - people.tracks[0]['last_observed']
        forward = delta @ np.array([np.cos(self.start[2]), np.sin(self.start[2])])
        skew = np.arctan2(half, span)
        if not continuing and (abs(angle) >= np.pi / 4 or forward <= 0.):
            return None
        if abs(angle) < skew and abs(lateral) > radius:
            return None
        accel, brake, _, _, turn_accel, turn_brake = motion_rates(self.motion)
        aim = np.arctan2(span, half)
        rate = max(self.min_w, np.sqrt(turn_accel * aim / 2.))
        if abs(angle) < np.pi / 2 and abs(lateral) < radius + half:
            # Turn away from the line of approach before entering the near
            # field. Leave enough time to translate out of it from rest.
            side = -1. if lateral >= 0. else 1.
            error = side * aim - angle
            v, w = self.initial
            stopping_angle = abs(w) * (self.response + abs(w) / (2 * turn_brake))
            turn = np.sign(error) * min(rate, max(self.min_w, np.sqrt(2 * abs(error) * turn_accel)))
            if abs(error) <= stopping_angle + yaw_tolerance / 2 and w * error >= 0.:
                turn = 0.
            release = np.max(geometry.footprint[:, 0]) + speed * (np.sqrt(2 * span / accel) + self.response)
            # A prediction alone can cross the release distance while an
            # unobserved person is stepping into the turn. In that case
            # finish at least half the turn before accelerating laterally.
            supported = ahead + speed * age <= release
            approach = max(self.min_v, accel * horizon)
            linear = approach if abs(angle) < skew else 0.
            if side * angle < -aim / 2:
                linear, turn = 0., side * rate
            elif ahead <= release and side * angle >= skew and (supported or side * angle >= aim / 2):
                linear = max(self.min_v, v + accel * horizon)
            elif v > 0. and turn * w >= 0.:
                # Translation and steering share the actuator ramp. A missed
                # cycle can leave little forward speed but a large turn left.
                # Account for observation lag up to the response interval.
                turn_time = max(v / brake, min(age, self.response))
                turn = side * max(self.min_w, min(rate, abs(w) + turn_accel * turn_time))
        else:
            # If the person cuts across the turned bow, brake and unwind
            # instead of following them laterally into the blind area.
            if (abs(angle) <= aim / 2 or not 0. < forward < geometry.radius + radius + span
                    or np.linalg.norm(delta) >= reach + geometry.radius):
                return None
            side = np.sign(angle)
            linear, turn = 0., -side * rate
        if age > people.config['max_observation_age_s'] and self.initial[0] <= self.min_v:
            linear = 0.
        return Pace(float(side * span), 0.), (linear, turn)

    def interaction(self, model, groups, geometry, margin, now, cycle_s):
        """The central pace and a previously selected detour use the same rollout."""
        self.detour_span = 0.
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
                self.crossing = len(nearby.tracks) == 1 and not group_conflict and bool(crosses[0])
                pace_limit = None
                if offset_needed:
                    # A person can miss the centre course but enter a side lane.
                    # Compare predicted positions at matching times, including the
                    # widest offset offered by candidates().
                    self.detour_span = float(np.max(abs(geometry.footprint[:, 1])) +
                                             model.config['body_radius_m'] + needed_clearance)
                    centres, radii = model.positions(now + self.time)
                    distance = np.linalg.norm(centres - nominal[:, None, :2], axis=-1)
                    reach = pad + self.MAX_OFFSET_FACTOR * self.detour_span + radii
                    corridor = model._subset((distance <= reach).any(axis=0))
                    # The static side envelope is meaningful when track motion
                    # over the rollout fits inside the added passing clearance.
                    displacement = np.linalg.norm(nearby.velocity, axis=1) * self.time[-1]
                    if len(corridor.tracks) == 1 and np.all(nearby.known & (displacement <= model.planning_clearance_m)):
                        self.detour_bounds = self._detour_bounds(nominal, sustained, geometry, needed_clearance, now)
                    # A side maneuver can be revised on later observations
                    # while a stop from the current posture still has time.
                    # Reserve the next control period inside the near horizon.
                    heading = self.gear * np.array([np.cos(self.start[2]), np.sin(self.start[2])])
                    incoming = corridor._subset(corridor.known & (
                        (corridor.velocity @ heading) * self.time[-1] < -model.planning_clearance_m))
                    if incoming.tracks:
                        _, brake, _ = self.roll([Pace(0., 0.)])
                        near_horizon = self.settings['prediction_s']
                        recovery_window = min(self.time[-1], 3. * near_horizon)
                        braking = incoming.check(np.c_[self.time, brake[0]], geometry, margin,
                                                 start_time=now, hard_until=recovery_window)
                        if braking['valid']:
                            # When the incoming path runs through the vehicle
                            # centre, either side is still plausible. Approach
                            # more slowly until a pass needs to be committed.
                            reserve = 0.
                            if len(incoming.tracks) == 1:
                                velocity = incoming.velocity[0]
                                dx,dy = incoming.xy[0] - self.start[:2]
                                if abs(dx*velocity[1]-dy*velocity[0]) <= np.linalg.norm(velocity)*incoming.radii[0]:
                                    gap = braking['minimum_forecast_clearance_m']
                                    reserve = self.response * np.clip(gap / model.planning_clearance_m, 0., 1.)
                            pace_limit = self.brake * max(0., near_horizon - cycle_s - reserve)
                return True, offset_needed, pace_limit
        risk_people = model.near_path(nominal[:, :2], now, now + self.time[-1], pad, include_risk=True)
        peak, _ = risk_people.risk(nominal, self.time, geometry, start_time=now)
        if peak >= .35 and len(risk_people.tracks) == 1 and not group_conflict:
            self.crossing = bool(self._crossing_tracks(nominal, risk_people, now)[0])
        speed_limit = None
        if risk_people.tracks:
            adjacent = risk_people._subset(~risk_people.known | (
                np.linalg.norm(risk_people.velocity, axis=1) * self.time[-1] < model.planning_clearance_m))
            # _subset returns the original model when every track qualifies.
            uncertain = peak if adjacent is risk_people else adjacent.risk(
                nominal, self.time, geometry, start_time=now
            )[0]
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
            lanes = np.broadcast_to(np.array([span / 3., 2. * span / 3., span, self.MAX_OFFSET_FACTOR * span])[:, None], (4, 2)).copy()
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
        if self.meeting is not None and span > 0.:
            pace, (linear, turn) = self.meeting
            paces.insert(1, pace)
            targets = np.insert(targets, 1, [min(first_limit, linear), turn], axis=0)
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
        # A common first setpoint can have different continuations. Only
        # identical setpoints AND identical pace schedules share a rollout.
        unique = {}
        for i, (pace, target) in enumerate(zip(paces[:max_candidates], targets)):
            unique.setdefault((pace, *target), i)
        indices = list(unique.values())
        return [paces[i] for i in indices], targets[indices]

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
        if self.follow_approach and self.stop:
            # Fast and slow courses can end at exactly the same stand-off.
            # Credit earlier progress only up to the acceptable stopping region.
            remaining = max(0., self.arc[-1] - self.progress - self.goal_tolerance)
            early = np.clip(projected[:, self.near_steps] - self.progress, 0., remaining)
            gained += np.where(continuation_clear, np.minimum(early, travel[:, self.near_steps - 1]), 0.)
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
            braking_s = 2 * settings['prediction_s']
            conflicts, pressure = _timed_conflicts(poses, self.time, model, now, geometry, margin,
                braking_s, np.interp(self.progress, self.arc, self.headings), self.gear, self.response)
            cost += conflicts
            if pressure:
                # Exchange forward travel for room to straighten out. A small
                # turn while braking can still outrank a complete stop.
                recovery = braking_s * abs(targets[:, 0]) + settings['lookahead_m'] * heading_error[:, self.near_steps]
                cost += 2 * pressure * model.comfort * settings['path_weight'] * recovery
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


def _oncoming_pressure(delta, velocity, radii, tangent, turn, half_width, margin, comfort, horizon, latency):
    """Weight recovery by shared lateral motion and exposure before the next correction."""
    along = velocity @ tangent
    normal = np.array([-tangent[1], tangent[0]])
    closing = (delta @ tangent > 0.) & (along * horizon < -comfort)
    if not closing.any():
        return 0.
    drift = (velocity @ normal) * np.sin(turn) * horizon / comfort
    shared = np.clip(2 * drift - 1., 0., 1.)
    # A straight approach matters only where the pedestrian's projected line
    # passes the chair centre and the pedestrian is in the travel corridor.
    line_distance = abs(delta[:, 0] * velocity[:, 1] - delta[:, 1] * velocity[:, 0]) / np.linalg.norm(velocity, axis=1)
    separation = np.maximum(line_distance, abs(delta @ normal) - half_width)
    overlap = np.clip(1. - (separation - radii - margin) / comfort, 0., 1.)
    approach = np.clip(-along * latency / comfort, 0., 1.)
    exposure = overlap * approach * np.clip(1. + drift, 0., 1.)
    return float(np.maximum(shared, exposure)[closing].max())


def _timed_conflicts(poses, times, model, now, geometry, margin, braking_s, yaw, gear, response):
    """Score collisions, optional braking and available room for steering corrections."""
    centre, radius = model.positions(now + times)
    distance = footprint_distances(poses, centre, geometry)
    clearance = np.min(distance - radius - margin, axis=-1)
    conflict = clearance <= 0.
    first = np.min(np.where(conflict, times, np.inf), axis=1)
    urgency = np.maximum(0., times[-1] - first) / times[-1]
    cost = np.any(conflict, axis=1) * 4. + 4. * urgency + np.sum(np.maximum(0., -clearance), axis=1)
    # Keep the measured position extrapolated to 'now'. Only the optional
    # short-horizon score considers braking, never the hard collision test.
    comfort = model.planning_clearance_m
    travel = np.linalg.norm(model.velocity, axis=1) * braking_s
    moving = model.known & (travel > comfort)
    if not moving.any() or not model.comfort:
        return cost, 0.
    # For a transverse crossing only compare the braking interval. An
    # oncoming person who stops may still be in our lane one interval later.
    tangent = gear * np.array([np.cos(yaw), np.sin(yaw)])
    along = model.velocity @ tangent
    incoming = along * braking_s < -comfort
    horizon = np.where(incoming, 2 * braking_s, braking_s)
    end = np.searchsorted(times, horizon.max(), side='right')
    reach = np.linalg.norm(poses[:, :end, :2] - poses[0, 0, :2], axis=-1).max()
    bound = geometry.radius + radius[0] + margin + comfort + .5 * travel + reach
    delta = centre[0] - poses[0, 0, :2]
    near = moving & (np.linalg.norm(delta, axis=1) <= bound)
    pressure = 0.
    if near.any():
        # Prediction advances the box timestamp, not the last sighting of each person.
        observed = np.array([model.tracks[i]['last_observed'] for i in np.flatnonzero(near)])
        latency = response + np.maximum(0., now - observed)
        pressure = _oncoming_pressure(
            delta[near], model.velocity[near], radius[0, near], tangent, poses[0, 0, 2] - yaw,
            np.max(abs(geometry.footprint[:, 1])), margin, comfort, times[-1], latency)
        end = np.searchsorted(times, horizon[near].max(), side='right')
        t = np.minimum(times[:end], braking_s)
        slowed = centre[0, near] + (t - .5 * t**2 / braking_s)[:, None, None] * model.velocity[near]
        gaps = footprint_distances(poses[:, :end], slowed, geometry) - radius[0, near] - margin
        gaps[:, times[:end, None] > horizon[near]] = np.inf
        risk = np.clip(1. - gaps.min(axis=2) / comfort, 0., 1.)
        cost += model.comfort * (risk.max(axis=1) + risk.mean(axis=1))
    return cost, pressure
