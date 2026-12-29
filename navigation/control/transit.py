"""One motion objective for route following and passage through moving crowds."""
from dataclasses import dataclass

import numpy as np
from numba import njit

from navigation.kinematics import (advance, advance_pose, bound_target, integration_rates,
                                   minimum_turning_radius, next_velocity)
from navigation.planning.footprint import wrap
from navigation.planning.people import STOP_SPEED_MPS, footprint_distances
from navigation.planning.rollout import project_point, segments
from .interaction import anticipate


@dataclass(frozen=True)
class Course:
    offset_m: float
    speed_mps: float
    hold_s: float = 0.


def prediction_times(settings, duration):
    """The command prefix must end exactly at the safety prediction horizon."""
    horizon, dt = settings['prediction_s'], settings['sample_s']
    near = max(2, int(np.ceil(horizon / dt)))
    tail = max(0, int(np.ceil((duration - horizon) / dt - 1e-9)))
    return near, np.r_[np.linspace(0., horizon, near + 1), np.linspace(horizon, duration, tail + 1)[1:]]


@njit(cache=True, inline='always')
def _aim(path, heading, arc, station):
    k = np.searchsorted(arc, station, side='right')
    if k == 0:
        return path[0, 0], path[0, 1], heading[0]
    if k >= len(arc):
        return path[-1, 0], path[-1, 1], heading[-1]
    length = arc[k] - arc[k - 1]
    ds = station - arc[k - 1]
    x = path[k - 1, 0] + (path[k, 0] - path[k - 1, 0]) / length * ds
    y = path[k - 1, 1] + (path[k, 1] - path[k - 1, 1]) / length * ds
    yaw = heading[k - 1] + (heading[k] - heading[k - 1]) / length * ds
    return x, y, yaw


@njit(cache=True, nogil=True)
def _roll(path, heading, prepared, start, initial, targets, offsets, speed, holds, intervals, near,
          progress, gear, cruise_limit, reference_speed, lookahead, stop, tolerance, bounds, limits):
    origins, delta, lengths, arc = prepared
    squared = lengths * lengths
    reverse, forward, angular, radius = bounds
    poses = np.empty((len(targets), len(intervals) + 1, 3))
    stations = np.empty((len(targets), len(intervals)))
    errors = np.empty_like(stations)
    prefix = np.empty_like(targets)
    near_distance = np.empty(len(targets))
    distance = np.empty(len(targets))
    for j in range(len(targets)):
        x, y, yaw = start
        v, w = initial
        poses[j, 0] = (x, y, yaw)
        tv, tw = targets[j, 0], targets[j, 1]
        pivot = speed[j] == 0. and tw != 0.
        cruise = min(cruise_limit, (speed[j] + reference_speed) / 2) if speed[j] > 0. else 0.
        travelled = 0.
        elapsed = 0.
        for i, dt in enumerate(intervals):
            if i >= near:
                station = min(progress + travelled, max(progress - travelled, stations[j, i - 1]))
                ax, ay, angle = _aim(path, heading, arc, station + lookahead)
                dx = ax - x - offsets[j] * np.sin(angle)
                dy = ay - y + offsets[j] * np.cos(angle)
                error = (np.arctan2(dy, dx) - yaw + np.pi) % (2 * np.pi) - np.pi
                desired = cruise
                if holds[j] > 0.:
                    desired = min(cruise_limit, speed[j]) if elapsed < holds[j] else cruise_limit
                if stop:
                    desired = min(desired, max(0., arc[-1] - station - tolerance))
                turn = 2 * gear * np.sin(error) * desired / max(lookahead / 2, np.sqrt(dx * dx + dy * dy))
                diff = (angle - yaw + np.pi) % (2 * np.pi) - np.pi
                if pivot and diff * targets[j, 1] > 0.:
                    turn = diff
                tv = min(forward, max(-reverse, gear * desired))
                limit = min(angular, abs(tv) / radius) if radius > 0. else angular
                tw = min(limit, max(-limit, turn))
            av, aw = next_velocity(v, w, tv, tw, dt, limits)
            mean = (av + v) * .5
            x, y, yaw = advance_pose(x, y, yaw, mean, (aw + w) * .5, dt)
            poses[j, i + 1] = (x, y, yaw)
            stations[j, i], errors[j, i] = project_point(x, y, origins, delta, lengths, arc, squared)
            travelled += abs(mean) * dt
            elapsed += dt
            v, w = av, aw
            if i + 1 == near:
                prefix[j] = (v, w)
                near_distance[j] = travelled
        distance[j] = travelled
    return poses, prefix, stations, errors, near_distance, distance


@njit(cache=True, nogil=True)
def _clearances(poses, centres, radii, velocity, polygon_gaps, box, visibility, lidar_x, width, wait,
                near_steps, tail_weight, scale):
    """Minimum per time step, keeping expected clearance separate from timing uncertainty."""
    primary = np.empty((len(poses), poses.shape[1]))
    worst = np.empty_like(primary)
    overlap = np.empty_like(primary)
    left, bottom, right, top = box
    for j in range(len(poses)):
        for i in range(poses.shape[1]):
            px, py, yaw = poses[j, i]
            c, s = np.cos(yaw), np.sin(yaw)
            gap, blind = np.inf, 0.
            for h in range(len(centres)):
                for k in range(centres.shape[2]):
                    dx = centres[h, i, k, 0] - px
                    dy = centres[h, i, k, 1] - py
                    x, y = c * dx + s * dy, c * dy - s * dx
                    if polygon_gaps.size:
                        separation = polygon_gaps[h, j, i, k]
                    else:
                        distance = np.hypot(max(0., left - x, x - right), max(0., bottom - y, y - top))
                        separation = distance - radii[i, k]
                    gap = min(gap, separation)
                    if h == 0 and visibility > 0.:
                        closing = max(0., -(c * velocity[k, 0] + s * velocity[k, 1]))
                        forward = x - lidar_x
                        depth = min(visibility + closing * wait - forward,
                                    width + radii[i, k] - abs(y), forward)
                        weight = 1. if i <= near_steps else tail_weight[k]
                        blind = max(blind, min(1., depth / scale) * weight)
                if h == 0:
                    primary[j, i] = gap
            worst[j, i], overlap[j, i] = gap, blind
    return primary, worst, overlap


def warm_transit(motion, settings):
    path = np.array([[0., 0., 0.], [1., 0., 0.]])
    transit = Transit(path, 0., path[0], np.zeros(2), 1, .5, False, motion, settings, .1, .1, 1.)
    transit.roll([Course(0., .5)], np.zeros((1, 2)))
    _clearances(np.zeros((1, 1, 3)), np.zeros((1, 1, 1, 2)), np.zeros((1, 1)), np.zeros((1, 2)),
                np.empty((0, 0, 0, 0)), (0., 0., 1., 1.), 0., 0., 0., 0., 1, np.ones(1), .1)


class Transit:
    """Score reachable motion plus a short continuation along the current section."""

    def __init__(self, path, progress, start, initial, gear, speed, stop, motion, settings,
                 goal_tolerance, response, duration):
        path = np.asarray(path, dtype=float)
        self.path, self.progress, self.start, self.initial = path, progress, start, initial
        self.gear, self.speed, self.motion = gear, speed, motion
        self.cruise_limit = speed
        self.settings, self.lookahead = settings, settings['lookahead_m']
        self.prepared = segments(path)
        self.arc = self.prepared[-1]
        self.heading = np.unwrap(path[:, 2])
        self.stop, self.tolerance = stop, goal_tolerance
        self.response = response
        self.near_steps, self.time = prediction_times(settings, duration)
        self.min_w = motion.get('minimum_command_speeds', {}).get('angular_rps', 0.)

    def _route(self, s):
        return np.stack((np.interp(s, self.arc, self.path[:, 0]), np.interp(s, self.arc, self.path[:, 1]),
                         np.interp(s, self.arc, self.heading)), axis=-1)

    def _closing_corridor(self, anchor, ahead, preview, centres, radii, fresh):
        """Tracks that can reach our lane even if we stop advancing."""
        tangent = np.array([np.cos(anchor[2]), np.sin(anchor[2])])
        normal = np.array([-tangent[1], tangent[0]])
        closing = -(self.velocity @ tangent)
        delta = centres - self.start[:2]
        x = delta @ tangent
        y = (delta + self.response * self.velocity) @ normal
        half = np.max(abs(self.geometry.footprint[:, 1])) + radii + self.margin
        reach = closing * preview + (ahead[:2] - self.start[:2]) @ tangent
        weight = np.clip((reach + self.geometry.radius + radii - x) / self.lookahead, 0., 1.)
        # A traveller already leaving the corridor needs no extra lateral room.
        later = (delta + self.risk_time[-1] * self.velocity) @ normal
        use = (fresh & (closing > STOP_SPEED_MPS) & (x > 0.) & (weight > 0.)
               & (abs(y) < half) & (abs(later) < half + self.radius))
        if not use.any():
            return None
        # Do not flip the preferred side for sub-scale lateral fluctuations.
        y = y[use]
        y = np.sign(y) * np.maximum(0., abs(y) - self.settings['transit_scale_m'])
        return normal, y, half[use], weight[use]

    def prepare(self, model, geometry, margin, now, allow_offset, previous, *, interaction=False, encounter=None):
        """Use a prefix of the motion samples for pedestrian ranking and conflict reporting."""
        self.geometry, self.margin, self.previous = geometry, margin, previous
        self.lanes = allow_offset
        self.max_offset_m = 2. * self.lookahead
        self.conflict = None
        self.centres = None
        self.encounter = None
        self.closing = None
        self.interaction_costs = None
        self.person_costs = None
        stop = np.searchsorted(self.time, self.settings['people_risk_horizon_s'] + 1e-9, side='right')
        self.risk_time = self.time[:stop]
        anchor = self._route(self.progress)
        self.lateral = float((self.start[:2] - anchor[:2]) @ [-np.sin(anchor[2]), np.cos(anchor[2])])
        if not model.tracks:
            return
        route = self._route(self.progress + self.risk_time * self.speed)
        self.remaining = model.origin + model.config['horizon_s'] - now
        preview = min(self.remaining, self.time[-1] + self.settings['prediction_s'] + self.response)
        ahead = self._route(self.progress + preview * self.speed)
        end = min(self.remaining, max(preview, self.risk_time[-1] + 2 * self.response))
        corridor = (self.start[:2], route[:, :2], ahead[:2])
        nearby = model.near_path(np.vstack(corridor), now, now + end, geometry.radius + self.max_offset_m)
        if not nearby.tracks:
            return
        centres, radii = nearby.positions(now + self.risk_time)
        self.velocity = nearby.velocity
        self.radius = float(model.config['body_radius_m'])
        self.visibility = self.motion.get('person_detection_typical_near_m', 0.)
        age = model.config['max_observation_age_s']
        fresh = np.array([t['velocity'] is not None and 0. <= now - t['last_observed'] <= age
                          for t in nearby.tracks])
        if allow_offset and self.gear == 1:
            self.closing = self._closing_corridor(anchor, ahead, preview, centres[0], radii[0], fresh)
            if interaction and model.comfort > 0.:
                self.encounter = anticipate(self, nearby, now, encounter, preview)
        # Include travellers who may cross the path of a braking vehicle.
        gap = np.minimum(footprint_distances(route, centres, geometry),
                         footprint_distances(self.start, centres, geometry)) - radii - margin
        closest = gap.min(axis=1)
        within = np.flatnonzero(closest < max(.5, self.visibility / 2) + abs(self.lateral))
        if not len(within) and self.encounter is None and self.closing is None:
            return
        self.centres, self.radii = centres, radii
        scale = self.settings['transit_scale_m']
        first = np.flatnonzero(closest <= scale)
        # Only discount the speculative blind approach for fresh, slow tracks.
        motion = np.linalg.norm(self.velocity, axis=1) / STOP_SPEED_MPS
        motion[~fresh] = 1.
        self.blind_tail = np.clip(np.maximum(motion, 2. - gap.min(axis=0) / scale), 0., 1.)
        if len(within):
            index = first[0] if len(first) else within[0]
            position, first_s = route[index, :2], float(self.risk_time[index])
        else:
            first_s = self.encounter.arrival if self.encounter else preview
            position = self._route(self.progress + first_s * self.speed)[:2]
        self.conflict = dict(position=position.tolist(), first_s=first_s,
                             blocking=bool(len(first)), allow_detour=bool(allow_offset and len(first)),
                             reference_speed_mps=float(self.speed))

    def candidates(self, minimum, ordinary, maximum):
        """Sample speeds and both steering directions regardless of pedestrian velocities."""
        # Keep the feasible dynamic window, including braking, bend entry
        # and steering recovery. Lateral continuations share the remaining slots.
        courses = [Course(0., abs(v)) for v in ordinary[:, 0]]
        limit = min(self.speed, np.max(self.gear * ordinary[:, 0]))
        if not self.lanes or limit < minimum - 1e-9:
            return courses, ordinary
        targets = list(ordinary)
        speeds = np.unique(np.linspace(minimum or limit / 3, limit, self.settings['linear_samples']))
        turns = self.settings['angular_samples'] // 2
        centre_budget = maximum - 2 * turns
        outer_offset = 1.5 * self.lookahead
        distances = np.linspace(0., outer_offset, turns + 1)[1:]
        # Centre speeds first, then adjacent left/right pairs at equal speed.
        cruise = np.concatenate((speeds, np.tile(np.repeat(speeds, 2), turns)))
        sides = np.outer(np.repeat(distances, len(speeds)), [-1., 1.])
        y = np.concatenate((np.zeros_like(speeds), sides.ravel()))
        target = self._route(self.progress + self.lookahead)
        delta = target[:2] - self.start[:2] + y[:, None] * [-np.sin(target[2]), np.cos(target[2])]
        error = wrap(np.arctan2(delta[:, 1], delta[:, 0]) - self.start[2])
        # Aim at every offset over the same lookahead time. Leave room
        # for turning when forward speed cannot yet point at the target.
        w = error * self.speed / self.lookahead
        w = np.where(abs(w) < self.min_w / 2, 0., np.sign(w) * np.maximum(self.min_w, abs(w)))
        v = np.minimum(cruise, np.maximum(minimum, limit * np.maximum(0., np.cos(error))**2))
        # Only the fastest outer pair may keep speed at a large aim angle.
        # Preserve the slower bend-entry commands throughout the grid.
        outer = (abs(y) == outer_offset) & (cruise == limit)
        v[outer] = np.maximum(v[outer], min(limit, self.gear * self.initial[0]))
        commands = bound_target(np.c_[self.gear * v, w], self.motion)
        commands[abs(commands[:, 1]) < self.min_w - 1e-9, 1] = 0.
        seen = set(map(tuple, np.round(ordinary, 8)))
        plan = self.encounter
        if plan and plan.clear > 0. and len(targets) < maximum:
            pace = float(np.clip(plan.pace, minimum, limit)) if plan.pace >= minimum / 2 else 0.
            command = bound_target([pace, commands[0, 1] if pace else 0.], self.motion)
            key = tuple(command.round(8))
            if key not in seen:
                targets.append(command)
                courses.append(Course(0., pace))
                seen.add(key)
        elif plan and not plan.oncoming and len(targets) + 2 <= maximum:
            for side in (-1, 1):
                offset = float(np.clip(plan.lateral + side * plan.spacing, -self.max_offset_m, self.max_offset_m))
                turn = np.arctan2(offset - self.lateral, self.lookahead) * limit / self.lookahead
                if abs(turn) < self.min_w:
                    turn = 0.
                command = bound_target([limit, turn], self.motion)
                if abs(command[1]) < self.min_w:
                    command[1] = 0.
                targets.append(command)
                courses.append(Course(offset, limit))
        if (self.previous is not None and minimum <= self.gear * self.previous[0] <= limit
                and len(targets) < centre_budget
                and (self.lateral or tuple(np.round(self.previous, 8)) not in seen)):
            targets.append(self.previous)
            courses.append(Course(self.lateral, abs(self.previous[0])))
            if not self.lateral:
                seen.add(tuple(np.round(self.previous, 8)))
        heading_error = abs(wrap(target[2] - self.start[2]))
        if self.motion.get('allow_in_place_rotation') and heading_error > 1e-6 and len(targets) + 2 <= centre_budget:
            turn = np.sqrt(heading_error * self.motion['max_angular_acceleration_rps2'])
            for sign in (-1, 1):
                targets.append([0., sign * min(self.motion['max_angular_rps'], max(self.min_w, turn))])
                courses.append(Course(0., 0.))
        for i in range(len(speeds)):
            if len(targets) >= centre_budget:
                break
            if tuple(commands[i].round(8)) not in seen or abs(commands[i, 0]) != cruise[i]:
                targets.append(commands[i])
                courses.append(Course(0., cruise[i]))
        # Sample whole left/right pairs across the offset and speed range.
        # Equal initial commands can have different continuations.
        pairs = min(turns * len(speeds), max(0, maximum - len(targets)) // 2)
        for pair in np.linspace(0, turns * len(speeds) - 1, pairs, dtype=int):
            i = len(speeds) + 2 * pair
            for j in (i, i + 1):
                targets.append(commands[j])
                courses.append(Course(float(y[j]), float(cruise[j])))
        if plan and plan.clear > 0.:
            # Compare all centre approaches with the same release time. A
            # slow sample must not win by accelerating through the crosser.
            hold = max(.01, plan.clear - self.response)
            courses = [Course(0., c.speed_mps, hold) if not c.offset_m and (c.speed_mps or not t[1]) else c
                       for c, t in zip(courses, targets)]
        return courses, np.asarray(targets)

    def roll(self, courses, targets):
        """Keep a certifiable prefix. Past it, track parallel offsets with bounded acceleration."""
        if self.path.ndim != 2 or self.path.shape[1] != 3 or len(self.path) < 2:
            raise ValueError('Expected a planar transit route')
        if len(courses) != len(targets) or targets.shape[1:] != (2,) or len(self.arc) != len(self.path):
            raise ValueError('Inconsistent courses or degenerate route')
        motion = self.motion
        bounds = (float(motion['max_reverse_mps']) if motion['allow_reverse'] else 0.,
                  float(motion['max_forward_mps']), float(motion['max_angular_rps']),
                  float(minimum_turning_radius(motion) or 0.))
        self.target_offsets = np.array([c.offset_m for c in courses], float)
        result = _roll(self.path.copy(), self.heading, self.prepared, tuple(map(float, self.start)),
                       tuple(map(float, self.initial)), targets.astype(float),
                       self.target_offsets, np.array([c.speed_mps for c in courses], float),
                       np.array([c.hold_s for c in courses], float), np.diff(self.time), self.near_steps,
                       float(self.progress), int(self.gear),
                       float(self.cruise_limit), float(self.speed), float(self.lookahead), bool(self.stop),
                       float(self.tolerance), bounds, integration_rates(motion))
        poses, prefix, self.stations, self.offsets, self.near_travelled, self.travelled = result
        return targets, poses, prefix

    def scores(self, poses, indices, commands, clear, wall, group, *, tangent_weight=1.):
        # Price the whole motion. A shortcut across the inside of a bend
        # must not earn the arc length of a later segment at the last sample.
        count = len(indices)
        station, offset = self.stations[indices], self.offsets[indices]
        angle = abs(wrap(poses[:, 1:, 2] - np.interp(station, self.arc, self.heading)))
        # Near a position-only goal, DWA scores the predicted stopping point.
        # Fade the path tangent while keeping the progress and clearance terms.
        angle *= tangent_weight
        # A blocked continuation is hypothetical. Only credit the near prefix.
        end = np.where(clear, station.shape[1], self.near_steps)
        progress = station[np.arange(count), end - 1] - self.progress
        elapsed = self.time[end]
        weights = np.diff(self.time) * (self.time[1:] <= elapsed[:, None]) / elapsed[:, None]
        tracking = (.30 * offset + .22 * angle) * weights
        # Extra distance to rejoin the centreline one lookahead ahead.
        rejoin = np.hypot(self.lookahead, offset[np.arange(count), end - 1]) - self.lookahead
        prefix_yaw = angle[:, self.near_steps - 1]
        previous = self.initial if self.previous is None else self.previous
        change = np.linalg.norm(commands - previous, axis=1)
        distance = np.where(clear, self.travelled[indices], self.near_travelled[indices])
        cost = (-np.minimum(progress, distance) + rejoin + tracking.sum(axis=1) + .04 * change + .35 * prefix_yaw
                + wall + group)
        if self.centres is None:
            return cost, None
        risk, blind, gap = self._risk(poses)
        weight = self.settings['transit_risk_weight']
        self.person_costs = np.zeros((len(self.travelled), 3))
        self.person_costs[indices, 0] = risk
        self.person_costs[indices, 1] = blind
        if self.closing is not None:
            normal, y, half, gain = self.closing
            # A blocked continuation cannot earn a lateral escape beyond the prefix.
            lateral = (poses[np.arange(count), end, :2] - self.start[:2]) @ normal
            overlap = np.maximum(0., half - abs(lateral[:, None] - y))
            self.person_costs[indices, 2] = (gain * overlap).max(axis=1)
        self.person_costs *= weight
        cost += self.person_costs[indices].sum(axis=1)
        if self.encounter:
            extra = self.encounter.score(self, poses, station, end, commands, self.target_offsets[indices])
            cost += extra
            # Diagnostics retain original course indices after obstacle screening.
            self.interaction_costs = np.zeros(len(self.travelled))
            self.interaction_costs[indices] = extra
        return cost, gap

    def score_details(self, index, score):
        extra = 0. if self.interaction_costs is None else float(self.interaction_costs[index])
        details = dict(base_cost=float(score - extra), interaction_cost=extra)
        if self.person_costs is not None:
            clearance, blind, closing = self.person_costs[index]
            details.update(clearance_risk_cost=float(clearance), blind_approach_cost=float(blind),
                           closing_corridor_cost=float(closing))
        if self.encounter:
            plan = self.encounter
            details.update(interaction_identity=list(plan.identity), interaction_time_s=plan.arrival,
                           clear_s=plan.clear, target_speed_mps=plan.pace, preferred_side=plan.side)
        return details

    def _risk(self, poses):
        # Estimate the actuator lag for ranking only. The command prefix used
        # by the checker stays on the controller clock.
        times = self.risk_time
        poses = poses[:, :len(times)]
        wait = self.response
        displacement = advance(self.start, self.initial, wait) - self.start
        c, s = np.cos(displacement[2]), np.sin(displacement[2])
        local = poses[..., :2] - self.start[:2]
        poses = poses + displacement
        poses[..., :2] = local @ np.array([[c, s], [-s, c]]) + self.start[:2] + displacement[:2]
        def shifted(delay):
            dt = np.minimum(delay, np.maximum(0., self.remaining - times))
            return self.centres + self.velocity * dt[:, None, None]

        moving = wait > 0. and np.any(self.velocity)
        centres = np.stack((shifted(wait), self.centres, shifted(2 * wait))) if moving else self.centres[None]
        blind = self.visibility and self.gear > 0 and self.arc[-1] - self.progress > self.lookahead
        box = getattr(self.geometry, 'axis_aligned_box', None)
        polygon_gaps = np.empty((0, 0, 0, 0))
        if box is None:
            polygon_gaps = footprint_distances(poses[None], centres[:, None], self.geometry) - self.radii
            box = (0., 0., 0., 0.)
        discount = np.exp(-times / self.settings['transit_decay_s'])
        scale = self.settings['transit_scale_m']
        gaps, timed, overlap = _clearances(
            np.ascontiguousarray(poses), centres, self.radii.copy(), self.velocity.copy(),
            polygon_gaps, tuple(map(float, box)), float(self.visibility) if blind else 0.,
            float(self.geometry.base_from_lidar[0, 3]) if blind else 0.,
            float(np.max(abs(self.geometry.footprint[:, 1]))) if blind else 0., float(wait),
            self.near_steps, self.blind_tail, float(scale))
        risk = np.logaddexp(0., -(timed - self.margin) / scale) * discount
        peak = risk[:, 1:].max(axis=1) + 2 * risk[:, 1:].mean(axis=1)
        approach = np.zeros_like(peak)
        if blind:
            ds = np.linalg.norm(np.diff(poses[..., :2], axis=1), axis=-1)
            approach = (overlap[:, 1:] * ds).sum(axis=1)
        return peak, approach, gaps.min(axis=1) - self.margin
