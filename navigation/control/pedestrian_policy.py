"""Deterministic passage timing and optional local offsets for pedestrian avoidance."""

from dataclasses import dataclass

import numpy as np

from navigation.kinematics import advance, bound_target, motion_rates, velocity_step
from navigation.planning.footprint import wrap
from navigation.planning.people import footprint_distances
from navigation.planning.rollout import project_progress, segments


@dataclass(frozen=True)
class Pace:
    offset_m: float
    speed_mps: float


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
        yaw = np.interp(self.progress,self.arc,self.headings)
        xy = [np.interp(self.progress,self.arc,self.path[:,d]) for d in (0,1)]
        self.lateral = float((start[:2]-xy) @ [-np.sin(yaw),np.cos(yaw)])
        _, forward_brake, _, reverse_brake, _, _ = motion_rates(motion)
        self.brake = forward_brake if gear > 0 else reverse_brake
        minimum = motion.get('minimum_command_speeds', {})
        self.min_v = minimum.get('forward_mps' if gear > 0 else 'reverse_mps', 0.)
        self.min_w = minimum.get('angular_rps', 0.)
        horizon = settings['prediction_s']
        self.near_steps = max(2, int(np.ceil(horizon / settings['sample_s'])))
        tail_steps = int(np.ceil((duration - horizon) / settings['sample_s'] - 1e-9))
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
        # Quintic easing along the path. A short lookahead must not move
        # the entry point forward at every control cycle.
        if offsets.any():
            u = np.clip((progress + lookahead - self.progress) / (1.5 * lookahead), 0., 1.)
            blend = u**3 * (10. - 15.*u + 6.*u**2)
            offsets = self.lateral + (offsets-self.lateral)*blend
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

    def assess(self, model, geometry, margin, now, policy, allow_offset, prior_side):
        """Compare the ordinary arrival and a full stop on one observation clock."""
        self.geometry, self.margin, self.now = geometry, margin, now
        self.prior_side = prior_side
        self.lanes = []
        self.time_gap = self.settings['people_time_gap_s']
        self.clearance = model.planning_clearance_m
        self.delayed_speed = None
        if not model.tracks:
            return False
        _, poses, _ = self.roll([Pace(0., self.speed), Pace(0., 0.)])
        nominal = poses[0]
        clearance = self.clearance
        half = np.max(abs(geometry.footprint[:, 1]))
        pad = geometry.radius + margin + clearance + 2 * half + model.config['body_radius_m']
        nearby = model.near_path(poses[..., :2].reshape(-1, 2), now, now+self.time[-1], pad)
        if not nearby.tracks:
            return False
        self.model = nearby
        gaps = self.gaps(poses)
        # The comfort distance is a side preference, never a stop radius.
        active = gaps <= .02
        # A person can stop before leaving the corridor. When the crossing
        # would disappear into the blind zone, plan to keep observing it.
        centres, radii = nearby.positions(now + self.time)
        lidar = getattr(geometry, 'base_from_lidar', None)
        front = geometry.footprint[:, 0].max() if lidar is None else lidar[0, 3]
        direction = np.c_[np.cos(nominal[:, 2]), np.sin(nominal[:, 2])]
        lateral_v = np.abs(nearby.velocity @ np.array([-direction[0, 1], direction[0, 0]]))
        visibility = self.motion.get('person_detection_typical_near_m', 0.)
        watch = np.zeros_like(centres[..., 0], bool)
        if self.gear > 0 and np.any(lateral_v > .1):
            delta = centres - nominal[:, None, :2]
            lateral_d = np.sum(delta * direction[:, None, ::-1] * [-1., 1.], axis=-1)
            approach = np.sum(delta * direction[:, None, :], axis=-1) - front
            watch = ((lateral_v > .1) & (lateral_v > abs(nearby.velocity @ direction[0]))
                     & (abs(lateral_d) < half + radii) & (approach >= 0.)
                     & (approach < visibility))
            active[0] |= watch.any(axis=1)
        # While yielding to an oncoming pedestrian the nominal rollout can
        # briefly clear just because we already started turning. Include the
        # stopping trajectory so we do not turn back across their path.
        normal = np.flatnonzero(active[0] | active[1])
        if not len(normal):
            return False
        index = normal[0]
        station = nominal[index] if active[0,index] else poses[1,index]
        distances = footprint_distances(station, centres, geometry) - radii - margin
        person = int(np.argmin(distances[index])) if not watch[index].any() else int(np.argmax(watch[index]))
        track = nearby.tracks[person]
        centre_s = min(self.arc[-1], self.progress + np.linalg.norm(station[:2] - self.start[:2]))
        yaw = np.interp(centre_s, self.arc, self.headings)
        tangent = np.array([np.cos(yaw), np.sin(yaw)])
        lateral = np.array([-tangent[1], tangent[0]])
        along = nearby.velocity[person] @ tangent
        across = nearby.velocity[person] @ lateral
        fresh = bool(nearby.known[person] and now-track['last_observed'] <= nearby.config['max_observation_age_s'])
        self.oncoming = bool((fresh or prior_side) and along < -abs(across) and along < -.1)
        self.passing = bool(abs(across) > abs(along) and abs(across) > .1)
        # Leave longitudinal room to observe a crossing or a slow leader.
        # Match a leader when the horizon cannot cover an entire overtake.
        ahead = (centres[0,person] - self.start[:2]) @ tangent - front
        closing = max(0., self.gear * self.initial[0] - (0. if self.passing else along))
        reserve = closing * (self.response + .5 * closing / self.brake)
        # A leader can brake just after the last scan. Reserve one
        # reaction interval before reaching the near blind zone.
        room = ahead - visibility - reserve - max(0., along) * (self.response + self.time_gap)
        self.turn_back = 0.
        if self.passing and allow_offset and self.motion.get('allow_in_place_rotation', False):
            error = wrap(yaw - self.start[2])
            if abs(error) > .35 and error * across < 0.:
                self.turn_back = np.sign(error) * np.sqrt(abs(error) * self.motion['max_angular_acceleration_rps2'])
        self.hold = bool(self.gear > 0 and self.passing and 0. < ahead and room <= 0.
                         and ahead - reserve < geometry.radius + nearby.radii[person] + self.clearance)
        self.match_speed = None
        if (self.gear > 0 and allow_offset and along > max(.1,abs(across)) and ahead > 0.
                and (self.speed-along)*self.time[-1] < ahead+front+geometry.radius+nearby.radii[person]):
            self.match_speed = max(0., along + room / self.time[-1])
        occupied = (distances <= .02).any(axis=1)
        self.persistent = np.linalg.norm(nearby.velocity[person]) * self.time[-1] < nearby.radii[person]
        clear = np.flatnonzero(~occupied & (self.time > self.time[index]))
        release = None
        if fresh and len(clear) and (occupied[index] or self.passing):
            release = float(self.time[clear[0]] + self.time_gap)
            travel = np.linalg.norm(np.diff(nominal[:index+1, :2], axis=0), axis=1).sum()
            self.delayed_speed = travel / release
        # A local offset needs an open side. If both swept flanks are
        # contested, use route-level passage selection in either mode.
        span = half + nearby.radii.max() + margin + clearance
        relative = centres[index] - station[:2]
        flank = relative @ lateral
        adjacent = ((abs(relative @ tangent) <= geometry.radius + span)
                    & (abs(flank) <= 2. * span + half))
        constrained = bool(np.any(adjacent & (flank < -half)) and np.any(adjacent & (flank > half)))
        use_transit = policy == 'transit' or constrained
        if self.persistent and self.gear > 0 and 0. < ahead and room <= self.clearance:
            # A stopped leader has no predicted release. Keep it observable
            # while the reference worker looks for a verified passage.
            self.hold = True
        if (use_transit and not self.hold and self.time[index] > self.settings['people_transit_s'] + self.time_gap
                and not (self.oncoming or self.passing or self.match_speed is not None)):
            return False
        self.conflict = dict(position=centres[index, person].tolist(), identity=list(nearby.ids[person]),
                             first_s=float(self.time[index]), clear_s=release,
                             observed_s=float(track['last_observed']), oncoming=self.oncoming,
                             crossing=self.passing, matching_speed=self.match_speed is not None,
                             constrained=constrained,
                             reference_speed_mps=float(self.speed))
        if not allow_offset or self.passing or self.match_speed is not None or (use_transit and not self.oncoming):
            return True
        # Find the nearest free interval on each side, using simultaneous
        # neighbours only. An offset never authorizes a lateral velocity.
        self.detour_span = float(span)
        self.turn_lead = float(half)
        point = [np.interp(centre_s,self.arc,self.path[:,d]) for d in (0,1)]
        delta = centres[index] - point
        x, y = geometry.footprint.T
        padding = radii[index] + margin + clearance
        ahead = delta @ tangent
        relevant = (ahead >= x.min()-padding) & (ahead <= x.max()+padding)
        relevant[person] = True
        side = delta @ lateral
        low, high = side - y.max() - padding, side - y.min() + padding
        for direction in (-1,1):
            offset = 0.
            for lo, hi in sorted(zip(low[relevant],high[relevant]),reverse=direction<0):
                if lo < offset < hi:
                    offset = hi if direction > 0 else lo
            if 0 < abs(offset) <= self.MAX_OFFSET_FACTOR * self.detour_span:
                if self.oncoming:
                    # Allow for rotation of the long front corners during a pass.
                    offset += direction * min(self.clearance, abs(x.max()) - half)
                self.lanes.append(float(offset))
        return True

    def gaps(self, poses):
        return self.model.clearance(poses, self.time, self.geometry, start_time=self.now,
                                    margin=self.margin, time_gap=self.time_gap)

    def candidates(self, minimum, ordinary, maximum):
        """One through path, at most two deviations, plus braking."""
        limit = min(self.speed, np.max(abs(ordinary[:, 0]), initial=0.))
        speeds = [self.speed, self.delayed_speed, .65*self.speed, .35*self.speed, minimum]
        if self.match_speed is not None:
            speeds = [min(self.speed,self.match_speed)] if self.match_speed >= minimum else []
        paces = [Pace(0.,0.)]
        for v in speeds:
            if v is not None and v > 0.:
                paces.append(Pace(0., float(np.clip(v,minimum,self.speed))))
        for lane in self.lanes:
            paces.extend([Pace(lane, self.speed), Pace(lane, max(minimum, .6*self.speed))])
            if self.oncoming:
                paces.append(Pace(lane, max(minimum, .3*self.speed)))
        offsets,speeds = np.asarray([(p.offset_m,p.speed_mps) for p in paces]).T
        targets = self._target(self.start[None],np.full(len(paces),self.progress),offsets,speeds)
        if self.oncoming and self.lanes:
            # Begin steering while reducing forward speed. Slowing must not
            # eliminate angular authority when the other person keeps coming.
            yaw = np.interp(self.progress, self.arc, self.headings)
            error = wrap(yaw + np.arctan2(offsets - self.lateral, self.turn_lead) - self.start[2])
            steer = np.sign(error) * np.sqrt(abs(error) * self.motion['max_angular_acceleration_rps2'])
            turning = offsets != 0.
            targets[turning,1] = steer[turning]
            # Preserve longitudinal room until a turn has actually begun.
            align = abs(wrap(self.start[2] - yaw)) < np.arctan2(abs(offsets - self.lateral), self.turn_lead) * .5
            targets[turning & align,0] = minimum
        if self.turn_back:
            # An oncoming person may choose the same side. With forward
            # motion blocked, also consider aligning to the route under braking.
            paces.append(Pace(0., 0.))
            targets = np.vstack((targets, [0., self.turn_back]))
        targets[:,0] = self.gear * np.minimum(abs(targets[:,0]),limit)
        targets = bound_target(targets,self.motion)
        targets[abs(targets[:,1]) < self.min_w-1e-9,1] = 0.
        unique = {}
        for p, command in zip(paces, targets):
            unique.setdefault((p,*command),command)
        keys = list(unique)[:maximum]
        return [k[0] for k in keys],np.asarray([unique[k] for k in keys])

    def priority(self, poses, paces, targets, clear, wall, group):
        """Order feasible actions by passage and predicted clearance."""
        gap = self.gaps(poses)
        projected, _, _ = project_progress(poses[:, -1, :2], self.path, self.prepared)
        progress = projected - self.progress
        keys = []
        can_wait = any(not np.any(target) and gap[i].min() > .01
                       for i, target in enumerate(targets))
        for i, pace in enumerate(paces):
            bad = np.flatnonzero(gap[i] <= .01)
            safe = not len(bad)
            side = np.sign(pace.offset_m)
            # Only choose a side if slowing cannot solve the conflict. If
            # nothing remains clear, maximize time to first conflict, then brake.
            moving = abs(targets[i,0]) > 0.
            if not moving and targets[i,1] and self.turn_back and safe and clear[i]:
                key = (0, -1)
            elif moving and self.hold and not side and can_wait:
                key = (2, 1, 0.)
            elif moving and not side and self.persistent and abs(targets[i,0]) <= self.min_v + 1e-8:
                # A final crawl into a stationary blocker has no release time.
                key = (2, 1, 0.)
            elif not safe and self.oncoming and side and clear[i] and bad[0] > self.near_steps:
                key = (2, -int(bad[0]), int(self.prior_side and side != self.prior_side), -gap[i].min())
            elif not safe:
                key = (3, -int(bad[0]), int(moving), abs(pace.offset_m))
            elif not clear[i]:
                key = (2, int(moving), abs(pace.offset_m))
            elif not moving:
                key = (1, -int(bool(targets[i,1])))
            else:
                stay = bool(self.prior_side and side != self.prior_side)
                narrow = bool(self.passing and gap[i].min() < self.clearance)
                favor_side = self.oncoming or self.persistent or self.prior_side
                key = (0, int(narrow), int(bool(side) != bool(favor_side)), group[i], int(stay), round(float(wall[i]),2),
                       round(abs(pace.offset_m),1), -round(float(progress[i]),2),
                       abs(targets[i,1]), -abs(targets[i,0]))
            keys.append(key)
        return keys, gap.min(axis=1)
