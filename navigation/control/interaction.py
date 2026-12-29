"""Short-lived passing intentions. All candidates still use the common motion and safety checks."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from navigation.planning.people import STOP_CONFIRM_S, STOP_SPEED_MPS


@dataclass(frozen=True)
class Encounter:
    """One tracked person in the route frame. Times are seconds, left is positive.

    observed and stopped_since use source timestamps. arrival and clear are
    durations relative to this control step, not deadlines for future steps.
    """

    identity: tuple
    observed: float
    crossing_direction: int  # Signed lateral motion before the pause, zero otherwise.
    stopped_since: float | None
    along: float
    arrival: float
    clear: float
    pace: float
    side: int
    lateral: float
    spacing: float
    weight: float
    oncoming: bool

    @property
    def stop_confirmed(self):
        return self.stopped_since is not None and self.observed - self.stopped_since >= STOP_CONFIRM_S - 1e-8

    def score(self, profile, poses, station, end, commands, offsets):
        """Compare feasible prefixes only. Costs use metres of lost travel."""
        n = len(end)
        row = np.arange(n)
        i = np.minimum(end, np.searchsorted(profile.time, max(self.arrival, profile.time[profile.near_steps])))
        route = profile._route(station[row, i-1])
        delta = poses[row, i, :2] - route[:, :2]
        y = delta[:, 1] * np.cos(route[:, 2]) - delta[:, 0] * np.sin(route[:, 2])
        speed = commands[:, 0]
        # A blocked continuation has no usable lateral target.
        offsets = np.where(end > profile.near_steps, offsets, 0.)
        if self.clear > 0.:
            # Keep the passing order. A steady approach is preferable to braking
            # at the crossing or turning towards the pedestrian's destination.
            target = self.pace
            cost = (5. * np.maximum(0., speed - target) + 2. * abs(speed - target)
                    + abs(y) + abs(offsets) + 2. * abs(commands[:, 1]) * profile.lookahead)
        elif self.oncoming or self.stop_confirmed:
            angle = poses[row, i, 2] - route[:, 2]
            nose = y + profile.geometry.footprint[:, 0].max() * np.sin(angle)
            if self.stop_confirmed:
                separation = self.side * (y - self.lateral)
                front = self.side * (nose - self.lateral)
                cost = 2. * (np.maximum(0., self.spacing - separation) + np.maximum(0., self.spacing - front))
                cost += 5. * np.maximum(0., speed - self.pace)
            else:
                # Transit already prices overlap. Only discourage a reversal.
                cost = np.clip(-self.side * (y + nose + offsets), 0., self.spacing)
        else:
            # Both sides remain available. Prefer commitment over reversing a
            # small lateral lead because of frame-to-frame velocity noise.
            separation = y - self.lateral
            missing = np.maximum(0., self.spacing - abs(separation))
            switch = np.clip(-self.side * (y + offsets), 0., self.spacing)
            cost = 3. * missing + switch
        return self.weight * cost


def anticipate(profile, model, now, previous, window):
    """Estimate conflict intervals in the tangent frame of the closest route sample."""
    times = np.linspace(0., window, 1 + int(np.ceil(window / .2)))
    distance = np.minimum(times * profile.speed, profile.arc[-1] - profile.progress)
    route = profile._route(profile.progress + distance)
    forward = np.stack((np.cos(route[:, 2]), np.sin(route[:, 2])), axis=1)
    left = np.stack((-forward[:, 1], forward[:, 0]), axis=1)
    centres, _ = model.positions(now + times)
    delta = centres - route[:, None, :2]
    x = np.einsum('tki,ti->tk', delta, forward)
    y = np.einsum('tki,ti->tk', delta, left)
    footprint = profile.geometry.footprint
    front, rear = footprint[:, 0].max(), footprint[:, 0].min()
    width = abs(footprint[:, 1]).max()
    radius = model.radii + profile.margin
    visible = profile.visibility + profile.geometry.base_from_lidar[0, 3]
    clearance = np.hypot(np.maximum(0., np.maximum(x-front, rear-x)), np.maximum(0., abs(y)-width)) - radius
    # Rank the nearest actual conflicts first. A retained geometry hypothesis
    # must never create or prolong a behavioural decision.
    closest = clearance.min(axis=0)
    focus = None
    near = profile.radius + profile.response * profile.speed
    for k in np.flatnonzero(closest <= np.maximum(near, visible - front - radius)):
        track = model.tracks[k]
        stamp = track['last_observed']
        if track['velocity'] is None or now - stamp > model.config['max_observation_age_s']:
            continue
        j = int(np.argmin(x[:, k]**2 + y[:, k]**2))
        vx = model.velocity[k] @ forward[j]
        vy = model.velocity[k] @ left[j]
        along = x[j, k] + distance[j] - vx * times[j]
        across = y[j, k] - vy * times[j]
        approach = profile.speed - vx
        if along < rear or approach <= 0.:
            continue
        entry = max(0., (along - front - radius[k]) / approach)
        exit_time = (along - rear + radius[k]) / approach
        if entry > window or exit_time < 0. or (focus and entry >= focus.arrival):
            continue
        key = model.ids[k]
        last = previous if (previous and previous.identity == key and previous.observed <= stamp
                            and 0. <= now - previous.observed <= model.config['max_observation_age_s']) else None
        crossing = 0
        stopped_since = None
        half = width + radius[k]
        clearance_time = 0.
        moving = np.hypot(vx, vy) > STOP_SPEED_MPS
        # Initiating a crossing needs lateral motion in its own right. Once
        # established, keep it through a slowing diagonal until a full stop.
        continuing = last is not None and bool(last.crossing_direction)
        if abs(vy) > abs(vx) and (abs(vy) > STOP_SPEED_MPS or (continuing and moving)):
            begin, finish = sorted(((-half-across)/vy, (half-across)/vy))
            # A crosser can slow down while inside the corridor. Reserve
            # one command prefix for that alternative until they leave it.
            buffer = profile.settings['prediction_s'] if begin <= 0. else 0.
            if finish <= 0. or begin > exit_time + profile.response:
                continue
            # If the centre will disappear from view while crossing, slow
            # down before that point even if the front bumper arrives later.
            view_entry = (along - visible) / approach
            if finish < min(entry - profile.response - buffer, view_entry) and not continuing:
                continue
            if begin > window:
                continue
            crossing = 1 if vy > 0. else -1
            clearance_time = min(finish, window) + profile.response + buffer
        elif closest[k] > near:
            continue
        elif continuing and abs(across) < half and not moving:
            # Confirm the stop from measurements, never from elapsed control ticks.
            # Then compare passing on either side using the normal blocked route.
            stopped_since = last.stopped_since if last.stopped_since is not None else stamp
            crossing = last.crossing_direction
            remaining = STOP_CONFIRM_S - (stamp - stopped_since)
            if remaining > 1e-8:
                clearance_time = max(remaining, profile.settings['prediction_s']) + profile.response
        speed = profile.speed
        if stopped_since is not None and clearance_time:
            speed = 0.
        elif stopped_since is not None:
            # A paused pedestrian can restart in either direction. Start
            # slowly, then recover speed as lateral separation opens up.
            lateral_room = max(profile.radius, abs(across - profile.lateral))
            speed = min(speed, lateral_room / (profile.response + profile.settings['prediction_s']))
        elif clearance_time > 0.:
            v = max(0., profile.initial[0])
            # Once the pedestrian is moving out, the projected near limit
            # recedes. Release braking progressively instead of creeping.
            away = max(0., np.sign(vy) * across)
            reach = np.sqrt(max(0., profile.visibility**2 - away**2))
            room = max(front + radius[k], profile.geometry.base_from_lidar[0, 3] + reach)
            available = along + vx * min(clearance_time, 1.) - room - profile.response * v
            duration = max(.1, clearance_time - profile.response)
            pace = np.clip(available / duration, 0., speed)
            brake = profile.motion.get('max_forward_deceleration_mps2', profile.motion['max_acceleration_mps2'])
            speed = np.clip((available - max(0., v-pace)**2 / (2*brake)) / duration, 0., speed)
            if available < profile.tolerance:
                speed = 0.
        projected_y = across + vy * min(times[j], 1.)
        if not clearance_time and abs(projected_y) > half + profile.radius:
            continue
        oncoming = len(model.tracks) == 1 and vx < -STOP_SPEED_MPS and abs(vx) >= abs(vy)
        if crossing:
            side = -crossing
        else:
            lead = (across + vy * profile.response if oncoming else projected_y) - profile.lateral
            if last and (abs(lead) <= .15 or last.side * lead < profile.radius):
                side = last.side
            else:
                side = 1 if lead < -.15 else -1
        focus = Encounter(
            identity=key, observed=stamp, crossing_direction=crossing, stopped_since=stopped_since,
            along=float(along), arrival=float(entry), clear=float(clearance_time), pace=float(speed),
            side=side, lateral=float(projected_y), spacing=float(half + profile.radius),
            weight=model.comfort, oncoming=bool(oncoming),
        )
    return focus
