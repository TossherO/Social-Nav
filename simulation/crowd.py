"""Goal-directed walkers. Their only robot input is a history of observed poses and speeds."""

from collections import deque
from heapq import heappush, heappop

import numpy as np

from .scenarios import DT, WALK_ACCEL
from .sensors import wall_intersection


def norm(x):
    return float(np.hypot(*x))


def unit(x):
    return x / max(norm(x), 1e-8)


def limit(x, length):
    return x * min(1., length / max(norm(x), 1e-8))


class Pedestrian:
    def __init__(self, spec):
        self.spec = spec
        self.xy = self.before = np.asarray(spec.start, float)
        self.velocity = np.zeros(2)
        self.time = self.distance = 0.
        self.arrival = None
        self.via = spec.via
        self.resume = None
        self.reaction = None
        self.events = []
        self.path = []

    def at(self, t):
        # Interpolate only the most recent integration interval for contact checks.
        if np.max(t) > self.time + 1e-8:
            raise ValueError('Future pedestrian position is unavailable')
        a = np.clip((np.asarray(t) - self.time) / DT, -1., 0.)
        return self.xy + a[..., None] * (self.xy - self.before)

    def move(self, t, xy):
        self.time = t + DT
        self.before, self.xy = self.xy, xy
        self.velocity = (xy - self.before) / DT
        self.distance += norm(xy - self.before)
        if self.spec.speed and not self.via and self.arrival is None and norm(xy - self.spec.goal) < .12:
            self.arrival = round(self.time, 6)


class Crowd:
    """Simultaneous steering, then feasibility checks independent of the chair's policy."""

    def __init__(self, scene, radius):
        self.walkers = tuple(Pedestrian(s) for s in scene.actors)
        self.radius = radius
        self.scene = scene
        self.low = np.array([.2, scene.walls[0]]) + radius
        self.high = np.array([scene.length - .2, scene.walls[1]]) - radius
        self.blocks = np.asarray(scene.blocks).reshape(-1, 4)
        self.inflated = self.blocks + np.array([-1., -1., 1., 1.]) * radius
        self.corners = []
        for x, y, u, v in self.inflated:
            for i in (x - .12, u + .12):
                for j in (y - .12, v + .12):
                    p = np.array([i, j])
                    if self.free(p):
                        self.corners.append(p)
        self.history = deque(maxlen=1 + max((round(w.spec.reaction_s / DT) for w in self.walkers), default=0))
        self.holds = 0
        for i, w in enumerate(self.walkers):
            if not self.free(w.xy) or not self.free(np.asarray(w.spec.goal)):
                raise ValueError(f'Walker {i} intersects the map at start or goal')
            if any(norm(w.xy - other.xy) <= 2*radius for other in self.walkers[:i]):
                raise ValueError('Overlapping walker starts')
            if w.via and not self.free(np.asarray(w.via)):
                raise ValueError('Invalid intermediate goal')
            w.path = self.route(w.xy, np.array(w.via or w.spec.goal))

    def free(self, p):
        return (np.all(p >= self.low) and np.all(p <= self.high)
                and not np.any(((p > self.inflated[:, :2]) & (p < self.inflated[:, 2:])).all(axis=1)))

    def clear(self, p, q):
        return not len(self.inflated) or wall_intersection(p, (q-p)[None], self.inflated)[0] > 1.

    def route(self, p, goal):
        if self.clear(p, goal):
            return [goal]
        # Shortest path through visible inflated corners. Rebuild only if pushed off route.
        nodes = [p, goal, *self.corners]
        heap, seen = [(0., 0, ())], set()
        while heap:
            cost, i, via = heappop(heap)
            if i in seen:
                continue
            seen.add(i)
            if i == 1:
                return [nodes[j] for j in via]
            for j, q in enumerate(nodes):
                if j not in seen and self.clear(nodes[i], q):
                    heappush(heap, (cost + norm(nodes[i] - q), j, (*via, j)))
        raise ValueError('Unreachable pedestrian destination')

    def steer(self, i, w, t):
        spec, p = w.spec, w.xy
        if t < spec.release_s or not spec.speed or w.arrival is not None:
            return p
        stopping = bool(w.via and norm(p - w.via) < .12 and spec.pause_s)
        if w.via and w.resume is None and norm(p - w.via) < .12 and (not stopping or norm(w.velocity) < 1e-6):
            w.resume = t + spec.pause_s
            w.events.append(dict(t=t, action='pause' if spec.pause_s else 'turn'))
        if w.via and w.resume is not None and t >= w.resume - 1e-8:
            w.via = ()
            w.path = self.route(p, np.asarray(spec.goal))
            if spec.pause_s:
                w.events.append(dict(t=t, action='resume'))
        goal = np.asarray(w.via or spec.goal)
        while len(w.path) > 1 and self.clear(p, w.path[1]):
            w.path.pop(0)
        if not self.clear(p, w.path[0]):
            w.path = self.route(p, goal)
        forward = unit(w.path[0] - p)
        left = np.array([-forward[1], forward[0]])
        speed = min(spec.speed, norm(goal - p) / .35)
        preferred = speed * forward
        waiting = bool(w.via and (stopping or w.resume is not None))
        response = np.zeros(2)
        lag = min(len(self.history) - 1, round(spec.reaction_s / DT))
        past = self.history[-1 - lag]
        for j, (xy, v, radius) in enumerate(past):
            if i == j:
                continue
            delta = xy + lag * DT * v - p
            dist = norm(delta)
            if dist > 4. or (delta @ forward < -.2 and dist > 1.2):
                continue
            if len(self.blocks) and wall_intersection(p, delta[None], self.blocks)[0] <= 1.:
                continue
            if j == len(self.walkers) and spec.response:
                # A one-off reaction to the observed chair, never to its future commands.
                if w.reaction is None and v[0] > .1 and delta[0] < 0.:
                    if spec.response == 'yield' and 1.1 < abs(delta[1]) <= 1.55 and delta @ forward > 0.:
                        w.reaction = (t + 5., 0.)
                    elif spec.response == 'step_aside':
                        w.reaction = (t + 1.4, spec.side)
                    elif spec.response == 'mirror' and abs(v[1]) > .04:
                        w.reaction = (t + .8, np.sign(v @ left))
                    if w.reaction:
                        w.events.append(dict(t=t, action=spec.response))
                if w.reaction and t < w.reaction[0]:
                    if spec.response == 'yield':
                        waiting = delta[0] < .6
                    else:
                        preferred = speed * unit(forward + w.reaction[1] * left)
            rel = preferred - v
            eta = np.clip(delta @ rel / max(rel @ rel, .01), 0., 2.)
            miss = delta - eta * rel
            combined = self.radius + radius
            gap = dist - combined
            urgency = np.clip((combined + .5 - norm(miss)) / .65, 0., 1.) * (1. - eta / 2.)
            lateral = miss @ left
            side = -np.sign(lateral) if abs(lateral) > .12 else spec.side
            response += spec.cooperation * urgency * (1.55 * side * left - .8 * forward)
            # Even a less cooperative walker brakes before stepping into an
            # obstacle. Use the observed closing speed, never the next command.
            closing = max(0., (w.velocity - v) @ unit(delta))
            stop = closing * DT + closing**2 / (2. * WALK_ACCEL)
            response -= 2. * max(0., .3 + stop - gap) * unit(delta)
        # Soft wall repulsion. Preserve motion along the obstacle.
        response += 2. * (np.maximum(self.low + .14 - p, 0.) - np.maximum(p + .14 - self.high, 0.))
        for block in self.blocks:
            offset = p - np.clip(p, block[:2], block[2:])
            response += 2. * max(0., self.radius + .14 - norm(offset)) * unit(offset)
        desired = np.zeros(2) if waiting else limit(preferred + response, 1.15 * spec.speed)
        velocity = w.velocity + limit(desired - w.velocity, WALK_ACCEL * DT)
        q = p + velocity * DT
        for trial in (q, np.array([q[0], p[1]]), np.array([p[0], q[1]])):
            if self.free(trial) and self.clear(p, trial):
                return trial
        return p

    def step(self, t, chair=None):
        observed = [(w.xy, w.velocity, self.radius) for w in self.walkers]
        if chair is not None:
            observed.append(chair)
        self.history.append(observed)
        proposed = [self.steer(i, w, t) for i, w in enumerate(self.walkers)]
        # Reject both moves on a crossing. Never project pedestrians away from
        # the chair. A contact with it must remain visible to the evaluator.
        for _ in self.walkers:
            held = set()
            for i, w in enumerate(self.walkers):
                for j in range(i):
                    offset = w.xy - self.walkers[j].xy
                    shift = proposed[i] - proposed[j] - offset
                    a = np.clip(-offset @ shift / max(shift @ shift, 1e-12), 0., 1.)
                    if norm(offset + a * shift) < 2 * self.radius:
                        held.update((i, j))
            if not held:
                break
            self.holds += 1
            for i in held:
                proposed[i] = self.walkers[i].xy
        for w, q in zip(self.walkers, proposed):
            w.move(t, q)
