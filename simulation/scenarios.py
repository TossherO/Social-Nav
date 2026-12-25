"""Paired experiments. Only the pedestrians' intentions are fixed at reset."""

from dataclasses import dataclass

import numpy as np

DT = .1
TRUTH_DT = .01


@dataclass(frozen=True)
class Walker:
    start: tuple
    goal: tuple
    speed: float
    release_s: float
    reaction_s: float
    cooperation: float
    side: int


@dataclass(frozen=True)
class Scenario:
    name: str
    title: str
    actors: tuple
    walls: tuple = (2., 6.)
    blocks: tuple = ()
    length: float = 14.
    start: tuple = (2., 4., 0.)
    goal: tuple = (10.5, 4.)
    seed: int = 0
    initial_speed: float = 0.
    observation_period_s: float = DT
    observation_latency_s: float = DT
    background_period_s: float = DT
    background_latency_s: float = DT
    control_phase_s: float = .016
    decision_s: float = .054
    write_s: float = .017
    actuation_latency_s: float = .20
    planning_s: float = .098
    slow_ticks: tuple = ()
    dropped_ticks: tuple = ()
    detection_noise_m: float = 0.
    feedback_noise: float = 0.
    acceleration_scale: float = 1.

    def __post_init__(self):
        periods = self.observation_period_s, self.background_period_s
        if any(not np.isfinite(p) or p < DT or not np.isclose(p / DT, round(p / DT)) for p in periods):
            raise ValueError('Acquisition periods must be positive multiples of the simulation tick')
        if any(not np.isfinite(v) or v < 0 for v in
               (self.observation_latency_s, self.background_latency_s, self.actuation_latency_s,
                self.control_phase_s, self.decision_s, self.write_s, self.planning_s,
                self.feedback_noise, self.detection_noise_m)):
            raise ValueError('Invalid delay or noise')
        if self.control_phase_s + self.decision_s + self.write_s > DT:
            raise ValueError('The control pipeline must fit within one tick')


# Bounds in metres, with wall blocks (xmin, ymin, xmax, ymax). Grid resolution 10 cm.
MAPS = {
    'hall': ((.5, 7.5), ()),
    'corridor': ((2.5, 5.5), ()),
    'junction': ((.5, 7.5), ((.2, .5, 4.8, 2.4), (.2, 5.6, 4.8, 7.5),
                             (8., .5, 13.8, 2.4), (8., 5.6, 13.8, 7.5))),
    'chicane': ((1.2, 6.8), ((4.1, 1.2, 4.8, 3.9), (7.9, 4.1, 8.6, 6.8))),
}
CASES = ('standing', 'head_on', 'crossing', 'overtake', 'merge',
         'two_crossing', 'two_way', 'crowd')


def scenario(layout, case, seed):
    walls, blocks = MAPS[layout]
    rng = np.random.default_rng([seed, CASES.index(case)])
    side = int(rng.choice([-1, 1]))
    span = min(2.8, walls[1] - 4. - .45)

    def walk(x, y, gx, gy, speed, release=0.):
        return Walker((x, 4. + side*y), (gx, 4. + side*gy),
                      round(speed * rng.uniform(.9, 1.1), 3),
                      round(max(0., release + (rng.uniform(-.3, .3) if release else 0.)), 2),
                      float(rng.choice([.2, .3, .4])), round(rng.uniform(.45, .95), 2),
                      int(rng.choice([-1, 1], p=[.8, .2])))

    def cross(x, sign, extra=0.):
        return walk(x, sign*span, x, -sign*span, .98, 5.8 - span + extra)

    if case == 'standing':
        actors = walk(6.2, .25, 6.2, .25, 0.),
    elif case == 'head_on':
        actors = walk(11., .06, 1., .1, .98),
    elif case == 'crossing':
        actors = cross(6.1, 1),
    elif case == 'overtake':
        # Start in view even with the forward lidar offset and the first bend.
        actors = walk(5.35, .12, 12.6, .1, .32),
    elif case == 'merge':
        actors = walk(5.7, span, 12.4, -.22, .48, 1.3),
    elif case == 'two_crossing':
        actors = cross(5.6, -1, -.8), cross(7.2, 1, 1.35)
    elif case == 'two_way':
        actors = walk(3.5, -.55, 12.4, -.65, .44), walk(11.7, .5, 1., .6, .94)
    else:
        actors = (walk(3.35, .8, 12.6, .75, .6), walk(9.6, -.65, 1., -.6, .93),
                  cross(5.6, 1, -.7), cross(7.2, -1, 2.1), walk(12.8, -.15, 1.1, .18, 1.05, 2.))
    return Scenario(f'{layout}-{case}-{seed}', case, tuple(actors), walls=walls, blocks=blocks,
                    seed=seed, detection_noise_m=.01)
