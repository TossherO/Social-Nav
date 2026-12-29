"""Paired experiments. Only the pedestrians' intentions are fixed at reset."""

from dataclasses import dataclass

import numpy as np

DT = .1
TRUTH_DT = .01
WALK_ACCEL = 1.65  # m/s²


@dataclass(frozen=True)
class Walker:
    start: tuple
    goal: tuple
    speed: float
    release_s: float
    reaction_s: float
    cooperation: float
    side: int
    via: tuple = ()
    pause_s: float = 0.
    response: str = ''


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
    association_outage_s: tuple = ()
    # Same clock trace for all policies and the empty run on a map.
    timing_seed: int | None = None
    missed_detection_rate: float = 0.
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
        if self.timing_seed is not None and (type(self.timing_seed) is not int or self.timing_seed < 0):
            raise ValueError('Expected a non-negative clock seed')
        if not 0. <= self.missed_detection_rate <= 1.:
            raise ValueError('Missed detection rate must be in [0, 1]')
        jitter = self.phase_jitter_s
        if self.control_phase_s < jitter or self.control_phase_s + jitter + self.decision_s + self.write_s > DT:
            raise ValueError('The control pipeline must fit within one tick')

    @property
    def phase_jitter_s(self):
        return .006 if self.timing_seed is not None else 0.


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

SPECIAL_MAPS = {
    'door': ((1., 7.), ((6., 1., 6.4, 3.2), (6., 4.8, 6.4, 7.))),
    'narrow': ((3.15, 4.85), ()),
    'tight_junction': ((.5, 7.5), ((.2, .5, 5.8, 3.2), (.2, 4.8, 5.8, 7.5),
                                    (6.8, .5, 13.8, 3.2), (6.8, 4.8, 13.8, 7.5))),
}
PAUSES = {'pause_short': .7, 'pause_restart': 2.5, 'pause_long': 7., 'pause_hold': 60., 'pause_unmatched': 60.,
          'pause_resume': 4., 'pause_return': 4., 'pause_offset': 7.,
          'pause_narrow': 7., 'pause_narrow_early': 7.}
SPECIAL = {
    'cross_early': 'junction', 'cross_sync': 'junction', 'cross_late': 'junction', 'cross_fast': 'junction',
    'cross_yield': 'junction',
    **{name: 'tight_junction' if name.startswith('pause_narrow') else 'junction' for name in PAUSES},
    'meet_center': 'corridor', 'meet_offset': 'corridor', 'meet_yield': 'hall',
    'meet_same_side': 'hall', 'door_early': 'door', 'door_late': 'door',
    'follow_narrow': 'narrow', 'follow_open': 'hall',
    'cross_gap_short': 'junction', 'cross_gap_open': 'junction',
}


def pairs(suite, layouts=None, cases=None):
    experiments = []
    if suite in ('basic', 'all'):
        experiments.extend((m, c) for m in MAPS for c in CASES)
    if suite in ('interaction', 'all'):
        experiments.extend((m, c) for c, m in SPECIAL.items())
    selected = [(m, c) for m, c in experiments if (layouts is None or m in layouts)
                and (cases is None or c in cases)]
    if (not selected or set(layouts or ()) - {m for m, _ in selected}
            or set(cases or ()) - {c for _, c in selected}):
        raise ValueError('Map or scenario outside the selected suite')
    return selected


def special(case, seed):
    layout = SPECIAL[case]
    walls, blocks = SPECIAL_MAPS[layout] if layout in SPECIAL_MAPS else MAPS[layout]
    # Common random numbers within each contrast, independent of suite order.
    rng = np.random.default_rng([seed, 100])
    sign = int(rng.choice([-1, 1]))

    def walker(start, goal, speed=1., *, arrival=None, cooperation=.2, **kw):
        speed = round(speed * rng.uniform(.94, 1.06), 3)
        release = 0.
        if arrival:
            distance, eta = arrival
            # Approximate unimpeded travel from rest, including acceleration.
            release = max(0., eta + rng.uniform(-.1, .1) - distance / speed - speed / (2 * WALK_ACCEL))
        return Walker(start, goal, speed, round(release, 3),
                      float(rng.choice([.2, .3, .4])), cooperation, int(rng.choice([-1, 1])), **kw)

    def cross(eta, x=6.3, direction=sign, speed=1., **kw):
        return walker((x, 4. + direction*2.7), (x, 4. - direction*2.7), speed, arrival=(2.7, eta), **kw)

    if case in PAUSES:
        # Keep the pre-stop intentions identical for the two restart directions.
        end = 2.7 if case == 'pause_return' else -2.7
        via = 4. - sign * (.3 if case == 'pause_offset' else 0.)
        eta = 3.8 if case == 'pause_narrow_early' else 4.8
        actors = walker((6.3, 4. + 2.7*sign), (6.3, 4. + end*sign), arrival=(2.7, eta),
                        via=(6.3, via), pause_s=PAUSES[case]),
    elif case.startswith('cross_gap_'):
        gap = 2.5 if case == 'cross_gap_short' else 7.5
        actors = cross(5.4, 5.8), cross(5.4 + gap, 7., -sign)
    elif case.startswith('cross_'):
        eta = {'cross_early': 4.4, 'cross_late': 9.2}.get(case, 6.4)
        actors = cross(eta, speed=1.6 if case == 'cross_fast' else 1.,
                       response='yield' if case == 'cross_yield' else ''),
    elif case.startswith('follow_'):
        actors = walker((4.2, 4. + sign*.1), (12., 4. + sign*.1), .32),
    elif case.startswith('door_'):
        actors = walker((11., 4.), (1., 4.), arrival=(4.8, 5.1 if case == 'door_early' else 9.5)),
    else:
        offset = sign * .55 if case == 'meet_offset' else 0.
        response = {'meet_yield': 'step_aside', 'meet_same_side': 'mirror'}.get(case, '')
        actors = walker((11., 4. + offset), (1., 4. + offset), cooperation=.3, response=response),
    return Scenario(f'{layout}-{case}-{seed}', case, actors, walls, blocks, seed=seed, detection_noise_m=.01,
                    association_outage_s=(4.5, 7.) if case == 'pause_unmatched' else ())


def scenario(layout, case, seed):
    if case in SPECIAL:
        if SPECIAL[case] != layout:
            raise ValueError('Unexpected interaction layout')
        return special(case, seed)
    if case not in CASES:
        raise ValueError('Unknown scenario')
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
