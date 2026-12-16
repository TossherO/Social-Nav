"""Pedestrian approach fixtures and closed-loop measurements."""

from dataclasses import asdict, dataclass, replace

import numpy as np

from . import simulate as sim


ORIGINAL = {case.name: case for case in sim.SCENARIOS}
DELAYED = dict(observation_period_s=.2, observation_latency_s=.3)


@dataclass
class ReactivePedestrian:
    """A plant-side response based only on the current approach."""

    response_s: float | None = None

    def at(self, time):
        time = np.asarray(time)
        x = 6.5 - .60 * np.clip(time, 0., 10.)
        progress = np.zeros_like(x) if self.response_s is None else np.clip((time-self.response_s)/2., 0., 1.)
        y = 4.04 - 1.12 * progress**2 * (3. - 2. * progress)
        return np.stack((x, y), axis=-1)

    def visible(self, time):
        return True

    def react(self, time, pose, velocity):
        if self.response_s is None:
            dx, dy = self.at(time) - pose[:2]
            if 0. < dx <= 3.1 and abs(dy) <= .75 and velocity[0] > .12:
                self.response_s = time


CROSSING = sim.Scenario(
    'moving_crossing', '已在前进时遇到横穿', (sim.Actor(4.35, 5.55, ((.6, 8., 0., -.66),)),),
    walls=(1.3, 6.7), initial_speed=.54, observation_period_s=.1, observation_latency_s=0.,
)
CLEARING = sim.Scenario(
    'moving_wait_restart', '窄道前进、停稳与重新起步',
    (sim.Actor(4.15, 4., ((4., 16., .73, 0.),), occlusions=((3., 3.35),)),),
    walls=(3.35, 4.65), initial_speed=.48, **DELAYED,
)
HEAD_ON = sim.Scenario(
    'head_on_cooperative', '迎面行人小幅侧让',
    (sim.Actor(6.3, 4.03, ((0., 1.8, -.63, 0.), (1.8, 3.5, -.59, -.76), (3.5, 11., -.55, 0.))),),
    initial_speed=.50, **DELAYED,
)
TWO_PEOPLE = ORIGINAL['wide_two_actors']
EXTRA = (
    CROSSING,
    replace(CROSSING, name='moving_crossing_5hz', title='前进中横穿 · 5 Hz', observation_period_s=.2),
    replace(CROSSING, name='moving_crossing_delayed', title='前进中横穿 · 5 Hz，延迟 0.3 s', **DELAYED),
    replace(CROSSING, name='moving_crossing_rollthrough', title='较早横穿 · 连续减速与回升',
            actors=(sim.Actor(4.7, 5.35, ((.2, 8., 0., -.72),)),), **DELAYED),
    replace(CROSSING, name='crossing_clears_before_arrival', title='早横穿 · 行人先清空通道',
            actors=(sim.Actor(4.7, 5.35, ((-1., 2.8, 0., -.85),)),), **DELAYED),
    replace(CROSSING, name='crossing_yields_before_lane', title='横穿者在车道前停下让行',
            actors=(sim.Actor(4.7, 5.67, ((.2, 1.9, 0., -.50), (9., 12., 0., -.60))),), **DELAYED),
    replace(CROSSING, name='late_slow_crossing', title='慢速晚横穿 · 刚过车道即停下',
            actors=(sim.Actor(5.35, 5.15, ((1.2, 8.1, 0., -.28),)),), **DELAYED),
    CLEARING,
    HEAD_ON,
    replace(HEAD_ON, name='head_on_uncooperative', title='迎面行人保持直行',
            actors=(sim.Actor(6.3, 4.03, ((0., 11., -.63, 0.),)),)),
    replace(HEAD_ON, name='head_on_lateral_room', title='迎面行人保持直行 · 存在侧向空间',
            actors=(sim.Actor(6.3, 3.65, ((0., 11., -.63, 0.),)),)),
    replace(HEAD_ON, name='reactive_pedestrian', title='迎面行人按当前逼近渐进让路',
            actors=(ReactivePedestrian(),)),
    replace(ORIGINAL['wide_slow_same_direction'], name='slow_delayed', title='同向慢行 · 5 Hz，延迟 0.3 s', **DELAYED),
    replace(ORIGINAL['wide_stationary_left'], name='stationary_lower_wall', title='静止行人 · 单侧墙内移',
            walls=(2.9, 6.)),
    replace(TWO_PEOPLE, name='head_on_turns', title='两人连续交会 · 迎面者横向切入',
            actors=(TWO_PEOPLE.actors[0], replace(TWO_PEOPLE.actors[1], motions=(
                (1.8, 3.6, -.78, 0.), (3.6, 5.6, -.65, .72), (5.6, 9.4, -.78, 0.))))),
)
REGRESSION = (*sim.SCENARIOS, *EXTRA)
REPRESENTATIVE = (
    sim.Scenario('two_sided_through', '两侧多人 · 中间可以直通',
                 (sim.Actor(4.6, 2.95), sim.Actor(5.4, 5.05), sim.Actor(7.6, 2.90),
                  sim.Actor(8.1, 5.12, ((0., 7., -.35, 0.),))),
                 initial_speed=.48, **DELAYED),
    sim.Scenario('narrow_pass', '窄道侧边有人 · 可通过',
                 (sim.Actor(5.3, 4.72),), walls=(3.0, 5.1), initial_speed=.42, **DELAYED),
    sim.Scenario('narrow_wait', '窄道有人短暂停留 · 等待后通过',
                 (sim.Actor(4.65, 4.0, ((6., 15., .85, 0.),)),),
                 walls=(3.4, 4.6), initial_speed=.42, **DELAYED),
    sim.Scenario('near_comfort', '近身静止行人 · 通行净距与速度',
                 (sim.Actor(4.8, 4.65),), walls=(2.3, 5.7), initial_speed=.48, **DELAYED),
)
VISIBILITY_AND_DELAY = (
    sim.Scenario('dense_bidirectional', '七名行人双向交会',
                 (sim.Actor(4.6, 2.65), sim.Actor(5.3, 5.05), sim.Actor(7.6, 2.88),
                  sim.Actor(8.4, 5.12, ((0., 8., -.50, 0.),)), sim.Actor(9.1, 3.04, ((0., 8., -.53, 0.),)),
                  sim.Actor(5.4, 4.34, ((0., 10., .28, 0.),)), sim.Actor(7.4, 5.27)),
                 initial_speed=.45, **DELAYED),
    sim.Scenario('blind_side_emerges', '近旁起步时检测与背景扫描均无回波',
                 (sim.Actor(2.73, 4.76, ((.8, 4.2, 1.05, .18),)),), **DELAYED),
    replace(CROSSING, name='delayed_actuation_crossing', title='前进中横穿 · 采集与执行均有延迟',
            actuation_latency_s=.27, **DELAYED),
    sim.Scenario('rear_emerges_unseen', '从后方接近进入视场 · 无既有轨迹',
                 (sim.Actor(1.38, 4.94, ((0., 5., 1.32, 0.), (1.8, 3.1, 0., -.49))),),
                 initial_speed=.38, phase='held_out', **DELAYED),
    sim.Scenario('near_blind_with_history', '曾检出行人进入近距盲区 · 跟踪保留至过期',
                 (sim.Actor(4.32, 4.92, ((0., 1.30, -1.13, -.14), (2.85, 6., .85, .25))),),
                 phase='held_out', **DELAYED),
)


def dense_holdout(seed):
    rng = np.random.default_rng(seed)
    actors = []
    for i, (x, y) in enumerate(((4.7, 2.65), (5.7, 5.36), (6.4, 3.08), (7.8, 5.08),
                                (8.9, 2.77), (10.2, 4.92), (10.75, 3.55), (11.35, 5.49))):
        vx = rng.uniform(.16, .32) if i < 2 else rng.uniform(-.62, -.28)
        vx = 0. if i in (2, 7) else vx
        y = float(y + rng.uniform(-.11, .11))
        x = float(x + rng.uniform(-.24, .24))
        actors.append(sim.Actor(x, y, ((0., float(rng.uniform(4.2, 7.0)), float(vx), 0.),)))
    return sim.Scenario(f'dense_held_out_{seed}', f'八名行人双向交会 · 留出种子 {seed}', tuple(actors),
                        walls=(1.7, 6.3), initial_speed=.45, phase='held_out', seed=seed, **DELAYED)


CASES = (*REGRESSION, *REPRESENTATIVE, *VISIBILITY_AND_DELAY, dense_holdout(4319), dense_holdout(7027))


def _sidestep(start, *, mirror=False):
    """Vary only the onset or the side. Keep the full 1.7 s lateral motion."""
    side = -1 if mirror else 1
    name = f'head_on_step_{round(10 * start)}' + ('_mirror' if mirror else '')
    actor = sim.Actor(6.3, 4. + side * .03, ((0., start, -.63, 0.),
                       (start, start + 1.7, -.59, -side * .76), (start + 1.7, 11., -.55, 0.)))
    return replace(HEAD_ON, name=name, title=f'迎面 {start:.1f} s 开始侧让' + (' · 镜像' if mirror else ''),
                   actors=(actor,))


_STRAIGHT = next(case for case in CASES if case.name == 'head_on_uncooperative')
# The 10 Hz cases approximate the measured observation-to-write and
# write-to-feedback intervals. They do not reproduce the chassis dynamics.
ONCOMING = (
    HEAD_ON, _STRAIGHT,
    *(_sidestep(t) for t in (1.6, 2., 2.2)),
    *(_sidestep(t, mirror=True) for t in (1.8, 2., 2.2)),
    *(replace(HEAD_ON, name=f'head_on_actuation_{ms}', title=f'迎面 · 指令延迟 {ms} ms',
              actuation_latency_s=ms / 1000) for ms in (150, 250)),
    *(replace(HEAD_ON, name=f'head_on_observation_{ms}', title=f'迎面 · 观测延迟 {ms} ms',
              observation_latency_s=ms / 1000) for ms in (200, 400)),
    *(replace(case, name=case.name + '_10hz', title=case.title + ' · 10 Hz',
              observation_period_s=.1, observation_latency_s=.1, background_period_s=.1,
              actuation_latency_s=.3) for case in (HEAD_ON, _STRAIGHT, _sidestep(2.), _sidestep(2.2))),
)


FIELDS = (
    ('通过主行人（s）', 'pass_s'), ('任务到达（s）', 'arrival_s'), ('首次降速（s）', 'first_brake_s'),
    ('首个降速指令生效（s）', 'first_brake_effective_s'),
    ('降速至名义交会的提前量（s）', 'brake_lead_s'), ('首次停稳（s）', 'first_full_stop_s'),
    ('停稳后重新前进（s）', 'restart_s'), ('降速后回升（s）', 'speed_recovery_s'),
    ('首次行人身体接触（s）', 'body_contact_s'), ('首次墙体接触（s）', 'wall_contact_s'),
    ('接触时纵向速度（m/s）', 'contact_speed_mps'),
    ('接触前最后一次停稳（s）', 'last_stop_before_contact_s'),
    ('最小人车净距（m）', 'min_person_gap_m'),
    ('最小墙距（m）', 'min_wall_gap_m'), ('累计停顿（s）', 'stopped_s'),
    ('最大实速跳变（m/s 每 0.1 s）', 'max_speed_step_mps'),
    ('最大指令跳变（m/s 每 0.1 s）', 'max_command_step_mps'),
    ('最大生效指令跳变（m/s）', 'max_applied_command_step_mps'),
    ('最大角速度指令跳变（rad/s 每 0.1 s）', 'max_angular_command_step_rps'),
    ('沿任务方向的进度（m）', 'forward_progress_m'), ('最大横移（m）', 'max_lateral_m'),
    ('实际速度候选', 'velocity_candidates'),
    ('进入速度评估前退出帧', 'velocity_early_exits'), ('实际速度评估 P95（ms）', 'velocity_eval_p95_ms'),
    ('后台参考查询', 'reference_queries'),
    ('整次仿真 CPU 墙钟（s）', 'elapsed_wall_s'),
)


def longitudinal_metrics(scenario, row, geometry, radius):
    frames = row['frames']
    samples = [frame['result'] for frame in frames]
    time = np.asarray([frame['t'] for frame in frames])
    speed = np.asarray([frame['velocity'][0] for frame in samples])
    command = np.asarray([frame['command'] for frame in samples])
    requested = command[:, 0]
    # A reduction by 0.08 m/s from the present moving speed marks the first
    # commanded deceleration. Estimate lead relative to a separate nominal
    # trajectory with the test's initial speed held constant.
    encounter = 8. if scenario.initial_speed > .05 else np.inf
    brakes = np.flatnonzero((time <= encounter) & (speed >= .10) & (speed - requested >= .08))
    idx = int(brakes[0]) if len(brakes) else None
    nominal_conflict = None
    if scenario.initial_speed > .05 and not any(isinstance(actor, ReactivePedestrian) for actor in scenario.actors):
        test_t = np.arange(0., 12., sim.TRUTH_DT)
        pose = sim.advance(np.asarray(scenario.start), [scenario.initial_speed, 0.], test_t)
        centres = np.stack([actor.at(test_t) for actor in scenario.actors], axis=1)
        offset = centres - pose[:, None, :2]
        c, s = np.cos(pose[:, 2, None]), np.sin(pose[:, 2, None])
        local = np.stack((c * offset[:, :, 0] + s * offset[:, :, 1],
                          -s * offset[:, :, 0] + c * offset[:, :, 1]), axis=-1)
        polygon = geometry.footprint
        nearest = np.clip(local, polygon.min(axis=0), polygon.max(axis=0))
        hits = np.flatnonzero((np.linalg.norm(local - nearest, axis=-1) <= radius).any(axis=1))
        if len(hits):
            nominal_conflict = float(test_t[hits[0]])
    stopped, restarted, recovered = None, None, None
    if idx is not None:
        stops = np.flatnonzero(abs(speed[idx:]) <= .03)
        if len(stops):
            at = idx + int(stops[0])
            stopped = float(time[at])
            starts = np.flatnonzero(speed[at:] >= .08)
            if len(starts):
                restarted = float(time[at + starts[0]])
        recoveries = np.flatnonzero((speed[idx + 2:] >= speed[idx] - .03) &
                                    (np.diff(speed, prepend=speed[0])[idx + 2:] >= .01))
        if len(recoveries):
            recovered = float(time[idx + 2 + recoveries[0]])
    contact_speed = last_stop = None
    if row['contact_velocity'] is not None:
        contact_speed = row['contact_velocity'][0]
        if abs(contact_speed) <= .03 and abs(row['contact_velocity'][1]) <= .03:
            resting = (abs(speed) <= .03) & (np.abs([frame['velocity'][1] for frame in samples]) <= .03)
            motion_before = np.flatnonzero(~resting)
            last = int(motion_before[-1]) + 1 if len(motion_before) else 0
            if last < len(time):
                last_stop = float(time[last])
    zero = np.flatnonzero((np.abs(speed) >= .04) & (np.abs(requested) <= .005))
    actuation = row['actuation']['commands']
    applied = np.asarray([scenario.initial_speed, *(event['velocity'][0] for event in actuation
                                                       if event['applied_s'] is not None)])
    return dict(first_brake_s=None if idx is None else float(time[idx]),
                first_brake_effective_s=None if idx is None else actuation[idx]['applied_s'],
                brake_lead_s=None if idx is None or nominal_conflict is None
                else round(nominal_conflict - float(time[idx]), 3),
                nominal_conflict_s=nominal_conflict, first_full_stop_s=stopped, restart_s=restarted,
                speed_recovery_s=recovered,
                contact_speed_mps=contact_speed, last_stop_before_contact_s=last_stop,
                first_moving_zero_s=float(time[zero[0]]) if len(zero) else None,
                actor_response_s=next(iter(row['reactive_responses_s']), None),
                max_speed_step_mps=float(np.max(np.abs(np.diff(speed)), initial=0.)),
                max_command_step_mps=float(np.max(np.abs(np.diff(requested)), initial=0.)),
                max_applied_command_step_mps=float(np.max(np.abs(np.diff(applied)), initial=0.)),
                max_angular_command_step_rps=float(np.max(np.abs(np.diff(command[:, 1])), initial=0.)),
                reference_queries=len(row['ref_queries']),
                velocity_eval_p95_ms=(row['velocity_eval_ms'] or {}).get('p95'),
                **row['candidate_counts'])


def evaluate(scenario, planning, motion, geometry, duration, *, scan_pattern=sim.DEFAULT_SCAN_PATTERN):
    fixture = asdict(scenario)
    row = sim.run(scenario, planning, motion, geometry, duration, scan_pattern=scan_pattern)
    row.update(longitudinal_metrics(scenario, row, geometry, planning['people']['body_radius_m']))
    frames = row.pop('frames')
    sampled = frames[::2]
    if sampled[-1] is not frames[-1]:
        sampled.append(frames[-1])
    times = dict(first_brake_s='开始降速', first_full_stop_s='纵向停稳', restart_s='重新前进',
                 body_contact_s='行人身体接触', wall_contact_s='墙体接触')
    for field, title in times.items():
        time = row[field]
        if time is not None:
            frame = min(sampled, key=lambda frame: abs(frame['t'] - time))
            frame['result'].setdefault('markers', []).append(f'{title} {time:.2f} s')
    source = ('合成走廊的地图导航闭环。跟踪和背景扫描各自按采集位姿判断视场和盲区，'
              '扫描模拟平地、竖直墙和人体圆柱的首个回波。场景使用截止时刻前已经交付的观测。'
              '车体延时执行独立安全发出的指令。'
              '画面中的行人真值用于离线测量。')
    if scan_pattern == 'dense':
        source += '扫描采用理想化密集束角，用于检验取得完整列证据后的行为。'
    else:
        source += '扫描采用 RS16 名义垂直束角，用于对照近距整列覆盖。'
    if scenario.name == 'reactive_pedestrian':
        source += '行人按当前的车辆接近状态侧让，两版均使用相同响应规则。'
    return dict(id=scenario.name, title=scenario.title, kind='simulation', phase=scenario.phase,
                source=source, fixture=fixture, audit=row, frames=sampled, footprint=sim.array(geometry.footprint),
                bounds=[.2, scenario.walls[0] - .6, 13.8, scenario.walls[1] + .6],
                walls=[[.2, scenario.walls[0] - .6, 13.8, scenario.walls[0]],
                       [.2, scenario.walls[1], 13.8, scenario.walls[1] + .6]],
                start=list(scenario.start), goal=list(scenario.goal))


