"""Offline CPU closed-loop fixtures with independent safety execution checks."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import navigation
from navigation.control.runtime import DwaNavigationControl
from navigation.kinematics import advance, velocity_step
from navigation.planning.people import PeopleModel
from navigation.planning.reference import ReferenceRuntime
from navigation.planning.runtime import ReferenceQuery
from navigation.safety.guard import LocalSafety
from perception.environment.context import fingerprint
from perception.environment.layers import GridSnapshot, load_config as environment_config
from perception.environment.scene import assemble_scene


DT = .1
TRUTH_DT = .01
RESOLUTION = .1
CLOCK, ODOM, MAP = 'simulation', 'sim_odom', 'map'
ROOT = Path(navigation.__file__).resolve().parents[1]
PROFILE = ROOT / 'configs/wheelchair_vehicle.yaml'
COVARIANCE_ORDER = ['x', 'y', 'z', 'dx', 'dy', 'dz', 'yaw', 'vx', 'vy', 'vz']
TRACK_COVARIANCE = np.diag([.02**2] * 3 + [0.] * 4 + [.03**2] * 3).ravel().tolist()


@dataclass(frozen=True)
class Actor:
    x: float
    y: float
    motions: tuple = ()
    occlusions: tuple = ()

    def at(self, time):
        xy = np.zeros((*np.shape(time), 2)) + [self.x, self.y]
        for begin, end, vx, vy in self.motions:
            xy += np.clip(np.asarray(time) - begin, 0., end - begin)[..., None] * [vx, vy]
        return xy

    def visible(self, time):
        return not any(begin <= time < end for begin, end in self.occlusions)


@dataclass(frozen=True)
class Scenario:
    name: str
    title: str
    actors: tuple
    walls: tuple = (2., 6.)
    start: tuple = (2., 4., 0.)
    goal: tuple = (10.5, 4.)
    phase: str = 'development'
    covariance: bool = True
    initial_speed: float = 0.
    observation_period_s: float = DT
    observation_latency_s: float = 0.


SCENARIOS = (
    Scenario('wide_stationary_left', '宽道静止 · 左侧', (Actor(5.55, 4.20),)),
    Scenario('wide_stationary_right', '宽道静止 · 右侧镜像', (Actor(5.55, 3.80),)),
    Scenario('wide_crossing', '宽道先行横穿', (Actor(4.9, 5.7, ((0., 6.5, 0., -.51),)),), (1.5, 6.5)),
    Scenario('narrow_stationary', '窄道持续阻塞', (Actor(5.55, 4.),), (3.4, 4.6)),
    Scenario('wide_slow_same_direction', '宽道同向慢行', (Actor(4.85, 4.2, ((0., 38., .18, 0.),)),)),
    Scenario('reverse_stationary', '反向行驶 · 独立初始条件', (Actor(6.95, 3.75),),
             start=(10.8, 4.1, np.pi), goal=(2.0, 4.1), phase='regression'),
    Scenario('late_crossing', '较晚横穿 · 独立初始条件', (Actor(5.6, 5.45, ((2.5, 8.9, 0., -.50),)),),
             walls=(1.6, 6.4), start=(2.4, 4.15, 0.), goal=(10.35, 4.15), phase='regression'),
    Scenario('narrow_clearing', '窄道停留后向前离开', (Actor(5.55, 4., ((7., 16., .77, 0.),)),),
             walls=(3.4, 4.6), phase='regression'),
    Scenario('wide_two_actors', '宽道静止与迎面行人', (Actor(5.55, 4.24),
             Actor(8.8, 3.12, ((1.8, 9.4, -.78, 0.),))), phase='regression'),
    Scenario('temporarily_occluded', '短暂丢失行人跟踪 · LiDAR 仍可见',
             (Actor(5.55, 4.20, occlusions=((2.0, 2.5),)),),
             phase='regression'),
    Scenario('missing_covariance', '宽道静止 · 缺少跟踪协方差', (Actor(5.55, 4.20),),
             phase='regression', covariance=False),
    Scenario('reverse_two_actors', '反向行驶 · 静止与迎面行人', (Actor(7.20, 3.78),
             Actor(3.7, 5.25, ((.8, 12.5, .64, 0.),))), walls=(1.6, 6.8),
             start=(11.2, 4.10, np.pi), goal=(2.0, 4.10), phase='held_out'),
    Scenario('lead_stops', '同向行人在前方停下', (Actor(5.3, 4.28, ((0., 3.2, .32, 0.),)),),
             walls=(1.8, 6.2), start=(2.2, 3.96, .02), goal=(10.7, 3.96), phase='held_out'),
)


class Observations:
    def __init__(self, scenario, geometry, radius):
        self.scenario = scenario
        self.geometry = geometry
        self.radius = radius
        self.cells = np.zeros((80, 140), np.int8)
        low, high = (round(y / RESOLUTION) for y in scenario.walls)
        self.cells[:low] = self.cells[high:] = 100
        self.cells[:, :2] = self.cells[:, -2:] = 100
        self.cells.flags.writeable = False
        self.settings = environment_config()['scene']
        self.previous = {}
        self.pending = []
        self.delivered = None

    def asset(self):
        metadata = dict(shape=list(self.cells.shape), resolution=RESOLUTION, origin_xy=[0., 0.],
                        frame_id=MAP, map_id='map-a', snapshot_id='static-a', stamp_s=10.,
                        geometry_status='OBSERVED')
        grid = GridSnapshot(metadata, dict(occupancy=self.cells))
        return SimpleNamespace(snapshot=grid, manifest=dict(snapshot_id='static-a',
                               layers_sha256=sha256(self.cells.tobytes()).hexdigest()))

    def scene(self, time, pose):
        scenario = self.scenario
        if round(time / DT) % round(scenario.observation_period_s / DT) == 0:
            frame = self.capture(time, pose)
            self.pending.append((time + scenario.observation_latency_s, frame))
        while self.pending and self.pending[0][0] <= time + 1e-9:
            _, self.delivered = self.pending.pop(0)
        return self.delivered

    def capture(self, time, pose):
        scenario = self.scenario
        stamp = 10. + time
        c, s = np.cos(pose[2]), np.sin(pose[2])
        world_from_base = np.eye(4)
        world_from_base[:2, :2] = [[c, -s], [s, c]]
        world_from_base[:2, 3] = pose[:2]
        world_from_lidar = (world_from_base @ self.geometry.base_from_lidar).tolist()
        identity = dict(session_id=scenario.name, generation=0, frame_id=ODOM)
        association = dict(valid=True, map_id='map-a', map_frame=MAP, map_revision=0,
                           local_frame=ODOM, local_session_id=scenario.name, local_generation=0,
                           stamp_s=stamp, measurement_stamp_s=stamp, map_from_local=np.eye(4).tolist(),
                           association_session='synthetic_map_association', association_generation=0)
        tracks, circles = [], []
        for i, actor in enumerate(scenario.actors):
            key = str(i + 1)
            if actor.visible(time):
                xy = actor.at(time)
                previous = self.previous.get(key)
                contiguous = previous is not None and stamp - previous[0] <= scenario.observation_period_s * 1.01
                velocity = [*((xy - previous[1]) / (stamp - previous[0])), 0.] if contiguous else None
                self.previous[key] = (stamp, xy, velocity)
            elif key in self.previous:
                # The tracking source coasts on its last measurement. The
                # independent LiDAR occupancy still sees this stationary actor.
                _, xy, velocity = self.previous[key]
            else:
                continue
            last = self.previous[key][0]
            tracks.append(dict(track_id=key, box=[*xy, 0., .5, .5, 1.7, 0.],
                               confirmed=velocity is not None, velocity_xyz_mps=velocity,
                               last_observed_stamp_s=last,
                               covariance=TRACK_COVARIANCE if scenario.covariance else None))
            circles.append(dict(identity=['synthetic_tracker', 0, key], xy=actor.at(time).tolist(), radius_m=self.radius,
                                points=1, current_only=not actor.visible(time)))
        people_source = fingerprint([stamp, tracks])
        people = dict(observation_id=f'person:{stamp}', stamp_s=stamp, clock_domain=CLOCK,
                      health='valid', frame_id=ODOM, session_id='synthetic_tracker', generation=0,
                      sequence_id=scenario.name, pose_stamp_s=stamp, world_from_lidar=world_from_lidar,
                      input_fingerprint=people_source, localization_binding=identity,
                      tracks=tracks, covariance_order=COVARIANCE_ORDER, velocity_semantics='world_motion',
                      detections=[], detection_frame_id='rslidar')
        metadata = dict(identity, shape=list(self.cells.shape), resolution=RESOLUTION, origin_xy=[0., 0.],
                        snapshot_id=f'{scenario.name}:{stamp}', stamp_s=stamp, geometry_status='OBSERVED',
                        world_from_lidar=world_from_lidar, sensor_frame='rslidar', association=association,
                        localization_source='synthetic_differential_plant', source='synthetic_known_corridor',
                        person_objects=dict(method='tracked_person_circles', stamp_s=stamp,
                                            local_identity=[scenario.name, 0, ODOM],
                                            people_source=people_source, objects=circles))
        return assemble_scene(GridSnapshot(metadata, dict(occupancy=self.cells)),
                              clock_domain=CLOCK, settings=self.settings, people=people)


class InProcessWorker:
    """Preserve one pending request and deliver the real planner result next tick."""

    def __init__(self, planning, geometry):
        self.query = ReferenceQuery(planning, geometry)
        self.ready, self.job, self.started = True, None, 0.
        self.calls = []

    def send(self, job):
        if self.job is not None:
            raise AssertionError('Expected one pending reference request')
        self.job = job

    def poll(self):
        job = self.job
        if job is None:
            return None
        self.job = None
        start = perf_counter()
        envelope = self.query.query(job, job['scene'], job['asset'])
        compute_s = perf_counter() - start
        result = envelope['result']
        self.calls.append(dict(source_s=job['now'], reason=result['reason'],
                               compute_ms=compute_s * 1000.))
        self.query.release_scene()
        return job, dict(job_id=job['job_id'], result=envelope, compute_s=compute_s, error=None)

    def restart(self):
        raise AssertionError('Unexpected logical worker timeout')

    def stop(self):
        self.job = None


def array(value):
    return np.asarray(value).round(4).tolist()


def guidance_action(proposal):
    action = proposal.get('pedestrian_detour')
    if not action:
        return None
    return {key: action[key] for key in ('status', 'reason', 'side', 'speed_limit_mps', 'track_checked_side')
            if key in action and action[key] is not None}


def truth(scenario, body, start_velocity, end_velocity, time, geometry, radius):
    offsets = np.linspace(0., DT, round(DT / TRUTH_DT) + 1)
    poses = advance(body, (start_velocity + end_velocity) / 2., offsets)
    c, s = np.cos(poses[:, 2]), np.sin(poses[:, 2])
    polygon = geometry.footprint
    world_x = poses[:, 0, None] + c[:, None] * polygon[:, 0] - s[:, None] * polygon[:, 1]
    world_y = poses[:, 1, None] + s[:, None] * polygon[:, 0] + c[:, None] * polygon[:, 1]
    wall = np.min([world_y.min(axis=1) - scenario.walls[0], scenario.walls[1] - world_y.max(axis=1),
                   world_x.min(axis=1) - .2, 13.8 - world_x.max(axis=1)], axis=0)
    centres = np.stack([actor.at(time + offsets) for actor in scenario.actors], axis=1)
    delta = centres - poses[:, None, :2]
    local = np.stack([c[:, None] * delta[:, :, 0] + s[:, None] * delta[:, :, 1],
                      -s[:, None] * delta[:, :, 0] + c[:, None] * delta[:, :, 1]], axis=-1)
    closest = np.clip(local, polygon.min(axis=0), polygon.max(axis=0))
    person = np.linalg.norm(local - closest, axis=-1) - radius
    direction = np.sign(scenario.goal[0] - scenario.start[0])
    passes = np.min(direction * world_x, axis=1)[:, None] >= direction * centres[:, :, 0] + radius + .1
    return offsets, poses, wall, person, passes


def display_people(scenario, model, time, radius):
    people = []
    horizons = np.arange(0., model.config['horizon_s'] + 1e-8, .5)
    if model.tracks:
        means, covariances, _ = model.gaussians(model.origin + horizons)
    for i, actor in enumerate(scenario.actors):
        key = str(i + 1)
        person = dict(id=key, xy=array(actor.at(time)), radius=radius, visible=actor.visible(time),
                      velocity=None, forecasts=[])
        model_index = next((j for j, track in enumerate(model.tracks) if track['identity'][-1] == key), None)
        if model_index is not None:
            velocity = model.tracks[model_index]['velocity']
            person['velocity'] = None if velocity is None else array(velocity)
            person['forecasts'] = [
                dict(h=round(float(horizon), 3), xy=array(xy), cov=array(cov))
                for horizon, xy, cov in zip(horizons, means[:, model_index], covariances[:, model_index])
            ]
            person['observation_age_s'] = round(model.as_of - model.tracks[model_index]['last_observed'], 3)
        people.append(person)
    return people


def distribution(values):
    return None if not len(values) else dict(
        count=len(values), p50=round(float(np.median(values)), 3),
        p95=round(float(np.percentile(values, 95)), 3), max=round(float(np.max(values)), 3),
    )


def first_time(previous, offsets, samples, elapsed):
    found = np.flatnonzero(samples)
    return elapsed + offsets[found[0]] if previous is None and len(found) else previous


def run(scenario, planning, motion, geometry, duration):
    radius = planning['people']['body_radius_m']
    observations = Observations(scenario, geometry, radius)
    asset = observations.asset()
    request = dict(request_id=scenario.name, task_id=scenario.name, goal_revision=1, mode='mapped',
                   frame_id=MAP, target_reference='base_link', goal=scenario.goal,
                   goal_behavior='stop', map_snapshot_id='static-a')
    owner = ReferenceRuntime(planning, motion, geometry, worker_factory=InProcessWorker)
    control = DwaNavigationControl(planning, motion, geometry, asset=asset, simulation=True)
    # Exercise the execution braking envelope without a chassis publisher.
    control.safety = LocalSafety(geometry, motion, planning['safety_margin_m'],
                                 people_settings=planning['people'], execution=True, asset=asset)
    clock = SimpleNamespace(now=0.)
    pose, velocity = np.asarray(scenario.start), np.array([scenario.initial_speed, 0.])
    target = velocity.copy()
    wall_gap, person_gap = np.inf, np.full(len(scenario.actors), np.inf)
    worst_wall = worst_person = None
    pass_times = [None] * len(scenario.actors)
    arrival = collision = person_contact = wall_contact = None
    contact_velocity = None
    stopped_s = max_lateral = 0.
    frames, step_times, dwa_times = [], [], []
    gates, proposals, budgets = (Counter() for _ in range(3))
    counts = Counter()
    observed_ages, evaluated_times = [], []
    reacting = [actor for actor in scenario.actors if callable(getattr(actor, 'react', None))]
    began = perf_counter()
    with owner, patch('navigation.planning.reference.time', SimpleNamespace(monotonic=lambda: clock.now)), \
            patch('navigation.planning.runtime.query_time', lambda job: job['now']):
        # Fill the observation delay from prehistory. The evaluated plant and
        # its measurements begin at t=0. A moving plant already has a rolling
        # reference, built only after the first observation can be delivered.
        history = -10 if scenario.initial_speed > 0. or scenario.observation_latency_s > 0. else 0
        for index in range(history, 0):
            elapsed = clock.now = round(index * DT, 10)
            now = 10. + elapsed
            previous_pose = advance(pose, velocity, [elapsed])[0]
            scene = observations.scene(elapsed, previous_pose)
            if scene is None or scenario.initial_speed <= 0.:
                continue
            feedback = dict(status='valid', source='synthetic_approach_prehistory',
                            pose=previous_pose.tolist(), velocity=velocity.tolist(),
                            stamp_s=now, local_identity=[scenario.name, 0, ODOM],
                            clock_domain=CLOCK, forward_motion_evidence=True)
            if not owner.update(request, scene, feedback, asset, now=now):
                raise AssertionError(owner.reason)
            owner.tick(now=now, clock_domain=CLOCK)
        if scenario.initial_speed > 0.:
            control.safety.last_target = target.copy()
        for step in range(round(duration / DT) + 1):
            elapsed = clock.now = round(step * DT, 10)
            now = 10. + elapsed
            for actor in reacting:
                actor.react(elapsed, pose, velocity)
            scene = observations.scene(elapsed, pose)
            feedback = dict(status='valid', source='synthetic_differential_plant', pose=pose.tolist(),
                            velocity=velocity.tolist(), stamp_s=now, local_identity=[scenario.name, 0, ODOM],
                            clock_domain=CLOCK, forward_motion_evidence=bool(velocity[0] > .04))
            if max(np.max(abs(velocity)), np.max(abs(target))) < .01:
                feedback['stationary_evidence'] = dict(position_span_m=0., yaw_span_rad=0.,
                                                      linear_bound_mps=0., angular_bound_rps=0.)
            step_start = perf_counter()
            if not owner.update(request, scene, feedback, asset, now=now):
                raise AssertionError(owner.reason)
            status = owner.tick(now=now, clock_domain=CLOCK)
            tick = control.step(request, scene, feedback, now=now, clock_domain=CLOCK, dt=DT,
                                result=status['result'])
            proposal, command = tick['proposal'], tick['command']
            result = tick['result'] or {}
            candidate_count = result.get('candidate_count', proposal.get('candidate_count')) or 0
            counts['velocity_candidates'] += candidate_count
            counts['velocity_evaluated_ticks'] += bool(candidate_count)
            counts['velocity_early_exits'] += not candidate_count
            counts['certification_attempts'] += (
                result.get('certification_attempts', proposal.get('certification_attempts')) or 0)
            if candidate_count:
                evaluated_times.append(proposal['compute_ms'])
            age = now - scene.record['as_of']
            observed_ages.append(age)
            owner.note_control(dict(stamp_s=now, request=request, feedback=feedback, clock_domain=CLOCK,
                                    scene_binding=scene.record['input_fingerprint'], proposal=proposal))
            step_times.append((perf_counter() - step_start) * 1000.)
            gate_reason, control_reason = command.get('reason'), proposal.get('reason')
            gates[gate_reason or 'allowed'] += 1
            proposals[control_reason or ('yielding_to_person' if proposal.get('yielding_to_person') else 'candidate')] += 1
            for name, value in (('dwa', control_reason), ('safety', gate_reason)):
                if value and ('budget' in value or 'timeout' in value):
                    budgets[f'{name}/{value}'] += 1
            dwa_times.append(proposal['compute_ms'])
            reference = status['result']
            reference_path = reference['result']['path'] if reference is not None else []
            trajectory = (tick['result'] or {}).get('trajectory', {}).get('points', [])
            frame = dict(pose=array(pose), footprint_world=array(geometry.polygon(pose)),
                         reference=array(np.asarray(reference_path)[:, :2]) if len(reference_path) else [],
                         proposal=array(np.asarray(trajectory)[:, 1:3]) if len(trajectory) else [],
                         reason=control_reason, velocity=array(velocity), command=command['velocity'],
                         ms=round(proposal['compute_ms'], 3), candidates=candidate_count,
                         observation_age_s=round(age, 4), safety_reason=gate_reason,
                         guidance=guidance_action(proposal),
                         timing_ms=proposal.get('timing_ms', {}))
            model = PeopleModel(scene, planning['people'])
            frames.append(dict(t=elapsed, people=display_people(scenario, model, elapsed, radius), result=frame))
            if tick['goal']['task_completed']:
                arrival = elapsed
                break
            if step == round(duration / DT):
                break
            # The latest safety-gated command becomes the next tick's input.
            after = velocity_step(velocity, target, motion, DT)
            target = np.asarray(command['velocity'])
            offsets, poses, walls, people, passes = truth(scenario, pose, velocity, after, elapsed, geometry, radius)
            hits = np.flatnonzero((walls <= 0.) | (people <= 0.).any(axis=1))
            if len(hits):
                terminal = int(hits[0])
                supported = slice(0, terminal + 1)
                offsets, poses, walls, people, passes = (
                    value[supported] for value in (offsets, poses, walls, people, passes))
                collision = elapsed + offsets[-1]
                contact_velocity = array(velocity + (after - velocity) * (offsets[-1] / DT))
            frame['clearance'] = dict(person_m=round(float(people[0].min()), 4),
                                      wall_m=round(float(walls[0]), 4))
            wall_index = int(np.argmin(walls))
            person_index, actor_index = np.unravel_index(people.argmin(), people.shape)
            if walls[wall_index] < wall_gap:
                worst_wall = dict(t=round(elapsed + offsets[wall_index], 3), pose=array(poses[wall_index]),
                                  gap_m=float(walls[wall_index]), last_control=control_reason, last_guard=gate_reason)
            if people[person_index, actor_index] < person_gap.min():
                nearest_time = elapsed + offsets[person_index]
                worst_person = dict(t=round(nearest_time, 3), pose=array(poses[person_index]), actor=int(actor_index + 1),
                                    actor_xy=array(scenario.actors[actor_index].at(nearest_time)),
                                    gap_m=float(people[person_index, actor_index]),
                                    last_control=control_reason, last_guard=gate_reason)
            wall_gap, person_gap = min(wall_gap, walls.min()), np.minimum(person_gap, people.min(axis=0))
            person_contact = first_time(person_contact, offsets, (people <= 0.).any(axis=1), elapsed)
            wall_contact = first_time(wall_contact, offsets, walls <= 0., elapsed)
            lateral = abs(poses[:, 1] - scenario.start[1])
            max_lateral = max(max_lateral, lateral.max())
            pass_times = [first_time(previous, offsets, passes[:, i], elapsed) for i, previous in enumerate(pass_times)]
            if elapsed >= .5 and np.max(abs(after)) <= .03:
                stopped_s += offsets[-1]
            pose = poses[-1]
            velocity = after if contact_velocity is None else np.asarray(contact_velocity)
            if collision is not None:
                break
    return dict(
        scenario=scenario.name, phase=scenario.phase, arrival_s=arrival, pass_s=pass_times[0],
        per_actor_pass_s=pass_times, collision_s=collision, body_contact_s=person_contact,
        wall_contact_s=wall_contact, contact_velocity=contact_velocity, max_lateral_m=float(max_lateral),
        forward_progress_m=float(np.sign(scenario.goal[0] - scenario.start[0]) * (pose[0] - scenario.start[0])),
        min_person_gap_m=float(person_gap.min()), per_actor_min_gap_m=person_gap.tolist(),
        min_wall_gap_m=float(wall_gap), worst_person=worst_person, worst_wall=worst_wall,
        stopped_s=round(stopped_s, 3),
        final_pose=array(pose),
        final_velocity=array(velocity), control_reasons=dict(proposals), safety_reasons=dict(gates),
        safety_veto_ticks=sum(count for reason, count in gates.items() if reason not in ('allowed', 'planner_unavailable')),
        budget_exits=dict(budgets), ref_queries=owner.worker.calls,
        candidate_counts=dict(counts), observation_age_s=distribution(observed_ages),
        velocity_eval_ms=distribution(evaluated_times),
        control_ms=distribution(dwa_times),
        control_budget_overruns=sum(value > 1000 * control.controller.settings['max_compute_s'] for value in dwa_times),
        step_overruns=sum(value > 1000 * DT for value in step_times),
        ref_query_ms=distribution([row['compute_ms'] for row in owner.worker.calls]),
        step_wall_ms=distribution(step_times), elapsed_wall_s=round(perf_counter() - began, 3),
        frames=frames,
    )


