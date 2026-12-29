"""Fixed-time navigation loop. Scene acquisition, policy, guard and plant have separate clocks."""

from collections import Counter, deque
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from navigation.control.tracking import GoalMonitor
from navigation.control.vehicle import load_vehicle_profile
from navigation.kinematics import DIRECTIONAL_RATE_AXES, advance, velocity_step
from navigation.planning.backend import FootprintSearch
from navigation.planning.inputs import load_config
from navigation.planning.motion import load_motion_config, planning_motion_constraints
from navigation.planning.reference import ReferenceRuntime
from navigation.planning.runtime import ReferenceQuery
from navigation.safety.guard import LocalSafety

from .controllers import controller_for
from .crowd import Crowd
from .scenarios import DT, TRUTH_DT
from .sensors import CLOCK, CLOCK_OFFSET, MAP, ODOM, Observations

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / 'configs/wheelchair_vehicle.yaml'
LIBRARY = ROOT / 'outputs/runtime/build/planning/libsocial_nav_pose_search.so'


def settings(library=LIBRARY):
    geometry, motion, _ = load_vehicle_profile(PROFILE, load_motion_config(PROFILE), require_execution=True)
    polygon = geometry.footprint
    if len(polygon) != 4 or not np.all((polygon == polygon.min(axis=0)) | (polygon == polygon.max(axis=0))):
        raise ValueError('Contact evaluation requires a rectangular footprint')
    motion['collision_backend'] = 'cpu'
    library = Path(library).resolve(strict=True)
    FootprintSearch(library)
    planning = load_config()
    planning['pose_search']['native_library'] = str(library)
    planning['motion_constraints'] = planning_motion_constraints(motion)
    return planning, motion, geometry


class Actuation:
    def __init__(self, initial, latency_s):
        self.target = initial.copy()
        self.latency_s = latency_s
        self.pending = deque()
        self.issued = []
        self.active = None

    def send(self, time, velocity, reason):
        event = dict(issued_s=time, scheduled_s=round(time + self.latency_s, 10),
                     applied_s=None, velocity=np.asarray(velocity).tolist(), safety_reason=reason)
        self.issued.append(event)
        self.pending.append(event)
        return event

    def apply(self, time):
        while self.pending and self.pending[0]['scheduled_s'] <= time + 1e-9:
            event = self.pending.popleft()
            event['applied_s'] = event['scheduled_s']
            self.target = np.asarray(event['velocity'])
            self.active = event

    def intervals(self, start, end):
        self.apply(start)
        while start < end - 1e-9:
            boundary = min(end, self.pending[0]['scheduled_s']) if self.pending else end
            yield start, boundary - start, self.target
            start = boundary
            self.apply(start)

class InProcessWorker:
    """Deliver one real query at the first control tick after its simulated completion."""

    def __init__(self, planning, geometry):
        self.query = ReferenceQuery(planning, geometry)
        self.ready, self.job, self.started = True, None, 0.
        self.calls = []
        self.clock = None

    def send(self, job):
        if self.job is not None:
            raise AssertionError('Expected one pending reference request')
        self.job = job
        self.available = self.clock.now + self.delay

    def poll(self):
        job = self.job
        if job is None or self.clock.now + 1e-9 < self.available:
            return None
        self.job = None
        start = perf_counter()
        envelope = self.query.query(job, job['scene'], job['asset'])
        compute_s = perf_counter() - start
        result = envelope['result']
        attempts = result.get('search_attempts', ())
        self.calls.append(dict(source_s=job['now'] - CLOCK_OFFSET, reason=result['reason'], available_s=self.available,
                               people_detour=bool(job.get('people_detour')),
                               expanded=sum(a.get('expanded', 0) for a in attempts),
                               disconnected=any(a.get('reason') == 'disconnected_search_region' for a in attempts),
                               consumed_s=self.clock.now,
                               compute_ms=compute_s * 1000.))
        self.query.release_scene()
        return job, dict(job_id=job['job_id'], result=envelope, compute_s=compute_s, error=None)

    def restart(self):
        raise AssertionError('Unexpected logical worker timeout')

    def stop(self):
        self.job = None


def array(value):
    return np.asarray(value).round(4).tolist()


def truth(scenario, body, start_velocity, end_velocity, time, geometry, radius, duration=DT):
    offsets = np.linspace(0., duration, max(1, int(np.ceil(duration / TRUTH_DT - 1e-9))) + 1)
    frame = geometry.motion_frame
    poses = frame.to_base(advance(frame.from_base(body), (start_velocity + end_velocity) / 2., offsets))
    c, s = np.cos(poses[:, 2]), np.sin(poses[:, 2])
    polygon = geometry.footprint
    world_x = poses[:, 0, None] + c[:, None] * polygon[:, 0] - s[:, None] * polygon[:, 1]
    world_y = poses[:, 1, None] + s[:, None] * polygon[:, 0] + c[:, None] * polygon[:, 1]
    wall = np.min([world_y.min(axis=1) - scenario.walls[0], scenario.walls[1] - world_y.max(axis=1),
                   world_x.min(axis=1) - .2, scenario.length - .2 - world_x.max(axis=1)], axis=0)
    for x0, y0, x1, y1 in scenario.blocks:
        # Separating axes of both rectangles. Positive values are conservative gap bounds.
        dx, dy = (x0+x1)/2 - poses[:, 0], (y0+y1)/2 - poses[:, 1]
        u, v = dx*c + dy*s, dy*c - dx*s
        du = (abs(c)*(x1-x0) + abs(s)*(y1-y0))/2
        dv = (abs(s)*(x1-x0) + abs(c)*(y1-y0))/2
        gap = np.maximum.reduce((x0 - world_x.max(axis=1), world_x.min(axis=1) - x1,
                                 y0 - world_y.max(axis=1), world_y.min(axis=1) - y1,
                                 u - du - polygon[:, 0].max(), polygon[:, 0].min() - u - du,
                                 v - dv - polygon[:, 1].max(), polygon[:, 1].min() - v - dv))
        wall = np.minimum(wall, gap)
    if not scenario.actors:
        return offsets, poses, wall, np.empty((len(offsets), 0))
    centres = np.stack([actor.at(time + offsets) for actor in scenario.actors], axis=1)
    delta = centres - poses[:, None, :2]
    local = np.stack([c[:, None] * delta[:, :, 0] + s[:, None] * delta[:, :, 1],
                      -s[:, None] * delta[:, :, 0] + c[:, None] * delta[:, :, 1]], axis=-1)
    closest = np.clip(local, polygon.min(axis=0), polygon.max(axis=0))
    person = np.linalg.norm(local - closest, axis=-1) - radius
    return offsets, poses, wall, person


def advance_plant(scenario, actuation, pose, velocity, time, geometry, radius, motion):
    segments = []
    for start, duration, target in actuation.intervals(time, time + DT):
        after = velocity_step(velocity, target, motion, duration)
        offsets, poses, walls, people = truth(scenario, pose, velocity, after, start, geometry, radius, duration)
        velocities = velocity + (offsets / duration)[:, None] * (after - velocity)
        hits = np.flatnonzero((walls <= 0.) | (people <= 0.).any(axis=1))
        indices = slice(bool(segments), int(hits[0]) + 1 if len(hits) else None)
        segments.append(tuple(value[indices] for value in
                              (start - time + offsets, poses, walls, people, velocities)))
        if len(hits):
            break
        pose, velocity = poses[-1], after
    return (*[np.concatenate(values) for values in zip(*segments)], bool(len(hits)))


def display_people(scenario, model, time, radius, observation):
    people = []
    horizons = np.arange(0., model.config['horizon_s'] + 1e-8, .5)
    if model.tracks:
        means, _ = model.positions(model.origin + horizons)
    for i, actor in enumerate(scenario.actors):
        key = str(i + 1)
        person = dict(id=key, xy=array(actor.at(time)), radius=radius, visible=key in observation['measured'],
                      velocity=None, forecasts=[])
        model_index = next((j for j, track in enumerate(model.tracks)
                            if track['identity'][-1].split('.')[0] == key), None)
        if model_index is not None:
            velocity = model.tracks[model_index]['velocity']
            person['velocity'] = None if velocity is None else array(velocity)
            person['forecasts'] = [
                dict(h=round(float(horizon), 3), xy=array(xy))
                for horizon, xy in zip(horizons, means[:, model_index])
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



def run(scenario, planning, motion, geometry, duration, *, algorithm='transit', execution_checks=True):
    if not np.isfinite(duration) or duration < DT or not np.isclose(duration / DT, round(duration / DT)):
        raise ValueError('Duration must be a positive multiple of 0.1 s')
    radius = planning['people']['body_radius_m']
    crowd = Crowd(scenario, radius)
    scenario = replace(scenario, actors=crowd.walkers)
    observations = Observations(scenario, geometry, radius)
    plant = motion.copy()
    for key in ('max_acceleration_mps2', 'max_angular_acceleration_rps2', *DIRECTIONAL_RATE_AXES):
        if key in plant:
            plant[key] *= scenario.acceleration_scale
    rng = np.random.default_rng([scenario.seed, 124])
    phases = None if scenario.timing_seed is None else np.random.default_rng([scenario.timing_seed, 124])
    asset = observations.static_asset
    request = dict(request_id=scenario.name, task_id=scenario.name, goal_revision=1, mode='mapped',
                   frame_id=MAP, target_reference='base_link', goal=scenario.goal,
                   goal_behavior='stop', map_snapshot_id='static-a')
    axis = np.subtract(scenario.goal[:2], scenario.start[:2])
    axis = axis / max(np.linalg.norm(axis), 1e-8)
    owner = ReferenceRuntime(planning, motion, geometry, worker_factory=InProcessWorker)
    controller = controller_for(algorithm, planning, motion, geometry, asset)
    monitor = GoalMonitor(controller.goal_settings, geometry=geometry, asset=asset, planning=planning)
    safety = LocalSafety(geometry, motion, planning['safety_margin_m'], people_settings=planning['people'],
                         execution=execution_checks, simulation=not execution_checks, asset=asset, planning=planning)
    clock = SimpleNamespace(now=0.)
    owner.worker.clock, owner.worker.delay = clock, scenario.planning_s
    owner.set_policy_epoch(controller.policy_epoch)
    pose, velocity = np.asarray(scenario.start), np.array([scenario.initial_speed, 0.])
    actuation = Actuation(velocity, scenario.actuation_latency_s)
    wall_gap, person_gap = np.inf, np.full(len(scenario.actors), np.inf)
    worst_wall = worst_person = None
    arrival = collision = person_contact = wall_contact = None
    contact_velocity = None
    stopped_s = max_lateral = 0.
    frames, step_times, dwa_times = [], [], []
    gates, proposals, budgets = (Counter() for _ in range(3))
    counts = Counter()
    observed_ages, people_ages, evaluated_times, write_ages = [], [], [], []
    plant_feedback = {}
    travel_m = 0.
    trace = []
    centre = geometry.footprint.mean(axis=0)
    chair_radius = float(np.linalg.norm(geometry.footprint - centre, axis=1).max())
    began = perf_counter()
    with owner, patch('navigation.planning.reference.time', SimpleNamespace(monotonic=lambda: clock.now)), \
            patch('navigation.planning.runtime.query_time', lambda job: job['now']):
        # Fill the observation delay from prehistory. The evaluated plant and
        # its measurements begin at t=0. A moving plant already has a rolling
        # reference, built only after the first observation can be delivered.
        warmup_s = max(1., scenario.observation_latency_s + scenario.observation_period_s,
                       scenario.background_latency_s + scenario.background_period_s)
        history = -int(np.ceil(warmup_s / DT))
        for index in range(history, 0):
            elapsed = clock.now = round(index * DT, 10)
            now = round(CLOCK_OFFSET + elapsed, 10)
            frame = geometry.motion_frame
            previous_pose = frame.to_base(advance(frame.from_base(pose), velocity, [elapsed]))[0]
            plant_feedback[now] = dict(status='valid', source='synthetic_approach_prehistory',
                pose=previous_pose.tolist(), velocity=velocity.tolist(), stamp_s=now,
                local_identity=[scenario.name, 0, ODOM], clock_domain=CLOCK,
                forward_motion_evidence=bool(velocity[0] > 0.))
            scene = observations.scene(elapsed, previous_pose)
            if scene is None or scenario.initial_speed <= 0.:
                continue
            if not owner.update(request, scene, plant_feedback[scene.record['as_of']], asset, now=now):
                raise AssertionError(owner.reason)
            owner.tick(now=now, clock_domain=CLOCK)
        if scenario.initial_speed > 0.:
            safety.last_target = actuation.target.copy()
        for step in range(round(duration / DT) + 1):
            elapsed = clock.now = round(step * DT, 10)
            now = round(CLOCK_OFFSET + elapsed, 10)
            measured = pose + rng.uniform(-scenario.feedback_noise, scenario.feedback_noise, size=3)
            scene = observations.scene(elapsed, measured)
            feedback = dict(status='valid', source='synthetic_differential_plant', pose=measured.tolist(),
                            velocity=velocity.tolist(), stamp_s=now, local_identity=[scenario.name, 0, ODOM],
                            clock_domain=CLOCK, forward_motion_evidence=bool(velocity[0] > .04))
            actuation.apply(elapsed)
            if (max(np.max(abs(velocity)), np.max(abs(actuation.target))) < .01
                    and all(np.max(np.abs(event['velocity'])) < .01 for event in actuation.pending)):
                feedback['stationary_evidence'] = dict(position_span_m=0., yaw_span_rad=0.,
                                                      linear_bound_mps=0., angular_bound_rps=0.)
            plant_feedback[now] = feedback
            step_start = perf_counter()
            # Sample once per tick. The control phase is the age of the latest
            # localization feedback. The world continues moving until application.
            phase = scenario.control_phase_s
            if phases is not None:
                phase += phases.uniform(-scenario.phase_jitter_s, scenario.phase_jitter_s)
            now += phase
            clock.now = elapsed + phase
            if not owner.update(request, scene, plant_feedback[scene.record['as_of']], asset, now=now):
                raise AssertionError(owner.reason)
            status = owner.tick(now=now, clock_domain=CLOCK)
            proposal = controller.command(request, scene, feedback, status['result'], now=now,
                        clock_domain=CLOCK, dt=DT, pending=safety.last_target)
            checked = now + scenario.decision_s
            command = safety.gate(proposal, request, scene, feedback, now=checked,
                                         clock_domain=CLOCK, dt=DT)
            goal = monitor.update(request, scene, feedback, now=checked, clock_domain=CLOCK,
                                          active=command['reason'] in (None, 'planner_unavailable'))
            tick = dict(result=controller.result, goal=goal)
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
            people_source = scene.record['people'].get('data')
            people_age = None if people_source is None else now - people_source['stamp_s']
            if people_age is not None:
                people_ages.append(people_age)
            owner.note_control(dict(stamp_s=now, request=request, feedback=feedback, clock_domain=CLOCK,
                                    scene_binding=scene.record['input_fingerprint'], proposal=proposal))
            step_times.append((perf_counter() - step_start) * 1000.)
            gate_reason, control_reason = command.get('reason'), proposal.get('reason')
            wire = checked + scenario.write_s
            write_ages.append(wire - scene.record['as_of'])
            issued = actuation.send(round(wire-CLOCK_OFFSET, 10), command['velocity'], gate_reason)
            issued.update(decision_s=now-CLOCK_OFFSET, checked_s=checked-CLOCK_OFFSET,
                          feedback_s=feedback['stamp_s']-CLOCK_OFFSET, scan_age_s=write_ages[-1])
            actuation.apply(elapsed)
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
                         reference=array(geometry.motion_frame.to_base(np.asarray(reference_path))[:, :2]) if len(reference_path) else [],
                         proposal=array(np.asarray(trajectory)[:, 1:3]) if len(trajectory) else [],
                         endpoint=array(geometry.polygon(trajectory[-1][1:4])) if len(trajectory) else [],
                         reason=control_reason, velocity=array(velocity), command=command['velocity'],
                         requested=proposal.get('velocity'), feedback_pose=array(measured),
                         command_timing=issued, applied_command=array(actuation.target),
                         applied_command_issue_s=None if actuation.active is None else actuation.active['issued_s'],
                         applied_command_effective_s=None if actuation.active is None else actuation.active['applied_s'],
                         ms=round(proposal['compute_ms'], 3), candidates=candidate_count,
                         observation_age_s=round(age, 4),
                         people_observation_age_s=None if people_age is None else round(people_age, 4),
                         safety_reason=gate_reason,
                         policy=algorithm,
                         conflict=proposal.get('pedestrian_conflict'), reference_state=status.get('reason'),
                         controller_near_people=proposal.get('near_people'),
                         safety_near_people=command.get('near_people'),
                         timing_ms=proposal.get('timing_ms', {}))
            model = controller._model(scene)
            frames.append(dict(t=elapsed, people=display_people(scenario, model, elapsed, radius, observations.audit),
                               observation=observations.audit, result=frame))
            if (tick['goal']['task_completed']
                    and 'stationary_evidence' in feedback):
                arrival = elapsed
                break
            if step == round(duration / DT):
                break
            heading = np.array([np.cos(pose[2]), np.sin(pose[2])])
            chair_xy = pose[:2] + centre[0] * heading + centre[1] * heading[::-1] * [-1., 1.]
            chair_velocity = velocity[0] * heading + velocity[1] * (chair_xy - pose[:2])[::-1] * [-1., 1.]
            crowd.step(elapsed, (chair_xy, chair_velocity, chair_radius))
            offsets, poses, walls, people, velocities, hit = advance_plant(
                scenario, actuation, pose, velocity, elapsed, geometry, radius, plant)
            stamps = elapsed + offsets
            walkers = [actor.at(stamps) for actor in crowd.walkers]
            trace.append(np.column_stack((stamps, poses, velocities, walls, people, *walkers))[int(step > 0):])
            travel_m += np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1).sum()
            if hit:
                collision = elapsed + offsets[-1]
                contact_velocity = array(velocities[-1])
            frame['clearance'] = dict(person_m=round(float(people[0].min()), 4) if people.size else None,
                                      wall_m=round(float(walls[0]), 4))
            wall_index = int(np.argmin(walls))
            if people.size:
                person_index, actor_index = np.unravel_index(people.argmin(), people.shape)
            if walls[wall_index] < wall_gap:
                worst_wall = dict(t=round(elapsed + offsets[wall_index], 3), pose=array(poses[wall_index]),
                                  gap_m=float(walls[wall_index]), last_control=control_reason, last_guard=gate_reason)
            if people.size and people[person_index, actor_index] < person_gap.min():
                nearest_time = elapsed + offsets[person_index]
                worst_person = dict(t=round(nearest_time, 3), pose=array(poses[person_index]), actor=int(actor_index + 1),
                                    actor_xy=array(scenario.actors[actor_index].at(nearest_time)),
                                    gap_m=float(people[person_index, actor_index]),
                                    last_control=control_reason, last_guard=gate_reason)
            wall_gap, person_gap = min(wall_gap, walls.min()), np.minimum(person_gap, people.min(axis=0))
            person_contact = first_time(person_contact, offsets, (people <= 0.).any(axis=1), elapsed)
            wall_contact = first_time(wall_contact, offsets, walls <= 0., elapsed)
            delta = poses[:, :2] - scenario.start[:2]
            max_lateral = max(max_lateral, np.max(abs(delta[:, 0]*axis[1] - delta[:, 1]*axis[0])))
            if elapsed >= .5 and np.max(abs(velocities[-1])) <= .03:
                stopped_s += offsets[-1]
            pose = poses[-1]
            velocity = velocities[-1]
            if collision is not None:
                break
    trace = np.vstack(trace)
    final_time = trace[-1, 0]
    if collision is not None:
        # Last displayed frame is the contact pose, not the previous control tick.
        frames.append(dict(t=final_time, people=[dict(id=str(i + 1), xy=array(w.at(final_time)), radius=radius,
                         visible=False, forecasts=[]) for i, w in enumerate(crowd.walkers)],
                         observation=None, result=dict(pose=array(pose), footprint_world=array(geometry.polygon(pose)),
                         velocity=array(velocity), reference=[], proposal=[], reason='contact', safety_reason=None)))
    return dict(
        scenario=scenario.name, algorithm=algorithm, arrival_s=arrival, path_length_m=travel_m,
        duration_s=final_time, outcome='contact' if collision is not None else 'arrived' if arrival is not None else 'timeout',
        collision_s=collision, body_contact_s=person_contact,
        wall_contact_s=wall_contact, contact_velocity=contact_velocity, max_lateral_m=float(max_lateral),
        forward_progress_m=float((pose[:2] - scenario.start[:2]) @ axis),
        min_person_gap_m=float(person_gap.min()) if person_gap.size else None, per_actor_min_gap_m=person_gap.tolist(),
        min_wall_gap_m=float(wall_gap), worst_person=worst_person, worst_wall=worst_wall,
        stopped_s=round(stopped_s, 3),
        final_pose=array(pose),
        final_velocity=array(velocity), control_reasons=dict(proposals), safety_reasons=dict(gates),
        safety_veto_ticks=sum(count for reason, count in gates.items() if reason not in ('allowed', 'planner_unavailable')),
        budget_exits=dict(budgets), ref_queries=owner.worker.calls,
        candidate_counts=dict(counts), observation_age_s=distribution(observed_ages),
        people_observation_age_s=distribution(people_ages),
        velocity_eval_ms=distribution(evaluated_times),
        control_ms=distribution(dwa_times),
        control_budget_overruns=sum(value > 1000 * controller.settings['max_compute_s'] for value in dwa_times),
        step_overruns=sum(value > 1000 * DT for value in step_times),
        scan_to_write_s=distribution(write_ages),
        ref_query_ms=distribution([row['compute_ms'] for row in owner.worker.calls]),
        step_wall_ms=distribution(step_times), elapsed_wall_s=round(perf_counter() - began, 3),
        actuation=dict(configured_latency_s=scenario.actuation_latency_s, commands=actuation.issued),
        per_actor_first_evidence=observations.first_evidence,
        walker_events=[w.events for w in crowd.walkers],
        walker_holds=crowd.holds, walker_arrivals_s=[w.arrival if w.arrival is not None and w.arrival <= final_time + 1e-8
                                                   else None for w in crowd.walkers],
        trace=trace,
        frames=frames,
    )
