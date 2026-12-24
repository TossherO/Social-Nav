"""Offline CPU closed-loop fixtures with independent safety execution checks."""

from collections import Counter, deque
from copy import deepcopy
from dataclasses import dataclass, replace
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
from perception.environment.context import fingerprint, layer_binding
from perception.environment.flat_map import LOCAL_FREE, FlatMapEnvironment, FlatPrior
from perception.environment.layers import GridSnapshot, load_config as environment_config
from perception.environment.scene import assemble_scene


DT = .1
TRUTH_DT = .01
RESOLUTION = .1
CLOCK_OFFSET = 10.
CLOCK, ODOM, MAP = 'simulation', 'sim_odom', 'map'
ROOT = Path(navigation.__file__).resolve().parents[1]
PROFILE = ROOT / 'configs/wheelchair_vehicle.yaml'
COVARIANCE_ORDER = ['x', 'y', 'z', 'dx', 'dy', 'dz', 'yaw', 'vx', 'vy', 'vz']
TRACK_COVARIANCE = np.diag([.02**2] * 3 + [0.] * 4 + [.03**2] * 3).ravel().tolist()
TRACK_TIMEOUT_S = 1.5
SCAN_ASSOCIATION_AGE_S = .25
SCAN_ASSOCIATION_DISTANCE_M = .20


@dataclass(frozen=True)
class SensorCoverage:
    near_m: float
    azimuth_deg: tuple[float, float]
    far_m: float | None = None
    x_bounds_m: tuple[float, float] | None = None
    lateral_limit_m: float | None = None

    def sees(self, xy, world_from_lidar):
        local = (np.r_[xy, 0.] - world_from_lidar[:3, 3]) @ world_from_lidar[:3, :3]
        distance = np.linalg.norm(local[:2])
        azimuth = np.degrees(np.arctan2(local[1], local[0]))
        return (distance >= self.near_m and self.azimuth_deg[0] <= azimuth <= self.azimuth_deg[1]
                and (self.far_m is None or distance <= self.far_m)
                and (self.x_bounds_m is None or self.x_bounds_m[0] <= local[0] <= self.x_bounds_m[1])
                and (self.lateral_limit_m is None or abs(local[1]) <= self.lateral_limit_m))


# Detection uses person centres. The scan's near limit represents returns
# retained by the online deskewing chain.
# See the system runbook for simulation and recorded-data evaluation.
DETECTION_COVERAGE = SensorCoverage(1.35, (-125., 125.), x_bounds_m=(-4.8, 14.4), lateral_limit_m=9.6)
BACKGROUND_COVERAGE = SensorCoverage(1., (-125., 135.), far_m=20.)
FLOOR_Z = -.95
SCAN_AZIMUTH_STEP_DEG = .25
SCAN_PATTERNS = {
    'dense': tuple(np.degrees(np.arctan(np.linspace(-1.75, 1.75, 141)))),
    'rs16_nominal': tuple(range(-15, 16, 2)),
}
DEFAULT_SCAN_PATTERN = 'rs16_nominal'
DENSE_SCAN_MAX_RAYS = 200_000


def scan_returns(coverage, world_from_lidar, bounds, centres, radius, elevation_deg):
    """Trace an idealized dense scan against the floor, walls and body cylinders."""
    yaw = np.arctan2(world_from_lidar[1, 0], world_from_lidar[0, 0])
    angles = yaw + np.radians(np.arange(coverage.azimuth_deg[0], coverage.azimuth_deg[1] + .01,
                                       SCAN_AZIMUTH_STEP_DEG))
    direction = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    sensor = world_from_lidar[:3, 3]
    low, high = np.asarray(bounds)
    wall_offsets = np.where(direction > 0., high - sensor[:2], low - sensor[:2])
    walls = np.min(np.divide(wall_offsets, direction, out=np.full_like(direction, np.inf),
                             where=direction != 0.), axis=1)
    slopes = np.tan(np.radians(elevation_deg))
    ground = np.divide(FLOOR_Z - sensor[2], slopes, out=np.full_like(slopes, np.inf), where=slopes < 0.)
    lower = np.divide(FLOOR_Z - sensor[2], slopes, out=np.full_like(slopes, -np.inf), where=slopes != 0.)
    upper = np.divide(FLOOR_Z + 1.7 - sensor[2], slopes, out=np.full_like(slopes, np.inf), where=slopes != 0.)
    distance = np.minimum(walls[:, None], ground)
    owner = np.full(distance.shape, -1, dtype=np.int32)
    side = np.zeros(distance.shape, dtype=bool)
    for i, centre in enumerate(centres):
        delta = centre - sensor[:2]
        projection = direction @ delta
        discriminant = radius ** 2 - ((np.linalg.norm(delta) ** 2) - projection ** 2)
        root = np.sqrt(np.maximum(discriminant, 0.))
        entry = projection - root
        exit_ = projection + root
        # Test the whole intersected line segment, including vertical caps
        # and cylinders which intrude inside the near-return blind zone.
        start = np.maximum(np.maximum(entry[:, None], np.minimum(lower, upper)), 0.)
        end = np.minimum(exit_[:, None], np.maximum(lower, upper))
        hit = (discriminant[:, None] >= 0.) & (start <= end) & (start < distance)
        distance[hit] = start[hit]
        owner[hit] = i
        side[hit] = np.broadcast_to(entry[:, None], hit.shape)[hit] == start[hit]
    ranges = distance * np.hypot(1., slopes)
    accepted = (ranges > coverage.near_m) & (ranges <= coverage.far_m)
    returned_azimuth, elevation = np.where(accepted)
    length = distance[returned_azimuth, elevation]
    offsets = np.column_stack((length[:, None] * direction[returned_azimuth], length * slopes[elevation]))
    actors = owner[accepted]
    body_sides = side[accepted]
    echoes = {}
    for i in np.unique(actors[actors >= 0]):
        hit = actors == i
        _, distinct = np.unique(returned_azimuth[hit & body_sides], return_index=True)
        xy = offsets[hit & body_sides][distinct, :2]
        if len(xy) < 3:
            continue
        # The circle centre is reconstructed from visible side returns.
        shifted = xy - xy[0]
        centre = np.linalg.lstsq(2. * shifted, np.square(shifted).sum(axis=1), rcond=None)[0] + xy[0]
        if np.max(np.abs(np.linalg.norm(xy - centre, axis=1) - radius)) < 1e-5:
            echoes[str(i + 1)] = (centre + sensor[:2], np.flatnonzero(hit))
    nearest_level = np.abs(slopes) == np.min(np.abs(slopes))
    reach = np.where(accepted[:, nearest_level], distance[:, nearest_level], 0.).min(axis=1)
    return offsets @ world_from_lidar[:3, :3], echoes, reach


def minimum_return_range(ranges, start, end):
    """Query inclusive intervals of a sampled first-return range profile."""
    window = end - start + 1
    level = np.floor(np.log2(window)).astype(int)
    result = np.empty(len(start))
    table = ranges
    highest = int(level.max(initial=0))
    for exponent in range(highest + 1):
        size = 1 << exponent
        rows = level == exponent
        result[rows] = np.minimum(table[start[rows]], table[end[rows] - size + 1])
        if exponent < highest:
            table = np.minimum(table[:-size], table[size:])
    return result


class SyntheticFlatEnvironment(FlatMapEnvironment):
    """Project the scan with the production mapper and fixture's circle observations."""

    def project_scan(self, points, pose, stamp, identity, *, association, source, reach):
        if self.stamp != stamp:
            self.scan_reach = reach
            origins = np.broadcast_to(pose[:3, 3], points.shape)
            self.scan_snapshot = self.update(
                points, pose, stamp, identity, frame=ODOM, association=association,
                localization_source=source, sensor_frame='rslidar', ray_origins=origins)
        # A late tracking packet may describe the same acquisition. Keep its
        # measured collision layers and the mapper's history intact.
        return replace(self.scan_snapshot, metadata=dict(self.scan_snapshot.metadata))

    def _update_cells(self, points, origins, lidar, stamp, crop, window, measured, transform, boxes,
                      predicted, moving):
        state, dates, owned, owners, transient_count = super()._update_cells(
            points, origins, lidar, stamp, crop, window, measured, transform, boxes, predicted, moving)
        # Require measured near-level returns past the enclosing cell circle
        # for every bearing it subtends. Missing returns interrupt coverage.
        y, x = np.where(state == LOCAL_FREE)
        radius = crop.resolution / np.sqrt(2.)
        delta = crop.origin + (np.column_stack((x, y)) + .5) * crop.resolution - lidar[:2, 3]
        distance = np.linalg.norm(delta, axis=1)
        bearing = np.arctan2(delta[:, 1], delta[:, 0])
        aperture = np.arcsin(np.minimum(radius / np.maximum(distance, radius), 1.))
        scan_yaw = np.arctan2(lidar[1, 0], lidar[0, 0])
        azimuth = (bearing - scan_yaw + np.pi) % (2. * np.pi) - np.pi
        low = np.radians(BACKGROUND_COVERAGE.azimuth_deg[0])
        step = np.radians(SCAN_AZIMUTH_STEP_DEG)
        first = np.floor((azimuth - aperture - low) / step).astype(int)
        last = np.ceil((azimuth + aperture - low) / step).astype(int)
        eligible = (distance > radius) & (first >= 0) & (last < len(self.scan_reach))
        supported = np.zeros(len(distance), dtype=bool)
        if eligible.any():
            reach = minimum_return_range(self.scan_reach, first[eligible], last[eligible])
            supported[eligible] = reach > distance[eligible] + radius
        state[y[~supported], x[~supported]] = 0
        return state, dates, owned, owners, transient_count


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
    observation_period_s: float = .20
    observation_latency_s: float = .30
    actuation_latency_s: float = .20
    background_period_s: float = .20
    background_latency_s: float = .10
    seed: int | None = None
    policy: str = navigation.DEFAULT_PEDESTRIAN_POLICY
    switch_at_s: float | None = None
    control_phase_s: float = 0.
    decision_s: float = 0.
    write_s: float = 0.
    planning_s: float = .1

    def __post_init__(self):
        periods = self.observation_period_s, self.background_period_s
        if any(not np.isfinite(period) or period < DT or not np.isclose(period / DT, round(period / DT))
               for period in periods):
            raise ValueError('Sensor acquisition periods must be positive multiples of the simulation tick')
        if any(not np.isfinite(delay) or delay < 0 for delay in
               (self.observation_latency_s, self.background_latency_s, self.actuation_latency_s,
                self.control_phase_s, self.decision_s, self.write_s, self.planning_s)):
            raise ValueError('Simulation delays must be finite and nonnegative')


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
    def __init__(self, scenario, geometry, radius, *, scan_pattern=DEFAULT_SCAN_PATTERN):
        self.scenario = scenario
        self.geometry = geometry
        self.radius = radius
        self.scan_pattern = scan_pattern
        self.cells = np.zeros((80, 140), np.int8)
        low = int(np.ceil(scenario.walls[0] / RESOLUTION - 1e-9))
        high = int(np.floor(scenario.walls[1] / RESOLUTION + 1e-9))
        self.cells[:low] = self.cells[high:] = 100
        self.cells[:, :2] = self.cells[:, -2:] = 100
        self.cells.flags.writeable = False
        config = environment_config()
        self.settings = config['scene']
        self.static_asset = self.asset()
        if scan_pattern == 'dense':
            config['max_rays'] = DENSE_SCAN_MAX_RAYS
        self.mapper = SyntheticFlatEnvironment(
            self.static_asset, dict(config, dynamic={**config['dynamic'], 'enabled': False}))
        self.previous = {}
        self.births = Counter()
        self.pending_people, self.pending_scans = deque(), deque()
        self.people, self.scan = deque(), None
        self.delivered = self.binding = None
        self.audit = dict(scan=None, detections=None, measured={}, echo_count=0, matched_echo_count=0,
                          background_actor_ids=[], local_free_cells=0)
        self.first_evidence = {str(i + 1): {} for i in range(len(scenario.actors))}

    def asset(self):
        metadata = dict(shape=list(self.cells.shape), resolution=RESOLUTION, origin_xy=[0., 0.],
                        frame_id=MAP, map_id='map-a', snapshot_id='static-a', stamp_s=0.,
                        geometry_status='OBSERVED')
        free = self.cells == 0
        grid = GridSnapshot(metadata, dict(occupancy=self.cells, ground_z=np.full(self.cells.shape, FLOOR_Z, np.float32),
                                          ground_support=free, last_observed=np.where(free, 0., np.nan)))
        grid = grid.with_immutable_layers()
        return SimpleNamespace(snapshot=grid, manifest=dict(snapshot_id='static-a',
                               layers_sha256=layer_binding(grid)),
                               flat_prior=FlatPrior.prepare(grid))

    def scene(self, time, pose):
        scenario = self.scenario
        step = round(time / DT)
        if step % round(scenario.observation_period_s / DT) == 0:
            packet = self.capture_people(time, self.world_from_lidar(pose))
            self.pending_people.append((time + scenario.observation_latency_s, packet))
        if step % round(scenario.background_period_s / DT) == 0:
            packet = self.capture_scan(time, self.world_from_lidar(pose))
            self.pending_scans.append((time + scenario.background_latency_s, packet))
        while self.pending_people and self.pending_people[0][0] <= time + 1e-9:
            ready, packet = self.pending_people.popleft()
            self.people.append((ready, *packet))
        while self.pending_scans and self.pending_scans[0][0] <= time + 1e-9:
            self.scan = self.pending_scans.popleft()
        if self.scan is None:
            return None
        ready, (meta, returns, points, reach) = self.scan
        echoes = list(returns.values())
        stamp = meta['stamp_s']
        while self.people and stamp - self.people[0][1]['stamp_s'] > self.settings['max_people_age_s'] + 1e-9:
            self.people.popleft()
        supported = next((packet for packet in reversed(self.people) if packet[1]['stamp_s'] <= stamp), None)
        binding = (stamp, None if supported is None else supported[1]['stamp_s'])
        if binding != self.binding:
            people = None if supported is None else supported[1]
            self.delivered = self.assemble(meta, echoes, people, points, reach)
            self.binding = binding
            scan_time = dict(capture_s=round(stamp - CLOCK_OFFSET, 10), available_s=round(ready, 10))
            detect_time = None if supported is None else dict(capture_s=round(binding[1] - CLOCK_OFFSET, 10),
                                                              available_s=round(supported[0], 10))
            for actor in returns:
                self.first_evidence[actor].setdefault('background_scan', dict(scan_time, used_in_scene_s=time))
            if supported is not None:
                for actor in supported[2]:
                    self.first_evidence[actor].setdefault('detection', dict(detect_time, used_in_scene_s=time))
            self.audit = dict(scan=scan_time, detections=detect_time,
                              measured={} if supported is None else supported[2], echo_count=len(echoes),
                              background_actor_ids=sorted(returns),
                              local_free_cells=int(np.count_nonzero(
                                  self.delivered.geometry.layers['navigation_source'] == LOCAL_FREE)),
                              matched_echo_count=len(self.delivered.geometry.metadata.get('person_objects', {})
                                                     .get('objects', ())))
        return self.delivered

    def world_from_lidar(self, pose):
        c, s = np.cos(pose[2]), np.sin(pose[2])
        world_from_base = np.eye(4)
        world_from_base[:2, :2] = [[c, -s], [s, c]]
        world_from_base[:2, 3] = pose[:2]
        return world_from_base @ self.geometry.base_from_lidar

    def capture_people(self, time, world_from_lidar):
        scenario = self.scenario
        stamp = round(CLOCK_OFFSET + time, 10)
        identity = dict(session_id=scenario.name, generation=0, frame_id=ODOM)
        tracks, measured = [], {}
        for i, actor in enumerate(scenario.actors):
            xy = actor.at(time)
            previous = self.previous.get(i)
            if previous and stamp - previous[1] > TRACK_TIMEOUT_S + 1e-9:
                del self.previous[i]
                previous = None
            if actor.visible(time) and DETECTION_COVERAGE.sees(xy, world_from_lidar):
                if previous is None:
                    self.births[i] += 1
                key = str(i + 1) if self.births[i] == 1 else f'{i + 1}.{self.births[i]}'
                contiguous = previous and stamp - previous[1] <= scenario.observation_period_s * 1.01
                velocity = (xy - previous[2]) / (stamp - previous[1]) if contiguous else None
                self.previous[i] = key, stamp, xy, velocity
                measured[str(i + 1)] = key
            if i not in self.previous:
                continue
            key, last, xy, velocity = self.previous[i]
            centre = xy if velocity is None else xy + (stamp - last) * velocity
            tracks.append(dict(track_id=key, box=[*centre, 0., .5, .5, 1.7, 0.], confirmed=velocity is not None,
                               velocity_xyz_mps=None if velocity is None else [*velocity, 0.],
                               last_observed_stamp_s=last,
                               covariance=TRACK_COVARIANCE if scenario.covariance else None))
        return dict(observation_id=f'person:{stamp}', stamp_s=stamp, clock_domain=CLOCK,
                    health='valid', frame_id=ODOM, session_id='synthetic_tracker', generation=0,
                    sequence_id=scenario.name, pose_stamp_s=stamp, world_from_lidar=world_from_lidar.tolist(),
                    input_fingerprint=fingerprint([stamp, tracks]), localization_binding=identity,
                    tracks=tracks, covariance_order=COVARIANCE_ORDER, velocity_semantics='world_motion',
                    detections=[], detection_frame_id='rslidar'), measured

    def capture_scan(self, time, world_from_lidar):
        scenario = self.scenario
        stamp = round(CLOCK_OFFSET + time, 10)
        identity = dict(session_id=scenario.name, generation=0, frame_id=ODOM)
        association = dict(valid=True, status='PRIOR_ASSOCIATED', map_id='map-a', map_frame=MAP, map_revision=0,
                           local_frame=ODOM, local_session_id=scenario.name, local_generation=0,
                           stamp_s=stamp, measurement_stamp_s=stamp, map_from_local=np.eye(4).tolist(),
                           association_session='synthetic_map_association', association_generation=0)
        metadata = dict(identity, shape=list(self.cells.shape), resolution=RESOLUTION, origin_xy=[0., 0.],
                        snapshot_id=f'{scenario.name}:{stamp}', stamp_s=stamp, geometry_status='OBSERVED',
                        world_from_lidar=world_from_lidar.tolist(), sensor_frame='rslidar', association=association,
                        localization_source='synthetic_differential_plant', source='synthetic_known_corridor')
        centres = np.asarray([actor.at(time) for actor in scenario.actors]).reshape(-1, 2)
        bounds = [(.2, scenario.walls[0]), (13.8, scenario.walls[1])]
        points, echoes, reach = scan_returns(BACKGROUND_COVERAGE, world_from_lidar, bounds, centres, self.radius,
                                             SCAN_PATTERNS[self.scan_pattern])
        return metadata, echoes, points, reach

    def assemble(self, meta, echoes, people, points, reach):
        stamp = meta['stamp_s']
        tracks = [] if people is None else [track for track in people['tracks']
                                            if stamp - track['last_observed_stamp_s'] <= SCAN_ASSOCIATION_AGE_S]
        centres = np.asarray([track['box'][:2] for track in tracks]).reshape(-1, 2)
        predictions = centres.copy()
        if tracks:
            velocity = np.asarray([track['velocity_xyz_mps'] or [0., 0., 0.] for track in tracks])[:, :2]
            predictions += (stamp - people['stamp_s']) * velocity
        offsets = np.asarray([xy for xy, _ in echoes]).reshape(-1, 1, 2) - predictions
        matches = np.linalg.norm(offsets, axis=2) <= SCAN_ASSOCIATION_DISTANCE_M
        unique_tracks = matches.sum(axis=0) == 1
        objects = []
        include = np.ones(len(points), dtype=bool)
        for echo, (xy, indices) in enumerate(echoes):
            nearby = np.flatnonzero(matches[echo])
            if len(nearby) == 1 and unique_tracks[nearby[0]]:
                track = nearby[0]
                key = tracks[track]['track_id']
                current_only = not bool(np.allclose(xy, centres[track], rtol=0, atol=1e-8))
                objects.append(dict(identity=['synthetic_tracker', 0, key], xy=xy.tolist(), radius_m=self.radius,
                                    points=len(indices), current_only=current_only))
                include[indices] = False
        grid = self.mapper.project_scan(points[include], np.asarray(meta['world_from_lidar']), stamp,
                                        (meta['session_id'], meta['generation']),
                                        association=meta['association'], source=meta['localization_source'],
                                        reach=reach)
        if people is not None:
            grid.metadata['person_objects'] = dict(method='tracked_person_circles', stamp_s=stamp,
                                                  local_identity=[self.scenario.name, 0, ODOM],
                                                  people_source=people['input_fingerprint'], objects=objects)
        return assemble_scene(grid, clock_domain=CLOCK, settings=self.settings, people=people)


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
        self.calls.append(dict(source_s=job['now'], reason=result['reason'], available_s=self.available,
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


def guidance_action(proposal):
    return dict(reason='waiting_for_person') if proposal.get('yielding_to_person') else None


def truth(scenario, body, start_velocity, end_velocity, time, geometry, radius, duration=DT):
    offsets = np.linspace(0., duration, max(1, int(np.ceil(duration / TRUTH_DT - 1e-9))) + 1)
    poses = advance(body, (start_velocity + end_velocity) / 2., offsets)
    c, s = np.cos(poses[:, 2]), np.sin(poses[:, 2])
    polygon = geometry.footprint
    world_x = poses[:, 0, None] + c[:, None] * polygon[:, 0] - s[:, None] * polygon[:, 1]
    world_y = poses[:, 1, None] + s[:, None] * polygon[:, 0] + c[:, None] * polygon[:, 1]
    wall = np.min([world_y.min(axis=1) - scenario.walls[0], scenario.walls[1] - world_y.max(axis=1),
                   world_x.min(axis=1) - .2, 13.8 - world_x.max(axis=1)], axis=0)
    if not scenario.actors:
        return offsets, poses, wall, np.empty((len(offsets), 0)), np.empty((len(offsets), 0), bool)
    centres = np.stack([actor.at(time + offsets) for actor in scenario.actors], axis=1)
    delta = centres - poses[:, None, :2]
    local = np.stack([c[:, None] * delta[:, :, 0] + s[:, None] * delta[:, :, 1],
                      -s[:, None] * delta[:, :, 0] + c[:, None] * delta[:, :, 1]], axis=-1)
    closest = np.clip(local, polygon.min(axis=0), polygon.max(axis=0))
    person = np.linalg.norm(local - closest, axis=-1) - radius
    direction = np.sign(scenario.goal[0] - scenario.start[0])
    passes = np.min(direction * world_x, axis=1)[:, None] >= direction * centres[:, :, 0] + radius + .1
    return offsets, poses, wall, person, passes


def advance_plant(scenario, actuation, pose, velocity, time, geometry, radius, motion):
    segments = []
    for start, duration, target in actuation.intervals(time, time + DT):
        after = velocity_step(velocity, target, motion, duration)
        offsets, poses, walls, people, passes = truth(scenario, pose, velocity, after, start, geometry, radius, duration)
        velocities = velocity + (offsets / duration)[:, None] * (after - velocity)
        hits = np.flatnonzero((walls <= 0.) | (people <= 0.).any(axis=1))
        indices = slice(bool(segments), int(hits[0]) + 1 if len(hits) else None)
        segments.append(tuple(value[indices] for value in
                              (start - time + offsets, poses, walls, people, passes, velocities)))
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


def run(scenario, planning, motion, geometry, duration, *, scan_pattern=DEFAULT_SCAN_PATTERN):
    scenario = replace(scenario, actors=deepcopy(scenario.actors))
    radius = planning['people']['body_radius_m']
    observations = Observations(scenario, geometry, radius, scan_pattern=scan_pattern)
    asset = observations.static_asset
    request = dict(request_id=scenario.name, task_id=scenario.name, goal_revision=1, mode='mapped',
                   frame_id=MAP, target_reference='base_link', goal=scenario.goal,
                   goal_behavior='stop', map_snapshot_id='static-a')
    owner = ReferenceRuntime(planning, motion, geometry, worker_factory=InProcessWorker)
    control = DwaNavigationControl(planning, motion, geometry, asset=asset, simulation=True)
    # Exercise the execution braking envelope without a chassis publisher.
    control.safety = LocalSafety(geometry, motion, planning['safety_margin_m'],
                                 people_settings=planning['people'], execution=True, asset=asset)
    clock = SimpleNamespace(now=0.)
    owner.worker.clock, owner.worker.delay = clock, scenario.planning_s
    mode = scenario.policy
    owner.set_policy_epoch(control.controller.set_pedestrian_policy(mode))
    pose, velocity = np.asarray(scenario.start), np.array([scenario.initial_speed, 0.])
    actuation = Actuation(velocity, scenario.actuation_latency_s)
    wall_gap, person_gap = np.inf, np.full(len(scenario.actors), np.inf)
    worst_wall = worst_person = None
    pass_times = [None] * len(scenario.actors)
    arrival = collision = person_contact = wall_contact = None
    contact_velocity = None
    stopped_s = max_lateral = 0.
    frames, step_times, dwa_times = [], [], []
    gates, proposals, budgets = (Counter() for _ in range(3))
    counts = Counter()
    observed_ages, people_ages, evaluated_times, write_ages = [], [], [], []
    plant_feedback = {}
    reacting = [actor for actor in scenario.actors if callable(getattr(actor, 'react', None))]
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
            previous_pose = advance(pose, velocity, [elapsed])[0]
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
            control.safety.last_target = actuation.target.copy()
        for step in range(round(duration / DT) + 1):
            elapsed = clock.now = round(step * DT, 10)
            now = round(CLOCK_OFFSET + elapsed, 10)
            for actor in reacting:
                actor.react(elapsed, pose, velocity)
            scene = observations.scene(elapsed, pose)
            feedback = dict(status='valid', source='synthetic_differential_plant', pose=pose.tolist(),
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
            now += scenario.control_phase_s
            switched = (scenario.switch_at_s is not None and elapsed >= scenario.switch_at_s
                        and mode == scenario.policy)
            if switched:
                mode = 'interaction' if mode == 'transit' else 'transit'
                owner.set_policy_epoch(control.controller.set_pedestrian_policy(mode))
            if not owner.update(request, scene, plant_feedback[scene.record['as_of']], asset, now=now):
                raise AssertionError(owner.reason)
            status = owner.tick(now=now, clock_domain=CLOCK)
            proposal = control.controller.command(request, scene, feedback, status['result'], now=now,
                        clock_domain=CLOCK, dt=DT, pending=control.safety.last_target)
            checked = now + scenario.decision_s
            command = control.safety.gate(proposal, request, scene, feedback, now=checked,
                                         clock_domain=CLOCK, dt=DT)
            goal = control.monitor.update(request, scene, feedback, now=checked, clock_domain=CLOCK,
                                          active=command['reason'] in (None, 'planner_unavailable'))
            tick = dict(result=control.controller.result, goal=goal)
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
                         reference=array(np.asarray(reference_path)[:, :2]) if len(reference_path) else [],
                         proposal=array(np.asarray(trajectory)[:, 1:3]) if len(trajectory) else [],
                         reason=control_reason, velocity=array(velocity), command=command['velocity'],
                         command_timing=issued, applied_command=array(actuation.target),
                         applied_command_issue_s=None if actuation.active is None else actuation.active['issued_s'],
                         applied_command_effective_s=None if actuation.active is None else actuation.active['applied_s'],
                         ms=round(proposal['compute_ms'], 3), candidates=candidate_count,
                         observation_age_s=round(age, 4),
                         people_observation_age_s=None if people_age is None else round(people_age, 4),
                         safety_reason=gate_reason,
                         policy=mode, switched=switched, policy_epoch=control.controller.policy_epoch,
                         conflict=proposal.get('pedestrian_conflict'), reference_state=status.get('reason'),
                         controller_near_people=proposal.get('near_people'),
                         safety_near_people=command.get('near_people'),
                         guidance=guidance_action(proposal),
                         timing_ms=proposal.get('timing_ms', {}))
            model = PeopleModel(scene, planning['people'])
            frames.append(dict(t=elapsed, people=display_people(scenario, model, elapsed, radius, observations.audit),
                               observation=observations.audit, result=frame))
            if tick['goal']['task_completed'] and 'stationary_evidence' in feedback:
                arrival = elapsed
                break
            if step == round(duration / DT):
                break
            offsets, poses, walls, people, passes, velocities, hit = advance_plant(
                scenario, actuation, pose, velocity, elapsed, geometry, radius, motion)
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
            lateral = abs(poses[:, 1] - scenario.start[1])
            max_lateral = max(max_lateral, lateral.max())
            pass_times = [first_time(previous, offsets, passes[:, i], elapsed) for i, previous in enumerate(pass_times)]
            if elapsed >= .5 and np.max(abs(velocities[-1])) <= .03:
                stopped_s += offsets[-1]
            pose = poses[-1]
            velocity = velocities[-1]
            if collision is not None:
                break
    return dict(
        scenario=scenario.name, phase=scenario.phase, arrival_s=arrival, pass_s=pass_times[0] if pass_times else None,
        per_actor_pass_s=pass_times, collision_s=collision, body_contact_s=person_contact,
        wall_contact_s=wall_contact, contact_velocity=contact_velocity, max_lateral_m=float(max_lateral),
        forward_progress_m=float(np.sign(scenario.goal[0] - scenario.start[0]) * (pose[0] - scenario.start[0])),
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
        control_budget_overruns=sum(value > 1000 * control.controller.settings['max_compute_s'] for value in dwa_times),
        step_overruns=sum(value > 1000 * DT for value in step_times),
        scan_to_write_s=distribution(write_ages),
        ref_query_ms=distribution([row['compute_ms'] for row in owner.worker.calls]),
        step_wall_ms=distribution(step_times), elapsed_wall_s=round(perf_counter() - began, 3),
        actuation=dict(configured_latency_s=scenario.actuation_latency_s, commands=actuation.issued),
        per_actor_first_evidence=observations.first_evidence,
        reactive_responses_s=[actor.response_s for actor in reacting],
        frames=frames,
    )


