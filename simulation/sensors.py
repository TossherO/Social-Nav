"""Time-stamped synthetic scans and causal pedestrian measurements."""

from collections import Counter, deque
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np

from perception.environment.context import fingerprint, layer_binding
from perception.environment.flat_map import LOCAL_FREE, FlatMapEnvironment, FlatPrior
from perception.environment.layers import GridSnapshot, load_config as environment_config
from perception.environment.person_objects import ownership_record
from perception.environment.scene import assemble_scene

from .scenarios import DT

RESOLUTION = .1
CLOCK_OFFSET = 10.
CLOCK, ODOM, MAP = 'simulation', 'sim_odom', 'map'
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


def wall_intersection(origin, rays, blocks):
    """First ray parameter for any axis-aligned interior wall, including parallel rays."""
    distances = np.full(len(rays), np.inf)
    for block in blocks:
        bounds = np.asarray(block).reshape(2, 2) - origin
        parallel = rays == 0.
        pair = bounds[:, None, :] / np.where(parallel, 1., rays)
        enter = np.where(parallel, -np.inf, pair.min(axis=0)).max(axis=1)
        leave = np.where(parallel, np.inf, pair.max(axis=0)).min(axis=1)
        outside = (parallel & ((bounds[0] > 0.) | (bounds[1] < 0.))).any(axis=1)
        first = np.maximum(enter, 0.)
        distances = np.minimum(distances, np.where(outside | (leave < first), np.inf, first))
    return distances


def scan_returns(coverage, world_from_lidar, bounds, centres, radius, elevation_deg, blocks=()):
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
    if blocks:
        walls = np.minimum(walls, wall_intersection(sensor[:2], direction, blocks))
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


class Observations:
    def __init__(self, scenario, geometry, radius, *, scan_pattern=DEFAULT_SCAN_PATTERN):
        self.scenario = scenario
        self.geometry = geometry
        self.radius = radius
        self.scan_pattern = scan_pattern
        self.cells = np.zeros((80, round(scenario.length / RESOLUTION)), np.int8)
        for block in scenario.blocks:
            x0, y0, x1, y1 = np.rint(np.asarray(block) / RESOLUTION).astype(int)
            if not np.allclose(np.array([x0, y0, x1, y1]) * RESOLUTION, block):
                raise ValueError('Walls must align with the occupancy grid')
            self.cells[y0:y1, x0:x1] = 100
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
        self.noise = np.random.default_rng([scenario.seed, 843])
        self.misses = np.random.default_rng([scenario.seed, 844])
        self.missing = np.zeros(len(scenario.actors), dtype=bool)
        self.delays = None if scenario.timing_seed is None else np.random.default_rng([scenario.timing_seed, 845])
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
        # A late pair may reach the FIFO together with the next pair.
        late = self.delays is not None and self.delays.random() < .01
        delay = DT if late or step in scenario.slow_ticks else 0.
        capture = step not in scenario.dropped_ticks
        if capture and step % round(scenario.observation_period_s / DT) == 0:
            packet = self.capture_people(time, self.world_from_lidar(pose))
            self.pending_people.append((time + scenario.observation_latency_s + delay, packet))
        if capture and step % round(scenario.background_period_s / DT) == 0:
            packet = self.capture_scan(time, self.world_from_lidar(pose))
            self.pending_scans.append((time + scenario.background_latency_s + delay, packet))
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
        positions = [actor.at(time) for actor in scenario.actors]
        errors = self.noise.normal(0., scenario.detection_noise_m, (len(positions), 2))
        # Draw for every actor before visibility tests, including hidden ones.
        # A missing observation has a 40% chance of lasting another scan.
        if scenario.missed_detection_rate:
            self.missing = self.misses.random(len(positions)) < np.where(
                self.missing, .4, scenario.missed_detection_rate)
        for i, xy in enumerate(positions):
            previous = self.previous.get(i)
            if previous and stamp - previous[1] > TRACK_TIMEOUT_S + 1e-9:
                del self.previous[i]
                previous = None
            origin = world_from_lidar[:2, 3]
            occluded = scenario.blocks and wall_intersection(origin, (xy - origin)[None], scenario.blocks)[0] <= 1.
            if not occluded and DETECTION_COVERAGE.sees(xy, world_from_lidar):
                # Approximate occlusion of the centre ray by closer bodies.
                ray = xy - origin
                for j, other in enumerate(positions):
                    if i != j:
                        a = (other - origin) @ ray / (ray @ ray)
                        if 0. < a < 1. and np.linalg.norm(other - origin - a * ray) < self.radius:
                            occluded = True
                            break
            else:
                occluded = True
            if not occluded and not self.missing[i]:
                xy = xy + errors[i]
                if previous is None:
                    self.births[i] += 1
                key = str(i + 1) if self.births[i] == 1 else f'{i + 1}.{self.births[i]}'
                contiguous = previous and stamp - previous[1] <= scenario.observation_period_s * 1.01
                velocity = (xy - previous[2]) / (stamp - previous[1]) if contiguous else None
                if contiguous and previous[3] is not None and scenario.detection_noise_m:
                    velocity = .6 * previous[3] + .4 * velocity
                self.previous[i] = key, stamp, xy, velocity
                measured[str(i + 1)] = key
            if i not in self.previous:
                continue
            key, last, xy, velocity = self.previous[i]
            centre = xy if velocity is None else xy + (stamp - last) * velocity
            tracks.append(dict(track_id=key, box=[*centre, 0., .5, .5, 1.7, 0.], confirmed=velocity is not None,
                               velocity_xyz_mps=None if velocity is None else [*velocity, 0.],
                               last_observed_stamp_s=last,
                               covariance=TRACK_COVARIANCE))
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
                        localization_source='synthetic_differential_plant', source='synthetic_navigation_map')
        centres = np.asarray([actor.at(time) for actor in scenario.actors]).reshape(-1, 2)
        bounds = [(.2, scenario.walls[0]), (scenario.length - .2, scenario.walls[1])]
        points, echoes, reach = scan_returns(BACKGROUND_COVERAGE, world_from_lidar, bounds, centres, self.radius,
                                             SCAN_PATTERNS[self.scan_pattern], scenario.blocks)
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
        # Keep both sensor streams. Unassigned returns enter the ordinary map.
        outage = self.scenario.association_outage_s
        if outage and outage[0] <= round(stamp - CLOCK_OFFSET, 10) < outage[1]:
            matches.fill(False)
        unique_tracks = matches.sum(axis=0) == 1
        owners = np.full(len(points), -1, dtype=np.int32)
        for echo, (_, indices) in enumerate(echoes):
            nearby = np.flatnonzero(matches[echo])
            if len(nearby) == 1 and unique_tracks[nearby[0]]:
                owners[indices] = nearby[0]
        pose = np.asarray(meta['world_from_lidar'])
        grid = self.mapper.project_scan(points[owners < 0], pose, stamp,
                                        (meta['session_id'], meta['generation']),
                                        association=meta['association'], source=meta['localization_source'],
                                        reach=reach)
        if people is not None:
            # Share the online box centre and return envelope. A noisy
            # measurement from this scan is still a current measurement.
            owned = owners >= 0
            world = points[owned] @ pose[:3, :3].T + pose[:3, 3]
            grid.metadata['person_objects'] = ownership_record(
                world, owners[owned], predictions, [t['track_id'] for t in tracks],
                people, stamp, (self.scenario.name, 0), ODOM,
                current_only=[t['last_observed_stamp_s'] < stamp for t in tracks])
        return assemble_scene(grid, clock_domain=CLOCK, settings=self.settings, people=people)
