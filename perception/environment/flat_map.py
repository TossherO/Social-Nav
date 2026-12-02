"""Rolling two-dimensional scan evidence and mapped navigation projection."""

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from numba import njit, types
from scipy.ndimage import binary_propagation, distance_transform_edt, uniform_filter

from perception.detection_tracking.inference.geometry import transform_boxes, validate_boxes, validate_transform
from .context import fingerprint
from .dynamic import people_boxes
from .geometry import shift_array
from .layers import GridSnapshot, load_config
from .navigation import NAVIGATION_DTYPES, association_reason, manual_free_cells
from .obstacle_memory import EXPIRY_LAYER, HIT_TIME_TOLERANCE_S, OBSTACLE_TIMING_DEFAULTS
from .person_objects import ownership_record, point_owners


METHOD = 'flat_static_map'
LOCAL_FREE, CURRENT_HIT, STATIC_FREE, MANUAL_FREE, HARD, RETAINED, PENDING = range(1, 8)
MAX_ASSOCIATION_AGE_S = .5
GROUND_DROP = 8
FLOOR_SUPPORT_RADIUS_M = .55
# Maximum span between the ray observations used to release one obstacle cell.
OBSTACLE_CLEAR_WINDOW_S = .5


def _manual_floor(cells, requested, supported, floor, observed_height, dates, resolution):
    """Use nearby surveyed ground reachable through known free cells."""
    approved = requested & supported
    reference_stamp = np.full(cells.shape,-np.inf)
    samples = supported & ~requested & (cells == 0) & np.isfinite(dates)
    if not samples.any():
        return approved, reference_stamp
    # A connected neighborhood excludes hard walls and unknown strips.
    passable = cells == 0
    radius = int(np.ceil(FLOOR_SUPPORT_RADIUS_M/resolution))
    dy, dx = np.ogrid[-radius:radius+1,-radius:radius+1]
    disk = (dx*dx+dy*dy)*resolution**2 <= FLOOR_SUPPORT_RADIUS_M**2
    y_max, x_max = cells.shape
    for y, x in zip(*np.nonzero(requested & ~supported)):
        y0, y1 = max(0,y-radius), min(y+radius+1,y_max)
        x0, x1 = max(0,x-radius), min(x+radius+1,x_max)
        area = np.s_[y0:y1,x0:x1]
        local_disk = disk[y0-y+radius:y1-y+radius,x0-x+radius:x1-x+radius]
        available = samples[area] & local_disk
        if np.count_nonzero(available) < 3:
            continue
        seed = np.zeros(available.shape,bool)
        seed[y-y0,x-x0] = True
        connected = binary_propagation(seed,mask=passable[area] & local_disk)
        evidence = available & connected
        yy, xx = np.nonzero(evidence)
        if len(xx) < 3 or np.ptp(xx) < 1 or np.ptp(yy) < 1:
            continue
        heights = floor[area][evidence]
        estimate = np.median(heights)
        other_height = observed_height[y,x]
        if (np.ptp(heights) > .12 or
                (np.isfinite(other_height) and abs(other_height-estimate) > .15)):
            continue
        floor[y,x] = estimate
        approved[y,x] = True
        reference_stamp[y,x] = dates[area][evidence].max()
    return approved, reference_stamp


@dataclass(frozen=True)
class FlatPrior:
    occupancy: np.ndarray
    origin: np.ndarray
    resolution: float
    floor: np.ndarray
    trusted: np.ndarray
    measured: np.ndarray
    manual: np.ndarray
    dates: np.ndarray
    manual_support_stamp: np.ndarray

    def __post_init__(self):
        for value in (self.occupancy,self.origin,self.floor,self.trusted,self.measured,self.manual,self.dates,
                      self.manual_support_stamp):
            value.flags.writeable = False

    @classmethod
    def prepare(cls, grid):
        layers = grid.layers
        cells = layers['occupancy']
        resolution = float(grid.metadata['resolution'])
        empty = np.full(cells.shape, np.nan, np.float32)
        z = layers.get('ground_z', empty)
        sample = layers.get('ground_support', False) & np.isfinite(z)
        sample &= ~layers.get('ground_scan_unreliable', np.zeros((), bool))
        estimated = layers.get('ground_estimated', np.zeros((), bool))
        sample &= ~estimated
        measured = layers.get('last_observed', empty).astype(np.float64)
        if not sample.any():
            return cls(cells, np.asarray(grid.metadata['origin_xy']), resolution, empty, sample,
                       sample, sample, measured,np.full(cells.shape,-np.inf))
        # Detect local height outliers while retaining the measured floor.
        window = max(3, 2*round(.20/resolution)+1)
        weights = uniform_filter(sample.astype(np.float32), window, mode='constant')
        sums = uniform_filter(np.where(sample, z, 0).astype(np.float32), window, mode='constant')
        smooth = np.divide(sums, weights, out=empty.copy(), where=weights > .18)
        trusted = sample & np.isfinite(smooth) & (np.abs(z-smooth) <= .12)
        floor = np.where(trusted, z, np.nan).astype(np.float32)
        if trusted.any():
            distance, indices = distance_transform_edt(~trusted, return_indices=True)
            # Nearby unmeasured cells get a classification datum, but only
            # actual local ground/ray evidence may make these cells free.
            use = ~sample & (distance*resolution <= FLOOR_SUPPORT_RADIUS_M)
            floor[use] = z[indices[0][use], indices[1][use]]
        requested = manual_free_cells(grid)
        manual, manual_time = _manual_floor(cells,requested,trusted,floor,
                                          np.where(estimated,np.nan,z),measured,resolution)
        floor[requested & ~manual] = np.nan
        return cls(cells, np.asarray(grid.metadata['origin_xy']), resolution, floor,
                   trusted, trusted & (cells == 0) & np.isfinite(measured), manual, measured, manual_time)


def static_binding(asset):
    return {key: asset.manifest[key] for key in ('snapshot_id', 'layers_sha256')}


class _HitBands:
    """Sparse measured height intervals on the fixed floor lattice."""

    dtype = np.dtype([('key', np.int64), ('height', np.float32, 2), ('crossed_at', np.float64, 2)])

    def __init__(self, width, bins):
        self.width = width
        self.bins = bins
        self.records = np.empty(0, self.dtype)

    def in_window(self, window):
        ys, xs = window
        row_keys = self.width * self.bins
        keys = self.records['key']
        first, end = keys.searchsorted([ys.start * row_keys, ys.stop * row_keys])
        y, x = np.divmod(keys[first:end] // self.bins, self.width)
        inside = np.flatnonzero((x >= xs.start) & (x < xs.stop))
        return first + inside, y[inside] - ys.start, x[inside] - xs.start

    def update(self, remove, keys, heights):
        records = np.delete(self.records, remove) if len(remove) else self.records
        if len(keys):
            merged = np.union1d(records['key'], keys)
            if len(merged) != len(records):
                table = np.empty(len(merged), self.dtype)
                table['key'] = merged
                table['height'] = (np.inf, -np.inf)
                table['crossed_at'] = -np.inf
                table[merged.searchsorted(records['key'])] = records
                records = table
            rows = records['key'].searchsorted(keys)
            np.minimum.at(records['height'][:, 0], rows, heights)
            np.maximum.at(records['height'][:, 1], rows, heights)
            # A return wins over every free ray in this scan for its own band.
            records['crossed_at'][rows] = -np.inf
        self.records = records


@njit(nogil=True, cache=True)
def _ray_columns(endpoints, origins, selected, floor, origin, resolution, lower, upper, bins,
                 offsets, hit_heights, targets):
    """Measure this scan's full-column coverage and crossings of actual hit heights."""
    height, width = floor.shape
    words = (bins + 63) // 64
    coverage = np.zeros((words, height, width), np.uint64)
    crossed = np.zeros(hit_heights.shape, np.bool_)
    for index in selected:
        end = endpoints[index]
        start = origins[0 if len(origins) == 1 else index]
        dx, dy, dz = end-start
        length2 = dx*dx+dy*dy+dz*dz
        if length2 < 1e-8:
            continue
        sx, sy = (start[0]-origin[0])/resolution, (start[1]-origin[1])/resolution
        vx, vy = dx/resolution, dy/resolution
        ix, iy = math.floor(sx), math.floor(sy)
        ex, ey = math.floor(sx+vx), math.floor(sy+vy)
        step_x, step_y = (1 if vx > 0 else -1), (1 if vy > 0 else -1)
        next_x = ((ix+(step_x > 0))-sx)/vx if vx else np.inf
        next_y = ((iy+(step_y > 0))-sy)/vy if vy else np.inf
        stride_x = abs(1/vx) if vx else np.inf
        stride_y = abs(1/vy) if vy else np.inf
        enter = 0.
        while enter < 1. and (ix != ex or iy != ey):
            leave = min(next_x, next_y, 1.)
            if (leave > enter+1e-8 and 0 <= ix < width and 0 <= iy < height and targets[iy, ix]
                    and np.isfinite(floor[iy, ix])):
                za, zb = start[2]+dz*enter, start[2]+dz*leave
                low_z, high_z = min(za, zb), max(za, zb)
                lo, hi = low_z-floor[iy, ix], high_z-floor[iy, ix]
                if lo <= upper and hi >= lower:
                    cell = iy * width + ix
                    for row in range(offsets[cell], offsets[cell+1]):
                        bottom, top = hit_heights[row, 0], hit_heights[row, 1]
                        # Equivalent transformed float32 heights can differ by an ULP.
                        if low_z-1e-6 <= bottom <= high_z+1e-6:
                            crossed[row, 0] = True
                        if low_z-1e-6 <= top <= high_z+1e-6:
                            crossed[row, 1] = True
                    if targets[iy, ix] & 1:
                        first = min(bins-1, max(0, math.floor((lo-lower)/resolution)))
                        last = min(bins-1, math.floor((hi-lower)/resolution))
                        for b in range(first, last+1):
                            coverage[b//64, iy, ix] |= np.uint64(1) << np.uint64(b%64)
            if next_x <= leave:
                ix += step_x
                next_x += stride_x
            if next_y <= leave:
                iy += step_y
                next_y += stride_y
            if not (0 <= ix < width and 0 <= iy < height):
                break
            enter = leave
    return coverage, crossed


@njit(nogil=True, cache=True)
def _project(origin, size, resolution, transform, reference, prior_origin, prior_resolution,
             hard, measured, manual, dates, floor, floor_surveyed, dynamic, dynamic_time):
    """Project a full local collision column using positive-area overlap."""
    state = np.zeros((size, size), np.uint8)
    times = np.full((size, size), np.nan)
    raw = np.full((size, size), -1, np.int8)
    pending = np.zeros((size, size), np.bool_)
    local_floor = np.full((size, size), np.nan, np.float32)
    surveyed = np.zeros((size, size), np.bool_)
    current = np.zeros((size, size), np.bool_)
    conflict = np.zeros((size, size), np.bool_)
    # Ground reference sets the local Z used for the collision column.
    tx, ty = transform[0, 2], transform[1, 2]
    z_scale = transform[2, 2]
    a = transform[:2, :2] - np.outer(transform[:2, 2], transform[2, :2])/z_scale
    offset = transform[:2, 3]+transform[:2, 2]*(reference[0]-transform[2, 3])/z_scale
    generators = np.empty((3, 2))
    generators[0] = a[:, 0]*resolution/2
    generators[1] = a[:, 1]*resolution/2
    generators[2] = transform[:2, 2]*(reference[2]-reference[1]+.24)/2
    extent = np.abs(generators).sum(axis=0)
    axes = np.zeros((3, 2))
    radii = np.zeros(3)
    for i in range(3):
        u, v = generators[i]
        length = math.hypot(u, v)
        if length > 1e-10:
            axes[i, 0], axes[i, 1] = -v/length, u/length
            radii[i] = np.abs(generators @ axes[i]).sum()+prior_resolution*np.abs(axes[i]).sum()/2
    for y in range(size):
        local_y = origin[1]+(y+.5)*resolution
        for x in range(size):
            local_x = origin[0]+(x+.5)*resolution
            px = a[0, 0]*local_x+a[0, 1]*local_y+offset[0]-prior_origin[0]
            py = a[1, 0]*local_x+a[1, 1]*local_y+offset[1]-prior_origin[1]
            center_x, center_y = math.floor(px/prior_resolution), math.floor(py/prior_resolution)
            z = np.nan
            if 0 <= center_y < hard.shape[0] and 0 <= center_x < hard.shape[1]:
                z = floor[center_y, center_x]
                if np.isfinite(z):
                    dz = (z-reference[0])/z_scale
                    px += tx*dz
                    py += ty*dz
                    local_floor[y, x] = (z-local_x*transform[2, 0]-local_y*transform[2, 1]-transform[2, 3])/z_scale
                    surveyed[y, x] = floor_surveyed[center_y, center_x]
            px += tx*(reference[1]+reference[2])/2
            py += ty*(reference[1]+reference[2])/2
            first_x = math.floor((px-extent[0])/prior_resolution+1e-9)
            last_x = math.floor((px+extent[0])/prior_resolution-1e-9)
            first_y = math.floor((py-extent[1])/prior_resolution+1e-9)
            last_y = math.floor((py+extent[1])/prior_resolution-1e-9)
            free, local_free, approved = True, True, False
            hit, updated, seen, waiting = False, False, -np.inf, False
            oldest = np.inf
            for yy in range(first_y, last_y+1):
                for xx in range(first_x, last_x+1):
                    dx, dy = (xx+.5)*prior_resolution-px, (yy+.5)*prior_resolution-py
                    overlap = True
                    for i in range(3):
                        if radii[i] and abs(dx*axes[i, 0]+dy*axes[i, 1]) >= radii[i]-1e-10:
                            overlap = False
                            break
                    if not overlap:
                        continue
                    if not (0 <= yy < hard.shape[0] and 0 <= xx < hard.shape[1]):
                        free = False
                        local_free = False
                        continue
                    hit |= hard[yy, xx]
                    flag = dynamic[yy, xx]
                    if flag == CURRENT_HIT or flag == RETAINED or flag == GROUND_DROP:
                        updated = True
                        current[y, x] |= flag == CURRENT_HIT
                        conflict[y, x] |= flag == GROUND_DROP
                        seen = max(seen, dynamic_time[yy, xx])
                    elif flag == PENDING:
                        waiting = True
                    approved |= manual[yy, xx]
                    free &= (measured[yy, xx] or manual[yy, xx]) and abs(floor[yy, xx]-z) <= .20
                    local_free &= flag == LOCAL_FREE
                    if measured[yy, xx]:
                        oldest = min(oldest, dates[yy, xx])
            if updated:
                raw[y, x] = 100
            elif local_free and not hit:
                raw[y, x] = 0
            pending[y, x] = waiting and not updated
            if hit:
                state[y, x] = HARD
            elif updated:
                state[y, x] = CURRENT_HIT if current[y, x] else RETAINED
                times[y, x] = seen
            elif local_free:
                state[y, x] = LOCAL_FREE
            elif free:
                state[y, x] = MANUAL_FREE if approved else STATIC_FREE
                times[y, x] = oldest if not approved else np.nan
            elif waiting:
                state[y, x] = PENDING
    return state, times, raw, pending, local_floor, surveyed, current, conflict


def _reference(model, sensor, stamp, replay_fixed, band, *, measured_only=False):
    ij = np.floor((sensor[:2]-model.origin)/model.resolution).astype(int)
    radius = round(.8/model.resolution)
    x, y = ij
    height, width = model.floor.shape
    if not (0 <= x < width and 0 <= y < height):
        return None
    area = np.s_[max(0,y-radius):y+radius+1, max(0,x-radius):x+radius+1]
    floor = model.floor[area]
    measured = model.measured[area].copy()
    if not replay_fixed:
        measured &= model.dates[area] <= stamp
    valid = measured
    if not measured_only:
        manual = model.manual[area]
        if not replay_fixed:
            manual = manual & (model.manual_support_stamp[area] <= stamp)
        valid |= manual
    valid &= (sensor[2]-floor >= band[0]) & (sensor[2]-floor <= band[1])
    if valid.any():
        return float(np.median(floor[valid]))
    return None


def _expected_geometry(meta, model, config, replay_fixed, *, measured_only=False):
    transform = np.asarray(meta['association']['map_from_local'])
    lidar = transform @ validate_transform(meta['world_from_lidar'])
    stamp = meta['stamp_s']
    altitude = _reference(model, lidar[:3, 3], stamp, replay_fixed,
                          (config['ground_min_below_sensor_m'], config['ground_max_below_sensor_m']),
                          measured_only=measured_only)
    return transform, lidar, altitude


def has_measured_floor_reference(metadata, asset):
    """Check for a dated surveyed floor in the same area and height band as the map reference."""
    _, _, altitude = _expected_geometry(metadata, asset.flat_prior, _verification_settings(),
                                        replay_fixed=False, measured_only=True)
    return altitude is not None


def _project_window(meta, model, transform, altitude, config, replay_fixed, dynamic, dynamic_time):
    if not _project.signatures:
        warm_projection()
    stamp = meta['stamp_s']
    measured = model.measured if replay_fixed else model.measured & (model.dates <= stamp)
    manual = model.manual if replay_fixed else model.manual & (model.manual_support_stamp <= stamp)
    floor = _available_floor(model,stamp,replay_fixed)
    return _project(np.asarray(meta['origin_xy']), meta['shape'][0], meta['resolution'],
                    transform, (altitude, config['min_obstacle_height_m'], config['max_height_m']),
                    model.origin, model.resolution, model.occupancy == 100, measured, manual,
                    model.dates, floor, model.trusted, dynamic, dynamic_time)


def _available_floor(model,stamp,replay_fixed):
    if replay_fixed:
        return model.floor
    future = model.manual_support_stamp > stamp
    return np.where(future,np.nan,model.floor) if future.any() else model.floor


def _map_window(model, lidar, size, resolution, maximum_height):
    # Enclose the rotated local square and its height-dependent projection.
    radius = size*resolution*.75+maximum_height+.5
    lower = np.maximum(0, np.floor((lidar[:2, 3]-radius-model.origin)/model.resolution).astype(int))
    upper = np.minimum(np.array(model.floor.shape[::-1]),
                       np.ceil((lidar[:2, 3]+radius-model.origin)/model.resolution).astype(int))
    window = np.s_[lower[1]:upper[1], lower[0]:upper[0]]
    crop = FlatPrior(model.occupancy[window], model.origin+lower*model.resolution, model.resolution,
                    model.floor[window], model.trusted[window], model.measured[window],
                    model.manual[window], model.dates[window], model.manual_support_stamp[window])
    return crop, window


def _matched_detections(people, meta, config, clock_domain, observation_id, stamp_ns):
    """Use current measured 3D boxes with a confirmed track in the same scan."""
    identity = meta['session_id'], meta['generation']
    stamp, frame = meta['stamp_s'], meta['frame_id']
    boxes, status = people_boxes(people, stamp, identity, frame, config, clock_domain=clock_domain)
    if status['status'] != 'valid':
        return (), (), (), status
    if (observation_id is None or stamp_ns is None or people.get('observation_id') != observation_id
            or people.get('stamp_ns') != stamp_ns or people['stamp_s'] != stamp
            or not isinstance(people.get('session_id'), str) or type(people.get('generation')) is not int
            or not isinstance(people.get('input_fingerprint'), str)
            or people.get('detection_frame_id') != meta['sensor_frame']
            or people.get('pose_stamp_s') != stamp or people.get('pose_health') != 'valid'
            or (people.get('localization_binding') or {}).get('source') != meta['localization_source']
            or not np.array_equal(people.get('world_from_lidar'), meta['world_from_lidar'])):
        status.update(status='unavailable', reason='scan_detection_binding_mismatch', selected_tracks=0)
        return (), (), (), status
    detections = validate_boxes(people['detections'])
    records = {str(track['track_id']): track for track in people['tracks'] if 'track_id' in track}
    matched, measured, track_ids = [], [], []
    used = set()
    for box, track_id in zip(boxes, status.pop('track_ids')):
        track = records.get(track_id)
        index = None if track is None else track.get('detection_index')
        if (type(index) is not int or not 0 <= index < len(detections) or index in used or track_id in track_ids
                or track['last_observed_stamp_s'] != stamp or detections[index, 7] < config['min_score']):
            continue
        used.add(index)
        matched.append(box)
        measured.append(detections[index])
        track_ids.append(track_id)
    if len(track_ids) > 128:
        status.update(status='unavailable', reason='person_object_budget_exceeded', selected_tracks=0)
        return (), (), (), status
    status.update(selected_tracks=len(track_ids), track_ids=track_ids)
    return matched, measured, track_ids, status


class FlatMapEnvironment:
    """Keep scan evidence on the map lattice and publish a local-frame capsule."""

    def __init__(self, asset, config, *, replay_fixed_map=False):
        self.asset = asset
        self.model = None if asset is None else asset.flat_prior
        self.config = config
        self.obstacle_timing = {key: config.get(key, default) for key, default in OBSTACLE_TIMING_DEFAULTS.items()}
        self.fixed = replay_fixed_map
        self.revision = 0
        self.reset()

    def reset(self):
        self.key = self.last_pose = self.stamp = None
        self.history = None
        self.bands = None
        self.column_misses = {}
        self.previous_view = None

    close = reset

    def warmup(self):
        """Load CPU kernels before the first sensor observation is accepted."""
        _warm_rays()
        warm_projection()

    def _review_long_obstacles(self, coverage, candidates, deadline, stamp, window):
        """Collect source times for the traversed heights of each long-lived column."""
        bins = np.arange(self.bands.bins)
        bits = np.uint64(1) << (bins % 64).astype(np.uint64)
        minimum = stamp-self.config['voxel_ttl_s']
        clear = np.zeros(candidates.shape, bool)
        for y, x in zip(*np.nonzero(candidates & coverage.any(axis=0))):
            key = (y+window[0].start)*self.bands.width + x+window[1].start
            dates = self.column_misses.get(key)
            if dates is None:
                dates = self.column_misses[key] = np.full(len(bins), -np.inf)
            crossed = (coverage[bins//64, y, x] & bits) != 0
            dates[crossed] = stamp
            if ((dates > deadline[y, x]) & (dates >= minimum)).all():
                clear[y, x] = True
                del self.column_misses[key]
        return clear

    def _local_free(self, coverage, grounded, unobstructed, stamp):
        if coverage is None:
            return np.zeros(grounded.shape, bool)
        required = np.full(coverage.shape[0], np.iinfo(np.uint64).max, np.uint64)
        required[-1] >>= np.uint64(-self.bands.bins % 64)
        return (coverage == required[:, None, None]).all(axis=0) & grounded & unobstructed

    def _grounded(self, observed, model):
        return observed

    def _update_cells(self, points, origins, lidar, stamp, crop, window, measured, transform, boxes):
        config, model = self.config, crop
        occupancy, floor = model.occupancy, _available_floor(model,stamp,self.fixed)
        shape = floor.shape
        times = self.history[(slice(None), *window)]
        latest, previous, streak_start, ordinary_hit, locked_until, cutoff, drop_time = times
        timing = self.obstacle_timing
        ttl = config['obstacle_ttl_s']
        short_ttl = min(ttl, config.get('dynamic', {}).get('transient_ttl_s', .2))
        expiry = np.isfinite(locked_until) & (stamp > locked_until)
        cutoff[expiry] = locked_until[expiry]
        locked_until[expiry] = -np.inf
        pending_review = np.isfinite(cutoff)
        long_obstacle = np.isfinite(locked_until) | pending_review
        origin = model.origin
        endpoints = (points @ lidar[:3, :3].T+lidar[:3, 3]).astype(np.float32)
        local = endpoints-lidar[:3, 3]
        candidate = np.einsum('ij,ij->i', local, local) <= config['max_range_m']**2
        endpoints = endpoints[candidate]
        ij = np.floor((endpoints[:, :2]-origin)/model.resolution).astype(np.int32)
        inside = ((ij >= 0) & (ij < np.asarray(shape[::-1]))).all(axis=1)
        keep = np.flatnonzero(inside)
        x, y = ij[keep].T
        relative = endpoints[keep, 2]-floor[y, x]
        lower, upper = config['min_obstacle_height_m'], config['max_height_m']
        ground = np.abs(relative) <= config['ground_tolerance_m']
        counts = np.zeros(shape, np.uint32)
        np.add.at(counts, (y[ground], x[ground]), 1)
        grounded = counts >= 2
        below = relative < -config['ground_tracking'].get('height_tolerance_m', .15)
        counts.fill(0)
        np.add.at(counts, (y[below], x[below]), 1)
        drop_time[grounded & (counts == 0)] = -np.inf
        drop_time[counts >= 2] = stamp
        grounded = self._grounded(grounded, model)
        obstacle = (relative >= lower) & (relative <= upper) & (occupancy[y, x] != 100)
        occluded = np.zeros(shape, bool)
        mask_points = np.empty((0, 3), np.float32)
        owners = np.empty(0, np.int32)
        if len(measured) and obstacle.any():
            rows = np.flatnonzero(obstacle)
            map_points = endpoints[keep[rows]]
            # Edge growth is confined to surveyed free cells away from hard walls.
            def edge_allowed(points, _):
                xy = np.floor((points[:, :2]-origin)/model.resolution).astype(np.int32)
                inside = np.flatnonzero(((xy >= 1) & (xy < np.asarray(shape[::-1])-1)).all(axis=1))
                xx, yy = xy[inside].T
                supported = model.measured[yy, xx]
                if not self.fixed:
                    supported &= model.dates[yy, xx] <= stamp
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        supported &= occupancy[yy+dy, xx+dx] != 100
                allowed = np.zeros(len(points), bool)
                allowed[inside] = supported
                return allowed

            owners = point_owners(map_points, measured, config, lidar[:3, 3], edge_allowed=edge_allowed,
                                  ground_heights=floor[y[rows], x[rows]])
            selected = np.flatnonzero(owners >= 0)
            local_points = (map_points[selected]-transform[:3, 3]) @ transform[:3, :3]
            # A detection may disagree with its filtered track position. Keep
            # only returns that its independent contact circle can cover.
            centres = np.asarray(boxes)[owners[selected], :2]
            valid = np.linalg.norm(local_points[:, :2]-centres, axis=1) <= .98
            selected = selected[valid]
            occluded[y[rows[selected]], x[rows[selected]]] = True
            obstacle[rows[selected]] = False
            mask_points, owners = local_points[valid], owners[selected]
        x, y, relative = x[obstacle], y[obstacle], relative[obstacle]
        hit = np.zeros(shape, bool)
        hit[y, x] = True
        bands = self.bands
        rows, band_y, band_x = bands.in_window(window)
        vote_window = max(timing['obstacle_confirmation_window_s'], timing['long_obstacle_max_gap_s'])
        keep_votes = stamp-latest <= vote_window+HIT_TIME_TOLERANCE_S
        retire = np.isfinite(latest) & ~(long_obstacle | keep_votes |
                                        (stamp <= latest+short_ttl) | (stamp <= ordinary_hit+ttl))
        unobstructed = ~(hit | occluded)
        coverage = None
        if origins is not None and len(endpoints):
            if not _ray_columns.signatures:
                _warm_rays()
            if len(origins) != 1:
                origins = origins[candidate]
            selected = np.linspace(0, len(endpoints)-1, min(len(endpoints),config['max_rays']), dtype=np.int64)
            # Records are ordered by floor cell, and thus by cropped cell too.
            offsets = np.empty(floor.size+1, np.int32)
            offsets[0] = 0
            n = np.bincount(band_y*shape[1]+band_x, minlength=floor.size)
            np.cumsum(n, out=offsets[1:])
            # Ordinary hits use crossings at their measured heights. Long-lived
            # obstacles require newer rays throughout the supported collision column.
            review_long = long_obstacle & (model.trusted | grounded) & unobstructed & ~np.isfinite(drop_time)
            targets = ((grounded & unobstructed) | review_long).astype(np.uint8)
            ordinary_bands = ~long_obstacle[band_y, band_x]
            targets[band_y[ordinary_bands], band_x[ordinary_bands]] |= 2
            coverage, crossed = _ray_columns(endpoints, origins, selected, floor, origin,
                                            model.resolution, lower, upper, bands.bins,
                                            offsets, bands.records['height'][rows], targets)
            deadline = np.where(pending_review, cutoff, latest)
            retire |= self._review_long_obstacles(coverage, review_long, deadline, stamp, window)
            # Keep separate source stamps for both measured edges of each
            # hit band. A pass exclusively above or below an edge cannot clear it.
            band_index, edge = np.nonzero(crossed)
            clear_edge = ~occluded[band_y[band_index], band_x[band_index]]
            bands.records['crossed_at'][rows[band_index[clear_edge]], edge[clear_edge]] = stamp
            pending_band = (bands.records['crossed_at'][rows] < stamp-OBSTACLE_CLEAR_WINDOW_S).any(axis=1)
            clear = np.zeros(shape, bool)
            clear[band_y, band_x] = True
            clear[band_y[pending_band], band_x[pending_band]] = False
            retire |= clear & unobstructed & ~long_obstacle
        times[:-1, retire] = -np.inf
        band = np.clip(np.floor((relative-lower)/model.resolution).astype(np.int64), 0, bands.bins-1)
        cell = (y.astype(np.int64)+window[0].start)*bands.width + x + window[1].start
        hit_keys = cell*bands.bins+band
        bands.update(rows[retire[band_y, band_x]], hit_keys, endpoints[keep[obstacle], 2])
        # After cutoff a return invalidates its own free-height evidence.
        # Other post-cutoff crossings can still contribute to a later review.
        if self.column_misses:
            for key in np.unique(hit_keys[pending_review[y,x]]):
                column, height = divmod(key, bands.bins)
                dates = self.column_misses.get(column)
                if dates is not None:
                    dates[height] = -np.inf
        confirmed = hit & (stamp-previous <= timing['obstacle_confirmation_window_s']+HIT_TIME_TOLERANCE_S)
        ordinary_hit[confirmed] = stamp
        streak_start[hit] = np.where(stamp-latest[hit] <= timing['long_obstacle_max_gap_s']+HIT_TIME_TOLERANCE_S,
                                     streak_start[hit], stamp)
        locked = hit & (np.isfinite(locked_until) |
                        (stamp-streak_start >= timing['long_obstacle_min_span_s']-HIT_TIME_TOLERANCE_S))
        locked_until[locked] = stamp+timing['long_obstacle_hold_s']
        cutoff[locked] = -np.inf
        previous[hit], latest[hit] = latest[hit], stamp
        state = np.zeros(shape, np.uint8)
        full_free = self._local_free(coverage, grounded, unobstructed & ~np.isfinite(drop_time), stamp)
        state[full_free & (occupancy != 100)] = LOCAL_FREE
        state[np.isfinite(cutoff)] = PENDING
        latest_active = np.isfinite(locked_until) | ((stamp <= latest+short_ttl) & (latest > cutoff))
        retained = latest_active | ((stamp <= ordinary_hit+ttl) & (ordinary_hit > cutoff))
        state[retained] = RETAINED
        state[hit] = CURRENT_HIT
        drops = np.isfinite(drop_time)
        state[drops] = GROUND_DROP
        observed_at = np.where(latest_active | hit, latest, ordinary_hit)
        return state, np.maximum(observed_at, drop_time), mask_points, owners

    def _lifecycle(self, meta):
        association = meta['association']
        return (meta['session_id'], meta['generation'], meta['frame_id'],
                *(association.get(k) for k in ('association_session', 'association_generation', 'map_revision')))

    def _prepare(self, meta, points, pose):
        max_age = min(MAX_ASSOCIATION_AGE_S, self.config['association_max_age_s'])
        reason = association_reason(GridSnapshot(meta, {}), self.asset, max_age)
        if reason is None:
            transform, lidar, altitude = _expected_geometry(meta, self.model, self.config, self.fixed)
            if altitude is not None:
                return transform, lidar, altitude, None
            reason = 'flat_floor_unavailable'
        self.reset()
        return None, None, None, reason

    def _view(self, meta, crop, transform, altitude, dynamic, dates):
        source, seen, raw, pending, floor, surveyed, current, conflict = _project_window(
            meta, crop, transform, altitude, self.config, self.fixed, dynamic, dates)
        seen[source == LOCAL_FREE] = meta['stamp_s']
        return source, seen, raw, pending, floor, surveyed, current, conflict

    def _proof(self, meta, altitude):
        return dict(method=METHOD, source_snapshot_id=meta['snapshot_id'], as_of=meta['stamp_s'],
                    association_binding=fingerprint(meta['association']),
                    max_association_age_s=min(MAX_ASSOCIATION_AGE_S, self.config['association_max_age_s']),
                    static_map=static_binding(self.asset), projected_floor_z=altitude,
                    replay_fixed_map=self.fixed)

    def update(self, points, pose, stamp, identity, *, frame, association, scan_duration=None,
               ray_origins=None, localization_source=None, sensor_frame=None,
               people=None, clock_domain=None, observation_id=None, stamp_ns=None):
        if not np.isfinite(stamp):
            raise ValueError('Flat map scan time must be finite')
        pose = validate_transform(pose)
        config = self.config
        size = int(np.ceil(config['window_m']/config['resolution']))
        origin = np.floor((pose[:2, 3]-size*config['resolution']/2)/config['resolution'])*config['resolution']
        self.revision += 1
        meta = dict(entity_type='map', map_type='local_environment_map',
                    snapshot_id='%s:%s:flat:%d' % (*identity,self.revision),
                    stamp_s=float(stamp), frame_id=frame, session_id=identity[0], generation=identity[1],
                    resolution=config['resolution'], origin_xy=origin.tolist(), shape=[size,size],
                    geometry_status='OBSERVED', association=association, world_from_lidar=pose.tolist(),
                    localization_source=localization_source, sensor_frame=sensor_frame, compute_backend='cpu_flat',
                    rays_used=False, ray_origin_model='hits_only', scan_duration_s=scan_duration)
        key = self._lifecycle(meta)
        if key != self.key:
            self.reset()
            self.key = key
        if self.stamp is not None and stamp <= self.stamp:
            raise ValueError('Flat map scan time must advance')
        points = np.asarray(points, np.float32)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError('Expected Nx3 deskewed points')
        finite = np.isfinite(points).all(axis=1)
        points = points[finite]
        explicit_origins = ray_origins is not None
        if explicit_origins:
            ray_origins = np.asarray(ray_origins,np.float32)
            if ray_origins.shape != (len(finite),3) or not np.isfinite(ray_origins).all():
                raise ValueError('Invalid per-point ray origins')
        transform, lidar, altitude, reason = self._prepare(meta, points, pose)
        if reason is not None:
            meta.update(geometry_status='GROUND_UNAVAILABLE', navigation_support_status=reason)
            return GridSnapshot(meta, dict(occupancy=np.full((size,size),-1,np.int8))).with_immutable_layers()
        if self.history is None:
            shape = self.model.floor.shape
            self.history = np.full((7, *shape), -np.inf)
            bins = math.ceil((config['max_height_m']-config['min_obstacle_height_m'])/self.model.resolution)
            self.bands = _HitBands(shape[1], bins)
        if explicit_origins:
            # The input worker interpolates origins in the local odometry
            # frame. Only the endpoints are in the deskewed LiDAR frame.
            ray_origins = (ray_origins[finite]@transform[:3,:3].T+transform[:3,3]).astype(np.float32)
        elif self.stamp is not None and scan_duration is not None:
            dt = stamp-self.stamp
            if 0 < scan_duration <= dt*1.25 and dt <= .5:
                translation = np.linalg.norm(pose[:3, 3]-self.last_pose[:3, 3])*scan_duration/dt
                if translation <= config['max_scan_translation_m']:
                    ray_origins = lidar[:3,3][None].astype(np.float32)
        self.stamp, self.last_pose = stamp, pose
        # Projection needs only the overlapping square of the immutable prior.
        crop, window = _map_window(self.model,lidar,size,config['resolution'],config['max_height_m'])
        boxes, detections, track_ids = (), (), ()
        person_status = dict(status='disabled')
        person_config = config.get('dynamic', {})
        if person_config.get('enabled'):
            boxes, detections, track_ids, person_status = _matched_detections(
                people, meta, person_config, clock_domain, observation_id, stamp_ns)
        measured = transform_boxes(detections, lidar) if len(detections) else ()
        dynamic, dates, owned_points, owners = self._update_cells(
            points, ray_origins, lidar, stamp, crop, window, measured, transform, boxes)
        meta['dynamic_filter'] = dict(person_status, masked_points=len(owned_points))
        if len(owned_points):
            meta['person_objects'] = ownership_record(owned_points, owners, boxes, track_ids, people, stamp, identity, frame)
        source, seen, raw, pending, floor, surveyed, current, conflict = self._view(
            meta, crop, transform, altitude, dynamic, dates)
        navigation = np.full(source.shape,-1,np.int8)
        navigation[(source == LOCAL_FREE) | (source == STATIC_FREE) | (source == MANUAL_FREE)] = 0
        navigation[(source == CURRENT_HIT) | (source == HARD) | (source == RETAINED)] = 100
        if self.previous_view is None:
            changes = dict(cells=navigation.size, local_bounds_xyxy=[0,0,size,size])
        else:
            old_origin, old = self.previous_view
            dx, dy = np.rint((old_origin-origin)/config['resolution']).astype(int)
            y, x = np.nonzero(navigation != shift_array(old,dx,dy,-128))
            bounds = None if not len(x) else [int(x.min()),int(y.min()),int(x.max())+1,int(y.max())+1]
            changes = dict(cells=len(x),local_bounds_xyxy=bounds)
        self.previous_view = origin, navigation
        meta.update(navigation_fusion=self._proof(meta, altitude), navigation_support_status='active',
                    navigation_changes=changes,
                    rays_used=ray_origins is not None,
                    ray_origin_model=('pose_interpolated_origins' if explicit_origins else
                                      'hits_only' if ray_origins is None else 'bounded_scan_end_approximation'))
        support = surveyed | (raw == 0)
        return GridSnapshot(meta, dict(occupancy=raw, navigation_occupancy=navigation,
            navigation_source=source, navigation_source_stamp=seen, ground_z=floor, ground_support=support,
            observed=raw != -1, last_observed=np.where(navigation != -1,seen,-np.inf),
            coverage=(raw == 0).astype(np.float32), ground_conflict=conflict,
            current_obstacle_hits=current, **{EXPIRY_LAYER: pending})).with_immutable_layers()


def verify(scene, *, now=None, asset=None, check_asset=False):
    record = scene.record
    return verify_mapped_grid(scene.geometry, stamp=record['as_of'], association=record['prior'],
                              clock_domain=record['clock_domain'], now=now, asset=asset, check_asset=check_asset)


def verify_mapped_grid(raw, *, stamp, association, clock_domain, now=None, asset=None, check_asset=False):
    """Independently check map identity, source time and projected static constraints."""
    meta, layers = raw.metadata, raw.layers
    proof = meta['navigation_fusion']
    assoc = association
    age = proof['max_association_age_s']
    measured = assoc.get('measurement_stamp_s')
    replay_fixed = proof['replay_fixed_map']
    if (proof.get('method') != METHOD or type(replay_fixed) is not bool
            or (replay_fixed and clock_domain != 'runtime_bag')
            or type(age) not in (int,float) or not 0 < age <= MAX_ASSOCIATION_AGE_S
            or proof['source_snapshot_id'] != meta['snapshot_id'] or proof['as_of'] != stamp
            or stamp != meta['stamp_s'] or proof['association_binding'] != fingerprint(assoc)
            or proof['association_binding'] != fingerprint(meta['association'])
            or not assoc.get('valid') or assoc.get('status') != 'PRIOR_ASSOCIATED'
            or measured is None or not np.isfinite(measured) or measured > stamp
            or not 0 <= (stamp if now is None else now)-measured <= age):
        raise ValueError('navigation_prior_future_or_stale')
    cells = layers['occupancy']
    size = cells.shape[0]
    if (cells.dtype != np.int8 or cells.shape != (size,size) or not 0 < size <= 600
            or tuple(meta['shape']) != cells.shape or np.shape(meta['origin_xy']) != (2,)
            or not np.isfinite(meta['origin_xy']).all() or not 0 < meta['resolution'] <= 1.
            or any(layers[k].dtype != dtype or layers[k].shape != cells.shape
                   for k,dtype in NAVIGATION_DTYPES.items())
            or any(layers[k].dtype != bool or layers[k].shape != cells.shape
                   for k in (EXPIRY_LAYER,'ground_conflict','current_obstacle_hits'))):
        raise ValueError('Invalid flat navigation geometry')
    nav, source, times = (layers[k] for k in NAVIGATION_DTYPES)
    local_free = source == LOCAL_FREE
    current = source == CURRENT_HIT
    static_free = source == STATIC_FREE
    manual = source == MANUAL_FREE
    hard = source == HARD
    retained = source == RETAINED
    static = static_free | manual
    free = local_free | static
    occupied = current | hard | retained
    dated = local_free | current | static_free | retained
    pending = layers[EXPIRY_LAYER]
    if (np.any(source > PENDING) or np.any((cells != -1) & (cells != 0) & (cells != 100))
            or not np.array_equal(nav, np.where(occupied,100,np.where(free,0,-1)))
            or not np.array_equal(np.isfinite(times), dated)
            or np.any((cells == 100) & ~occupied)
            or np.any(local_free & ((cells != 0) | (times != stamp)))
            or np.any(current & ((times != stamp) | ~layers['current_obstacle_hits']))
            or np.any(layers['current_obstacle_hits'] & ~occupied)
            or np.any(layers['ground_conflict'] & ~occupied)
            or np.any(retained & (cells != 100))
            or not np.array_equal(source == PENDING, pending & ~hard & ~static)
            or np.any(pending & (cells != -1))
            or np.any((times > stamp) & ~(static_free & replay_fixed))):
        raise ValueError('Flat navigation source policy mismatch')
    if check_asset:
        if (association_reason(raw, asset, age, now=now) or proof['static_map'] != static_binding(asset)):
            raise ValueError('Flat navigation map binding mismatch')
        resolution = meta['resolution']
        sensor = validate_transform(meta['world_from_lidar'])[:2, 3]
        expected_origin = np.floor((sensor-size*resolution/2)/resolution)*resolution
        if not np.array_equal(meta['origin_xy'], expected_origin):
            raise ValueError('Flat navigation grid origin mismatch')
        config = _verification_settings()
        model = asset.flat_prior
        transform, lidar, altitude = _expected_geometry(meta, model, config, replay_fixed)
        if altitude is None or altitude != proof['projected_floor_z']:
            raise ValueError('Flat navigation floor mismatch')
        crop, _ = _map_window(model,lidar,size,meta['resolution'],config['max_height_m'])
        empty = np.zeros(crop.floor.shape,np.uint8)
        expected, dates, _, _, floor, surveyed, *_ = _project_window(
            meta,crop,transform,altitude,config,replay_fixed,empty,np.zeros(crop.floor.shape))
        if (not np.array_equal(hard, expected == HARD)
                or np.any((cells == 0) & (expected == HARD))
                or not np.array_equal(source[static], expected[static])
                or not np.array_equal(times[static], dates[static], equal_nan=True)):
            raise ValueError('Flat navigation static projection mismatch')
        if (('ground_z' in layers and not np.array_equal(layers['ground_z'], floor, equal_nan=True))
                or ('ground_support' in layers and not np.array_equal(layers['ground_support'], surveyed | (cells == 0)))):
            raise ValueError('Flat navigation ground projection mismatch')
    return GridSnapshot(dict(meta,navigation_view='flat_scan_and_static_map',
                        snapshot_id=meta['snapshot_id']+':navigation'),dict(occupancy=nav))


@lru_cache(maxsize=1)
def _verification_settings():
    return load_config()


def _readonly(dtype, dimensions):
    return types.Array(dtype, dimensions, 'A', readonly=True)


def _warm_rays():
    if _ray_columns.signatures:
        return
    f32, f64, i64 = types.float32, types.float64, types.int64
    _ray_columns.compile((_readonly(f32,2),_readonly(f32,2),_readonly(i64,1),_readonly(f32,2),
                          _readonly(f64,1),f64,f64,f64,i64,_readonly(types.int32,1),_readonly(f32,2),
                          _readonly(types.uint8,2)))
    _ray_columns.disable_compile()


def warm_projection():
    """Load the projection kernel before receiving scenes on a new process."""
    if _project.signatures:
        return
    f32, f64, i64 = types.float32, types.float64, types.int64
    mask = _readonly(types.bool_,2)
    _project.compile((_readonly(f64,1),i64,f64,_readonly(f64,2),types.UniTuple(f64,3),
                      _readonly(f64,1),f64,mask,mask,mask,_readonly(f64,2),_readonly(f32,2),
                      mask,_readonly(types.uint8,2),_readonly(f64,2)))
    _project.disable_compile()
