"""Rolling two-dimensional scan evidence and mapped navigation projection."""

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from numba import njit, types

from perception.detection_tracking.inference.geometry import transform_boxes, validate_boxes, validate_transform
from .context import fingerprint
from .dynamic import people_boxes
from .geometry import shift_array
from .ground_adjustment import adjust_heights
from .layers import MAP_EVIDENCE_LAYER, MAP_EVIDENCE_WINDOW, GridSnapshot, load_config, map_evidence_window
from .navigation import NAVIGATION_DTYPES, STATIC_GROUND_TOLERANCE_M, association_reason, collision_view, manual_free_cells
from .obstacle_memory import EXPIRY_LAYER, HIT_TIME_TOLERANCE_S, OBSTACLE_TIMING_DEFAULTS
from .person_objects import extract_current_owners, ownership_record


METHOD = 'flat_static_map'
LOCAL_FREE, CURRENT_HIT, STATIC_FREE, MANUAL_FREE, HARD, RETAINED, PENDING = range(1, 8)
MAX_ASSOCIATION_AGE_S = .6
GROUND_DROP = 8
PARKING_UNKNOWN, PARKING_FREE = 9, 10
REMEMBERED_FREE = 11
CLEARANCE_RADIUS_M = .10
# Extra vertical half-extent of the projected collision column, in metres.
COLLISION_COLUMN_PAD_M = .12
# Maximum span between the ray observations used to release one obstacle cell.
OBSTACLE_CLEAR_WINDOW_S = .5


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
    manual_available_from: np.ndarray

    def __post_init__(self):
        for value in (self.occupancy,self.origin,self.floor,self.trusted,self.measured,self.manual,self.dates,
                      self.manual_available_from):
            value.flags.writeable = False

    @classmethod
    def prepare(cls, grid):
        layers = grid.layers
        cells = layers['occupancy']
        resolution = float(grid.metadata['resolution'])
        floor = (np.asarray(layers['ground_z'], dtype=np.float32).view() if 'ground_z' in layers
                 else np.full(cells.shape, np.nan, np.float32))
        dates = (np.asarray(layers['last_observed'], dtype=np.float64).view() if 'last_observed' in layers
                 else np.full(cells.shape, np.nan))
        trusted = layers.get('ground_support', False) & np.isfinite(floor)
        for flag in ('ground_scan_unreliable', 'ground_estimated'):
            if flag in layers:
                trusted &= ~layers[flag]
        manual = manual_free_cells(grid) & np.isfinite(floor)
        # A declared prior has no sensor observation time. Keep its map's
        # source time as a lower bound for causal use of the declaration.
        map_stamp = grid.metadata.get('stamp_s')
        manual_time = np.full(cells.shape, -np.inf)
        manual_time[manual] = np.fmax(dates[manual], map_stamp if map_stamp is not None else -np.inf)
        return cls(cells, np.asarray(grid.metadata['origin_xy']), resolution, floor, trusted,
                   trusted & (cells == 0) & np.isfinite(dates), manual, dates, manual_time)


def static_binding(asset):
    return {key: asset.manifest[key] for key in ('snapshot_id', 'layers_sha256')}


def parking_cleared(evidence):
    return (evidence == PARKING_UNKNOWN) | (evidence == PARKING_FREE)


def confirmed_local_free(evidence):
    return (evidence == LOCAL_FREE) | (evidence == REMEMBERED_FREE) | (evidence == PARKING_FREE)


def obstacle_intervals(layers, cells, config):
    """Absolute survey heights for the ray kernel, invalid rows use full-column review."""
    low, high = (layers[name][cells] for name in ('obstacle_min_z', 'obstacle_max_z'))
    floor = layers['ground_z'][cells]
    valid = ((low >= config['min_obstacle_height_m']) & (high <= config['max_height_m'])
             & (low <= high) & np.isfinite(floor))
    heights = np.column_stack((floor + low, floor + high)).astype(np.float32)
    heights[~valid] = np.nan
    return heights


def _navigation_changes(navigation, previous, dx, dy):
    aligned = shift_array(previous, dx, dy, -128) if dx or dy else previous
    changed = navigation != aligned
    count = int(np.count_nonzero(changed))
    bounds = None
    if count:
        x = np.flatnonzero(changed.any(axis=0))
        y = np.flatnonzero(changed.any(axis=1))
        bounds = [int(x[0]), int(y[0]), int(x[-1])+1, int(y[-1])+1]
    return dict(cells=count, local_bounds_xyxy=bounds)


class _HitBands:
    """Sparse measured height intervals on the fixed floor lattice."""

    dtype = np.dtype([('key', np.int64), ('height', np.float32, 2), ('crossed_at', np.float64, 4)])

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
def _review_obstacles(times, stamp, vote_window, ttl, short_ttl):
    """Expire locks before ray checks, retaining the cutoff until a column clears."""
    latest, _, _, ordinary, locked, cutoff, _, _, _ = times
    pending = np.empty(latest.shape, np.bool_)
    persistent = np.empty_like(pending)
    retire = np.empty_like(pending)
    for y in range(latest.shape[0]):
        for x in range(latest.shape[1]):
            i = (y, x)
            if np.isfinite(locked[i]) and stamp > locked[i]:
                cutoff[i] = locked[i]
                locked[i] = -np.inf
            pending[i] = np.isfinite(cutoff[i])
            persistent[i] = pending[i] or np.isfinite(locked[i])
            retire[i] = (np.isfinite(latest[i]) and not persistent[i] and
                         stamp-latest[i] > vote_window+HIT_TIME_TOLERANCE_S and
                         stamp > latest[i]+short_ttl and stamp > ordinary[i]+ttl)
    return pending, persistent, retire


@njit(nogil=True, cache=True)
def _update_obstacle_memory(times, hit, transient, retire, long_hits, free, occupancy,
                            stamp, ttl, short_ttl, confirmation, gap, span, hold):
    """Apply one scan in a single pass over the strided history window."""
    latest, previous, streak, ordinary, locked, cutoff, drops, transient_at, free_at = times
    state = np.empty(hit.shape, np.uint8)
    observed = np.empty(hit.shape, np.float64)
    for y in range(hit.shape[0]):
        for x in range(hit.shape[1]):
            i = (y, x)
            if retire[i]:
                for k in range(6):
                    times[k, y, x] = -np.inf
            if hit[i]:
                if stamp-previous[i] <= confirmation+HIT_TIME_TOLERANCE_S:
                    ordinary[i] = stamp
                if long_hits[i]:
                    if stamp-latest[i] > gap+HIT_TIME_TOLERANCE_S:
                        streak[i] = stamp
                    if np.isfinite(locked[i]) or stamp-streak[i] >= span-HIT_TIME_TOLERANCE_S:
                        locked[i] = stamp+hold
                        cutoff[i] = -np.inf
                previous[i] = latest[i]
                latest[i] = stamp
            elif transient[i]:
                transient_at[i] = stamp

            recent = np.isfinite(locked[i]) or (stamp <= latest[i]+short_ttl and latest[i] > cutoff[i])
            fleeting = stamp <= transient_at[i]+short_ttl+HIT_TIME_TOLERANCE_S
            seen = latest[i] if recent or hit[i] else ordinary[i]
            if fleeting:
                seen = max(seen, transient_at[i])
            if np.isfinite(drops[i]):
                value = GROUND_DROP
            elif hit[i] or transient[i]:
                value = CURRENT_HIT
            elif recent or fleeting or (stamp <= ordinary[i]+ttl and ordinary[i] > cutoff[i]):
                value = RETAINED
            elif np.isfinite(cutoff[i]):
                value = PENDING
            elif free[i] and occupancy[i] != 100:
                value = LOCAL_FREE
                seen = stamp
                if occupancy[i] == -1:
                    free_at[i] = stamp
            else:
                value = 0
            if hit[i] or value == GROUND_DROP:
                free_at[i] = -np.inf
            state[i], observed[i] = value, seen
    return state, observed


@njit(inline='always')
def _probe_interval(crossed, row, low_z, high_z, bottom, top):
    """Probe up to three heights without accepting a pass above or below a thin surface."""
    radius = CLEARANCE_RADIUS_M
    mid = (bottom + top) * .5
    if top-bottom <= 2*radius:
        if low_z <= top+1e-6 and high_z >= bottom-1e-6:
            crossed[row, 0] = True
            crossed[row, 1] = True
            crossed[row, 2] = True
    else:
        edge = min(2*radius, (top-bottom)/3)
        crossed[row, 0] |= low_z <= bottom+edge and high_z >= bottom-1e-6
        crossed[row, 1] |= high_z >= top-edge and low_z <= top+1e-6
        crossed[row, 2] |= low_z <= mid+edge*.5 and high_z >= mid-edge*.5


@njit(nogil=True, cache=True)
def _ray_columns(endpoints, origins, selected, floor, origin, resolution, lower, upper, layers,
                 offsets, hit_heights, parking_index, parking_heights, targets):
    """Measure column coverage and probe old obstacles during the same ray traversal."""
    height, width = floor.shape
    coverage = np.zeros((height, width), np.uint64)
    layer_scale = layers/(upper-lower)
    crossed = np.zeros((len(hit_heights), 3), np.bool_)
    parking_crossed = np.zeros((len(parking_heights), 3), np.bool_)
    for index in selected:
        end = endpoints[index]
        start = origins[0 if len(origins) == 1 else index]
        dx, dy, dz = end[0]-start[0], end[1]-start[1], end[2]-start[2]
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
                        if targets[iy, ix] & 8:
                            _probe_interval(crossed, row, low_z, high_z, bottom, top)
                        else:
                            crossed[row, 0] |= low_z-1e-6 <= bottom <= high_z+1e-6
                            crossed[row, 1] |= low_z-1e-6 <= top <= high_z+1e-6
                    if targets[iy, ix] & 4:
                        row = parking_index[iy, ix]
                        _probe_interval(parking_crossed, row, low_z, high_z,
                                        parking_heights[row, 0], parking_heights[row, 1])
                    if targets[iy, ix] & 1:
                        first = min(layers-1, max(0, math.floor((lo-lower)*layer_scale)))
                        last = min(layers-1, math.floor((hi-lower)*layer_scale))
                        for b in range(first, last+1):
                            coverage[iy, ix] |= np.uint64(1) << np.uint64(b)
            if next_x <= leave:
                ix += step_x
                next_x += stride_x
            if next_y <= leave:
                iy += step_y
                next_y += stride_y
            if not (0 <= ix < width and 0 <= iy < height):
                break
            enter = leave
    return coverage, crossed, parking_crossed


@njit(cache=True)
def _floor_projection(transform, altitude):
    """Project local XY onto the horizontal plane at a given map altitude."""
    up = transform[:2, 2]
    scale = transform[2, 2]
    linear = transform[:2, :2] - np.outer(up, transform[2, :2])/scale
    offset = transform[:2, 3] + up*((altitude-transform[2, 3])/scale)
    return linear, offset


def collision_up_xy(meta, transform):
    """The mounted LiDAR and vehicle share a vertical axis, unlike the odometry frame."""
    # Frozen scenes must reproduce the original column during verification.
    if 'navigation_fusion' in meta and 'column_axis' not in meta['navigation_fusion']:
        return transform[:2, 2]
    pose = np.asarray(meta['world_from_lidar'])
    return transform[:2, :3] @ pose[:3, 2]


@njit(nogil=True, cache=True)
def _project(origin, size, resolution, transform, reference, prior_origin, prior_resolution,
             hard, measured, manual, dates, floor, floor_surveyed, dynamic, dynamic_time, combine_free_support):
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
    a, offset = _floor_projection(transform, reference[0])
    generators = np.empty((3, 2))
    generators[0] = a[:, 0]*resolution/2
    generators[1] = a[:, 1]*resolution/2
    up = np.array([reference[3], reference[4]])
    generators[2] = up*(reference[2]-reference[1]+2*COLLISION_COLUMN_PAD_M)/2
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
            px += up[0]*(reference[1]+reference[2])/2
            py += up[1]*(reference[1]+reference[2])/2
            first_x = math.floor((px-extent[0])/prior_resolution+1e-9)
            last_x = math.floor((px+extent[0])/prior_resolution-1e-9)
            first_y = math.floor((py-extent[1])/prior_resolution+1e-9)
            last_y = math.floor((py+extent[1])/prior_resolution-1e-9)
            free, local_free, approved = True, True, False
            hit, updated, seen, waiting = False, False, -np.inf, False
            oldest = oldest_local = np.inf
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
                    static_free = ((measured[yy, xx] or manual[yy, xx])
                                   and abs(floor[yy, xx]-z) <= STATIC_GROUND_TOLERANCE_M)
                    live_free = flag == LOCAL_FREE or flag == PARKING_FREE or flag == REMEMBERED_FREE
                    free &= static_free or (combine_free_support and live_free)
                    local_free &= live_free
                    if live_free:
                        oldest_local = min(oldest_local, dynamic_time[yy, xx])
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
            elif waiting:
                state[y, x] = PENDING
            elif local_free:
                state[y, x] = LOCAL_FREE
                times[y, x] = oldest_local
            elif free:
                state[y, x] = MANUAL_FREE if approved else STATIC_FREE
                times[y, x] = oldest if not approved else np.nan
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
            manual = manual & (model.manual_available_from[area] <= stamp)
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


def _project_window(meta, model, transform, altitude, config, replay_fixed, dynamic, dynamic_time,
                    *, combine_free_support=True):
    if not _project.signatures:
        warm_projection()
    stamp = meta['stamp_s']
    measured = model.measured if replay_fixed else model.measured & (model.dates <= stamp)
    manual = model.manual if replay_fixed else model.manual & (model.manual_available_from <= stamp)
    floor = _available_floor(model,stamp,replay_fixed)
    hard = model.occupancy == 100
    if meta.get('parking_binding'):
        hard &= ~parking_cleared(dynamic)
    return _project(np.asarray(meta['origin_xy']), meta['shape'][0], meta['resolution'],
                    transform, (altitude, config['min_obstacle_height_m'], config['max_height_m'],
                                *collision_up_xy(meta, transform)),
                    model.origin, model.resolution, hard, measured, manual,
                    model.dates, floor, model.trusted, dynamic, dynamic_time, combine_free_support)


def _available_floor(model,stamp,replay_fixed):
    if replay_fixed:
        return model.floor
    future = model.manual_available_from > stamp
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
                    model.manual[window], model.dates[window], model.manual_available_from[window])
    return crop, window


def _source_map_window(asset, window):
    """Convert a window in the prepared prior to full static raster indices."""
    ys, xs = window
    offset_x, offset_y, _, _ = getattr(asset, 'navigation_window', (0, 0, 0, 0))
    return (int(xs.start+offset_x), int(ys.start+offset_y),
            int(xs.stop+offset_x), int(ys.stop+offset_y))


def _matched_detections(people, meta, config, clock_domain, observation_id, stamp_ns):
    """Bind actual boxes and short-lived track predictions to this scan."""
    identity = meta['session_id'], meta['generation']
    stamp, frame = meta['stamp_s'], meta['frame_id']
    boxes, status = people_boxes(people, stamp, identity, frame, config, clock_domain=clock_domain,
                                 allow_recent_predictions=True)
    if status['status'] != 'valid':
        return (), (), (), (), (), status
    if (observation_id is None or stamp_ns is None or people.get('observation_id') != observation_id
            or people.get('stamp_ns') != stamp_ns or people['stamp_s'] != stamp
            or not isinstance(people.get('session_id'), str) or type(people.get('generation')) is not int
            or not isinstance(people.get('input_fingerprint'), str)
            or people.get('detection_frame_id') != meta['sensor_frame']
            or people.get('pose_stamp_s') != stamp or people.get('pose_health') != 'valid'
            or (people.get('localization_binding') or {}).get('source') != meta['localization_source']
            or not np.array_equal(people.get('world_from_lidar'), meta['world_from_lidar'])):
        status.update(status='unavailable', reason='scan_detection_binding_mismatch', selected_tracks=0)
        return (), (), (), (), (), status
    detections = validate_boxes(people['detections'])
    records = {str(track['track_id']): track for track in people['tracks'] if 'track_id' in track}
    matched, source_boxes, track_ids, predicted, moving = [], [], [], [], []
    used = set()
    for box, track_id, recent in zip(boxes, status.pop('track_ids'), status.pop('predicted_boxes')):
        track = records.get(track_id)
        if track is None or track_id in track_ids:
            continue
        index = track.get('detection_index')
        if not recent:
            if (type(index) is not int or not 0 <= index < len(detections) or index in used
                    or track['last_observed_stamp_s'] != stamp or detections[index, 7] < config['min_score']):
                continue
            used.add(index)
        velocity = np.asarray(track.get('velocity_xyz_mps'), dtype=float)
        moving.append(people.get('velocity_semantics') == 'world_motion' and track['hits'] >= 3
                      and velocity.shape == (3,) and np.isfinite(velocity).all()
                      and np.linalg.norm(velocity[:2]) >= .2)
        matched.append(box)
        source_boxes.append(box if recent else detections[index])
        track_ids.append(track_id)
        predicted.append(recent)
    if len(track_ids) > 128:
        status.update(status='unavailable', reason='person_object_budget_exceeded', selected_tracks=0)
        return (), (), (), (), (), status
    status.update(selected_tracks=len(track_ids), track_ids=track_ids)
    return matched, source_boxes, track_ids, np.asarray(predicted, bool), np.asarray(moving, bool), status


class FlatMapEnvironment:
    """Keep scan evidence on the map lattice and publish a local-frame capsule."""

    def __init__(self, asset, config, *, replay_fixed_map=False, canteen_route=False):
        self.asset = asset
        self.model = None if asset is None else asset.flat_prior
        self.config = config
        self.ray_height_layers = config['ray_height_layers']
        self.obstacle_timing = {key: config.get(key, default) for key, default in OBSTACLE_TIMING_DEFAULTS.items()}
        self.fixed = replay_fixed_map
        self.revision = 0
        parking = getattr(asset, 'parking_mask', None)
        self.parking_revoked = np.zeros_like(parking) if parking is not None and parking.any() else None
        self.parking_cells = np.nonzero(parking) if self.parking_revoked is not None else None
        self.parking_confirmed_at = (np.full(len(self.parking_cells[0]), -np.inf)
                                     if self.parking_cells is not None else None)
        self.parking_probe_heights = None
        if self.parking_cells is not None:
            layers = getattr(asset, 'navigation_snapshot', asset.snapshot).layers
            if 'obstacle_min_z' in layers and 'obstacle_max_z' in layers:
                self.parking_probe_heights = obstacle_intervals(layers, parking, config)
        self.parking_last_stamp = None
        self.no_long_obstacle = getattr(asset, 'no_long_obstacle_mask', None)
        self.ground_labels = getattr(asset, 'ground_adjustment_labels', None)
        self.platform_label = getattr(asset, 'platform_label', None) if canteen_route else None
        self.reset()

    def reset(self):
        self.key = self.last_pose = self.stamp = None
        self.history = None
        # Absolute map cells only. Confirmed drops live in history, not in this cache.
        self.pending_drops = {}
        self.clearances = []
        self.clearance_shift = None
        self.partial_clearance = []
        self.bands = None
        self.parking_ray_at = None
        self.parking_probe_at = (np.full((len(self.parking_cells[0]), 4), -np.inf)
                                 if self.parking_cells is not None else None)
        self.previous_view = None

    close = reset

    def warmup(self):
        """Load CPU kernels before the first sensor observation is accepted."""
        _warm_rays()
        warm_projection()

    def _local_free(self, coverage, grounded, unobstructed, stamp):
        if coverage is None:
            return np.zeros(grounded.shape, bool)
        required = np.uint64((1 << self.ray_height_layers)-1)
        return (coverage == required) & grounded & unobstructed

    def _complete_unknown(self, window, eligible, coverage, grounded, stamp, free_time):
        """Combine sparse ray masks in absolute map cells, newest scan first."""
        y0, x0 = window[0].start, window[1].start
        if not eligible.any():
            self.partial_clearance.clear()
            return
        # The ray mask belongs to this scan and parking has its own disjoint cells.
        rays = coverage if coverage is not None else np.zeros_like(eligible, dtype=np.uint64)
        floor = grounded & eligible
        y, x = np.nonzero(floor | (eligible & (rays != 0)))
        history = []
        if len(y):
            history.append((stamp, y+y0, x+x0, rays[y,x], floor[y,x]))
        required = np.uint64((1 << self.ray_height_layers)-1)
        for t, gy, gx, bits, ground in self.partial_clearance:
            if stamp-t > OBSTACLE_CLEAR_WINDOW_S:
                break
            y, x = gy-y0, gx-x0
            inside = (y >= 0) & (x >= 0) & (y < floor.shape[0]) & (x < floor.shape[1])
            keep = np.flatnonzero(inside)
            keep = keep[eligible[y[keep], x[keep]]]
            if not len(keep):
                continue
            y, x = y[keep], x[keep]
            rays[y,x] |= bits[keep]
            floor[y,x] |= ground[keep]
            complete = floor[y,x] & (rays[y,x] == required)
            free_time[y[complete],x[complete]] = t
            eligible[y[complete],x[complete]] = False
            history.append((t, gy[keep], gx[keep], bits[keep], ground[keep]))
        self.partial_clearance = history

    @staticmethod
    def _review_clearance(dates, crossed, grounded, blocked, stamp):
        """Accumulate source times without imposing an order on floor and ray observations."""
        if crossed is not None and len(crossed):
            np.copyto(dates[:, :3], stamp, where=crossed)
        dates[grounded, 3] = stamp
        dates[blocked] = -np.inf
        return dates.min(axis=1)

    def _parking_free(self, coverage, y, x, rows, historical, crossed, grounded, blocked, stamp):
        dates = self.parking_probe_at[rows]
        blocked_cells = blocked[y, x]
        free_at = self._review_clearance(dates, crossed, grounded[y, x], blocked_cells, stamp)
        self.parking_probe_at[rows] = dates
        # Without measured heights retain the full-column requirement.
        missing = ~historical
        if missing.any():
            if self.parking_ray_at is None:
                self.parking_ray_at = np.full((len(self.parking_cells[0]), self.ray_height_layers), -np.inf)
            rays = self.parking_ray_at[rows[missing]]
            if coverage is not None:
                bits = coverage[y[missing], x[missing]]
                layers = np.arange(self.ray_height_layers, dtype=np.uint64)
                rays[((bits[:, None] >> layers) & 1) != 0] = stamp
            rays[blocked_cells[missing]] = -np.inf
            self.parking_ray_at[rows[missing]] = rays
            free_at[missing] = np.minimum(dates[missing, 3], rays.min(axis=1))
        return free_at

    def _grounded(self, observed, model):
        return observed

    def _update_drops(self, drop_time, counts, grounded, model, window, lidar, stamp):
        """Block immediately. Require repeated far returns over surveyed free floor."""
        drop_time[grounded & (counts == 0)] = -np.inf
        hits = counts >= 2
        if self.asset is None:
            drop_time[hits] = stamp
            return

        # Expire provisional hits even if the rolling window has moved away.
        # A clean ground observation above also cancels the previous votes.
        pending = self.pending_drops
        history = self.history[6]
        for key, (_, last) in list(pending.items()):
            if history[key] != last:
                del pending[key]
            elif stamp - last > self.config['obstacle_ttl_s']:
                history[key] = -np.inf
                del pending[key]

        # Use the ground fitting radius as the near-field boundary. Never
        # expire a previously confirmed drop or infer free space from silence.
        y, x = np.nonzero(hits)
        if not len(y):
            return
        xy = model.origin + (np.column_stack((x, y)) + .5) * model.resolution
        far = np.linalg.norm(xy - lidar[:2, 3], axis=1) > self.config['ground_fit_radius_m']
        provisional = far & model.measured[y, x] & ~model.manual[y, x]
        if not self.fixed:
            provisional &= model.dates[y, x] <= stamp
        interval = self.obstacle_timing['obstacle_confirmation_window_s'] + HIT_TIME_TOLERANCE_S
        for row, col, eligible in zip(y, x, provisional):
            key = (window[0].start + row, window[1].start + col)
            votes = pending.pop(key, None)
            if not eligible:
                continue
            if votes is None:
                if not np.isfinite(drop_time[row, col]):
                    pending[key] = (-np.inf, stamp)
            elif stamp - votes[0] > interval:
                pending[key] = (votes[1], stamp)
            # Otherwise three scans agree on the same cell. Keep the drop
            # until new ground evidence clears it, regardless of elapsed time.
        drop_time[hits] = stamp

    def _classify_returns(self, points, lidar, stamp, model, window, measured, drop_time, parking, floor):
        """Classify against surveyed ground without altering ray or hit coordinates."""
        config, shape = self.config, floor.shape
        origin = model.origin
        endpoints = (points @ lidar[:3, :3].T+lidar[:3, 3]).astype(np.float32)
        local = endpoints-lidar[:3, 3]
        candidate = np.einsum('ij,ij->i', local, local) <= config['max_range_m']**2
        endpoints = endpoints[candidate]
        ij = np.floor((endpoints[:, :2]-origin)/model.resolution).astype(np.int32)
        ix, iy = ij.T
        inside = (ix >= 0) & (ix < shape[1]) & (iy >= 0) & (iy < shape[0])
        keep = np.flatnonzero(inside)
        x, y = ij[keep].T
        relative = endpoints[keep, 2]-floor[y, x]
        lower, upper = config['min_obstacle_height_m'], config['max_height_m']
        ground = np.abs(relative) <= config['ground_tolerance_m']
        if self.ground_labels is not None:
            labels = self.ground_labels[window][y, x]
            if not self.fixed:
                labels[model.dates[y, x] > stamp] = 0
            if labels.any():
                xy = endpoints[keep, :2] - lidar[:2, 3]
                relative = adjust_heights(relative, xy, labels, config, measured, lidar[:3, 3],
                                          platform=self.platform_label, shift=self.clearance_shift)
                # An inferred offset alone must not clear a recorded drop.
                ground &= np.abs(relative) <= config['ground_tolerance_m']
        counts = np.zeros(shape, np.uint32)
        np.add.at(counts, (y[ground], x[ground]), 1)
        grounded = counts >= 2
        below = relative < -config['ground_tracking'].get('height_tolerance_m', .20)
        counts.fill(0)
        np.add.at(counts, (y[below], x[below]), 1)
        self._update_drops(drop_time, counts, grounded, model, window, lidar, stamp)
        grounded = self._grounded(grounded, model)
        hard = model.occupancy[y, x] == 100
        if parking is not None:
            hard &= ~parking[y, x]
        obstacle = (relative >= lower) & (relative <= upper) & ~hard
        return endpoints, candidate, keep, x, y, relative, grounded, obstacle

    def _mask_people(self, endpoints, keep, x, y, obstacle, model, floor, stamp, lidar,
                     measured, transform, boxes, predicted, moving):
        """Remove only returns covered by current people; retain sparse edge hits briefly."""
        config, shape, occupancy = self.config, floor.shape, model.occupancy
        occluded = np.zeros(shape, bool)
        transient_hit = np.zeros(shape, bool)
        transient_count = 0
        mask_points = np.empty((0, 3), np.float32)
        owners = np.empty(0, np.int32)
        if len(measured) and obstacle.any():
            rows = np.flatnonzero(obstacle)
            map_points = endpoints[keep[rows]]
            # Edge growth is confined to surveyed free cells away from hard walls.
            def edge_allowed(indices):
                # Indices refer to map_points, already projected for the height check.
                selected_rows = rows[indices]
                xx, yy = x[selected_rows], y[selected_rows]
                inside = (xx >= 1) & (xx < shape[1]-1) & (yy >= 1) & (yy < shape[0]-1)
                xx, yy = xx[inside], yy[inside]
                supported = model.measured[yy, xx]
                if not self.fixed:
                    supported &= model.dates[yy, xx] <= stamp
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        supported &= occupancy[yy+dy, xx+dx] != 100
                allowed = np.zeros(len(indices), bool)
                allowed[inside] = supported
                return allowed

            ground_heights = floor[y[rows], x[rows]]
            owners = extract_current_owners(map_points, measured, predicted, config, lidar[:3, 3],
                                            edge_allowed=edge_allowed, ground_heights=ground_heights)
            selected = np.flatnonzero(owners >= 0)
            local_points = (map_points[selected]-transform[:3, 3]) @ transform[:3, :3]
            # A detection may disagree with its filtered track position. Keep
            # only returns that its independent contact circle can cover.
            centres = np.asarray(boxes)[owners[selected], :2]
            valid = np.linalg.norm(local_points[:, :2]-centres, axis=1) <= .98
            owner_ids = owners[selected[valid]]
            selected = selected[valid]
            occluded[y[rows[selected]], x[rows[selected]]] = True
            obstacle[rows[selected]] = False
            mask_points, owners = local_points[valid], owner_ids
            growth = config['dynamic']['edge_growth_m']
            if growth > 0 and moving[owners].any():
                from scipy.spatial import cKDTree

                # Sparse nearby returns remain occupied but cannot vote to lock a column.
                remaining = np.flatnonzero(obstacle[rows])
                yy, xx = y[rows[remaining]], x[rows[remaining]]
                counts = np.zeros(shape, np.uint32)
                np.add.at(counts, (yy, xx), 1)
                sparse = counts[yy, xx] < config['dynamic']['min_cluster_points']
                near = cKDTree(map_points[selected[moving[owners]], :2]).query(
                    map_points[remaining, :2], distance_upper_bound=growth)[0]
                residual = remaining[sparse & np.isfinite(near)]
                residual = residual[edge_allowed(residual)]
                transient_hit[y[rows[residual]], x[rows[residual]]] = True
                obstacle[rows[residual]] = False
                transient_count = len(residual)
        return occluded, transient_hit, mask_points, owners, transient_count

    def _clear_bands(self, crossed, rows, band_y, band_x, long_obstacle, grounded, obscured, hit, stamp):
        records = self.bands.records
        dates = records['crossed_at'][rows]
        long_band = long_obstacle[band_y, band_x]
        invalid = obscured[band_y, band_x] | (long_band & hit[band_y, band_x])
        complete = self._review_clearance(dates, crossed, grounded[band_y, band_x], invalid, stamp)
        records['crossed_at'][rows] = dates
        # Short-lived hits still require exact, recent crossings of both edges.
        recent = np.all(dates[:, :2] >= stamp-OBSTACLE_CLEAR_WINDOW_S, axis=1)
        pending = ~np.where(long_band, np.isfinite(complete), recent)
        clear = np.zeros(hit.shape, bool)
        clear[band_y, band_x] = True
        clear[band_y[pending], band_x[pending]] = False
        return clear & ~hit

    def _update_cells(self, points, origins, lidar, stamp, crop, window, measured, transform, boxes, predicted, moving):
        config, model = self.config, crop
        occupancy, floor = model.occupancy, _available_floor(model,stamp,self.fixed)
        shape = floor.shape
        times = self.history[(slice(None), *window)]
        drop_time, free_time = times[6], times[8]
        timing = self.obstacle_timing
        ttl = config['obstacle_ttl_s']
        short_ttl = min(ttl, config.get('dynamic', {}).get('transient_ttl_s', .2))
        if not _review_obstacles.signatures or not _ray_columns.signatures:
            _warm_rays()
        vote_window = max(timing['obstacle_confirmation_window_s'], timing['long_obstacle_max_gap_s'])
        pending_review, long_obstacle, retire = _review_obstacles(times, stamp, vote_window, ttl, short_ttl)
        parking = self.asset.parking_mask[window] if self.parking_revoked is not None else None
        endpoints, candidate, keep, x, y, relative, grounded, obstacle = self._classify_returns(
            points, lidar, stamp, model, window, measured, drop_time, parking, floor)
        occluded, transient_hit, mask_points, owners, transient_count = self._mask_people(
            endpoints, keep, x, y, obstacle, model, floor, stamp, lidar, measured, transform, boxes, predicted, moving)
        lower, upper = config['min_obstacle_height_m'], config['max_height_m']
        x, y, relative = x[obstacle], y[obstacle], relative[obstacle]
        hit = np.zeros(shape, bool)
        hit[y, x] = True
        bands = self.bands
        rows, band_y, band_x = bands.in_window(window)
        obscured = occluded | transient_hit | np.isfinite(drop_time)
        clear_column = ~(hit | obscured)
        crossed = None
        unknown = None
        if self.asset is not None:
            unknown = (occupancy == -1) & ~np.isfinite(free_time) & clear_column & ~pending_review
        coverage = None
        parking_index = np.empty((0, 0), np.int32)
        parking_heights = np.empty((0, 2), np.float32)
        parking_crossed = None
        if parking is not None:
            gy, gx = self.parking_cells
            ys, xs = window
            parking_rows = np.flatnonzero((gy >= ys.start) & (gy < ys.stop) & (gx >= xs.start) & (gx < xs.stop))
            py, px = gy[parking_rows]-ys.start, gx[parking_rows]-xs.start
            historical = np.zeros(len(parking_rows), bool)
            if self.parking_probe_heights is not None and len(parking_rows):
                parking_heights = self.parking_probe_heights[parking_rows]
                historical = np.isfinite(parking_heights[:, 0])
                if not self.fixed:
                    historical &= model.dates[py, px] <= stamp
                parking_index = np.full(shape, -1, np.int32)
                parking_index[py[historical], px[historical]] = np.flatnonzero(historical)
        if origins is not None and len(endpoints):
            if len(origins) != 1:
                origins = origins[candidate]
            selected = np.linspace(0, len(endpoints)-1, min(len(endpoints),config['max_rays']), dtype=np.int64)
            # Records are ordered by floor cell, and thus by cropped cell too.
            offsets = np.empty(floor.size+1, np.int32)
            offsets[0] = 0
            n = np.bincount(band_y*shape[1]+band_x, minlength=floor.size)
            np.cumsum(n, out=offsets[1:])
            targets = (grounded & clear_column).astype(np.uint8)
            if unknown is not None:
                targets |= unknown
            targets[band_y, band_x] |= 2
            targets[long_obstacle] |= 8
            if parking is not None:
                targets[py[historical], px[historical]] |= 4
                targets[py[~historical], px[~historical]] |= 1
            heights = bands.records['height'][rows]
            # Collapse adjacent long-hit bins without bridging missing height bins.
            if len(rows) and long_obstacle.any():
                keys = bands.records['key'][rows]
                groups = np.flatnonzero(np.r_[True, (np.diff(keys) != 1) |
                    (np.diff(keys // bands.bins) != 0) | ~long_obstacle[band_y[1:], band_x[1:]]])
                heights = np.repeat(np.column_stack((np.minimum.reduceat(heights[:, 0], groups),
                    np.maximum.reduceat(heights[:, 1], groups))), np.diff(np.r_[groups, len(rows)]), axis=0)
            coverage, crossed, parking_crossed = _ray_columns(endpoints, origins, selected, floor, model.origin,
                                            model.resolution, lower, upper, self.ray_height_layers,
                                            offsets, heights, parking_index, parking_heights, targets)
        if len(rows):
            review_ground = grounded if self.asset is not None else grounded & (model.dates == stamp)
            retire |= self._clear_bands(crossed, rows, band_y, band_x, long_obstacle,
                                        review_ground, obscured, hit, stamp)
        band = np.clip(np.floor((relative-lower)/model.resolution).astype(np.int64), 0, bands.bins-1)
        cell = (y.astype(np.int64)+window[0].start)*bands.width + x + window[1].start
        hit_keys = cell*bands.bins+band
        bands.update(rows[retire[band_y, band_x]], hit_keys, endpoints[keep[obstacle], 2])
        long_hits = hit if self.no_long_obstacle is None else hit & ~self.no_long_obstacle[window]
        full_free = self._local_free(coverage, grounded, clear_column, stamp)
        state, observed_at = _update_obstacle_memory(
            times, hit, transient_hit, retire, long_hits, full_free, occupancy, stamp, ttl, short_ttl,
            timing['obstacle_confirmation_window_s'], timing['long_obstacle_max_gap_s'],
            timing['long_obstacle_min_span_s'], timing['long_obstacle_hold_s'])
        if unknown is not None:
            unknown &= (state == 0)
            self._complete_unknown(window, unknown, coverage, grounded, stamp, free_time)
        remembered = (state == 0) & ~occluded & np.isfinite(free_time)
        state[remembered] = REMEMBERED_FREE
        observed_at[remembered] = free_time[remembered]
        if parking is not None:
            revoked = self.parking_revoked[window]
            occupied = (state == CURRENT_HIT) | (state == RETAINED) | (state == GROUND_DROP)
            blocked = occupied | occluded | (pending_review & ~retire)
            revoked |= parking & grounded & ~blocked
            # Revoking a static prior does not certify clearance. Current
            # obstacles and their memory still take precedence.
            cleared = revoked & ~occupied
            state[cleared] = PARKING_UNKNOWN
            free_at = self._parking_free(coverage, py, px, parking_rows, historical,
                                         parking_crossed, grounded, ~clear_column, stamp)
            revoked[py, px] |= np.isfinite(free_at) & ~blocked[py, px]
            # Keep confirmed clearance across scans. A new obstacle or floor
            # drop invalidates it, while temporary masking only hides it.
            confirmed_at = np.maximum(self.parking_confirmed_at[parking_rows], free_at)
            confirmed_at[hit[py, px] | (state[py, px] == GROUND_DROP)] = -np.inf
            self.parking_confirmed_at[parking_rows] = confirmed_at
            free = revoked[py, px] & ~blocked[py, px] & np.isfinite(confirmed_at)
            state[py[free], px[free]] = PARKING_FREE
            observed_at[py[free], px[free]] = confirmed_at[free]
        return state, np.maximum(observed_at, drop_time), mask_points, owners, transient_count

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
        return _project_window(
            meta, crop, transform, altitude, self.config, self.fixed, dynamic, dates)

    def _proof(self, meta, altitude):
        return dict(method=METHOD, source_snapshot_id=meta['snapshot_id'], as_of=meta['stamp_s'],
                    association_binding=fingerprint(meta['association']),
                    max_association_age_s=min(MAX_ASSOCIATION_AGE_S, self.config['association_max_age_s']),
                    static_map=static_binding(self.asset), projected_floor_z=altitude,
                    replay_fixed_map=self.fixed, combine_free_support=True, column_axis='vehicle')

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
        explicit_origins = ray_origins is not None
        if explicit_origins:
            ray_origins = np.asarray(ray_origins,np.float32)
            if ray_origins.shape != points.shape or not np.isfinite(ray_origins).all():
                raise ValueError('Invalid per-point ray origins')
        finite = np.isfinite(points)
        if not finite.all():
            keep = finite.all(axis=1)
            points = points[keep]
            if explicit_origins:
                ray_origins = ray_origins[keep]
        transform, lidar, altitude, reason = self._prepare(meta, points, pose)
        if reason is not None:
            meta.update(geometry_status='GROUND_UNAVAILABLE', navigation_support_status=reason)
            return GridSnapshot(meta, dict(occupancy=np.full((size,size),-1,np.int8))).with_immutable_layers()
        if self.platform_label is not None:
            from .ground_adjustment import clearance_change
            surveyed = _reference(self.model, lidar[:3, 3], stamp, self.fixed,
                                  (config['ground_min_below_sensor_m'], config['ground_max_below_sensor_m']),
                                  measured_only=True)
            self.clearance_shift = clearance_change(self.clearances, stamp,
                None if surveyed is None else lidar[2, 3] - surveyed)
        if self.parking_revoked is not None:
            # A replay rewind must not reuse evidence from a later scan.
            if self.parking_last_stamp is not None and stamp < self.parking_last_stamp:
                self.parking_revoked.fill(False)
                self.parking_confirmed_at.fill(-np.inf)
            self.parking_last_stamp = stamp
            meta['parking_binding'] = self.asset.parking_binding
        if self.history is None:
            shape = self.model.floor.shape
            self.history = np.full((9, *shape), -np.inf)
            bins = math.ceil((config['max_height_m']-config['min_obstacle_height_m'])/self.model.resolution)
            self.bands = _HitBands(shape[1], bins)
        if explicit_origins:
            # The input worker interpolates origins in the local odometry
            # frame. Only the endpoints are in the deskewed LiDAR frame.
            ray_origins = (ray_origins@transform[:3,:3].T+transform[:3,3]).astype(np.float32)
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
        predicted = moving = np.empty(0, bool)
        person_status = dict(status='disabled')
        person_config = config.get('dynamic', {})
        if person_config.get('enabled'):
            boxes, detections, track_ids, predicted, moving, person_status = _matched_detections(
                people, meta, person_config, clock_domain, observation_id, stamp_ns)
        measured = np.asarray(detections, dtype=float)
        if len(measured):
            measured[~predicted] = transform_boxes(measured[~predicted], lidar)
            if predicted.any():
                measured[predicted] = transform_boxes(measured[predicted], transform)
        dynamic, dates, owned_points, owners, transient_count = self._update_cells(
            points, ray_origins, lidar, stamp, crop, window, measured, transform, boxes, predicted, moving)
        meta['dynamic_filter'] = dict(person_status, masked_points=len(owned_points),
                                      transient_points=transient_count)
        if len(owned_points):
            meta['person_objects'] = ownership_record(owned_points, owners, boxes, track_ids, people, stamp,
                                                      identity, frame, current_only=predicted)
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
            changes = _navigation_changes(navigation, old, dx, dy)
        self.previous_view = origin, navigation
        meta.update(navigation_fusion=self._proof(meta, altitude), navigation_support_status='active',
                    navigation_changes=changes,
                    rays_used=ray_origins is not None,
                    ray_origin_model=('pose_interpolated_origins' if explicit_origins else
                                      'hits_only' if ray_origins is None else 'bounded_scan_end_approximation'))
        support = surveyed | (raw == 0)
        layers = dict(occupancy=raw, navigation_occupancy=navigation,
            navigation_source=source, navigation_source_stamp=seen, ground_z=floor, ground_support=support,
            observed=raw != -1, last_observed=np.where(navigation != -1,seen,-np.inf),
            coverage=(raw == 0).astype(np.float32), ground_conflict=conflict,
            current_obstacle_hits=current, **{EXPIRY_LAYER: pending})
        if self.asset is not None:
            meta[MAP_EVIDENCE_WINDOW] = list(_source_map_window(self.asset, window))
            layers[MAP_EVIDENCE_LAYER] = dynamic
        return GridSnapshot(meta, layers).with_immutable_layers()


def verify(scene, *, now=None, asset=None, check_asset=False):
    record = scene.record
    raw = scene.geometry
    if MAP_EVIDENCE_LAYER in raw.layers:
        meta, geometry = raw.metadata, record['geometry']
        if (geometry['status'] != 'valid' or geometry['geometry_status'] != 'OBSERVED'
                or any(geometry[key] != meta[key] for key in ('snapshot_id', 'stamp_s', 'session_id',
                                                            'generation', 'frame_id'))
                or any(record[key] != meta[key] for key in ('session_id', 'generation', 'frame_id'))):
            raise ValueError('Map evidence scene binding mismatch')
    return verify_mapped_grid(raw, stamp=record['as_of'], association=record['prior'],
                              clock_domain=record['clock_domain'], now=now, asset=asset, check_asset=check_asset)


def verify_mapped_grid(raw, *, stamp, association, clock_domain, now=None, asset=None, check_asset=False):
    """Independently check map identity, source time and projected static constraints."""
    meta, layers = raw.metadata, raw.layers
    proof = meta['navigation_fusion']
    assoc = association
    age = proof['max_association_age_s']
    measured = assoc.get('measurement_stamp_s')
    replay_fixed = proof['replay_fixed_map']
    combine_free_support = proof.get('combine_free_support', False)
    if (proof.get('method') != METHOD or proof.get('column_axis','vehicle') != 'vehicle'
            or type(replay_fixed) is not bool or type(combine_free_support) is not bool
            or (replay_fixed and clock_domain != 'runtime_bag')
            or type(age) not in (int,float) or not 0 < age <= MAX_ASSOCIATION_AGE_S
            or proof['source_snapshot_id'] != meta['snapshot_id'] or proof['as_of'] != stamp
            or stamp != meta['stamp_s'] or proof['association_binding'] != fingerprint(assoc)
            or proof['association_binding'] != fingerprint(meta['association'])
            or not assoc.get('valid') or assoc.get('status') != 'PRIOR_ASSOCIATED'
            or measured is None or not np.isfinite(measured) or measured > stamp
            or not 0 <= (stamp if now is None else now)-measured <= age):
        raise ValueError('navigation_prior_future_or_stale')
    evidence_window = map_evidence_window(meta, layers)
    remembered_free = False
    if evidence_window is not None:
        evidence = layers[MAP_EVIDENCE_LAYER]
        if (meta['geometry_status'] != 'OBSERVED' or assoc.get('stamp_s') != stamp
                or (assoc.get('local_session_id'), assoc.get('local_generation'), assoc.get('local_frame')) !=
                   (meta['session_id'], meta['generation'], meta['frame_id'])):
            raise ValueError('Map evidence association binding mismatch')
        if (np.any((evidence > REMEMBERED_FREE) | ((evidence >= STATIC_FREE) & (evidence <= HARD))) or
                (not meta.get('parking_binding') and np.any(parking_cleared(evidence)))):
            raise ValueError('Invalid map evidence code')
        remembered_free = bool(meta.get('parking_binding')) or np.any(evidence == REMEMBERED_FREE)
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
            or np.any(local_free & ((cells != 0) | ((times < stamp) & (not remembered_free))))
            or np.any(current & ((times != stamp) | ~layers['current_obstacle_hits']))
            or np.any(layers['current_obstacle_hits'] & ~occupied)
            or np.any(layers['ground_conflict'] & ~occupied)
            or np.any(retained & (cells != 100))
            or not np.array_equal(source == PENDING, pending & ~hard)
            or np.any(pending & (cells != -1))
            or np.any((times > stamp) & ~(static_free & replay_fixed))):
        raise ValueError('Flat navigation source policy mismatch')
    if check_asset:
        if (association_reason(raw, asset, age, now=now) or proof['static_map'] != static_binding(asset)):
            raise ValueError('Flat navigation map binding mismatch')
        parking_binding = meta.get('parking_binding')
        if parking_binding is not None and parking_binding != getattr(asset, 'parking_binding', None):
            raise ValueError('Parking occupancy mask binding mismatch')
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
        crop, window = _map_window(model,lidar,size,meta['resolution'],config['max_height_m'])
        if evidence_window is not None:
            height, width = asset.snapshot.layers['occupancy'].shape
            if (evidence_window[2] > width or evidence_window[3] > height
                    or evidence_window != _source_map_window(asset, window)):
                raise ValueError('Map evidence window does not match the static raster')
        dynamic = layers.get(MAP_EVIDENCE_LAYER)
        if dynamic is None:
            dynamic = np.zeros(crop.floor.shape, np.uint8)
        if meta.get('parking_binding') and np.any(parking_cleared(dynamic) & ~asset.parking_mask[window]):
            raise ValueError('Parking clearance outside approved occupancy')
        if np.any((dynamic == REMEMBERED_FREE) & (crop.occupancy != -1)):
            raise ValueError('Remembered free evidence outside prior unknown cells')
        # The native layer stores only states. Mark the sources that can carry
        # an older time so the projection still checks the time of fresh cells.
        older = (dynamic == PARKING_FREE) | (dynamic == REMEMBERED_FREE)
        dates_unused = np.where(older, -np.inf, stamp)
        # Archived scenes reproduce the projection used when they were recorded.
        expected, dates, raw_expected, pending_expected, floor, surveyed, hit_expected, conflict_expected = (
            _project_window(meta, crop, transform, altitude, config, replay_fixed, dynamic, dates_unused,
                            combine_free_support=combine_free_support))
        if (not np.array_equal(hard, expected == HARD)
                or np.any((cells == 0) & (expected == HARD))
                or np.any(local_free & (dates == stamp) & (times != stamp))
                or not np.array_equal(source[static], expected[static])
                or not np.array_equal(times[static], dates[static], equal_nan=True)):
            raise ValueError('Flat navigation static projection mismatch')
        if evidence_window is not None and (
                not np.array_equal(source, expected) or not np.array_equal(cells, raw_expected)
                or not np.array_equal(pending, pending_expected)
                or not np.array_equal(layers['current_obstacle_hits'], hit_expected)
                or not np.array_equal(layers['ground_conflict'], conflict_expected)):
            raise ValueError('Map evidence disagrees with local navigation projection')
        if (('ground_z' in layers and not np.array_equal(layers['ground_z'], floor, equal_nan=True))
                or ('ground_support' in layers and not np.array_equal(layers['ground_support'], surveyed | (cells == 0)))):
            raise ValueError('Flat navigation ground projection mismatch')
    return collision_view(meta, nav, 'flat_scan_and_static_map')


@lru_cache(maxsize=1)
def _verification_settings():
    return load_config()


def _readonly(dtype, dimensions):
    return types.Array(dtype, dimensions, 'A', readonly=True)


def _warm_rays():
    if not _review_obstacles.signatures:
        _review_obstacles.compile((types.Array(types.float64,3,'A'), *(types.float64,)*4))
        _review_obstacles.disable_compile()
    if not _update_obstacle_memory.signatures:
        _update_obstacle_memory.compile((types.Array(types.float64,3,'A'),
            *(_readonly(types.bool_,2),)*5, _readonly(types.int8,2), *(types.float64,)*7))
        _update_obstacle_memory.disable_compile()
    if _ray_columns.signatures:
        return
    f32, f64, i64 = types.float32, types.float64, types.int64
    _ray_columns.compile((_readonly(f32,2),_readonly(f32,2),_readonly(i64,1),_readonly(f32,2),
                          _readonly(f64,1),f64,f64,f64,i64,_readonly(types.int32,1),_readonly(f32,2),
                          _readonly(types.int32,2),_readonly(f32,2),_readonly(types.uint8,2)))
    _ray_columns.disable_compile()


def warm_projection():
    """Load the projection kernel before receiving scenes on a new process."""
    from .footprint_evidence import warm_footprint_evidence
    warm_footprint_evidence()
    if _project.signatures:
        return
    f32, f64, i64 = types.float32, types.float64, types.int64
    mask = _readonly(types.bool_,2)
    _project.compile((_readonly(f64,1),i64,f64,_readonly(f64,2),types.UniTuple(f64,5),
                      _readonly(f64,1),f64,mask,mask,mask,_readonly(f64,2),_readonly(f32,2),
                      mask,_readonly(types.uint8,2),_readonly(f64,2),types.bool_))
    _project.disable_compile()
