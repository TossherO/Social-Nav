"""Rolling measured collision columns when navigation has no static map."""
import numpy as np

from .context import fingerprint
from .flat_map import (CURRENT_HIT, GROUND_DROP, LOCAL_FREE, PENDING, RETAINED,
                       FlatMapEnvironment, FlatPrior, _warm_rays)
from .geometry import shift_array
from .ground import GroundTracker
from .layers import GridSnapshot
from .navigation import NAVIGATION_DTYPES
from .obstacle_memory import EXPIRY_LAYER


METHOD = 'flat_local_scan'
OBSTACLE_TILE_CELLS = 32


def _localization_binding(meta):
    return fingerprint({key: meta[key] for key in ('stamp_s', 'session_id', 'generation', 'frame_id',
        'world_from_lidar', 'localization_source', 'sensor_frame')})


class LocalFlatEnvironment(FlatMapEnvironment):
    """Keep measured floor and ray evidence on the rolling odometry lattice."""

    def __init__(self, config):
        super().__init__(None, config)

    def reset(self):
        super().reset()
        self.ground_tracker = GroundTracker(self.config['ground_tracking'])
        self.model = None
        self.origin = None
        self.ground = self.ground_at = self.ray_at = self.free_at = None
        self.off_window_obstacles = {}

    close = reset

    def warmup(self):
        _warm_rays()

    def _lifecycle(self, meta):
        return meta['session_id'], meta['generation'], meta['frame_id']

    def _shift(self, origin, size):
        if self.origin is None:
            self.origin = origin
            self.ground = np.full((size, size), np.nan, np.float32)
            self.ground_at = np.full((size, size), -np.inf)
            return
        dx, dy = np.rint((self.origin-origin)/self.config['resolution']).astype(int)
        if not (dx or dy):
            return
        old_x, old_y = np.rint(self.origin/self.config['resolution']).astype(int)
        new_x, new_y = old_x-dx, old_y-dy
        # Keep locked and pending columns on the odometry lattice. A revisit
        # reuses their hit times and deadlines and collects new clearing rays.
        locked_until, cutoff = self.history[4:6]
        records = self.bands.records
        bins = self.bands.bins
        for y, x in zip(*np.nonzero(np.isfinite(locked_until) | np.isfinite(cutoff))):
            if 0 <= x+dx < size and 0 <= y+dy < size:
                continue
            world_x, world_y = old_x+x, old_y+y
            tile_key = world_x//OBSTACLE_TILE_CELLS, world_y//OBSTACLE_TILE_CELLS
            tile = self.off_window_obstacles.setdefault(tile_key, {})
            key = (y*size+x)*bins
            start, stop = records['key'].searchsorted([key, key+bins])
            heights = records[start:stop].copy()
            heights['key'] -= key
            heights['crossed_at'] = -np.inf
            tile[world_x, world_y] = self.history[:-1, y, x].copy(), heights
        self.origin = origin
        self.ground = shift_array(self.ground, dx, dy, np.nan)
        self.ground_at = shift_array(self.ground_at, dx, dy, -np.inf)
        self.history = np.stack([shift_array(layer, dx, dy, -np.inf) for layer in self.history])
        if self.ray_at is not None:
            self.ray_at = np.stack([shift_array(layer, dx, dy, -np.inf) for layer in self.ray_at])
        restored = []
        for tile_y in range(new_y//OBSTACLE_TILE_CELLS, (new_y+size-1)//OBSTACLE_TILE_CELLS+1):
            for tile_x in range(new_x//OBSTACLE_TILE_CELLS, (new_x+size-1)//OBSTACLE_TILE_CELLS+1):
                tile_key = tile_x, tile_y
                tile = self.off_window_obstacles.get(tile_key)
                if tile is None:
                    continue
                returning = [(x, y) for x, y in tile if 0 <= x-new_x < size and 0 <= y-new_y < size]
                for x, y in returning:
                    history, heights = tile.pop((x, y))
                    self.history[:-1, y-new_y, x-new_x] = history
                    heights['key'] += ((y-new_y)*size+x-new_x)*bins
                    restored.append(heights)
                if not tile:
                    del self.off_window_obstacles[tile_key]
        cells, height = np.divmod(records['key'], bins)
        y, x = np.divmod(cells, size)
        y, x = y+dy, x+dx
        keep = (x >= 0) & (x < size) & (y >= 0) & (y < size)
        records = records[keep]
        records['key'] = (y[keep]*size+x[keep])*bins+height[keep]
        if restored:
            records = np.concatenate([records, *restored])
            records.sort(order='key')
        self.bands.records = records

    def _prepare(self, meta, points, pose):
        config = self.config
        if not self.ground_tracker.settings['enabled']:
            return None, None, None, 'flat_local_floor_disabled'
        stamp, resolution = meta['stamp_s'], meta['resolution']
        origin, size = np.asarray(meta['origin_xy']), meta['shape'][0]
        nearby = points[np.einsum('ij,ij->i', points, points) <= config['max_range_m']**2]
        world = (nearby @ pose[:3, :3].T+pose[:3, 3]).astype(np.float32)
        plane, ground_status = self.ground_tracker.fit(world, pose[:3, 3], config)
        meta['ground_tracking'] = ground_status
        if plane is None:
            self.stamp, self.last_pose = stamp, pose
            if self.ray_at is not None:
                self.ray_at.fill(-np.inf)
            if self.bands is not None:
                self.bands.records['crossed_at'].fill(-np.inf)
            self.previous_view = None
            return None, None, None, 'flat_local_floor_unavailable'
        self._shift(origin, size)
        if ground_status['clear_ground_history']:
            self.ground.fill(np.nan)
            self.ground_at.fill(-np.inf)
            if self.ray_at is not None:
                self.ray_at.fill(-np.inf)
            if self.bands is not None:
                self.bands.records['crossed_at'].fill(-np.inf)

        # The plane provides a height datum for classifying returns. Only
        # measured floor in a specific cell permits that cell to become free.
        x, y = origin[:, None]+(np.arange(size)+.5)*resolution
        datum = (y[:, None]*plane[1]+x[None, :]*plane[0]+plane[2]).astype(np.float32)
        tolerance = config['ground_tolerance_m']
        keep = (stamp-self.ground_at <= config['voxel_ttl_s']) & (np.abs(self.ground-datum) <= tolerance)
        if self.bands is not None:
            cells = self.bands.records['key']//self.bands.bins
            self.bands.records['crossed_at'][~keep.ravel()[cells]] = -np.inf
        self.ground_at[~keep] = -np.inf
        if self.ray_at is not None:
            self.ray_at[:, ~keep] = -np.inf
        samples = self.ground_tracker.observed_ground
        ij = np.floor((samples[:, :2]-origin)/resolution).astype(int)
        valid = ((ij >= 0) & (ij < size)).all(axis=1)
        x, y = ij[valid].T
        # Preserve the datum for successive ray bins while the ground confirms
        # it. A different floor measurement needs a new set of ray evidence.
        self.ground[y, x] = np.where(keep[y, x], self.ground[y, x], datum[y, x])
        self.ground_at[y, x] = stamp
        trusted = np.isfinite(self.ground_at)
        floor = np.where(trusted, self.ground, datum)

        # Even one definitely low return withdraws a free proof. The common
        # obstacle update checks for repeated low returns to report a drop.
        ij = np.floor((world[:, :2]-origin)/resolution).astype(int)
        valid = ((ij >= 0) & (ij < size)).all(axis=1)
        x, y = ij[valid].T
        low = world[valid, 2] < floor[y, x]-config['ground_tracking']['height_tolerance_m']
        trusted[y[low], x[low]] = False
        self.ground_at[~trusted] = -np.inf

        shape = datum.shape
        empty = np.zeros(shape, bool)
        self.model = FlatPrior(np.full(shape, -1, np.int8), origin, resolution, floor, trusted,
                               empty, empty, self.ground_at.copy(), np.full(shape, -np.inf))
        altitude = float(pose[:2, 3] @ plane[:2]+plane[2])
        return np.eye(4), pose, altitude, None

    def _grounded(self, observed, model):
        return model.trusted

    def _local_free(self, coverage, grounded, unobstructed, stamp):
        layers = np.arange(self.ray_height_layers)
        if self.ray_at is None:
            self.ray_at = np.full((len(layers), *grounded.shape), -np.inf)
        eligible = grounded & unobstructed
        self.ray_at[:, ~eligible] = -np.inf
        if coverage is not None:
            for index in layers:
                crosses = (coverage & (np.uint64(1) << np.uint64(index))) != 0
                self.ray_at[index, crosses & eligible] = stamp
        self.free_at = np.minimum(self.ray_at.min(axis=0), self.ground_at)
        return eligible & (self.free_at >= stamp-self.config['voxel_ttl_s'])

    def _view(self, meta, crop, transform, altitude, dynamic, dates):
        pending, current, conflict = (dynamic == state for state in (PENDING, CURRENT_HIT, GROUND_DROP))
        free = dynamic == LOCAL_FREE
        occupied = current | conflict | (dynamic == RETAINED)
        seen = np.where(free, self.free_at, np.where(occupied, dates, np.nan))
        raw = np.full(dynamic.shape, -1, np.int8)
        raw[free & (seen == meta['stamp_s'])] = 0
        raw[occupied] = 100
        source = dynamic.copy()
        source[conflict] = RETAINED
        return source, seen, raw, pending, np.where(crop.trusted, crop.floor, np.nan), crop.trusted, current, conflict

    def _proof(self, meta, altitude):
        return dict(method=METHOD, source_snapshot_id=meta['snapshot_id'], as_of=meta['stamp_s'],
                    localization_binding=_localization_binding(meta),
                    free_max_age_s=self.config['voxel_ttl_s'])


def verify(scene, *, asset=None):
    """Check the geometry and source policy of a no-map navigation scene."""
    raw = scene.geometry
    meta, layers = raw.metadata, raw.layers
    proof = meta['navigation_fusion']
    stamp = scene.record['as_of']
    localization = scene.record['localization']
    ttl = proof['free_max_age_s']
    if (asset is not None or proof['localization_binding'] != _localization_binding(meta)
            or proof['source_snapshot_id'] != meta['snapshot_id'] or proof['as_of'] != stamp
            or stamp != meta['stamp_s'] or not np.isfinite(stamp)
            or localization['status'] != 'valid' or localization['stamp_s'] != stamp
            or any(scene.record[key] != meta[key] for key in ('session_id', 'generation', 'frame_id'))
            or any(localization[key] != meta[meta_key] for key, meta_key in (
                ('world_from_lidar', 'world_from_lidar'), ('source', 'localization_source'),
                ('sensor_frame', 'sensor_frame')))
            or type(ttl) not in (float, int) or not np.isfinite(ttl) or ttl <= 0
            or meta['geometry_status'] != 'OBSERVED' or meta['ground_tracking']['status'] != 'tracked'):
        raise ValueError('Invalid local flat navigation source binding')
    cells = layers['occupancy']
    shape = cells.shape
    if (cells.ndim != 2 or shape[0] != shape[1] or not 0 < shape[0] <= 600 or cells.dtype != np.int8
            or tuple(meta['shape']) != shape or np.shape(meta['origin_xy']) != (2,)
            or not np.isfinite(meta['origin_xy']).all() or not 0 < meta['resolution'] <= 1.
            or any(layers[k].dtype != dtype or layers[k].shape != shape for k, dtype in NAVIGATION_DTYPES.items())
            or any(layers[k].dtype != bool or layers[k].shape != shape for k in
                   (EXPIRY_LAYER, 'ground_support', 'ground_conflict', 'current_obstacle_hits'))):
        raise ValueError('Invalid local flat navigation geometry')
    nav, source, times = (layers[k] for k in NAVIGATION_DTYPES)
    free = source == LOCAL_FREE
    current = source == CURRENT_HIT
    retained = source == RETAINED
    occupied = current | retained
    if (not np.isin(source, (0, LOCAL_FREE, CURRENT_HIT, RETAINED, PENDING)).all()
            or not np.array_equal(nav, np.where(occupied, 100, np.where(free, 0, -1)))
            or not np.array_equal(cells, np.where(occupied, 100, np.where(free & (times == stamp), 0, -1)))
            or not np.array_equal(np.isfinite(times), free | occupied) or np.any(times > stamp)
            or np.any(free & (~layers['ground_support'] | (times < stamp-ttl)))
            or not np.array_equal(current, layers['current_obstacle_hits']) or np.any(current & (times != stamp))
            or np.any(layers['ground_conflict'] & ~retained)
            or not np.array_equal(source == PENDING, layers[EXPIRY_LAYER])):
        raise ValueError('Local flat navigation source policy mismatch')
    return GridSnapshot(dict(meta, navigation_view='flat_scan_only', snapshot_id=meta['snapshot_id']+':navigation'),
                        dict(occupancy=nav))
