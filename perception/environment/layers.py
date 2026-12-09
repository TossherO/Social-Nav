"""Environment configuration, immutable grids and offline evidence projection."""
from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np
import cv2

from .geometry import distance_to_zero, voxel_height_band
from .ground import GroundTracker
from .obstacle_memory import OBSTACLE_TIMING_DEFAULTS


STATIC_FILTER_MODES = ('geometric', 'none')
MAP_EVIDENCE_LAYER = 'map_evidence'
MAP_EVIDENCE_WINDOW = 'map_evidence_window'


def validate_current_policy(config):
    """Reject retired algorithm requests instead of silently changing behavior."""
    for name in ('terrain', 'navigation_fusion'):
        if config.get(name, {}).get('enabled'):
            raise ValueError('Unsupported environment policy: '+name)


def load_config(path=None):
    import yaml
    source = Path(path) if path else Path(__file__).with_name('configs')/'environment.yaml'
    values = yaml.safe_load(source.read_text())
    validate_current_policy(values)
    values.setdefault('obstacle_ttl_s', values['voxel_ttl_s'])
    if not np.isfinite(values['obstacle_ttl_s']) or not 0 < values['obstacle_ttl_s'] <= values['voxel_ttl_s']:
        raise ValueError('Obstacle lifetime must be positive and no longer than evidence retention')
    for name,default in OBSTACLE_TIMING_DEFAULTS.items():
        value=values.setdefault(name,default)
        if not np.isfinite(value) or value <= 0:
            raise ValueError(name+' must be positive')
    ground=values.setdefault('ground_tracking',dict(enabled=False))
    if type(ground['enabled']) is not bool:raise ValueError('Ground tracking enabled must be boolean')
    if ground['enabled']:
        for key,default in GroundTracker.DEFAULTS.items():ground.setdefault(key,default)
        if any(not np.isfinite(ground[k]) or ground[k]<=0 for k in
               ('min_span_m','max_height_mad_m','height_tolerance_m','search_band_m',
                'support_cell_m','max_cell_vertical_span_m','max_low_support_error_m','max_extrapolation_error_m')):
            raise ValueError('Invalid ground tracking distances')
        if any(type(ground[k]) is not int or ground[k]<1 for k in ('min_observations','min_inliers','reacquire_observations')):
            raise ValueError('Invalid ground tracking counts')
    positive = ['resolution','window_m','max_height_m','voxel_ttl_s','max_range_m','max_rays',
                'update_hz','ground_fit_radius_m','ground_min_points','ground_support_radius_m']
    positive += ['max_origin_interpolation_gap_s','association_max_age_s','association_confirm_matches']
    if any(not np.isfinite(values[k]) or values[k] <= 0 for k in positive):
        raise ValueError('Environment sizes and budgets must be finite and positive')
    for key in ('max_rays','ground_min_points','association_confirm_matches'):
        if not isinstance(values[key],int) or isinstance(values[key],bool):
            raise ValueError('Environment count budgets must be integers: '+key)
    layers = values.setdefault('ray_height_layers', 6)
    if type(layers) is not int or not 1 <= layers <= 64:
        raise ValueError('Ray height layers must be an integer in [1, 64]')
    if not 0 < values['free_vertical_coverage'] <= 1 or not 0 < values['free_probability'] < .5 < values['occupied_probability'] < 1:
        raise ValueError('Invalid occupancy/coverage thresholds')
    if values['max_height_m'] <= values['min_obstacle_height_m'] or values['window_m']/values['resolution'] > 600:
        raise ValueError('Invalid collision height or grid budget')
    dynamic = values.get('dynamic')
    if dynamic is not None:
        dynamic.setdefault('object_radius_limit_m',.55)
        dynamic.setdefault('edge_growth_m',0.)
        dynamic.setdefault('prediction_mask_hold_s',0.)
        for name in ('max_people_age_s', 'padding_m', 'max_radius_m', 'seed_distance_m',
                     'static_observation_interval_s','object_radius_limit_m'):
            if not np.isfinite(dynamic[name]) or dynamic[name] <= 0:
                raise ValueError('Dynamic-filter sizes and time budgets must be positive')
        if dynamic['object_radius_limit_m']>.98:
            raise ValueError('Person ownership radius plus padding must fit the 1 m object budget')
        if not np.isfinite(dynamic['edge_growth_m']) or not 0 <= dynamic['edge_growth_m'] <= .25:
            raise ValueError('Person edge growth must be between 0 and 0.25 m')
        if not np.isfinite(dynamic['prediction_mask_hold_s']) or dynamic['prediction_mask_hold_s'] < 0:
            raise ValueError('Person prediction mask hold must be finite and nonnegative')
        if not np.isfinite(dynamic['transient_ttl_s']) or dynamic['transient_ttl_s'] < 0:
            raise ValueError('Person lifetime must be finite and nonnegative')
        for name in ('min_hits', 'min_cluster_points', 'static_min_observations'):
            if type(dynamic[name]) is not int or not 1 <= dynamic[name] <= 255:
                raise ValueError('Dynamic-filter count budgets must be integers in [1,255]')
        score = dynamic['min_score']
        if type(score) not in (int, float) or not 0 <= score <= 1 or type(dynamic['enabled']) is not bool:
            raise ValueError('Invalid dynamic-filter confidence or enabled flag')
    static = values['static']
    static.setdefault('tile_size_m', 16.)
    if not np.isfinite(static['tile_size_m']) or static['tile_size_m'] <= 0:
        raise ValueError('Static fusion tile size must be finite and positive')
    projection=static.setdefault('ground_relative_projection',{})
    if not isinstance(projection,dict):raise ValueError('Invalid ground-relative projection settings')
    for key,default in dict(radius_m=.2,min_neighbors=2,ground_support_radius_m=.75).items():
        projection.setdefault(key,default)
    if (any(type(projection[k]) not in (int,float) or not np.isfinite(projection[k]) or projection[k]<=0
            for k in ('radius_m','ground_support_radius_m')) or
            type(projection['min_neighbors']) is not int or not 1<=projection['min_neighbors']<=1024):
        raise ValueError('Invalid ground-relative projection settings')
    static.setdefault('free_probability', values['free_probability'])
    if not 0 < static['free_probability'] < .5:
        raise ValueError('Invalid static free probability')
    static.setdefault('max_rays',values['max_rays'])
    if type(static['max_rays']) is not int or static['max_rays']<=0:
        raise ValueError('Static ray budget must be a positive integer')
    static.setdefault('dynamic_filter', 'geometric')
    if static['dynamic_filter'] not in STATIC_FILTER_MODES:
        raise ValueError('Unknown static dynamic-filter mode')
    for key, default in dict(free_min_observations=3, free_to_hit_ratio=2.,
                             ray_end_margin_m=.2, mask_ground_extrapolation_m=.3,
                             conditional_max_area_m2=.8, conditional_max_extent_m=2.).items():
        static.setdefault(key, default)
        if not np.isfinite(static[key]) or static[key] <= 0:
            raise ValueError('Static review thresholds must be finite and positive')
    if type(static['free_min_observations']) is not int or static['free_to_hit_ratio'] < 1:
        raise ValueError('Static review requires an integer observation count and free/hit ratio >= 1')
    return values


def _immutable_layer(values):
    return np.frombuffer(values.tobytes(order='C'), values.dtype).reshape(values.shape)


def map_evidence_shape(window):
    """Return array dimensions for a half-open window in full static-map indices."""
    if (not isinstance(window, (list, tuple)) or len(window) != 4
            or any(type(index) is not int for index in window)):
        raise ValueError('Invalid map evidence window')
    x0, y0, x1, y1 = window
    if not 0 <= x0 < x1 or not 0 <= y0 < y1:
        raise ValueError('Invalid map evidence window')
    return y1-y0, x1-x0


def map_evidence_window(metadata, layers):
    """Validate the row-major evidence layer and return its source raster indices."""
    if MAP_EVIDENCE_WINDOW not in metadata and MAP_EVIDENCE_LAYER not in layers:
        return None
    window = metadata.get(MAP_EVIDENCE_WINDOW)
    shape = map_evidence_shape(window)
    evidence = layers.get(MAP_EVIDENCE_LAYER)
    if evidence is None or evidence.shape != shape or evidence.dtype != np.uint8:
        raise ValueError('Map evidence layer disagrees with its window')
    return tuple(window)


@dataclass(frozen=True)
class GridSnapshot:
    """Array container shared by maps and views; metadata identifies the role."""
    metadata: dict
    layers: dict
    _binding_cache: object = field(default=None, compare=False, repr=False)

    def with_immutable_layers(self):
        """Detach layer storage so repeated binding checks can reuse the hashes."""
        return GridSnapshot(self.metadata, {name: _immutable_layer(values) for name, values in self.layers.items()})

    def save(self, path):
        path = Path(path)
        if path.exists():
            raise FileExistsError('Refusing to overwrite an environment snapshot')
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.saving.npz')
        try:
            with temporary.open('xb') as stream:
                np.savez_compressed(stream, metadata=np.asarray(json.dumps(self.metadata, allow_nan=False)), **self.layers)
            temporary.rename(path)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(data['metadata'].item())
            # NpzFile materializes each array; closing it does not invalidate them.
            layers = {key: _immutable_layer(data[key]) for key in data.files if key != 'metadata'}
        shape = tuple(metadata['shape'])
        if not layers or any(array.shape != shape for name, array in layers.items() if name != MAP_EVIDENCE_LAYER):
            raise ValueError('Map layer dimensions disagree with metadata')
        map_evidence_window(metadata, layers)
        return cls(metadata, layers)


def project_evidence(voxels, floor, support, origin, config, stamp, *, endpoints=None, candidates=None,
                     defer_derived=False, grid_origin=None, grid_offset=None):
    """Project offline voxel evidence, requiring full free collision columns."""
    height, width = floor.shape
    resolution = config['resolution']
    occupancy = np.full(floor.shape, -1, np.int8)
    observed = np.zeros(floor.shape, bool)
    seen = np.full(floor.shape, -np.inf, np.float64)
    top, bottom = np.full(floor.shape, -np.inf), np.full(floor.shape, np.inf)
    bins = int(np.ceil((config['max_height_m']-config['min_obstacle_height_m'])/resolution))+1
    free_columns = np.zeros((height*width, bins), bool)
    low, required = voxel_height_band(floor, resolution, config['min_obstacle_height_m'], config['max_height_m'])
    if len(voxels):
        cells = np.floor((voxels[:, :2]-(origin if grid_origin is None else grid_origin))/resolution).astype(int)
        if grid_offset is not None:cells -= grid_offset
        keep = (cells >= 0).all(axis=1) & (cells[:, 0] < width) & (cells[:, 1] < height)
        values, cells = voxels[keep], cells[keep]
        x, y = cells.T
        observed[y, x] = True
        # NumPy promotes a Python scalar to float32 when subtracting from a
        # float32 age array. Promote ages first, before restoring epoch seconds.
        np.maximum.at(seen, (y, x), stamp-values[:, 4].astype(np.float64))
        heights = values[:, 2]-floor[y, x]
        keys = np.rint(values[:, 2].astype(np.float64)/resolution-.5).astype(np.int64)
        zbin = keys-low[y, x]
        band = np.isfinite(floor[y, x]) & (zbin >= 0) & (zbin < required[y, x])
        hit = band & (values[:, 3] >= config['occupied_probability'])
        occupancy[y[hit], x[hit]] = 100
        np.maximum.at(top, (y[hit], x[hit]), heights[hit])
        np.minimum.at(bottom, (y[hit], x[hit]), heights[hit])
        free = band & (values[:, 3] <= config['free_probability'])
        free_columns[y[free]*width+x[free], zbin[free]] = True
    coverage = (free_columns.sum(axis=1).reshape(floor.shape)/np.maximum(1,required)).astype(np.float32)
    occupancy[(coverage >= config['free_vertical_coverage']) & support & (occupancy != 100)] = 0
    if endpoints is not None and len(endpoints):
        cells = np.floor((endpoints[:, :2]-(origin if grid_origin is None else grid_origin))/resolution).astype(int)
        if grid_offset is not None:cells -= grid_offset
        keep = (cells >= 0).all(axis=1) & (cells[:, 0] < width) & (cells[:, 1] < height)
        x, y = cells[keep].T
        heights = endpoints[keep, 2]-floor[y, x]
        hit = np.isfinite(heights)
        valid = heights[hit]
        hit[hit] = (valid >= config['min_obstacle_height_m']) & (valid <= config['max_height_m'])
        occupancy[y[hit], x[hit]] = 100
        np.maximum.at(top, (y[hit], x[hit]), heights[hit])
        np.minimum.at(bottom, (y[hit], x[hit]), heights[hit])
    top[~np.isfinite(top)], bottom[~np.isfinite(bottom)] = np.nan, np.nan
    if candidates is not None:
        # Retain thin final-map endpoints conservatively; dynamic cleanup is not implied.
        occupancy[candidates['occupancy'] == 100] = 100
        top = np.fmax(top, candidates['obstacle_max_z'])
        bottom = np.fmin(bottom, candidates['obstacle_min_z'])
        observed |= candidates['observed']
    if defer_derived:
        return dict(occupancy=occupancy, ground_z=floor.astype(np.float32), ground_support=support,
                    observed=observed, last_observed=seen, coverage=coverage,
                    obstacle_min_z=bottom.astype(np.float32), obstacle_max_z=top.astype(np.float32))
    return finish_evidence(occupancy, observed, seen, coverage, bottom, top, floor, support, resolution)


def view_distance_fields(occupancy, resolution):
    """Compute CPU distance fields and frontiers for exported geometry."""
    occupied = occupancy == 100
    clearance = distance_to_zero(~occupied)*resolution if occupied.any() else np.full(occupancy.shape, np.nan)
    clearance[occupancy == -1] = np.nan
    unknown_distance = distance_to_zero(np.pad(occupancy != -1, 1, constant_values=False))[1:-1, 1:-1]*resolution
    neighbors = cv2.dilate((occupancy == -1).astype(np.uint8), np.array([[0,1,0],[1,1,1],[0,1,0]], np.uint8))
    frontier = (occupancy == 0) & (neighbors != 0)
    frontier[[0, -1], :] = False; frontier[:, [0, -1]] = False
    return dict(clearance=clearance.astype(np.float32), unknown_distance=unknown_distance.astype(np.float32),
                frontier=frontier)


def finish_evidence(occupancy, observed, seen, coverage, bottom, top, floor, support, resolution):
    return dict(occupancy=occupancy, ground_z=floor.astype(np.float32), ground_support=support,
                observed=observed, last_observed=seen, coverage=coverage,
                obstacle_min_z=bottom.astype(np.float32), obstacle_max_z=top.astype(np.float32),
                **view_distance_fields(occupancy,resolution))
