"""Bounded rolling occupancy evidence and immutable observation snapshots."""
from collections import OrderedDict
from dataclasses import dataclass, field
import copy
import json
from pathlib import Path

import numpy as np
import cv2

from perception.detection_tracking.inference.geometry import validate_transform
from .geometry import shift_array, nearest_support, distance_to_zero, voxel_height_band
from .occupancy import UNCONFIRMED_HIT, OccupancyTree
from .dynamic import people_boxes, person_points
from .ground import GroundTracker
from .near_field import NearFieldFreeMemory
from .obstacle_memory import OBSTACLE_TIMING_DEFAULTS, ObstacleMemory, apply_confirmed_ground_drops, apply_obstacle_memory


STATIC_FILTER_MODES = ('geometric', 'none')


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
    if type(values.get('hit_invalidates_free',False)) is not bool:
        raise ValueError('hit_invalidates_free must be boolean')
    near=values.setdefault('near_field',dict(enabled=False))
    if not isinstance(near,dict) or type(near.get('enabled')) is not bool:
        raise ValueError('near_field.enabled must be boolean')
    if near['enabled']:
        NearFieldFreeMemory(values,{k:v for k,v in near.items() if k!='enabled'})
    values.setdefault('obstacle_ttl_s', values['voxel_ttl_s'])
    if not np.isfinite(values['obstacle_ttl_s']) or not 0 < values['obstacle_ttl_s'] <= values['voxel_ttl_s']:
        raise ValueError('Obstacle lifetime must be positive and no longer than evidence retention')
    for name,default in OBSTACLE_TIMING_DEFAULTS.items():
        value=values.setdefault(name,default)
        if not np.isfinite(value) or value <= 0:
            raise ValueError(name+' must be positive')
    compute = values.setdefault('compute',{})
    compute.setdefault('backend','cuda')
    compute.setdefault('device',0)
    if compute['backend'] not in ('cpu','cuda') or type(compute['device']) is not int or compute['device']<0:
        raise ValueError('Environment compute requires cpu/cuda and a nonnegative visible device')
    ground=values.setdefault('ground_tracking',dict(enabled=False))
    if type(ground['enabled']) is not bool:raise ValueError('Ground tracking enabled must be boolean')
    if near['enabled'] and not ground['enabled']:
        raise ValueError('Near-field history requires the tracked ground plane')
    if ground['enabled']:
        for key,default in GroundTracker.DEFAULTS.items():ground.setdefault(key,default)
        if any(not np.isfinite(ground[k]) or ground[k]<=0 for k in
               ('min_span_m','max_height_mad_m','height_tolerance_m','search_band_m',
                'support_cell_m','max_cell_vertical_span_m','max_low_support_error_m','max_extrapolation_error_m')):
            raise ValueError('Invalid ground tracking distances')
        if any(type(ground[k]) is not int or ground[k]<1 for k in ('min_observations','min_inliers','reacquire_observations')):
            raise ValueError('Invalid ground tracking counts')
    positive = ['resolution','window_m','max_height_m','voxel_ttl_s','max_range_m','max_rays',
                'max_voxels','update_hz','ground_fit_radius_m','ground_min_points',
                'ground_support_radius_m','pose_wait_s','snapshot_cache_size']
    positive += ['max_origin_interpolation_gap_s','association_max_age_s','association_confirm_matches']
    if any(not np.isfinite(values[k]) or values[k] <= 0 for k in positive):
        raise ValueError('Environment sizes and budgets must be finite and positive')
    for key in ('max_rays','max_voxels','ground_min_points','snapshot_cache_size','association_confirm_matches'):
        if not isinstance(values[key],int) or isinstance(values[key],bool):
            raise ValueError('Environment count budgets must be integers: '+key)
    if not 0 < values['free_vertical_coverage'] <= 1 or not 0 < values['free_probability'] < .5 < values['occupied_probability'] < 1:
        raise ValueError('Invalid occupancy/coverage thresholds')
    if values['max_height_m'] <= values['min_obstacle_height_m'] or values['window_m']/values['resolution'] > 600:
        raise ValueError('Invalid collision height or grid budget')
    if not isinstance(values['output_topic'],str) or not values['output_topic'].startswith('/'):
        raise ValueError('Environment output_topic must be an explicit absolute ROS namespace')
    dynamic = values.get('dynamic')
    if dynamic is not None:
        dynamic.setdefault('object_radius_limit_m',.55)
        dynamic.setdefault('edge_growth_m',0.)
        dynamic.setdefault('prediction_mask_hold_s',0.)
        for name in ('max_people_age_s', 'wait_s', 'padding_m', 'max_radius_m', 'seed_distance_m',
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
        if not layers or any(array.shape != shape for array in layers.values()):
            raise ValueError('Map layer dimensions disagree with metadata')
        return cls(metadata, layers)


def project_evidence(voxels, floor, support, origin, config, stamp, *, endpoints=None, candidates=None,
                     defer_derived=False, grid_origin=None, grid_offset=None):
    """Shared local/static projection: free evidence must cover the collision column."""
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


def obstacle_endpoints(points, eligible, floor, origin, config, *, fallback_plane=None):
    """Locate the current scan's obstacle endpoints and their rolling grid cells."""
    ij = np.floor((points[:, :2]-origin)/config['resolution']).astype(np.intp)
    if floor is None:
        selected = np.flatnonzero(eligible)
    else:
        inside = ((ij >= 0) & (ij < np.asarray(floor.shape[::-1]))).all(axis=1)
        selected = np.flatnonzero(eligible & inside)
    x, y = ij[selected].T
    points = points[selected]
    z = np.full(len(points), np.nan) if floor is None else floor[y, x].astype(np.float64)
    if fallback_plane is not None:
        plane = np.asarray(fallback_plane)
        missing = ~np.isfinite(z)
        z[missing] = points[missing, :2] @ plane[:2] + plane[2]
    height = points[:, 2]-z
    obstacle = (height >= config['min_obstacle_height_m']) & (height <= config['max_height_m'])
    return selected[obstacle], y[obstacle], x[obstacle]


def view_distance_fields(occupancy, resolution):
    """Common exact CPU distance fields and boundary rules for both native backends."""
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


class LocalEnvironmentMap:
    """Maintain a rolling map of current local evidence in the continuous odom frame."""
    def __init__(self, config=None, tree_factory=OccupancyTree):
        self.config = copy.deepcopy(config or load_config())
        validate_current_policy(self.config)
        compute = self.config.get('compute', {})
        self.tree_factory = (lambda resolution: OccupancyTree(resolution,
            backend=compute.get('backend','cuda'), device=compute.get('device',0))) if tree_factory is OccupancyTree else tree_factory
        self.tree = None
        self.support_observation = None
        self.identity, self.last_stamp, self.last_pose = None, None, None
        self.frame=None
        self.ground_z = self.ground_seen = self.ground_trusted = self.origin = None
        self.obstacles = ObstacleMemory()
        self.obstacle_timing = {k:self.config.get(k,v) for k,v in OBSTACLE_TIMING_DEFAULTS.items()}
        self.snapshots = OrderedDict()
        self.revision = 0
        self.ground_tracker=GroundTracker(self.config.get('ground_tracking',dict(enabled=False)))
        self.ground_conflicts=None;self.ground_global_suspended=False
        reach=min(int(np.ceil(self.config['window_m']/self.config['resolution']))-1,
            int(np.ceil(self.config['ground_support_radius_m']/self.config['resolution'])))
        y,x=np.mgrid[-reach:reach+1,-reach:reach+1]
        self.ground_conflict_kernel=(np.hypot(x,y)*self.config['resolution']<=self.config['ground_support_radius_m']).astype(np.uint8)
        self.near_field=self._new_near_field()
        if self.near_field and not self.config.get('ground_tracking',{}).get('enabled'):
            raise ValueError('Near-field history requires tracked plane ground')
        if compute.get('backend','cuda') == 'cuda':
            # Fail before announcing the node ready, not in the first live frame.
            self.tree = self.tree_factory(self.config['resolution'])

    def close(self):
        if self.tree is not None:
            self.tree.close()
            self.tree = None

    def _new_near_field(self):
        settings=self.config.get('near_field',{})
        return NearFieldFreeMemory(self.config,{k:v for k,v in settings.items() if k!='enabled'}) if settings.get('enabled') else None

    def reset(self):
        self.close()
        self.support_observation=None
        self.snapshots.clear()
        self.ground_z = self.ground_seen = self.ground_trusted = self.origin = None
        self.obstacles = ObstacleMemory()
        self.last_stamp = self.last_pose = None
        self.identity=None;self.frame=None
        self.ground_tracker=GroundTracker(self.config.get('ground_tracking',dict(enabled=False)))
        self.ground_conflicts=None;self.ground_global_suspended=False
        self.near_field=self._new_near_field()

    def _plane_ground(self,world,sensor,origin,size,stamp):
        config=self.config;resolution=config['resolution']
        if self.origin is None:
            self.ground_z = np.full((size,size), np.nan, dtype=np.float32)
            self.ground_seen = np.full((size,size), -np.inf, dtype=np.float64)
            self.ground_trusted = np.zeros((size,size), dtype=bool)
            self.ground_conflicts=np.zeros((size,size),bool)
            self.ground_conflict_heights=np.full((size,size),np.nan,np.float32)
            self.ground_drop_count=np.zeros((size,size),np.uint8)
            self.ground_drop_stamp=np.full((size,size),-np.inf)
            self.ground_drop_z=np.full((size,size),np.nan,np.float32)
        else:
            dx, dy = np.rint((self.origin-origin)/resolution).astype(int)
            if dx or dy:
                self.ground_z = shift_array(self.ground_z,dx,dy,np.nan)
                self.ground_seen = shift_array(self.ground_seen,dx,dy,-np.inf)
                self.ground_trusted = shift_array(self.ground_trusted,dx,dy,False)
                self.ground_conflicts=shift_array(self.ground_conflicts,dx,dy,False)
                self.ground_conflict_heights=shift_array(self.ground_conflict_heights,dx,dy,np.nan)
                self.ground_drop_count=shift_array(self.ground_drop_count,dx,dy,0)
                self.ground_drop_stamp=shift_array(self.ground_drop_stamp,dx,dy,-np.inf)
                self.ground_drop_z=shift_array(self.ground_drop_z,dx,dy,np.nan)
        was_pending=self.ground_tracker.history_suspended
        plane,status = self.ground_tracker.fit(world,sensor,config)
        tracked=status['status']!='disabled'
        live = (stamp-self.ground_seen <= config['voxel_ttl_s']) & np.isfinite(self.ground_z)
        trusted = live & self.ground_trusted
        observations=[]
        history_cells=None
        for observed,verified in ((self.ground_tracker.observed_ground,True),(self.ground_tracker.floor_samples,False)):
            if observed is None or not len(observed):continue
            ij=np.floor((observed[:,:2]-origin)/resolution).astype(int)
            inside=((ij>=0)&(ij<size)).all(1)
            ij,observed=ij[inside],observed[inside]
            observations.append((ij,observed,verified))
            if verified:history_cells=ij
        comparison_cells=[ij for ij,_,_ in observations]
        pending_window=max(.25,2./config['update_hz'])
        if plane is not None:
            # Plane-consistent returns outside the spatial fit remain eligible
            # for occupancy projection. Only fit inliers seed conflict history.
            ground = np.abs(world[:,2]-(np.c_[world[:,:2],np.ones(len(world))] @ plane)) <= config['ground_tolerance_m']
            ground_points=world[ground]
            ij=np.floor((ground_points[:,:2]-origin)/resolution).astype(int)
            inside=((ij>=0)&(ij<size)).all(1)
            projection_cells,projection_z=ij[inside],ground_points[inside,2]
            if tracked:
                current_trusted=np.zeros((size,size),bool)
                if history_cells is not None:
                    x,y=history_cells.T
                    current_trusted[y,x]=True
                x,y=projection_cells.T
                weak=~current_trusted[y,x]
                projection_cells,projection_z=projection_cells[weak],projection_z[weak]
                comparison_cells.append(projection_cells)
        if comparison_cells:
            cells=np.concatenate(comparison_cells,axis=0)
            x,y=cells.T
            old_heights,_=self._ground_support(trusted,cells=(y,x))
            has_reference=self.ground_conflicts[y,x] | (stamp-self.ground_drop_stamp[y,x]<=pending_window)
            references=np.where(has_reference,self.ground_conflict_heights[y,x],old_heights)
        compared=0;localized=False
        offset=0
        low_ground=np.full((size,size),np.inf,np.float32)
        unverified_low=np.zeros((size,size),bool)
        agrees=np.zeros((size,size),bool)
        for ij,observed,verified in observations:
            x,y=ij.T
            rows=slice(offset,offset+len(ij))
            reference=references[rows]
            offset+=len(ij)
            known=np.isfinite(reference)
            if verified:
                compared=int(known.sum())
                if compared>=3:
                    localized=bool(np.ptp(observed[known,:2],axis=0).min()>=config['ground_tracking']['min_span_m'])
            x,y=x[known],y[known];reference=reference[known];difference=observed[known,2]-reference
            # Only a new trustworthy observation releases a conflict. A missing
            # scan, timeout or rejected plane leaves the original mark intact.
            if verified and plane is not None:
                same=np.abs(difference)<=config['ground_tolerance_m']
                agrees[y[same],x[same]]=True
            lower=difference < -config['ground_tracking']['height_tolerance_m']
            if not verified:
                # Low sampling candidates can veto this cell for this scan
                # even when fitting failed. Only verified ground can vote.
                unverified_low[y[lower],x[lower]]=True
                continue
            new=lower&~has_reference[rows][known]
            self.ground_conflict_heights[y[new],x[new]]=reference[new]
            np.minimum.at(low_ground,(y[lower],x[lower]),observed[known,2][lower])
        lower_now=np.isfinite(low_ground)
        agrees &= ~(lower_now|unverified_low)
        self.ground_conflicts[agrees]=False
        self.ground_drop_count[agrees]=0
        self.ground_drop_stamp[agrees]=-np.inf
        y,x=np.nonzero(lower_now & ~self.ground_conflicts)
        consistent=(stamp-self.ground_drop_stamp[y,x]<=pending_window)&(
            abs(low_ground[y,x]-self.ground_drop_z[y,x])<=config['ground_tolerance_m'])
        # Count distinct scans rather than repeated endpoints in the same cell.
        self.ground_drop_count[y,x]=np.where(consistent,np.minimum(self.ground_drop_count[y,x],2)+1,1)
        self.ground_drop_stamp[y,x]=stamp
        self.ground_drop_z[y,x]=low_ground[y,x]
        confirmed=self.ground_drop_count[y,x]>=3
        self.ground_conflicts[y[confirmed],x[confirmed]]=True
        pending=bool(status.get('history_suspended'))
        if pending and not was_pending:self.ground_global_suspended=not localized
        elif not pending and plane is not None:self.ground_global_suspended=False
        if status.get('clear_ground_history'):
            self.ground_z.fill(np.nan);self.ground_seen.fill(-np.inf)
            self.ground_trusted.fill(False)
            # Confirming another plane does not prove an observed drop became
            # traversable. Keep its old height until it is actually reobserved.
            self.ground_global_suspended=False
            if self.near_field:self.near_field.reset()
        if self.ground_global_suspended:
            blocked=np.ones((size,size),bool)
        else:blocked=np.zeros((size,size),bool)
        if not self.ground_global_suspended:
            pending_cells=stamp-self.ground_drop_stamp<=pending_window
            seeds=self.ground_conflicts|pending_cells
            if seeds.any():
                blocked=cv2.dilate(seeds.astype(np.uint8),self.ground_conflict_kernel).astype(bool)
                blocked[agrees]=False
            blocked|=unverified_low
        if plane is not None:
            x,y=projection_cells.T
            if tracked:
                # A lower weak return can veto projection for this scan, but
                # cannot replace live trusted data or latch a conflict.
                lower=projection_z < old_heights[offset:]-config['ground_tracking']['height_tolerance_m']
                blocked[y[lower],x[lower]]=True
                writable=~trusted[y,x]&~blocked[y,x]
                x,y,projection_z=x[writable],y[writable],projection_z[writable]
            self.ground_z[y,x],self.ground_seen[y,x]=projection_z,stamp
            self.ground_trusted[y,x]=False
            if history_cells is not None:
                # Evaluate the plane at each observed cell's center, giving
                # all inliers in one cell the same stored height.
                x,y=history_cells.T
                kept=~blocked[y,x]
                x,y=x[kept],y[kept]
                history_cells=history_cells[kept]
                centers=origin+(history_cells+.5)*resolution
                self.ground_z[y,x]=centers @ plane[:2] + plane[2]
                self.ground_seen[y,x]=stamp
                self.ground_trusted[y,x]=True
            live = (stamp-self.ground_seen <= config['voxel_ttl_s']) & np.isfinite(self.ground_z)
        floor,support=self._ground_support(live)
        support&=~blocked
        self.ground_conflict_view=blocked
        status.update(reference_pending=pending,history_suspended=self.ground_global_suspended,
            history_suspension_scope='global' if self.ground_global_suspended else 'local' if blocked.any() else 'none',
            ground_conflict_cells=int(blocked.sum()),ground_conflict_seeds=int(self.ground_conflicts.sum()),
            compared_ground_points=compared)
        return floor,support,status

    def _ground_support(self,supported,*,cells=None):
        config=self.config
        if supported.any() and (cells is None or len(cells[0])):
            distances, nearest = nearest_support(supported,cells=cells)
            support = distances*config['resolution'] <= config['ground_support_radius_m']
            floor = self.ground_z[nearest]
            floor[~support] = np.nan
        else:
            shape = self.ground_z.shape if cells is None else cells[0].shape
            support, floor = np.zeros(shape,bool), np.full(shape,np.nan,np.float32)
        return floor,support

    def update(self, points, transform, stamp, identity, *, frame='odom', association=None,
               scan_duration=None, ray_origins=None, people=None, clock_domain=None, device=None, metrics=None,
               localization_source=None,sensor_frame=None,static_asset=None,include_host_obstacle_hits=False):
        """Update the map and optionally include the current hit raster in the host snapshot.

        With a static asset, direct device callers read the host raster from
        support_observation for the same completed scan.
        """
        if include_host_obstacle_hits and device is not None:
            raise ValueError('The current obstacle hit layer requires a host snapshot')
        config = self.config
        if not np.isfinite(stamp):
            raise ValueError('Environment observation time must be finite')
        transform = validate_transform(transform)
        if identity != self.identity or frame!=self.frame:
            self.reset()
            self.identity = identity
            self.frame=frame
        if self.last_stamp is not None and stamp <= self.last_stamp:
            raise ValueError('Out-of-order environment observation; reset the session explicitly')
        points = np.asarray(points, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError('Expected Nx3 sensor points')
        finite = np.isfinite(points).all(axis=1)
        if ray_origins is not None:
            ray_origins = np.asarray(ray_origins,dtype=np.float32)
            if ray_origins.shape != points.shape or not np.isfinite(ray_origins).all():
                raise ValueError('Invalid per-point ray origins')
            ray_origins = ray_origins[finite]
        points = points[finite]
        world = points @ transform[:3,:3].T + transform[:3,3]
        sensor = transform[:3,3]
        resolution = config['resolution']
        size = int(np.ceil(config['window_m']/resolution))
        origin = np.floor((sensor[:2]-size*resolution/2)/resolution)*resolution
        floor,support,ground_status=self._plane_ground(world,sensor,origin,size,stamp)
        self.origin = origin
        # A single origin is an explicit, bounded approximation. No first-scan or long-gap rays.
        rays = ray_origins is not None
        if not rays and self.last_pose is not None and scan_duration is not None:
            dt = stamp-self.last_stamp
            if 0 < scan_duration <= dt*1.25 and dt <= .5:
                translation = np.linalg.norm(sensor-self.last_pose[:3,3])*scan_duration/dt
                # Endpoints are already deskewed: rotation does not move their ray origin.
                rays = translation <= config['max_scan_translation_m']
        if self.tree is None:
            self.tree = self.tree_factory(resolution)
        bounds = [*origin, sensor[2]-config['ground_max_below_sensor_m']-.5,
                  *(origin+size*resolution), sensor[2]+config['max_height_m']+.5]
        person_status = dict(status='disabled')
        owners=np.full(len(world),-1,np.int32);objects=None
        transient = np.zeros(len(world), bool)
        if config.get('dynamic', {}).get('enabled'):
            same_frame = (people is not None and abs(people['stamp_s']-stamp)<1e-6
                          and 'session_id' in people and 'generation' in people)
            boxes, person_status = people_boxes(people, stamp, identity, frame, config['dynamic'], clock_domain=clock_domain,
                                               allow_recent_predictions=same_frame and static_asset is not None)
            if (same_frame and person_status['status']=='valid'
                    and all(key is not None for key in person_status['track_ids'])):
                from .person_objects import extract_current_owners,ownership_record,static_edge_permission
                plane=ground_status.get('plane_world') if ground_status.get('status')=='tracked' else None
                edge_allowed = None
                predicted = np.asarray(person_status.get('predicted_boxes', np.zeros(len(boxes), bool)), dtype=bool)
                if (boxes.size and plane is not None and static_asset is not None
                        and (config['dynamic'].get('edge_growth_m') or predicted.any())):
                    from .navigation import association_reason
                    current = GridSnapshot(dict(stamp_s=stamp, geometry_status='OBSERVED', association=association or {},
                                                session_id=identity[0],generation=identity[1],frame_id=frame), {})
                    if association_reason(current,static_asset,config['association_max_age_s']) is None:
                        map_from_local = np.asarray(association['map_from_local'])
                        def edge_allowed(points, ground):
                            return static_edge_permission(static_asset.snapshot,map_from_local,stamp,points,ground)
                owners=extract_current_owners(world,boxes,predicted,config,sensor,plane,edge_allowed)
                transient=owners>=0
                if transient.any():
                    objects=ownership_record(world,owners,boxes,person_status['track_ids'],people,stamp,identity,frame,
                                             current_only=predicted)
            else:
                predicted = person_status.get('predicted_boxes')
                if predicted is not None:
                    boxes = boxes[~np.asarray(predicted, dtype=bool)]
                transient = person_points(world, boxes, floor, origin, config)
            person_status.update(masked_points=int(transient.sum()), transient_ttl_s=config['dynamic']['transient_ttl_s'])
        hit_mask = transient.astype(np.uint8)
        fallback_plane = ground_status.get('plane_world') if ground_status.get('status') == 'tracked' else None
        endpoints, y, x = obstacle_endpoints(world, ~transient, floor, origin, config, fallback_plane=fallback_plane)
        cells, point_cells = np.unique(y*size+x,return_inverse=True)
        y,x = np.divmod(cells,size)
        timing = self.obstacle_timing
        self.obstacles.align(origin,floor.shape,resolution)
        unconfirmed = self.obstacles.unconfirmed(y,x,stamp,timing['obstacle_confirmation_window_s'])
        ray_support = support
        if self.ground_conflict_view is not None:
            ray_support = support & ~self.ground_conflict_view
        if ground_status.get('history_suspended'):
            ray_support = np.zeros_like(support)

        hit_mask[endpoints[unconfirmed[point_cells]]] = UNCONFIRMED_HIT
        short_ttl = config.get('dynamic', {}).get('transient_ttl_s', .2)
        count = self.tree.update(world,sensor,bounds,stamp,config,rays=rays,ray_origins=ray_origins,read=False,
                                 transient_mask=hit_mask,transient_ttl=short_ttl,omit_transient=objects is not None)
        # Commit one actual vote per cell only after the occupancy update succeeds.
        self.obstacles.observe(y,x,stamp,max_gap=timing['long_obstacle_max_gap_s'],
            min_span=timing['long_obstacle_min_span_s'],hold=timing['long_obstacle_hold_s'])
        cleared = self.obstacles.clear_observed(self.tree,floor,ray_support,origin,config,stamp,
            confirmation_window_s=timing['obstacle_confirmation_window_s'],metrics=metrics) if rays else None
        projection = self.obstacles.projection()
        if metrics is not None and self.tree.backend=='cuda':
            metrics.transfer('h2d',world.astype(np.float32,copy=False).nbytes+
                (0 if ray_origins is None else ray_origins.nbytes)+
                hit_mask.nbytes,'environment_evidence')
            metrics.transfer('d2h',4,'environment_voxel_count')
        self.revision += 1
        metadata = dict(entity_type='map',map_type='local_environment_map',snapshot_id='%s:%s:%d' % (*identity,self.revision), stamp_s=float(stamp),
                        frame_id=frame, session_id=identity[0], generation=identity[1],
                        resolution=resolution, origin_xy=origin.tolist(), shape=[size,size],
                        world_from_lidar=transform.tolist(), association=association or {},
                        rays_used=bool(rays), ray_origin_model=('pose_interpolated_origins' if ray_origins is not None
                            else 'bounded_scan_end_approximation' if rays else 'hits_only'),
                        scan_duration_s=scan_duration, voxel_count=count,
                        evidence_retention_s=config['voxel_ttl_s'],
                        obstacle_retention_s=config.get('obstacle_ttl_s',config['voxel_ttl_s']),
                        free_vertical_coverage_required=config['free_vertical_coverage'],
                        geometry_status='OBSERVED' if support.any() else 'GROUND_UNAVAILABLE')
        metadata['compute_backend'] = self.config.get('compute',{}).get('backend','cuda')
        if localization_source is not None:metadata['localization_source']=localization_source
        if sensor_frame is not None:metadata['sensor_frame']=sensor_frame
        metadata['ground_tracking'] = ground_status
        metadata['dynamic_filter'] = person_status
        metadata['unconfirmed_obstacle_points'] = int(unconfirmed[point_cells].sum())
        if objects is not None:metadata['person_objects']=objects
        self.support_observation = dict(stamp_s=float(stamp),identity=(*identity,frame),
            endpoints=np.ascontiguousarray(world,np.float64),
            transient_mask=(hit_mask != 0).astype(np.uint8),
            person_owner=owners)
        if cleared is not None and cleared.any():
            cleared.flags.writeable = False
            self.support_observation['cleared_obstacle_cells'] = cleared
        backend=self.config.get('compute',{}).get('backend','cuda')
        metadata['hit_invalidates_free']=config.get('hit_invalidates_free',False)
        metadata['compute_components']=dict(occupancy=backend,projection=backend,distance_fields=backend,
            near_field=backend if self.near_field else 'disabled',ground_fit='cpu',ground_support='cpu',people_mask='cpu')
        remaining=owners<0;view_points=world[remaining]
        view_mask=hit_mask[remaining]
        if static_asset is not None or include_host_obstacle_hits:
            hits = np.zeros(floor.shape, dtype=bool)
            hits[y,x] = True
            hits.flags.writeable = False
            self.support_observation['current_obstacle_hits'] = hits
        if static_asset is not None:
            # Same rolling lattice and ground heights as the current hit raster.
            floor.flags.writeable = False
            self.support_observation['ground_z'] = floor
        drop_dates=(np.where(self.ground_conflicts,self.ground_drop_stamp,-np.inf)
                    if self.ground_conflicts is not None and self.ground_conflicts.any() else None)
        layers = self.tree.project(floor,support,origin,config,stamp,endpoints=view_points,
            view_metadata=metadata,near_field=self.near_field if backend=='cuda' else None,
            transient_mask=view_mask,device=device,metrics=metrics,ground_conflict=self.ground_conflict_view,
            obstacle_projection=projection if backend=='cuda' else None,confirmed_drop_dates=drop_dates)
        if projection is not None and backend=='cuda':
            self.obstacles.clear(self.tree.obstacle_fresh_free)
        if self.near_field and backend=='cuda':
            metadata.update(snapshot_id=metadata['snapshot_id']+':near_field:'+self.near_field.binding,
                            near_field_memory=self.tree.view_metadata)
        if device is not None:
            from .device import DeviceGridSnapshot
            if backend!='cuda':raise ValueError('Device snapshots require CUDA')
            snapshot=DeviceGridSnapshot.seal(metadata,layers)
            self.snapshots[metadata['snapshot_id']]=snapshot
            while len(self.snapshots)>config['snapshot_cache_size']:self.snapshots.popitem(last=False)
            self.last_stamp,self.last_pose=stamp,transform
            return snapshot
        snapshot=GridSnapshot(metadata,layers)
        if self.near_field and backend=='cpu':
            snapshot=self.near_field.update(snapshot,view_points,transient_mask=view_mask,
                person_only=getattr(self.tree,'person_only',None))
        if backend=='cpu' and (projection is not None or drop_dates is not None):
            updated = {key:value.copy() for key,value in snapshot.layers.items()}
            if projection is not None:
                free_ray_columns = self.tree.free_ray_columns(projection[2],projection[3],floor,ray_support,origin,config)
                fresh_free = apply_obstacle_memory(updated,projection,free_ray_columns)
                self.obstacles.clear(fresh_free)
            if drop_dates is not None:
                apply_confirmed_ground_drops(updated,drop_dates)
            updated.update(view_distance_fields(updated['occupancy'],resolution))
            snapshot = GridSnapshot(snapshot.metadata,updated)
        if 'person_background_free' in snapshot.layers:
            snapshot.metadata['dynamic_navigation']=dict(policy='exclusive_person_on_certified_historical_free',
                eligible_cells=int(snapshot.layers['person_background_free'].sum()),current_occupancy_preserved=True)
        if include_host_obstacle_hits:
            snapshot.layers['current_obstacle_hits'] = self.support_observation['current_obstacle_hits']
        metadata,layers=snapshot.metadata,snapshot.layers
        for array in layers.values():
            array.flags.writeable = False
        self.snapshots[metadata['snapshot_id']] = snapshot
        while len(self.snapshots)>config['snapshot_cache_size']:
            self.snapshots.popitem(last=False)
        self.last_stamp, self.last_pose = stamp,transform
        return snapshot

    def get_snapshot(self, ident):
        return self.snapshots[ident]
