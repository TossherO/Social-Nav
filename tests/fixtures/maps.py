"""Prior maps and synthetic observations for navigation map tests."""

import hashlib

import numpy as np

from perception.environment.context import fingerprint
from perception.environment.layers import GridSnapshot, finish_evidence, load_config
from perception.environment.navigation import static_floor_reference
from perception.environment.obstacle_memory import EXPIRY_LAYER
from perception.environment.scene import assemble_scene
from perception.environment.support import METHOD, region

from tests.fixtures.navigation import asset, grid


def evidence(cells, stamp=10., generation=0):
    shape=cells.shape; floor=np.zeros(shape,np.float32); nan=np.full(shape,np.nan)
    layers=finish_evidence(cells.copy(),cells!=-1,np.full(shape,stamp),
        (cells==0).astype(np.float32),nan.copy(),nan.copy(),floor,np.ones(shape,bool),.1)
    pose=np.eye(4);pose[:2,3]=[2.,2.]
    return GridSnapshot(dict(snapshot_id='local:'+str(stamp),session_id='test',generation=generation,
        stamp_s=stamp,resolution=.1,origin_xy=[0.,0.],shape=list(shape),world_from_lidar=pose.tolist(),frame_id='odom'),layers)


def prior_asset(cells=None):
    prior = asset(cells)
    prior.snapshot.layers['last_observed'] = np.full((60, 60), 1., np.float64)
    prior.snapshot.layers['ground_z'] = np.full((60, 60), -.85, np.float32)
    prior.snapshot.layers['ground_support'] = np.ones((60, 60), bool)
    return prior


def observation(cells=None, *, stamp=10., origin=(0., 0.), changes=None, historical=False):
    raw = grid(cells)
    raw.metadata.update(stamp_s=stamp, origin_xy=list(origin), snapshot_id='local:'+str(stamp),
        ground_tracking=dict(status='tracked', plane_world=[0., 0., -.85]),
        association=dict(valid=True, status='PRIOR_ASSOCIATED', map_id='map-a', map_frame='map',
            local_frame='odom', local_session_id='test', local_generation=0, stamp_s=stamp,
            measurement_stamp_s=stamp-.1, map_from_local=np.eye(4).tolist(),
            association_session='association', association_generation=0))
    raw.metadata['association'].update(changes or {})
    shape = raw.layers['occupancy'].shape
    raw.layers.update(ground_support=np.ones(shape, bool), coverage=np.ones(shape, np.float32),
        last_observed=np.full(shape, stamp, np.float64), near_field_free=np.full(shape, historical, bool),
        ground_z=np.full(shape,-.85,np.float32))
    return raw


def scene(snapshot, *, clock_domain='synthetic'):
    return assemble_scene(snapshot, clock_domain=clock_domain, settings=load_config()['scene'])


def historical_support(raw, asset, *, replay_fixed_map=False, extra_hits=()):
    """Make an aligned-grid record without running the retired online mapper."""
    config = load_config()
    meta = raw.metadata
    stamp = meta['stamp_s']
    association = meta['association']
    radius = 3.5
    height_band = [config['min_obstacle_height_m'], config['max_height_m']]
    sensor_band = [config['ground_min_below_sensor_m'], config['ground_max_below_sensor_m']]
    floor = static_floor_reference(raw, asset.snapshot, np.asarray(association['map_from_local']),
                                   radius, sensor_band, replay_fixed_map=replay_fixed_map)
    if floor is None:
        return raw
    cells = raw.layers['occupancy']
    prior = asset.snapshot.layers
    dates = prior['last_observed']
    static_free = ((cells == -1) & (prior['occupancy'] == 0) & np.isfinite(dates) &
                   region(meta, radius))
    if not replay_fixed_map:
        static_free &= dates <= stamp
    occupancy = cells.copy()
    source = np.where(cells == 0, 1, np.where(cells == 100, 2, 0)).astype(np.uint8)
    times = np.where(cells == -1, np.nan, raw.layers['last_observed'])
    occupancy[static_free] = 0
    source[static_free] = 3
    times[static_free] = dates[static_free]
    for y, x in extra_hits:
        occupancy[y, x] = 100
        source[y, x] = 10
        times[y, x] = stamp
    proof = dict(method=METHOD, source_snapshot_id=meta['snapshot_id'], as_of=stamp,
                 association_binding=fingerprint(association), max_association_age_s=config['association_max_age_s'],
                 radius_m=radius, height_band=height_band, sensor_height_band_m=sensor_band,
                 ground_tolerance_m=.20, floor_reference=floor, obstacle_retention_s=config['obstacle_ttl_s'],
                 person_retention_s=config['dynamic']['transient_ttl_s'], allow_manual_free=True,
                 static_free_baseline=True, static_map={k: asset.manifest[k] for k in ('snapshot_id','layers_sha256')})
    if replay_fixed_map:
        proof['replay_fixed_map'] = True
    layers = dict(raw.layers, navigation_occupancy=occupancy,
                  navigation_source=source, navigation_source_stamp=times)
    proof['raw_occupancy_sha256'] = hashlib.sha256(cells.tobytes()).hexdigest()
    for name, key in (('ground_conflict', 'ground_conflict_sha256'), (EXPIRY_LAYER, 'obstacle_expiry_sha256')):
        if name in layers:
            proof[key] = hashlib.sha256(layers[name].tobytes()).hexdigest()
    return GridSnapshot(dict(meta, navigation_fusion=proof), layers)
