"""Synthetic records in the earlier static support wire format."""
import hashlib

import numpy as np

from perception.environment.context import fingerprint
from perception.environment.layers import GridSnapshot, load_config
from perception.environment.navigation import static_floor_reference
from perception.environment.support import METHOD, region
from perception.environment.obstacle_memory import EXPIRY_LAYER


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
