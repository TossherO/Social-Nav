"""Validate static support layers saved by the earlier local mapper."""
import hashlib
import numpy as np
from .obstacle_memory import EXPIRY_LAYER

from .context import fingerprint
from .layers import GridSnapshot
from .navigation import NAVIGATION_DTYPES, association_reason, prior_floor, static_floor_reference, static_support

METHOD = 'static_background_support'


def region(metadata, radius):
    height, width = metadata['shape']
    r = metadata['resolution']
    origin_x, origin_y = metadata['origin_xy']
    sensor_x, sensor_y = np.asarray(metadata['world_from_lidar'])[:2, 3]
    x = np.abs((np.arange(width)+.5)*r+origin_x-sensor_x)+r/2
    y = np.abs((np.arange(height)+.5)*r+origin_y-sensor_y)+r/2
    return x[None, :]**2+y[:, None]**2 <= radius**2


def verify(scene, *, now=None, asset=None, check_asset=False):
    """Independent CPU recheck, including overlap, original times and floor ID."""
    raw=scene.geometry;m=raw.metadata;p=m['navigation_fusion'];l=raw.layers;cells=l['occupancy'];stamp=scene.record['as_of']
    replay_fixed_map='replay_fixed_map' in p
    if replay_fixed_map and (p['replay_fixed_map'] is not True or scene.record.get('clock_domain')!='runtime_bag'):
        raise ValueError('navigation_fixed_map_replay_policy_mismatch')
    if (any(k not in l or l[k].dtype!=dtype or l[k].shape!=cells.shape for k,dtype in NAVIGATION_DTYPES.items()) or
            p['source_snapshot_id']!=m['snapshot_id'] or p['as_of']!=stamp or
            p['association_binding']!=fingerprint(m.get('association',{})) or
            p['raw_occupancy_sha256']!=hashlib.sha256(cells.tobytes()).hexdigest()):
        raise ValueError('Navigation support source mismatch')
    nav,source,times=(l[k] for k in NAVIGATION_DTYPES)
    baseline=p.get('static_free_baseline',False)
    if type(baseline) is not bool:
        raise ValueError('Invalid static free baseline policy')
    if EXPIRY_LAYER in l or 'obstacle_expiry_sha256' in p:
        pending=l.get(EXPIRY_LAYER)
        if (pending is None or pending.dtype!=bool or pending.shape!=cells.shape or
                hashlib.sha256(pending.tobytes()).hexdigest()!=p.get('obstacle_expiry_sha256') or
                np.any(pending&(cells!=-1)) or (not baseline and np.any(pending&(nav!=-1))) or
                (baseline and np.any(pending&(nav==100)&(times!=stamp)))):
            raise ValueError('Navigation support violates obstacle expiry')
    if 'ground_conflict_sha256' in p or (replay_fixed_map and 'ground_conflict' in l):
        conflicts=l.get('ground_conflict')
        if (conflicts is None or conflicts.dtype!=bool or conflicts.shape!=cells.shape or
                hashlib.sha256(conflicts.tobytes()).hexdigest()!=p.get('ground_conflict_sha256') or
                (not baseline and np.any(conflicts&(nav==0)))):
            raise ValueError('Navigation support violates local ground conflicts')
    extra=source==10;manual=source==4;historical=(source==3)|manual
    allow_manual_free=p.get('allow_manual_free',False)
    if type(allow_manual_free) is not bool or (not allow_manual_free and manual.any()):
        raise ValueError('Navigation support manual free policy mismatch')
    future=(source!=0)&(times>stamp)
    if replay_fixed_map:
        future&=~historical
    if (not ((source==0)|(source==1)|(source==2)|historical|extra).all() or
            not ((nav==-1)|(nav==0)|(nav==100)).all() or
            np.any((cells==100)&((nav!=100)|(source!=2))) or
            np.any((source==0)&((nav!=-1)|(cells!=-1))) or
            np.any((source==1)&((nav!=0)|(cells!=0))) or
            np.any((source==2)&((nav!=100)|(cells!=100))) or
            np.any(historical&((nav!=0)|(cells!=-1))) or np.any(extra&(nav!=100)) or
            np.any((source!=0)&~manual&~np.isfinite(times)) or np.any(manual&~np.isnan(times)) or
            future.any() or
            np.any(extra&(stamp-times>p['obstacle_retention_s']))):
        raise ValueError('Navigation support violates obstacle/source policy')
    reference=p['floor_reference'];floor_stamp=reference.get('source_stamp_s')
    if (type(floor_stamp) not in (int,float) or not np.isfinite(floor_stamp) or
            (not replay_fixed_map and floor_stamp>stamp)):
        raise ValueError('Navigation support floor mismatch')
    selected=historical|extra
    if selected.any():
        a=scene.record['prior'];measured=a.get('measurement_stamp_s')
        if (fingerprint(a)!=p['association_binding'] or not a.get('valid') or a.get('status')!='PRIOR_ASSOCIATED' or
                measured is None or not np.isfinite(measured) or measured > stamp or not 0< p['max_association_age_s']<=1. or
                not 0< p['radius_m']<=9 or not 0<= (stamp if now is None else now)-measured<=p['max_association_age_s'] or
                np.any(selected&~region(m,p['radius_m']))):
            raise ValueError('navigation_prior_future_or_stale')
        if (reference['association_identity']!=[a['map_id'],a['map_frame'],a.get('association_session'),a.get('association_generation'),a.get('map_revision')] or
                reference.get('source')!='selected_static_map' or reference['stamp_s']!=stamp or
                np.shape(reference['map_plane'])!=(3,) or not np.isfinite(reference['map_plane']).all()):
            raise ValueError('Navigation support floor mismatch')
        if check_asset:
            if (association_reason(raw,asset,p['max_association_age_s'],now=now) or
                    p['static_map']!={k:asset.manifest[k] for k in ('snapshot_id','layers_sha256')}):
                raise ValueError('Navigation support asset mismatch')
            transform=np.asarray(a['map_from_local'])
            expected=static_floor_reference(raw,asset.snapshot,transform,p['radius_m'],p['sensor_height_band_m'],
                replay_fixed_map=replay_fixed_map)
            if expected!=reference:
                raise ValueError('Navigation static floor reference mismatch')
            floor=prior_floor(raw,asset.snapshot,transform,reference['map_plane'],selected=selected)
            if not np.isfinite(floor[selected]).all():raise ValueError('Navigation floor support absent')
            allowed,seen=static_support(raw,asset.snapshot,transform,np.zeros(3),p['height_band'],selected,
                p['ground_tolerance_m'],floor=floor,replay_fixed_map=replay_fixed_map,
                allow_manual_free=allow_manual_free)
            if not allowed.all() or not np.array_equal(times[historical],seen[historical[selected]],equal_nan=True):
                raise ValueError('Navigation support prior mismatch')
    return GridSnapshot(dict(m,navigation_view='historical_support_not_new_measurement',snapshot_id=m['snapshot_id']+':navigation'),dict(occupancy=nav))
