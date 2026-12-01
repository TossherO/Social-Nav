"""Bounded 2D static support over raw maps, with a small endpoint overlay.

Static elevations provide the background reference. Local ground classifies
new obstacle returns; it does not gate access to an already measured prior.
"""
import copy
import hashlib
import numpy as np
from .obstacle_memory import EXPIRY_LAYER

from .context import fingerprint
from .geometry import shift_array
from .layers import GridSnapshot, obstacle_endpoints
from .navigation import (STATIC_GROUND_TOLERANCE_M, static_floor_reference, association_reason,
                         manual_free_cells, static_support, prior_floor, transform_plane, NAVIGATION_DTYPES)

METHOD = 'static_background_support'


def region(metadata, radius):
    height, width = metadata['shape']
    r = metadata['resolution']
    origin_x, origin_y = metadata['origin_xy']
    sensor_x, sensor_y = np.asarray(metadata['world_from_lidar'])[:2, 3]
    x = np.abs((np.arange(width)+.5)*r+origin_x-sensor_x)+r/2
    y = np.abs((np.arange(height)+.5)*r+origin_y-sensor_y)+r/2
    return x[None, :]**2+y[:, None]**2 <= radius**2


class NavigationSupport:
    def __init__(self, config, *, library=None, replay_fixed_map=False):
        self.config=config
        self.library=library
        if type(replay_fixed_map) is not bool:
            raise ValueError('Invalid fixed map replay policy')
        self.replay_fixed_map=replay_fixed_map
        self.settings=dict(enabled=False,radius_m=3.5)
        self.settings.update(config.get('navigation_support',{}))
        if (type(self.settings['enabled']) is not bool or
                not np.isfinite(self.settings['radius_m']) or not 0<self.settings['radius_m']<=9):
            raise ValueError('Invalid navigation support region')
        self.reset()

    def reset(self):
        self.key=None;self.stamp=None;self.origin=None;self.reference=None
        self.hits=None;self.cached_asset=None;self.ready=None

    def _prepare(self, snapshot, asset, diagnostics=None):
        m=snapshot.metadata;stamp=m['stamp_s'];a=m.get('association',{})
        reason=association_reason(snapshot,asset,self.config['association_max_age_s'])
        if reason:
            if diagnostics is not None:diagnostics['reset_reason']=reason
            self.reset();return None,reason
        key=(m['session_id'],m['generation'],m['frame_id'],m['resolution'],tuple(m['shape']),
             a['map_id'],a['map_frame'],a.get('association_session'),a.get('association_generation'),
             a.get('map_revision'),
             asset.manifest['snapshot_id'],asset.manifest['layers_sha256'])
        if key!=self.key or (self.stamp is not None and stamp<=self.stamp):
            if diagnostics is not None:diagnostics['reset_reason']='identity_or_nonmonotonic_stamp'
            self.reset();self.key=key
        self.stamp=stamp
        transform=np.asarray(a['map_from_local'],float)
        floor_diagnostics = {} if diagnostics is None else diagnostics
        self.reference=static_floor_reference(snapshot,asset.snapshot,transform,self.settings['radius_m'],
            [self.config['ground_min_below_sensor_m'],self.config['ground_max_below_sensor_m']],
            replay_fixed_map=self.replay_fixed_map, diagnostics=floor_diagnostics)
        if self.reference is None:return None,floor_diagnostics.get('floor_reason','static_floor_unavailable')
        if diagnostics is not None:diagnostics['floor_source']='selected_static_map'
        return transform_plane(np.asarray(self.reference['map_plane']),np.linalg.inv(transform)),None

    def apply(self, snapshot, asset=None, *, observation=None, metrics=None):
        if not self.settings['enabled']:return snapshot
        if 'navigation_fusion' in snapshot.metadata:raise ValueError('Support requires the raw snapshot')
        diagnostics={} if metrics is not None and getattr(metrics,'trace_path',None) is not None else None
        plane,reason=self._prepare(snapshot,asset,diagnostics)
        m=snapshot.metadata
        if diagnostics is not None:
            a=m.get('association',{})
            metrics.trace('navigation_support',measurement_stamp_s=m['stamp_s'],snapshot_id=m['snapshot_id'],
                support_status=reason or 'active',ground_tracking=m.get('ground_tracking'),
                association={k:a.get(k) for k in ('status','measurement_stamp_s','map_from_local',
                    'association_session','association_generation','map_revision')},diagnostics=diagnostics,
                reference_stamp_s=None if self.reference is None else self.reference['stamp_s'],
                endpoint_count=None if observation is None else len(observation['endpoints']),
                transient_endpoint_count=None if observation is None else int(np.count_nonzero(observation['transient_mask'])))
        if plane is None:
            metadata=dict(m,navigation_support_status=reason)
            if hasattr(snapshot,'consume'):
                from .device import DeviceGridSnapshot
                return DeviceGridSnapshot.seal(metadata,snapshot.consume())
            return GridSnapshot(metadata,snapshot.layers)
        proof=dict(method=METHOD,source_snapshot_id=m['snapshot_id'],as_of=m['stamp_s'],
            association_binding=fingerprint(m.get('association',{})),max_association_age_s=self.config['association_max_age_s'],
            radius_m=self.settings['radius_m'],height_band=[self.config['min_obstacle_height_m'],self.config['max_height_m']],
            sensor_height_band_m=[self.config['ground_min_below_sensor_m'],self.config['ground_max_below_sensor_m']],
            ground_tolerance_m=STATIC_GROUND_TOLERANCE_M,floor_reference=copy.deepcopy(self.reference),
            obstacle_retention_s=self.config['obstacle_ttl_s'],person_retention_s=min(self.config['obstacle_ttl_s'],self.config['dynamic']['transient_ttl_s']),
            reason=reason,static_map=None if asset is None else {k:asset.manifest[k] for k in ('snapshot_id','layers_sha256')})
        if self.replay_fixed_map:proof['replay_fixed_map']=True
        proof['allow_manual_free']=True
        proof['static_free_baseline']=True
        if plane is not None and (observation is None or observation['stamp_s']!=m['stamp_s'] or
                observation['identity']!=(m['session_id'],m['generation'],m['frame_id'])):
            raise ValueError('Static support needs endpoints from this same observation')
        if plane is not None:
            points=observation['endpoints'];moving=observation['transient_mask']
            if (points.dtype!=np.float64 or points.ndim!=2 or points.shape[1]!=3 or not points.flags.c_contiguous or
                    not np.isfinite(points).all() or moving.dtype!=np.uint8 or moving.shape!=(len(points),) or
                    not moving.flags.c_contiguous or not np.isin(moving,[0,1]).all()):
                raise ValueError('Invalid static support endpoints or transient mask')
            cleared=observation.get('cleared_obstacle_cells')
            if cleared is not None and (cleared.dtype!=bool or cleared.shape!=tuple(m['shape'])):
                raise ValueError('Measured free mask must match the local occupancy grid')
        # Classify against the same local ground heights as the base map.
        # A plane is only a fallback where the rolling grid has no height.
        ground=m.get('ground_tracking',{});local_plane=ground.get('plane_world')
        reference=np.asarray(local_plane,float) if ground.get('status')=='tracked' and local_plane is not None else plane
        floor=observation.get('ground_z')
        if floor is not None and (floor.shape!=tuple(m['shape']) or floor.dtype.kind!='f'):
            raise ValueError('Measured ground heights must match the local occupancy grid')
        points=observation['endpoints']
        owners=observation.get('person_owner')
        eligible=np.ones(len(points),bool) if owners is None else owners<0
        keep,_,_=obstacle_endpoints(points,eligible,floor,m['origin_xy'],self.config,fallback_plane=reference)
        observation=dict(observation,endpoints=np.ascontiguousarray(points[keep]),
                         transient_mask=np.ascontiguousarray(observation['transient_mask'][keep]))
        fallback_source='local_observed_plane' if reference is not plane else 'static_floor'
        proof['obstacle_height_source']=(
            'local_grid_with_'+fallback_source+'_fallback' if floor is not None else
            'local_observed_plane' if reference is not plane else 'static_floor_fallback')
        if hasattr(snapshot,'consume'):
            result=self._device(snapshot,asset,plane,proof,observation,metrics)
            self.ready=result.ready
        else:
            result=self._host(snapshot,asset,proof,observation)
        self.origin=np.asarray(m['origin_xy'])
        return result

    def _host(self,snapshot,asset,proof,observation):
        m=snapshot.metadata;l=snapshot.layers;cells=l['occupancy'];shape=cells.shape
        nav=cells.copy();source=np.where(cells==0,1,np.where(cells==100,2,0)).astype(np.uint8)
        times=np.where(cells!=-1,l['last_observed'],np.nan)
        selected=region(m,proof['radius_m'])
        transform=np.asarray(m['association']['map_from_local'])
        floor=prior_floor(snapshot,asset.snapshot,transform,self.reference['map_plane'],selected=selected)
        selected&=np.isfinite(floor)
        free,seen=static_support(snapshot,asset.snapshot,transform,np.zeros(3),
            proof['height_band'],selected,proof['ground_tolerance_m'],floor=floor,
            replay_fixed_map=self.replay_fixed_map,allow_manual_free=proof['allow_manual_free'])
        supported=np.zeros(shape,bool);supported[selected]=free
        historical=supported&(cells==-1);nav[historical]=0
        prior_times=np.full(shape,np.nan);prior_times[selected]=seen
        source[historical]=np.where(np.isfinite(prior_times[historical]),3,4)
        times[historical]=prior_times[historical]
        if self.hits is None:self.hits=np.full((2,*shape),-np.inf)
        else:
            delta=(self.origin-np.asarray(m['origin_xy']))/m['resolution']
            if not np.allclose(delta,np.rint(delta),rtol=0,atol=1e-6):raise ValueError('Support grid lattice changed')
            dx,dy=np.rint(delta).astype(int)
            self.hits=np.stack([shift_array(v,dx,dy,-np.inf) for v in self.hits])
        cleared=observation.get('cleared_obstacle_cells')
        if cleared is not None:
            self.hits[:,cleared&(cells==0)]=-np.inf
        if EXPIRY_LAYER in l:
            self.hits[:,l[EXPIRY_LAYER]]=-np.inf
        points=observation['endpoints'];ij=np.floor((points[:,:2]-m['origin_xy'])/m['resolution']).astype(int)
        inside=((ij>=0)&(ij<np.asarray(shape[::-1]))).all(axis=1)
        keep=inside
        x,y=ij[keep].T;moving=observation['transient_mask'][keep].astype(int)
        self.hits[moving,y,x]=m['stamp_s']
        active=supported&((m['stamp_s']-self.hits[0]<=proof['obstacle_retention_s'])|
                          (m['stamp_s']-self.hits[1]<=proof['person_retention_s']))
        extra=active&(cells!=100);nav[extra]=100;source[extra]=10;times[extra]=self.hits.max(axis=0)[extra]
        for value in (nav,source,times):value.flags.writeable=False
        result=GridSnapshot(dict(m,navigation_fusion=proof),dict(l,**dict(zip(NAVIGATION_DTYPES,(nav,source,times)))))
        return finalize(result)

    def _device(self,snapshot,asset,plane,proof,observation,metrics):
        import torch
        from .device import DeviceGridSnapshot
        layers=snapshot.consume();device=layers['occupancy'].device;m=snapshot.metadata
        if self.ready is not None:torch.cuda.current_stream(device).wait_event(self.ready)
        from .support_cuda import project
        if self.cached_asset is None:
            names=('occupancy','ground_z','ground_support','last_observed')
            values=np.stack([*(asset.snapshot.layers[k] for k in names),
                             manual_free_cells(asset.snapshot)]).astype(np.float64)
            self.cached_asset=torch.from_numpy(values).to(device)
            if metrics is not None:metrics.transfer('h2d',values.nbytes,'navigation_static_asset_once')
        nav,source,times,self.hits=project(snapshot,layers,asset,self.cached_asset,plane,proof,
            observation,self.hits,self.origin,metrics,library_path=self.library)
        layers.update(zip(NAVIGATION_DTYPES,(nav,source,times)))
        return DeviceGridSnapshot.seal(dict(m,navigation_fusion=proof),layers)


def finalize(snapshot):
    """Bind the raw bytes after the single shared host download."""
    proof=snapshot.metadata.get('navigation_fusion',{})
    if proof.get('method')!=METHOD:return snapshot
    metadata=copy.deepcopy(snapshot.metadata)
    metadata['navigation_fusion']['raw_occupancy_sha256']=hashlib.sha256(snapshot.layers['occupancy'].tobytes()).hexdigest()
    if 'ground_conflict' in snapshot.layers:
        metadata['navigation_fusion']['ground_conflict_sha256']=hashlib.sha256(snapshot.layers['ground_conflict'].tobytes()).hexdigest()
    if EXPIRY_LAYER in snapshot.layers:
        metadata['navigation_fusion']['obstacle_expiry_sha256']=hashlib.sha256(snapshot.layers[EXPIRY_LAYER].tobytes()).hexdigest()
    return GridSnapshot(metadata,snapshot.layers)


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
