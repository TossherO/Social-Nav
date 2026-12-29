"""Causal world-frame CV prediction and time-aligned footprint clearance."""
from copy import copy

import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from perception.environment.context import fingerprint
from navigation.kinematics import sample_trajectory
from .footprint import wrap


# Shared by local interaction scoring and the reference scheduler during a crossing.
STOP_SPEED_MPS = .25
STOP_CONFIRM_S = 1.


def observed_slow(track, now, max_age):
    velocity = track['velocity']
    return (velocity is not None and 0. <= now - track['last_observed'] <= max_age
            and np.hypot(*velocity) <= STOP_SPEED_MPS)


def stable_identity(data,track):
    return (data['session_id'],data['generation'],str(track['track_id']))


def footprint_distances(poses, centres, geometry):
    """Distance from circle centres to the convex body at each pose."""
    delta = centres - poses[..., None, :2]
    c, s = np.cos(poses[..., 2, None]), np.sin(poses[..., 2, None])
    local = np.stack((c * delta[..., 0] + s * delta[..., 1],
                      -s * delta[..., 0] + c * delta[..., 1]), axis=-1)
    box = getattr(geometry, 'axis_aligned_box', None)
    if box is not None:
        dx, dy = local[..., 0], local[..., 1]
        return np.hypot(np.maximum(0., np.maximum(box[0]-dx, dx-box[2])),
                        np.maximum(0., np.maximum(box[1]-dy, dy-box[3])))
    polygon = geometry.footprint
    edge = np.roll(polygon, -1, axis=0) - polygon
    offsets = local[..., None, :] - polygon
    fraction = np.clip(np.sum(offsets * edge, axis=-1) / np.sum(edge**2, axis=1), 0., 1.)
    distances = np.linalg.norm(offsets - fraction[..., None] * edge, axis=-1).min(axis=-1)
    cross = edge[:, 0] * offsets[..., 1] - edge[:, 1] * offsets[..., 0]
    inside = np.all(cross >= -1e-10, axis=-1) | np.all(cross <= 1e-10, axis=-1)
    return np.where(inside, 0., distances)


class PeopleModel:
    @classmethod
    def for_scene(cls, scene, config):
        """Reuse parsed tracks only within a verified planning/control observation."""
        products = getattr(scene, '_navigation_products', None)
        if products is None:
            return cls(scene, config)
        key = scene.record['input_fingerprint'], fingerprint(config)
        cached = products.get('people')
        if cached is not None and cached[0] == key:
            return cached[1]
        model = cls(scene, dict(config))
        products['people'] = key, model
        return model

    def __init__(self,scene,config):
        self.config=config;self.as_of=scene.record['as_of'];self.status='missing';self.reason='people_unavailable'
        self.comfort=config['comfort']
        if type(self.comfort) not in (int,float) or not 0.<=self.comfort<=1.:
            raise ValueError('People comfort must be in [0,1]')
        self.tracks=[];self.ids=[];self.origin=self.as_of;self.source=None
        self._navigation_grid=None
        from perception.environment.person_objects import observed_objects
        self.observed_objects=observed_objects(scene.geometry)
        self.delegated=set()
        people=scene.record.get('people',{})
        if people.get('status')!='valid':return
        data=people.get('data',{});r=scene.record
        try:
            age=self.as_of-data['stamp_s'];binding=data.get('localization_binding') or {}
            if (not 0<=age<=config['max_observation_age_s'] or data['frame_id']!=r['frame_id'] or
                    [binding.get(k) for k in ('session_id','generation','frame_id')]!=[r[k] for k in ('session_id','generation','frame_id')]):
                raise ValueError('people_frame_lifecycle_or_age_invalid')
            self.origin=data['stamp_s'];self.source=data['input_fingerprint']
            if len(data['tracks'])>config['max_tracks']:raise ValueError('people_prediction_budget_exceeded')
            for track in data['tracks']:
                last=track.get('last_observed_stamp_s')
                if type(last) not in (int,float) or not np.isfinite(last):raise ValueError('invalid_person_support_time')
                if last>self.origin:raise ValueError('future_person_support')
                if self.as_of-last>config['max_track_age_s']:continue
                box=np.asarray(track['box'],float)
                if box.shape not in ((7,),(8,)) or not np.isfinite(box).all() or (box[3:6]<=0).any():
                    raise ValueError('invalid_person_box')
                key=stable_identity(data,track)
                if key in self.ids:raise ValueError('duplicate_person_identity')
                velocity=track.get('velocity_xyz_mps')
                known=(data.get('velocity_semantics')=='world_motion' and bool(track.get('confirmed')) and
                    velocity is not None and np.shape(velocity)==(3,) and np.isfinite(velocity).all())
                covariance=track.get('covariance')
                if covariance is not None:
                    if data.get('covariance_order')!=['x','y','z','dx','dy','dz','yaw','vx','vy','vz']:
                        raise ValueError('unknown_person_covariance_order')
                    covariance=np.asarray(covariance,float)
                    if covariance.size!=100 or not np.isfinite(covariance).all():raise ValueError('invalid_person_covariance')
                    covariance=covariance.reshape(10,10)[np.ix_([0,1,7,8],[0,1,7,8])]
                    if (not np.allclose(covariance,covariance.T,atol=1e-7) or
                            np.linalg.eigvalsh(covariance).min()<-1e-7):raise ValueError('invalid_person_covariance')
                self.ids.append(key)
                self.tracks.append(dict(identity=key,xy=box[:2],velocity=np.asarray(velocity)[:2] if known else None,
                    radius=config['body_radius_m'],last_observed=last,state=track.get('state')))
            if self.tracks:
                self.xy=np.array([t['xy'] for t in self.tracks])
                self.velocity=np.array([t['velocity'] if t['velocity'] is not None else [0.,0.] for t in self.tracks])
                self.radii=np.array([t['radius'] for t in self.tracks])
                ownership=scene.geometry.metadata.get('person_objects',{})
                if ownership.get('people_source')==self.source:
                    by_id={key:i for i,key in enumerate(self.ids)}
                    for obj in self.observed_objects:
                        if obj.get('current_only', False):continue
                        key=tuple(obj['identity']);i=by_id.get(key)
                        if i is None or not np.allclose(self.xy[i],obj['xy'],rtol=0,atol=1e-8):continue
                        # Each track is independent. Unknown velocity uses its
                        # current circle; another person's velocity cannot gate it.
                        self.radii[i]=max(self.radii[i],obj['radius_m'])
                        self.tracks[i]['radius']=self.radii[i]
                        self.delegated.add(key)
            self.group_cache=None
            self.status='valid';self.reason=None
        except (KeyError,ValueError,TypeError) as error:
            self.status='invalid';self.reason=str(error);self.tracks=[];self.ids=[]

    def summary(self):
        return dict(status=self.status,reason=self.reason,source=self.source,source_stamp_s=self.origin,
            as_of=self.as_of,tracks=len(self.tracks),unknown_velocities=sum(t['velocity'] is None for t in self.tracks),
            horizon_s=self.config['horizon_s'],model='deterministic_world_CV',
            unknown_velocity_policy='current_occupancy_hold_not_measured_motion',current_map_unchanged=True)

    def positions(self,times):
        tau=np.atleast_1d(times)-self.origin
        # The zero displacement for unknown motion is an occupancy proxy only.
        centre=self.xy[None]+tau[:,None,None]*self.velocity[None]
        radius=np.broadcast_to(self.radii,centre.shape[:2])
        return centre,radius

    def blocking_circles(self,path,geometry,margin,now,*,map_from_local=None):
        """Fresh tracks overlapping the route now and at the short prediction horizon."""
        from .rollout import project_progress
        fresh=np.array([0 <= now-t['last_observed'] <= self.config['max_observation_age_s']
                        for t in self.tracks],dtype=bool)
        if not fresh.any():
            return []
        positions,_=self.positions([now])
        centres=positions[0,fresh]
        velocity=self.velocity[fresh]
        radii=self.radii[fresh]
        if map_from_local is not None:
            centres=centres@map_from_local[:2,:2].T+map_from_local[:2,2]
            velocity=velocity@map_from_local[:2,:2].T
        future=centres+self.config['hard_horizon_s']*velocity
        projection=project_progress(np.vstack((centres,future)),path)
        if projection is None:
            return []
        widths=np.max(np.abs(geometry.footprint[:,1]))+radii+margin
        blocking=(projection[1].reshape(2,-1)<widths).all(axis=0)
        return [dict(xy=centres[i],radius_m=radii[i]) for i in np.flatnonzero(blocking)]

    def near_path(self,xy,start_time,end_time,padding):
        """Restrict optional ranking to tracks whose swept bounds can reach a corridor."""
        if not self.tracks:
            return self
        times=[start_time,end_time]
        reach=self.radii
        centres,_=self.positions(times)
        lower=np.min(xy,axis=0)-padding-reach[:,None]
        upper=np.max(xy,axis=0)+padding+reach[:,None]
        keep=np.all((centres.min(axis=0)<=upper)&(centres.max(axis=0)>=lower),axis=1)
        if keep.all():
            return self
        nearby=copy(self)
        nearby.ids=[key for key,selected in zip(self.ids,keep) if selected]
        nearby.tracks=[track for track,selected in zip(self.tracks,keep) if selected]
        nearby.xy,nearby.velocity,nearby.radii=self.xy[keep],self.velocity[keep],self.radii[keep]
        nearby.group_cache=None
        return nearby

    def clearance(self, poses, times, geometry, *, start_time):
        """Minimum predicted gap per time step. The hard swept check remains separate."""
        times = np.asarray(times)
        poses = np.asarray(poses)
        if not self.tracks:
            return np.full(poses.shape[:-1], np.inf)
        if (times.ndim != 1 or poses.shape[-2:] != (len(times), 3) or
                start_time + times[0] < self.origin - 1e-8 or
                start_time + times[-1] > self.origin + self.config['horizon_s'] + 1e-8):
            raise ValueError('invalid_person_prediction_times')
        centres, radii = self.positions(start_time + times)
        gap = footprint_distances(poses, centres, geometry) - radii
        return gap.min(axis=-1)

    def navigation_grid(self,scene,*,include_confirmed_free=False):
        """Build the collision grid used alongside timed person checks.

        Matched person circles use their track motion when known and keep
        their current centre otherwise. Unmatched circles stay in the grid.
        """
        key = (scene.record['input_fingerprint'], include_confirmed_free)
        cached = self._navigation_grid
        if cached is not None and cached[0] == key:
            return cached[1]
        from perception.environment.context import layer_binding
        from perception.environment.navigation import navigation_geometry
        raw=scene.geometry
        report=dict(status='raw_geometry',source_scene=scene.record['input_fingerprint'],
            source_layers=scene.record['geometry']['layer_binding'],people_source=self.source)
        grid=navigation_geometry(scene,include_people=False,include_confirmed_free=include_confirmed_free)
        if grid is not raw:
            proof=raw.metadata['navigation_fusion']
            if proof['method']=='flat_local_scan':
                report.update(status='local_scan_fusion',navigation_fusion=proof)
            else:
                report.update(status='static_prior_fusion',prior_fusion=proof)
        if self.observed_objects:
            from perception.environment.person_objects import circle_view
            fallback=[obj for obj in self.observed_objects if tuple(obj['identity']) not in self.delegated]
            grid=circle_view(grid,fallback)
            report.update(status='tracked_person_objects',delegated_tracks=len(self.delegated),
                fallback_circles=fallback,scope='background_geometry_and_timed_people')
        binding=scene.record['geometry']['layer_binding'] if grid is raw else layer_binding(grid)
        result = grid, binding, report
        self._navigation_grid = key, result
        return result

    def check(self,points,geometry,margin=0.,*,start_time=None,details=False,hard_until=None):
        result=dict(self.summary(),valid=True,scope='timed_people_prediction',minimum_clearance_m=None,spatial_margin_m=float(margin))
        if self.status=='invalid' or self.status=='missing' and self.config['required']:
            return dict(result,valid=False,reason=self.reason)
        if not self.tracks:return dict(result,scope='geometry_only' if self.status=='missing' else 'observed_no_tracks')
        points=np.asarray(points,float);start_time=self.as_of if start_time is None else start_time
        result.update(prediction_start_s=float(start_time),prediction_end_s=float(start_time+points[-1,0]))
        tau=np.array([start_time,start_time+points[-1,0]])-self.origin
        if tau.min()<-1e-8 or tau.max()>self.config['horizon_s']:
            return dict(result,valid=False,reason='people_prediction_horizon_exceeded')
        cutoff=float(points[-1,0]) if hard_until is None else min(float(hard_until),float(points[-1,0]))
        if not np.isfinite(cutoff) or cutoff<=0:raise ValueError('Invalid hard people horizon')
        times=np.unique(np.r_[points[:,0],cutoff,np.arange(0.,points[-1,0],self.config['sample_s'])])
        # Enclose each entire relative motion interval, including body rotation.
        mid=(times[1:]+times[:-1])/2
        samples,_=sample_trajectory(points,np.r_[times,mid])
        poses,body=samples[:len(times)],samples[len(times):]
        person,_=self.positions(start_time+mid)
        endpoints,rad=self.positions(start_time+times)
        distance=footprint_distances(body,person,geometry)
        translation=np.diff(poses[:,:2],axis=0)
        relative=translation[:,None]-np.diff(endpoints,axis=0)
        turn=abs(wrap(np.diff(poses[:,2])))
        enclosure=(np.linalg.norm(relative,axis=-1)+geometry.radius*turn[:,None])/2
        chord=np.linalg.norm(translation,axis=1)*turn/8
        # Body radii are constant. Keep comfort preferences out of the hard check.
        clearance=distance-self.radii[None]-enclosure-chord[:,None]-margin
        hard=times[:-1]<cutoff-1e-9
        i,j=np.unravel_index(np.argmin(np.where(hard[:,None],clearance,np.inf)),clearance.shape)
        minimum=float(clearance[i,j])
        forecast_min=float(clearance.min())
        collision=np.any(clearance<=0,axis=1)
        conflicts=np.flatnonzero(collision&hard)
        first=None if not len(conflicts) else int(conflicts[0])
        result.update(valid=minimum>0.,reason=None if minimum>0 else 'predicted_people_collision',
            minimum_clearance_m=minimum,
            hard_horizon_s=cutoff,minimum_forecast_clearance_m=forecast_min,
            full_forecast_clear=forecast_min>0.,
            future_conflict_duration_s=float(np.diff(times)[(~hard)&collision].sum()),
            critical_identity=list(self.ids[j]),critical_relative_time_s=float(mid[i]),
            first_conflict_interval_s=None if first is None else [float(times[first]),float(times[first+1])],
            critical_envelope=dict(velocity_known=self.tracks[j]['velocity'] is not None,shape_radius_m=float(self.radii[j])))
        if details:
            result['diagnostic']=dict(times=times.tolist(),body_poses=poses.tolist(),person_centres=endpoints.tolist(),
                person_radii=rad.tolist(),identities=[list(k) for k in self.ids],mid_times=mid.tolist(),
                clearance=clearance.tolist())
        return result

    def group_cost(self,points,groups,*,start_time=None):
        pairs=self.group_pairs(groups)
        if not pairs:return 0.
        points=np.asarray(points);times=(points[1:,0]+points[:-1,0])/2;dt=np.diff(points[:,0])
        start_time=self.as_of if start_time is None else start_time
        poses,_=sample_trajectory(points,times);people,_=self.positions(start_time+times)
        a,b=np.asarray(pairs).T
        v=people[:,b]-people[:,a];u=poses[:,None,:2]-people[:,a]
        t=np.clip(np.sum(u*v,axis=-1)/np.maximum(np.sum(v*v,axis=-1),1e-9),0,1)
        d=np.linalg.norm(u-t[...,None]*v,axis=-1)
        value=self.config['group_cost']*np.exp(-.5*(d/self.config['group_distance_m'])**2).sum(axis=1)
        return float(np.sum(value*dt))

    def group_pairs(self,groups):
        if not groups or not self.tracks:return []
        # A short spanning tree connects a group without an O(N^2) clique or
        # quadratic cost inflation for larger groups. Cache its topology once
        # per observation; evaluate links at the predicted positions in time.
        key=tuple(tuple(tuple(member) for member in group) for group in groups or [])
        if self.group_cache is None or self.group_cache[0]!=key:
            lookup={tuple(key):i for i,key in enumerate(self.ids)};pairs=[]
            for group in key:
                members=np.array([lookup[member] for member in group if member in lookup],int)
                if len(members)<2:continue
                xy=self.xy[members];distance=np.linalg.norm(xy[:,None]-xy[None],axis=-1)
                distance+=1e-6;np.fill_diagonal(distance,0.)
                a,b=minimum_spanning_tree(distance).nonzero();pairs.extend(zip(members[a],members[b]))
            self.group_cache=(key,pairs)
        return self.group_cache[1]


def social_groups(request,scene,model):
    context=request.get('social')
    if context is None:return [],dict(status='absent')
    required={'source','stamp_s','clock_domain','local_identity','groups','binding'}
    if set(context)!=required or context['binding']!=fingerprint({k:v for k,v in context.items() if k!='binding'}):
        raise ValueError('invalid_social_binding')
    r=scene.record
    if (context['clock_domain']!=r['clock_domain'] or context['local_identity']!=[r[k] for k in ('session_id','generation','frame_id')]):
        raise ValueError('social_lifecycle_mismatch')
    age=r['as_of']-context['stamp_s']
    if age<0:raise ValueError('future_social_context')
    if age>model.config['decision_max_age_s']:return [],dict(status='expired',source=context['source'])
    groups=context['groups']
    if (not isinstance(groups,list) or len(groups)>model.config['max_tracks']//2 or
            any(not isinstance(group,list) or not 2<=len(group)<=model.config['max_tracks'] for group in groups)):
        raise ValueError('invalid_social_groups')
    keys=[key for group in groups for key in group]
    if (len(keys)>model.config['max_tracks'] or any(not isinstance(key,list) or len(key)!=3 or
            not isinstance(key[0],str) or type(key[1]) is not int or not isinstance(key[2],str) for key in keys) or
            len(set(tuple(key) for key in keys))!=len(keys)):raise ValueError('invalid_social_identity')
    return context['groups'],dict(status='valid',source=context['source'],age_s=age)
