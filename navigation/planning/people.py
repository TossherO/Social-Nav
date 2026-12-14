"""Causal world-frame CV prediction and soft risk around a fixed physical body."""
from copy import copy

import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from perception.environment.context import fingerprint
from navigation.kinematics import sample_trajectory
from .footprint import wrap


DEFAULT_COMFORT = .5
# At this support radius even the wider kernel is below 2e-9.
_RISK_SUPPORT_SIGMA = 9.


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
    def __init__(self,scene,config):
        self.config=config;self.as_of=scene.record['as_of'];self.status='missing';self.reason='people_unavailable'
        if config.get('prediction_model')!='deterministic':raise ValueError('Unsupported people prediction model')
        self.comfort=config.get('comfort',DEFAULT_COMFORT)
        if type(self.comfort) not in (int,float) or not 0.<=self.comfort<=1.:
            raise ValueError('People comfort must be in [0,1]')
        self.tracks=[];self.ids=[];self.origin=self.as_of;self.source=None
        self._navigation_grid=None
        self._risk_polygons=None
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
                    radius=config['body_radius_m'],covariance=covariance,
                    covariance_source='tracker' if track.get('covariance') is not None else 'missing',last_observed=last,
                    state=track.get('state')))
            if self.tracks:
                self.xy=np.array([t['xy'] for t in self.tracks]);self.known=np.array([t['velocity'] is not None for t in self.tracks])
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
            soft_risk_model='world_CV_gaussian',
            unknown_velocity_policy='current_occupancy_hold_not_measured_motion',
            uncertainty_applied=False,unknown_velocity_uncertainty='disabled',current_map_unchanged=True)

    @property
    def planning_clearance_m(self):
        """Extra separation for pacing and optional reference search."""
        return self.config['risk_fallback_position_sigma_m']*(1.+self.config['comfort'])

    def positions(self,times,*,components=False):
        tau=np.atleast_1d(times)-self.origin
        # The zero displacement for unknown motion is an occupancy proxy only.
        centre=self.xy[None]+tau[:,None,None]*self.velocity[None]
        radius=np.broadcast_to(self.radii,centre.shape[:2])
        if components:
            zeros=np.zeros_like(radius)
            return centre,radius,dict(covariance=zeros,acceleration=zeros,unknown_velocity=zeros)
        return centre,radius

    def near_path(self,xy,start_time,end_time,padding,*,include_risk=False):
        """Restrict optional ranking to tracks whose swept bounds can reach a corridor."""
        if not self.tracks:
            return self
        times=[start_time,end_time]
        reach=self.radii
        if include_risk:
            centres,covariance,_=self.gaussians(times)
            # Position variance is convex in nonnegative elapsed time. The
            # endpoint maximum bounds every covariance radius in the interval.
            reach=reach/np.cos(np.pi/12)+_RISK_SUPPORT_SIGMA*np.sqrt(np.linalg.eigvalsh(covariance)[...,1].max(axis=0))
        else:
            centres,_=self.positions(times)
        lower=np.min(xy,axis=0)-padding-reach[:,None]
        upper=np.max(xy,axis=0)+padding+reach[:,None]
        keep=np.all((centres.min(axis=0)<=upper)&(centres.max(axis=0)>=lower),axis=1)
        return self._subset(keep)

    def _subset(self,keep):
        if keep.all():
            return self
        nearby=copy(self)
        nearby.ids=[key for key,selected in zip(self.ids,keep) if selected]
        nearby.tracks=[track for track,selected in zip(self.tracks,keep) if selected]
        nearby.xy,nearby.known,nearby.velocity,nearby.radii=(
            values[keep] for values in (self.xy,self.known,self.velocity,self.radii))
        nearby.group_cache=None
        nearby._risk_polygons=None
        return nearby

    def gaussians(self,times):
        """Return centres, 2D covariance and body radii at absolute source-clock times."""
        times=np.atleast_1d(np.asarray(times,float))
        tau=times-self.origin
        if times.ndim!=1 or not np.isfinite(times).all():
            raise ValueError('Invalid person risk times')
        if not self.tracks:
            return np.empty((len(times),0,2)),np.empty((len(times),0,2,2)),np.empty((len(times),0))
        if (tau<-1e-8).any() or (tau>self.config['horizon_s']+1e-8).any():
            raise ValueError('People risk times exceed the prediction horizon')
        centre,radii=self.positions(times)
        covariance=np.empty((*centre.shape[:2],2,2))
        identity=np.eye(2)
        cfg=self.config
        floor=cfg['risk_sigma_min_m']**2
        fallback_position=cfg['risk_fallback_position_sigma_m']**2
        fallback_velocity=cfg['risk_fallback_velocity_sigma_mps']**2
        t=tau[:,None,None]
        process=(.5*cfg['risk_acceleration_sigma_mps2']*t*t)**2*identity
        for j,track in enumerate(self.tracks):
            state=track['covariance']
            current=(fallback_position*identity if state is None else state[:2,:2])
            if self.known[j]:
                cross=0. if state is None else state[:2,2:]+state[2:,:2]
                velocity=(fallback_velocity*identity if state is None else state[2:,2:])
                covariance[:,j]=current+t*cross+t*t*velocity+process
            else:
                covariance[:,j]=current
        eigenvalues,eigenvectors=np.linalg.eigh(covariance)
        covariance=(eigenvectors*np.maximum(eigenvalues,floor)[...,None,:])@eigenvectors.swapaxes(-2,-1)
        return centre,covariance,radii

    def risk_inputs(self,times,geometry):
        """Pack immutable scene parameters for CPU and CUDA candidate scoring."""
        centres,covariance,radii=self.gaussians(times)
        if not self.tracks:
            return np.empty((len(centres),0,7)),np.empty((0,0,2))
        inverse=np.linalg.inv(covariance)
        cutoff=_RISK_SUPPORT_SIGMA*np.sqrt(np.linalg.eigvalsh(covariance)[...,1])
        key=geometry.footprint.tobytes()
        if self._risk_polygons is None or self._risk_polygons[0]!=key:
            vertices=_expanded_footprints(geometry.footprint,radii[0])
            self._risk_polygons=key,vertices
        polygons=self._risk_polygons[1]
        extent=np.linalg.norm(polygons,axis=-1).max(axis=-1)
        comfort=np.full_like(cutoff,self.comfort)
        fields=np.concatenate((centres,inverse[...,0,:],inverse[...,1,1,None],
                               (cutoff+extent)[...,None],comfort[...,None]),axis=-1)
        return fields,polygons

    def risk(self,poses,times,geometry,*,start_time=None):
        """Return peak and time-mean risk on a world-frame (x, y, yaw) trajectory."""
        times=np.asarray(times,float)
        start_time=self.as_of if start_time is None else start_time
        return footprint_risk(poses,times,*self.risk_inputs(start_time+times,geometry))

    def navigation_grid(self,scene,*,include_confirmed_free=False):
        """Build the collision grid used alongside timed person checks.

        Matched person circles use their track motion when known and keep
        their current centre otherwise. Unmatched circles stay in the grid.
        The older mask format restores background cells only when the mask
        source matches and all selected tracks have known motion.
        """
        key = (scene.record['input_fingerprint'], include_confirmed_free)
        cached = self._navigation_grid
        if cached is not None and cached[0] == key:
            return cached[1]
        from perception.environment.context import layer_binding
        from perception.environment.layers import GridSnapshot
        from perception.environment.navigation import navigation_geometry
        raw=scene.geometry;mask=raw.layers.get('person_background_free')
        status=raw.metadata.get('dynamic_filter',{})
        report=dict(status='raw_geometry',restored_cells=0,source_scene=scene.record['input_fingerprint'],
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
        elif (self.status=='valid' and self.tracks and self.known.all()
                and mask is not None and status.get('status')=='valid' and status.get('input_fingerprint')==self.source):
            if mask.dtype!=bool or mask.shape!=raw.layers['occupancy'].shape:
                raise ValueError('Invalid person background provenance')
            selected=mask&(raw.layers['occupancy']==100)
            if selected.any():
                cells=grid.layers['occupancy'].copy();cells[selected]=0;cells.flags.writeable=False
                grid=GridSnapshot(dict(raw.metadata,navigation_view='dynamic_person_background_not_new_observation'),dict(occupancy=cells))
                report.update(status='people_prediction_over_historical_free',restored_cells=int(selected.sum()),
                    projection_margin_m=raw.metadata['resolution']/np.sqrt(2),
                    scope='collision_view_only_current_people_checked_separately')
        binding=scene.record['geometry']['layer_binding'] if grid is raw else layer_binding(grid)
        if report['restored_cells']:
            report['derived_layers']=binding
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
        endpoints,rad,parts=self.positions(start_time+times,components=True)
        distance=footprint_distances(body,person,geometry)
        relative=np.diff(poses[:,:2],axis=0)[:,None]-np.diff(endpoints,axis=0)
        turn=abs(wrap(np.diff(poses[:,2])))
        enclosure=(np.linalg.norm(relative,axis=-1)+geometry.radius*turn[:,None])/2
        chord=np.linalg.norm(np.diff(poses[:,:2],axis=0),axis=1)*turn/8
        clearance=distance-np.maximum(rad[:-1],rad[1:])-enclosure-chord[:,None]-margin
        hard=times[:-1]<cutoff-1e-9
        i,j=np.unravel_index(np.argmin(np.where(hard[:,None],clearance,np.inf)),clearance.shape)
        minimum=float(clearance[i,j])
        nominal=distance-self.radii[None]-enclosure-chord[:,None]-margin
        conflicts=np.flatnonzero(np.any(clearance<=0,axis=1)&hard)
        first=None if not len(conflicts) else int(conflicts[0])
        result.update(valid=minimum>0.,reason=None if minimum>0 else 'predicted_people_collision',
            minimum_clearance_m=minimum,minimum_nominal_clearance_m=float(nominal.min()),
            hard_horizon_s=cutoff,minimum_forecast_clearance_m=float(clearance.min()),
            full_forecast_clear=bool((clearance>0).all()),
            future_conflict_duration_s=float(np.diff(times)[(~hard)&np.any(clearance<=0,axis=1)].sum()),
            critical_identity=list(self.ids[j]),critical_relative_time_s=float(mid[i]),
            first_conflict_interval_s=None if first is None else [float(times[first]),float(times[first+1])],
            critical_envelope=dict(velocity_known=bool(self.known[j]),shape_radius_m=float(self.radii[j]),
                covariance_radius_m=float(max(parts['covariance'][i,j],parts['covariance'][i+1,j])),
                acceleration_radius_m=float(max(parts['acceleration'][i,j],parts['acceleration'][i+1,j])),
                unknown_velocity_radius_m=float(max(parts['unknown_velocity'][i,j],parts['unknown_velocity'][i+1,j]))))
        if details:
            result['diagnostic']=dict(times=times.tolist(),body_poses=poses.tolist(),person_centres=endpoints.tolist(),
                person_radii=rad.tolist(),identities=[list(k) for k in self.ids],mid_times=mid.tolist(),
                clearance=clearance.tolist(),nominal_clearance=nominal.tolist())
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


def _expanded_footprints(footprint,radii):
    # Shift the vehicle and disk support lines out by the physical radius.
    # Twelve equally spaced disk tangents bound the maximum radial excess by
    # radius * (sec(pi / 12) - 1). Vehicle edge normals keep its flat faces.
    edges=np.roll(footprint,-1,axis=0)-footprint
    sign=np.sign(np.sum(footprint[:,0]*edges[:,1]-footprint[:,1]*edges[:,0]))
    angles=np.arctan2(-sign*edges[:,0],sign*edges[:,1])
    disk=np.arange(12)*(2*np.pi/12)
    angles=np.mod(np.r_[angles,disk],2*np.pi)
    angles[np.isclose(angles,2*np.pi,rtol=0,atol=1e-10)]=0.
    angles=np.unique(np.round(angles,10))
    normals=np.c_[np.cos(angles),np.sin(angles)]
    matrices=np.stack((normals,np.roll(normals,-1,axis=0)),axis=1)
    offset=np.max(normals@footprint.T,axis=1)+radii[:,None]
    supports=np.stack((offset,np.roll(offset,-1,axis=1)),axis=-1)
    return np.einsum('eij,tej->tei',np.linalg.inv(matrices),supports)


def footprint_risk(poses,times,fields,polygons):
    """Evaluate kernel peaks on polygons and integrate the greatest risk at each time."""
    poses=np.asarray(poses,float)
    times=np.asarray(times,float)
    if (times.ndim!=1 or not len(times) or poses.ndim not in (2,3) or
            poses.shape[-2:]!=(len(times),3) or not np.isfinite(poses).all() or
            not np.isfinite(times).all() or (np.diff(times)<=0).any()):
        raise ValueError('Invalid timed poses for person risk')
    single=poses.ndim==2
    if single:poses=poses[None]
    value=np.zeros(poses.shape[:2])
    delta=fields[None,:,:,:2]-poses[:,:,None,:2]
    candidate,sample,person=np.nonzero(np.sum(delta**2,axis=-1)<=fields[None,:,:,5]**2)
    if len(candidate):
        p=fields[sample,person]
        yaw=poses[candidate,sample,2]
        c,s=np.cos(yaw),np.sin(yaw)
        rotation=np.stack((c,-s,s,c),axis=-1).reshape(-1,2,2)
        inverse=np.stack((p[:,2],p[:,3],p[:,3],p[:,4]),axis=-1).reshape(-1,2,2)
        local_inverse=rotation.swapaxes(1,2)@inverse@rotation
        local_centre=(delta[candidate,sample,person,None,:]@rotation).squeeze(1)
        vertex=polygons[person]
        edge=np.roll(vertex,-1,axis=1)-vertex
        rel=local_centre[:,None]-vertex
        inside=np.all(edge[...,0]*rel[...,1]-edge[...,1]*rel[...,0]>=-1e-12,axis=-1)
        metric_edge=edge@local_inverse
        norm=np.einsum('ijk,ijk->ij',metric_edge,edge)
        ratio=np.clip(np.einsum('ijk,ijk->ij',metric_edge,rel)/np.maximum(norm,1e-30),0,1)
        residual=rel-ratio[...,None]*edge
        squared=np.einsum('ijk,ijk->ij',residual@local_inverse,residual).min(axis=-1)
        wide=np.exp(-.25*np.where(inside,0.,np.maximum(squared,0.)))
        kernels=wide*((1.-p[:,6])*wide+p[:,6])
        np.maximum.at(value,(candidate,sample),kernels)
    peak=value.max(axis=-1)
    mean=peak if len(times)==1 else ((value[:,:-1]+value[:,1:])@np.diff(times))*.5/(times[-1]-times[0])
    return (float(peak[0]),float(mean[0])) if single else (peak,mean)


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
