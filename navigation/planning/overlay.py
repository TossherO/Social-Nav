"""Project local evidence onto the static raster used for reference planning."""
import numpy as np

from perception.environment.context import fingerprint
from perception.environment.geometry import square_overlaps
from perception.environment.layers import GridSnapshot

RECENT_PERSON_S = .5


def overlap_states(points, rotation, target_resolution, local, raw, *, after=None, observed=None):
    """A target cell is free only when all positive-area local overlaps are free.

    Only raw local FREE can supply missing prior evidence. Derived static support
    and predicted person background cannot recursively clear the static unknowns.
    """
    cells=local.layers['occupancy']
    free=np.ones(len(points),bool);hit=np.zeros(len(points),bool)
    for rows,y,x,outside,_ in square_overlaps(points,rotation,target_resolution,local,include_contacts=False):
        free[outside]=False
        free[rows]&=(cells[y,x]==0)&(raw[y,x]==0)
        if after is not None:
            free[rows]&=observed[y,x]>after[rows]
        hit[rows]|=cells[y,x]==100
    return free&~hit,hit


def projection(prior, local, transform, *, bounds=None):
    """Bound target cells to the projected local window."""
    m,pm=local.metadata,prior.metadata
    origin=np.asarray(m['origin_xy']);size=np.asarray(m['shape'])[::-1]*m['resolution']
    corners=origin+np.array([[0,0],[1,0],[1,1],[0,1]])*size
    rotation=transform[:2,:2]
    mapped=(corners-transform[:2,2])@rotation
    lower,upper=mapped.min(0),mapped.max(0)
    if bounds is not None:
        lower=np.maximum(lower,bounds[0])
        upper=np.minimum(upper,bounds[1])
    lo=np.maximum(0,np.floor((lower-pm['origin_xy'])/pm['resolution']).astype(int))
    hi=np.minimum(np.asarray(pm['shape'])[::-1],np.ceil((upper-pm['origin_xy'])/pm['resolution']).astype(int))
    y,x=np.mgrid[lo[1]:max(lo[1],hi[1]),lo[0]:max(lo[0],hi[0])]
    x=x.ravel();y=y.ravel()
    xy=np.c_[x+.5,y+.5]*pm['resolution']+pm['origin_xy']
    return y,x,xy@rotation.T+transform[:2,2]


class ReferenceObstacles:
    """Keep observed obstructions on static free cells for one map association."""
    def __init__(self, *, confirm_scans=2, confirm_window_s=.5, person_margin_m=.2, person_min_score=None):
        if type(confirm_scans) is not int or confirm_scans < 2:
            raise ValueError('Person-adjacent obstacle confirmation requires at least two scans')
        if person_min_score is None:
            from perception.environment.layers import load_config
            person_min_score=load_config()['dynamic']['min_score']
        if type(person_min_score) not in (int,float) or not 0<=person_min_score<=1:
            raise ValueError('Invalid person confidence threshold')
        self.confirm_scans=confirm_scans
        self.confirm_window_s=confirm_window_s
        self.person_margin_m=person_margin_m
        self.person_min_score=person_min_score
        self.version=0
        self.key=None
        self.reset()

    def reset(self):
        if self.key is not None:
            self.version+=1
        self.key=None
        self.last=None
        self.hits=None
        self.blocked=()
        self.recent_people={}
        self.pending={}

    def _remember_people(self, scene, prior, transform, stamp):
        from perception.environment.person_objects import circle_indices, observed_objects

        self.recent_people={i:t for i,t in self.recent_people.items() if stamp-t<=RECENT_PERSON_S}
        people=scene.record.get('people',{})
        data=people.get('data',{})
        current=people.get('status')=='valid' and data.get('stamp_s')==stamp
        complete=current
        objects=observed_objects(scene.geometry)
        circles=[(obj['xy'],max(.55,obj['radius_m'])) for obj in objects]
        uncertain=[]
        if current:
            owned={obj['identity'][-1] for obj in objects}
            for track in data['tracks']:
                if (str(track.get('track_id')) in owned or not track.get('confirmed') or
                        track.get('state') not in ('observed','predicted')):
                    continue
                last=track.get('last_observed_stamp_s')
                box=np.asarray(track['box'],float)
                valid_box=box.shape==(8,) and np.isfinite(box).all() and box[7]>=self.person_min_score
                if type(last) not in (int,float) or not np.isfinite(last) or last>stamp:
                    complete=False
                    if valid_box:
                        uncertain.append((box[:2],.55))
                    continue
                age=stamp-last
                if 0<=age<=RECENT_PERSON_S and valid_box:
                    circles.append((box[:2],.55))
        near=set()
        for candidates,verified in ((circles,True),(uncertain,False)):
            for local_xy,radius in candidates:
                map_xy=(np.asarray(local_xy)-transform[:2,2])@transform[:2,:2]
                covered=circle_indices(prior,map_xy,radius+self.person_margin_m).tolist()
                near.update(covered)
                # Preserve temporal support only for verified tracks or objects.
                if verified:self.recent_people.update(dict.fromkeys(covered,stamp))
        return complete,near

    def _confirm_new(self, scene, prior, physical, points, indices, rotation, occupied, stamp, people_current, near):
        """Count distinct scans within a bounded window, finalizing outside person coverage."""
        delayed=np.flatnonzero([int(i) in near or int(i) in self.recent_people or int(i) in self.pending for i in indices])
        ready=np.ones(len(indices),bool)
        if not len(delayed):
            return ready
        fresh=np.zeros(len(delayed),bool)
        evidence=scene.geometry.layers.get('current_obstacle_hits')
        if evidence is not None:
            if evidence.dtype!=bool or evidence.shape!=occupied.shape:
                raise ValueError('Invalid current obstacle hit raster')
            for rows,y,x,_,_ in square_overlaps(points[delayed],rotation,prior.metadata['resolution'],
                                                   physical,include_contacts=False):
                fresh[rows]|=evidence[y,x]&occupied[y,x]
        for row,has_hit in zip(delayed,fresh):
            index=int(indices[row])
            previous,_=self.pending.get(index,((),-np.inf))
            scans=tuple(t for t in previous if 0<stamp-t<=self.confirm_window_s)
            if has_hit:
                scans=(*scans,stamp)[-self.confirm_scans:]
            if has_hit and people_current and index not in near and len(scans)==self.confirm_scans:
                self.pending.pop(index,None)
            else:
                ready[row]=False
                self.pending[index]=(scans,stamp)
        return ready

    def update(self, scene, prior, transform, key):
        stamp=scene.record['as_of']
        if self.key!=key:
            self.reset()
            self.key=key
            self.hits=np.full(prior.layers['occupancy'].shape,-np.inf)
        if self.last is not None and stamp<=self.last:return False
        local=scene.geometry
        layers=local.layers
        people_current,near=self._remember_people(scene,prior,transform,stamp)
        retention=max(self.confirm_window_s,local.metadata.get('obstacle_retention_s',2.))
        self.pending={i:v for i,v in self.pending.items() if stamp-v[1]<=retention}
        occupied=layers['occupancy']==100
        if 'navigation_source' in layers:
            occupied|=layers['navigation_source']==10
        if 'person_background_free' in layers:
            occupied&=~layers['person_background_free']
        if not occupied.any() and not self.blocked:
            self.last=stamp
            return False
        y,x,points=projection(prior,local,transform)
        selected=prior.layers['occupancy'][y,x]==0
        y,x,points=y[selected],x[selected],points[selected]
        if not len(x):
            self.last=stamp
            return False
        # A target square with any overlapping local hit remains blocked.
        cells=np.where(occupied,100,layers['occupancy'])
        cells[(cells==100)&~occupied]=-1
        physical=GridSnapshot(local.metadata,dict(occupancy=cells))
        rotation=transform[:2,:2].T
        hit=np.zeros(len(x),bool)
        rows=near_hits(points,transform[:2,:2],prior.metadata['resolution'],local.metadata,occupied)
        if len(rows):
            _,hit[rows]=overlap_states(points[rows],rotation,prior.metadata['resolution'],physical,cells)
        previous=self.hits[y,x]
        newly_occupied=np.flatnonzero(hit&~np.isfinite(previous))
        indices=np.ravel_multi_index((y[newly_occupied],x[newly_occupied]),self.hits.shape)
        confirmed=self._confirm_new(scene,prior,physical,points[newly_occupied],indices,rotation,occupied,
                                    stamp,people_current,near)
        added=newly_occupied[confirmed]
        # Every overlapping cell must be locally free and have a newer source
        # timestamp. Near-field restores cannot clear a hit.
        cleared=np.zeros(len(x),bool)
        observed=layers.get('last_observed')
        if observed is not None:
            recent=np.where(np.isfinite(observed)&(observed<=stamp+1e-6),observed,-np.inf)
            if 'near_field_free' in layers:
                recent[layers['near_field_free']]=-np.inf
            rows=np.flatnonzero(np.isfinite(previous)&~hit)
            if len(rows):
                cleared[rows],_=overlap_states(points[rows],rotation,prior.metadata['resolution'],
                    physical,cells,after=previous[rows],observed=recent)
        retained=hit&np.isfinite(previous)
        retained[added]=True
        self.hits[y[retained],x[retained]]=stamp
        self.hits[y[cleared],x[cleared]]=-np.inf
        self.last=stamp
        if len(added) or cleared.any():
            self.version+=1
            self.blocked=tuple(np.flatnonzero(np.isfinite(self.hits)).tolist())
        return bool(len(added))


def retain_obstacles(prior, blocked):
    if not blocked:return prior
    cells=prior.layers['occupancy'].copy()
    layers=dict(prior.layers,occupancy=cells)
    indices=np.asarray(blocked)
    if indices.dtype.kind not in 'iu' or indices.ndim!=1 or len(indices)>cells.size or (
            (indices<0)|(indices>=cells.size)).any():
        raise ValueError('Invalid retained reference obstacles')
    cells.flat[indices]=100
    cells.flags.writeable=False
    conditional=layers.get('conditional_obstacle')
    if conditional is not None:
        conditional=conditional.copy();conditional.flat[indices]=False;conditional.flags.writeable=False
        layers['conditional_obstacle']=conditional
    return GridSnapshot(dict(prior.metadata,
        snapshot_id='reference_obstacles:'+fingerprint([prior.metadata['snapshot_id'],blocked])),layers)


def near_hits(points, rotation, resolution, metadata, occupied):
    """Find potential occupied overlaps before testing exact intersections."""
    if not len(points) or not occupied.any():
        return np.empty(0,np.intp)
    from scipy.ndimage import maximum_filter
    r=metadata['resolution']
    radius=np.ceil((resolution/2*np.abs(rotation).sum(axis=1)+r/2)/r).astype(int)+1
    near=maximum_filter(occupied,size=(int(2*radius[1]+1),int(2*radius[0]+1)),mode='constant')
    ij=np.floor((points-metadata['origin_xy'])/r).astype(int)
    shape=np.asarray(occupied.shape)[::-1]
    possible=((ij>=-radius)&(ij<shape+radius)).all(axis=1)
    clipped=np.clip(ij,0,shape-1)
    return np.flatnonzero(possible&near[clipped[:,1],clipped[:,0]])


def reference_overlay_cells(prior, local, raw, local_from_map, *, bounds=None):
    """Return the mapped window and occupancy changes without copying the static raster."""
    m,pm=local.metadata,prior.metadata
    rotation=local_from_map[:2,:2]
    y,x,points=projection(prior,local,local_from_map,bounds=bounds)
    if not len(x):
        return y,x,points,np.zeros(0,bool),np.zeros(0,bool),0
    rows=near_hits(points,rotation,pm['resolution'],m,local.layers['occupancy']==100)
    ij=np.floor((points-m['origin_xy'])/m['resolution']).astype(int)
    shape=np.asarray(m['shape'])[::-1]
    hit=np.zeros(len(x),bool)
    if len(rows):
        _,hit[rows]=overlap_states(points[rows],rotation.T,pm['resolution'],local,raw)
    old=prior.layers['occupancy'][y,x]
    unknown=old==-1
    # Free centre is only a cheap necessary condition. Every accepted target
    # still goes through the complete overlap check below.
    inside=((ij>=0)&(ij<shape)).all(axis=1)
    rows=np.flatnonzero(inside&unknown&~hit);xx,yy=ij[rows].T
    rows=rows[(local.layers['occupancy'][yy,xx]==0)&(raw[yy,xx]==0)]
    free=np.zeros(len(x),bool)
    rejected=0
    if len(rows):
        free[rows],rejected=overlap_states(points[rows],rotation.T,pm['resolution'],local,raw)
    return y,x,points,hit,free,int(np.sum(rejected))


def mapped_people_background(people, contact, local):
    """Only a delegated person's verified free background can support a route."""
    if people.delegated:
        cells=contact.layers['occupancy']
        timed=(cells==100)&(local.layers['occupancy']==0)
        if timed.any():
            occupancy=cells.copy()
            occupancy[timed]=0
            occupancy.flags.writeable=False
            return GridSnapshot(contact.metadata,dict(occupancy=occupancy))


def add_unsupported_people_contact(prior, local, contact, raw, transform, y, x, points, hit, free):
    rotation=transform[:2,:2]
    resolution=prior.metadata['resolution']
    foreground=(contact.layers['occupancy']==100)&(local.layers['occupancy']!=100)
    rows=near_hits(points,rotation,resolution,local.metadata,foreground)
    rows=rows[~hit[rows]]
    if len(rows):
        _,contact_hit=overlap_states(points[rows],rotation.T,resolution,contact,raw)
        rows=rows[contact_hit]
    supported=prior.layers['occupancy'][y[rows],x[rows]]==0
    hit[rows[~supported]]=True
    free[rows]=False
    return int(supported.sum())


def reference_overlay(prior, local, raw, local_from_map, scene, *, people_contact=None):
    """Caller checks scene/association/asset first; reuse the planner's base SE2."""
    transform=np.asarray(local_from_map)
    report=dict(source_scene=scene.record['input_fingerprint'],source_as_of=scene.record['as_of'],
        source_layers=scene.record['geometry']['layer_binding'],source_prior=prior.metadata['snapshot_id'],
        local_from_map=transform.tolist(),projection='positive_area_SE2_overlap_at_current_base',
        unknown_to_free=0,occupied_overlaps_rejected=0,current_occupied_added=0,
        persistent=False,static_occupied_preserved=True,
        free_source='raw_local_free_and_verified_navigation_free')
    association=np.asarray(scene.record['prior']['map_from_local'])
    if np.arccos(np.clip(association[2,2],-1.,1.))>.15:
        return prior,dict(report,status='unavailable',reason='map_local_tilt_exceeds_planar_limit')
    y,x,points,hit,free,rejected=reference_overlay_cells(prior,local,raw,transform)
    if people_contact is not None:
        # Only verified free background can support a route behind a tracked person.
        # Keep contact evidence over every unknown, conditional wall and retained hit.
        report['timed_people_cells']=add_unsupported_people_contact(
            prior,local,people_contact,raw,transform,y,x,points,hit,free)
    if not len(x):return prior,dict(report,status='outside_prior')
    changed_hit=hit&(prior.layers['occupancy'][y,x]!=100)
    conditional=prior.layers.get('conditional_obstacle')
    # A current hit removes a static obstacle's conditional-free designation.
    clear_conditional=hit if conditional is not None else None
    report.update(status='valid',unknown_to_free=int(free.sum()),current_occupied_added=int(changed_hit.sum()),
                  occupied_overlaps_rejected=rejected)
    if not free.any() and not changed_hit.any() and not (conditional is not None and (conditional[y[hit],x[hit]]).any()):return prior,report
    cells=prior.layers['occupancy'].copy();cells[y[free],x[free]]=0;cells[y[hit],x[hit]]=100
    cells.flags.writeable=False;layers=dict(occupancy=cells)
    if conditional is not None:
        conditional=conditional.copy();conditional[y[clear_conditional],x[clear_conditional]]=False
        conditional.flags.writeable=False;layers['conditional_obstacle']=conditional
    return GridSnapshot(dict(prior.metadata,snapshot_id='reference_overlay:'+fingerprint(report),
        reference_overlay=report,layer_scope='temporary_reference_occupancy_and_risk'),layers),report
