"""Project local evidence onto the static raster used for reference planning."""
import numpy as np

from perception.environment.context import fingerprint
from perception.environment.geometry import square_overlaps
from perception.environment.navigation import planar_projection_allowed
from perception.environment.layers import MAP_EVIDENCE_LAYER, GridSnapshot, map_evidence_window


def flat_navigation(grid):
    return (grid.metadata.get('navigation_fusion') or {}).get('method') == 'flat_static_map'


def unresolved_obstacles(raw):
    """Keep expiry evidence where the navigation view has no verified static free support."""
    from perception.environment.obstacle_memory import EXPIRY_LAYER
    pending=raw.layers.get(EXPIRY_LAYER)
    proof=raw.metadata.get('navigation_fusion') or {}
    if pending is None or not (proof.get('static_free_baseline') or flat_navigation(raw)):
        return pending
    source=raw.layers['navigation_source']
    restored=(raw.layers['navigation_occupancy']==0)&((source==3)|(source==4))
    return pending&~restored


def current_contact(local, raw):
    """Project live obstacles once. The destination already contains static walls."""
    if not flat_navigation(raw):
        return local
    cells=local.layers['occupancy']
    static_only=(cells==100)&(raw.layers['navigation_source']==5)&(raw.layers['occupancy']!=100)
    if not static_only.any():
        return local
    live=cells.copy()
    live[static_only]=-1
    return GridSnapshot(local.metadata,dict(occupancy=live))


def overlap_states(points, rotation, target_resolution, local, raw):
    """A target cell is free only when all positive-area local overlaps are free.

    Only raw local FREE can supply missing prior evidence. Derived static support
    and predicted person background cannot recursively clear the static unknowns.
    """
    cells=local.layers['occupancy']
    free=np.ones(len(points),bool);hit=np.zeros(len(points),bool)
    for rows,y,x,outside,_ in square_overlaps(points,rotation,target_resolution,local,include_contacts=False):
        free[outside]=False
        free[rows]&=(cells[y,x]==0)&(raw[y,x]==0)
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


def apply_map_keepout(prior, blocked):
    """Mark the cells selected by a request's map keepouts."""
    if not blocked:return prior
    cells=prior.layers['occupancy'].copy()
    layers=dict(prior.layers,occupancy=cells)
    indices=np.asarray(blocked)
    if indices.dtype.kind not in 'iu' or indices.ndim!=1 or len(indices)>cells.size or (
            (indices<0)|(indices>=cells.size)).any():
        raise ValueError('Invalid map keepout cells')
    cells.flat[indices]=100
    cells.flags.writeable=False
    conditional=layers.get('conditional_obstacle')
    if conditional is not None:
        conditional=conditional.copy();conditional.flat[indices]=False;conditional.flags.writeable=False
        layers['conditional_obstacle']=conditional
    return GridSnapshot(dict(prior.metadata,
        snapshot_id='map_keepout:'+fingerprint([prior.metadata['snapshot_id'],blocked])),layers)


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


def project_expiry_unknown(prior, local, local_from_map, points, expiry):
    """Project local cells awaiting reobservation by positive-area overlap."""
    pending=np.zeros(len(points),bool)
    if expiry is None:
        return pending
    if expiry.dtype!=bool or expiry.shape!=local.layers['occupancy'].shape:
        raise ValueError('Invalid obstacle expiry raster')
    rotation=local_from_map[:2,:2]
    resolution=prior.metadata['resolution']
    rows=near_hits(points,rotation,resolution,local.metadata,expiry)
    for indices,y,x,_,_ in square_overlaps(points[rows],rotation.T,resolution,local,include_contacts=False):
        pending[rows[indices]]|=expiry[y,x]
    return pending


def projected_unresolved_obstacles(prior, local, transform, y, x, points, raw, *, flat_prior=None):
    """Preserve the static destination's own evidence across grid projection."""
    pending = project_expiry_unknown(prior,local,transform,points,unresolved_obstacles(raw))
    _preserve_static_free(pending,prior,y,x,raw,flat_prior)
    return pending


def _preserve_static_free(pending, prior, y, x, raw, flat_prior):
    if flat_prior is not None:
        rows = np.flatnonzero(pending & (prior.layers['occupancy'][y,x] == 0))
        yy, xx = y[rows], x[rows]
        measured, manual = flat_prior.measured[yy,xx], flat_prior.manual[yy,xx]
        if not raw.metadata['navigation_fusion'].get('replay_fixed_map',False):
            stamp = raw.metadata['stamp_s']
            measured &= flat_prior.dates[yy,xx] <= stamp
            manual &= flat_prior.manual_available_from[yy,xx] <= stamp
        pending[rows[measured | manual]] = False


def native_reference_overlay_cells(prior, local, raw, local_from_map, *, people_contact=None,
                                   flat_prior=None, bounds=None, person_objects=None):
    """Read mapped flat evidence in the destination cells that originally received it."""
    if not flat_navigation(raw):
        return None
    source_window = map_evidence_window(raw.metadata, raw.layers)
    if source_window is None:
        return None
    from perception.environment.flat_map import (CURRENT_HIT, GROUND_DROP, PARKING_FREE, PARKING_UNKNOWN,
                                                 PENDING, RETAINED, confirmed_local_free, parking_cleared)
    from perception.environment.person_objects import observed_objects

    evidence = raw.layers[MAP_EVIDENCE_LAYER]
    m = prior.metadata
    resolution = m['resolution']
    origin = np.asarray(m['origin_xy'])
    offset = np.asarray(m.get('source_window_xyxy', (0, 0))[:2])
    start, end = np.asarray(source_window).reshape(2, 2)-offset
    lower, upper = np.maximum(start, 0), np.minimum(end, m['shape'][::-1])
    if bounds is not None:
        lower = np.maximum(lower, np.floor((bounds[0]-origin)/resolution).astype(int))
        upper = np.minimum(upper, np.ceil((bounds[1]-origin)/resolution).astype(int))
    y, x = np.mgrid[lower[1]:max(lower[1], upper[1]), lower[0]:max(lower[0], upper[0])]
    y, x = y.ravel(), x.ravel()
    states = evidence[y-start[1], x-start[0]]
    old = prior.layers['occupancy'][y, x]
    hit = (states == CURRENT_HIT) | (states == RETAINED) | (states == GROUND_DROP)
    cleared = parking_cleared(states)
    free = ((old == -1) & confirmed_local_free(states)) | (states == PARKING_FREE)
    pending = (old != 100) & (states == PENDING)
    _preserve_static_free(pending, prior, y, x, raw, flat_prior)
    pending |= states == PARKING_UNKNOWN
    timed = 0
    objects = observed_objects(raw) if person_objects is None else person_objects
    if len(x) and objects:
        centres = np.c_[x+.5, y+.5]*resolution + origin
        points = centres @ local_from_map[:2,:2].T + local_from_map[:2,2]
        timed = _add_native_people_contact(prior, local, objects, local_from_map, y, x, points,
                                           hit, free, people_contact)
        pending &= ~hit
    return y, x, hit, free, pending, timed, cleared


def _add_native_people_contact(prior, local, objects, transform, y, x, points, hit, free, people_contact):
    """Project the independently observed person circles from the local frame."""
    from perception.environment.person_objects import circle_indices

    rotation = transform[:2,:2]
    resolution = prior.metadata['resolution']
    cells = local.layers['occupancy']
    circles = np.zeros_like(cells, dtype=bool)
    for obj in objects:
        circles.flat[circle_indices(local, obj['xy'], obj['radius_m'])] = True
    hard_cells = circles if people_contact is None else circles & (cells != 0)
    rows = near_hits(points, rotation, resolution, local.metadata, circles)
    rows = rows[~hit[rows]]
    person_hit = np.zeros(len(rows), bool)
    hard_contact = np.zeros(len(rows), bool)
    for indices, yy, xx, _, _ in square_overlaps(points[rows], rotation.T, resolution, local,
                                                  include_contacts=False):
        person_hit[indices] |= circles[yy, xx]
        hard_contact[indices] |= hard_cells[yy, xx]
    supported = person_hit & ~hard_contact & (prior.layers['occupancy'][y[rows], x[rows]] == 0)
    hit[rows[person_hit & ~supported]] = True
    free[rows[person_hit]] = False
    return int(supported.sum())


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


def reference_overlay(prior, local, raw, local_from_map, scene, *, people_contact=None, flat_prior=None, asset=None):
    """Caller checks scene/association/asset first; reuse the planner's base SE2."""
    transform=np.asarray(local_from_map)
    report=dict(source_scene=scene.record['input_fingerprint'],source_as_of=scene.record['as_of'],
        source_layers=scene.record['geometry']['layer_binding'],source_prior=prior.metadata['snapshot_id'],
        local_from_map=transform.tolist(),projection='positive_area_SE2_overlap_at_current_base',
        unknown_to_free=0,occupied_overlaps_rejected=0,current_occupied_added=0,
        persistent=False,hard_static_occupied_preserved=True,
        free_source='raw_local_free_and_verified_navigation_free')
    association=np.asarray(scene.record['prior']['map_from_local'])
    if not planar_projection_allowed(association, asset, scene.geometry.metadata.get('world_from_lidar')):
        return prior,dict(report,status='unavailable',reason='map_local_tilt_exceeds_planar_limit')
    native=native_reference_overlay_cells(prior,local,scene.geometry,transform,
                                          people_contact=people_contact,flat_prior=flat_prior)
    if native is None:
        local=current_contact(local,scene.geometry)
        y,x,points,hit,free,rejected=reference_overlay_cells(prior,local,raw,transform)
        if people_contact is not None:
            # A tracked person stays in the reference over unsupported background.
            report['timed_people_cells']=add_unsupported_people_contact(
                prior,local,people_contact,raw,transform,y,x,points,hit,free)
        pending=projected_unresolved_obstacles(prior,local,transform,y,x,points,scene.geometry,flat_prior=flat_prior)
        cleared = np.zeros(len(x), bool)
    else:
        y,x,hit,free,pending,timed,cleared=native
        rejected=0
        report.update(projection='native_static_map_cells',free_source='verified_native_local_free')
        if people_contact is not None:
            report['timed_people_cells']=timed
    if not len(x):return prior,dict(report,status='outside_prior')
    old=prior.layers['occupancy'][y,x]
    conditional=prior.layers.get('conditional_obstacle')
    soft=conditional[y,x] if conditional is not None and not flat_navigation(scene.geometry) else np.zeros(len(x),bool)
    pending&=((old!=100)|soft|cleared)&~hit
    free&=~pending
    report['pending_reobservation']=int(pending.sum())
    if cleared.any():
        report['parking_prior_cleared'] = int(cleared.sum())
    changed_hit=hit&(old!=100)
    clear_conditional=(hit|pending)&soft
    report.update(status='valid',unknown_to_free=int(free.sum()),current_occupied_added=int(changed_hit.sum()),
                  occupied_overlaps_rejected=rejected)
    if not (free|changed_hit|clear_conditional|pending).any():return prior,report
    cells=prior.layers['occupancy'].copy()
    cells[y[free],x[free]]=0
    cells[y[hit],x[hit]]=100
    cells[y[pending],x[pending]]=-1
    cells.flags.writeable=False;layers=dict(occupancy=cells)
    if conditional is not None:
        conditional=conditional.copy();conditional[y[clear_conditional],x[clear_conditional]]=False
        conditional.flags.writeable=False;layers['conditional_obstacle']=conditional
    return GridSnapshot(dict(prior.metadata,snapshot_id='reference_overlay:'+fingerprint(report),
        reference_overlay=report,layer_scope='temporary_reference_occupancy_and_risk'),layers),report
