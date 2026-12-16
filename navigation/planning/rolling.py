"""Bounded mapped pose searches along a reusable two-dimensional guide."""

import numpy as np

from perception.environment.layers import GridSnapshot
from perception.environment.obstacle_memory import EXPIRY_LAYER
from .footprint import wrap
from .inputs import cell_of, outside
from .rollout import reference_actions


def eligible(request, settings):
    return ('rolling_horizon_m' in settings and request.get('mode')=='mapped' and
            request.get('completion_policy','goal')=='goal' and
            not any(name in request for name in ('use_local_approach','follow_last_evidence_binding',
                'route_goal_selection','route_target')))


def next_target(request, index):
    points=request.get('route_waypoints',())
    final=np.asarray(request['goal'],float)
    if type(index) is not int or not 0<=index<=len(points):
        raise ValueError('invalid_route_index')
    if index==len(points):
        return final,True
    point=np.asarray(points[index],float)
    return (final,True) if index==len(points)-1 and np.array_equal(point,final[:2]) else (point,False)


def released_cells(previous, current):
    """Locate temporary exclusions whose overlapping local cells now support passage."""
    from .overlay import flat_navigation, unresolved_obstacles
    old, new = previous.metadata, current.metadata
    resolution = new['resolution']
    flat = flat_navigation(current)
    if (old['resolution'] != resolution or old['frame_id'] != new['frame_id'] or
            flat_navigation(previous) != flat):
        return np.empty((0,2))
    displacement = (np.asarray(new['origin_xy']) - old['origin_xy']) / resolution
    shift = np.rint(displacement).astype(int)
    if not np.allclose(displacement, shift, atol=1e-7, rtol=0.):
        return np.empty((0,2))
    lower = np.maximum(0, -shift)
    upper = np.minimum(new['shape'][::-1], np.asarray(old['shape'][::-1])-shift)
    if np.any(upper <= lower):
        return np.empty((0,2))
    x, y = lower
    w, h = upper
    dx, dy = shift
    old_window = np.s_[y+dy:h+dy,x+dx:w+dx]
    new_window = np.s_[y:h,x:w]
    if flat:
        from perception.environment.flat_map import CURRENT_HIT, RETAINED
        source = previous.layers['navigation_source'][old_window]
        blocked = (source == CURRENT_HIT) | (source == RETAINED)
        pending = previous.layers.get(EXPIRY_LAYER)
        if pending is not None:
            blocked |= (previous.layers['navigation_occupancy'][old_window] == -1) & pending[old_window]
        free = current.layers['navigation_occupancy'][new_window] == 0
    else:
        blocked = previous.layers['occupancy'][old_window] == 100
        free = current.layers['occupancy'][new_window] == 0
        old_pending = unresolved_obstacles(previous)
        new_pending = unresolved_obstacles(current)
        if old_pending is not None:
            blocked |= old_pending[old_window]
        if new_pending is not None:
            free &= ~new_pending[new_window]
    rows, cols = np.nonzero(blocked & free)
    return (np.c_[cols, rows] + lower + .5) * resolution + new['origin_xy']


def retain_released_cells(grid, observed, *, min_stamp):
    """Keep earlier releases only while the same cells are still passable in view."""
    from .overlay import flat_navigation, unresolved_obstacles
    m=grid.metadata
    points=(observed[:,:2]-m['origin_xy'])/m['resolution']-.5
    cells=np.rint(points).astype(int)
    aligned=(abs(points-cells)<=1e-7).all(axis=1)
    inside=((cells>=0)&(cells<np.asarray(m['shape'][::-1]))).all(axis=1)
    rows=np.flatnonzero(aligned&inside&(observed[:,2]>=min_stamp))
    x,y=cells[rows].T
    if flat_navigation(grid):
        free=grid.layers['navigation_occupancy'][y,x]==0
    else:
        free=grid.layers['occupancy'][y,x]==0
        pending=unresolved_obstacles(grid)
        if pending is not None:
            free&=~pending[y,x]
    return observed[rows[free]]


def path_distance(poses):
    return float(np.linalg.norm(np.diff(np.asarray(poses)[:,:2],axis=0),axis=1).sum())


def required_score_gain(settings, old_score):
    return max(settings['rolling_reselect_gain_m'],old_score*settings['rolling_reselect_gain_fraction'])


def guide_heading(route, arc, distance, lookahead):
    """Heading along the outgoing corridor across the rolling overlap distance."""
    end=min(distance+lookahead,arc[-1])
    if end<=distance:
        return None
    ahead=np.stack([np.interp([distance,end],arc,coordinate) for coordinate in route.T],axis=1)
    delta=ahead[1]-ahead[0]
    return float(np.arctan2(delta[1],delta[0])) if np.hypot(*delta)>1e-6 else None


def through_corner(route, arc, outgoing, lookahead):
    """Return a tangent and the inward shift of a quadratic corner midpoint."""
    if outgoing is None or arc[-1] < lookahead:
        return outgoing, None
    incoming = guide_heading(route, arc, arc[-1]-lookahead, lookahead)
    if incoming is None:
        return outgoing, None
    turn = wrap(outgoing-incoming)
    if abs(turn) >= np.pi * .75:
        return outgoing, None
    tangent = float(wrap(incoming + .5*turn))
    # Keep at least half the 0.5 m free-waypoint visit radius for tracking.
    offset = np.clip(.5*lookahead*np.sin(.5*turn), -.25, .25)
    return tangent, offset*np.array([-np.sin(tangent), np.cos(tangent)])


def relevant_releases(points, tail, radius):
    """Select released cells near a plausible route between the splice and endpoint."""
    start, finish = tail[[0, -1], :2]
    via = np.linalg.norm(points-start, axis=1)+np.linalg.norm(points-finish, axis=1)
    return via <= path_distance(tail)+2*radius


def reselection_anchor(poses, cursor, minimum):
    """Keep a short translation ahead of the controller in the current direction."""
    path, actions, _ = reference_actions(poses)
    if len(path) != len(poses) or cursor >= len(actions) or abs(actions[cursor]) != 1:
        return None
    length = 0.
    for index in range(cursor+1, len(actions)):
        if actions[index] != actions[cursor]:
            return None
        length += np.linalg.norm(path[index,:2]-path[index-1,:2])
        if length >= minimum:
            return index
    return None


class MappedGuide:
    def __init__(self, planner):
        self.planner=planner
        self.key=None
        self.costs=None
        self.path=None

    def _search(self, grid, costs, start, target):
        s,g=cell_of(grid,start[:2]),cell_of(grid,target[:2])
        if costs[s[1],s[0]]>=253 or costs[g[1],g[0]]>=253:
            return None
        cells,_=self.planner.backend.search(costs,s,g,'astar')
        if len(cells):
            xy=(cells+.5)*grid.metadata['resolution']+grid.metadata['origin_xy']
            return np.vstack([start[:2],xy,target[:2]])
        return None

    def outgoing_heading(self, grid, costs, start, target, lookahead):
        if outside(grid,target[:2]) or np.linalg.norm(start[:2]-target[:2])<1e-6:
            return None
        route=self._search(grid,costs,start,target)
        if route is None:
            return None
        arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(route,axis=0),axis=1))]
        return guide_heading(route,arc,0.,lookahead)

    def target(self, static_grid, live_costs, start, target, key, distance, *, detour, reselect=False):
        from .backend import GlobalPlanner
        from .costmap import build_costmap
        if self.planner.backend is None:
            self.planner.backend=GlobalPlanner(self.planner.config['native_library'])
        reused=False
        if reselect or detour:
            costs=live_costs
            if not reselect:
                self.path=None
        else:
            if self.key!=key:
                self.costs=build_costmap(static_grid,self.planner.geometry.inscribed_radius,self.planner.config)
                self.key=key
                self.path=None
            costs=self.costs
        route=None
        if not reselect and self.path is not None:
            # Keep progress monotonic but abandon the cached corridor when the
            # measured search start has moved onto a different branch.
            point=np.argmin(np.linalg.norm(self.path-start[:2],axis=1))
            if np.linalg.norm(self.path[point]-start[:2])<=.45 and np.array_equal(self.path[-1],target[:2]):
                route=np.vstack([start[:2],self.path[point:]])
                reused=True
        if route is None:
            if outside(static_grid,target[:2]):
                return None,None,False
            candidates=(live_costs,) if costs is live_costs else (costs,live_costs)
            for candidate_costs in candidates:
                route=self._search(static_grid,candidate_costs,start,target)
                if route is not None:
                    break
            found=route is not None
            if not found and np.linalg.norm(start[:2]-target[:2])<=distance:
                route=np.stack([start[:2],target[:2]])
            if not (detour or reselect) and (not found or candidate_costs is costs):
                self.path=route
        if route is None:
            return None,None,reused
        lengths=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(route,axis=0),axis=1))]
        return route,lengths,reused


def cropped_occupancy(grid, points, padding, *, max_cells=None):
    resolution=grid.metadata['resolution']
    origin=np.asarray(grid.metadata['origin_xy'])
    lower=np.floor((points.min(axis=0)-padding-origin)/resolution).astype(int)
    upper=np.ceil((points.max(axis=0)+padding-origin)/resolution).astype(int)+1
    lower=np.maximum(lower,0)
    upper=np.minimum(upper,grid.metadata['shape'][::-1])
    if max_cells is not None and (np.any(upper<=lower) or int(np.prod(upper-lower))>max_cells):
        raise ValueError('occupancy_crop_empty_or_over_budget')
    x,y=lower
    w,h=upper
    window=np.s_[y:h,x:w]
    cells=np.ascontiguousarray(grid.layers['occupancy'][window])
    metadata=dict(grid.metadata,shape=list(cells.shape),origin_xy=(origin+lower*resolution).tolist())
    return GridSnapshot(metadata,dict(occupancy=cells)),window


def cropped_search_grid(grid, costs, clearance, points, padding):
    snapshot,window=cropped_occupancy(grid,points,padding)
    return snapshot,np.ascontiguousarray(costs[window]),np.ascontiguousarray(clearance[window])


def overlap_index(poses, start_index, distance, overlap):
    path,actions,_=reference_actions(poses)
    if len(path)!=len(poses) or not len(actions):
        return None
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1))]
    limit=arc[-1]-overlap
    for index in range(len(path)-2,start_index,-1):
        if arc[index]>limit or arc[index]-arc[start_index]<distance:
            continue
        if abs(actions[index])==1 and actions[index-1]==actions[index]:
            return index
    return None


def splice_matches(prefix, continuation, *, waypoint=False):
    if (len(prefix)<2 or len(continuation)<2 or
            np.linalg.norm(prefix[-1,:2]-continuation[0,:2])>1e-6 or
            abs(wrap(prefix[-1,2]-continuation[0,2]))>1e-6):
        return False
    old,old_actions,_=reference_actions(prefix)
    new,new_actions,_=reference_actions(continuation)
    if not len(old_actions) or not len(new_actions):
        return False
    if abs(old_actions[-1])!=1 or new_actions[0]!=old_actions[-1]:
        # At a semantic waypoint keep the explicit stop/rotation/reversal in
        # the path. DWA detects it as an action boundary.
        return waypoint
    a=old[-1,:2]-old[-2,:2]
    b=new[1,:2]-new[0,:2]
    return (abs(wrap(old[-1,2]-new[0,2]))<1e-6 and
            a@b>=np.cos(.35)*np.linalg.norm(a)*np.linalg.norm(b))
