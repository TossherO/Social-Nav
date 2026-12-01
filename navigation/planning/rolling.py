"""Bounded mapped pose searches along a reusable two-dimensional guide."""
import time

import numpy as np

from perception.environment.layers import GridSnapshot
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


class MappedGuide:
    def __init__(self, planner):
        self.planner=planner
        self.key=None
        self.costs=None
        self.path=None

    def target(self, static_grid, live_costs, start, target, key, distance, timing, *, detour):
        from .backend import GlobalPlanner
        from .costmap import build_costmap
        if self.planner.backend is None:
            self.planner.backend=GlobalPlanner(self.planner.config['native_library'])
        began=time.perf_counter()
        reused=False
        if detour:
            costs=live_costs
            self.path=None
        else:
            if self.key!=key:
                self.costs=build_costmap(static_grid,self.planner.geometry.inscribed_radius,self.planner.config)
                self.key=key
                self.path=None
            costs=self.costs
        route=None
        if self.path is not None:
            # Keep progress monotonic but abandon the cached corridor when the
            # measured search start has moved onto a different branch.
            point=np.argmin(np.linalg.norm(self.path-start[:2],axis=1))
            if np.linalg.norm(self.path[point]-start[:2])<=.45 and np.array_equal(self.path[-1],target[:2]):
                route=np.vstack([start[:2],self.path[point:]])
                reused=True
        if route is None:
            if outside(static_grid,target[:2]):
                return None,None,False
            s,g=cell_of(static_grid,start[:2]),cell_of(static_grid,target[:2])
            cells=()
            for candidate_costs in (costs,live_costs):
                if candidate_costs[s[1],s[0]]>=253 or candidate_costs[g[1],g[0]]>=253:
                    continue
                cells,_=self.planner.backend.search(candidate_costs,s,g,'astar')
                if len(cells) or candidate_costs is live_costs:
                    break
            if len(cells):
                xy=(cells+.5)*static_grid.metadata['resolution']+static_grid.metadata['origin_xy']
                route=np.vstack([start[:2],xy,target[:2]])
            elif np.linalg.norm(start[:2]-target[:2])<=distance:
                route=np.vstack([start[:2],target[:2]])
            if not detour and (not len(cells) or candidate_costs is costs):
                self.path=route
        timing['rolling_guide']=(time.perf_counter()-began)*1000
        if route is None:
            return None,None,reused
        lengths=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(route,axis=0),axis=1))]
        return route,lengths,reused


def cropped_search_grid(grid, costs, clearance, points, padding):
    resolution=grid.metadata['resolution']
    origin=np.asarray(grid.metadata['origin_xy'])
    lower=np.floor((points.min(axis=0)-padding-origin)/resolution).astype(int)
    upper=np.ceil((points.max(axis=0)+padding-origin)/resolution).astype(int)+1
    lower=np.maximum(lower,0)
    upper=np.minimum(upper,grid.metadata['shape'][::-1])
    x,y=lower
    w,h=upper
    window=np.s_[y:h,x:w]
    cells=np.ascontiguousarray(grid.layers['occupancy'][window])
    metadata=dict(grid.metadata,shape=list(cells.shape),origin_xy=(origin+lower*resolution).tolist())
    return (GridSnapshot(metadata,dict(occupancy=cells)),np.ascontiguousarray(costs[window]),
            np.ascontiguousarray(clearance[window]))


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
