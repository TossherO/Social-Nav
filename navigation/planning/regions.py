"""Planar tests shared by navigation and semantic goals."""
import numpy as np


def inside(point, polygon):
    """Boundary-inclusive point in a simple, not necessarily convex polygon."""
    p = np.asarray(point, float)
    v = np.asarray(polygon, float)
    crossed = False
    for a, b in zip(v, np.roll(v, -1, axis=0)):
        edge, delta = b-a, p-a
        if abs(edge[0]*delta[1]-edge[1]*delta[0]) <= 1e-9 and np.dot(delta, p-b) <= 1e-9:
            return True
        if (a[1] > p[1]) != (b[1] > p[1]) and p[0] < a[0]+(p[1]-a[1])*edge[0]/edge[1]:
            crossed = not crossed
    return crossed


def distance_to_region(point, polygon):
    point = np.asarray(point,dtype=float)
    if inside(point,polygon):
        return 0.
    vertices = np.asarray(polygon,dtype=float)
    best = float('inf')
    for a,b in zip(vertices,np.roll(vertices,-1,axis=0)):
        edge=b-a; length=float(edge@edge)
        t=0. if length == 0 else float(np.clip((point-a)@edge/length,0.,1.))
        best=min(best,float(np.linalg.norm(point-(a+t*edge))))
    return best


def ramp_stop_conflict(point, polygons, geometry):
    """Keep the full body clear for any final heading within the arrival radius."""
    if not polygons:
        return False
    if geometry is None:
        return True
    from navigation.control.tracking import load_config
    clearance = geometry.radius + load_config()['goal_position_tolerance_m']
    return any(distance_to_region(point[:2], p) <= clearance for p in polygons)
