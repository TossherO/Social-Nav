"""Refine projected collisions without replacing the local collision map."""

import numpy as np

from perception.environment.layers import GridSnapshot
from perception.environment.person_objects import circle_indices, observed_objects
from .footprint import polygon_status, polygon_cells


def parking_margin_grid(snapshot, geometry, body, request, local_goal, raw):
    """Check the extra front allowance separately. Always check body on the original grid."""
    contacts = request['t3_parking']['contacts']
    if body is geometry:
        return snapshot
    origin = np.asarray(snapshot.metadata['origin_xy'])
    r = snapshot.metadata['resolution']
    cells = snapshot.layers['occupancy']
    # Only inspect the final pose. Never turn an unknown into an approved contact.
    polygon = geometry.polygon(local_goal)
    lo = np.maximum(0, np.floor((polygon.min(axis=0)-origin)/r).astype(int))
    hi = np.minimum(cells.shape[::-1], np.floor((polygon.max(axis=0)-origin)/r).astype(int)+1)
    y, x = np.mgrid[lo[1]:hi[1],lo[0]:hi[0]]
    y, x = y.ravel(), x.ravel()
    if not x.size:
        return snapshot
    centres = origin + (np.column_stack((x,y))+.5)*r
    front = polygon_cells(polygon, centres, r/2) & ~polygon_cells(body.polygon(local_goal), centres, r/2)
    # Only the extra strip can qualify. Keep the measured body untouched.
    y, x = y[front], x[front]
    flat = y*cells.shape[1]+x
    allowed = np.zeros(flat.size, dtype=bool)
    if contacts:
        goal = np.asarray(request['goal'])
        yaw = local_goal[2] - goal[2]
        c, s = np.cos(yaw), np.sin(yaw)
        # Contact coordinates are relative to the requested base_link pose.
        xy = (np.asarray(contacts)-goal[:2]) @ np.array([[c,s],[-s,c]]) + geometry.to_base(local_goal)[:2]
        ij = np.floor((xy-origin)/r).astype(int)
        ij = ij[((ij >= lo) & (ij < hi)).all(axis=1)]
        allowed = (cells[y,x] == 100) & np.isin(flat, ij[:,1]*cells.shape[1]+ij[:,0])
    layers = raw.layers
    if all(k in layers for k in ('ground_support','ground_conflict','current_obstacle_hits','obstacle_expiry_unknown')):
        allowed |= ((cells[y,x] == -1) & (layers['occupancy'][y,x] == -1)
                    & layers['ground_support'][y,x] & ~layers['ground_conflict'][y,x]
                    & ~layers['current_obstacle_hits'][y,x] & ~layers['obstacle_expiry_unknown'][y,x])
    indices = flat[allowed]
    for obj in observed_objects(raw):
        if not indices.size:
            return snapshot
        # Both lists contain unique grid indices.
        indices = np.setdiff1d(indices, circle_indices(snapshot, obj['xy'], obj['radius_m']), assume_unique=True)
    if not indices.size:
        return snapshot
    margin = cells.copy()
    margin.flat[indices] = 0
    margin.flags.writeable = False
    return GridSnapshot(snapshot.metadata, dict(occupancy=margin))


class FootprintView:
    """Preserve independent local exclusions before checking native evidence."""

    def __init__(self, snapshot, raw, evidence, objects):
        self.snapshot = snapshot
        self.evidence = evidence
        self.direct = snapshot
        if evidence is None:
            self.check = polygon_status
            return

        cells = snapshot.layers['occupancy']
        projected = raw.layers['navigation_occupancy']
        keep = (cells != 0) & (cells != projected)
        for obj in objects:
            keep.flat[circle_indices(snapshot, obj['xy'], obj['radius_m'])] = True
        local = np.where(keep, cells, 0).astype(np.int8, copy=False)
        local.flags.writeable = False
        self.direct = GridSnapshot(snapshot.metadata, dict(occupancy=local))
        self.check = self._check

    def coarse_grid(self, start_xy, radius):
        """Defer coarse rejections only near a projected obstruction."""
        if self.evidence is None:
            return self.snapshot
        cells = self.snapshot.layers['occupancy']
        meta = self.snapshot.metadata
        origin, resolution = np.asarray(meta['origin_xy']), meta['resolution']
        lower = np.clip(np.floor((start_xy-radius-origin)/resolution).astype(int), 0, cells.shape[::-1])
        upper = np.clip(np.floor((start_xy+radius-origin)/resolution).astype(int)+1, 0, cells.shape[::-1])
        region = np.s_[lower[1]:upper[1], lower[0]:upper[0]]
        if np.any(cells[region] != self.direct.layers['occupancy'][region]):
            return self.direct
        return self.snapshot

    def _check(self, snapshot, polygon, margin):
        if snapshot is not self.snapshot:
            raise ValueError('Footprint evidence grid mismatch')
        local = polygon_status(snapshot, polygon, margin)
        if local in ('free', 'outside'):
            return local
        direct = polygon_status(self.direct, polygon, margin)
        if direct != 'free':
            return direct
        return self.evidence.status(polygon, margin)
