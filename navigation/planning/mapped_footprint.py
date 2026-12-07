"""Refine projected collisions without replacing the local collision map."""

import numpy as np

from perception.environment.layers import GridSnapshot
from perception.environment.person_objects import circle_indices
from .footprint import polygon_status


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
