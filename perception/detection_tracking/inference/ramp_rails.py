"""Exclude static ramp-side fixtures from the dynamic person stream."""

import numpy as np

from .geometry import corners_xy, transform_boxes, validate_transform


class RampRailFilter:
    def __init__(self, asset, max_association_age_s):
        self.grid = asset.snapshot
        self.max_association_age_s = max_association_age_s
        self.flanks = []
        for polygon in asset.ramp_polygons:
            _, _, axes = np.linalg.svd(polygon - polygon.mean(axis=0), full_matrices=False)
            projected = polygon @ axes.T
            low, high = projected.min(axis=0), projected.max(axis=0)
            length, width = high - low
            if length >= 2 * width > 0:
                self.flanks.append((axes, low, high))

    def mask(self, boxes, local_from_lidar, association, row, stamp):
        keep = np.ones(len(boxes), dtype=bool)
        meta = self.grid.metadata
        measured = association.get('measurement_stamp_s')
        if (not len(boxes) or not self.flanks or not association.get('valid')
                or (association.get('map_id'), association.get('map_frame')) != (meta.get('map_id'), meta['frame_id'])
                or (association.get('local_session_id'), association.get('local_generation'), association.get('local_frame'))
                    != (row['session_id'], row['generation'], row['frame_id'])
                or association.get('stamp_s') != stamp or measured is None
                or not 0 <= stamp - measured <= self.max_association_age_s):
            return keep
        try:
            mapped = validate_transform(association['map_from_local']) @ local_from_lidar
            map_boxes = transform_boxes(boxes, mapped)
        except (KeyError, ValueError):
            return keep

        cells = self.grid.layers['occupancy']
        resolution = meta['resolution']
        indices = np.floor((map_boxes[:, :2] - meta['origin_xy']) / resolution).astype(int)
        inside = ((indices >= 0) & (indices < np.asarray(cells.shape[::-1]))).all(axis=1)
        for i in np.flatnonzero(inside):
            x, y = indices[i]
            if cells[y, x] != 100:
                continue
            corners = corners_xy(map_boxes[i])
            for axes, low, high in self.flanks:
                footprint = corners @ axes.T
                lower, upper = footprint.min(axis=0), footprint.max(axis=0)
                if lower[0] < low[0] or upper[0] > high[0]:
                    continue
                side_gap = max(low[1] - upper[1], lower[1] - high[1])
                # Leave at least one static-grid cell between the box and the
                # ramp, and only consider fixtures immediately beside it.
                if resolution <= side_gap <= .50:
                    keep[i] = False
                    break
        return keep
