"""Exclude static ramp-side fixtures from the dynamic person stream."""

import numpy as np

from perception.mapping_localization.surveyed_slope import ramp_axes
from .geometry import corners_xy, transform_boxes, validate_transform


SIDE_WIDTH_M = .25
INNER_MARGIN_M = .18
END_EXTENSION_M = .25
PARKING_CORNER_M = 1.
RAIL_HEIGHT_M = (.48, 1.20)
GROUND_RETURN_HEIGHT_M = .12
MIN_RAIL_RETURNS = 20
MAX_OTHER_RETURNS = 1


class RampRailFilter:
    def __init__(self, asset, max_association_age_s, *, body_box=None, base_from_lidar=None):
        self.grid = asset.snapshot
        self.body_box = body_box
        if body_box is not None:
            self.base_from_lidar = validate_transform(base_from_lidar)
        self.max_association_age_s = max_association_age_s
        self.flanks = []
        self.parking = getattr(asset, 'parking_mask', None)
        self.corners = []
        if self.parking is not None:
            self.parking_origin = asset.flat_prior.origin
        for polygon in asset.ramp_polygons:
            axes = ramp_axes(polygon).astype(float)
            projected = polygon @ axes.T
            low, high = projected.min(axis=0), projected.max(axis=0)
            length, width = high - low
            if length >= 2 * width > 0:
                start, end = low[0]-END_EXTENSION_M, high[0]+END_EXTENSION_M
                self.flanks.extend((
                    (axes, np.array([start, low[1]-SIDE_WIDTH_M]), np.array([end, low[1]+INNER_MARGIN_M])),
                    (axes, np.array([start, high[1]-INNER_MARGIN_M]), np.array([end, high[1]+SIDE_WIDTH_M])),
                ))
                if self.parking is not None:
                    # Beyond the rail ends, only consider echoes outside the ramp lane.
                    for start in (low[0] - PARKING_CORNER_M, high[0]):
                        for side in (low[1] - PARKING_CORNER_M, high[1]):
                            corner = np.array([start, side])
                            self.corners.append((axes, corner, corner + PARKING_CORNER_M))

    def mask(self, boxes, local_from_lidar, association, row, stamp, points):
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

        ground = self.grid.layers.get('ground_z')
        if ground is None:
            return keep
        xyz = np.asarray(points)[:, :3]
        for i, box in enumerate(boxes):
            corners = corners_xy(map_boxes[i])
            flanks = []
            for axes, low, high in self.flanks:
                footprint = corners @ axes.T
                if (footprint.max(axis=0) >= low).all() and (footprint.min(axis=0) <= high).all():
                    flanks.append((axes, low, high))
            parked = []
            if self.corners:
                x, y = np.floor((map_boxes[i, :2] - self.parking_origin) / meta['resolution']).astype(int)
                if 0 <= y < self.parking.shape[0] and 0 <= x < self.parking.shape[1] and self.parking[y, x]:
                    for axes, low, high in self.corners:
                        center = map_boxes[i, :2] @ axes.T
                        if ((center >= low) & (center <= high)).all():
                            parked.append((axes, low, high))
            if not flanks and not parked:
                continue

            c, s = np.cos(box[6]), np.sin(box[6])
            delta = xyz - box[:3]
            in_box = (np.abs(c*delta[:, 0]+s*delta[:, 1]) <= box[3]/2)
            in_box &= (np.abs(-s*delta[:, 0]+c*delta[:, 1]) <= box[4]/2)
            in_box &= (np.abs(delta[:, 2]) <= box[5]/2)
            sample = xyz[in_box]
            if self.body_box is not None:
                # A nearby box may include chair returns excluded from detector input.
                x0, y0, x1, y1 = self.body_box
                base = self.base_from_lidar
                bx, by = (sample @ base[:2, :3].T + base[:2, 3]).T
                own = (bx > x0) & (bx < x1) & (by > y0) & (by < y1) & (sample[:, 2] <= .02)
                sample = sample[~own]
            returns = sample @ mapped[:3, :3].T + mapped[:3, 3]
            indices = np.floor((returns[:, :2]-meta['origin_xy'])/meta['resolution']).astype(int)
            if len(returns) < MIN_RAIL_RETURNS or (
                    (indices < 0) | (indices >= np.asarray(ground.shape[::-1]))).any():
                continue
            x, y = indices.T
            heights = returns[:, 2]-ground[y, x]
            if not np.isfinite(heights).all() or np.any(heights > RAIL_HEIGHT_M[1]):
                continue
            elevated = heights > GROUND_RETURN_HEIGHT_M
            plausible_height = (heights >= RAIL_HEIGHT_M[0]) & (heights <= RAIL_HEIGHT_M[1])
            # Both the rail and parking-corner tests need this many returns.
            if np.count_nonzero(plausible_height) < MIN_RAIL_RETURNS:
                continue
            rail = np.zeros(len(returns), dtype=bool)
            for axes, low, high in flanks:
                xy = returns[:, :2] @ axes.T
                rail |= plausible_height & ((xy >= low) & (xy <= high)).all(axis=1)
            keep[i] = (np.count_nonzero(rail) < MIN_RAIL_RETURNS or
                       np.count_nonzero(elevated & ~rail) > MAX_OTHER_RETURNS)
            if not keep[i]:
                continue
            for axes, low, high in parked:
                xy = returns[elevated, :2] @ axes.T
                if ((xy >= low) & (xy <= high)).all():
                    keep[i] = False
                    break
        return keep
