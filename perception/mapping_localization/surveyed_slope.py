"""Bind fixed-map vertical-prior attenuation to surveyed ramp geometry."""

from pathlib import Path

import numpy as np

from .results import map_fingerprint


def ramp_axes(polygon):
    """Long and transverse unit axes independent of vertex sampling density."""
    import cv2
    vertices = np.asarray(polygon, np.float32)
    box = cv2.boxPoints(cv2.minAreaRect(vertices))
    edges = np.diff(box, axis=0)
    axis = edges[np.argmax(np.linalg.norm(edges, axis=1))]
    length = np.linalg.norm(axis)
    if not np.isfinite(length) or length <= 0:
        raise ValueError('Degenerate ramp polygon')
    axis = axis / length
    return np.array([axis, [-axis[1], axis[0]]], dtype=np.float32)


def _gravity_region(polygon):
    """Extend the ramp along its annotated long axis, independent of crossfall."""
    import cv2
    vertices = np.asarray(polygon, np.float32)
    axis, side = ramp_axes(vertices)
    offsets = np.array([end * axis + flank * side
                        for end in (-1., 1.) for flank in (-.5, .5)], np.float32)
    return cv2.convexHull((vertices[:, None] + offsets).reshape(-1, 2)).reshape(-1, 2)


def _ground_patch(prior, polygon):
    """Fit one continuous surface from measured free-floor cells in a region."""
    resolution = prior.resolution
    start = np.maximum(0, np.floor((polygon.min(axis=0) - prior.origin) / resolution).astype(int))
    stop = np.minimum(prior.floor.shape[::-1], np.ceil((polygon.max(axis=0) - prior.origin) / resolution).astype(int))
    x0, y0 = start
    x1, y1 = stop
    if x1 <= x0 or y1 <= y0:
        return None
    region = np.s_[y0:y1, x0:x1]
    y, x = np.nonzero(prior.measured[region])
    points = prior.origin + resolution * (np.column_stack((x + x0, y + y0)) + .5)
    px, py = points.T
    inside = np.zeros(len(points), dtype=bool)
    for first, second in zip(polygon, np.roll(polygon, -1, axis=0)):
        x_start, y_start = first
        x_end, y_end = second
        if y_start == y_end:
            continue
        crossing = x_start + (x_end - x_start) * (py - y_start) / (y_end - y_start)
        inside ^= ((py > y_start) != (py > y_end)) & (px < crossing)
    points = points[inside]
    if len(points) < 30:
        return None
    floor = prior.floor[y[inside] + y0, x[inside] + x0]
    times = prior.dates[y[inside] + y0, x[inside] + x0]
    design = np.column_stack((points - points.mean(axis=0), np.ones(len(points))))
    plane, _, rank, _ = np.linalg.lstsq(design, floor, rcond=None)
    grade = np.linalg.norm(plane[:2])
    residual = np.abs(design @ plane - floor)
    if rank != 3 or not .035 < grade <= .20 or np.percentile(residual, 90) > .05:
        return None
    axis = plane[:2] / grade
    longitudinal = points @ axis
    along = np.ptp(longitudinal)
    across = np.ptp(points @ [-axis[1], axis[0]])
    if along < 1.5 or across < .45:
        return None
    # The ends alone can make two disconnected patches look like a ramp.
    support, _ = np.histogram(longitudinal, bins=4)
    if (support < 5).any():
        return None
    return dict(polygon_xy=polygon.tolist(), gravity_polygon_xy=_gravity_region(polygon).tolist(),
                gradient=plane[:2].tolist(),
                measured_through_s=float(times.max()))


def bind_surveyed_slopes(configuration, asset):
    """Only accept ramp evidence from the selected immutable ROLL map's survey."""
    roll = configuration['roll']
    roll.pop('localizationSlopePatches', None)
    if (not roll['localizationMode'] or not roll.get('localizationVerticalPriorTimeConstant')
            or asset is None or not asset.ramp_polygons
            or asset.snapshot.metadata['frame_id'] != roll['mapFrame']):
        return
    directory = Path(roll['saveKeyframeMapDirectory']).parent
    if asset.manifest.get('source', {}).get('map_fingerprint') != map_fingerprint(directory):
        return
    patches = [_ground_patch(asset.flat_prior, polygon) for polygon in asset.ramp_polygons]
    patches = [patch for patch in patches if patch is not None]
    if patches:
        roll['localizationSlopePatches'] = patches
