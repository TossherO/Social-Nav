"""Estimate scan-to-survey height residuals on explicitly registered surfaces."""
import numpy as np

RADIUS_M = 12.
MAX_GRADE = np.tan(np.deg2rad(3.))


def _fit(xy, height, minimum, tolerance):
    # A low return per 20 cm patch prevents dense nearby rings and upright
    # objects from dominating the fit. Use the original surveyed relief.
    bins = np.floor(xy / .2).astype(np.int32)
    keys = bins[:, 0] * (np.ptp(bins[:, 1]) + 1) + bins[:, 1]
    order = np.lexsort((height, keys))
    rows = order[np.r_[True, np.diff(keys[order]) != 0]]
    if len(rows) < minimum:
        return None
    points, z = xy[rows], height[rows]
    design = np.column_stack((points, np.ones(len(rows))))
    good = np.ones(len(rows), bool)
    for limit in (.12, tolerance, tolerance):
        plane, _, rank, _ = np.linalg.lstsq(design[good], z[good], rcond=None)
        good = np.abs(z - design @ plane) <= limit
        if good.sum() < max(minimum, .65 * len(rows)):
            return None
    support = points[good]
    if rank < 3 or np.linalg.eigvalsh(np.cov(support.T))[0] < .04:
        plane = np.array([0., 0., np.median(z[good])])
        if abs(plane[2]) > tolerance:
            return None
    if np.linalg.norm(plane[:2]) > MAX_GRADE or abs(plane[2]) > .20:
        return None
    # Two flat terraces can fit a shallow tilt. Require tight residuals
    # and continuous height support from near-zero bias to either extreme.
    tight = np.abs(z - design @ plane) <= .03
    if tight.sum() < max(minimum, .75 * len(rows)):
        return None
    levels = np.sort(z[tight])
    if np.count_nonzero(np.abs(levels) <= .10) < minimum // 3 or np.max(np.diff(levels)) > .06:
        return None
    return plane, points[tight]


def adjust_heights(relative, xy, labels, config, people, sensor):
    """Return per-hit heights for classification only, never update the survey."""
    from scipy.spatial import cKDTree
    minimum = max(30, config['ground_min_points'])
    tolerance = min(.07, config['ground_tolerance_m'])
    adjusted = relative.copy()
    labels[np.einsum('ij,ij->i', xy, xy) > RADIUS_M**2] = 0
    # Do not fit or suppress returns close to a tracked person.
    if len(people):
        rows = np.flatnonzero(labels)
        distance, _ = cKDTree(people[:, :2] - sensor[:2]).query(xy[rows])
        labels[rows[distance <= config['dynamic']['max_radius_m']]] = 0
    for label in np.unique(labels):
        if not label:
            continue
        rows = np.flatnonzero(labels == label)
        samples = rows[np.abs(relative[rows]) <= .35]
        if len(samples) < minimum:
            continue
        fit = _fit(xy[samples], relative[samples], minimum, tolerance)
        # Parked vehicles can dominate the positive residuals. A lower
        # surface fit may explain a drop, never a positive obstacle.
        lower_only = fit is None
        if lower_only:
            rows = rows[relative[rows] < -config['ground_tracking']['height_tolerance_m']]
            if len(rows) < 2:
                continue
            samples = samples[relative[samples] <= tolerance]
            if len(samples) < minimum:
                continue
            fit = _fit(xy[samples], relative[samples], minimum, tolerance)
        if fit is None:
            continue
        plane, support = fit
        # Interpolate near inliers only. Do not extend a fit across a gap.
        distance, _ = cKDTree(support).query(xy[rows], k=[3], distance_upper_bound=.65)
        delta = xy[rows] @ plane[:2] + plane[2]
        use = np.isfinite(distance[:, 0]) & (np.abs(delta) <= .30)
        if lower_only:
            use &= np.abs(relative[rows] - delta) <= tolerance
        adjusted[rows[use]] -= delta[use]
    return adjusted
