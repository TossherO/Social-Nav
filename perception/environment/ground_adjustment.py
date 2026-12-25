"""Estimate scan-to-survey height residuals on explicitly registered surfaces."""
import numpy as np

RADIUS_M = 12.
MAX_GRADE = np.tan(np.deg2rad(7.))
MAX_DOWNWARD_BIAS_M = .65


def clearance_change(history, stamp, clearance):
    """Compare current sensor clearance with recent surveyed floor under the vehicle."""
    if history and stamp - history[-1][0] > .5:
        history.clear()
    if clearance is None or not np.isfinite(clearance):
        return None
    while history and stamp - history[0][0] > 8.:
        history.pop(0)
    shift = None
    if history and stamp - history[0][0] >= 1.:
        values = np.array([value for _, value in history])
        baseline = np.median(values)
        if clearance < baseline:
            # A sustained descent can already dominate the median at the ramp exit.
            baseline = np.percentile(values, 90)
        shift = clearance - baseline
    history.append((stamp, clearance))
    return shift


def _fit(xy, height, minimum, tolerance, *, shift=None, lower_only=False):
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
    if shift is not None:
        good = np.abs(z - shift) <= .15
        if good.sum() < max(minimum, .6 * len(rows)):
            return None
    for limit in (.12, tolerance, tolerance):
        plane, _, rank, _ = np.linalg.lstsq(design[good], z[good], rcond=None)
        good = np.abs(z - design @ plane) <= limit
        if good.sum() < max(minimum, .65 * len(rows)):
            return None
    support = points[good]
    if rank < 3 or np.linalg.eigvalsh(np.cov(support.T))[0] < .04:
        if shift is not None:
            return None
        plane = np.array([0., 0., np.median(z[good])])
        if abs(plane[2]) > tolerance:
            return None
    if np.linalg.norm(plane[:2]) > MAX_GRADE or abs(plane[2]) > (.30 if shift is not None else .20):
        return None
    # Two flat terraces can fit a shallow tilt. Require tight residuals
    # and continuous height support from near-zero bias to either extreme.
    tight = np.abs(z - design @ plane) <= (.045 if shift is not None or lower_only else .03)
    if tight.sum() < max(minimum, .75 * len(rows)):
        return None
    levels = np.sort(z[tight])
    if np.max(np.diff(levels)) > .06:
        return None
    if shift is not None:
        if abs(plane[2] - shift) > .08 or plane[2] * shift <= 0:
            return None
    elif np.count_nonzero(np.abs(levels) <= .10) < minimum // 3:
        return None
    return plane, points[tight]


def adjust_heights(relative, xy, labels, config, people, sensor, *, platform=None, shift=None):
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
        # A tilted scan can place distant floor returns well below the survey.
        # Keep the upper bound tight so vehicle bodies cannot seed the fit.
        samples = rows[(relative[rows] >= -MAX_DOWNWARD_BIAS_M) & (relative[rows] <= .35)]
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
            fit = _fit(xy[samples], relative[samples], minimum, tolerance, lower_only=True)
        if fit is None:
            continue
        plane, support = fit
        # Interpolate near inliers only. Do not extend a fit across a gap.
        distance, _ = cKDTree(support).query(xy[rows], k=[3], distance_upper_bound=.65)
        delta = xy[rows] @ plane[:2] + plane[2]
        # Large downward corrections and lower-only fits must explain the
        # individual return as ground. Leave discontinuities untouched.
        on_floor = np.abs(relative[rows] - delta) <= tolerance
        use = np.isfinite(distance[:, 0]) & (delta >= -MAX_DOWNWARD_BIAS_M) & (delta <= .30)
        use &= on_floor if lower_only else (on_floor | (delta >= -.30))
        adjusted[rows[use]] -= delta[use]
    if platform is not None and shift is not None and .05 <= abs(shift) <= .30:
        _correct_excursion(adjusted, relative, xy, labels, platform, shift, minimum, tolerance, config)
    return adjusted


def _correct_excursion(adjusted, relative, xy, labels, platform, shift, minimum, tolerance, config):
    """Only reconsider uncorrected ground-like hits with independent clearance support."""
    from scipy.spatial import cKDTree
    suspect = relative < -config['ground_tracking']['height_tolerance_m']
    if shift > 0:
        suspect = (labels == platform) & (relative >= config['min_obstacle_height_m'])
    suspect &= (labels > 0) & (adjusted == relative) & (np.abs(relative) <= .40)
    for label in np.unique(labels[suspect]):
        rows = np.flatnonzero(suspect & (labels == label))
        sample = (labels == label) & (np.abs(relative) <= .40)
        if shift < 0:
            sample &= relative <= tolerance
        fit = _fit(xy[sample], relative[sample], minimum, tolerance, shift=shift)
        if fit is None:
            continue
        plane, support = fit
        delta = xy[rows] @ plane[:2] + plane[2]
        residual = relative[rows] - delta
        distances, _ = cKDTree(support).query(xy[rows], k=[3], distance_upper_bound=.65)
        use = np.isfinite(distances[:, 0]) & (np.abs(residual) <= tolerance) & (np.abs(delta) <= .35)
        adjusted[rows[use]] = residual[use]
