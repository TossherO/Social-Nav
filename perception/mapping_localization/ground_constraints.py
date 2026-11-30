"""Relative vertical constraints from repeated observations of floor patches."""
from itertools import combinations

import numpy as np

from .manual_edit import _world, read_xyzi


CELL_M = .30
HOLDOUT_TILE_M = 5.
MAX_XY_GAP_M = .12
MIN_VIEW_SEPARATION_S = 15.
MIN_REVISIT_SEPARATION_S = 60.
REVISIT_RADIUS_M = 1.
MAX_ADJACENT_CORRECTION_M = .04
DEFAULT_INCREMENT_PRIOR_SIGMA_M = .14


def _groups(cells):
    if not len(cells):
        return
    order = np.lexsort(cells.T[::-1])
    sorted_cells = cells[order]
    boundaries = np.flatnonzero(np.any(sorted_cells[1:] != sorted_cells[:-1], axis=1)) + 1
    yield from np.split(order, boundaries)


def _ground_geometry(snapshot):
    layers = snapshot.layers
    ground = layers['ground_z']
    support = layers['ground_support'] & np.isfinite(ground)
    origin = np.asarray(snapshot.metadata['origin_xy'])
    resolution = float(snapshot.metadata['resolution'])
    return ground, support, origin, resolution


def collect_views(map_directory, poses, snapshot):
    ground, support, origin, resolution = _ground_geometry(snapshot)
    rows = []
    for index, pose in enumerate(poses):
        points = read_xyzi(map_directory/'keyframes'/f'surf{index}.pcd')
        points = _world(points, pose[1:7])
        xy = points[:, :2]
        cells = np.floor((xy-origin)/resolution).astype(np.int64)
        distance = np.linalg.norm(xy-pose[1:3], axis=1)
        height, width = ground.shape
        x, y = cells.T
        ids = np.flatnonzero((x >= 0) & (y >= 0) & (x < width) & (y < height) &
                             (distance >= 2) & (distance <= 13))
        x, y = cells[ids].T
        keep = support[y, x] & (np.abs(points[ids, 2]-ground[y, x]) <= .24)
        points = points[ids[keep]]
        cells = np.floor(points[:, :2]/CELL_M).astype(np.int64)
        for group in _groups(cells):
            if np.ptp(points[group, 2]) <= .09:
                rows.append((*cells[group[0]], index, *np.median(points[group], axis=0)))
    return np.asarray(rows, dtype=float).reshape(-1, 6)


def _height_change(endpoints, snapshot):
    """Account for the XY gap on a locally smooth raster patch and screen steps."""
    ground, support, origin, resolution = _ground_geometry(snapshot)
    points = (endpoints-origin)/resolution
    cells = np.floor(points).astype(np.int64)
    a, b = cells.transpose(1, 0, 2)
    displacement = endpoints[:, 1]-endpoints[:, 0]
    # Compare the two recorded cells to detect a surface break. A short XY
    # gap alone cannot distinguish an observation on either side of a step.
    distance = np.linalg.norm(b-a, axis=1)*resolution
    change = ground[b[:, 1], b[:, 0]]-ground[a[:, 1], a[:, 0]]
    supported = support[a[:, 1], a[:, 0]] & support[b[:, 1], b[:, 0]]
    continuous = supported & (np.abs(change) <= .045 + .27*distance)
    local = np.all(a == b, axis=1) & (np.linalg.norm(displacement, axis=1) <= .04)

    # Estimate grade around the midpoint using supported central differences.
    # Reject steep estimates instead of treating them as a drift correction.
    height, width = ground.shape
    midpoint = np.floor(points.mean(axis=1)).astype(np.int64)
    x, y = midpoint.T
    inner = (x > 0) & (x < width-1) & (y > 0) & (y < height-1)
    ids = np.flatnonzero(inner)
    x, y = midpoint[ids].T
    valid = support[y, x] & support[y, x-1] & support[y, x+1] & support[y-1, x] & support[y+1, x]
    ids, x, y = ids[valid], x[valid], y[valid]
    gradients = np.column_stack((ground[y, x+1]-ground[y, x-1],
                                 ground[y+1, x]-ground[y-1, x]))/(2*resolution)
    gentle = np.linalg.norm(gradients, axis=1) <= .27
    # Without a supported gradient, retain only near-coincident samples in
    # the same supported cell. A measured steep section is excluded entirely.
    local[ids] = gentle
    expected = np.zeros(len(endpoints))
    expected[ids[gentle]] = np.sum(gradients[gentle]*displacement[ids[gentle]], axis=1)
    return expected, continuous & local


def match_views(views, times, snapshot):
    """Return [first id, second id, midpoint XY, Z residual, patch XY, weight]."""
    endpoints = []
    rows = []
    for group in _groups(views[:, :2]):
        for a, b in combinations(views[group], 2):
            i, j = int(a[2]), int(b[2])
            if i > j:
                i, j, a, b = j, i, b, a
            if times[j]-times[i] < MIN_VIEW_SEPARATION_S:
                continue
            d = b[3:]-a[3:]
            if d[:2]@d[:2] > MAX_XY_GAP_M**2 or abs(d[2]) > .38:
                continue
            rows.append((i, j, *((a[3:5]+b[3:5])/2), d[2], *a[:2]))
            endpoints.append((a[3:5], b[3:5]))
    if not rows:
        return np.empty((0, 8))
    rows = np.asarray(rows)
    expected, continuous = _height_change(np.asarray(endpoints), snapshot)
    rows[:, 4] -= expected
    rows = rows[continuous]
    weights = np.empty(len(rows))
    # Count each physical patch once before robust weighting. A dense cluster
    # of views of one patch is correlated evidence.
    for group in _groups(rows[:, 5:7]):
        weights[group] = 1/len(group)
    return np.column_stack((rows, weights))


def revisit_pairs(poses):
    from scipy.spatial import cKDTree

    pairs = cKDTree(poses[:, 1:3]).query_pairs(REVISIT_RADIUS_M, output_type='ndarray')
    i, j = pairs.T
    return pairs[poses[j, 0]-poses[i, 0] >= MIN_REVISIT_SEPARATION_S]


def _differences(pairs, size):
    from scipy.sparse import coo_matrix

    rows = np.repeat(np.arange(len(pairs)), 2)
    entries = np.tile([-1., 1.], len(pairs))
    return coo_matrix((entries, (rows, pairs.ravel())), shape=(len(pairs), size)).tocsr()


def _reliable_revisits(matches, revisits):
    """One extra factor per return with repeated, mutually consistent patches."""
    if not len(revisits):
        return np.empty((0, 3))
    candidates = set(map(tuple, revisits))
    reliable = []
    for group in _groups(matches[:, :2]):
        row = matches[group[0]]
        if tuple(row[:2]) not in candidates or len(group) < 4:
            continue
        observed = matches[group, 4]
        median = np.median(observed)
        if np.percentile(np.abs(observed-median), 80) <= .04:
            reliable.append((*row[:2], median))
    return np.asarray(reliable).reshape(-1, 3)


def solve_offsets(poses, matches, revisits, *, previous_offsets=None,
                  increment_prior_sigma_m=DEFAULT_INCREMENT_PRIOR_SIGMA_M,
                  fixed_keyframes=None, session_ids=None):
    from scipy import sparse
    from scipy.sparse.linalg import factorized

    times = poses[:, 0]
    size = len(times)
    if size < 2 or np.any(np.diff(times) <= 0) or not len(matches):
        raise ValueError('Relative floor correction needs ordered poses and matched patches')
    if not np.isfinite(increment_prior_sigma_m) or increment_prior_sigma_m <= 0:
        raise ValueError('Increment prior sigma must be positive and finite')
    base = np.zeros(size) if previous_offsets is None else np.asarray(previous_offsets)
    indices = np.arange(size)
    fixed = np.zeros(size, dtype=bool) if fixed_keyframes is None else np.array(fixed_keyframes, dtype=bool, copy=True)
    sessions = np.zeros(size) if session_ids is None else np.asarray(session_ids)
    if fixed.shape != (size,) or sessions.shape != (size,):
        raise ValueError('Expected one fixed flag and session ID per keyframe')
    fixed[0] = True
    free = ~fixed
    if not free.any():
        return np.zeros(size), 0
    neighbor = sessions[:-1] == sessions[1:]
    adjacent = _differences(np.column_stack((indices[:-1][neighbor], indices[1:][neighbor])), size)
    travel = adjacent.multiply((1/np.clip(.035*np.sqrt(np.diff(times)[neighbor]), .02, .08))[:, None])
    # Z is identifiable only relative to a reference. Keep the first pose
    # exactly, and softly retain other poses when observations are weak.
    weights = np.full(size, 1/increment_prior_sigma_m**2)
    prior = sparse.diags(weights[free], format='csr') + (travel.T@travel).tocsr()[free][:, free]
    reliable = _reliable_revisits(matches, revisits)
    pairs = np.vstack((matches[:, :2], reliable[:, :2])).astype(np.int64)
    observation = -np.r_[matches[:, 4], reliable[:, 2]]
    observation_weight = np.r_[matches[:, 7]/.035**2, np.full(len(reliable), 1/.045**2)]
    graph = _differences(pairs, size)[:, free]

    # Keep the pre-refinement 95th percentile of close revisit differences.
    # Position proximity is used as a regression bound. Only measured patch
    # matches supply a target Z difference, including for ramps or landings.
    i, j = revisits.T
    revisit_z = poses[j, 3]-poses[i, 3]
    absolute = np.abs(revisit_z)
    lower_rank = int((len(absolute)-1)*.95)
    cutoff = np.partition(absolute, lower_rank)[lower_rank] if len(absolute) else 0.
    previous = np.diff(base)[neighbor]
    reference = np.r_[previous, revisit_z]
    limits = np.r_[np.maximum(MAX_ADJACENT_CORRECTION_M, np.abs(previous)),
                   np.maximum(cutoff, absolute)]
    bounded = sparse.vstack((adjacent, _differences(revisits, size)), format='csr')[:, free]
    penalty = 5000.
    regularizer = (prior+penalty*(bounded.T@bounded)).tocsc()
    q = np.zeros(free.sum())
    projected = reference.copy()
    dual = np.zeros_like(reference)
    for _ in range(10):
        r = graph@q-observation
        weight = observation_weight*np.minimum(1., .04/np.maximum(np.abs(r), 1e-12))
        solve = factorized((regularizer+graph.T@graph.multiply(weight[:, None])).tocsc())
        rhs = graph.T@(weight*observation)
        for _ in range(500):
            q = solve(rhs+penalty*(bounded.T@(projected-dual-reference)))
            edge = bounded@q+reference
            next_projected = np.clip(edge+dual, -limits, limits)
            dual += edge-next_projected
            change = np.max(np.abs(next_projected-projected), initial=0.)
            projected = next_projected
            if max(np.max(np.abs(edge-projected), initial=0.), change) < 1e-8:
                break
    if np.max(np.abs(bounded@q+reference)-limits, initial=0.) > 1e-6:
        raise ValueError('Vertical correction did not converge within its bounds')
    delta = np.zeros(size)
    delta[free] = q
    return delta, len(reliable)


def patch_stats(matches, delta):
    i, j = matches[:, :2].astype(np.int64).T
    residual = np.abs(matches[:, 4]+delta[j]-delta[i])
    grouped = [np.median(residual[group]) for group in _groups(matches[:, 5:7])]
    return dict(cells=len(grouped), pairs=len(matches),
                abs_p50_p95_max_m=np.percentile(grouped, [50, 95, 100]).tolist() if grouped else [])


def revisit_stats(poses, revisits, delta):
    i, j = revisits.T
    z = poses[:, 3]+delta
    changes = np.abs(z[j]-z[i])
    return dict(pairs=len(changes), abs_p50_p95_max_m=(np.percentile(changes, [50, 95, 100]).tolist()
                                                      if len(changes) else []))


def spatial_folds(matches):
    # Use the patch center so every view of a patch goes into the same fold.
    x, y = np.floor((matches[:, 5:7]+.5)*CELL_M/HOLDOUT_TILE_M).astype(np.int64).T
    return (x*19+y*31) % 5
