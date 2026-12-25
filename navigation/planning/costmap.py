"""Private costs from an observed grid or an explicit conditional-reference grid."""
import numpy as np
from scipy.ndimage import distance_transform_edt
try:
    import cv2
except ImportError:
    cv2 = None


def _validate(cells, config):
    if cells.size > config['max_cells']:
        raise ValueError(f"Costmap grid budget exceeded: shape={cells.shape}, cells={cells.size}, limit={config['max_cells']}")
    free_cells = cells == 0
    if not ((cells == -1) | free_cells | (cells == 100)).all():
        raise ValueError('Unsupported costmap occupancy: expected only -1, 0 or 100')
    return free_cells


def build_costmap(snapshot, radius, config, *, return_clearance=False, window=None):
    """Compute an exact full field or an equivalent rectangular subset."""
    cells = snapshot.layers['occupancy']
    free_cells = _validate(cells, config)
    conditional = snapshot.layers.get('conditional_obstacle')
    resolution = float(snapshot.metadata['resolution'])
    halo = int(np.ceil((radius + config['safety_margin_m'] + resolution) / resolution)) + 1
    if window is None:
        return _field(free_cells, conditional, resolution, radius, halo, config, return_clearance)

    y, x = window
    height, width = cells.shape
    pad = halo
    while True:
        a, b = max(0, y.start - pad), min(height, y.stop + pad)
        c, d = max(0, x.start - pad), min(width, x.stop + pad)
        region = np.s_[a:b, c:d]
        local = None if conditional is None else conditional[region]
        costs, distance = _field(free_cells[region], local, resolution, radius, halo, config, True)
        part = np.s_[y.start - a:y.stop - a, x.start - c:x.stop - c]
        # The first excluded row/column is treated as blocked by the EDT.
        # Keep growing until none of those artificial obstacles can be nearest.
        field = distance[part]
        if ((a == 0 and b == height and c == 0 and d == width) or
                _interior_exact(field, y, a, b, height, resolution) and
                _interior_exact(field.T, x, c, d, width, resolution)):
            result = costs[part].copy()
            return (result, field.copy()) if return_clearance else result
        pad *= 2


def _interior_exact(field, span, lower, upper, size, resolution):
    if lower == 0 and upper == size:
        return True
    indices = np.arange(span.start, span.stop)
    limit = np.minimum(indices - lower + 1 if lower else np.inf,
                       upper - indices if upper < size else np.inf)
    return np.all(field.max(axis=1).astype(float) + 1e-5 < limit * resolution)


def _field(free_cells, conditional, resolution, radius, halo, config, return_clearance):
    # Exterior is blocked. Subtract both cell half-diagonals so an accepted cell
    # contains only circle-safe positions, not just a safe cell centre.
    costs = np.full(free_cells.shape, 254, np.uint8)
    distance=np.zeros(free_cells.shape,np.float32)
    rows=np.flatnonzero(free_cells.any(axis=1))
    if not len(rows):return (costs,distance) if return_clearance else costs
    columns=np.flatnonzero(free_cells.any(axis=0))
    # Large exported maps include extensive unknown padding. EDT outside the
    # free-space bounding box is identically zero. Compute only its exact ROI,
    # keeping a halo for nearby conditional obstacles and the blocked exterior.
    region=np.s_[max(0,int(rows[0])-halo):min(free_cells.shape[0],int(rows[-1])+halo+1),
                 max(0,int(columns[0])-halo):min(free_cells.shape[1],int(columns[-1])+halo+1)]
    local_free=free_cells[region]
    field=distance_transform_edt(np.pad(local_free,1))[1:-1,1:-1]*resolution
    distance[region]=field
    available=field-np.sqrt(2)*resolution-radius-config['safety_margin_m']
    free=local_free&(available>1e-8)
    values=costs[region]
    values[free]=np.rint(180*config.get('clearance_cost_gain',1.)*
                         np.exp(-available[free]/config['clearance_cost_scale_m'])).astype(np.uint8)
    if conditional is not None:
        conditional = conditional[region]
    if conditional is not None and conditional.any():
        # Propagate risk to proposals whose circumscribed body can touch a
        # conditional cell; the exact route still gets a footprint audit.
        limit = radius+config['safety_margin_m']+resolution
        if cv2 is not None and conditional.dtype == np.bool_ and limit <= 8*resolution:
            # Only the set inside the threshold is needed. A small exact disk
            # avoids constructing a second floating-point distance field.
            span=int(np.ceil(limit/resolution))
            y,x=np.ogrid[-span:span+1,-span:span+1]
            disk=(np.sqrt(x*x+y*y)*resolution <= limit).astype(np.uint8)
            near=cv2.dilate(conditional.view(np.uint8),disk,borderType=cv2.BORDER_CONSTANT,borderValue=0)
        else:
            near=distance_transform_edt(~conditional)*resolution <= limit
        penalized=free & (near!=0)
        values[penalized] = np.maximum(values[penalized],config['conditional_obstacle_cost'])
    return (costs,distance) if return_clearance else costs
