"""Finite keepout segments bound to a static map and optional request."""

from functools import lru_cache
import numpy as np

from .footprint import polygon_cells, wrap


SEGMENT_FIELDS = ('map_keepout_segment', 'map_keepout_segments')


def validate_segment(value):
    if (not isinstance(value, (list, tuple)) or len(value) != 2 or
            any(not isinstance(point, (list, tuple)) or len(point) != 2 or
                any(type(coordinate) not in (int, float) or not np.isfinite(coordinate)
                    for coordinate in point) for point in value)):
        raise ValueError('invalid_map_keepout_segment')
    segment = np.asarray(value, dtype=float)
    if np.array_equal(segment[0], segment[1]):
        raise ValueError('invalid_map_keepout_segment')
    return segment


def request_segments(request):
    """Read plural keepouts and the optional single segment from older requests."""
    segments = []
    if 'map_keepout_segment' in request:
        segments.append(validate_segment(request['map_keepout_segment']))
    if 'map_keepout_segments' in request:
        values = request['map_keepout_segments']
        if not isinstance(values, (list, tuple)) or not values:
            raise ValueError('invalid_map_keepout_segments')
        segments.extend(validate_segment(value) for value in values)
    return tuple(segments)


def _asset_segments(asset):
    for segment in getattr(asset, 'passage_keepout_segments', ()):
        yield validate_segment(segment.tolist() if isinstance(segment, np.ndarray) else segment)


def asset_segment_records(asset):
    return [segment.tolist() for segment in _asset_segments(asset)]


def map_segments(request, asset):
    """Include the site's fixed barriers, even for requests in the local frame."""
    requested = request_segments(request)
    if requested and (asset is None or request.get('map_snapshot_id') != asset.manifest['snapshot_id'] or
            (request.get('mode') != 'local' and request.get('frame_id') != asset.snapshot.metadata['frame_id'])):
        raise ValueError('map_keepout_segment_map_mismatch')
    segments = {}
    for segment in (*requested, *_asset_segments(asset)):
        key = tuple(sorted(tuple(point) for point in segment))
        segments[key] = segment
    return tuple(segments.values())


def segment_cells(grid, segment):
    """Return the flat indices of cells touched by the line between two endpoints."""
    height, width = grid.layers['occupancy'].shape
    return list(_segment_cells(height, width, grid.metadata['resolution'],
                               tuple(grid.metadata['origin_xy']), tuple(map(tuple, segment))))


@lru_cache(maxsize=16)
def _segment_cells(height, width, resolution, origin, endpoints):
    # Only grid geometry and the exact line affect rasterization, never occupancy.
    origin = np.asarray(origin)
    segment = np.asarray(endpoints)
    # Half a cell of padding includes both neighbors on an exact grid boundary.
    lower = (segment.min(axis=0) - origin) / resolution - .5
    upper = (segment.max(axis=0) - origin) / resolution + .5
    lo = np.floor(np.clip(lower, 0, (width, height))).astype(int)
    hi = np.ceil(np.clip(upper, 0, (width, height))).astype(int)
    y, x = np.mgrid[lo[1]:hi[1], lo[0]:hi[0]]
    centres = np.column_stack((x.ravel() + .5, y.ravel() + .5)) * resolution + origin
    touched = polygon_cells(segment, centres, resolution / 2)
    return tuple((y.ravel()[touched] * width + x.ravel()[touched]).tolist())


def local_segments(request, scene, asset, geometry, planning, *, now=None):
    """Project the request's bound map segments into the current planar local frame."""
    from .inputs import association_status
    from .planner import se2

    segments = map_segments(request, asset)
    if not segments:
        return segments
    reason = association_status(scene, asset, planning, now=now)
    if reason:
        raise ValueError(reason)
    expected_frame = (scene.record['frame_id'] if request.get('mode') == 'local'
                      else asset.snapshot.metadata['frame_id'])
    if request['frame_id'] != expected_frame or (request.get('mode') != 'local' and
            request.get('map_snapshot_id') != asset.manifest['snapshot_id']):
        raise ValueError('map_keepout_segment_map_mismatch')
    world = np.asarray(scene.record['localization']['world_from_lidar'])
    mapped = np.asarray(scene.record['prior']['map_from_local']) @ world
    local_from_map = se2(geometry.pose(world)) @ np.linalg.inv(se2(geometry.pose(mapped)))
    return tuple(segment @ local_from_map[:2, :2].T + local_from_map[:2, 2] for segment in segments)


def sweep_hits_segments(segments, geometry, poses, margin):
    return any(sweep_hits_segment(segment, geometry, poses, margin) for segment in segments)


def sweep_hits_segment(segment, geometry, poses, margin):
    """Check conservative whole-body enclosures against the finite line segment."""
    poses = np.asarray(poses)
    turn = wrap(np.diff(poses[:, 2]))
    delta = np.diff(poses[:, :2], axis=0)
    midpoints = np.c_[poses[:-1, :2] + delta / 2, poses[:-1, 2] + turn / 2]
    centres = np.vstack([poses[0], midpoints])
    # Translation plus corner travel encloses each continuous interval.
    margins = margin + np.r_[0., (np.linalg.norm(delta, axis=1) + geometry.radius * abs(turn)) / 2]
    reach = (geometry.radius + margins)[:, None]
    xy = centres[:, :2]
    near = ((xy + reach >= segment.min(axis=0)) & (xy - reach <= segment.max(axis=0))).all(axis=1)
    if not near.any():
        return False
    offsets = segment[None, :, :] - xy[near, None, :]
    yaw = centres[near, 2, None]
    c, s = np.cos(yaw), np.sin(yaw)
    local = np.stack((c * offsets[:, :, 0] + s * offsets[:, :, 1],
                      -s * offsets[:, :, 0] + c * offsets[:, :, 1]), axis=-1)
    footprint = geometry.footprint
    edges = np.roll(footprint, -1, axis=0) - footprint
    axes = np.column_stack((-edges[:, 1], edges[:, 0]))
    body = footprint @ axes.T
    projection = local @ axes.T
    padding = margins[near, None] * np.linalg.norm(axes, axis=1)
    possible = ((projection.max(axis=1) + padding >= body.min(axis=0)) &
                (projection.min(axis=1) - padding <= body.max(axis=0))).all(axis=1)
    # The segment normal is the remaining potential separating axis.
    edge = local[:, 1] - local[:, 0]
    normals = np.column_stack((-edge[:, 1], edge[:, 0]))
    body = normals @ footprint.T
    position = (local[:, 0] * normals).sum(axis=1)
    padding = margins[near] * np.linalg.norm(normals, axis=1)
    return bool(np.any(possible & (position + padding >= body.min(axis=1)) &
                       (position - padding <= body.max(axis=1))))
