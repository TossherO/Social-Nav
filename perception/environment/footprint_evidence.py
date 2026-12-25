"""Resolve local raster overlap against the original mapped collision columns."""
from dataclasses import dataclass
import math

import numpy as np
from numba import njit, types

from .flat_map import (COLLISION_COLUMN_PAD_M, CURRENT_HIT, GROUND_DROP, RETAINED, _floor_projection,
                       _readonly, _verification_settings, collision_up_xy, confirmed_local_free, parking_cleared)
from .layers import MAP_EVIDENCE_LAYER, map_evidence_window
from .navigation import STATIC_GROUND_TOLERANCE_M, navigation_geometry


@njit(cache=True)
def _clipped_cell(x0, y0, res, planes, lo, hi):
    # Clip the local cell to the convex body/sweep enlarged by its L-infinity
    # margin. The two axial faces of that enlargement are included in lo/hi.
    x0, y0, x1, y1 = max(x0, lo[0]), max(y0, lo[1]), min(x0+res, hi[0]), min(y0+res, hi[1])
    points = np.empty((len(planes)+8, 2))
    if x0 > x1 or y0 > y1:
        return points[:0]
    points[0,0], points[0,1] = x0, y0
    points[1,0], points[1,1] = x1, y0
    points[2,0], points[2,1] = x1, y1
    points[3,0], points[3,1] = x0, y1
    count = 4
    scratch = np.empty_like(points)
    for nx, ny, limit in planes:
        if count == 0:
            break
        written = 0
        ax, ay = points[count-1]
        da = ax*nx+ay*ny-limit
        for i in range(count):
            bx, by = points[i]
            db = bx*nx+by*ny-limit
            if (da > 0) != (db > 0):
                t = da/(da-db)
                scratch[written,0], scratch[written,1] = ax+t*(bx-ax), ay+t*(by-ay)
                written += 1
            if db <= 0:
                scratch[written,0], scratch[written,1] = bx, by
                written += 1
            ax, ay, da = bx, by, db
        points, scratch, count = scratch, points, written
    return points[:count]


@njit(cache=True)
def _column_status(points, up_half, resolution, evidence, floor, datum):
    # Separating axes of a projected prism and an axis-aligned source cell.
    # Points are in map metres relative to the first source cell's lower corner.
    half = resolution/2
    lo = np.empty(2, np.int64)
    hi = np.empty(2, np.int64)
    for d in range(2):
        lo[d] = math.floor((points[:,d].min()-abs(up_half[d])-1e-9)/resolution)
        hi[d] = math.floor((points[:,d].max()+abs(up_half[d])+1e-9)/resolution)
    intervals = np.empty((len(points)+1, 4))
    for i in range(len(intervals)):
        if i == len(points):
            dx, dy = up_half
        else:
            dx, dy = points[i]-points[i-1]
        nx, ny = -dy, dx
        projected = points[:,0]*nx+points[:,1]*ny
        radius = half*(abs(nx)+abs(ny)) + abs(nx*up_half[0]+ny*up_half[1]) + 1e-10
        intervals[i,0], intervals[i,1] = nx, ny
        intervals[i,2], intervals[i,3] = projected.min()-radius, projected.max()+radius
    supported, touched = True, False
    for y in range(lo[1], hi[1]+1):
        for x in range(lo[0], hi[0]+1):
            px, py = (x+.5)*resolution, (y+.5)*resolution
            intersects = True
            for nx, ny, low, high in intervals:
                p = px*nx + py*ny
                if p < low or p > high:
                    intersects = False
                    break
            if not intersects:
                continue
            touched = True
            if not (0 <= y < evidence.shape[0] and 0 <= x < evidence.shape[1]):
                supported = False
                continue
            state = evidence[y,x]
            if state & 4:
                return 100
            # As in the raster projection, each touched cell needs its own proof.
            supported &= bool(state & 2) or (bool(state & 1) and
                                            abs(floor[y,x]-datum) <= STATIC_GROUND_TOLERANCE_M)
    return 0 if touched and supported else -1


@njit(cache=True, nogil=True)
def _status(polygon, margin, local, origin, resolution, linear, offset, up, floor_shift, altitude,
            height_low, height_high, map_resolution, evidence, floor):
    lo = np.array([polygon[:,0].min(), polygon[:,1].min()])-margin
    hi = np.array([polygon[:,0].max(), polygon[:,1].max()])+margin
    lower = np.floor((lo-origin)/resolution).astype(np.int64)
    upper = np.floor((hi-origin)/resolution).astype(np.int64)
    if min(lower) < 0 or upper[0] >= local.shape[1] or upper[1] >= local.shape[0]:
        return -2
    planes = np.empty((len(polygon),3))
    handed = 1. if np.sum(polygon[:,0]*np.roll(polygon[:,1],-1)-polygon[:,1]*np.roll(polygon[:,0],-1)) >= 0 else -1.
    for i in range(len(polygon)):
        a, b = polygon[i-1], polygon[i]
        nx, ny = handed*(b[1]-a[1]), handed*(a[0]-b[0])
        planes[i,0], planes[i,1] = nx, ny
        planes[i,2] = nx*a[0]+ny*a[1] + margin*(abs(nx)+abs(ny)) + 1e-10
    up_half = up*((height_high-height_low)/2+COLLISION_COLUMN_PAD_M)
    middle = up*((height_high+height_low)/2)
    status = 0
    for y in range(lower[1], upper[1]+1):
        for x in range(lower[0], upper[0]+1):
            if local[y,x] == 0:
                continue
            xy = origin + np.array([x,y])*resolution
            part = _clipped_cell(xy[0], xy[1], resolution, planes, lo, hi)
            if not len(part):
                continue
            xy_mid = xy+resolution/2
            cx = math.floor((linear[0,0]*xy_mid[0]+linear[0,1]*xy_mid[1]+offset[0])/map_resolution)
            cy = math.floor((linear[1,0]*xy_mid[0]+linear[1,1]*xy_mid[1]+offset[1])/map_resolution)
            datum = np.nan
            if 0 <= cx < floor.shape[1] and 0 <= cy < floor.shape[0]:
                datum = floor[cy,cx]
            shift = offset + middle
            if np.isfinite(datum):
                shift = shift + floor_shift*(datum-altitude)
            mapped = np.empty_like(part)
            for i in range(len(part)):
                for d in range(2):
                    mapped[i,d] = linear[d,0]*part[i,0]+linear[d,1]*part[i,1]+shift[d]
            value = _column_status(mapped, up_half, map_resolution, evidence, floor, datum)
            if value == 100:
                return 100
            if value == -1:
                status = -1
    return status


def warm_footprint_evidence():
    """Load one kernel signature for host snapshots and read-only shared frames."""
    if not _status.signatures:
        f = types.float64
        vector, matrix = _readonly(f,1), _readonly(f,2)
        _status.compile((matrix,f,_readonly(types.int8,2),vector,f,matrix,vector,vector,
                         vector,f,f,f,f,_readonly(types.uint8,2),_readonly(types.float32,2)))
        _status.disable_compile()


@dataclass(frozen=True)
class FootprintEvidence:
    """Prepared background evidence for one verified, associated scene."""
    inputs: tuple

    def status(self, polygon, margin):
        polygon = np.asarray(polygon, dtype=np.float64)
        if (polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3
                or not np.isfinite(polygon).all() or not np.isfinite(margin) or margin < 0):
            raise ValueError('Invalid convex footprint or margin')
        code = _status(np.ascontiguousarray(polygon), float(margin), *self.inputs)
        return {0:'free', 100:'occupied', -1:'unknown', -2:'outside'}[code]


def prepare_footprint_evidence(scene, asset):
    """Resolve only verified mapped background. Callers check people and freshness separately."""
    raw = scene.geometry
    meta = raw.metadata
    proof = meta.get('navigation_fusion') or {}
    if asset is None or proof.get('method') != 'flat_static_map':
        return None
    window = map_evidence_window(meta, raw.layers)
    if window is None:
        return None
    warm_footprint_evidence()
    binding = scene._verify_geometry_binding()
    navigation_geometry(scene, asset=asset, check_asset=True, include_people=False, _layer_binding=binding)
    x0, y0, x1, y1 = window
    sx, sy = getattr(asset, 'navigation_window', (0,0))[:2]
    region = np.s_[y0-sy:y1-sy, x0-sx:x1-sx]
    model, live = asset.flat_prior, raw.layers[MAP_EVIDENCE_LAYER]
    # Both the scene and the static asset have just been checked. The flat prior
    # is immutable and scoped to this navigation window.
    products = scene._navigation_products
    key = binding, scene.record['input_fingerprint'], window, sx, sy
    cached = products.get('footprint')
    if cached is not None and cached[0] == key and cached[1] is model:
        return cached[2]
    measured, manual = model.measured[region], model.manual[region]
    floor = model.floor[region]
    if not proof['replay_fixed_map']:
        stamp = meta['stamp_s']
        measured = measured & (model.dates[region] <= stamp)
        valid_manual = model.manual_available_from[region] <= stamp
        manual = manual & valid_manual
        if not valid_manual.all():
            floor = np.where(valid_manual, floor, np.nan)
    state = (measured | manual).astype(np.uint8)
    state |= confirmed_local_free(live).astype(np.uint8) << 1
    hit = ((model.occupancy[region] == 100) & ~parking_cleared(live)) | (
        (live == CURRENT_HIT) | (live == RETAINED) | (live == GROUND_DROP))
    state |= hit.astype(np.uint8) << 2
    state.flags.writeable = False
    transform = np.asarray(meta['association']['map_from_local'])
    altitude = proof['projected_floor_z']
    linear, offset = _floor_projection(transform, altitude)
    offset -= model.origin + np.array([x0-sx, y0-sy])*model.resolution
    config = _verification_settings()
    evidence = FootprintEvidence((raw.layers['navigation_occupancy'], np.asarray(meta['origin_xy']),
        float(meta['resolution']), linear, offset, collision_up_xy(meta, transform),
        transform[:2,2]/transform[2,2], altitude,
        config['min_obstacle_height_m'], config['max_height_m'], model.resolution, state, floor))
    products['footprint'] = key, model, evidence
    return evidence
