"""Convex footprint/grid intersection and bounded swept-pose checking."""
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from numba import njit, types
from perception.detection_tracking.inference.geometry import validate_transform
from perception.mapping_localization.context import pose_matrix
from .backend import ROOT


@lru_cache(maxsize=128)
def _measured_transform(position, quaternion):
    """Cache only the validated coordinate conversion, never its time or health."""
    transform = pose_matrix(position, quaternion)
    transform.flags.writeable = False
    return transform


def shift_origin(poses, offset):
    """Translate the pose origin by a body-fixed XY offset, preserving yaw."""
    p = np.asarray(poses, dtype=float)
    x, y = offset
    if not (x or y):
        return p
    result = p.copy()
    c, s = np.cos(p[..., 2]), np.sin(p[..., 2])
    result[..., 0] += x*c - y*s
    result[..., 1] += x*s + y*c
    return result


def base_path(result, field='path', *, poses=None):
    """Recover public base_link poses for display, including pre-calibration logs."""
    path = np.asarray(result.get(field, []) if poses is None else poses, float)
    if len(path) and result.get('reference_point') == 'motion_center':
        return shift_origin(path, -np.asarray(result['motion_center_xy_m']))
    return path


class VehicleGeometry:
    def __init__(self, footprint, base_from_lidar, *, source, assumed=True, motion_center_xy_m=(0., 0.)):
        self.footprint = np.array(footprint, dtype=float, copy=True)
        self.base_from_lidar = validate_transform(base_from_lidar).copy()
        p = self.footprint
        if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3 or not np.isfinite(p).all():
            raise ValueError('Expected a finite convex footprint polygon')
        edges = np.roll(p, -1, axis=0)-p
        crosses = edges[:, 0]*np.roll(edges[:, 1], -1)-edges[:, 1]*np.roll(edges[:, 0], -1)
        if not (np.all(crosses > 0) or np.all(crosses < 0)):
            raise ValueError('Footprint must be strictly convex and ordered')
        self.source, self.assumed = source, bool(assumed)
        self.axis_aligned_box = None
        if len(p) == 4 and np.all((edges == 0).any(axis=1)):
            self.axis_aligned_box = (*p.min(axis=0), *p.max(axis=0))
        self.radius = float(np.linalg.norm(p, axis=1).max())
        self.inscribed_radius = float(np.min(np.abs(edges[:,0]*p[:,1]-edges[:,1]*p[:,0])/np.linalg.norm(edges,axis=1)))
        self.footprint.flags.writeable=False
        self.base_from_lidar.flags.writeable=False
        self.lidar_from_base=np.linalg.inv(self.base_from_lidar)
        self.lidar_from_base.flags.writeable=False
        offset = np.array(motion_center_xy_m, float)
        if offset.shape != (2,) or not np.isfinite(offset).all() or np.linalg.norm(offset) >= self.inscribed_radius:
            raise ValueError('Motion center must be inside the inscribed footprint disk')
        offset.flags.writeable = False
        self.motion_center_xy_m = offset
        self.base = self
        self.motion_frame = self
        if np.any(offset):
            # The rigid body stays in the same place. Only its integration
            # origin changes. All differential-drive kernels use this view.
            transform = self.base_from_lidar.copy()
            transform[:2, 3] -= offset
            view = VehicleGeometry(p-offset, transform, source=source, assumed=assumed)
            view.base = self
            self.motion_frame = view

    def from_base(self, poses):
        return poses if self.base is self else shift_origin(poses, self.base.motion_center_xy_m)

    def to_base(self, poses):
        return poses if self.base is self else shift_origin(poses, -self.base.motion_center_xy_m)

    def goal_from_base(self, goal, yaw):
        if self.base is self:
            return goal
        if len(goal) == 3:
            return self.from_base(goal)
        return self.from_base([*goal, yaw])[:2]

    @classmethod
    def historical(cls, path=ROOT/'docs/archive/wheelchair_geometry_reference.json'):
        x = json.loads(Path(path).read_text())
        transform = x['jetson_urdf']['base_from_rslidar']
        if transform['rpy_rad'] != [0., 0., 0.]:
            raise ValueError('Historical geometry loader requires its documented zero rotation')
        matrix = np.eye(4); matrix[:3, 3] = transform['translation_m']
        return cls(x['costmap']['footprint_xy_m'], matrix,
                   source=dict(path=str(path), image=x['source_image'], status=x['status']))

    def pose(self, world_from_lidar):
        return self._base_pose(validate_transform(world_from_lidar))

    def measured_pose(self, row):
        try:
            transform = _measured_transform(tuple(row['position']), tuple(row['quaternion_xyzw']))
        except TypeError as error:
            raise ValueError('Invalid measured pose') from error
        return self._base_pose(transform)

    def _base_pose(self, world_from_lidar):
        if self.base is not self:
            return self.from_base(self.base._base_pose(world_from_lidar))
        transform = world_from_lidar @ self.lidar_from_base
        return np.array([*transform[:2, 3], np.arctan2(transform[1, 0], transform[0, 0])])

    def polygon(self, pose):
        x, y, yaw = pose
        c, s = np.cos(yaw), np.sin(yaw)
        return self.footprint @ np.array([[c, s], [-s, c]])+np.array([x, y])


@lru_cache(maxsize=8)
def parking_geometry(geometry):
    """Measured low body of this chair at the tested tables, same base and sensors."""
    if geometry.base is not geometry:
        return parking_geometry(geometry.base).motion_frame
    if (geometry.assumed or not isinstance(geometry.source, dict)
            or geometry.source.get('vehicle_id') != 'wheelchair_tl_local'
            or geometry.axis_aligned_box != (-.28, -.33, .82, .33)
            or not np.allclose(geometry.base_from_lidar[:2, 3], [.67, .33])):
        return geometry
    body = geometry.footprint.copy()
    body[body[:, 0] == .82, 0] = .62
    return VehicleGeometry(body, geometry.base_from_lidar, source=geometry.source, assumed=False,
                           motion_center_xy_m=geometry.motion_center_xy_m)


def goal_geometry(geometry, request):
    return parking_geometry(geometry) if request and request.get('t3_parking') else geometry


def footprint_status(snapshot, geometry, pose, margin, *, polygon_check=None):
    """SAT intersection includes touched cells and a conservative square margin."""
    return (polygon_status if polygon_check is None else polygon_check)(snapshot, geometry.polygon(pose), margin)


def goal_obstruction(snapshot, geometry, goal, margin):
    """Prove a blocked endpoint; None means undecided, not a free full body.

    An XY goal permits every yaw. Only the disk contained in every rotated
    footprint may reject all orientations. Use actual XY and cell rectangles,
    never an inflated cell-centre cost or a finite failed yaw sample.
    """
    if len(goal)==3:
        status=footprint_status(snapshot,geometry,goal,margin)
        return None if status=='free' else status
    polygon=geometry.footprint;next_vertex=np.roll(polygon,-1,axis=0)
    cross=polygon[:,0]*next_vertex[:,1]-polygon[:,1]*next_vertex[:,0]
    if not ((cross>0).all() or (cross<0).all()):return None
    radius=geometry.inscribed_radius+margin;xy=np.asarray(goal[:2],float)
    m=snapshot.metadata;resolution=m['resolution'];origin=np.asarray(m['origin_xy']);cells=snapshot.layers['occupancy']
    shape=np.array(cells.shape)[::-1]
    if (xy-radius<origin).any() or (xy+radius>origin+shape*resolution).any():return 'outside'
    lo=np.maximum(0,np.floor((xy-radius-origin)/resolution).astype(int))
    hi=np.minimum(shape-1,np.floor((xy+radius-origin)/resolution).astype(int))
    y,x=np.mgrid[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
    centres=origin+np.stack((x+.5,y+.5),axis=-1)*resolution
    delta=np.maximum(abs(centres-xy)-resolution/2,0.)
    values=cells[y,x][(delta**2).sum(axis=-1)<(radius-1e-10)**2]
    if (values==100).any():return 'occupied'
    if (values==-1).any():return 'unknown'
    return None


def polygon_status(snapshot, polygon, margin):
    """Classify an entire convex polygon, including touched grid cells."""
    res = float(snapshot.metadata['resolution'])
    x, y = snapshot.metadata['origin_xy']
    cells = np.asarray(snapshot.layers['occupancy'])
    if cells.flags.writeable:
        cells = cells.view()
        cells.flags.writeable = False
    code = _polygon_grid_status(cells,
        np.ascontiguousarray(polygon, dtype=np.float64), float(x), float(y), res, float(margin))
    return {0:'free', 100:'occupied', -1:'unknown', -2:'outside'}[code]


@njit(cache=True, nogil=True)
def _cell_axes(polygon, half_size):
    axes = np.empty((len(polygon)+2, 5))
    axes[0, :2] = (1., 0.)
    axes[1, :2] = (0., 1.)
    for i in range(len(polygon)):
        a, b = polygon[i-1], polygon[i]
        axes[i+2, :2] = (a[1]-b[1], b[0]-a[0])
    for axis in axes:
        nx, ny = axis[:2]
        low = high = polygon[0,0]*nx+polygon[0,1]*ny
        for point in polygon[1:]:
            value = point[0]*nx+point[1]*ny
            low, high = min(low, value), max(high, value)
        axis[2], axis[3] = low-1e-10, high+1e-10
        axis[4] = half_size*(abs(nx)+abs(ny))
    return axes


@njit(cache=True, nogil=True, inline='always')
def _overlaps_cell(x, y, axes):
    for nx, ny, low, high, radius in axes:
        point = x*nx+y*ny
        if not (point+radius >= low and point-radius <= high):
            return False
    return True


@njit(cache=True, nogil=True)
def _polygon_grid_status(cells, polygon, origin_x, origin_y, res, margin):
    half = res/2
    x0 = int(np.floor((polygon[:,0].min()-margin-origin_x)/res))
    x1 = int(np.floor((polygon[:,0].max()+margin-origin_x)/res))
    y0 = int(np.floor((polygon[:,1].min()-margin-origin_y)/res))
    y1 = int(np.floor((polygon[:,1].max()+margin-origin_y)/res))
    if x0 < 0 or y0 < 0 or x1 >= cells.shape[1] or y1 >= cells.shape[0]:
        return -2
    axes = _cell_axes(polygon, half+margin)
    status = 0
    for y in range(y0, y1+1):
        for x in range(x0, x1+1):
            value = cells[y, x]
            if value != 0 and _overlaps_cell(x*res+origin_x+half, y*res+origin_y+half, axes):
                if value == 100:
                    return 100
                if value == -1:
                    status = -1
    return status


@njit(cache=True, nogil=True)
def polygon_cells(polygon, centres, half_size):
    """Conservative SAT intersections shared by individual poses and kernels."""
    axes = _cell_axes(polygon, half_size)
    return np.array([_overlaps_cell(x, y, axes) for x, y in centres])


@njit(cache=True, nogil=True)
def _empty_intervals(cells, poses, x0, y0, resolution, radius, margin):
    """Cover even the enlarged midpoint test used by the first subdivision."""
    clear = np.zeros(len(poses) - 1, np.bool_)
    for i in range(len(clear)):
        x, y, yaw = poses[i]
        dx, dy = poses[i + 1, 0] - x, poses[i + 1, 1] - y
        turn = abs((poses[i + 1, 2] - yaw + np.pi) % (2 * np.pi) - np.pi)
        extent = radius + margin + (np.hypot(dx, dy) + radius * turn) / 2 + 1e-8
        x, y = x + dx / 2 - x0, y + dy / 2 - y0
        left, right = int(np.floor((x - extent) / resolution)), int(np.floor((x + extent) / resolution))
        low, high = int(np.floor((y - extent) / resolution)), int(np.floor((y + extent) / resolution))
        if not (0 <= left <= right < cells.shape[1] and 0 <= low <= high < cells.shape[0]):
            continue
        free = True
        for row in range(low, high + 1):
            for col in range(left, right + 1):
                if cells[row, col] != 0:
                    free = False
                    break
            if not free:
                break
        clear[i] = free
    return clear


def warm_polygon_status():
    """Warm exact checks and footprint diagnostics before live queries."""
    polygon = types.Array(types.float64, 2, 'C')
    for layout in ('C', 'A'):
        grid = types.Array(types.int8, 2, layout, readonly=True)
        signature = (grid, polygon, *(types.float64,)*4)
        if signature not in _polygon_grid_status.signatures:
            _polygon_grid_status.compile(signature)
        sweep_signature = (grid, polygon, *(types.float64,)*5)
        if sweep_signature not in _empty_intervals.signatures:
            _empty_intervals.compile(sweep_signature)
    signature = (polygon, polygon, types.float64)
    if signature not in polygon_cells.signatures:
        polygon_cells.compile(signature)


def footprint_details(snapshot, geometry, pose, margin, *, source_snapshot=None):
    """Explain unavailable evidence without relabeling any unknown cell."""
    polygon=geometry.polygon(pose);m=snapshot.metadata;r=m['resolution'];origin=np.asarray(m['origin_xy'])
    low=np.floor((polygon.min(0)-margin-origin)/r).astype(int)
    high=np.floor((polygon.max(0)+margin-origin)/r).astype(int)
    height,width=snapshot.layers['occupancy'].shape
    if (low<0).any() or high[0]>=width or high[1]>=height:return dict(status='outside')
    y,x=np.mgrid[low[1]:high[1]+1,low[0]:high[0]+1]
    keep=polygon_cells(polygon,np.column_stack((x.ravel(),y.ravel()))*r+origin+r/2,r/2+margin)
    x,y=x.ravel()[keep],y.ravel()[keep];values=snapshot.layers['occupancy'][y,x];unknown=values==-1
    result=dict(cells=int(len(values)),free=int((values==0).sum()),occupied=int((values==100).sum()),unknown=int(unknown.sum()))
    centres=np.column_stack((x,y))*r+origin+r/2
    physical=polygon_cells(polygon,centres,r/2)
    result['occupied_intersecting_footprint']=int(((values==100)&physical).sum())
    result['occupied_only_in_margin']=int(((values==100)&~physical).sum())
    if source_snapshot is not None:
        occupied=values==100
        iy,ix=y[occupied],x[occupied]
        background=source_snapshot.layers.get('navigation_occupancy',source_snapshot.layers['occupancy'])
        source=source_snapshot.layers.get('navigation_source')
        stamps=source_snapshot.layers.get('navigation_source_stamp')
        result['occupied_cells']=dict(xy_m=centres[occupied].tolist(),intersects_body=physical[occupied].tolist(),
            measured_occupancy=source_snapshot.layers['occupancy'][iy,ix].tolist(),
            background_occupancy=background[iy,ix].tolist(),
            navigation_source=None if source is None else source[iy,ix].tolist(),
            navigation_source_stamp_s=None if stamps is None else
                [float(value) if np.isfinite(value) else None for value in stamps[iy,ix]])
    # This is a geometric diagnostic, never permission to clear the robot area.
    edges=np.roll(polygon,-1,axis=0)-polygon
    sign=np.sign(np.cross(edges[0],edges[1]))
    inside=np.ones(len(centres),bool)
    for point,edge in zip(polygon,edges):
        normal=sign*np.array([-edge[1],edge[0]])
        inside&=((centres-point)@normal-r/2*np.abs(normal).sum()>=1e-10)
    result['unknown_fully_inside_footprint']=int((unknown&inside).sum())
    result['unknown_on_footprint_boundary']=int((unknown&~inside).sum())
    if 'ground_support' in snapshot.layers:
        support=snapshot.layers['ground_support'][y,x]
        result['unknown_without_ground_support']=int((unknown&~support).sum())
    if 'coverage' in snapshot.layers and unknown.any():
        coverage=snapshot.layers['coverage'][y[unknown],x[unknown]]
        coverage=coverage[np.isfinite(coverage)]
        if len(coverage): result['unknown_vertical_coverage_range']=[float(coverage.min()),float(coverage.max())]
    if 'observed' in snapshot.layers:
        result['unknown_with_observed_evidence']=int((unknown&snapshot.layers['observed'][y,x]).sum())
    return result


def wrap(angle):
    return (angle+np.pi) % (2*np.pi)-np.pi


def path_poses(xy, start_yaw, goal_yaw=None):
    """Explicit rotations at vertices plus straight segments; geometry only."""
    xy = np.asarray(xy, dtype=float)
    xy = xy[np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1e-10]]
    if len(xy) > 2:
        a, b = np.diff(xy, axis=0)[:-1], np.diff(xy, axis=0)[1:]
        straight = (np.abs(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]) < 1e-10) & ((a*b).sum(axis=1) > 0)
        xy = xy[np.r_[True, ~straight, True]]
    poses = [[*xy[0], float(start_yaw)]]
    for a, b in zip(xy[:-1], xy[1:]):
        if np.linalg.norm(b-a) < 1e-10: continue
        heading = float(np.arctan2(*(b-a)[::-1]))
        poses.extend([[*a, heading], [*b, heading]])
    if goal_yaw is not None: poses.append([*xy[-1], float(goal_yaw)])
    # Ensure even a zero-length route checks the actual starting footprint.
    if len(poses) == 1: poses.append(poses[0])
    return np.asarray(poses)


def compact_poses(poses):
    """Remove redundant straight states without changing rotations or reversing."""
    poses=np.asarray(poses,dtype=float)
    if len(poses)<3:return poses
    delta=np.diff(poses[:,:2],axis=0);turn=wrap(np.diff(poses[:,2]))
    keep=np.r_[True,(np.linalg.norm(delta,axis=1)>1e-10)|(np.abs(turn)>1e-10)]
    poses=poses[keep]
    if len(poses)<3:return poses
    a,b=np.diff(poses[:,:2],axis=0)[:-1],np.diff(poses[:,:2],axis=0)[1:]
    straight=(np.abs(a[:,0]*b[:,1]-a[:,1]*b[:,0])<1e-10)&((a*b).sum(axis=1)>0)
    same=(np.abs(wrap(np.diff(poses[:,2])))<1e-10)
    return poses[np.r_[True,~(straight&same[:-1]&same[1:]),True]]


def swept_check(snapshot, geometry, poses, margin, max_samples, *, prefix=True, certified=None, budget=None,
                polygon_check=polygon_status):
    """Certify whole translation sweeps; subdivide only blocked or uncertain intervals."""
    from scipy.spatial import ConvexHull
    poses=np.asarray(poses,dtype=float)
    checked = 1; distance = 0.; last = None
    if budget is not None and not budget.check():
        return dict(status='budget_exceeded',checked_samples=0,valid_distance_m=0.,last_valid_pose=None)
    if certified is not None and np.shape(certified)!=(len(poses),):raise ValueError('Invalid sweep interval certificates')
    def pose_status(pose, clearance):
        if polygon_check is polygon_status:
            return footprint_status(snapshot,geometry,pose,clearance)
        return polygon_check(snapshot,geometry.polygon(pose),clearance)
    if certified is not None and certified[0]:status='free'
    elif budget is not None and not budget.check(1):status='budget_exceeded'
    else:status=pose_status(poses[0],margin)
    if status!='free':return dict(status=status,checked_samples=checked,valid_distance_m=0.,failed_segment=0,
                                  failed_pose=poses[0].tolist(),last_valid_pose=None)
    last=poses[0].tolist()
    empty = None
    if (polygon_check is polygon_status and certified is None and budget is None and
            isinstance(geometry, VehicleGeometry) and 2 < len(poses) <= max_samples):
        cells = snapshot.layers['occupancy'].view()
        cells.flags.writeable = False
        empty = _empty_intervals(cells, poses.copy(), *map(float, snapshot.metadata['origin_xy']),
                                 float(snapshot.metadata['resolution']), float(geometry.radius), float(margin))
    for index, (a, b) in enumerate(zip(poses[:-1], poses[1:])):
        delta = b-a
        delta[2] = wrap(delta[2])
        turn = delta[2]
        length = float(np.linalg.norm(delta[:2]))
        motion = length+geometry.radius*abs(turn)
        translation = abs(turn)<1e-12 and length>1e-12
        if budget is not None and not budget.check():
            return dict(status='budget_exceeded',checked_samples=checked,valid_distance_m=distance,last_valid_pose=last)
        if certified is not None and certified[index+1]:
            distance+=length;last=b.tolist();continue
        if empty is not None and empty[index] and checked < max_samples:
            checked += 1
            last = (a + delta).tolist()
            distance += length
            continue
        pending=[(0.,1.)]
        verified_t=0.;known_failure=None
        while pending:
            low,high=pending.pop();t=(low+high)/2
            pose=a+delta*t
            if checked>=max_samples or budget is not None and not budget.check(1):
                status='budget_exceeded'
            else:
                enclosure=motion*(high-low)/2
                if translation:
                    endpoints=np.array([a+delta*low,a+delta*high])
                    endpoints[:,2]=a[2]
                    polygon_endpoints=np.vstack([geometry.polygon(endpoint) for endpoint in endpoints])
                    polygon=polygon_endpoints[ConvexHull(polygon_endpoints).vertices]
                    status=polygon_check(snapshot,polygon,margin)
                else:
                    status=pose_status(pose,margin+enclosure)
                checked+=1
                if status=='free':
                    verified_t=high;last=(a+delta*high).tolist();continue
                if translation and not prefix:
                    return dict(status=status,checked_samples=checked,valid_distance_m=distance,
                        failed_segment=index,failed_pose=None,last_valid_pose=last,failure_location='convex_translation_sweep')
                actual='free'
                if checked<max_samples and (budget is None or budget.check(1)):
                    actual=pose_status(pose,margin);checked+=1
                    if actual!='free':known_failure=(actual,pose.copy())
                    if actual!='free' and not prefix:
                        return dict(status=actual,checked_samples=checked,valid_distance_m=distance,
                            failed_segment=index,failed_pose=pose.tolist(),last_valid_pose=last)
                if budget is not None and not budget.check():status='budget_exceeded'
                elif enclosure>1e-4 and checked<max_samples:
                    pending.extend([(t,high),(low,t)]);continue
                else:
                    status=actual if actual!='free' else 'uncertified_clearance'
                    if status=='uncertified_clearance' and known_failure is not None:
                        status,pose=known_failure
            return dict(status=status,checked_samples=checked,
                valid_distance_m=distance+length*verified_t,
                failed_segment=index,failed_pose=pose.tolist(),last_valid_pose=last)
        distance += length
    if budget is not None and not budget.check():
        return dict(status='budget_exceeded',checked_samples=checked,valid_distance_m=distance,last_valid_pose=last)
    return dict(status='free', checked_samples=checked, valid_distance_m=distance, last_valid_pose=last)
