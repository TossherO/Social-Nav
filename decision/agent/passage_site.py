"""Operator handover sites in the official stitched map."""

from dataclasses import dataclass
import math

NORTH_DOOR_ID = 'p-02-2'
RIDGE_ID = 'a-06'
RAMP_ID = 'a-03'
PASSAGE_IDS = (NORTH_DOOR_ID, RIDGE_ID)
NORTH_DOOR_LOCALIZATION_MAP_ID = 'roll:3f715bcc813891fb539dea605804a246c436b970a8beab625a9775b9e4079bc1'
NORTH_DOOR_MAP_SNAPSHOT_ID = 'roll:3f715bcc813891fb539dea605804a246c436b970a8beab625a9775b9e4079bc1:incremental:a6af1c8778dcf1e7717d'
# The mapped traversals go outside toward +Y. The line reaches into both
# sides of the doorway, so its length does not represent the free width.
NORTH_DOOR_SEGMENT = ((6.856744352388038, 16.374496169825928), (9.856744352388038, 16.374496169825928))
FOLLOW_WAIT_CLEARANCE_M = .50
FOLLOW_EXIT_CLEARANCE_M = .20
NORTH_DOOR_TAKEOVER_DEPTH_M = 6.
NORTH_DOOR_TAKEOVER_HALF_WIDTH_M = 3.5


@dataclass(frozen=True)
class PassageSite:
    target_id: str
    name: str
    segment: tuple
    exit_sides: tuple
    polygon: tuple = ()

    def coordinates(self, point):
        a, b = self.segment
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy)
        x, y = point[0] - (a[0] + b[0]) / 2, point[1] - (a[1] + b[1]) / 2
        return (x * dx + y * dy) / length, (y * dx - x * dy) / length

    def side(self, distance):
        return self.exit_sides[1] if distance > 0 else self.exit_sides[0]

    def edge_distance(self, sign):
        return max((sign * self.coordinates(point)[1] for point in self.polygon), default=0.)

    def map_point(self, along, normal):
        a, b = self.segment
        length = math.dist(a, b)
        tangent_x, tangent_y = (b[0] - a[0]) / length, (b[1] - a[1]) / length
        return [(a[0] + b[0]) / 2 + along * tangent_x - normal * tangent_y,
                (a[1] + b[1]) / 2 + along * tangent_y + normal * tangent_x]


def _official_map(catalog):
    value = catalog.value
    return (value.get('map_snapshot_id') == NORTH_DOOR_MAP_SNAPSHOT_ID and
            value.get('localization_map_id') == NORTH_DOOR_LOCALIZATION_MAP_ID and value.get('floor_id') == 'floor1' and
            value.get('frame_id') == 'map' and catalog.condition == 'complete')


def transit_ramp(catalog):
    if _official_map(catalog):
        return catalog.regions.get(RAMP_ID)


def _ridge_segment(polygon):
    # The surveyed strip is a quadrilateral. Connect the centres of its two
    # opposite short edges, ordered from west to east for stable side names.
    if len(polygon) != 4:
        raise ValueError('The official a-06 passage requires a four-corner strip')
    edges = list(zip(polygon, (*polygon[1:], polygon[0])))
    lengths = [math.dist(a, b) for a, b in edges]
    short = sorted(range(4), key=lengths.__getitem__)[:2]
    if abs(short[0] - short[1]) != 2 or min(lengths[i] for i in short) <= 0:
        raise ValueError('The official a-06 passage requires opposing short edges')
    centres = tuple(sorted(tuple((a + b) / 2 for a, b in zip(*edges[i])) for i in short))
    if centres[0] == centres[1]:
        raise ValueError('The official a-06 passage has no finite centreline')
    return centres


def passage_sites(catalog):
    if not _official_map(catalog):
        return {}
    sites = {}
    door = catalog.places.get(NORTH_DOOR_ID, {})
    if door.get('pose') is not None:
        sites[NORTH_DOOR_ID] = PassageSite(NORTH_DOOR_ID, door['name'], NORTH_DOOR_SEGMENT, ('inside', 'outside'))
    ridge = catalog.regions.get(RIDGE_ID)
    if ridge is not None:
        polygon = tuple(tuple(point) for point in ridge['polygon'])
        sites[RIDGE_ID] = PassageSite(RIDGE_ID, ridge['name'], _ridge_segment(polygon), ('southeast', 'northwest'), polygon)
    return sites


def passage_keepout_segments(catalog):
    return tuple(site.segment for site in passage_sites(catalog).values())


def _pose_valid(pose, size):
    return pose is not None and len(pose) >= size and all(math.isfinite(v) for v in pose[:size])


def _side_sign(site, side):
    if side not in site.exit_sides:
        raise ValueError('unknown_passage_side')
    return 1. if side == site.exit_sides[1] else -1.


def _body_clearance(site, pose, geometry, sign):
    if len(pose) == 2:
        # An XY-only navigation goal permits any terminal heading.
        nearest = sign * site.coordinates(pose)[1] - geometry.radius
    else:
        nearest = min(sign * site.coordinates(point)[1] for point in geometry.polygon(pose))
    return nearest - site.edge_distance(sign)


def passage_waiting_area(site, origin_pose, exit_side=None):
    if not _pose_valid(origin_pose, 2):
        return dict(status='unavailable', reason='current_map_pose_required', target_id=site.target_id)
    _, normal_distance = site.coordinates(origin_pose)
    sign = 1. if normal_distance > 0 else -1.
    if abs(normal_distance) < site.edge_distance(sign) + .20:
        return dict(status='unavailable', reason='current_side_of_passage_uncertain', target_id=site.target_id)
    side = site.side(normal_distance)
    if exit_side == side:
        return dict(status='unavailable', reason='already_on_requested_exit_side', target_id=site.target_id,
                    current_side=side)
    suggested = site.map_point(0., sign * (2.5 + site.edge_distance(sign)))
    return dict(status='available', target_id=site.target_id, current_side=side, suggested_xy=suggested)


def passage_waiting_pose(site, area, pose, geometry, *, minimum_clearance_m=.50, takeover=False):
    if (area.get('status') != 'available' or not _pose_valid(pose, 2) or
            geometry is None or geometry.assumed):
        return False
    along, signed_distance = site.coordinates(pose)
    sign = 1. if area['current_side'] == site.exit_sides[1] else -1.
    distance = sign * signed_distance - site.edge_distance(sign)
    early = takeover and site.target_id == NORTH_DOOR_ID and area['current_side'] == 'inside'
    width, depth = (NORTH_DOOR_TAKEOVER_HALF_WIDTH_M, NORTH_DOOR_TAKEOVER_DEPTH_M) if early else (2.5, 4.)
    if abs(along) > width or distance > depth:
        return False
    if len(pose) != 2 and not _pose_valid(pose, 3):
        return False
    return bool(_body_clearance(site, pose[:3], geometry, sign) >= minimum_clearance_m)


def refine_waiting_suggestion(site, area, grid, geometry, margin):
    """Prefer free yaw, otherwise suggest a checked approach facing the passage."""
    import numpy as np
    from navigation.planning.footprint import footprint_status, polygon_status

    xy = area.pop('suggested_xy')
    if geometry is None or geometry.assumed:
        return
    square = geometry.radius * np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
    if passage_waiting_pose(site, area, xy, geometry) and polygon_status(grid, square + xy, margin) == 'free':
        area['suggested_xy'] = xy
        return
    center = site.map_point(0., 0.)
    yaw = math.atan2(center[1] - xy[1], center[0] - xy[0])
    pose = [*xy, yaw]
    if passage_waiting_pose(site, area, pose, geometry) and footprint_status(grid, geometry, pose, margin) == 'free':
        area['suggested_pose'] = pose
        return
    # The generated approach is an area, not an exact user destination.
    # Check nearby poses facing the entrance before asking the Agent to pick.
    from navigation.planning.planner import follow_goal_alternatives
    origin = 2*np.asarray(xy) - center
    for point in follow_goal_alternatives(grid,geometry,origin,np.asarray(xy),margin):
        candidate=[*point.tolist(),yaw]
        if (passage_waiting_pose(site,area,candidate,geometry) and
                footprint_status(grid,geometry,candidate,margin)=='free'):
            area['suggested_pose']=candidate
            return


def passage_exit_reached(site, entry_xy, current_pose, geometry, *, exit_side=None, crossed_segment=False):
    if (not _pose_valid(entry_xy, 2) or not _pose_valid(current_pose, 3) or
            geometry is None or geometry.assumed):
        return False
    entry_along, entry_distance = site.coordinates(entry_xy)
    along, distance = site.coordinates(current_pose)
    side = site.side(distance)
    sign = 1. if distance > 0 else -1.
    # The exit proximity bound guards endpoint-only inference. A measured
    # crossing also permits stopping farther along the same exit corridor.
    indoor = site.target_id == NORTH_DOOR_ID and site.side(entry_distance) == 'inside'
    width, depth = (NORTH_DOOR_TAKEOVER_HALF_WIDTH_M, NORTH_DOOR_TAKEOVER_DEPTH_M) if indoor else (3., 5.)
    if (abs(entry_along) > width or abs(along) > 3. or
            not site.edge_distance(-sign) + .20 <= abs(entry_distance) <= site.edge_distance(-sign) + depth or
            (not crossed_segment and abs(distance) > site.edge_distance(sign) + 5.) or
            side == site.side(entry_distance) or exit_side not in (None, side)):
        return False
    return bool(_body_clearance(site, current_pose[:3], geometry, sign) >= .20)


def _follow_poses_valid(current_pose, goal, geometry):
    return (_follow_pose_valid(current_pose, geometry) and
            goal is not None and len(goal) in (2, 3) and _pose_valid(goal, len(goal)))


def _follow_pose_valid(pose, geometry):
    return geometry is not None and not geometry.assumed and _pose_valid(pose, 3)


def passage_follow_waiting_goal(site, current_map_pose, desired_map_goal, geometry, *, entry_side):
    """Keep a safe follow goal or place a stopping point in front of the strip."""
    sign = _side_sign(site, entry_side)
    if (not _follow_poses_valid(current_map_pose, desired_map_goal, geometry) or
            _body_clearance(site, current_map_pose[:3], geometry, sign) <= 0.):
        return None
    if _body_clearance(site, desired_map_goal, geometry, sign) >= FOLLOW_WAIT_CLEARANCE_M:
        return list(desired_map_goal)
    along = site.coordinates(desired_map_goal)[0]
    half_length = math.dist(*site.segment) / 2
    along = max(-half_length, min(half_length, along))
    normal = sign * (site.edge_distance(sign) + geometry.radius + FOLLOW_WAIT_CLEARANCE_M)
    return site.map_point(along, normal)


def _strip_distance(site, point, sign):
    along, normal = site.coordinates(point)
    along_edges = [site.coordinates(vertex)[0] for vertex in (site.polygon or site.segment)]
    along_gap = max(0., min(along_edges) - along, along - max(along_edges))
    return math.hypot(along_gap, max(0., sign * normal - site.edge_distance(sign)))


def passage_follow_near(site, current_map_pose, geometry):
    """Whether the body is still within the local handover area of the strip."""
    if not _follow_pose_valid(current_map_pose, geometry):
        return False
    sign = _side_sign(site, site.side(site.coordinates(current_map_pose)[1]))
    return _strip_distance(site, current_map_pose, sign) <= 4. + geometry.radius


def passage_follow_resume_goal_allowed(site, current_map_pose, desired_map_goal, geometry, *, exit_side):
    """Admit a target with body clearance that leads along or away from the strip."""
    sign = _side_sign(site, exit_side)
    if (not _follow_poses_valid(current_map_pose, desired_map_goal, geometry) or
            min(_body_clearance(site, pose, geometry, sign) for pose in
                (current_map_pose[:3], desired_map_goal)) < FOLLOW_EXIT_CLEARANCE_M):
        return False
    current_distance = _strip_distance(site, current_map_pose, sign)
    target_distance = _strip_distance(site, desired_map_goal, sign)
    return target_distance + 1e-6 >= current_distance


def passage_follow_keepout(site, side, grid_metadata, *, padding_m=1.):
    """Extend the strip's outer edge across the mapped raster for a guarded goal."""
    sign = _side_sign(site, side)
    x, y = grid_metadata['origin_xy']
    height, width = grid_metadata['shape']
    resolution = grid_metadata['resolution']
    along = [site.coordinates((u, v))[0] for u in (x, x + width * resolution)
             for v in (y, y + height * resolution)]
    normal = sign * site.edge_distance(sign)
    return [site.map_point(min(along) - padding_m, normal),
            site.map_point(max(along) + padding_m, normal)]
