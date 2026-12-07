"""Operator handover sites in the official stitched map."""

from dataclasses import dataclass
import math

NORTH_DOOR_ID = 'p-02-2'
RIDGE_ID = 'a-06'
PASSAGE_IDS = (NORTH_DOOR_ID, RIDGE_ID)
NORTH_DOOR_MAP_SNAPSHOT_ID = 'manual_static:b8391571060f93f6c81286ecbdbdc49d69c1a809401704fe03359e6359428416'
NORTH_DOOR_LOCALIZATION_MAP_ID = 'roll:4a1c3e6674a848c46ecf7698fd2dc91effe627fa556042bd1c59f7ed402634af'
# The mapped traversals go outside toward +Y. The line reaches into both
# sides of the doorway, so its length does not represent the free width.
NORTH_DOOR_SEGMENT = ((6.856744352388038, 16.374496169825928), (9.856744352388038, 16.374496169825928))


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


def _official_map(catalog):
    value = catalog.value
    return (value.get('map_snapshot_id') == NORTH_DOOR_MAP_SNAPSHOT_ID and
            value.get('localization_map_id') == NORTH_DOOR_LOCALIZATION_MAP_ID and value.get('floor_id') == 'floor1' and
            value.get('frame_id') == 'map' and catalog.condition == 'complete')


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
    a, b = site.segment
    length = math.dist(a, b)
    offset = sign * (2.5 + site.edge_distance(sign)) / length
    suggested = [(a[0] + b[0]) / 2 - offset * (b[1] - a[1]),
                 (a[1] + b[1]) / 2 + offset * (b[0] - a[0])]
    return dict(status='available', target_id=site.target_id, current_side=side, suggested_xy=suggested)


def passage_waiting_pose(site, area, pose, geometry, *, minimum_clearance_m=.50):
    if (area.get('status') != 'available' or not _pose_valid(pose, 2) or
            geometry is None or geometry.assumed):
        return False
    along, signed_distance = site.coordinates(pose)
    sign = 1. if area['current_side'] == site.exit_sides[1] else -1.
    distance = sign * signed_distance - site.edge_distance(sign)
    if abs(along) > 2.5 or distance > 4.:
        return False
    # An XY-only navigation goal permits any terminal heading.
    if len(pose) == 2:
        clearance = distance - geometry.radius
    elif _pose_valid(pose, 3):
        clearance = min(sign * site.coordinates(point)[1] for point in geometry.polygon(pose)) - site.edge_distance(sign)
    else:
        return False
    return bool(clearance >= minimum_clearance_m)


def passage_exit_reached(site, entry_xy, current_pose, geometry, *, exit_side=None):
    if (not _pose_valid(entry_xy, 2) or not _pose_valid(current_pose, 3) or
            geometry is None or geometry.assumed):
        return False
    entry_along, entry_distance = site.coordinates(entry_xy)
    along, distance = site.coordinates(current_pose)
    side = site.side(distance)
    sign = 1. if distance > 0 else -1.
    if (max(abs(entry_along), abs(along)) > 3. or
            not site.edge_distance(-sign) + .20 <= abs(entry_distance) <= site.edge_distance(-sign) + 5. or
            abs(distance) > site.edge_distance(sign) + 5. or
            side == site.side(entry_distance) or exit_side not in (None, side)):
        return False
    clearance = min(sign * site.coordinates(point)[1] for point in geometry.polygon(current_pose))
    return bool(clearance >= site.edge_distance(sign) + .20)
