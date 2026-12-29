"""Reuse only the mapped coordinates from a recorded RViz segment."""
from dataclasses import dataclass
from datetime import datetime
import json
import math

from navigation.planning.manual_goal import direct_rviz_goal


@dataclass(frozen=True)
class RecordedRoute:
    label: str
    lidar: dict
    start: tuple
    end: tuple

    def prepare(self, bridge, endpoint, stamp_s):
        pose = {'drive_start': self.start, 'drive_end': self.end}[endpoint]
        args = dict(frame=bridge.frame, position=[*pose[:2], 0.], stamp_s=stamp_s)
        if len(pose) == 2:
            return bridge.prepare_point(**args)
        half = pose[2] / 2
        return bridge.prepare_goal(**args, quaternion=[0., 0., math.sin(half), math.cos(half)])


def recorded_route(index, manifest, geometry):
    if index['status'] != 'saved' or index.get('external'):
        return None
    meta = index['metadata']
    goal = meta['goal']
    lidar = meta.get('initial_mapped_lidar_pose')
    if (not lidar or not direct_rviz_goal(goal) or meta.get('goal_accepted') is not True
            or meta['map_fingerprint'] != manifest['source']['map_fingerprint']
            or meta['map_snapshot_id'] != manifest['snapshot_id'] or goal['map_snapshot_id'] != manifest['snapshot_id']
            or not (goal['frame_id'] == lidar['map_frame'] == meta['map_frame'] == manifest['frame_id'])
            or lidar['child_frame_id'] != 'rslidar' or goal['target_reference'] != 'base_link'):
        return None
    end = tuple(goal['goal'])
    if len(end) != (2 if goal['source'] == 'rviz_clicked_point' else 3) or not all(
            type(v) in (int, float) and math.isfinite(v) for v in end):
        return None
    measured = dict(position=lidar['map_position'], quaternion_xyzw=lidar['map_quaternion_xyzw'])
    start = tuple(geometry.base.measured_pose(measured))
    when = datetime.fromisoformat(index['created_at']).astimezone().strftime('%m-%d %H:%M:%S')
    name = index.get('name') or ''
    label = f'{when}  ({start[0]:.2f}, {start[1]:.2f}) → ({end[0]:.2f}, {end[1]:.2f})'
    if len(end) == 3:
        label += f' {math.degrees(end[2]):.0f}°'
    if name and name != 'navigation.bag':
        label += ' · ' + name
    return RecordedRoute(label, measured, start, end)


def load_routes(paths, manifest, geometry):
    routes = {}
    for path in paths:
        try:
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 2**20:
                continue
            index = json.loads(path.read_text())
            route = recorded_route(index, manifest, geometry)
            if route and index['id'] == path.parent.name:
                routes[index['id']] = route
        except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError):
            continue  # Incomplete or older recordings must not block startup.
    return routes


class RouteHistory:
    """Read older sessions once, then refresh only changed local recordings."""

    def __init__(self, output, manifest, geometry):
        self.directory = output / 'goal_bags'
        self.manifest = manifest
        self.geometry = geometry
        self.routes = load_routes(output.parent.glob('*/goal_bags/*/index.json'), manifest, geometry)
        self._segments = {}
        self._items = self._labels()

    def _labels(self):
        return [dict(id=k, label=self.routes[k].label) for k in sorted(self.routes, reverse=True)]

    def panel_items(self, segments):
        changed = False
        for item in segments:
            key = item['id']
            state = item['status'], item.get('name')
            if self._segments.get(key) == state:
                continue
            self._segments[key] = state
            self.routes.pop(key, None)
            if state[0] == 'saved':
                path = self.directory / key / 'index.json'
                self.routes.update(load_routes([path], self.manifest, self.geometry))
            changed = True
        if changed:
            self._items = self._labels()
        return self._items
