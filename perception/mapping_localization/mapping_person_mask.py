"""Conservative, causal selection of person returns for offline map building."""
from collections import Counter

import cv2
import numpy as np

from perception.detection_tracking.inference.geometry import transform_boxes, validate_boxes, validate_transform
from perception.environment.geometry import ground_plane
from perception.environment.layers import load_config
from perception.environment.person_objects import point_owners


_MIN_SCORE = .55
_MIN_FRAMES = 3
_MAX_GAP_NS = 180_000_000
_MIN_POINTS = 4
_MIN_HEIGHT_M = .22
_CORE_RADIUS_M = .32
_FRONT_DEPTH_M = .18


class MappingPersonMask:
    def __init__(self):
        self.ground_config = load_config()
        self.core_config = dict(resolution=.06, min_obstacle_height_m=_MIN_HEIGHT_M, max_height_m=1.85,
                                dynamic=dict(object_radius_limit_m=_CORE_RADIUS_M, max_radius_m=_CORE_RADIUS_M,
                                             padding_m=-.04, seed_distance_m=.24, min_cluster_points=_MIN_POINTS))
        self.reset()

    @property
    def policy(self):
        return dict(min_detection_score=_MIN_SCORE, min_consecutive_frames=_MIN_FRAMES,
                    max_gap_ns=_MAX_GAP_NS, min_core_points=_MIN_POINTS, min_ground_clearance_m=_MIN_HEIGHT_M,
                    max_core_radius_m=_CORE_RADIUS_M, front_depth_m=_FRONT_DEPTH_M)

    def reset(self):
        self._identity = None
        self._stamp_ns = None
        self._support = {}

    def select(self, cloud, pose, row, stamp_ns):
        """Return a keep mask aligned with the input scan and JSON-ready counts."""
        keep = np.ones(len(cloud), dtype=bool)
        stats = dict(status='invalid_observation', detections=0, eligible_tracks=0,
                     supported_tracks=0, masked_tracks=0, removed_points=0)
        stamp_s = stamp_ns / 1e9
        if (not isinstance(row, dict) or row.get('health') != 'valid' or row.get('pose_health') != 'valid'
                or row.get('stamp_s') != stamp_s or row.get('pose_stamp_s') != stamp_s
                or row.get('stamp_ns', stamp_ns) != stamp_ns):
            self.reset()
            return keep, stats
        try:
            pose = validate_transform(pose)
            reported_pose = validate_transform(row['world_from_lidar'])
            detections = validate_boxes(row['detections'])
        except (KeyError, TypeError, ValueError):
            self.reset()
            return keep, stats
        identity = tuple(row.get(key) for key in ('session_id', 'sequence_id', 'generation', 'frame_id'))
        if (not np.allclose(pose, reported_pose, rtol=0, atol=1e-6)
                or any(not isinstance(identity[i], str) or not identity[i] for i in (0, 1, 3))
                or type(identity[2]) is not int or not isinstance(row.get('tracks'), list)):
            self.reset()
            return keep, stats
        elapsed_ns = 0 if self._stamp_ns is None else stamp_ns - self._stamp_ns
        if self._stamp_ns is not None and elapsed_ns <= 0:
            self.reset()
            return keep, stats
        previous = self._support if identity == self._identity and elapsed_ns <= _MAX_GAP_NS else {}
        self._identity, self._stamp_ns, self._support = identity, stamp_ns, {}

        stats['detections'] = len(detections)
        tracks = _observed_tracks(row, detections, stamp_s)
        stats['eligible_tracks'] = len(tracks)
        stats['status'] = 'no_candidate'
        if not tracks:
            return keep, stats

        try:
            boxes = transform_boxes(detections[[track['detection_index'] for track in tracks]], pose)
        except ValueError:
            self.reset()
            stats['status'] = 'invalid_observation'
            return keep, stats
        xyz = np.asarray(cloud)[:, :3]
        finite = np.flatnonzero(np.isfinite(xyz).all(axis=1))
        sensor = pose[:3, 3]
        points = xyz[finite] @ pose[:3, :3].T + sensor
        plane = ground_plane(points, sensor, self.ground_config)
        stats['status'] = 'no_ground'
        if plane is None:
            return keep, stats
        height = points[:, 2] - (points[:, :2] @ plane[:2] + plane[2])
        for track, box in zip(tracks, boxes):
            indices = self._core(points, height, box, sensor)
            if not len(indices):
                continue
            track_id = track['track_id']
            center = box[:3].copy()
            offset = np.median(points[indices], axis=0) - center
            consecutive = 1
            if track_id in previous:
                count, prior_center, prior_offset = previous[track_id]
                displacement = center - prior_center
                if (np.linalg.norm(displacement[:2]) <= .16 + 2.5 * elapsed_ns / 1e9
                        and abs(displacement[2]) <= .20 and np.linalg.norm(offset - prior_offset) <= .28):
                    consecutive = count + 1
            self._support[track_id] = consecutive, center, offset
            if consecutive >= _MIN_FRAMES and track['confirmed'] is True:
                keep[finite[indices]] = False
                stats['masked_tracks'] += 1

        stats['supported_tracks'] = len(self._support)
        stats['removed_points'] = int((~keep).sum())
        if stats['masked_tracks']:
            stats['status'] = 'applied'
        elif self._support:
            stats['status'] = 'warming_up'
        else:
            stats['status'] = 'no_supported_track'
        return keep, stats

    def _core(self, points, height, box, sensor):
        nearby = np.flatnonzero((np.abs(points[:, :2] - box[:2]) <= .90).all(axis=1))
        local_points, local_height = points[nearby], height[nearby]
        ground = np.abs(local_height) <= self.ground_config['ground_tolerance_m']
        if ground.sum() < 6 or np.min(np.ptp(local_points[ground, :2], axis=0)) < .25:
            return []
        owners = point_owners(local_points, box[None], self.core_config, sensor,
                              ground_heights=local_points[:, 2] - local_height)
        core = np.flatnonzero(owners == 0)
        if not len(core):
            return []

        # Keep the front part of the supported cluster and protect returns whose
        # horizontal footprint connects to an above-ground surface outside the box.
        view = box[:2] - sensor[:2]
        view_distance = np.linalg.norm(view)
        if view_distance < .5:
            return []
        offsets = local_points[:, :2] - box[:2]
        depth = offsets[core] @ (view / view_distance)
        core = core[depth <= np.quantile(depth, .2) + _FRONT_DEPTH_M]
        context = (local_height >= _MIN_HEIGHT_M) & (local_height <= 2.1)
        c, s = np.cos(box[6]), np.sin(box[6])
        outside = (np.abs(offsets @ np.array([[c, -s], [s, c]])) > box[3:5] / 2).any(axis=1)
        if (context & outside).any():
            cells = np.floor((offsets + .90) / .08).astype(int)
            raster = np.zeros((24, 24), np.uint8)
            x, y = cells[context].T
            raster[y, x] = 1
            _, labels = cv2.connectedComponents(raster, connectivity=8)
            x, y = cells[context & outside].T
            outside_labels = np.unique(labels[y, x])
            x, y = cells[core].T
            core = core[~np.isin(labels[y, x], outside_labels)]
        if len(core) < _MIN_POINTS or np.ptp(local_height[core]) < .30:
            return []
        return nearby[core]


def _observed_tracks(row, detections, stamp_s):
    tracks = []
    for track in row['tracks']:
        if not isinstance(track, dict):
            continue
        index = track.get('detection_index')
        track_id = track.get('track_id')
        if (track.get('state') != 'observed' or track.get('support') != 'high_score_detection'
                or track.get('last_observed_stamp_s') != stamp_s
                or track.get('lifecycle_generation') != row['generation']
                or not isinstance(track_id, str) or not track_id or type(track.get('confirmed')) is not bool
                or type(index) is not int or not 0 <= index < len(detections)):
            continue
        box = detections[index]
        if (box[7] >= _MIN_SCORE and np.all((box[3:5] >= .25) & (box[3:5] <= 1.10))
                and .90 <= box[5] <= 2.25):
            tracks.append(track)
    identities = Counter(track['track_id'] for track in tracks)
    indices = Counter(track['detection_index'] for track in tracks)
    return [track for track in tracks
            if identities[track['track_id']] == 1 and indices[track['detection_index']] == 1]
