"""Bind the offline detector to the raw scan and its current local pose."""
from collections import Counter

import numpy as np
import yaml

from perception.detection_tracking.annotation.worker import DetectorClient
from perception.detection_tracking.inference.config import load_config, project_path
from perception.detection_tracking.inference.geometry import validate_transform
from perception.sensors.pointcloud import input_fingerprint

from .mapping_person_mask import MappingPersonMask


SCAN_GAP_FACTOR = 1.5
CLOCK = 'recorded_bag_offline'


class MappingPeopleFilter:
    """Run one blocking detector and filter the matching deskewed scan."""

    def __init__(self, python, gpu, bag_fingerprint, detector_config=None):
        settings = load_config(detector_config)
        effective = yaml.safe_load(project_path(settings['detector']['config']).read_text())
        if '_BASE_CONFIG_' in effective:
            raise ValueError('Use the standalone deployed detector configuration')
        self.sequence = 'mapping:' + bag_fingerprint['sha256']
        self.gpu = str(gpu)
        self.mask = MappingPersonMask()
        self.tracking = settings['tracking']
        self.counts = Counter(scans=0, detector_scans=0, pose_unavailable_scans=0,
                              empty_cloud_scans=0, history_resets=0, masked_scans=0,
                              input_points=0, removed_points=0)
        self.statuses = Counter()
        self.mask_counts = Counter(detections=0, eligible_tracks=0, supported_tracks=0, masked_tracks=0)
        self.previous_stamp_ns = None
        self.previous_duration = None
        self.history_identity = None
        self.history_epoch = 0
        self.client = DetectorClient(python, gpu, settings, effective, tracking=self.tracking)
        self.detector = self.client.metadata

    def _reset_history(self):
        self.mask.reset()
        if self.history_identity is not None:
            self.history_epoch += 1
            self.counts['history_resets'] += 1
            self.history_identity = None

    def __call__(self, batch, cloud, pose, state_row):
        if self.client is None:
            raise RuntimeError('Mapping detector has been closed')
        cloud = np.asarray(cloud)
        if cloud.ndim != 2 or cloud.shape[1] != 5:
            raise ValueError('Mapping detector requires deskewed points with shape (N,5)')
        stamp_ns = batch['stamp_ns']
        duration = batch['end'] - batch['begin']
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError('Mapping detector requires a positive measured scan duration')
        if self.previous_stamp_ns is not None:
            interval = (stamp_ns - self.previous_stamp_ns) / 1e9
            if interval <= 0:
                raise ValueError('Mapping detector requires strictly increasing raw scan timestamps')
            # A missing sweep can be shorter than the tracker's general reset gap.
            gap = min(self.tracking['reset_gap_s'], SCAN_GAP_FACTOR * max(duration, self.previous_duration))
            if interval > gap:
                self._reset_history()
        self.previous_stamp_ns, self.previous_duration = stamp_ns, duration
        self.counts['scans'] += 1
        self.counts['input_points'] += len(cloud)
        if pose is None or state_row['health'] != 0 or not len(cloud):
            self._reset_history()
            self.counts['pose_unavailable_scans'] += int(pose is None or state_row['health'] != 0)
            self.counts['empty_cloud_scans'] += int(not len(cloud))
            return cloud

        sensor_frame = batch['sensor_frame']
        if (state_row['stamp_ns'] != stamp_ns or state_row['stamp_s'] != batch['end']
                or state_row['frame_id'] != 'odom' or state_row['child_frame_id'] != sensor_frame):
            raise ValueError('Mapping detector pose does not bind to the current raw scan')
        pose = validate_transform(pose)
        identity = (state_row['session_id'], state_row['generation'], sensor_frame)
        if self.history_identity != identity:
            self._reset_history()
            self.history_identity = identity
        points = np.asarray(batch['raw'], dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 4:
            raise ValueError('Mapping detector requires original XYZI points with shape (N,4)')
        stamp_s = stamp_ns / 1e9
        observation = self.sequence + '/' + str(stamp_ns)
        digest = input_fingerprint(points, self.sequence, observation, stamp_s, sensor_frame)
        frame = dict(id=observation, source_id=self.sequence, stamp_ns=stamp_ns,
                     sensor_frame=sensor_frame, clock_domain=CLOCK, world_frame='odom',
                     timestamp_source='lidar_scan_end', fingerprint=digest)
        bound_pose = dict(source_id=self.sequence, query_stamp_ns=stamp_ns, valid=True,
                          stamp_ns=stamp_ns, frame_id='odom',
                          session_id=state_row['session_id'] + ':' + str(self.history_epoch),
                          generation=state_row['generation'], local_from_lidar=pose.tolist())
        row = self.client.track(frame, points, bound_pose)
        if (row['observation_id'] != observation or row['sequence_id'] != self.sequence
                or row['input_fingerprint'] != digest or row['stamp_s'] != stamp_s
                or row['detection_frame_id'] != sensor_frame or row['clock_domain'] != CLOCK):
            raise ValueError('Mapping detector returned an observation for another raw scan')
        self.counts['detector_scans'] += 1
        if row['health'] != 'valid':
            self._reset_history()
            self.statuses[row['reason']] += 1
            return cloud
        if (row['frame_id'] != 'odom' or row['pose_health'] != 'valid' or row['pose_stamp_s'] != stamp_s
                or not np.array_equal(row['world_from_lidar'], pose)):
            raise ValueError('Mapping detector returned another pose for the current raw scan')
        row['stamp_ns'] = stamp_ns
        row['localization_binding'] = dict(session_id=state_row['session_id'], generation=state_row['generation'],
                                           frame_id='odom', source=state_row['source'])
        keep, stats = self.mask.select(cloud, pose, row, stamp_ns)
        if keep.shape != (len(cloud),) or keep.dtype != np.bool_:
            raise ValueError('Mapping detector mask must select rows of the current deskewed scan')
        removed = len(cloud) - int(np.count_nonzero(keep))
        self.counts['removed_points'] += removed
        self.counts['masked_scans'] += int(removed > 0)
        self.statuses[stats['status']] += 1
        self.mask_counts.update({key: stats[key] for key in self.mask_counts})
        return cloud[keep] if removed else cloud

    def summary(self):
        return dict(detector=self.detector, tracking=self.tracking, mask_policy=self.mask.policy,
                    gpu=self.gpu, clock_domain=CLOCK,
                    source_id=self.sequence, continuity_gap_scan_duration_factor=SCAN_GAP_FACTOR,
                    counts=dict(self.counts, **self.mask_counts), statuses=dict(self.statuses))

    def close(self):
        if self.client is not None:
            client, self.client = self.client, None
            client.close()
