import unittest
from unittest.mock import patch

import numpy as np

from perception.detection_tracking.inference.detector import CausalSweeps
from perception.mapping_localization.mapping_detector import MappingPeopleFilter
from perception.sensors.pointcloud import input_fingerprint


class MappingDetectorTest(unittest.TestCase):
    def setUp(self):
        client = patch('perception.mapping_localization.mapping_detector.DetectorClient')
        mask = patch('perception.mapping_localization.mapping_detector.MappingPersonMask')
        self.client = client.start().return_value
        self.mask = mask.start().return_value
        self.addCleanup(client.stop)
        self.addCleanup(mask.stop)
        self.client.metadata = {}
        self.client.track.side_effect = self.observation
        self.mask.policy = {}
        self.mask.select.return_value = (np.array([False, True]), dict(
            status='applied', detections=1, eligible_tracks=1, supported_tracks=1, masked_tracks=1))
        self.filter = MappingPeopleFilter('/unused/python', '0', {'sha256': 'input'})
        self.addCleanup(self.filter.close)
        self.cloud = np.array([[1., 2., 3., 4., -1.], [5., 6., 7., 8., 0.]], np.float32)
        self.raw = np.array([[10., 20., 30., 40.]], np.float32)
        self.pose = np.eye(4)
        self.pose[0, 3] = 2

    @staticmethod
    def observation(frame, points, pose):
        return dict(observation_id=frame['id'], sequence_id=frame['source_id'],
                    input_fingerprint=frame['fingerprint'], stamp_s=frame['stamp_ns'] / 1e9,
                    detection_frame_id=frame['sensor_frame'], clock_domain=frame['clock_domain'],
                    health='valid', frame_id=pose['frame_id'], pose_health='valid',
                    pose_stamp_s=pose['stamp_ns'] / 1e9, world_from_lidar=pose['local_from_lidar'])

    def scan(self, stamp_ns, *, valid=True, state_override=None):
        stamp = stamp_ns / 1e9
        batch = dict(stamp_ns=stamp_ns, begin=stamp - .1, end=stamp, sensor_frame='rslidar', raw=self.raw)
        state = dict(stamp_ns=stamp_ns, stamp_s=stamp, frame_id='odom', child_frame_id='rslidar',
                     session_id='local', generation=0, source='fast_lio', health=0 if valid else 2)
        state.update(state_override or {})
        return self.filter(batch, self.cloud, self.pose if valid else None, state)

    def test_raw_xyzi_binds_to_the_current_pose_and_mask_selects_deskewed_rows(self):
        stamp_ns = 10_000_000_017
        np.testing.assert_array_equal(self.scan(stamp_ns), self.cloud[1:])
        frame, xyzi, bound_pose = self.client.track.call_args[0]
        np.testing.assert_array_equal(xyzi, self.raw)
        np.testing.assert_array_equal(bound_pose['local_from_lidar'], self.pose)
        self.assertEqual(bound_pose['stamp_ns'], stamp_ns)
        self.assertEqual(frame['fingerprint'], input_fingerprint(
            self.raw, frame['source_id'], frame['id'], stamp_ns / 1e9, 'rslidar'))
        cloud, pose, detector_row, mask_stamp_ns = self.mask.select.call_args[0]
        np.testing.assert_array_equal(cloud, self.cloud)
        np.testing.assert_array_equal(pose, self.pose)
        self.assertEqual(detector_row['stamp_ns'], stamp_ns)
        self.assertEqual(mask_stamp_ns, stamp_ns)
        self.assertEqual(detector_row['localization_binding']['session_id'], 'local')
        self.assertEqual(self.filter.summary()['counts']['removed_points'], 1)

    def test_missing_pose_and_scan_gap_break_worker_history(self):
        self.scan(10_000_000_000)
        first = self.client.track.call_args[0][2]['session_id']
        np.testing.assert_array_equal(self.scan(10_100_000_000, valid=False), self.cloud)
        self.assertEqual(self.client.track.call_count, 1)
        self.scan(10_200_000_000)
        after_invalid = self.client.track.call_args[0][2]['session_id']
        self.scan(10_300_000_000)
        self.assertEqual(self.client.track.call_args[0][2]['session_id'], after_invalid)
        self.scan(10_500_000_000)
        after_gap = self.client.track.call_args[0][2]['session_id']
        self.assertEqual(len({first, after_invalid, after_gap}), 3)
        self.assertEqual(self.filter.summary()['counts']['history_resets'], 2)

    def test_pose_binding_mismatch_and_worker_failure_surface(self):
        with self.assertRaisesRegex(ValueError, 'pose does not bind'):
            self.scan(10_000_000_000, state_override={'stamp_ns': 9_900_000_000})
        self.client.track.assert_not_called()
        self.client.track.side_effect = RuntimeError('worker failed')
        with self.assertRaisesRegex(RuntimeError, 'worker failed'):
            self.scan(10_100_000_000)
        self.mask.select.assert_not_called()

    def test_empty_detections_during_sweep_warmup_keep_valid_history(self):
        try:
            from perception.detection_tracking.inference.pipeline import Frame, PerceptionPipeline
        except ModuleNotFoundError as error:
            if error.name != 'scipy':
                raise
            self.skipTest('The tracker requires the detector worker environment with SciPy')
        sweeps = CausalSweeps(3)

        class Detector:
            reset_history = staticmethod(sweeps.reset)

            def predict(self, frame):
                _, self.last_input_context = sweeps.prepare(frame)
                return []

        pipeline = PerceptionPipeline(Detector(), dict(self.filter.tracking, association_backend='cpu'))

        def track(frame, points, pose):
            return pipeline.step(Frame(frame['id'], frame['source_id'], frame['stamp_ns'] / 1e9, points,
                sensor_frame=frame['sensor_frame'], clock_domain=frame['clock_domain'],
                world_frame=pose['frame_id'], world_from_lidar=pose['local_from_lidar'],
                pose_source='localization', pose_health='valid', pose_stamp_s=pose['stamp_ns'] / 1e9,
                pose_identity=(pose['source_id'], pose['session_id'], pose['generation'])))

        self.client.track.side_effect = track
        self.mask.select.return_value = (np.array([True, True]), dict(
            status='no_candidate', detections=0, eligible_tracks=0, supported_tracks=0, masked_tracks=0))
        for index in range(3):
            np.testing.assert_array_equal(self.scan(10_000_000_000 + index * 100_000_000), self.cloud)
            row = self.mask.select.call_args[0][2]
            self.assertEqual(row['health'], 'valid')
            self.assertIsNone(row['reason'])
            self.assertEqual(row['detections'], [])
            self.assertEqual(row['detection_input']['used_sweeps'], index + 1)
        self.assertEqual(self.filter.summary()['counts']['history_resets'], 0)
