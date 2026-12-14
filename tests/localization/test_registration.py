"""Localization, match queues and pedestrian masking during mapping."""

import contextlib
import io
import queue
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from perception.mapping_localization.__main__ import algorithm_command, arguments, wait_for_native_drain
from perception.mapping_localization.mapping_detector import MappingPeopleFilter
from perception.mapping_localization.mapping_person_mask import MappingPersonMask
from perception.mapping_localization.runtime import LocalizationSession
from perception.sensors.pointcloud import input_fingerprint


class NativeDrainTests(unittest.TestCase):

    def test_silent_busy_or_unpaired_cloud_stalls_instead_of_early_success(self):
        for busy, pending in [(True, 0), (False, 1)]:
            now = [0.0]

            def advance(seconds):
                now[0] += seconds

            stats = dict(processed=1, received_clouds=2, received_odometry=1,
                         busy=busy, pending_clouds=pending)
            with patch('perception.mapping_localization.__main__.time.monotonic', side_effect=lambda: now[0]), \
                 patch('perception.mapping_localization.__main__.time.sleep', side_effect=advance):
                with self.assertRaisesRegex(RuntimeError, 'stalled'):
                    wait_for_native_drain(lambda: stats, lambda: True, [0.0], timeout=3)


class TaskArgumentsTests(unittest.TestCase):

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.bag = self.root / 'synthetic.bag'
        self.bag.write_bytes(b'CLI_FIXTURE_NOT_A_RECORDING')
        self.map = self.root / 'prior_map'
        (self.map / 'keyframes').mkdir(parents=True)
        (self.map / 'COMPLETE').write_text('SYNTHETIC_MAP_NOT_LOADED')
        (self.map / 'keyframes/poses.txt').write_text('1 2 3 4 .1 .2 .3 0 1\n')

    def parse(self, mode, source='bag', extra=()):
        argv = ['--mode', mode, '--source', source, '--out', str(self.root / 'new_run')]
        if source == 'bag':
            argv += ['--bag', str(self.bag)]
        if mode == 'localization':
            argv += ['--localization-map', str(self.map)]
        with contextlib.redirect_stdout(io.StringIO()):
            return arguments(argv + list(extra))

    def rejected(self, mode, source='bag', extra=()):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            self.parse(mode, source, extra)
        self.assertEqual(error.exception.code, 2)
        self.assertFalse((self.root / 'new_run').exists())

    def test_odometry_rejects_prior_map_pose_or_incompatible_backend(self):
        for extra in (['--map', str(self.map)], ['--pose', '0', '0', '0', '0', '0', '0'],
                      ['--backend', 'roll_fast_lio'], ['--backend', 'pin_slam']):
            self.rejected('odometry', extra=extra)

    def test_live_rejects_replay_controls_and_input_recording(self):
        for extra in (['--bag', str(self.bag)], ['--rate', '.5'], ['--step-replay'], ['--start', '1']):
            self.rejected('mapping', 'live', extra)

    def test_rejects_missing_map_and_protects_existing_map_from_mapping(self):
        self.rejected('localization', extra=['--map', str(self.root / 'missing')])
        self.rejected('mapping', extra=['--map', str(self.map)])
        self.assertEqual((self.map / 'keyframes/poses.txt').read_text(), '1 2 3 4 .1 .2 .3 0 1\n')

    def test_manual_initialization_gates_both_sources_without_inventing_a_pose(self):
        for source in ('bag', 'live'):
            for extra in (['--rviz'], ['--initialization', 'rviz']):
                args = self.parse('localization', source, extra)
                self.assertIsNone(args.pose)
                self.assertEqual(args.initialization, 'rviz')
                self.assertTrue(args.rviz)
                command = algorithm_command(args, self.root / 'new_run', self.map, source == 'bag')
                self.assertIn('start_frontend:=false', command)
                self.assertIn('wait_for_initial_pose:=true', command)
            for extra in (['--rviz', '--initialization', 'map-start'],
                          ['--rviz', '--pose', '0', '0', '.5', '1', '2', '3']):
                args = self.parse('localization', source, extra)
                self.assertIsNotNone(args.pose)
                self.assertNotEqual(args.initialization, 'rviz')
                command = algorithm_command(args, self.root / 'new_run', self.map, source == 'bag')
                self.assertIn('start_frontend:=true', command)
                self.assertIn('wait_for_initial_pose:=false', command)

    def test_rejects_conflicting_or_inapplicable_initialization_before_launch(self):
        self.rejected('mapping', extra=['--initialization', 'rviz'])
        self.rejected('odometry', extra=['--initialization', 'map-start'])
        self.rejected('localization', extra=['--initialization', 'rviz', '--pose', '0', '0', '0', '0', '0', '0'])
        self.rejected('localization', extra=['--backend', 'pin_slam', '--backend-python', '/usr/bin/python3',
                                              '--initialization', 'rviz'])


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

    def scan(self, stamp_ns, *, valid=True):
        stamp = stamp_ns / 1e9
        batch = dict(stamp_ns=stamp_ns, begin=stamp - .1, end=stamp, sensor_frame='rslidar', raw=self.raw)
        state = dict(stamp_ns=stamp_ns, stamp_s=stamp, frame_id='odom', child_frame_id='rslidar',
                     session_id='local', generation=0, source='fast_lio', health=0 if valid else 2)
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


def scan():
    x, y = np.meshgrid(np.linspace(1.3, 2.7, 15), np.linspace(-.7, .7, 15))
    floor = np.c_[x.ravel(), y.ravel(), np.full(x.size, -1.)]
    body = np.array([[1.90, -.06, -.65], [1.88, -.02, -.50], [1.90, .02, -.30],
                     [1.91, .06, -.05], [1.91, .04, .25]])
    near_floor = [[1.90, .03, -.85]]
    wall = np.array([[2.15, y, z] for y in np.linspace(-.65, .65, 27) for z in (-.6, -.3, .1, .5)])
    xyz = np.concatenate((body, floor, near_floor, wall))
    return np.c_[xyz, np.zeros((len(xyz), 2))], len(body)


def observation(stamp_ns, pose, *, predicted=False, score=.95, generation=1):
    stamp = stamp_ns / 1e9
    box = [2.0, 0., -.10, .68, .68, 1.8, 0., score]
    return dict(stamp_s=stamp, stamp_ns=stamp_ns, pose_stamp_s=stamp, world_from_lidar=pose.tolist(),
                health='valid', pose_health='valid', session_id='worker', sequence_id='bag',
                generation=generation, frame_id='odom', detections=[box], tracks=[
                    dict(track_id='person', lifecycle_generation=generation, confirmed=True,
                         state='predicted' if predicted else 'observed',
                         support='low_score_support' if predicted else 'high_score_detection',
                         last_observed_stamp_s=stamp, detection_index=None if predicted else 0,
                         box=[0., 0., 0., .68, .68, 1.8, 0., score])])


class MappingPersonMaskTests(unittest.TestCase):
    def setUp(self):
        self.mask = MappingPersonMask()
        self.cloud, self.body_count = scan()
        self.pose = np.eye(4)

    def select(self, frame, **kwargs):
        stamp = 1_700_000_000_000_000_000 + frame * 100_000_000
        return self.mask.select(self.cloud, self.pose, observation(stamp, self.pose, **kwargs), stamp)

    def test_masks_raw_detection_core_after_three_frames_and_preserves_floor_and_wall(self):
        for frame in (0, 1):
            keep, stats = self.select(frame)
            self.assertTrue(keep.all())
            self.assertEqual(stats['status'], 'warming_up')
        keep, stats = self.select(2)
        np.testing.assert_array_equal(np.flatnonzero(~keep), np.arange(self.body_count))
        self.assertEqual(stats['status'], 'applied')
        self.assertEqual(stats['removed_points'], self.body_count)

    def test_prediction_low_score_gap_and_generation_cannot_resume_masking(self):
        for frame in range(3):
            self.select(frame)
        for frame, kwargs in ((3, dict(predicted=True)), (4, {}), (5, dict(score=.40)), (6, {}),
                              (7, {}), (9, {}), (10, {}), (11, dict(generation=2)),
                              (12, dict(generation=2))):
            with self.subTest(frame=frame):
                keep, _ = self.select(frame, **kwargs)
                self.assertTrue(keep.all())
        self.assertEqual(self.select(13, generation=2)[1]['status'], 'applied')

    def test_preserves_wall_crossing_core_when_ground_is_supported(self):
        self.cloud = self.cloud[self.body_count:]
        for frame in range(3):
            keep, stats = self.select(frame)
            self.assertTrue(keep.all())
            self.assertEqual(stats['status'], 'no_supported_track')

    def test_keeps_scan_on_timestamp_pose_or_ground_mismatch(self):
        stamp = 1_700_000_000_000_000_000
        row = observation(stamp, self.pose)
        shifted = self.pose.copy()
        shifted[0, 3] = .5
        self.assertEqual(self.mask.select(self.cloud, shifted, row, stamp)[1]['status'], 'invalid_observation')
        self.assertEqual(self.mask.select(self.cloud, self.pose, row, stamp + 1)[1]['status'], 'invalid_observation')
        self.cloud = self.cloud[:self.body_count]
        keep, stats = self.select(0)
        self.assertTrue(keep.all())
        self.assertEqual(stats['status'], 'no_ground')


class MatchQueueTests(unittest.TestCase):
    @staticmethod
    def job(stamp):
        return ('scan',None,None,None,dict(stamp_s=stamp))

    def test_live_localization_replaces_oldest_unprocessed_scan(self):
        session=object.__new__(LocalizationSession)
        session.latest_matching=True;session.jobs=queue.Queue(2);session.metrics=None
        for stamp in (1.,2.,3.):session.submit_match(self.job(stamp))
        self.assertEqual([session.jobs.get_nowait()[4]['stamp_s'] for _ in range(2)],[2.,3.])
