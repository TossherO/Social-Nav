"""CPU regressions for causal perception/ROS transport; no models, API or robot motion."""

import json
import struct
import tempfile
import threading
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from perception.detection_tracking.inference.config import DEFAULT
from perception.detection_tracking.inference.dataset import WheelchairSource
from perception.detection_tracking.inference.detector import (
    CausalSweeps, SimpleDet3dDetector, prepare_single_frame, validate_output_filter,
)
from perception.detection_tracking.inference.geometry import (
    corners_xyz, transform_boxes, validate_boxes, validate_transform,
)
from perception.detection_tracking.inference.pipeline import Frame, PerceptionPipeline, to_snapshot
from perception.detection_tracking.inference.ros_inputs import LocalizedPose, PoseBuffer, decode_pointcloud
from perception.detection_tracking.inference.tracker import SimpleTrack


CONFIG = json.loads(DEFAULT.read_text())


def box(x=3, y=0, score=.9):
    return np.array([x, y, 0, .6, .5, 1.7, 0, score], dtype=float)


class Detector:
    def __init__(self, boxes=None):
        self.boxes = np.array([box()]) if boxes is None else boxes

    def predict(self, _):
        return self.boxes.copy()


class DetectorExportTests(unittest.TestCase):
    def test_final_box_limits_use_score_and_lidar_dz_in_both_exports(self):
        import torch

        detector = SimpleDet3dDetector.__new__(SimpleDet3dDetector)
        detector.torch, detector.metrics = torch, None
        detector._trace_nvtx = False
        detector.output_filter = validate_output_filter(CONFIG['detector']['output_filter'])
        detector.precision = 'fp32'
        detector.sweeps = CausalSweeps(1)

        def prepare_frame(observed):
            points, detector.last_input_context = detector.sweeps.prepare(observed)
            return points

        detector.prepare_frame = prepare_frame
        detector.dataset = NS(prepare_data=lambda entry: entry, collate_batch=lambda entries: entries)
        detector.load_data_to_gpu = lambda batch: None
        detector.autocast = lambda precision: nullcontext()
        heights = torch.tensor([1.3, 1.29, 1.8, 1.6])
        scores = torch.tensor([0.3, 0.9, 0.299, 0.8])
        raw_boxes = torch.tensor(np.stack([box(x=idx + 3)[:7] for idx in range(4)]), dtype=torch.float32)
        raw_boxes[:, 2] = 2.0
        raw_boxes[:, 5] = heights
        detector.model = lambda batch: ([{'pred_boxes': raw_boxes, 'pred_scores': scores,
                                         'pred_labels': torch.ones(4, dtype=torch.int64)}], {})

        expected = torch.cat((raw_boxes, scores[:, None]), dim=1)[[0, 3]]
        torch.testing.assert_close(detector.predict_device(frame()), expected)
        detector.reset_history()
        np.testing.assert_array_equal(detector.predict(frame()), expected.numpy())
        pipeline = PerceptionPipeline(detector, CONFIG['tracking'])
        np.testing.assert_array_equal(pipeline.step(frame())['detections'], expected.numpy())
        detector.output_filter = validate_output_filter({'min_score': 1.0, 'min_box_height_m': 1.3})
        detector.reset_history()
        self.assertEqual(detector.predict(frame()).shape, (0, 8))

        legacy_settings = {key: CONFIG['detector'][key] for key in ('config', 'checkpoint', 'extension_root', 'precision')}
        detector.output_filter = validate_output_filter(legacy_settings.get('output_filter'))
        detector.reset_history()
        np.testing.assert_array_equal(detector.predict(frame()), torch.cat((raw_boxes, scores[:, None]), dim=1).numpy())

    def test_invalid_output_filter_fails_before_model_initialization(self):
        for value in ({}, {'min_score': 1.1, 'min_box_height_m': 1.3},
                      {'min_score': 0.3, 'min_box_height_m': float('inf')}):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'output_filter'):
                SimpleDet3dDetector({'output_filter': value})

    def test_class_guard_and_empty_boxes_survive_combined_host_export(self):
        import torch
        detector=SimpleDet3dDetector.__new__(SimpleDet3dDetector)
        detector.torch=torch;detector.metrics=None
        detector._trace_nvtx=False
        boxes=torch.tensor(np.array([box()]),dtype=torch.float32)
        detector._predict_device_with_labels=lambda _: (boxes,torch.tensor([1]))
        np.testing.assert_allclose(detector.predict(None),boxes.numpy())
        detector._predict_device_with_labels=lambda _: (boxes,torch.tensor([2]))
        with self.assertRaisesRegex(RuntimeError,'class ID'):detector.predict(None)
        with self.assertRaisesRegex(RuntimeError,'class ID'):detector.predict_device(None)
        detector._predict_device_with_labels=lambda _: (torch.empty((0,8)),torch.empty((0,),dtype=torch.int64))
        self.assertEqual(detector.predict(None).shape,(0,8))


def frame(stamp=1, pose=None, source='dataset_pose', sequence='fixture'):
    return Frame(str(stamp), sequence, stamp, np.array([[3, 0, 0, 255]], dtype=np.float32),
                 world_from_lidar=np.eye(4) if pose is None else pose,
                 pose_health='valid', pose_source=source)


class GeometryTests(unittest.TestCase):

    def test_rotation_and_translation_are_correct(self):
        pose = np.eye(4)
        pose[:3,:3] = Rotation.from_euler('z', np.pi/2).as_matrix()
        pose[:3,3] = [1,2,3]
        result = transform_boxes([box()], pose)[0]
        np.testing.assert_allclose(result[:3], [1,5,3], atol=1e-8)
        np.testing.assert_allclose(result[3:6], box()[3:6], atol=1e-8)
        self.assertAlmostEqual(result[6], np.pi/2)

    def test_batched_envelopes_match_individual_corner_construction(self):
        random = np.random.default_rng(3)
        boxes = np.c_[random.normal(size=(19, 3)), random.uniform(.1, 3, (19, 3)),
                      random.uniform(-np.pi, np.pi, 19), np.ones(19)]
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_euler('xyz', [.4, -.2, 1.1]).as_matrix()
        transform[:3, 3] = [10., -20., .5]
        actual = transform_boxes(boxes, transform)
        for source, target in zip(boxes, actual):
            points = corners_xyz(source) @ transform[:3, :3].T+transform[:3, 3]
            direction = transform[:3, :3] @ [np.cos(source[6]), np.sin(source[6]), 0.]
            yaw = np.arctan2(direction[1], direction[0])
            basis = Rotation.from_euler('z', yaw).as_matrix()
            low, high = (points @ basis).min(0), (points @ basis).max(0)
            np.testing.assert_allclose(target[:7], np.r_[((low+high)/2) @ basis.T, high-low, yaw], atol=1e-12)
        self.assertEqual(transform_boxes(np.empty((0, 8)), transform).shape, (0, 8))

    def test_invalid_transform_and_boxes_fail_closed(self):
        bad = np.eye(4); bad[0,0] = 2
        with self.assertRaises(ValueError): validate_transform(bad)
        for value in (np.ones((2,7)), [np.r_[box()[:3], [-1,.5,1], [0,.9]]], [box(score=2)]):
            with self.assertRaises(ValueError): validate_boxes(value)

    def test_single_frame_features_match_training_convention(self):
        points = np.array([[.5,.5,0,255],[3,0,1,255],[4,0,1,127.5],[np.nan,0,0,1]], dtype=np.float32)
        result = prepare_single_frame(points)
        np.testing.assert_allclose(result, [[3,0,1,1,0],[4,0,1,.5,0]])
        self.assertTrue(np.isnan(points[-1,0]))
        with self.assertRaises(ValueError): prepare_single_frame(np.empty((0,4)))
        with self.assertRaises(ValueError): prepare_single_frame(np.zeros((1,5)))


class SweepTests(unittest.TestCase):

    def test_history_uses_relative_pose_and_training_feature_convention(self):
        sweeps = CausalSweeps(3)
        past = frame()
        past.points = np.array([[3., 1., 0., 255.], [1.2, 0., 0., 127.5], [.5, .5, 0., 255.]], dtype=np.float32)
        sweeps.prepare(past)
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler('z', np.pi/2).as_matrix()
        pose[0, 3] = 1
        current = frame(1.1, pose)
        points, context = sweeps.prepare(current)
        # Remove ego points in their source scan, before transforming history.
        np.testing.assert_allclose(points[1:], [[1., -2., 0., 1., .1], [0., -.2, 0., .5, .1]], atol=1e-6)
        self.assertEqual(context['used_sweeps'], 2)
        np.testing.assert_array_equal(past.points[-1], [.5, .5, 0., 255.])

    def test_nearest_past_scans_expire_and_never_cross_lifecycles(self):
        sweeps = CausalSweeps(3)
        for stamp in (1., 1.1, 1.2, 1.3):
            _, context = sweeps.prepare(frame(stamp))
        self.assertEqual([h['stamp_s'] for h in context['history']], [1.1, 1.2])
        self.assertEqual(context['status'], 'ready')
        _, context = sweeps.prepare(frame(1.8))
        self.assertEqual(context['used_sweeps'], 1)
        changed = frame(1.9)
        changed.pose_identity = ('new_session', 1)
        _, context = sweeps.prepare(changed)
        self.assertEqual(context['history'], [])
        _, context = sweeps.prepare(frame(2., sequence='another_bag'))
        self.assertEqual(context['history'], [])

    def test_missing_stale_and_future_poses_cannot_merge_history(self):
        sweeps = CausalSweeps(3)
        sweeps.prepare(frame())
        bad = frame(1.1)
        bad.world_from_lidar = None
        self.assertEqual(sweeps.prepare(bad)[1]['status'], 'unavailable')
        self.assertEqual(sweeps.prepare(frame(1.2))[1]['used_sweeps'], 1)
        stale = frame(1.3)
        stale.pose_stamp_s = 1.1
        self.assertEqual(sweeps.prepare(stale)[1]['status'], 'unavailable')
        future = frame(1.4)
        future.pose_stamp_s = 1.5
        with self.assertRaises(ValueError):
            sweeps.prepare(future)

    def test_pipeline_jump_and_failure_clear_detector_history(self):
        class HistoryDetector(Detector):
            def __init__(self):
                super().__init__()
                self.sweeps = CausalSweeps(3)
            def predict(self, observed):
                _, self.last_input_context = self.sweeps.prepare(observed)
                return self.boxes.copy()
            def reset_history(self):
                self.sweeps.reset()
        detector = HistoryDetector()
        pipeline = PerceptionPipeline(detector, CONFIG['tracking'])
        pipeline.step(frame())
        self.assertEqual(pipeline.step(frame(1.1))['detection_input']['used_sweeps'], 2)
        pose = np.eye(4)
        pose[0, 3] = 10
        jumped = pipeline.step(frame(1.2, pose))
        self.assertEqual(jumped['detection_input']['status'], 'unavailable')
        self.assertEqual(pipeline.step(frame(1.3, pose))['detection_input']['used_sweeps'], 1)
        pipeline.failure(frame(1.4), 'failed input')
        self.assertEqual(len(detector.sweeps.history), 0)
        before = pipeline.step(frame(1.5, pose))
        restarted = frame(1.6, pose)
        restarted.pose_identity = ('restarted_localization', 0)
        after = pipeline.step(restarted)
        self.assertEqual(after['detection_input']['used_sweeps'], 1)
        self.assertGreater(after['generation'], before['generation'])
        self.assertNotEqual(after['tracks'][0]['track_id'], before['tracks'][0]['track_id'])


class TrackerTests(unittest.TestCase):
    def tracker(self): return SimpleTrack(CONFIG['tracking'])

    def test_identity_confirmation_velocity_and_empty_prediction(self):
        tracker = SimpleTrack(dict(CONFIG['tracking'], min_hits=2))
        a = tracker.step([box()], 1)[0]
        b = tracker.step([box(3.1)], 1.1)[0]
        c = tracker.step([box(3.2)], 1.2)[0]
        self.assertEqual(a['track_id'], c['track_id'])
        self.assertFalse(a['confirmed']); self.assertTrue(b['confirmed'])
        self.assertIsNone(b['velocity_xyz_mps']); self.assertIsNotNone(c['velocity_xyz_mps'])
        self.assertGreater(c['velocity_xyz_mps'][0], 0)
        prediction = tracker.step([], 1.3)[0]
        self.assertEqual(prediction['state'], 'predicted')
        self.assertEqual(prediction['last_observed_stamp_s'], 1.2)
        self.assertEqual(len(prediction['covariance']), 100)
        self.assertGreater(np.trace(np.array(prediction['covariance']).reshape(10,10)),
                           np.trace(np.array(c['covariance']).reshape(10,10)))

    def test_low_score_support_is_not_a_fake_observation(self):
        tracker = self.tracker()
        self.assertEqual(tracker.step([box(score=.2)], 1), [])
        tracker.step([box()], 1.1)
        supported = tracker.step([box(score=.2)], 1.2)[0]
        self.assertEqual(supported['support'], 'low_score_support')
        self.assertEqual(supported['state'], 'predicted')
        self.assertEqual(supported['last_observed_stamp_s'], 1.1)
        self.assertEqual(supported['last_supported_stamp_s'], 1.2)

    def test_expired_tracks_cannot_be_resurrected_across_a_gap(self):
        tracker = self.tracker()
        old = tracker.step([box()], 1)[0]
        new = tracker.step([box()], 3.)[0]
        self.assertNotEqual(old['track_id'], new['track_id'])

    def test_short_occlusion_keeps_identity_without_fabricating_observations(self):
        tracker=self.tracker();old=tracker.step([box()],1.)[0]
        for stamp in np.arange(1.1,2.3,.1):
            predicted=tracker.step([],float(stamp))[0]
            self.assertEqual(predicted['track_id'],old['track_id'])
            self.assertEqual(predicted['state'],'predicted')
            self.assertEqual(predicted['last_observed_stamp_s'],1.)
        observed=tracker.step([box(3.1)],2.3)[0]
        self.assertEqual(observed['track_id'],old['track_id'])
        self.assertEqual(observed['state'],'observed')
        self.assertEqual(observed['last_observed_stamp_s'],2.3)

    def test_duplicate_and_reverse_time_are_rejected(self):
        tracker = self.tracker(); tracker.step([box()], 1)
        for stamp in (1,.9,float('nan')):
            with self.assertRaises(ValueError): tracker.step([], stamp)

    def test_distance_gate_prevents_far_person_assignment(self):
        tracker = self.tracker(); old = tracker.step([box()], 1)[0]
        result = tracker.step([box(9)], 1.1)
        self.assertEqual(len(result), 2)
        self.assertNotEqual(result[1]['track_id'], old['track_id'])


class PipelineTests(unittest.TestCase):
    def pipeline(self, detector=None): return PerceptionPipeline(detector or Detector(), CONFIG['tracking'], 'test')

    def test_raw_odometry_never_becomes_reliable_localization(self):
        pipeline = self.pipeline()
        result = pipeline.step(frame(source='raw_odometry'))
        self.assertEqual(result['health'], 'degraded')
        self.assertEqual(result['tracks'], [])
        self.assertEqual(len(result['detections']), 1)
        self.assertIsNone(result['world_from_lidar'])

    def test_pose_loss_and_recovery_invalidate_identity_lifecycle(self):
        pipeline = self.pipeline()
        before = pipeline.step(frame())
        missing = frame(1.1); missing.world_from_lidar = None
        self.assertEqual(pipeline.step(missing)['tracks'], [])
        after = pipeline.step(frame(1.2))
        self.assertNotEqual(before['tracks'][0]['track_id'], after['tracks'][0]['track_id'])
        self.assertGreater(after['generation'], before['generation'])

    def test_ego_translation_does_not_create_person_velocity(self):
        detector = Detector(); pipeline = self.pipeline(detector)
        for index in range(4):
            pose = np.eye(4); pose[0,3] = index*.1
            detector.boxes = np.array([box(3-index*.1)])
            result = pipeline.step(frame(1+index*.1, pose))
        np.testing.assert_allclose(result['tracks'][0]['velocity_xyz_mps'], [0,0,0], atol=1e-9)

    def test_sequence_reset_changes_lifecycle_and_duplicate_time_fails(self):
        pipeline = self.pipeline()
        a = pipeline.step(frame())
        b = pipeline.step(frame(.1, sequence='other'))
        self.assertGreater(b['generation'], a['generation'])
        with self.assertRaises(ValueError): pipeline.step(frame(.1, sequence='other'))

    def test_shared_snapshot_preserves_validity_and_covariance_order(self):
        result = self.pipeline().step(frame())
        snapshot = to_snapshot(result)
        self.assertEqual(snapshot.health, 'valid')
        self.assertEqual(snapshot.header.frame_id, 'dataset_world')
        self.assertEqual(snapshot.tracks[0].confirmed, result['tracks'][0]['confirmed'])
        self.assertEqual(snapshot.tracks[0].covariance_order[-3:], ('vx','vy','vz'))
        self.assertEqual(snapshot.header.timestamp_source, 'sensor')

    def test_localization_time_is_not_rewritten_as_cloud_time(self):
        observation = frame(); observation.pose_stamp_s = .98
        snapshot = to_snapshot(self.pipeline().step(observation))
        self.assertEqual(snapshot.header.stamp_s, 1)
        self.assertEqual(snapshot.ego_pose.header.stamp_s, .98)
        observation.pose_stamp_s = 1.01
        with self.assertRaises(ValueError): self.pipeline().step(observation)

    def test_failure_is_invalid_not_a_successful_empty_scene(self):
        pipeline = self.pipeline()
        result = pipeline.failure(frame(), 'bad input')
        self.assertEqual(result['health'], 'invalid')
        self.assertEqual(to_snapshot(result).health, 'invalid')

    def test_localization_jump_invalidates_tracks_instead_of_creating_velocity(self):
        pipeline = self.pipeline()
        old = pipeline.step(frame())
        pose = np.eye(4); pose[0,3] = 10
        jump = pipeline.step(frame(1.1, pose))
        self.assertEqual(jump['reason'], 'localization_discontinuity')
        self.assertEqual(jump['tracks'], [])
        recovered = pipeline.step(frame(1.2, pose))
        self.assertNotEqual(old['tracks'][0]['track_id'], recovered['tracks'][0]['track_id'])


class DatasetTests(unittest.TestCase):
    def test_dataset_pose_is_used_but_missing_pose_never_defaults_to_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            scene = Path(folder)/'indoor1/test'
            (scene/'points').mkdir(parents=True); (scene/'poses').mkdir()
            for index in (1,3):
                np.array([[3,0,0,255]], dtype='<f4').tofile(scene/'points'/f'{index:04d}.bin')
            (scene/'poses/0001.txt').write_text('pose0001: 1 2 3 0 0 0 1\n')
            rows = list(WheelchairSource(folder, 'indoor1/test'))
            np.testing.assert_allclose(rows[0].world_from_lidar[:3,3], [1,2,3])
            self.assertIsNone(rows[1].world_from_lidar)
            self.assertAlmostEqual(rows[1].stamp_s-rows[0].stamp_s, .2)
            self.assertEqual(rows[0].timestamp_source, 'nominal_frame_index')
            with self.assertRaises(ValueError): WheelchairSource(folder, '../outside')


class RosTransportTests(unittest.TestCase):

    def cloud(self, bigendian=False):
        fields = [NS(name=n, offset=o, datatype=7, count=1) for n,o in [('intensity',0),('z',4),('x',8),('y',12)]]
        endian = '>' if bigendian else '<'
        # Two padded rows; do not treat row padding as a point.
        data = b''.join(struct.pack(endian+'4f', 255,3,1,2)+b'PAD!' for _ in range(2))
        return NS(fields=fields, width=1, height=2, point_step=16, row_step=20,
                  is_bigendian=bigendian, data=data)

    def test_pointcloud_field_order_padding_and_endianness(self):
        for endian in (False,True):
            np.testing.assert_allclose(decode_pointcloud(self.cloud(endian)), [[1,2,3,255],[1,2,3,255]])

    def test_failed_localization_does_not_fall_back_to_an_older_valid_pose(self):
        poses = PoseBuffer()
        poses.add(LocalizedPose(1, 'odom', 'lidar', np.eye(4)))
        poses.add(LocalizedPose(1.01, 'odom', 'lidar', None, health='invalid'))
        record, matrix, age = poses.resolve_record(1.02, .1, 'odom', 'lidar', 'lidar')
        self.assertEqual(record.health, 'invalid')
        self.assertIsNone(matrix)
        self.assertAlmostEqual(age, .01)

    def test_localization_restart_and_generation_retire_old_poses(self):
        poses = PoseBuffer()
        poses.add(LocalizedPose(1, 'odom', 'lidar', np.eye(4), session_id='a'))
        poses.add(LocalizedPose(2, 'odom', 'lidar', np.eye(4), session_id='a', generation=1))
        poses.add(LocalizedPose(3, 'odom', 'lidar', np.eye(4), session_id='a', generation=0))
        self.assertIsNone(poses.resolve(1, .1, 'odom', 'lidar', 'lidar')[0])
        self.assertIsNone(poses.resolve(3, .1, 'odom', 'lidar', 'lidar')[0])
        poses.add(LocalizedPose(4, 'odom', 'lidar', np.eye(4), session_id='b'))
        poses.add(LocalizedPose(5, 'odom', 'lidar', np.eye(4), session_id='a', generation=2))
        self.assertIsNone(poses.resolve(5, .1, 'odom', 'lidar', 'lidar')[0])

    def test_rgb_arriving_during_lidar_inference_is_bound_without_future_images(self):
        from perception.detection_tracking.ros.node import PeopleNode
        node = PeopleNode.__new__(PeopleNode)
        node.cfg, node.config = dict(CONFIG['ros'], localization_topic=''), CONFIG
        node.rgb, node.rgb_lock = [], threading.Lock()
        node.poses, node.sequence_generation, node.localization_identity = PoseBuffer(), 0, None
        node.clock_domain = 'ros_time'
        old, eligible, future = NS(name='old'), NS(name='late_but_past'), NS(name='future')
        node.rgb.append((.8, old))
        class DuringInference:
            def predict(self, input_frame):
                self_input = input_frame.rgb_stamp_s
                if self_input is not None:
                    raise AssertionError('LiDAR prediction must not depend on RGB')
                node.rgb.extend([(.95, eligible), (1.01, future)])
                return np.array([box()])
        node.pipeline = PerceptionPipeline(DuringInference(), CONFIG['tracking'])
        calls = iter((False, True))
        node.rospy = NS(is_shutdown=lambda: next(calls), Time=NS(now=lambda:NS(to_sec=lambda:1.05)),
                        logerr_throttle=lambda *args:None)
        node.pending = NS(take=lambda:NS(header=NS(stamp=NS(to_sec=lambda:1.0),frame_id='rslidar')))
        published=[]
        node.publish=lambda result, age, image: published.append((result,image))
        with patch('perception.detection_tracking.ros.node.decode_pointcloud',
                   return_value=np.array([[3,0,0,255]],dtype=np.float32)):
            node.run()
        self.assertEqual(len(published),1)
        result,image=published[0]
        self.assertEqual(result['rgb_stamp_s'],.95)
        self.assertIs(image,eligible)
        self.assertEqual(result['stamp_s'],1)
