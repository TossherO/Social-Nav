"""Track association, replay and CUDA comparisons."""

import copy
import json
import unittest

import numpy as np

from perception.detection_tracking.inference.association import Association
from perception.detection_tracking.inference.association_cuda import CudaOverlap
from perception.detection_tracking.inference.config import DEFAULT
from perception.detection_tracking.inference.retrack import retrack_rows
from perception.detection_tracking.inference.tracker import SimpleTrack


CONFIG = json.loads(DEFAULT.read_text())['tracking']


def box(x=0, y=0, size=.6, z=0, height=1.7, score=.9):
    return np.array([x, y, z, size, size, height, 0, score])


def record(stamp, generation=0, health='valid'):
    return dict(observation_id=str(stamp), sequence_id='bag', session_id='original', generation=generation,
        stamp_s=stamp, clock_domain='ros_sim_time', timestamp_source='sensor', frame_id='odom',
        detection_frame_id='lidar', health=health, reason=None, pose_source='localization',
        pose_health='valid' if health == 'valid' else 'invalid', pose_stamp_s=stamp,
        world_from_lidar=np.eye(4).tolist() if health == 'valid' else None,
        input_fingerprint='a'*64, detections=[box().tolist()], detection_input={'used_sweeps': 3},
        localization_binding=dict(session_id='lio', generation=generation, frame_id='odom'))


class AssociationTests(unittest.TestCase):
    def test_xy_motion_wins_over_spurious_size_agreement(self):
        candidates = [box(.05, size=.2), box(.25, size=1.2)]
        chosen = {}
        for metric in ('giou', 'diou', 'xy_diou'):
            tracker = SimpleTrack(dict(CONFIG, association=metric, association_backend='cpu'))
            tracker.step([box()], 1.)
            chosen[metric] = tracker.step(candidates, 1.1)[0]['detection_index']
        self.assertEqual(chosen['xy_diou'], 0)
        self.assertEqual(chosen['giou'], 1)

    def test_xy_cost_ignores_vertical_box_jitter_and_gates_motion(self):
        settings = dict(CONFIG, association='xy_diou', association_backend='cpu')
        engine = Association(settings)
        predicted = np.array([box()]);covariance = np.array([np.eye(10)*.02])
        first = engine.costs(np.array([box(.1)]), predicted, covariance)
        second = engine.costs(np.array([box(.1, z=3, height=.2)]), predicted, covariance)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(engine.costs(np.array([box(1.)]), predicted, covariance)[0, 0], 1e6)
        self.assertEqual(engine.costs(np.array([box(5.)]), predicted, covariance)[0, 0], 1e6)

    def test_matching_can_leave_invalid_pairs_unmatched(self):
        settings = dict(CONFIG, association='xy_diou', association_backend='cpu')
        tracker = SimpleTrack(settings)
        tracker.step([box(), box(3)], 1.)
        result = tracker.step([box(.05), box(30)], 1.1)
        self.assertEqual(result[0]['detection_index'], 0)
        self.assertIsNone(result[1]['detection_index'])
        self.assertEqual(result[2]['detection_index'], 1)

    def test_low_support_keeps_prediction_and_uncertainty(self):
        tracker = SimpleTrack(dict(CONFIG, association='xy_diou', association_backend='cpu'))
        first = tracker.step([box()], 1.)[0]
        second = tracker.step([box(.02, score=.2)], 1.1)[0]
        self.assertEqual(second['state'], 'predicted')
        self.assertIsNone(second['detection_index'])
        self.assertEqual(second['last_observed_stamp_s'], first['last_observed_stamp_s'])
        self.assertGreater(np.trace(np.array(second['covariance']).reshape(10, 10)),
                           np.trace(np.array(first['covariance']).reshape(10, 10)))


class ReplayTests(unittest.TestCase):

    def test_replay_preserves_input_and_isolates_source_lifecycles(self):
        rows = [record(1.), record(1.1), record(1.2, generation=1)]
        frozen = copy.deepcopy(rows)
        result = list(retrack_rows(rows, CONFIG, session_id='replay'))
        self.assertEqual(rows, frozen)
        for source, target in zip(rows, result):
            for name in ('detections', 'input_fingerprint', 'detection_input', 'world_from_lidar', 'localization_binding'):
                self.assertEqual(source[name], target[name])
            self.assertEqual(target['detection_source'], 'recorded_detections')
        self.assertEqual(result[0]['tracks'][0]['track_id'], result[1]['tracks'][0]['track_id'])
        self.assertNotEqual(result[1]['tracks'][0]['track_id'], result[2]['tracks'][0]['track_id'])
        self.assertTrue(result[0]['tracks'][0]['track_id'].startswith('replay:'))

    def test_invalid_pose_and_failed_observations_never_reuse_tracks(self):
        rows = [record(1.), record(1.1, health='degraded'), record(1.2), record(1.3, health='invalid'), record(1.4)]
        result = list(retrack_rows(rows, CONFIG))
        self.assertEqual(result[1]['tracks'], [])
        self.assertEqual(result[3]['health'], 'invalid')
        self.assertEqual(result[3]['tracks'], [])
        self.assertEqual(len({result[i]['tracks'][0]['track_id'] for i in (0, 2, 4)}), 3)

    def test_future_or_mismatched_pose_and_bad_fingerprint_are_rejected(self):
        for field, value in [('pose_stamp_s', 2.), ('input_fingerprint', 'unbound'),
                             ('localization_binding', dict(frame_id='other'))]:
            row = record(1.);row[field] = value
            with self.assertRaises(ValueError):
                list(retrack_rows([row], CONFIG))
        with self.assertRaises(ValueError):
            list(retrack_rows([record(1.), record(1.)], CONFIG))


class CudaAssociationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        if not torch.cuda.is_available():
            raise unittest.SkipTest('Explicit CUDA tests need a visible GPU')

    def test_rotated_matrices_and_touching_boxes_match_cpu(self):
        random = np.random.default_rng(13)
        a = np.c_[random.uniform(-.6, .6, (32, 3)), random.uniform(.15, 2, (32, 3)),
                  random.uniform(-np.pi, np.pi, 32), np.ones(32)]
        b = a.copy();b[:, :3] += random.normal(0, .2, (32, 3))
        a[:3] = [0, 0, 0, .6, .5, 1.7, 0, 1]
        b[0] = a[0];b[1] = a[0];b[1, 0] = .605;b[2] = a[0];b[2, 0] = .595
        covariance = np.repeat(np.eye(10)[None], len(b), axis=0)
        for metric in ('iou', 'giou', 'diou', 'xy_diou'):
            cpu = Association(dict(CONFIG, association=metric, association_backend='cpu'))
            gpu = Association(dict(CONFIG, association=metric, association_backend='cuda'))
            expected, actual = cpu.costs(a, b, covariance), gpu.costs(a, b, covariance)
            np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)

    def test_track_ids_and_low_score_support_match_cpu(self):
        for metric in ('giou', 'diou', 'xy_diou'):
            trackers = [SimpleTrack(dict(CONFIG, association=metric, association_backend=backend)) for backend in ('cpu', 'cuda')]
            for i in range(12):
                boxes = np.array([[.08*i, 0, 0, .3 if i%2 else .9, .6, 1.7, .1*i, .2 if i in (4, 5) else .9],
                                  [2-.04*i, 1, 0, .6, .5, 1.7, 0, .9]])
                rows = [tracker.step(boxes, 1+i*.1) for tracker in trackers]
                self.assertEqual(rows[0], rows[1])

    def test_sparse_pairs_reuse_buffers_and_preserve_returned_results(self):
        import torch
        random = np.random.default_rng(37)
        gpu = CudaOverlap('cuda:0')
        for count in (2, 20, 3):
            boxes = np.c_[random.normal(size=(count, 3)), random.uniform(.1, 2, (count, 3)),
                          random.uniform(-np.pi, np.pi, count), np.ones(count)]
            mask = random.uniform(size=(count, count)) < .2
            settings = dict(CONFIG, association='giou', association_backend='cpu', center_gate_m=100)
            expected = 1-Association(settings).costs(boxes, boxes, np.repeat(np.eye(10)[None], count, 0))
            actual = gpu.similarities(boxes, boxes, bev=False, metric='giou', eligible=mask)
            np.testing.assert_allclose(actual[mask], expected[mask], atol=2e-8)
            np.testing.assert_array_equal(actual[~mask], 0)
            saved = actual.copy()
            with torch.cuda.stream(torch.cuda.Stream()):
                gpu.similarities(boxes[:1], boxes, bev=False)
            np.testing.assert_array_equal(actual, saved)
        empty = gpu.similarities(boxes, boxes, bev=False, eligible=np.zeros((count, count), bool))
        np.testing.assert_array_equal(empty, 0)
        with self.assertRaisesRegex(ValueError, 'pair budget'):
            gpu.similarities(np.zeros((257, 7)), np.zeros((257, 7)), bev=False)
