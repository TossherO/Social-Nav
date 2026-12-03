import unittest

import numpy as np

from perception.mapping_localization.mapping_person_mask import MappingPersonMask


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


if __name__ == '__main__':
    unittest.main()
