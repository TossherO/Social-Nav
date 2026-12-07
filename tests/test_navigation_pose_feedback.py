"""Pose history faults must not enter tracking or planning start motion."""
import math
import unittest

from navigation.control.shadow import observed_feedback
from navigation.planning.motion import estimate_motion, load_motion_config, reference_start_motion
from tests.navigation_fixtures import bundle, square_vehicle_geometry


class NavigationPoseFeedbackTests(unittest.TestCase):
    def test_pose_jump_cannot_be_hidden_by_the_median(self):
        scene = bundle()
        geometry = square_vehicle_geometry()
        motion = load_motion_config()
        rows = [dict(stamp_s=stamp, health=0, session_id='test', generation=0, frame_id='odom',
                     position=[.05 * index, 0., 0.], quaternion_xyzw=[0., 0., 0., 1.])
                for index, stamp in enumerate((9.7, 9.8, 9.9, 10.))]
        last = rows[-1]
        self.assertEqual(observed_feedback(rows, scene, geometry, motion, now=10.)['status'], 'valid')
        faults = (
            ('pose_history_jump', rows[:-1] + [dict(last, position=[.15, .5, 0.])]),
            ('pose_history_jump', rows[:-1] + [dict(last, quaternion_xyzw=[0., 0., math.sin(.35), math.cos(.35)])]),
            ('pose_history_gap', [rows[0], *rows[2:]]),
            ('lateral_motion_outside_model',
             [dict(row, position=[row['position'][0], .012 * index, 0.]) for index, row in enumerate(rows)]),
            ('localization_invalid_or_stale', rows[:-1] + [dict(last, health=2)]),
            ('localization_invalid_or_stale', rows[:-1] + [dict(last, generation=1)]),
        )
        for reason, history in faults:
            with self.subTest(reason=reason, last=history[-1]):
                feedback = observed_feedback(history, scene, geometry, motion, now=10.)
                self.assertEqual((feedback['status'], feedback['reason']), ('unavailable', reason))
                estimate = estimate_motion(history, scene, geometry, motion)
                self.assertIsNone(reference_start_motion(estimate, scene, motion))
