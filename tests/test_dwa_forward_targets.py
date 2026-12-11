import unittest
from unittest.mock import patch

import numpy as np

from navigation.control.dwa import DwaController
from navigation.control.shadow import observed_feedback
from navigation.kinematics import advance
from navigation.planning.continuity import reference_envelope
from navigation.safety.guard import LocalSafety
from perception.environment.context import fingerprint
from tests.navigation_fixtures import bundle, dwa_fixture


STATIONARY_NOISE = dict(position_span_m=.004, yaw_span_rad=.003, linear_bound_mps=.01, angular_bound_rps=.01)


class DwaForwardTargetTests(unittest.TestCase):
    def setUp(self):
        self.fixture = dwa_fixture()
        motion = dict(self.fixture.motion, max_acceleration_mps2=.30, max_reverse_acceleration_mps2=.10,
                      minimum_command_speeds=dict(forward_mps=.10, reverse_mps=.10, angular_rps=.20))
        self.controller = DwaController(self.fixture.cfg, motion, self.fixture.geometry)
        self.controller.diagnostics = True

    def command(self, velocity, *, pending=None, dt=.1, **evidence):
        fixture = self.fixture
        feedback = dict(fixture.feedback, velocity=velocity, **evidence)
        result = self.controller.command(fixture.req, fixture.scene, feedback, fixture.reference,
                                         now=10., clock_domain='synthetic', dt=dt, pending=pending)
        self.assertEqual(result['status'], 'candidate', result)
        return result

    def use_path(self, path, **result_fields):
        fixture = self.fixture
        fixture.req.update(goal=path[-1])
        result = dict(status='path_found', request=fixture.req, path=path, frame_id=fixture.req['frame_id'],
                      input_binding=dict(as_of=10., clock_domain='synthetic'), **result_fields)
        result['result_binding'] = fingerprint(result)
        fixture.reference = reference_envelope(result, fixture.req, fixture.scene, None)

    def test_measured_forward_motion_adds_bounded_target_and_keeps_ramp(self):
        result = self.command([.06, 0.], forward_motion_evidence=True)
        sampling = result['sampling']
        self.assertAlmostEqual(sampling['forward_reachable_high_mps'], .09)
        self.assertAlmostEqual(sampling['forward_target_max_mps'], .21)
        self.assertIn([.10, 0.], sampling['choices'])
        self.assertIn([0., 0.], sampling['choices'])
        self.assertEqual(result['velocity'], [.21, 0.])
        points = np.asarray(self.controller.result['trajectory']['points'])
        self.assertAlmostEqual(points[1, 1] - points[0, 1], .1 * (.06 + .09) / 2)
        short_cycle = self.command([.06, 0.], dt=.05, forward_motion_evidence=True)
        self.assertAlmostEqual(short_cycle['sampling']['forward_reachable_high_mps'], .075)
        self.assertEqual(short_cycle['velocity'], result['velocity'])

    def test_measured_mixed_motion_below_start_speed_adds_reachable_arc(self):
        angles = np.linspace(0., 1.2, 12)
        self.use_path(np.c_[2. + np.sin(angles), 3. - np.cos(angles), angles].tolist())
        result = self.command([.06, .015], forward_motion_evidence=True)
        sampling = result['sampling']
        selected_v, selected_w = result['velocity']
        self.assertAlmostEqual(selected_v, .21)
        self.assertGreater(selected_w, sampling['high'][1])
        self.assertLessEqual(selected_w, sampling['forward_target_angular_range_rps'][1])
        self.assertIn([.10, .20], sampling['choices'])
        points = np.asarray(self.controller.result['trajectory']['points'])
        angular_step = (selected_w - .015) * (.09 - .06) / (selected_v - .06)
        self.assertAlmostEqual(points[1, 3], .1 * (.015 + angular_step / 2))

    def test_moving_vehicle_tracks_offset_path_without_braking_to_turn(self):
        yaw = np.radians(18.)
        for gear, evidence in ((-1, 'reverse_motion_evidence'), (1, 'forward_motion_evidence')):
            with self.subTest(gear=gear):
                self.controller.clear()
                direction = gear * np.array([np.cos(yaw), np.sin(yaw)])
                origin = np.array([2., 2. + gear * .02])
                self.use_path([[*(origin + distance * direction), yaw]
                               for distance in (-.02, .24, .55, .81)])
                packet = self.command([gear * .065, .04], **{evidence: True})
                self.assertIn([0., 0.], packet['sampling']['choices'])
                self.assertGreater(gear * packet['velocity'][0], 0.)
                self.assertGreater(packet['velocity'][1], 0.)

    def test_paired_turn_respects_angular_reversal_time(self):
        angles = np.linspace(0., 1.2, 12)
        self.use_path(np.c_[2. + np.sin(angles), 3. - np.cos(angles), angles].tolist())
        slow_turn = self.command([.06, -.08], forward_motion_evidence=True)
        self.assertNotIn([.12, .20], slow_turn['sampling']['choices'])

        fixture = self.fixture
        motion = dict(self.controller.motion, max_angular_acceleration_rps2=1.2)
        self.controller = DwaController(fixture.cfg, motion, fixture.geometry)
        self.controller.diagnostics = True
        fast_turn = self.command([.06, -.08], forward_motion_evidence=True)
        self.assertEqual(fast_turn['sampling']['high'][1], 0.)
        self.assertIn([.12, .20], fast_turn['sampling']['choices'])
        self.assertNotIn([.21, .20], fast_turn['sampling']['choices'])

    def test_small_reference_offset_keeps_straight_and_paired_correction(self):
        self.use_path([[1.9, 2.01, 0.], [4., 2.01, 0.]])
        result = self.command([.06, 0.], forward_motion_evidence=True)
        self.assertIn([.21, 0.], result['sampling']['choices'])
        self.assertEqual(result['velocity'], [.21, 0.])
        self.assertIn([.10, .20], result['sampling']['choices'])
        self.assertNotIn([.21, .20], result['sampling']['choices'])

    def test_bend_preview_builds_yaw_before_entry_in_both_gears(self):
        motion = dict(self.controller.motion, allow_in_place_rotation=True,
                      max_forward_mps=.80, max_reverse_mps=.30, max_reverse_acceleration_mps2=.15,
                      max_angular_acceleration_rps2=.40, max_angular_deceleration_rps2=1.,
                      max_forward_deceleration_mps2=1., max_reverse_deceleration_mps2=.50)
        self.controller = DwaController(self.fixture.cfg, motion, self.fixture.geometry)
        self.controller.diagnostics = True
        self.fixture.req['goal_behavior'] = 'pass_through'
        for gear, speed, near in ((1, .536, .52), (-1, .26, .15)):
            evidence = {'forward_motion_evidence' if gear > 0 else 'reverse_motion_evidence': True}
            for sign in (-1, 1):
                for distance in (near, 1.2):
                    with self.subTest(gear=gear, sign=sign, distance=distance):
                        self.controller.clear()
                        start = np.array([2., 2., 0.])
                        path = [start, advance(start, [gear, 0.], distance)]
                        for angle, length, count in ((sign * .873, .30, 7), (0., .60, 1), (sign * .873, .96, 16)):
                            for _ in range(count):
                                path.append(advance(path[-1], [gear, angle], length / count))
                        self.use_path(np.asarray(path).tolist())
                        result = self.command([gear * speed, -sign * .106], **evidence)
                        v, w = result['velocity']
                        self.assertGreater(gear * v, 0.)
                        if distance == near:
                            self.assertGreaterEqual(sign * w, motion['minimum_command_speeds']['angular_rps'] - 1e-9)
                        else:
                            self.assertEqual(w, 0.)

    def test_bend_start_can_build_speed_and_tolerate_bounded_opposite_drift(self):
        angles = np.linspace(0., 1.2, 12)
        self.use_path(np.c_[2. + np.sin(angles), 3. - np.cos(angles), angles].tolist())
        self.command([.06, .015], forward_motion_evidence=True)
        self.controller.previous = np.array([.10, .20])

        drift = dict(direction=1, travel_m=.045, opposing_travel_m=.006)
        resumed = self.command([-.04, 0.], progress_before_bounded_drift=drift)
        self.assertEqual(resumed['sampling']['initial'][0], -.04)
        self.assertIn([.10, .20], resumed['sampling']['choices'])
        self.assertLessEqual(max(v for v,_ in resumed['sampling']['choices']), .10)

        self.controller.previous = np.array([.10, .20])
        building = self.command([.015, .015], forward_start_evidence=True)
        self.assertGreater(building['sampling']['forward_target_max_mps'], .10)
        self.assertTrue(any(v > .10 and w > 0. for v,w in building['sampling']['choices']))

    def test_bend_preview_prefers_rolling_brake_over_full_stop(self):
        motion = dict(self.controller.motion, allow_in_place_rotation=True,
                      max_forward_mps=.80, max_reverse_mps=.30, max_reverse_acceleration_mps2=.15,
                      max_angular_acceleration_rps2=.40, max_angular_deceleration_rps2=1.,
                      max_forward_deceleration_mps2=1., max_reverse_deceleration_mps2=.50)
        fixture = self.fixture
        self.controller = DwaController(fixture.cfg, motion, fixture.geometry)
        self.controller.diagnostics = True
        fixture.req['goal_behavior'] = 'pass_through'
        start = np.array([2., 2., 0.])
        for gear, speed, evidence in ((1, .721, 'forward_motion_evidence'),
                                      (-1, .27, 'reverse_motion_evidence')):
            for sign in (-1, 1):
                with self.subTest(gear=gear, sign=sign):
                    self.controller.clear()
                    path = [advance(start, [gear, 0.], -.12), advance(start, [gear, 0.], .03)]
                    for turn, length, count in ((sign * .873, .60, 14), (0., .30, 2),
                                                (sign * .873, .30, 7), (0., 1., 4)):
                        for _ in range(count):
                            path.append(advance(path[-1], [gear, turn], length / count))
                    self.use_path(np.asarray(path).tolist())
                    measured = [gear * speed, -sign * .019]
                    result = self.command(measured, **{evidence: True})
                    velocity, yaw_rate = result['velocity']
                    self.assertIn([0., 0.], result['sampling']['choices'])
                    self.assertGreater(gear * velocity, .10)
                    self.assertLess(gear * velocity, speed)
                    self.assertGreaterEqual(sign * yaw_rate, .20)
                    gate = LocalSafety(fixture.geometry, motion, .05, simulation=True)
                    checked = gate.gate(result, fixture.req, fixture.scene,
                                        dict(fixture.feedback, velocity=measured, **{evidence: True}),
                                        now=10., clock_domain='synthetic', dt=.1)
                    self.assertEqual(checked['state'], 'allowed', checked)

    def test_rolling_arc_can_correct_heading_lag_above_nominal_yaw_target(self):
        angles = np.linspace(0., 1.25, 18)
        for sign in (-1, 1):
            with self.subTest(sign=sign):
                self.controller.clear()
                self.use_path(np.c_[2. + np.sin(angles), 2. + sign * (1. - np.cos(angles)),
                                    sign * angles].tolist())
                result = self.command([.15, sign * .12], pose=[2., 2. - sign * .02, -sign * .08],
                                      forward_motion_evidence=True)
                v, w = result['velocity']
                angular_bounds = result['sampling']['forward_target_angular_range_rps']
                self.assertGreater(v, .10)
                self.assertGreater(sign * w, max(map(abs, angular_bounds)))
                self.assertLessEqual(abs(w), self.controller.motion['max_angular_rps'])

    def test_arc_only_radius_and_stop_limit_bound_forward_targets(self):
        fixture = self.fixture
        motion = dict(self.controller.motion, allow_in_place_rotation=False, min_turning_radius_m=1.2)
        self.controller = DwaController(fixture.cfg, motion, fixture.geometry)
        self.controller.diagnostics = True
        self.use_path([[1.9, 2.04, 0.], [4., 2.04, 0.]])
        turning = self.command([.06, .015], forward_motion_evidence=True)
        self.assertAlmostEqual(turning['sampling']['forward_target_angular_range_rps'][1], .21 / 1.2)
        self.assertTrue(all(abs(w) <= abs(v) / 1.2 for v, w in turning['sampling']['choices']))
        self.assertIn([.21, 0.], turning['sampling']['choices'])

        tolerance = self.controller.goal_settings['goal_position_tolerance_m']
        self.use_path([[2., 2., 0.], [2.+tolerance+.08, 2., 0.]])
        capped = self.command([.06, 0.], forward_motion_evidence=True)
        self.assertAlmostEqual(capped['sampling']['forward_target_max_mps'], .10)
        self.assertLessEqual(max(v for v, _ in capped['sampling']['choices']), .10)
        self.use_path([[2., 2., 0.], [2.+tolerance-.001, 2., 0.]])
        braking = self.command([.06, 0.], forward_motion_evidence=True)
        self.assertTrue(braking['approach_brake'])
        self.assertEqual(braking['sampling']['choices'], [[0., 0.]])
        self.assertEqual(braking['velocity'], [0., 0.])

    def test_unexecuted_proposals_and_fresh_zero_cannot_raise_target(self):
        for velocity in ([0., 0.], [.06, 0.]):
            for _ in range(3):
                self.controller.previous = np.array([.4, 0.])
                result = self.command(velocity)
                self.assertIsNone(result['sampling']['forward_target_max_mps'])
                self.assertLessEqual(max(v for v, _ in result['sampling']['choices']), .10)
        zero = self.command([0., 0.], pending=[.4, 0.], forward_motion_evidence=True)
        self.assertIsNone(zero['sampling']['forward_target_max_mps'])
        self.assertLessEqual(max(v for v, _ in zero['sampling']['choices']), .10)
        disagrees = self.command([.06, 0.], velocity_raw=[0., 0.], forward_motion_evidence=True)
        self.assertIsNone(disagrees['sampling']['forward_target_max_mps'])

    def test_stale_direction_evidence_cannot_start_forward(self):
        fixture = self.fixture
        feedback = dict(fixture.feedback, stamp_s=9.8, velocity=[-.008, 0.], forward_start_evidence=True,
                        recent_longitudinal_direction=1)
        result = self.controller.command(fixture.req, fixture.scene, feedback, fixture.reference,
                                         now=10., clock_domain='synthetic', dt=.1)
        self.assertEqual(result['reason'], 'feedback_invalid')
        self.assertEqual(result['velocity'], [0., 0.])
        self.assertIsNone(self.controller.result)

    def test_added_target_is_rejected_when_its_sweep_is_blocked(self):
        original = self.controller.sweep.check

        def check(grid, geometry, poses, *args, **kwargs):
            if np.max(poses[:, 0]) > 2.06:
                return dict(status='occupied')
            return original(grid, geometry, poses, *args, **kwargs)

        with patch.object(self.controller.sweep, 'check', side_effect=check):
            result = self.command([.06, 0.], forward_motion_evidence=True)
        self.assertIn([.21, 0.], result['sampling']['choices'])
        self.assertEqual(result['velocity'], [.12, 0.])
        self.assertEqual(result['rejections'], {'sweep_occupied': 1})

    def test_supported_micro_negative_start_keeps_signed_motion(self):
        result = self.command([0., 0.], velocity_raw=[-.008, 0.], forward_start_evidence=True,
                              stationary_evidence=STATIONARY_NOISE)
        self.assertEqual(result['velocity'], [.10, 0.])
        self.assertEqual(result['sampling']['choices'], [[0., 0.], [.10, 0.]])
        self.assertEqual(result['sampling']['initial'], [-.008, 0.])
        points = np.asarray(self.controller.result['trajectory']['points'])
        self.assertLess(points[1, 1], points[0, 1])

    def test_stationary_micro_negative_start_preserves_minimum_curve_target(self):
        angles = np.linspace(0., 1.2, 12)
        path = np.c_[2. + np.sin(angles), 2. + 1. - np.cos(angles), angles]
        self.use_path(path.tolist())
        signed = dict(velocity_raw=[-.001, 0.], forward_start_evidence=True)
        stationary = self.command([0., 0.], stationary_evidence=STATIONARY_NOISE, **signed)
        self.assertIn([.10, .20], stationary['sampling']['choices'])
        self.assertEqual(stationary['sampling']['initial'], [-.001, 0.])
        uncertain = self.command([-.001, 0.], forward_start_evidence=True)
        self.assertEqual(uncertain['sampling']['choices'], [[0., 0.], [.10, 0.]])

    def test_translational_evidence_can_continue_through_yaw_without_clipping_rates(self):
        for gear in (1,-1):
            self.controller.clear()
            self.use_path([[2.,2.,0.],[2.+gear*2.,2.,0.]])
            measured=[-.021*gear,.06]
            self.command([.06*gear,0.])
            result=self.command(measured,recent_longitudinal_direction=gear)
            self.assertEqual(result['sampling']['initial'],measured)
            self.assertIn([.10*gear,0.],result['sampling']['choices'])
            self.assertFalse(result['minimum_command_blocked'])
            opposing=self.command(measured,recent_longitudinal_direction=gear,pending=[-.10*gear,0.])
            self.assertTrue(opposing['minimum_command_blocked'])

    def test_stationary_micro_negative_start_preserves_tangent_rotation(self):
        self.use_path([[2., 2., .22], [3., 2.2, .22], [4., 2.4, .22]])
        signed = dict(velocity_raw=[-.001, 0.], forward_start_evidence=True)
        stationary = self.command([0., 0.], stationary_evidence=STATIONARY_NOISE, **signed)
        self.assertIn([0., .20], stationary['sampling']['choices'])
        uncertain = self.command([-.001, 0.], forward_start_evidence=True)
        self.assertTrue(any(v == 0. and w > .20 for v, w in uncertain['sampling']['choices']))
        self.assertIn([.10, 0.], uncertain['sampling']['choices'])
        self.assertEqual(uncertain['sampling']['initial'], [-.001, 0.])
        reversing = self.command([0., 0.], stationary_evidence=STATIONARY_NOISE, reverse_motion_evidence=True, **signed)
        self.assertEqual(reversing['sampling']['choices'], [[0., 0.]])

    def test_insufficient_evidence_reverse_or_reverse_request_brakes(self):
        for pending, evidence in ((None, {}), (None, dict(forward_start_evidence=True, reverse_motion_evidence=True)),
                                  ([-.1, 0.], dict(forward_start_evidence=True))):
            with self.subTest(pending=pending, evidence=evidence):
                result = self.command([0., 0.], pending=pending, velocity_raw=[-.008, 0.], **evidence)
                self.assertEqual(result['sampling']['choices'], [[0., 0.]])
        result = self.command([-.05, 0.], forward_start_evidence=True)
        self.assertEqual(result['sampling']['choices'], [[0., 0.]])
        pending_reverse = self.command([.06, 0.], pending=[-.10, 0.], forward_motion_evidence=True)
        self.assertIsNone(pending_reverse['sampling']['forward_target_max_mps'])
        self.assertEqual(pending_reverse['sampling']['choices'], [[0., 0.]])

    def test_recent_signed_travel_only_restores_minimum_same_direction_target(self):
        for gear in (1, -1):
            with self.subTest(gear=gear):
                self.use_path([[2., 2., 0.], [2. + 1.4 * gear, 2., 0.]])
                measured = [-.003 * gear, 0.]
                result = self.command(measured, pending=[.10 * gear, 0.], recent_longitudinal_direction=gear)
                sampling = result['sampling']
                self.assertEqual(sampling['initial'], measured)
                self.assertCountEqual(sampling['choices'], [[0., 0.], [.10 * gear, 0.]])
                self.assertIsNone(sampling['forward_target_max_mps'])
                self.assertIsNone(sampling['reverse_target_min_mps'])
                self.assertEqual(result['velocity'], [.10 * gear, 0.])

                for velocity, evidence in (
                    (measured, {}),
                    (measured, dict(recent_longitudinal_direction=gear, pending=[-.10 * gear, 0.])),
                    (measured, dict(recent_longitudinal_direction=gear, **{
                        'reverse_motion_evidence' if gear > 0 else 'forward_motion_evidence': True})),
                    ([-.045 * gear, 0.], dict(recent_longitudinal_direction=gear)),
                    (measured, dict(recent_longitudinal_direction=-gear)),
                ):
                    with self.subTest(velocity=velocity, evidence=evidence):
                        blocked = self.command(velocity, **evidence)
                        self.assertEqual(blocked['sampling']['choices'], [[0., 0.]])

    def test_weak_opposite_travel_preserves_supported_low_speed_and_stationary_targets(self):
        for gear in (1, -1):
            with self.subTest(gear=gear):
                self.use_path([[2., 2., 0.], [2. + 1.4 * gear, 2., 0.]])
                moving = self.command([.006 * gear, 0.], recent_longitudinal_direction=-gear)
                self.assertIn([.10 * gear, 0.], moving['sampling']['choices'])

                stationary = self.command([0., 0.], velocity_raw=[-.012 * gear, 0.],
                    stationary_evidence=STATIONARY_NOISE, forward_start_evidence=True,
                    recent_longitudinal_direction=-gear)
                self.assertIn([.10 * gear, 0.], stationary['sampling']['choices'])
                self.assertEqual(stationary['sampling']['initial'], [-.012 * gear, 0.])

    def test_bounded_drift_only_continues_previous_same_direction_with_minimum_target(self):
        for gear in (1, -1):
            with self.subTest(gear=gear):
                self.controller.clear()
                self.use_path([[2., 2., 0.], [2. + 1.4 * gear, 2., 0.]])
                evidence = dict(direction=gear, travel_m=.03, opposing_travel_m=.004,
                                window_s=[9.4, 10.], source_binding='synthetic_history')
                measured = [-.012 * gear, 0.]
                blocked = self.command(measured, progress_before_bounded_drift=evidence)
                self.assertEqual(blocked['sampling']['choices'], [[0., 0.]])

                self.command([.07 * gear, 0.])
                result = self.command(measured, progress_before_bounded_drift=evidence)
                self.assertEqual(result['sampling']['initial'], measured)
                self.assertCountEqual(result['sampling']['choices'], [[0., 0.], [.10 * gear, 0.]])
                self.assertEqual(result['velocity'], [.10 * gear, 0.])
                self.assertEqual(result['progress_before_bounded_drift'], evidence)

                opposing = 'reverse_motion_evidence' if gear > 0 else 'forward_motion_evidence'
                for blockers in ({opposing: True}, {'pending': [-.1 * gear, 0.]}):
                    self.command([.07 * gear, 0.])
                    result = self.command(measured, progress_before_bounded_drift=evidence, **blockers)
                    self.assertEqual(result['sampling']['choices'], [[0., 0.]])

                self.command([.07 * gear, 0.])
                self.use_path([[2., 2., 0.], [2. - 1.4 * gear, 2., 0.]])
                reversal = self.command([.012 * gear, 0.],
                                        progress_before_bounded_drift=dict(evidence, direction=-gear), pending=[.1 * gear, 0.])
                self.assertEqual(reversal['sampling']['choices'], [[0., 0.]])

    def test_bounded_drift_cannot_resume_motion_in_goal_approach(self):
        self.fixture.req['goal_behavior'] = 'stop'
        self.use_path([[2., 2., 0.], [2.55, 2., 0.]])
        self.assertGreater(self.command([.07, 0.])['velocity'][0], 0.)
        evidence = dict(direction=1, travel_m=.03, opposing_travel_m=.004,
                        window_s=[9.4, 10.], source_binding='synthetic_history')
        result = self.command([-.012, 0.], progress_before_bounded_drift=evidence)
        self.assertEqual(result['sampling']['choices'], [[0., 0.]])
        self.assertNotIn('progress_before_bounded_drift', result)

    def test_follow_restart_with_bounded_reverse_travel_checks_signed_rollout(self):
        self.fixture.req['completion_policy'] = 'continuous'
        self.use_path([[2., 2., 0.], [3.4, 2., 0.]])
        feedback = [-.04, 0.]
        result = self.command(feedback, bounded_reverse_travel_m=.015, reverse_motion_evidence=True)
        self.assertEqual(result['velocity'], [.10, 0.])
        self.assertEqual(result['sampling']['choices'], [[0., 0.], [.10, 0.]])
        self.assertEqual(result['sampling']['initial'], feedback)
        points = np.asarray(self.controller.result['trajectory']['points'])
        self.assertLess(points[1, 1], points[0, 1])
        self.assertGreater(points[-1, 1], points[0, 1])

        for blockers in ({'bounded_reverse_travel_m': .021},
                         {'reverse_motion_evidence': True},
                         {'bounded_reverse_travel_m': .008, 'pending': [-.10, 0.]}):
            with self.subTest(blockers=blockers):
                self.controller.clear()
                self.assertEqual(self.command(feedback, **blockers)['sampling']['choices'], [[0., 0.]])
        self.fixture.req['completion_policy'] = 'goal'
        self.use_path([[2., 2., 0.], [3.4, 2., 0.]])
        self.controller.clear()
        self.assertEqual(self.command(feedback, bounded_reverse_travel_m=.008)['sampling']['choices'], [[0., 0.]])

    def test_follow_restart_checks_the_retreat_before_recent_deceleration(self):
        self.fixture.req['completion_policy'] = 'continuous'
        self.use_path([[2., 2., 0.], [3.4, 2., 0.]])
        for recent_speed, paused_before_drift in ((.04, False), (.006, False), (.04, True)):
            with self.subTest(recent_speed=recent_speed, paused_before_drift=paused_before_drift):
                self.controller.clear()
                rows = []
                for i in range(22, -1, -1):
                    age = i / 10.
                    earlier_reversal = max(0., age - (.7 if paused_before_drift else .3))
                    offset = recent_speed * min(age, .3) + .09 * earlier_reversal
                    rows.append(dict(stamp_s=10. - age, health=0, session_id='test', generation=0,
                        frame_id='odom', position=[2. + offset, 2., 0.], quaternion_xyzw=[0., 0., 0., 1.]))
                fixture = self.fixture
                feedback = observed_feedback(rows, fixture.scene, fixture.geometry, self.controller.motion, now=10.,
                    follow_restart_reverse_span_m=self.controller.goal_settings['follow_restart_reverse_span_m'])
                self.assertAlmostEqual(feedback.get('velocity_raw', feedback['velocity'])[0], -recent_speed)
                self.assertTrue(feedback['reverse_motion_evidence'])
                result = self.controller.command(fixture.req, fixture.scene, feedback, fixture.reference,
                                                 now=10., clock_domain='synthetic', dt=.1)
                self.assertEqual(result['status'], 'candidate', result)
                if paused_before_drift:
                    self.assertAlmostEqual(feedback['bounded_reverse_travel_m'], .012)
                    self.assertEqual(result['velocity'], [.10, 0.])
                    self.assertLess(self.controller.result['trajectory']['points'][1][1], 2.)
                    gate = LocalSafety(fixture.geometry, self.controller.motion, .05, simulation=True)
                    checked = gate.gate(result, fixture.req, fixture.scene, feedback,
                                        now=10., clock_domain='synthetic', dt=.1)
                    self.assertEqual(checked['state'], 'allowed', checked)
                else:
                    self.assertNotIn('bounded_reverse_travel_m', feedback)
                    self.assertEqual(result['sampling']['choices'], [[0., 0.]])
                    self.assertEqual(result['velocity'], [0., 0.])

    def test_bounded_drift_above_stopped_speed_only_adds_straight_minimum_target(self):
        for gear in (1, -1):
            with self.subTest(gear=gear):
                self.controller.clear()
                self.use_path([[2., 2., 0.], [2. + 1.4 * gear, 2., 0.]])
                self.assertGreater(gear * self.command([.07 * gear, 0.])['velocity'][0], 0.)
                evidence = dict(direction=gear, travel_m=.045, opposing_travel_m=.008,
                                opposing_speed_error_mps=.005)
                result = self.command([-.038 * gear, 0.], progress_before_bounded_drift=evidence)
                self.assertEqual(result['sampling']['initial'], [-.038 * gear, 0.])
                self.assertCountEqual(result['sampling']['choices'], [[0., 0.], [.10 * gear, 0.]])

    def test_restored_low_speed_target_still_requires_free_sweep(self):
        original = self.controller.sweep.check

        def check(grid, geometry, poses, *args, **kwargs):
            if np.min(poses[:, 0]) < 1.995:
                return dict(status='occupied')
            return original(grid, geometry, poses, *args, **kwargs)

        self.use_path([[2., 2., 0.], [.5, 2., 0.]])
        with patch.object(self.controller.sweep, 'check', side_effect=check):
            result = self.command([.003, 0.], pending=[-.10, 0.], recent_longitudinal_direction=-1)
        self.assertIn([-.10, 0.], result['sampling']['choices'])
        self.assertEqual(result['rejections'], {'sweep_occupied': 1})
        self.assertEqual(result['velocity'], [0., 0.])

    def test_confirmed_translation_holds_cusp_and_pivot_in_both_directions(self):
        for gear in (1, -1):
            with self.subTest(gear=gear):
                confirmed = {'forward_motion_evidence' if gear > 0 else 'reverse_motion_evidence': True}
                self.use_path([[2. - .2 * gear, 2., 0.], [2., 2., 0.], [2. - 1.4 * gear, 2., 0.]])
                moving = self.command([.003 * gear, 0.], **confirmed)
                self.assertEqual(moving['reference_motion']['section'], 0)
                self.assertEqual(moving['velocity'], [0., 0.])
                stopped = self.command([0., 0.], recent_longitudinal_direction=gear)
                self.assertEqual(stopped['reference_motion']['section'], 1)

                self.use_path([[2., 2., 0.], [2., 2., .5], [3., 2.5, .5]])
                moving = self.command([.003 * gear, 0.], **confirmed)
                self.assertTrue(moving['reference_motion']['rotation'])
                self.assertEqual(moving['sampling']['choices'], [[0., 0.]])
                pending = self.command([0., 0.], pending=[.10 * gear, 0.])
                self.assertEqual(pending['sampling']['choices'], [[0., 0.]])
                stopped = self.command([0., 0.], recent_longitudinal_direction=gear)
                self.assertIn([0., .20], stopped['sampling']['choices'])

    def test_reverse_evidence_holds_at_cusp_before_forward_start(self):
        self.use_path([[2.2, 2., 0.], [2., 2., 0.], [4., 2., 0.]])
        braking = self.command([0., 0.], velocity_raw=[-.008, 0.], reverse_motion_evidence=True)
        self.assertEqual(braking['reference_motion']['direction'], -1)
        self.assertEqual(braking['velocity'], [0., 0.])
        switching = self.command([0., 0.], velocity_raw=[-.008, 0.], forward_start_evidence=True)
        self.assertEqual(switching['reference_motion']['direction'], 1)
        self.assertEqual(switching['velocity'], [0., 0.])
        started = self.command([0., 0.])
        self.assertEqual(started['velocity'], [.10, 0.])

    def test_cusp_keeps_feasible_moving_turn_candidate_in_both_gears(self):
        for gear in (-1, 1):
            with self.subTest(gear=gear):
                self.controller.clear()
                angle = np.linspace(0., .8, 20)
                arc = np.c_[2. + gear*.8*np.sin(angle), 2. + gear*.8*(1.-np.cos(angle)), angle]
                self.use_path(np.vstack(([2.+.24*gear, 2., 0.], arc)).tolist())
                self.command([0., 0.], pending=[0., 0.])
                target = [gear*.10, .24]
                self.controller.previous = np.asarray(target)
                result = self.command([0., 0.], pending=[0., 0.])
                self.assertEqual(result['reference_motion']['direction'], gear)
                self.assertIn(target, result['sampling']['choices'])
                self.assertGreater(gear*result['velocity'][0], 0.)

                self.controller.previous = np.asarray(target)
                sweep = self.controller.sweep.check

                def reject_motion(grid, geometry, poses, *args, **kwargs):
                    if np.max(np.linalg.norm(poses[:, :2]-poses[0, :2], axis=1)) > .005:
                        return dict(status='occupied')
                    return sweep(grid, geometry, poses, *args, **kwargs)

                with patch.object(self.controller.sweep, 'check', side_effect=reject_motion):
                    blocked = self.command([0., 0.], pending=[0., 0.])
                self.assertEqual(blocked['velocity'][0], 0.)
                self.assertGreater(blocked['rejections'].get('sweep_occupied', 0), 0)

    def test_cusp_braking_targets_inside_position_tolerance_in_both_gears(self):
        for gear in (-1, 1):
            with self.subTest(gear=gear):
                self.controller.clear()
                self.use_path([[2.-.4*gear,2.,0.],[2.,2.,0.],[2.-1.4*gear,2.,0.]])
                confirmed={'forward_motion_evidence' if gear>0 else 'reverse_motion_evidence': True}
                self.fixture.feedback['pose']=[2.-.10*gear,2.,0.]
                approaching=self.command([.075*gear,0.],**confirmed)
                self.assertFalse(approaching['approach_brake'],approaching)
                self.assertGreater(gear*approaching['velocity'][0],0.)
                self.fixture.feedback['pose']=[2.-.07*gear,2.,0.]
                braking=self.command([.075*gear,0.],**confirmed)
                self.assertTrue(braking['approach_brake'],braking)
                self.assertEqual(braking['velocity'],[0.,0.])
                self.assertEqual(braking['reference_motion']['section'],0)
                stopped=self.command([0.,0.])
                self.assertEqual(stopped['reference_motion']['section'],1)

    def test_cusp_alignment_survives_small_drift_without_switching_gear(self):
        self.use_path([[2.3,2.,0.],[2.,2.,0.],[3.5,2.,0.]])
        self.fixture.feedback['pose']=[2.075,2.,.20]
        aligning=self.command([0.,0.])
        self.assertEqual(aligning['reference_join'],'recertified_cusp_rotation')
        self.fixture.feedback['pose']=[2.085,2.,.18]
        retained=self.command([-.005,-.01])
        self.assertEqual(retained['reference_join'],'recertified_cusp_rotation')
        self.assertEqual(retained['reference_motion']['section'],0)
        self.assertEqual(retained['velocity'][0],0.)
        self.assertLess(retained['velocity'][1],0.)
        self.fixture.feedback['pose']=[2.085,2.,.10]
        recorrecting=self.command([0.,0.])
        self.assertNotEqual(recorrecting['reference_join'],'recertified_cusp_rotation')
        self.assertEqual(recorrecting['reference_motion']['direction'],-1)

    def test_trimmed_cusp_aligns_only_after_longitudinal_stop_in_both_gears(self):
        self.fixture.req['goal_behavior'] = 'pass_through'
        for gear in (-1, 1):
            with self.subTest(gear=gear):
                self.controller.clear()
                cusp = [2. + .07 * gear, 2., 0.]
                path = [[2. - .35 * gear, 2., 0.], [2., 2., 0.], cusp, [2. - 1.3 * gear, 2., 0.]]
                self.use_path(path)
                source = self.fixture.reference['result']['result_binding']
                confirmed = {'forward_motion_evidence' if gear > 0 else 'reverse_motion_evidence': True}
                self.fixture.feedback['pose'] = [2. - .16 * gear, 2., -.144 * gear]
                self.command([.07 * gear, 0.], **confirmed)
                self.fixture.feedback['pose'] = [2., 2., -.144 * gear]
                braking = self.command([.04 * gear, 0.], **confirmed)
                self.assertEqual(braking['velocity'], [0., 0.])

                self.use_path(path[1:], reference_continuity=dict(source_result=source))
                pending = self.command([0., 0.], pending=[.10 * gear, 0.])
                self.assertEqual(pending['reference_adoption'], 'retained_route')
                self.assertEqual(pending['reference_motion']['section'], 0)
                self.assertEqual(pending['velocity'], [0., 0.])
                while_moving = self.command([.003 * gear, 0.], **confirmed)
                self.assertEqual(while_moving['reference_motion']['section'], 0)
                self.assertEqual(while_moving['velocity'], [0., 0.])
                aligning = self.command([0., 0.])
                self.assertEqual(aligning['reference_join'], 'recertified_cusp_rotation')
                self.assertEqual(aligning['reference_motion']['section'], 0)
                self.assertEqual(aligning['velocity'], [0., .20 * gear])

                self.fixture.feedback['pose'] = [2., 2., -.05 * gear]
                for velocity, pending in (([0., .05 * gear], None), ([0., 0.], [0., .20 * gear])):
                    stopping = self.command(velocity, pending=pending)
                    self.assertEqual(stopping['reference_motion']['section'], 0)
                    self.assertEqual(stopping['velocity'], [0., 0.])
                switched = self.command([0., 0.], pending=[0., 0.])
                self.assertEqual(switched['reference_motion']['section'], 1)
                self.assertEqual(switched['reference_motion']['direction'], -gear)
                self.assertEqual(self.command([0., 0.])['velocity'], [-.10 * gear, 0.])

    def test_short_cusp_approaches_before_switching_in_both_gears(self):
        for gear in (-1, 1):
            with self.subTest(gear=gear):
                self.controller.clear()
                self.fixture.feedback['pose'] = [2., 2., 0.]
                self.use_path([[2., 2., 0.], [2. + .07 * gear, 2., 0.], [2. - gear, 2., 0.]])
                starting = self.command([0., 0.])
                self.assertEqual(starting['reference_motion']['section'], 0)
                self.assertEqual(starting['velocity'], [.10 * gear, 0.])
                self.fixture.feedback['pose'] = [2. + .04 * gear, 2., 0.]
                moving = 'reverse_motion_evidence' if gear < 0 else 'forward_motion_evidence'
                braking = self.command([.04 * gear, 0.], **{moving: True})
                self.assertEqual(braking['reference_motion']['section'], 0)
                self.assertEqual(braking['velocity'], [0., 0.])
                stopped = self.command([0., 0.])
                self.assertEqual(stopped['reference_motion']['section'], 1)

    def test_short_rotation_moves_or_requests_replan_at_rest(self):
        for angle in (.09, .009):
            with self.subTest(angle=angle):
                self.controller.clear()
                self.fixture.feedback['pose'] = [2., 2., 0.]
                self.use_path([[2., 2., 0.], [2., 2., angle], [3., 2., angle]])
                rotating = self.command([0., 0.])
                self.assertEqual(rotating['reference_motion']['section'], 0)
                if angle > .05:
                    self.assertEqual(rotating['velocity'], [0., .20])
                    self.fixture.feedback['pose'] = [2., 2., .06]
                    self.assertEqual(self.command([0., 0.])['reference_motion']['section'], 1)
                else:
                    self.assertEqual(rotating['velocity'], [0., 0.])
                    self.assertEqual(self.command([0., .02])['velocity'], [0., 0.])
                    self.assertEqual(self.command([0., 0.])['velocity'], [0., 0.])
                    fixture = self.fixture
                    blocked = self.controller.command(fixture.req, fixture.scene, fixture.feedback, fixture.reference,
                                                      now=10., clock_domain='synthetic')
                    self.assertEqual(blocked['reason'], 'reference_join_cusp_stalled_at_rest')
                    self.assertTrue(blocked['reference_replan_required'])

    def test_cusp_that_requires_an_unavailable_pivot_requests_replan(self):
        fixture = self.fixture
        motion = dict(self.controller.motion, allow_in_place_rotation=False, min_turning_radius_m=1.)
        self.controller = DwaController(fixture.cfg, motion, fixture.geometry)
        fixture.feedback['pose'] = [2., 2., -.144]
        self.use_path([[1.85, 2., 0.], [2.04, 2., 0.], [1., 2., 0.]])
        self.assertEqual(self.command([0., 0.])['velocity'], [0., 0.])
        blocked = self.controller.command(fixture.req, fixture.scene, fixture.feedback, fixture.reference,
                                          now=10., clock_domain='synthetic')
        self.assertEqual(blocked['reason'], 'reference_join_cusp_stalled_at_rest')
        self.assertTrue(blocked['reference_replan_required'])

    def test_cusp_alignment_requires_free_rotation_sweep(self):
        fixture = self.fixture
        fixture.feedback['pose'] = [2.02, 2.02, 0.]
        anchor = [2.02, 2.02, .144]
        self.use_path([advance(anchor, [-1., 0.], distance).tolist() for distance in (.18, -.04, .9)])
        self.assertEqual(self.command([0., 0.])['velocity'], [0., .20])
        clear_scene = fixture.scene
        cells = np.zeros((60, 60), np.int8)
        cells[17, 18] = 100
        fixture.scene = bundle(cells)
        blocked = self.controller.command(fixture.req, fixture.scene, fixture.feedback, fixture.reference,
                                          now=10., clock_domain='synthetic')
        self.assertEqual(blocked['reason'], 'reference_join_cusp_rotation_occupied')
        self.assertEqual(blocked['velocity'], [0., 0.])
        self.assertTrue(blocked['reference_replan_required'])
        fixture.scene = clear_scene
        self.assertEqual(self.command([0., 0.])['velocity'], [0., .20])

    def test_reverse_evidence_brakes_before_pivot(self):
        self.use_path([[2., 2., 0.], [2., 2., .5], [3., 2.5, .5]])
        braking = self.command([0., 0.], velocity_raw=[-.008, 0.], reverse_motion_evidence=True)
        self.assertTrue(braking['reference_motion']['rotation'])
        self.assertEqual(braking['sampling']['choices'], [[0., 0.]])
        ambiguous = self.command([0., 0.], velocity_raw=[-.008, 0.], stationary_evidence=STATIONARY_NOISE)
        self.assertIn([0., .20], ambiguous['sampling']['choices'])
        ready = self.command([0., 0.], velocity_raw=[-.002, 0.], stationary_evidence=STATIONARY_NOISE)
        self.assertTrue(ready['reference_motion']['rotation'])
        self.assertEqual(ready['velocity'][0], 0.)
        self.assertGreater(ready['velocity'][1], .20)

    def test_confirmed_reverse_uses_prediction_window_and_directional_acceleration(self):
        self.use_path([[2., 2., 0.], [.5, 2., 0.]])
        feedback = dict(velocity=[-.068, 0.], reverse_motion_evidence=True)
        result = self.command(**feedback)
        self.assertEqual(result['reference_motion']['direction'], -1)
        self.assertAlmostEqual(result['sampling']['reverse_reachable_low_mps'], -.078)
        self.assertAlmostEqual(result['sampling']['reverse_target_min_mps'], -.118)
        self.assertEqual(result['velocity'], [-.118, 0.])
        points = np.asarray(self.controller.result['trajectory']['points'])
        self.assertAlmostEqual(points[1, 1] - points[0, 1], -.1 * (.068 + .078) / 2)
        short = self.command(dt=.05, **feedback)
        self.assertAlmostEqual(short['sampling']['reverse_reachable_low_mps'], -.073)
        self.assertEqual(short['velocity'], result['velocity'])

        fixture = self.fixture
        gate = LocalSafety(fixture.geometry, self.controller.motion, .05, simulation=True)
        checked = gate.gate(result, fixture.req, fixture.scene, dict(fixture.feedback, **feedback),
                            now=10., clock_domain='synthetic', dt=.1)
        self.assertEqual(checked['state'], 'allowed', checked)
        self.assertEqual(checked['velocity'], [-.118, 0.])

        capped = self.command([-.27, 0.], reverse_motion_evidence=True)
        self.assertEqual(capped['sampling']['reverse_target_min_mps'], -.30)
        self.assertGreaterEqual(min(v for v, _ in capped['sampling']['choices']), -.30)

    def test_reverse_targets_require_matching_signed_motion_and_evidence(self):
        self.use_path([[2., 2., 0.], [.5, 2., 0.]])
        for feedback in (
            dict(velocity=[0., 0.], pending=[-.30, 0.], reverse_motion_evidence=True),
            dict(velocity=[-.068, 0.], velocity_raw=[0., 0.], reverse_motion_evidence=True),
            dict(velocity=[-.068, 0.]),
        ):
            with self.subTest(feedback=feedback):
                self.controller.previous = np.array([-.30, 0.])
                result = self.command(**feedback)
                self.assertIsNone(result['sampling']['reverse_target_min_mps'])
                self.assertGreaterEqual(min(v for v, _ in result['sampling']['choices']), -.10)

        for feedback in (
            dict(velocity=[-.068, 0.], pending=[.10, 0.]),
            dict(velocity=[-.068, 0.], forward_motion_evidence=True),
            dict(velocity=[-.068, 0.], velocity_raw=[.01, 0.]),
            dict(velocity=[.01, 0.], velocity_raw=[-.068, 0.]),
        ):
            with self.subTest(feedback=feedback):
                result = self.command(reverse_motion_evidence=True, **feedback)
                self.assertIsNone(result['sampling']['reverse_target_min_mps'])
                self.assertEqual(result['sampling']['choices'], [[0., 0.]])

    def test_reverse_start_distinguishes_stationary_noise_from_opposite_motion(self):
        self.use_path([[2., 2., -.22], [1., 2.22, -.22], [.5, 2.33, -.22]])
        creeping = self.command([.008, .012])
        self.assertEqual(creeping['sampling']['choices'], [[0., -.20], [0., 0.]])
        self.assertEqual(creeping['sampling']['initial'], [.008, .012])

        stationary = self.command([0., 0.], velocity_raw=[.008, .012],
                                  stationary_evidence=STATIONARY_NOISE, forward_start_evidence=True)
        self.assertIn([-.10, -.20], stationary['sampling']['choices'])
        self.assertIn([-.10, 0.], stationary['sampling']['choices'])
        self.assertEqual(stationary['sampling']['initial'], [.008, .012])
        self.assertIsNone(stationary['sampling']['reverse_target_min_mps'])

        for evidence in (dict(forward_motion_evidence=True), dict(pending=[.10, 0.])):
            blocked = self.command([.008, .012], **evidence)
            self.assertEqual(blocked['sampling']['choices'], [[0., 0.]])

    def test_confirmed_reverse_keeps_small_straight_tracking_corrections_at_zero(self):
        self.use_path([[2.1, 2.038, -.04], [.45, 2.104, -.04]])
        result = self.command([-.135, .002], reverse_motion_evidence=True)
        self.assertEqual(result['velocity'], [-.185, 0.])
        self.assertTrue(all(w == 0. for _, w in result['sampling']['choices']))

    def test_reverse_curve_adds_attainable_turn_and_keeps_continuity(self):
        angles = np.linspace(0., 1.2, 12)
        self.use_path(np.c_[2. - np.sin(angles), 1. + np.cos(angles), angles].tolist())
        result = self.command([-.06, .015], reverse_motion_evidence=True)
        sampling = result['sampling']
        self.assertIn([-.11, .20], sampling['choices'])
        self.assertIn([-.11, 0.], sampling['choices'])
        self.assertGreater(sampling['reverse_target_angular_range_rps'][1], .20)
        self.assertEqual(result['velocity'], [-.11, .20])
        points = np.asarray(self.controller.result['trajectory']['points'])
        angular_step = (.20 - .015) * (.07 - .06) / (.11 - .06)
        self.assertAlmostEqual(points[1, 3], .1 * (.015 + angular_step / 2))

        steady = self.command([-.06, .015], reverse_motion_evidence=True)
        sampling = steady['sampling']
        costs = {tuple(sampling['choices'][row['index']]): row['steering_continuity_cost']
                 for row in sampling['scores']}
        self.assertGreater(costs[(-.11, 0.)], 0.)
        self.assertEqual(costs[(-.11, .20)], 0.)
        self.assertEqual(costs[(0., 0.)], 0.)

        opposing_turn = self.command([-.06, -.015], reverse_motion_evidence=True)
        self.assertNotIn([-.11, .20], opposing_turn['sampling']['choices'])

        for previous in ([.11, .20], [-.11, -.20]):
            self.controller.previous = np.array(previous)
            result = self.command([-.06, .015], reverse_motion_evidence=True)
            self.assertTrue(all(row['steering_continuity_cost'] == 0. for row in result['sampling']['scores']))

    def test_reverse_target_obeys_end_braking_and_sweep(self):
        self.use_path([[2., 2., 0.], [.5, 2., 0.]])
        original = self.controller.sweep.check

        def check(grid, geometry, poses, *args, **kwargs):
            if np.min(poses[:, 0]) < 1.9545:
                return dict(status='occupied')
            return original(grid, geometry, poses, *args, **kwargs)

        with patch.object(self.controller.sweep, 'check', side_effect=check):
            result = self.command([-.068, 0.], reverse_motion_evidence=True)
        self.assertIn([-.118, 0.], result['sampling']['choices'])
        self.assertEqual(result['velocity'], [-.10, 0.])
        self.assertEqual(result['rejections'], {'sweep_occupied': 1})

        tolerance = self.controller.goal_settings['goal_position_tolerance_m']
        self.use_path([[2., 2., 0.], [2. - tolerance - .08, 2., 0.]])
        capped = self.command([-.068, 0.], reverse_motion_evidence=True)
        self.assertAlmostEqual(capped['sampling']['reverse_target_min_mps'], -.10)
        self.use_path([[2., 2., 0.], [2. - tolerance + .001, 2., 0.]])
        braking = self.command([-.068, 0.], reverse_motion_evidence=True)
        self.assertTrue(braking['approach_brake'])
        self.assertEqual(braking['sampling']['choices'], [[0., 0.]])


if __name__ == '__main__':
    unittest.main()
