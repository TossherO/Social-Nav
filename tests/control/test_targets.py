import unittest
from unittest.mock import patch

import numpy as np

from navigation.control.dwa import DwaController
from navigation.control.shadow import observed_feedback
from navigation.kinematics import advance
from navigation.planning.continuity import reference_envelope
from navigation.safety.guard import LocalSafety
from perception.environment.context import fingerprint

from tests.fixtures.navigation import bundle, dwa_fixture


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

    def test_aligned_stop_uses_body_position_outside_motion_center_tolerance(self):
        from navigation.planning.footprint import VehicleGeometry
        f = self.fixture
        body = VehicleGeometry(f.geometry.footprint, np.eye(4), source='fixture', motion_center_xy_m=(-.083, .03))
        self.controller = DwaController(f.cfg, self.controller.motion, body)
        goal = [2.082, 2., .10]
        path = body.motion_frame.from_base([[1.9, 2., 0.], goal])
        self.assertLess(np.linalg.norm(path[-1,:2] - body.motion_frame.from_base(f.feedback['pose'])[:2]), .08)
        f.req.update(goal=goal)
        result = dict(status='path_found', request=f.req, path=path.tolist(), frame_id=f.req['frame_id'],
                      reference_point='motion_center', motion_center_xy_m=body.motion_center_xy_m.tolist(),
                      input_binding=dict(as_of=10., clock_domain='synthetic'))
        result['result_binding'] = fingerprint(result)
        f.reference = reference_envelope(result, f.req, f.scene, None)
        proposal = self.command([0., 0.])
        self.assertFalse(proposal['approach_brake'])
        self.assertGreater(proposal['velocity'][0], 0.)

    def test_rotation_tracks_decreasing_speed_before_stopping(self):
        self.controller.motion['max_angular_deceleration_rps2'] = 1.
        self.use_path([[2., 2., 0.], [2., 2., .49]])
        proposal = self.command([0., .635])
        self.assertFalse(proposal['approach_brake'])
        self.assertGreater(proposal['velocity'][1], 0.)
        self.assertLess(proposal['velocity'][1], .635)

    def test_half_turn_respects_planned_side_with_entry_error(self):
        self.use_path([[2., 2., -.06], [2., 2., -3.19]])
        self.assertLess(self.command([0., 0.])['velocity'][1], 0.)

    def test_gear_change_aligns_before_committing_to_outgoing_translation(self):
        self.use_path([[2.2, 2., 0.], [2., 2., 0.], [3., 2., 0.]])
        self.fixture.feedback['pose'] = [2.03, 2., .49]
        turn = self.command([0., 0.])
        self.assertEqual(turn['reference_motion']['section'], 0)
        self.assertLess(turn['velocity'][1], 0.)
        self.fixture.feedback['pose'] = [2.03, 2., .05]
        drive = self.command([0., 0.])
        self.assertEqual(drive['reference_motion']['section'], 1)
        self.assertGreater(drive['velocity'][0], 0.)

    def test_detour_projects_on_active_translation_and_preserves_progress_outside_corridor(self):
        self.use_path([[x, 2., 0.] for x in (1.8, 1.9, 2., 2.5, 3., 4.)])
        self.command([.3, 0.])
        for y in (2.13, 2.32):
            self.controller._people_plan = ((self.fixture.reference['context_binding'], 0), .45, 10.)
            self.fixture.feedback['pose'] = [2.25, y, 0.]
            proposal = self.command([.3, 0.])
            self.assertEqual(proposal['reference_join'], 'timed_people_detour')
            self.assertEqual(proposal.get('verified_path_index'), 2 if y < 2.25 else None)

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

    def test_rolling_turn_builds_from_minimum_and_unwinds_before_the_straight(self):
        motion = dict(self.controller.motion, max_forward_mps=.80, max_angular_acceleration_rps2=.40,
                      max_angular_deceleration_rps2=1., max_forward_deceleration_mps2=1.,
                      max_reverse_deceleration_mps2=.50)
        self.controller = DwaController(self.fixture.cfg, motion, self.fixture.geometry)
        self.fixture.req['goal_behavior'] = 'pass_through'
        for sign in (-1, 1):
            for angle, length, rate in ((.6, .75, 0.), (.6, .75, .25), (.10, .40, .34)):
                with self.subTest(sign=sign, rate=rate):
                    self.controller.clear()
                    path = [np.array([2., 2., 0.])]
                    for _ in range(10):
                        path.append(advance(path[-1], [1., sign * angle / length], length / 10))
                    path.append(advance(path[-1], [1., 0.], 1.5))
                    self.use_path(np.asarray(path).tolist())
                    self.controller.previous = np.array([.76, sign * rate])
                    result = self.command([.76, sign * rate], forward_motion_evidence=True)
                    v, w = result['velocity']
                    self.assertGreater(v, .1)
                    if angle == .10:
                        self.assertEqual(w, 0.)
                    else:
                        self.assertGreater(sign * w, rate)
                        self.assertLessEqual(sign * w, max(.2, rate + .04) + 1e-9)

    def test_turning_window_leaves_room_to_unwind_and_steer_either_way(self):
        self.fixture.req['goal_behavior'] = 'pass_through'
        for sign in (-1., 1.):
            with self.subTest(sign=sign):
                self.controller.clear()
                path = [np.array([2., 2., 0.]), np.array([2.03, 2., 0.])]
                for _ in range(10):
                    path.append(advance(path[-1], [1., sign * .87], .06))
                path.append(advance(path[-1], [1., 0.], 1.5))
                self.use_path(np.asarray(path).tolist())
                result = self.command([.3, sign * .36], forward_motion_evidence=True)
                choices = np.asarray(result['sampling']['choices'])
                moving = choices[choices[:, 0] > 0.]
                self.assertEqual(set(np.sign(moving[:, 1])), {-1., 0., 1.})
                self.assertTrue(np.any((moving[:, 0] < .3) & (moving[:, 1] == 0.)))
                self.assertTrue(np.any((moving[:, 0] > .3) & (sign * moving[:, 1] > 0.)))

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

    def test_unexecuted_proposals_and_fresh_zero_cannot_raise_target(self):
        for velocity in ([0., 0.], [.06, 0.]):
            for _ in range(3):
                self.controller.previous = np.array([.4, 0.])
                result = self.command(velocity)
                self.assertIsNone(result['sampling']['forward_target_max_mps'])
                self.assertLessEqual(max(v for v, _ in result['sampling']['choices']), .10)
        zero = self.command([0., 0.], forward_motion_evidence=True)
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
        # The velocity grid now includes intermediate speeds above .12.
        self.assertEqual(set(result['rejections']), {'sweep_occupied'})
        self.assertEqual(result['rejections']['sweep_occupied'], result['certification_attempts'] - 1)
        self.assertGreaterEqual(result['rejections']['sweep_occupied'], 1)

    def test_near_tie_checks_straight_first_but_keeps_turn_if_braking_is_blocked(self):
        self.use_path([[2., 2., 0.], [5., 2., 0.]])
        gain = self.controller.settings['transit_turn_min_gain']

        def scores(poses, indices, commands, *args, **kwargs):
            v, w = commands.T
            costs = np.where(np.isclose(v, .35), np.where(w > 0., 0., gain / 2), 1.)
            return costs, None

        with patch('navigation.control.dwa.Transit.scores', side_effect=scores), \
                patch('navigation.control.dwa._ControlStep.braking_clearance', side_effect=['occupied', 'free']) as brake:
            result = self.command([.45, 0.], forward_motion_evidence=True)
        np.testing.assert_allclose(brake.call_args_list[0].args[0], [.35, 0.])
        np.testing.assert_allclose(result['velocity'], [.35, .20])
        self.assertEqual(result['rejections']['braking_sweep_occupied'], 1)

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
        self.command([.12, 0.], forward_motion_evidence=True)
        resumed = self.command(feedback, bounded_reverse_travel_m=.008, reverse_motion_evidence=True)
        self.assertEqual(resumed['sampling']['initial'], feedback)
        self.assertIn([.10, 0.], resumed['sampling']['choices'])
        blocked = self.command(feedback, bounded_reverse_travel_m=.021, reverse_motion_evidence=True)
        self.assertEqual(blocked['sampling']['choices'], [[0., 0.]])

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

    def test_confirmed_translation_holds_gear_change_but_allows_bounded_pivot(self):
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
                self.assertIn([0., .20], moving['sampling']['choices'])
                pending = self.command([0., 0.], pending=[.10 * gear, 0.])
                self.assertEqual(pending['sampling']['choices'], [[0., 0.]])
                stopped = self.command([0., 0.], recent_longitudinal_direction=gear)
                self.assertIn([0., .20], stopped['sampling']['choices'])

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

    def test_cusp_alignment_requires_free_rotation_sweep(self):
        fixture = self.fixture
        fixture.feedback['pose'] = [2.02, 2.02, 0.]
        anchor = [2.02, 2.02, .144]
        self.use_path([advance(anchor, [-1., 0.], distance).tolist() for distance in (.18, -.04, .9)],
                      rolling_prefetched_waypoint_index=1)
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

    def test_offset_before_final_pivot_keeps_translation_available(self):
        self.use_path([[1.8, 2.15, 0.], [2.10, 2.15, 0.], [2.10, 2.15, 2.8]])
        result = self.command([0., 0.])
        self.assertTrue(result['reference_motion']['stop_at_cusp'])
        self.assertFalse(result['minimum_command_blocked'])
        self.assertTrue(any(v >= .10 for v, _ in result['sampling']['choices']))

    def test_pivot_bounds_residual_travel_instead_of_requiring_zero_drift(self):
        self.use_path([[2., 2., 0.], [2., 2., .5], [3., 2.5, .5]])
        braking = self.command([-.30, 0.], reverse_motion_evidence=True)
        self.assertTrue(braking['reference_motion']['rotation'])
        self.assertEqual(braking['sampling']['choices'], [[0., 0.]])
        turning = self.command([-.084, .35], reverse_motion_evidence=True)
        self.assertGreater(turning['velocity'][1], 0.)
        self.assertEqual(turning['velocity'][0], 0.)
        ambiguous = self.command([0., 0.], velocity_raw=[-.008, 0.], stationary_evidence=STATIONARY_NOISE)
        self.assertIn([0., .20], ambiguous['sampling']['choices'])
        ready = self.command([0., 0.], velocity_raw=[-.002, 0.], stationary_evidence=STATIONARY_NOISE)
        self.assertTrue(ready['reference_motion']['rotation'])
        self.assertEqual(ready['velocity'][0], 0.)
        self.assertGreater(ready['velocity'][1], .20)

    def test_reverse_targets_require_matching_signed_motion_and_evidence(self):
        self.use_path([[2., 2., 0.], [.5, 2., 0.]])
        for feedback in (
            dict(velocity=[0., 0.], reverse_motion_evidence=True),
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
            # Both short arcs fit. Only the slower target can also brake to rest.
            if np.min(poses[:, 0]) < 1.945:
                return dict(status='occupied')
            return original(grid, geometry, poses, *args, **kwargs)

        with patch.object(self.controller.sweep, 'check', side_effect=check):
            result = self.command([-.068, 0.], reverse_motion_evidence=True)
        self.assertIn([-.118, 0.], result['sampling']['choices'])
        self.assertEqual(result['velocity'], [-.10, 0.])
        self.assertEqual(result['rejections'], {'braking_sweep_occupied': 1})

        tolerance = self.controller.goal_settings['goal_position_tolerance_m']
        remaining = .10 * (self.controller.safety_settings['braking_response_s'] + .1)
        self.use_path([[2., 2., 0.], [2. - tolerance - remaining, 2., 0.]])
        capped = self.command([-.068, 0.], reverse_motion_evidence=True)
        self.assertAlmostEqual(capped['sampling']['reverse_target_min_mps'], -.10)
        self.use_path([[2., 2., 0.], [2. - tolerance + .001, 2., 0.]])
        braking = self.command([-.068, 0.], reverse_motion_evidence=True)
        self.assertTrue(braking['approach_brake'])
        self.assertEqual(braking['sampling']['choices'], [[0., 0.]])
