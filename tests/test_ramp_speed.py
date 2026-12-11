"""Exercise map ramp speed limits through the DWA command interface."""
import unittest

import numpy as np

from navigation.control.dwa import DwaController, load_config
from navigation.kinematics import advance, ramp_path, velocity_step
from navigation.planning.continuity import reference_envelope
from navigation.safety.config import load_safety_config
from perception.detection_tracking.inference.ramp_rails import RampRailFilter
from perception.environment.context import fingerprint
from perception.environment.layers import load_config as environment_config
from perception.environment.scene import assemble_scene
from tests.navigation_fixtures import asset, dwa_inputs, grid


CLOCK = 'synthetic'
MAP_OFFSET = np.array([.5, .3])
RAMP = np.array([[2.6, 1.6], [3.5, 1.6], [3.5, 2.4], [2.6, 2.4]])
LIMIT = load_safety_config()['ramp_speed_mps']
DT = .1


class RampSpeedTests(unittest.TestCase):
    def setUp(self):
        self.inputs = dwa_inputs()
        self.motion = dict(self.inputs.motion, max_forward_mps=.8, max_reverse_mps=.8)
        self.settings = dict(load_config(), max_compute_s=1., certification_budget_s=.8,
                             reference_max_age_s=10.)
        self.asset = asset()
        self.asset.ramp_polygons = (RAMP + MAP_OFFSET,)
        self.asset.surveyed_slopes = (dict(polygon_xy=(RAMP + MAP_OFFSET).tolist(), gradient=[.06, 0.]),)
        self.flat = asset()

    def scene(self, pose, stamp, *, associated=True, association_age=.1):
        snapshot = grid()
        snapshot.metadata['stamp_s'] = stamp
        snapshot.metadata['world_from_lidar'][0][3] = pose[0]
        snapshot.metadata['world_from_lidar'][1][3] = pose[1]
        transform = np.eye(4)
        transform[:2, 3] = MAP_OFFSET
        snapshot.metadata['association'] = dict(
            valid=associated, map_id='map-a', map_frame='map', local_frame='odom',
            local_session_id='test', local_generation=0, stamp_s=stamp,
            measurement_stamp_s=stamp-association_age, map_from_local=transform.tolist(),
            association_session='association', association_generation=0)
        return assemble_scene(snapshot, clock_domain=CLOCK, settings=environment_config()['scene'])

    def controller(self, source, motion=None):
        return DwaController(self.inputs.cfg, self.motion if motion is None else motion,
                             self.inputs.geometry, asset=source, settings=self.settings)

    def request_and_reference(self, scene, pose, gear, source, *, mapped=False):
        start = np.array(pose)
        goal = np.array([5.2 if gear > 0 else .8, pose[1], 0.])
        request = dict(self.inputs.req, goal_behavior='pass_through')
        if mapped:
            start[:2] += MAP_OFFSET
            goal[:2] += MAP_OFFSET
            request.update(mode='mapped', frame_id='map')
        request['goal'] = goal.tolist()
        result = dict(status='path_found', request=request, path=[start.tolist(), goal.tolist()],
                      frame_id=request['frame_id'],
                      input_binding=dict(as_of=scene.record['as_of'], clock_domain=CLOCK))
        result['result_binding'] = fingerprint(result)
        return request, reference_envelope(result, request, scene, source)

    def issue(self, controller, scene, pose, signed_speed, request, reference, *, pending=None):
        stamp = scene.record['as_of']
        signed_speed = float(signed_speed)
        feedback = dict(self.inputs.feedback, pose=list(pose), velocity=[signed_speed, 0.],
                        stamp_s=stamp, forward_motion_evidence=signed_speed > 0.,
                        reverse_motion_evidence=signed_speed < 0.)
        return controller.command(request, scene, feedback, reference, now=stamp,
                                  clock_domain=CLOCK, dt=DT, pending=pending)

    def command(self, x, gear, speed, *, source, y=2., associated=True,
                association_age=.1, mapped=False, motion=None):
        pose = [x, y, 0.]
        scene = self.scene(pose, 10., associated=associated, association_age=association_age)
        controller = self.controller(source, motion)
        request, reference = self.request_and_reference(scene, pose, gear, source, mapped=mapped)
        packet = self.issue(controller, scene, pose, gear * speed, request, reference)
        return controller, packet

    def speed(self, packet, gear):
        self.assertEqual(packet['status'], 'candidate', packet)
        return gear * packet['velocity'][0]

    def test_approach_limit_starts_before_footprint_entry_from_either_end(self):
        for gear, far, near in ((1, 1.2, 2.30), (-1, 4.9, 3.80)):
            with self.subTest(gear=gear):
                _, far_flat = self.command(far, gear, .65, source=self.flat)
                _, far_ramp = self.command(far, gear, .65, source=self.asset)
                self.assertEqual(far_ramp['velocity'], far_flat['velocity'])
                _, near_flat = self.command(near, gear, .65, source=self.flat)
                _, near_ramp = self.command(near, gear, .65, source=self.asset)
                self.assertGreater(self.speed(near_flat, gear), LIMIT)
                self.assertLess(self.speed(near_ramp, gear), self.speed(near_flat, gear))

    def test_forward_restart_on_ramp_uses_minimum_command(self):
        _, packet = self.command(3., 1, 0., source=self.asset)
        self.assertGreaterEqual(self.speed(packet, 1), .30)
        self.assertEqual(packet['ramp_speed']['start_minimum_mps'], .30)
        _, flat = self.command(3., 1, 0., source=self.flat)
        self.assertLess(self.speed(flat, 1), .30)
        self.asset.surveyed_slopes[0]['gradient'] = [-.06, 0.]
        _, downhill = self.command(3., 1, 0., source=self.asset)
        self.assertLess(self.speed(downhill, 1), .30)
        self.assertNotIn('start_minimum_mps', downhill['ramp_speed'])

    def test_ramp_restart_respects_lower_vehicle_limit(self):
        _, packet = self.command(3., 1, 0., source=self.asset,
                                 motion=dict(self.motion, max_forward_mps=.2))
        self.assertLessEqual(self.speed(packet, 1), .2)
        self.assertNotIn('start_minimum_mps', packet['ramp_speed'])

    def test_ramp_side_detection_uses_scan_support_even_when_box_overlaps_ramp(self):
        self.asset.ramp_polygons = (np.array([[1., 2.], [5., 2.], [5., 3.], [1., 3.]]),)
        snapshot = self.asset.snapshot
        snapshot.metadata.update(origin_xy=[0., 0.], resolution=.1)
        snapshot.layers['ground_z'] = np.zeros((64, 64), dtype=np.float32)
        filter_ = RampRailFilter(self.asset, .5)
        association = dict(valid=True, map_id=snapshot.metadata['map_id'],
                           map_frame=snapshot.metadata['frame_id'], local_session_id='test',
                           local_generation=0, local_frame='odom', stamp_s=10., measurement_stamp_s=9.9,
                           map_from_local=np.eye(4).tolist())
        row = dict(session_id='test', generation=0, frame_id='odom')
        boxes = np.array([
            [2., 1.95, .8, .5, .6, 1.6, 0., .8],  # rail and one stray return on the ramp
            [3., 1.95, .8, .5, .6, 1.6, 0., .8],  # rail alongside separate upright returns
            [4., 1.95, .8, .5, .6, 1.6, 0., .8],  # insufficient scan support
            [5.15, 1.95, .8, .5, .6, 1.6, 0., .8],  # rail extends beyond ramp endpoint
        ])
        def rail(x, count):
            return np.column_stack((x+np.linspace(-.07, .07, count), np.full(count, 1.86),
                                    np.linspace(.66, .70, count)))

        points = np.vstack([rail(2., 30), [2., 2.13, .8],
                            rail(3., 30), [3., 2.15, .82], [3., 2.15, 1.26],
                            rail(4., 5), rail(5.15, 30)])
        np.testing.assert_array_equal(filter_.mask(boxes, np.eye(4), association, row, 10., points),
                                      [False, True, True, False])
        stale = dict(association, measurement_stamp_s=9.)
        self.assertTrue(filter_.mask(boxes, np.eye(4), stale, row, 10., points).all())

    def test_contact_limits_both_gears_until_the_entire_footprint_leaves(self):
        for gear, entry, rear_overlap, clear in ((1, 2.45, 3.65, 4.25), (-1, 3.65, 2.45, 1.85)):
            for x in (entry, 3., rear_overlap):
                with self.subTest(gear=gear, x=x):
                    _, packet = self.command(x, gear, LIMIT, source=self.asset)
                    self.assertGreater(self.speed(packet, gear), 0.)
                    self.assertLessEqual(self.speed(packet, gear), LIMIT + 1e-10)
            with self.subTest(gear=gear, x=clear):
                _, packet = self.command(clear, gear, LIMIT, source=self.asset)
                self.assertGreater(self.speed(packet, gear), LIMIT)

    def test_mapped_request_respects_ramp_limit_and_lower_motion_profile(self):
        for gear in (-1, 1):
            with self.subTest(gear=gear):
                _, capped = self.command(3., gear, LIMIT, source=self.asset, mapped=True)
                self.assertGreater(self.speed(capped, gear), 0.)
                self.assertLessEqual(self.speed(capped, gear), LIMIT + 1e-10)

                motion = dict(self.motion, max_forward_mps=.27, max_reverse_mps=.27)
                _, packet = self.command(3., gear, .27, source=self.asset, mapped=True, motion=motion)
                self.assertGreater(self.speed(packet, gear), 0.)
                self.assertLessEqual(self.speed(packet, gear), .27 + 1e-10)

    def test_measured_overspeed_remains_the_initial_prediction_state(self):
        for gear in (-1, 1):
            with self.subTest(gear=gear):
                measured = gear * .62
                controller, packet = self.command(3., gear, abs(measured), source=self.asset)
                self.assertLessEqual(abs(self.speed(packet, gear)), LIMIT + 1e-10)
                actual = np.asarray(controller.result['trajectory']['points'])
                expected, _ = ramp_path(actual[0, 1:], [measured, 0.], packet['velocity'],
                                        self.motion, actual[1, 0], actual[1, 0], timed=True)
                np.testing.assert_allclose(actual[1], expected[-1], atol=1e-10)
                self.assertGreater(gear * (actual[1, 1] - actual[0, 1]), LIMIT * actual[1, 0])

    def test_local_request_without_current_map_association_cannot_move_with_ramps(self):
        for available, age in ((False, .1), (True, 10.)):
            with self.subTest(available=available, age=age):
                options = dict(associated=available, association_age=age)
                _, unconstrained = self.command(3., 1, .65, source=self.flat, **options)
                self.assertGreater(self.speed(unconstrained, 1), LIMIT)
                _, packet = self.command(3., 1, .65, source=self.asset, **options)
                self.assertNotEqual(packet['status'], 'candidate', packet)
                self.assertEqual(packet['velocity'], [0., 0.])

    def test_path_alongside_the_ramp_retains_normal_speed(self):
        _, flat_packet = self.command(3., 1, .65, source=self.flat, y=3.6)
        _, ramp_packet = self.command(3., 1, .65, source=self.asset, y=3.6)
        self.assertGreater(self.speed(ramp_packet, 1), LIMIT)
        self.assertEqual(ramp_packet['velocity'], flat_packet['velocity'])

    def test_feedback_loop_can_cross_the_ramp_with_one_cycle_command_delay(self):
        for gear, start, exit_position in ((1, 1.3, 4.05), (-1, 4.85, 2.05)):
            with self.subTest(gear=gear):
                controller = self.controller(self.asset)
                pose = np.array([start, 2., 0.])
                velocity = pending = np.array([gear * .72, 0.])
                scene = self.scene(pose, 10.)
                request, reference = self.request_and_reference(scene, pose, gear, self.asset)
                crossed = False
                for cycle in range(90):
                    scene = self.scene(pose, 10. + cycle * DT)
                    packet = self.issue(controller, scene, pose, velocity[0], request, reference, pending=pending)
                    self.assertEqual(packet['status'], 'candidate', packet)
                    # Integrate the prior cycle's command, sampling contact during this interval.
                    step = DT / 4.
                    for _ in range(4):
                        after = velocity_step(velocity, pending, self.motion, step)
                        pose = advance(pose, (velocity + after) / 2., step)
                        velocity = after
                        footprint = self.inputs.geometry.polygon(pose)
                        if footprint[:, 0].max() >= RAMP[:, 0].min() and footprint[:, 0].min() <= RAMP[:, 0].max():
                            crossed = True
                            self.assertLessEqual(abs(velocity[0]), LIMIT + 1e-10, (cycle, pose, velocity))
                    pending = np.asarray(packet['velocity'])
                    if gear * (pose[0] - exit_position) >= 0. and abs(velocity[0]) > LIMIT:
                        break
                self.assertTrue(crossed)
                self.assertGreaterEqual(gear * (pose[0] - exit_position), 0.)
                self.assertGreater(abs(velocity[0]), LIMIT)


if __name__ == '__main__':
    unittest.main()
