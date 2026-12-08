"""Mapped velocity tests use sealed navigation scenes and independent localization."""
import copy
import json
from pathlib import Path
import struct
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from navigation.control.chassis import DriveState
from navigation.control.chassis_protocol import FeedbackFrames, encode_command_units
from navigation.control.commissioning import CommissioningPlan, ramp_duration
from navigation.control.shadow import DwaShadowController
from navigation.control.vehicle import load_vehicle_profile
from navigation.planning.motion import load_motion_config
from navigation.safety.shadow import ShadowSafety, _association_remaining, chassis_authorization
from perception.environment.layers import GridSnapshot, load_config
from perception.environment.scene import assemble_scene
from runtime.__main__ import _runtime_inputs, parser
from runtime.command import CommandInbox, send_request
from runtime.control import ControlLoop
from runtime.session import CommissioningStartCheck, InteractiveSession
from tests.chassis_fixtures import frame
from tests.navigation_fixtures import mapped_scan, request, shadow_inputs, surveyed_asset


class MappedCommissioningTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixture = shadow_inputs()
        fixture.geometry.assumed = False
        fixture.motion.update(parameters_assumed=False,
                              execution_max_longitudinal_speed_mps=fixture.motion['max_forward_mps'],
                              execution_max_angular_rps=fixture.motion['max_angular_rps'])
        self.settings = load_config()
        self.asset = surveyed_asset()
        self.rows = [dict(row, source='roll_fast_lio', status='PRIOR_ASSOCIATED',
                          has_map_pose=True, map_frame='map', map_revision=0) for row in fixture.rows]
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.output = Path(self.folder.name)
        self.plan = CommissioningPlan(self.output/'plan.json', 'f'*32, .05, 0., 2., .3, .3, None)
        self.goal = request('local', task_id=self.plan.goal_id, request_id=self.plan.goal_id, goal_revision=1,
                            local_identity=['test', 0, 'odom'], goal=[2.1, 2., 0.])

    def scene(self, *, fuse=True, contribution=True, occupied=False, measured=9.9, association_generation=0,
              obstacle=None, resolution=.1):
        cells = np.zeros((60, 60), np.int8)
        if contribution:
            cells[18:23, 18:23] = -1
        if occupied:
            cells[20, 20] = 100
        if obstacle is not None:
            cells[obstacle] = 100
        config = dict(self.settings, resolution=resolution, window_m=8. if resolution == .2 else 4.)
        raw = mapped_scan(self.asset, config=config, cells=cells, measured=measured,
                          association=dict(association_generation=association_generation))
        if not fuse:
            meta = {key: value for key, value in raw.metadata.items() if key != 'navigation_fusion'}
            raw = GridSnapshot(meta, dict(occupancy=raw.layers['occupancy']))
        return assemble_scene(raw, clock_domain='runtime_live', settings=self.settings['scene'])

    def test_session_reports_live_fused_contact_and_reuses_the_verified_grid(self):
        fixture = self.fixture
        start_check = CommissioningStartCheck(self.plan, self.asset, fixture.geometry, fixture.motion, fixture.config)
        session = InteractiveSession(live=True, safety=Mock(), output=self.output, execute=True,
                                     commissioning=start_check)
        scene = self.scene()
        row = self.rows[-1]
        now = time.monotonic()
        session.publish_observation(scene, row, commissioning_clock=(10., now))
        with patch.object(type(scene), 'verify', autospec=True, side_effect=type(scene).verify) as verify:
            start = session.handle('session_status', {})['commissioning_start']
            self.assertTrue(start['ready'], start)
            self.assertEqual(start['footprint_status'], 'free')
            self.assertEqual(start['local_identity'], ['test', 0, 'odom'])
            session.require_commissioning_start(self.goal)
            verify.assert_called_once_with(scene)
        observed = self.scene(contribution=False)
        session.publish_observation(observed, row, commissioning_clock=(10., time.monotonic()))
        self.assertTrue(session.handle('session_status', {})['commissioning_start']['ready'])
        # Even a retrospective grid whose survey predates this scan is replay-only.
        from navigation.control.commissioning import grid_map_status
        replay_grid = self.scene(contribution=False).geometry
        replay_grid.metadata['navigation_fusion']['replay_fixed_map'] = True
        self.assertEqual(grid_map_status(replay_grid, self.asset, 10.), 'commissioning_fusion_unavailable')
        bad_floor = self.scene(contribution=False)
        bad_floor.geometry.metadata['navigation_fusion']['projected_floor_z'] += .15
        for grid, state, source, reason in (
            (self.scene(fuse=False), row, 10., 'commissioning_fusion_unavailable'),
            (bad_floor, row, 10., 'commissioning_fusion_unavailable'),
            (self.scene(occupied=True), row, 10., 'motion_sweep_occupied'),
            (scene, dict(row, has_map_pose=False), 10., 'commissioning_localization_unavailable'),
            (scene, dict(row, map_revision=1), 10., 'commissioning_localization_unavailable'),
            (scene, row, 10.51, 'commissioning_map_association_unavailable'),
            (scene, row, 10.61, 'commissioning_scene_invalid_or_stale'),
        ):
            with self.subTest(reason=reason):
                session.publish_observation(grid, state, commissioning_clock=(source, time.monotonic()))
                start = session.handle('session_status', {})['commissioning_start']
                self.assertEqual((start['ready'], start['reason']), (False, reason))

    def test_commissioning_grid_checks_asset_and_projection_before_authorization(self):
        from navigation.control.commissioning import grid_map_status

        source = self.scene().geometry
        self.assertIsNone(grid_map_status(source, self.asset, 10.))
        future_survey = surveyed_asset(survey_stamp=11.)
        self.assertEqual(grid_map_status(source, future_survey, 10.), 'commissioning_fusion_unavailable')
        future_floor = copy.deepcopy(source)
        future_floor.metadata['navigation_fusion']['static_map'] = future_survey.manifest
        self.assertEqual(grid_map_status(future_floor, future_survey, 10.), 'commissioning_fusion_unavailable')
        incorrect = copy.deepcopy(source)
        incorrect.layers['navigation_source_stamp'][20,20] = 9.
        self.assertEqual(grid_map_status(incorrect, self.asset, 10.), 'commissioning_fusion_unavailable')
        wrong_pose = copy.deepcopy(source)
        wrong_pose.metadata['world_from_lidar'][2][2] = 0.
        self.assertEqual(grid_map_status(wrong_pose, self.asset, 10.), 'commissioning_fusion_unavailable')
        self.assertEqual(grid_map_status(source, self.asset, 9.99), 'commissioning_map_association_unavailable')

    def test_commissioning_requires_surveyed_floor_at_or_before_the_scan(self):
        from navigation.control.commissioning import grid_map_status, map_status

        config = dict(self.settings,window_m=4.)
        heights = np.full((60,60),-.85,np.float32)
        heights[:,27:] = -.83
        for case, survey_time, reason in (('manual_only',np.nan,'commissioning_fusion_unavailable'),
                                          ('future_survey',10.01,'commissioning_fusion_unavailable'),
                                          ('mixed_floor',10.,None)):
            with self.subTest(case=case):
                manual = np.zeros(heights.shape,bool)
                manual[12:29,12:29 if case == 'manual_only' else 27] = True
                dates = np.ones(heights.shape)
                dates[12:29,27:29] = survey_time
                dates[manual] = np.nan
                asset = surveyed_asset(ground_z=heights,survey_stamp=dates,manual_free=manual)
                raw = mapped_scan(asset,config=config)
                current = assemble_scene(raw,clock_domain='runtime_live',settings=config['scene'])
                # The regular navigation reference can use the approved manual
                # floor and its projected median differs from the surveyed strip.
                self.assertAlmostEqual(raw.metadata['navigation_fusion']['projected_floor_z'],-.85)
                current.verify_navigation(asset=asset,check_asset=True)
                self.assertEqual(grid_map_status(raw,asset,10.02),reason)
                self.assertEqual(map_status(current,asset,10.02),reason)

    def test_independent_safety_latches_loss_after_a_valid_gate(self):
        fixture = self.fixture
        scene = self.scene(contribution=False)
        start = time.monotonic() - .03
        for name, value in (('pulse.json', dict(start_mono=start, deadline_mono=start + self.plan.window_s)),
                            ('lease.json', dict(mono=start))):
            (self.output/name).write_text(json.dumps(dict(token=self.plan.token, **value)))
        controller = DwaShadowController(fixture.config, fixture.motion, fixture.geometry, asset=self.asset,
                                         execution=True, commissioning=self.plan)
        safety = ShadowSafety(fixture.config, fixture.motion, fixture.geometry, clock_domain='runtime_live',
                              asset=self.asset, execution=True, commissioning=self.plan)
        packet = controller.step(self.goal, scene, self.rows, None, now=10., clock_domain='runtime_live')
        safety.push_grid(scene.geometry)
        safety.push_record(scene.record)
        for row in self.rows:
            safety.push_state(row)
        safety.command('goal', self.goal)
        safety.push_packet(packet)
        valid = safety.tick(10.01, clock_now=lambda: 10.01)
        self.assertEqual(valid['state'], 'allowed', valid)
        self.assertTrue(valid['completion_freshness_checked'])
        self.assertAlmostEqual(valid['remaining_association_validity_s'], .49)
        with self.assertRaisesRegex(ValueError, 'association_expired'):
            _association_remaining(scene, 10.51)
        with self.assertRaisesRegex(ValueError, 'association_expired'):
            _association_remaining(scene, 10.51, required=True)

        loss = dict(self.rows[-1], stamp_s=10.01, status='LOCAL_ONLY', has_map_pose=False)
        safety.push_state(loss)
        safety.push_state(dict(self.rows[-1], stamp_s=10.02))
        stopped = safety.tick(10.03, clock_now=lambda: 10.03)
        self.assertTrue(safety.commissioning_window.stopped)
        self.assertEqual(stopped['state'], 'stop_request', stopped)

    def test_high_speed_segments_reach_the_serial_boundary_after_independent_safety(self):
        vehicle_path = Path(__file__).resolve().parents[1] / 'configs/wheelchair_vehicle.yaml'
        motion = dict(load_motion_config(profile='trial'),
                      max_forward_mps=1.2, max_reverse_mps=.4, max_angular_rps=1.)
        geometry, motion, vehicle = load_vehicle_profile(vehicle_path, motion, require_execution=True,
                                                         commissioning=True)
        vehicle_limits = vehicle['measured_limits']
        planning = self.fixture.config
        clock = 'runtime_live'
        resolution = .2
        self.asset = surveyed_asset(resolution=resolution)
        for token, (linear, angular) in zip('123', ((1.2, 0.), (-.4, 0.), (0., 1.))):
            with self.subTest(target=(linear, angular)):
                folder = self.output / token
                folder.mkdir()
                ramp = ramp_duration(linear, angular, 1., 1.)
                path = folder / 'request.json'
                path.write_text(json.dumps(dict(token=token*32, linear_mps=linear, angular_rps=angular,
                    hold_s=ramp+1., target_hold_s=1., linear_accel_mps2=1., angular_accel_rps2=1.)))
                plan = CommissioningPlan.load(path, motion, vehicle_limits=vehicle_limits)
                goal = dict(self.goal, task_id=plan.goal_id, request_id=plan.goal_id)
                controller = DwaShadowController(planning, motion, geometry, asset=self.asset, execution=True,
                                                 commissioning=plan)
                safety = ShadowSafety(planning, motion, geometry, clock_domain=clock, asset=self.asset,
                                      execution=True, commissioning=plan)
                scene = self.scene(contribution=False, resolution=resolution)
                safety.push_grid(scene.geometry)
                safety.push_record(scene.record)
                rows = []
                for row in self.rows:
                    dt = row['stamp_s'] - 10.
                    yaw = angular * dt
                    lidar_x, lidar_y, lidar_z = geometry.base_from_lidar[:3, 3]
                    x = 2. + linear * dt + lidar_x * np.cos(yaw) - lidar_y * np.sin(yaw)
                    y = 2. + lidar_x * np.sin(yaw) + lidar_y * np.cos(yaw)
                    rows.append(dict(row, position=[x, y, lidar_z],
                                     quaternion_xyzw=[0., 0., np.sin(yaw/2), np.cos(yaw/2)]))
                    safety.push_state(rows[-1])
                safety.command('goal', goal)
                target = [int(linear * 1000), int(angular * 1000)]
                mono = time.monotonic()
                started = mono - ramp - .01
                for name, value in (('pulse.json', dict(start_mono=started, deadline_mono=started+plan.window_s)),
                                    ('lease.json', dict(mono=mono))):
                    folder.joinpath(name).write_text(json.dumps(dict(token=plan.token, **value)))
                safety.commissioning_last_wire = dict(mono=mono-.05, expires_mono=mono+.15,
                    units=[unit-int(np.sign(unit)) for unit in target])
                safety.push_packet(controller.step(goal, scene, rows, None, now=10., clock_domain=clock))
                gated = safety.tick(10.01, clock_now=lambda: 10.01)
                self.assertEqual(gated['state'], 'allowed', gated)
                np.testing.assert_allclose(gated['feedback']['velocity'], [linear, angular], atol=1e-9)
                self.assertEqual(gated['wire_velocity_units'], target)

                arm = dict(enabled=True, revision=1)
                packet = chassis_authorization(dict(gated, decision_complete_mono=time.monotonic()),
                                               arm=arm, emergency=False, manual=False, active_goal=goal,
                                               clock_domain=clock)
                self.assertTrue(packet['allowed'], packet)
                segment = dict(commissioning_token=plan.token, commissioning_binding=plan.binding)
                drive = DriveState(motion, commissioning=plan, vehicle_limits=vehicle_limits)
                serial = FeedbackFrames()
                # Stationary mode 3, then stationary mode 1, at 20 Hz.
                for i in range(22):
                    now = packet['mono'] - (22-i) * .051
                    drive.receive(dict(segment, mono=now, arm=True, arm_revision=1,
                                       allowed=False, units=[0, 0], expires_mono=now+.1), now)
                    mode = 3 if drive.state == 'checking_stationary' else 1
                    drive.observe(serial.feed(frame(mode=mode))[0], now)
                    drive.command(now)
                self.assertEqual(drive.state, 'armed', drive.reason)
                drive.receive(dict(packet, **segment), packet['mono'])
                command = drive.command(packet['mono'])
                self.assertEqual(command, (*target, 1))
                drive.written(command, packet['mono'])
                drive.observe(serial.feed(frame(velocity=linear, angular=angular))[0], packet['mono'])
                self.assertEqual(drive.state, 'armed', drive.reason)
                wire = encode_command_units(*command[:2], mode=command[2],
                                            velocity_limit_mm_s=drive.controller['velocity_limit_field'])
                self.assertEqual(struct.unpack('>2B2hBhBBB', wire)[:6], (0xaf, 1, *target, 1, 1500))

                if angular:
                    feedback = frame(angular=motion['controller']['feedback_max_angular_rps'] + .01)
                else:
                    feedback = frame(velocity=np.sign(linear) * (motion['controller']['feedback_max_linear_mps'] + .01))
                drive.observe(serial.feed(feedback)[0], packet['mono']+.01)
                self.assertEqual(drive.reason, 'observed_velocity_over_limit')
                self.assertEqual(drive.command(packet['mono']+.01), (0, 0, 3))

                if linear > 0.:
                    blocked = self.scene(contribution=False, obstacle=(10, 17), resolution=resolution)
                    safety.push_grid(blocked.geometry)
                    safety.push_record(blocked.record)
                    safety.push_packet(controller.step(goal, blocked, rows, None, now=10.01,
                                                       clock_domain=clock))
                    stopped = safety.tick(10.02, clock_now=lambda: 10.02)
                    self.assertEqual((stopped['state'], stopped['reason']),
                                     ('stop_request', 'motion_sweep_occupied'), stopped)

    def test_independent_safety_switches_frozen_segments_without_resetting_localization(self):
        from navigation.control.commissioning import ramp_duration
        from runtime.safety import _apply_command

        fixture = self.fixture
        scene = self.scene(contribution=False)
        def frozen(token, speed, rate, hold):
            path = self.output/'plans'/token/'request.json'
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(dict(token=token, linear_mps=speed, angular_rps=0., target_hold_s=hold,
                hold_s=ramp_duration(speed,0.,rate,.3)+hold, linear_accel_mps2=rate, angular_accel_rps2=.3)))
            return CommissioningPlan.load(path,fixture.motion)

        first = frozen('1'*32,.05,.21,.6)
        second = frozen('2'*32,.08,.24,.8)
        safety = ShadowSafety(fixture.config,fixture.motion,fixture.geometry,clock_domain='runtime_live',
                              asset=self.asset,execution=True,commissioning=first)
        arm = dict(enabled=False,revision=0)
        chassis = object()
        def apply(kind,value):
            _apply_command(safety,arm,chassis,kind,value,vehicle_limits=fixture.motion)

        safety.push_grid(scene.geometry)
        safety.push_record(scene.record)
        for row in self.rows:
            safety.push_state(row)

        def run_gate(plan, now):
            goal = dict(self.goal,task_id=plan.goal_id,request_id=plan.goal_id)
            apply('goal',goal)
            apply('arm',dict(enabled=True,commissioning_token=plan.token))
            controller = DwaShadowController(fixture.config,fixture.motion,fixture.geometry,asset=self.asset,
                                             execution=True,commissioning=plan)
            mono = time.monotonic()
            for name, value in (('pulse.json',dict(start_mono=mono,deadline_mono=mono+plan.window_s)),
                                ('lease.json',dict(mono=mono))):
                plan.path.with_name(name).write_text(json.dumps(dict(token=plan.token,**value)))
            packet = controller.step(goal,scene,self.rows,None,now=now,clock_domain='runtime_live')
            safety.push_packet(packet)
            result = safety.tick(now,clock_now=lambda: now)
            self.assertEqual(result['state'],'allowed',result)
            self.assertEqual(result['commissioning_token'],plan.token)
            return packet

        stale = run_gate(first,10.01)
        transition = dict(previous_token=first.token,token=second.token)
        with self.assertRaisesRegex(ValueError,'requires_disarm'):
            apply('commissioning_prepare',transition)
        apply('arm',dict(enabled=False,commissioning_token=first.token))
        with self.assertRaisesRegex(ValueError,'requires_retired_segment'):
            apply('commissioning_prepare',transition)
        apply('cancel',dict(task_id=first.goal_id,goal_revision=1))
        old_window = safety.commissioning_window
        old_epoch = safety.scene_epoch
        apply('commissioning_prepare',transition)
        revision = arm['revision']
        apply('commissioning_prepare',transition)
        self.assertEqual(arm,dict(enabled=False,revision=revision))
        self.assertTrue(old_window.stopped)
        self.assertEqual(list(safety.rows),self.rows)
        self.assertIs(safety.inbox.latest,scene.geometry)
        self.assertEqual(safety.scene_epoch,old_epoch+1)
        self.assertEqual(safety.guard.commissioning,second)
        self.assertIsNone(safety.packet)
        with self.assertRaisesRegex(ValueError,'commissioning_arm_token_mismatch'):
            apply('arm',dict(enabled=True,commissioning_token=first.token))
        with self.assertRaisesRegex(ValueError,'commissioning_goal_mismatch'):
            apply('goal',dict(self.goal,task_id=first.goal_id,request_id=first.goal_id))
        with self.assertRaisesRegex(ValueError,'commissioning_goal_mismatch'):
            apply('cancel',dict(task_id=first.goal_id,goal_revision=1))
        self.assertFalse(safety.commissioning_window.stopped)
        safety.push_packet(stale)
        self.assertIsNone(safety.packet)
        run_gate(second,10.02)
        self.assertGreater(arm['revision'],revision)

    def test_independent_safety_latches_fusion_and_association_changes(self):
        fixture = self.fixture
        initial = self.scene()
        for scene in (self.scene(fuse=False), self.scene(association_generation=1)):
            with self.subTest(prior=scene.record['prior']):
                safety = ShadowSafety(fixture.config, fixture.motion, fixture.geometry, clock_domain='runtime_live',
                                      asset=self.asset, execution=True, commissioning=self.plan)
                safety.push_grid(initial.geometry)
                safety.command('goal', self.goal)
                safety.push_grid(scene.geometry)
                safety.push_grid(initial.geometry)
                self.assertTrue(safety.commissioning_window.stopped)

    def _reusable_plan(self, token, linear):
        motion = self.fixture.motion
        path = self.output/'plans'/token/'request.json'
        path.parent.mkdir(parents=True)
        linear_rate = motion['max_acceleration_mps2']
        angular_rate = motion['max_angular_acceleration_rps2']
        hold = ramp_duration(linear, 0., linear_rate, angular_rate) + 1.
        path.write_text(json.dumps(dict(token=token, linear_mps=linear, angular_rps=0., hold_s=hold,
                                        linear_accel_mps2=linear_rate, angular_accel_rps2=angular_rate,
                                        target_hold_s=1.)))
        return CommissioningPlan.load(path, motion)

    def _acknowledge(self, plan, *, retired=False, age=0., **changes):
        path = self.output/'chassis/status.json'
        path.parent.mkdir(exist_ok=True)
        status = dict(state='disarmed', status_mono=time.monotonic()-age, commissioning_token=plan.token,
                      commissioning_binding=plan.binding, commissioning_retired=retired)
        path.write_text(json.dumps(dict(status, **changes)))

    def test_segment_change_reads_only_complete_requests_from_the_same_session(self):
        first = self._reusable_plan('a' * 32, .05)
        second = self._reusable_plan('b' * 32, .07)
        motion = self.fixture.motion
        def load_next(token):
            return first.next_segment(token, motion, vehicle_limits=motion)

        self.assertEqual(load_next(second.token).binding, second.binding)
        for invalid in (first.token, '../' + second.token):
            with self.assertRaises(ValueError):
                load_next(invalid)
        elsewhere = self.output/'elsewhere.json'
        second.path.rename(elsewhere)
        second.path.symlink_to(elsewhere)
        with self.assertRaises(ValueError):
            load_next(second.token)
        second.path.unlink()
        request = json.loads(elsewhere.read_text())
        second.path.write_text(json.dumps(dict(request, token=first.token)))
        with self.assertRaises(ValueError):
            load_next(second.token)
        second.path.write_text(json.dumps({k: request[k] for k in ('token', 'linear_mps', 'angular_rps', 'hold_s')}))
        with self.assertRaises(ValueError):
            load_next(second.token)

    def test_reusable_runtime_waits_for_safe_acknowledgements_and_rejects_old_commands(self):
        first, second, third, fourth = [self._reusable_plan(ch*32, speed) for ch, speed in
                                        zip('abcd', [.05, .07, .05, .07])]
        fixture = self.fixture
        safety = Mock()
        start = CommissioningStartCheck(first, self.asset, fixture.geometry, fixture.motion, fixture.config)
        session = InteractiveSession(live=True, safety=safety, output=self.output, execute=True,
                                     commissioning=start, commissioning_vehicle_limits=fixture.motion)
        inbox = CommandInbox(self.output/'command.sock', safety, session=session)
        self.addCleanup(inbox.close)
        loop = ControlLoop.__new__(ControlLoop)
        loop.controller = DwaShadowController(fixture.config, fixture.motion, fixture.geometry, asset=self.asset,
                                             execution=True, commissioning=first)
        loop.session, loop.reference, loop.request = session, Mock(), None
        scene = self.scene(contribution=False)

        def send(kind, value, *, error=None):
            reply = send_request(inbox.path, kind, value)
            if error is not None:
                self.assertEqual(reply.get('error'), error, reply)
            else:
                self.assertTrue(reply.get('accepted'), reply)

        def prepare(previous, plan, *, error=None):
            send('commissioning_prepare', dict(previous_token=previous.token, token=plan.token), error=error)

        def goal(plan):
            return dict(self.goal, task_id=plan.goal_id, request_id=plan.goal_id)

        def arm(plan, enabled, *, error=None):
            send('arm', dict(enabled=enabled, commissioning_token=plan.token), error=error)

        def state():
            return session.status()['commissioning_segment']['state']

        def pulse(plan, now):
            began = time.monotonic()-.03
            for name, value in (('pulse.json', dict(start_mono=began, deadline_mono=began+plan.window_s)),
                                ('lease.json', dict(mono=time.monotonic()))):
                plan.path.with_name(name).write_text(json.dumps(dict(token=plan.token, **value)))
            return loop.controller.step(loop.request, scene, self.rows, None, now=now, clock_domain='runtime_live')

        session.publish_observation(scene, self.rows[-1], commissioning_clock=(10., time.monotonic()))
        send('goal', goal(first), error='commissioning_disarm_ack_unavailable')
        self._acknowledge(first)
        self.assertEqual(state(), 'ready')
        send('goal', goal(first))
        send('goal', goal(first))
        [(kind, loop.request)] = inbox.drain()
        self.assertEqual(kind, 'goal')
        arm(first, True)
        self._acknowledge(first, state='armed')
        self.assertTrue(session.status()['commissioning_start']['ready'])
        self.assertEqual(pulse(first, 10.)['proposal']['status'], 'candidate')
        first_window = loop.controller.commissioning
        prepare(first, second, error='commissioning_previous_segment_not_retired')

        arm(first, False)
        cancel = dict(task_id=first.goal_id, goal_revision=1)
        send('cancel', cancel)
        self._acknowledge(first, retired=True)
        prepare(first, second, error='commissioning_previous_segment_not_retired')
        self.assertEqual(inbox.drain(), [('cancel', cancel)])
        loop._cancel_request(cancel)
        self.assertTrue(first_window.stopped)
        for changes in (dict(age=1.), dict(commissioning_binding='bad'), dict(state='armed'), dict(retired=False)):
            self._acknowledge(first, **dict(dict(retired=True), **changes))
            prepare(first, second, error='commissioning_previous_segment_not_retired')
        self._acknowledge(first, retired=True)
        self.assertEqual(state(), 'retired')
        prepare(first, second)
        prepare(first, second)
        self.assertEqual([call.args[0] for call in safety.command.call_args_list].count('commissioning_prepare'), 1)
        self._acknowledge(second)
        self.assertEqual(state(), 'preparing')
        send('goal', goal(second), error='commissioning_disarm_ack_unavailable')
        self.assertEqual(inbox.drain(), [('commissioning_prepare', second)])
        loop._prepare_commissioning(second)
        self._acknowledge(first, retired=True)
        send('goal', goal(second), error='commissioning_disarm_ack_unavailable')
        self._acknowledge(second, commissioning_binding='bad')
        send('goal', goal(second), error='commissioning_disarm_ack_unavailable')
        self._acknowledge(second)
        self.assertEqual(state(), 'ready')
        idle = loop.controller.step(None, scene, self.rows, None, now=10.01, clock_domain='runtime_live')
        self.assertEqual(idle['reason'], 'no_active_goal')
        self.assertEqual(idle['commissioning_token'], second.token)
        late = loop.controller.step(goal(first), scene, self.rows, None, now=10.02, clock_domain='runtime_live')
        self.assertEqual(late['reason'], 'commissioning_goal_mismatch')
        loop._cancel_request(cancel)
        self.assertFalse(loop.controller.commissioning.stopped)
        arm(first, False, error='commissioning_segment_mismatch')
        send('cancel', cancel, error='commissioning_cancel_mismatch')
        send('goal', goal(first), error='commissioning_goal_mismatch')
        prepare(second, first, error='commissioning_segment_mismatch')
        prepare(first, third, error='commissioning_segment_mismatch')

        session.publish_observation(scene, self.rows[-1], commissioning_clock=(10.02, time.monotonic()))
        send('goal', goal(second))
        [(kind, loop.request)] = inbox.drain()
        self.assertEqual(kind, 'goal')
        arm(second, True)
        self.assertEqual(pulse(second, 10.03)['proposal']['status'], 'candidate')
        cancel_second = dict(task_id=second.goal_id, goal_revision=1)
        send('cancel', cancel_second)
        loop._cancel_request(inbox.drain()[0][1])
        self._acknowledge(second, retired=True)
        prepare(second, third)
        self.assertEqual(state(), 'preparing')
        arm(third, False)
        prepare(second, third)
        send('goal', goal(third), error='commissioning_stopped')
        self.assertEqual(inbox.drain(), [('commissioning_prepare', third)])
        self._acknowledge(third, retired=True)
        prepare(third, fourth, error='commissioning_previous_segment_not_retired')
        loop._prepare_commissioning(third)
        self.assertEqual(state(), 'retired')
        prepare(third, fourth)

    def test_cli_rejects_unmapped_or_unconfirmed_test(self):
        selected = ['--output', 'unused', '--live', '--execute', '--interactive-session',
                    '--vehicle-profile', 'synthetic', '--chassis-port', 'unused',
                    '--commissioning-request', 'synthetic']
        for args in (['--mode', 'odometry'], ['--mode', 'localization', '--map', 'map', '--static-map', 'static']):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, 'confirmed --pose'):
                _runtime_inputs(parser().parse_args(selected + args))
        mapped = ['--mode', 'localization', '--map', 'map', '--static-map', 'static',
                  '--pose', '0', '0', '0', '0', '0', '0']
        for args in ([], ['--motion-config', 'motion.yaml', '--motion-profile', 'trial']):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, 'frozen --motion-config'):
                _runtime_inputs(parser().parse_args(selected + mapped + args))
