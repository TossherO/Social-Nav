"""Runtime commands and readiness for controlled motion."""

import copy
import json
import tempfile
import threading
import time
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from navigation.control.commissioning import CommissioningPlan, ramp_duration
from navigation.control.shadow import DwaShadowController
from navigation.safety.shadow import ShadowSafety, _association_remaining, chassis_authorization
from perception.environment.layers import GridSnapshot, load_config
from perception.environment.scene import assemble_scene
from runtime.__main__ import _runtime_inputs, parser
from runtime.command import CommandInbox, send_request
from runtime.control import ControlLoop
from runtime.session import CommissioningStartCheck, InteractiveSession

from tests.fixtures.navigation import mapped_scan, request, shadow_inputs, surveyed_asset


class RuntimeCommandTests(unittest.TestCase):
    def test_operator_policy_selection_is_session_scoped_and_idempotent(self):
        safety=SimpleNamespace(command=Mock())
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            inbox=CommandInbox(root/'commands.sock',safety,session=SimpleNamespace(
                handle=lambda kind,value:dict(accepted=True)))
            try:
                policy=send_request(inbox.path,'session_status',{})['pedestrian_policy']
                request=dict(mode='interaction',session=policy['session'],epoch=policy['epoch'])
                for change in (dict(epoch=-1),dict(session='expired'),dict(mode='auto')):
                    self.assertFalse(send_request(inbox.path,'pedestrian_policy',dict(request,**change))['accepted'])
                for _ in range(2):
                    status=send_request(inbox.path,'pedestrian_policy',request)
                    self.assertEqual(status['pedestrian_policy']['pending'],'interaction')
                    self.assertEqual(status['pedestrian_policy']['mode'],'transit')
                self.assertEqual(inbox.drain(),[('pedestrian_policy','interaction')])
                safety.command.assert_not_called()
            finally:
                inbox.close()

    def test_arm_clicks_share_one_handshake_until_disarmed(self):
        from runtime.safety import _apply_command
        arm=dict(enabled=False,revision=4)
        safety=SimpleNamespace(serial_link_epoch=1,command=Mock())
        session=InteractiveSession(live=True,execute=True,safety=safety,output=Path('.'))
        self.addCleanup(session.close)
        chassis=dict(state='disarmed',status_fresh=True,serial_ready=True,serial_link_epoch=1,arm_revision=4)
        session._chassis_status=lambda:dict(chassis)
        for _ in range(2):
            session.handle('arm',dict(enabled=True))
        for call in safety.command.call_args_list:
            _apply_command(SimpleNamespace(),arm,object(),*call.args)
        self.assertEqual(arm,dict(enabled=True,revision=5))
        safety.command.reset_mock()
        for state in ('checking_stationary','arming','armed'):
            chassis.update(state=state,arm_revision=5)
            self.assertTrue(session.handle('arm',dict(enabled=True))['accepted'])
        chassis.update(status_fresh=False)
        with self.assertRaises(ValueError):
            session.handle('arm',dict(enabled=True))
        safety.command.assert_not_called()
        session.handle('arm',dict(enabled=False))
        safety.command.assert_called_once_with('arm',dict(enabled=False))

    def test_operator_cancel_revokes_agent_goal_before_rearm(self):
        from decision.agent.adapters.runtime import LiveRuntimeClient
        from navigation.planning.manual_goal import ManualGoals
        from runtime.interactive import cancel_operator_goal
        from runtime.safety import _apply_command

        fixture=shadow_inputs()
        engine=ShadowSafety(fixture.config,fixture.motion,fixture.geometry,clock_domain='runtime_live')
        arm=dict(enabled=True,revision=1)
        chassis=dict(state='armed',arm_revision=1,status_fresh=True)
        safety=SimpleNamespace(command=lambda kind,value:_apply_command(engine,arm,object(),kind,value))
        goal=dict(request_id='call',task_id='agent',goal_revision=1,mode='mapped',frame_id='map',
                  target_reference='base_link',goal=[1.,2.,0.],map_snapshot_id='static')
        control=dict(request=None,map_binding=dict(valid=True))
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            session=InteractiveSession(live=True,execute=True,safety=safety,output=root)
            session._chassis_status=lambda:dict(chassis)
            inbox=CommandInbox(root/'commands.sock',safety,session=session,agent_execution=True)
            inbox.agent_state.snapshot=lambda **_:dict(control=control,received_age_s=.01)
            def send(kind,value):
                return send_request(inbox.path,kind,value)

            try:
                self.assertTrue(inbox.agent_live('goal',goal)['accepted'])
                bridge=ManualGoals(send,task_id='rviz')
                self.assertIsNone(bridge.last_submitted)
                self.assertTrue(cancel_operator_goal(bridge,send,bag_ready=False,execute=True)['accepted'])
                self.assertIsNone(inbox.agent_owner)
                self.assertIsNone(engine.active_goal)
                self.assertFalse(arm['enabled'])
                self.assertEqual(inbox.drain(),[('goal',goal),('operator_cancel',
                    dict(target=dict(task_id='agent',goal_revision=1),follow_call=None))])
                with self.assertRaisesRegex(ValueError,'cannot arm or manage safety'):
                    LiveRuntimeClient(inbox.path).exchange('operator_cancel',{})
                with self.assertRaisesRegex(ValueError,'manual_arming_required'):
                    inbox.agent_live('goal',dict(goal,task_id='new'))
                chassis.update(state='disarmed',arm_revision=arm['revision'])
                self.assertTrue(send('arm',dict(enabled=True))['accepted'])
                self.assertTrue(arm['enabled'])
                with self.assertRaisesRegex(ValueError,'manual_arming_required'):
                    inbox.agent_live('goal',dict(goal,task_id='new'))
                chassis.update(state='armed',arm_revision=arm['revision'])
                with self.assertRaisesRegex(ValueError,'retired_or_superseded'):
                    inbox.agent_live('goal',goal)

                now=time.monotonic()
                result=dict(state='allowed',completion_freshness_checked=True,wire_velocity_units=[100,0],
                            velocity=[.1,0.],request=goal,decision_complete_mono=now,remaining_validity_s=.15)
                packet=chassis_authorization(result,arm=arm,emergency=False,manual=False,
                                             active_goal=engine.active_goal,clock_domain='runtime_live')
                self.assertFalse(packet['allowed'])
                self.assertTrue(inbox.agent_live('goal',dict(goal,request_id='new-call',goal_revision=2))['accepted'])
            finally:
                inbox.close()
                session.close()

    def test_external_intent_cannot_be_overwritten_by_recorded_route(self):
        sent=[];inbox=object.__new__(CommandInbox)
        inbox.lock=threading.Lock();inbox.pending=deque();inbox.route_preempted=False
        inbox.session=inbox.agent_owner=inbox.follow_observer=None
        inbox.direct_goal_owner=None;inbox.direct_goal_revisions={}
        inbox.safety=SimpleNamespace(command=lambda *v:sent.append(v))
        cancel=dict(task_id='route',goal_revision=1)
        self.assertTrue(inbox.route_command('cancel',cancel))
        override=dict(manual_override=True,emergency_stop=False)
        inbox.offer('override',override)
        self.assertFalse(inbox.route_command('cancel',dict(cancel,goal_revision=2)))
        self.assertEqual(sent,[('cancel',cancel),('override',override)])
        self.assertEqual(inbox.drain(),[('override',override)])


class MappedCommissioningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Match runtime.safety startup before any command deadline starts.
        from perception.environment.flat_map import warm_projection
        warm_projection()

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

    def scene(self, *, fuse=True, contribution=True, association_generation=0):
        cells = np.zeros((60, 60), np.int8)
        if contribution:
            cells[18:23, 18:23] = -1
        config = dict(self.settings, resolution=.1, window_m=4.)
        raw = mapped_scan(self.asset, config=config, cells=cells, measured=9.9,
                          association=dict(association_generation=association_generation))
        if not fuse:
            meta = {key: value for key, value in raw.metadata.items() if key != 'navigation_fusion'}
            raw = GridSnapshot(meta, dict(occupancy=raw.layers['occupancy']))
        return assemble_scene(raw, clock_domain='runtime_live', settings=self.settings['scene'])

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
        # The map association was measured at 9.9, before the scan and gate.
        deadline = 9.9 + scene.geometry.metadata['navigation_fusion']['max_association_age_s']
        self.assertAlmostEqual(valid['remaining_association_validity_s'], deadline - 10.01)
        for required in (False, True):
            self.assertAlmostEqual(_association_remaining(scene, deadline - .01, required=required), .01)
            with self.assertRaisesRegex(ValueError, 'association_expired'):
                _association_remaining(scene, deadline + .01, required=required)

        loss = dict(self.rows[-1], stamp_s=10.01, status='LOCAL_ONLY', has_map_pose=False)
        safety.push_state(loss)
        safety.push_state(dict(self.rows[-1], stamp_s=10.02))
        stopped = safety.tick(10.03, clock_now=lambda: 10.03)
        self.assertTrue(safety.commissioning_window.stopped)
        self.assertEqual(stopped['state'], 'stop_request', stopped)

    def test_independent_safety_switches_frozen_segments_without_resetting_localization(self):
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
