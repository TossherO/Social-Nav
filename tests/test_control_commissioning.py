"""No-hardware checks for a fixed velocity experiment and its operator controls."""
import hashlib
import json
import signal
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from types import SimpleNamespace

import yaml

from navigation.commissioning import control_test as panel
from navigation.control.commissioning import CommissioningPlan, CommissioningWindow, MAX_HOLD_S, ramp_target
from navigation.kinematics import velocity_step
from navigation.planning.motion import load_motion_config
from navigation.planning.inputs import goal_request
from navigation.safety.shadow import ShadowSafety


def fake_worker(*_args, **_kwargs):
    worker = Mock(returncode=None)
    worker.poll.side_effect = lambda: worker.returncode
    worker.send_signal.side_effect = lambda _sig: setattr(worker, 'returncode', 0)
    return worker


class ControlCommissioningTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_preview_preserves_out_of_range_request_and_never_starts_workers(self):
        cap = panel._settings(panel.VEHICLE)[2]['commissioning_limits']
        for requested in (cap['max_forward_mps'] + .001, -cap['max_reverse_mps'] - .001):
            with self.subTest(requested=requested), patch.object(panel, '_child') as spawn:
                plan = panel.plan_test(requested, 0, 2)
                self.assertFalse(plan['live_available'])
                self.assertEqual(plan['requested']['linear_mps'], requested)
                with self.assertRaises(ValueError):
                    panel.ControlTestRun(self.root, 'live', plan).start()
                preview = panel.ControlTestRun(self.root, 'preview', plan)
                preview.start()
                self.assertTrue(preview.poll()['done'])
                self.assertIsNone(panel._json(preview.folder/'result.json')['measured_motion'])
                spawn.assert_not_called()

    def test_lower_navigation_speed_cap_does_not_clip_a_supported_pulse(self):
        trial = dict(load_motion_config(profile='trial'), max_forward_mps=.02, max_reverse_mps=.01)
        with patch.object(panel, 'load_motion_config', return_value=trial):
            plan = panel.plan_test(-.10, .20, 2)
        self.assertTrue(plan['live_available'], plan['live_reason'])
        self.assertEqual(plan['requested']['linear_mps'], -.10)
        self.assertEqual(plan['requested']['angular_rps'], .20)
        self.assertEqual(plan['requested']['target_hold_s'], 2)
        self.assertGreater(plan['requested']['hold_s'], 2)

    def test_preview_can_show_why_an_incomplete_vehicle_cannot_run(self):
        plan = panel.plan_test(.1, 0, 2, vehicle_profile=Path('navigation/control/vehicle.example.yaml'))
        self.assertFalse(plan['live_available'])
        self.assertTrue(plan['live_reason'])

    def test_repeats_share_a_case_but_do_not_overwrite_a_take(self):
        plan = panel.plan_test(-.12, .3, 2, linear_accel_mps2=.36, angular_accel_rps2=.3)
        first = panel.ControlTestRun(self.root, 'preview', plan)
        second = panel.ControlTestRun(self.root, 'preview', plan)
        with patch.object(panel.time,'strftime',return_value='20261127_170000'):
            first.start()
            original = (first.folder/'result.json').read_bytes()
            second.start()
        case = 'combined_v-0.12mps_a0.36mps2_w+0.3radps_aw0.3radps2_hold2s'
        self.assertEqual(first.folder, self.root/'preview'/case/'20261127_170000')
        self.assertEqual(second.folder, first.folder.with_name('20261127_170000_02'))
        self.assertEqual((first.folder/'result.json').read_bytes(), original)
        self.assertFalse(list(self.root.rglob('*.bag')))

    def test_single_axis_targets_use_trial_caps_without_starting_preview_workers(self):
        with patch.object(panel,'_child') as spawn:
            for linear in (.81, 1.00, 1.20, -.40):
                plan = panel.plan_test(linear, 0., 2.)
                self.assertTrue(plan['extended_speed'] and plan['live_available'])
                self.assertFalse(panel.plan_test(linear, .1, 2.)['live_available'])
            self.assertFalse(panel.plan_test(.80, 0., 2.)['extended_speed'])
            for sign in (-1., 1.):
                plan = panel.plan_test(0.,sign,2.,linear_accel_mps2=.6,angular_accel_rps2=1.)
                self.assertTrue(plan['extended_speed'] and plan['live_available'])
                self.assertEqual(plan['timing'],dict(ramp_s=1.,target_hold_s=2.,total_s=3.,max_total_s=3.5))
                run = panel.ControlTestRun(self.root,'preview',plan)
                run.start()
                self.assertEqual(panel._json(run.folder/'plan.json')['requested']['angular_rps'],sign)
                self.assertIsNone(panel._json(run.folder/'result.json')['actual_wire'])
                self.assertFalse(panel.plan_test(0.,sign * 1.001,2.)['live_available'])
                self.assertFalse(panel.plan_test(.05,sign,2.)['live_available'])
        spawn.assert_not_called()

    def test_acceleration_is_independent_of_braking_and_hold_limit(self):
        motion = load_motion_config(profile='trial')
        profile = yaml.safe_load(panel.VEHICLE.read_bytes())
        plan = panel.plan_test(0.,.40,2.,angular_accel_rps2=1.)
        self.assertTrue(plan['live_available'], plan['live_reason'])
        self.assertEqual(plan['timing']['total_s'],2.4)
        invalid = panel.plan_test(0.,.40,2.,angular_accel_rps2=1.01)
        self.assertFalse(invalid['live_available'])
        overlong = panel.plan_test(0.,.40,MAX_HOLD_S,angular_accel_rps2=1.)
        self.assertFalse(overlong['live_available'])
        file = self.root/'request.json'
        def load(req):
            panel._save(file,dict(req,token='a'*32))
            return CommissioningPlan.load(file,motion,vehicle_limits=profile['measured_limits'])
        frozen = load(plan['requested'])
        self.assertAlmostEqual(frozen.window_s,2.9)
        self.assertAlmostEqual(ramp_target(frozen,.25)[1],.25)
        self.assertAlmostEqual(velocity_step([0.,0.],[0.,.40],motion,.1,acceleration_limits=frozen.rates)[1],.10)
        slower = velocity_step([0.,.40],[0.,0.],motion,.1,acceleration_limits=frozen.rates)
        self.assertAlmostEqual(slower[1],.40 - .1*motion['max_angular_deceleration_rps2'])
        with self.assertRaisesRegex(ValueError,'acceleration exceeds'):
            load(invalid['requested'])
        with self.assertRaisesRegex(ValueError,'total must equal'):
            load(dict(plan['requested'],hold_s=1.))

    def test_stop_response_is_directional_and_independent_of_ramp_and_safety(self):
        trials = ((.284, 0., .46), (.939, 0., 1.28), (-.219, 0., .60),
                  (0., .962, 1.95), (0., -.962, 1.95))
        for v, w, rate in trials:
            with self.subTest(v=v, w=w):
                slow = panel.plan_test(v, w, 2., linear_accel_mps2=.36, angular_accel_rps2=.4)
                fast = panel.plan_test(v, w, 2., linear_accel_mps2=.8, angular_accel_rps2=.9)
                stop = fast['nominal_stop']
                self.assertEqual(slow['nominal_stop'], stop)
                self.assertFalse(stop['outside_sampled_speeds'])
                self.assertAlmostEqual(stop['duration_s'], abs(v or w)/rate)
                self.assertAlmostEqual(stop['travel_m'], v * stop['duration_s']/2)
                self.assertAlmostEqual(stop['yaw_rad'], w * stop['duration_s']/2)
        self.assertAlmostEqual(panel.plan_test((.284+.939)/2, 0., 2.)['nominal_stop']['linear_deceleration_mps2'],
                               (.46+1.28)/2)
        self.assertTrue(panel.plan_test(1.2, 0., 2.)['nominal_stop']['outside_sampled_speeds'])
        self.assertIsNone(panel.plan_test(.2, .2, 2.)['nominal_stop'])

    def test_lifecycle_requires_second_action_and_revokes_lease_before_disarming(self):
        plan = panel.plan_test(.10, .20, 2)
        run = panel.ControlTestRun(self.root, 'live', plan, port='/nonexistent-test-device', floor='floor1')
        with patch.object(panel, '_child', side_effect=fake_worker) as start:
            run.start()
            self.assertFalse(run.poll()['ready_to_pulse'])
            self.assertEqual(start.call_count, 1)
            live_args = start.call_args_list[0].args[0]
            self.assertEqual(live_args[live_args.index('--config') + 1], str(panel.FLOOR_CONFIGS['floor1']))
            self.assertIn('--commissioning-request', live_args)
            self.assertEqual(Path(live_args[live_args.index('--output') + 1]), run.session_dir)
            run.session_dir.mkdir()
            panel._save(run.session_dir/'initial_pose.json', dict(source='rviz_confirmed'))
            self.assertFalse(run.poll()['ready_to_pulse'])
        self.assertEqual(start.call_count, 2)
        record_args = start.call_args_list[1].args[0]
        bag = Path(record_args[record_args.index('--output-bag') + 1])
        self.assertEqual(bag, run.folder/'capture'/f'{run.folder.name}_{run.folder.parent.name}.bag')
        self.assertEqual(bag, run.folder/panel._json(run.folder/'plan.json')['planned_bag'])
        snapshot = yaml.safe_load(Path(live_args[live_args.index('--vehicle-profile') + 1]).read_bytes())
        self.assertIs(snapshot.pop('commissioning_only'), True)
        source = snapshot.pop('commissioning_source')
        vehicle_bytes = panel.VEHICLE.read_bytes()
        vehicle_profile = yaml.safe_load(vehicle_bytes)
        extension_path = (panel.VEHICLE.parent / vehicle_profile.pop('commissioning_profile')).resolve()
        self.assertEqual(source, dict(path=str(extension_path), vehicle_id=vehicle_profile['vehicle_id'],
            sha256=hashlib.sha256(extension_path.read_bytes()).hexdigest(),
            vehicle_profile=dict(path=str(panel.VEHICLE), sha256=hashlib.sha256(vehicle_bytes).hexdigest())))
        extension = yaml.safe_load(extension_path.read_bytes())
        self.assertEqual(snapshot, dict(vehicle_profile, commissioning_baseline_forward_mps=extension['commissioning_baseline_forward_mps'],
                                       commissioning_limits=extension['commissioning_limits'],
                                       commissioning_stop_response=extension['commissioning_stop_response']))
        motion = load_motion_config(run.folder/'motion.yaml')
        vehicle = yaml.safe_load((run.folder/'vehicle.yaml').read_bytes())
        request = Path(live_args[live_args.index('--commissioning-request') + 1])
        self.assertEqual(request, run.session.folder/'plans'/run.token/'request.json')
        self.assertEqual(request.read_bytes(), (run.folder/'request.json').read_bytes())
        frozen = CommissioningPlan.load(request, motion, vehicle_limits=vehicle['measured_limits'])
        self.assertEqual(frozen.angular_accel_rps2, .40)
        capture_status = run.folder/'capture_status.json'
        panel._save(capture_status, dict(status='recording'))
        run.runtime_dir.mkdir()
        (run.runtime_dir/'commands.sock').touch()
        state = {'armed': False, 'segment': 'ready'}
        events = []
        check = dict(ready=False, reason='motion_sweep_unknown', footprint_status='unknown',
                     local_identity=['fixture', 0, 'odom'])

        def respond(kind, value):
            if kind == 'session_status':
                stamp = time.time()
                row = dict(health=0, stamp_s=stamp, session_id='fixture', generation=0, has_map_pose=True,
                           frame_id='odom', child_frame_id='rslidar', position=[0, 0, 0],
                           quaternion_xyzw=[0, 0, 0, 1])
                return dict(live=True, hardware_enabled=True,
                            chassis=dict(status_fresh=True, status_mono=time.monotonic(),
                                         state='armed' if state['armed'] else 'disarmed',
                                         commissioning_token=run.token, commissioning_binding=frozen.binding,
                                         commissioning_retired=state['segment']=='retired'),
                            commissioning_segment=dict(token=run.token, state=state['segment']),
                            observation=dict(localization=row,scene_stamp_s=stamp,prior=dict(valid=True)),
                            commissioning_start=check)
            if kind == 'goal':
                self.assertTrue(frozen.matches(goal_request(value)))
                state['segment'] = 'goal_accepted'
            if kind == 'arm':
                self.assertEqual(value['commissioning_token'], run.token)
                if not value['enabled']:
                    self.assertFalse((run.plan_dir/'lease.json').exists())
                    state['segment'] = 'retired'
                    (run.runtime_dir/'chassis').mkdir()
                    panel._save(run.runtime_dir/'chassis/status.json', dict(
                        state='disarmed', status_mono=time.monotonic(), commissioning_token=run.token,
                        commissioning_binding=frozen.binding, commissioning_retired=True))
                state['armed'] = value['enabled']
            events.append(kind)
            return dict(accepted=True)

        with patch.object(run, '_ipc', side_effect=respond):
            waiting = run.poll()
            self.assertFalse(waiting['ready_to_pulse'])
            self.assertIn('未知栅格', waiting['message'])
            self.assertEqual(events, [])
            check.update(ready=True, reason=None, footprint_status='free')
            self.assertTrue(run.poll()['ready_to_pulse'])
            self.assertFalse((run.plan_dir/'pulse.json').exists())
            self.assertEqual(events, [])
            run.begin_pulse()
            self.assertEqual(events, ['goal', 'arm'])
            with self.assertRaises(ValueError):
                run.begin_pulse()
            run.poll()
            window = CommissioningWindow(frozen)
            window.active(now=run.pulse['start_mono'])
            run.stop()
            self.assertEqual(events, ['goal', 'arm', 'arm', 'cancel'])
            with self.assertRaises(ValueError):
                window.active()
            panel._save(run.plan_dir/'lease.json', dict(token=run.token, mono=time.monotonic()))
            with self.assertRaisesRegex(ValueError,'commissioning_stopped'):
                window.active()
            self.assertEqual((run.folder/'stop.json').read_bytes(), (run.plan_dir/'stop.json').read_bytes())
            self.assertFalse(run.poll()['done'])
            self.assertIsNone(run.runtime.returncode)
            bag.parent.mkdir()
            bag.write_bytes(b'simulated recorder output')
            panel._save(capture_status,dict(status='saved',bag=str(bag)))
            run.stop_at -= 3.1
            result = run.poll()
        self.assertTrue(result['done'])
        self.assertEqual(result['saved_bag'], str(bag))
        self.assertEqual(run.folder/panel._json(run.folder/'result.json')['bag_relative_path'], bag)
        self.assertIsNone(result['metrics']['wire']['linear_mean_1s_mps'])
        self.assertFalse(panel._json(run.folder/'result.json')['physical_stop_confirmed'])
        self.assertTrue(panel._json(run.folder/'result.json')['chassis_disarm_confirmed'])
        self.assertIsNone(run.runtime.returncode)
        run.session.end()
        self.assertTrue(run.session.poll())

    def test_stop_before_arm_and_repeat_keep_one_wrapper_and_independent_bags(self):
        first = panel.ControlTestRun(self.root, 'live', panel.plan_test(.10, 0., 2))
        state, events = {}, []

        def chassis():
            active = state['run']
            return dict(status_fresh=True, status_mono=time.monotonic(), state=state['chassis'],
                        commissioning_token=active.token, commissioning_binding=active.binding,
                        commissioning_retired=state['segment'] == 'retired')

        def respond(kind, value):
            active = state['run']
            if kind == 'session_status':
                stamp = time.time()
                row = dict(health=0, stamp_s=stamp, session_id='same localization', generation=0,
                           has_map_pose=True, frame_id='odom', child_frame_id='rslidar',
                           position=[0, 0, 0], quaternion_xyzw=[0, 0, 0, 1])
                status = chassis()
                if state.get('wrong_binding'):
                    status['commissioning_binding'] = first.binding
                return dict(live=True, hardware_enabled=True, chassis=status,
                            commissioning_segment=dict(token=active.token, previous_token=active.previous_token,
                                                       state=state['segment']),
                            observation=dict(localization=row, scene_stamp_s=stamp, prior=dict(valid=True)),
                            commissioning_start=dict(ready=True, footprint_status='free',
                                                     local_identity=['same localization', 0, 'odom']))
            events.append((kind, value))
            if kind == 'commissioning_prepare':
                self.assertEqual(value, dict(previous_token=first.token, token=second.token))
                self.assertEqual(state['segment'], 'retired')
                state.update(run=second, segment='ready', wrong_binding=True)
                raise TimeoutError('simulated acknowledgement loss')
            if kind == 'goal':
                state['segment'] = 'goal_accepted'
            if kind == 'arm':
                self.assertEqual(value['commissioning_token'], active.token)
                if value['enabled']:
                    state['chassis'] = 'armed'
                else:
                    state.update(segment='retired', chassis='disarmed')
                    panel._save(active.runtime_dir/'chassis/status.json', chassis())
            return dict(accepted=True)

        def save_bag(run):
            run.bag_path.parent.mkdir()
            run.bag_path.write_bytes(b'simulated verified bag')
            panel._save(run.folder/'capture_status.json', dict(status='saved', bag=str(run.bag_path)))

        with (patch.object(panel, '_child', side_effect=fake_worker) as spawn,
              patch.object(panel.ControlTestRun, '_ipc', side_effect=respond)):
            first.start()
            first.session_dir.mkdir()
            panel._save(first.session_dir/'initial_pose.json', dict(source='rviz_confirmed'))
            (first.runtime_dir/'chassis').mkdir(parents=True)
            (first.runtime_dir/'commands.sock').touch()
            state.update(run=first, segment='ready', chassis='disarmed')
            self.assertFalse(first.poll()['ready_to_pulse'])
            panel._save(first.folder/'capture_status.json', dict(status='recording'))
            self.assertTrue(first.poll()['ready_to_pulse'])
            first.stop()
            self.assertEqual(events, [('arm', dict(enabled=False, commissioning_token=first.token))])
            save_bag(first)
            self.assertEqual(first.poll()['saved_bag'], str(first.bag_path))
            first.runtime.send_signal.assert_not_called()

            second = panel.ControlTestRun(self.root, 'live', panel.plan_test(-.10, 0., 2), session=first.session)
            second.start()
            self.assertFalse(second.poll()['ready_to_pulse'])
            panel._save(second.folder/'capture_status.json', dict(status='recording'))
            self.assertFalse(second.poll()['ready_to_pulse'])  # Lost reply, then wrong chassis binding.
            self.assertFalse(second.poll()['ready_to_pulse'])
            state['wrong_binding'] = False
            self.assertTrue(second.poll()['ready_to_pulse'])
            self.assertEqual([kind for kind, _ in events], ['arm', 'commissioning_prepare'])
            self.assertFalse((second.plan_dir/'pulse.json').exists())
            self.assertEqual(first.session_dir, second.session_dir)
            self.assertIs(first.runtime, second.runtime)
            self.assertNotEqual(first.bag_path, second.bag_path)
            self.assertEqual(spawn.call_count, 3)
            self.assertEqual(second.plan_dir.parent, first.plan_dir.parent)
            self.assertNotEqual(first.token, second.token)
            self.assertFalse((first.plan_dir/'lease.json').exists())
            second.begin_pulse()
            self.assertEqual([kind for kind, _ in events], ['arm', 'commissioning_prepare', 'goal', 'arm'])
            second.poll()
            self.assertTrue((second.plan_dir/'lease.json').exists())
            self.assertFalse((first.plan_dir/'pulse.json').exists())
            second.stop()
            save_bag(second)
            second.stop_at -= panel.STOP_POSTROLL_S + .01
            self.assertEqual(second.poll()['saved_bag'], str(second.bag_path))
            self.assertFalse((second.plan_dir/'lease.json').exists())
            self.assertTrue((second.folder/'start_pose.json').exists())
            self.assertTrue((second.folder/'run/segment_window.json').exists())
            self.assertEqual(first.session.token, second.token)
            first.runtime.send_signal.assert_not_called()
            second.session.end()
            self.assertTrue(second.session.poll())
            second.runtime.send_signal.assert_called_once_with(signal.SIGINT)

    def test_end_before_initial_pose_allows_fresh_session_on_another_floor(self):
        plan = panel.plan_test(.10, 0., 2)
        first = panel.ControlTestRun(self.root, 'live', plan, floor='floor2')
        with patch.object(panel, '_child', side_effect=fake_worker) as spawn:
            first.start()
            other_floor = panel.ControlTestRun(self.root, 'live', plan, floor='floor1', session=first.session)
            with self.assertRaisesRegex(ValueError, '切换楼层'):
                other_floor.start()
            first.session.end()
            self.assertTrue(first.poll()['done'])
            self.assertEqual(spawn.call_count, 1)
            first.runtime.send_signal.assert_called_once_with(signal.SIGINT)

            fresh = panel.ControlTestRun(self.root, 'live', plan, floor='floor1')
            fresh.start()
            self.assertIsNot(fresh.session, first.session)
            self.assertNotEqual(fresh.session_dir, first.session_dir)
            self.assertFalse(fresh.poll()['ready_to_pulse'])
            self.assertEqual(spawn.call_count, 2)
            fresh.session.end()
            self.assertTrue(fresh.poll()['done'])

    def test_stop_after_unacknowledged_switch_shuts_down_the_session(self):
        session = panel.ControlTestSession(self.root, 'floor2', panel.VEHICLE, panel.PORT)
        session.process = fake_worker()
        session.token, session.binding = 'a' * 32, 'previous-binding'
        motion, _, profile, _ = panel._settings(panel.VEHICLE)
        (session.folder/'vehicle.yaml').write_text(yaml.safe_dump(
            dict(profile, commissioning_only=True), sort_keys=False, allow_unicode=True))
        (session.folder/'motion.yaml').write_text(yaml.safe_dump(motion))
        session.runtime_dir.mkdir(parents=True)
        (session.runtime_dir/'commands.sock').touch()
        run = panel.ControlTestRun(self.root, 'live', panel.plan_test(.10, 0., 2), session=session)
        status = dict(chassis=dict(status_fresh=True, state='disarmed', commissioning_retired=True,
                                   commissioning_token=session.token, commissioning_binding=session.binding),
                      commissioning_segment=dict(state='retired', token=session.token))
        with (patch.object(panel, '_child', side_effect=fake_worker) as spawn,
              patch.object(run, '_ipc', side_effect=[status, TimeoutError('simulated switch timeout')]) as ipc):
            run.start()
            run.poll()
            panel._save(run.folder/'capture_status.json', dict(status='recording'))
            self.assertFalse(run.poll()['ready_to_pulse'])
            run.stop()
            self.assertTrue(run.poll()['done'])
            self.assertFalse((run.plan_dir/'lease.json').exists())
            self.assertFalse((run.plan_dir/'pulse.json').exists())
            self.assertIsNotNone(session.ending_at)
            session.process.send_signal.assert_called_once_with(signal.SIGINT)
            self.assertEqual(ipc.call_count, 2)
            self.assertEqual(spawn.call_count, 1)

    def test_expired_operator_lease_cannot_be_refreshed(self):
        run = panel.ControlTestRun(self.root, 'live', panel.plan_test(.10, 0., 2))
        run.plan_dir = self.root
        run._lease(123.)
        with self.assertRaisesRegex(ValueError, '心跳超时'):
            run._lease(124.)
        self.assertEqual(json.loads((self.root/'lease.json').read_text())['mono'], 123.)

    def test_lapsed_wire_authorization_cannot_restart_a_moving_pulse(self):
        motion = load_motion_config(profile='trial')
        token = 'f' * 32
        request_file = self.root/'request.json'
        panel._save(request_file, dict(token=token, linear_mps=.1, angular_rps=0., hold_s=2.))
        plan = CommissioningPlan.load(request_file, motion)
        window = CommissioningWindow(plan)
        now = time.monotonic()
        start = now - .3
        panel._save(self.root/'pulse.json', dict(token=token, start_mono=start, deadline_mono=start+2.))
        panel._save(self.root/'lease.json', dict(token=token, mono=now))
        scene = SimpleNamespace(record=dict(session_id='fixture',generation=0,frame_id='odom'))
        request = dict(task_id=plan.goal_id,request_id=plan.goal_id,goal_revision=1,mode='local',
                       target_reference='base_link',frame_id='odom',local_identity=['fixture',0,'odom'])
        proposal = dict(control_mode='commissioning_velocity', velocity=[.05,0.],commissioning_pulse=[start,start+2.])
        previous = dict(units=[50,0],mono=now-.2,expires_mono=now-.01)
        engine = SimpleNamespace(commissioning_window=window,commissioning_last_wire=previous,motion=motion)
        with self.assertRaisesRegex(ValueError,'previous_authorization_expired'):
            ShadowSafety._commissioning_wire(engine, proposal, request, scene)
        self.assertTrue(window.stopped)
