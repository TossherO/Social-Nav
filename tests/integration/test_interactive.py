"""Interactive bag clocks, frozen planning and driver guards; no real hardware."""

import copy
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from navigation.control.chassis import DriveState
from navigation.control.chassis_protocol import decode_feedback
from navigation.control.shadow import DwaShadowController
from navigation.control.vehicle import load_vehicle_profile
from navigation.planning.manual_goal import ManualGoals
from navigation.planning.motion import load_motion_config
from runtime.session import InteractiveSession

from tests.fixtures.chassis import frame
from tests.fixtures.mapping import InitialPoseCase
from tests.fixtures.navigation import request, shadow_inputs


class PlaybackTests(unittest.TestCase):
    def test_destination_handoff_releases_only_the_manual_arm_control(self):
        from runtime.command import SESSION_COMMANDS
        from runtime.interactive import panel_controls, session_notice

        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder)
            safety=Mock()
            session=InteractiveSession(live=True,safety=safety,output=folder,execute=True,handoff_arm_token='destination')
            release='release_handoff_arm_inhibit'
            self.assertIn(release,SESSION_COMMANDS)
            chassis=dict(state='armed',status_fresh=True)
            def panel():
                status=session.status()
                status['observation']=dict(localization=dict(health=0,has_map_pose=True),prior=dict(valid=True))
                controls=panel_controls(status,live=True,execute=True,preview_selected=False,preview_ready=False,
                                        runtime_ready=True)
                return controls,session_notice(status,selected=True)[0]
            try:
                with patch.object(session,'_chassis_status',return_value=chassis):
                    controls,notice=panel()
                    self.assertFalse(controls['arm'])
                    self.assertTrue(controls['cancel'])
                    self.assertEqual(notice,'handoff_disarm_required')
                    self.assertEqual(session.handle(release,dict(token='destination'))['error'],
                                     'destination_disarm_required')
                    with self.assertRaisesRegex(ValueError,'Keep the chassis disarmed'):
                        session.handle('arm',dict(enabled=True))
                    safety.command.assert_not_called()

                    self.assertTrue(session.handle('arm',dict(enabled=False))['accepted'])
                    safety.command.assert_called_once_with('arm',dict(enabled=False))
                    safety.command.reset_mock()
                    chassis.update(state='disarmed',status_fresh=False)
                    self.assertEqual(session.handle(release,dict(token='destination'))['error'],
                                     'destination_chassis_status_unavailable')
                    self.assertFalse(panel()[0]['arm'])
                    chassis['status_fresh']=True
                    with self.assertRaisesRegex(ValueError,'Invalid destination floor handoff token'):
                        session.handle(release,dict(token='other'))
                    self.assertTrue(session.handle(release,dict(token='destination'))['accepted'])
                    self.assertTrue(panel()[0]['arm'])
                    chassis['state']='armed'
                    self.assertTrue(session.handle(release,dict(token='destination'))['accepted'])
                    safety.command.assert_not_called()
                    self.assertTrue(session.handle('arm',dict(enabled=True))['accepted'])
                    safety.command.assert_not_called()
            finally:
                session.close()

    def test_panel_controls_follow_candidate_playback_and_execution_state(self):
        from runtime.interactive import panel_controls

        def controls(status=None, *, live=False, execute=False, selected=False, ready=False):
            return panel_controls(status, live=live, execute=execute, preview_selected=selected,
                                  preview_ready=ready, runtime_ready=status is not None)

        self.assertEqual({key for key, enabled in controls().items() if enabled}, {'exit'})
        candidate = controls(live=True, selected=True)
        self.assertTrue(candidate['adjust'])
        self.assertFalse(candidate['confirm'])
        self.assertTrue(controls(live=True, selected=True, ready=True)['confirm'])

        active_live = controls(dict(live=True), live=True, execute=True)
        self.assertTrue(active_live['arm'] and active_live['cancel'])
        self.assertFalse(active_live['pause'] or active_live['resume'])
        self.assertFalse(controls(dict(live=True), live=True)['arm'])

        playing = controls(dict(paused=False, shadow_navigation=dict(available=True, enabled=False)))
        self.assertTrue(playing['pause'] and playing['shadow_start'])
        self.assertFalse(playing['resume'] or playing['shadow_stop'] or playing['arm'])
        pausing = controls(dict(paused=False, pause_requested=True,
                                shadow_navigation=dict(available=True, enabled=True)))
        self.assertTrue(pausing['resume'] and pausing['shadow_stop'])
        self.assertFalse(pausing['pause'] or pausing['shadow_start'])
        ended = controls(dict(paused=True, source_ended=True))
        self.assertFalse(ended['pause'] or ended['resume'])
        self.assertTrue(controls(dict(paused=True,review_available=True))['review'])

    def test_terminal_chassis_error_takes_precedence_and_disables_arming(self):
        from runtime.interactive import panel_controls, session_notice

        reason = 'RuntimeError: Serial port is already in use or ownership cannot be verified'
        status = dict(live=True, chassis=dict(state='unavailable', reason=reason, serial_owner_stopped=True))
        for observation in ({}, dict(localization=dict(health=0, has_map_pose=True), prior=dict(valid=True))):
            status['observation'] = observation
            state, message, is_error = session_notice(status, selected=True)
            self.assertEqual(state, 'chassis_serial_stopped')
            self.assertIn(reason, message)
            self.assertTrue(is_error)
        controls = panel_controls(status, live=True, execute=True, preview_selected=False,
                                  preview_ready=False, runtime_ready=True)
        self.assertFalse(controls['arm'])

    def test_velocity_test_child_receives_sigint_on_launcher_death(self):
        with tempfile.TemporaryDirectory() as folder:
            ready=Path(folder)/'ready'
            interrupted=Path(folder)/'interrupted'
            child_code = ('import pathlib, signal, sys; '
                          'signal.signal(signal.SIGINT, lambda *_: (pathlib.Path(sys.argv[2]).touch(), sys.exit(23))); '
                          'pathlib.Path(sys.argv[1]).touch(); signal.alarm(8); signal.pause()')
            launcher_code = ('import signal, subprocess, sys; from runtime.interactive import session_child_command; '
                             'subprocess.Popen(session_child_command([sys.executable, "-c", *sys.argv[1:]], "SIGINT"), '
                             'start_new_session=True); signal.pause()')
            with subprocess.Popen([sys.executable,'-c',launcher_code,child_code,str(ready),str(interrupted)],
                                  stdin=subprocess.DEVNULL,start_new_session=True) as launcher:
                try:
                    deadline=time.monotonic()+5
                    while not ready.exists() and launcher.poll() is None and time.monotonic()<deadline:
                        time.sleep(.02)
                    self.assertTrue(ready.exists())
                finally:
                    launcher.kill()
                    launcher.wait(timeout=5)
                deadline=time.monotonic()+5
                while not interrupted.exists() and time.monotonic()<deadline:
                    time.sleep(.02)
                self.assertTrue(interrupted.exists())

    def test_fixed_map_replay_is_opt_in_and_rejected_for_live_or_unmapped_input(self):
        from runtime.__main__ import _runtime_inputs, parser as runtime_parser
        from runtime.interactive import parser, runtime_command
        opts = ['--bag', '/tmp/recorded.bag', '--output', '/tmp/example']
        config = dict(map='map', static_map='prior', coverage=None, motion_config='motion')
        for extra in ([], ['--replay-fixed-map']):
            args = parser().parse_args(opts + extra)
            self.assertEqual('--replay-fixed-map' in runtime_command(args, config, [0.]*6), bool(extra))
        for source in (['--live', '--static-map', 'prior'], ['--bag', 'bag'],
                       ['--bag', 'bag', '--execute', '--static-map', 'prior'],
                       ['--bag', 'bag', '--mode', 'mapping', '--static-map', 'prior']):
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, 'replay-fixed-map'):
                _runtime_inputs(runtime_parser().parse_args(['--output', '/tmp/example', '--replay-fixed-map'] + source))

    def test_live_scheduling_replay_rejects_execution_and_archives(self):
        from runtime.__main__ import _runtime_inputs, parser
        common=['--output','/tmp/example','--bag','bag','--mode','localization','--replay-live-scheduling']
        for extra in (['--execute'],['--live'],['--rate','.5'],['--record-scans'],
                      ['--record-views'],['--record-decision-inputs']):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError,'replay-live-scheduling'):
                _runtime_inputs(parser().parse_args(common+extra))

    def test_interactive_replay_forwards_scheduling_only_when_requested(self):
        from runtime.interactive import parser, runtime_command
        config = dict(map='map', static_map='prior')
        for extra in ([], ['--replay-live-scheduling', '--trace-timing']):
            args = parser().parse_args(['--bag', 'bag', '--output', 'example', *extra])
            command = runtime_command(args, config, [0.] * 6)
            self.assertEqual('--replay-live-scheduling' in command, bool(extra))
            self.assertEqual('--trace-timing' in command, bool(extra))
            self.assertNotIn('--execute', command)

    def test_reid_weights_are_frozen_for_floor_handoff_without_jpeg(self):
        from runtime.config import resolve_agent_options
        from runtime.interactive import parser,runtime_command
        config=dict(map='map',static_map='prior',coverage='coverage',motion_config='motion')
        with tempfile.TemporaryDirectory(prefix='local reid ') as directory:
            weights=Path(directory)/'osnet.engine';weights.touch()
            args=parser().parse_args(['--live','--output','/tmp/example','--agent-observations',
                '--agent-follow-candidates','--t2-backend','reid','--t2-reid-weights',str(weights),
                '--t2-jpeg-quality','80'])
            with self.assertRaisesRegex(ValueError,r'\.engine\.json metadata file'):
                resolve_agent_options(args)
            weights.with_suffix('.engine.json').write_text('{}')
            resolve_agent_options(args)
            command=runtime_command(args,config,[0.]*6)
            self.assertEqual(command[command.index('--t2-reid-weights')+1],str(weights))
            self.assertNotIn('--t2-jpeg-quality',command)
            args.t2_raw_rgb=True
            with self.assertRaisesRegex(ValueError,'conflicts with --t2-raw-rgb'):
                resolve_agent_options(args)

    def test_display_goal_follows_processed_intent_and_clears_on_cancel_or_replay_change(self):
        session=InteractiveSession(live=True,safety=None,output=Path('/tmp'))
        goal=dict(request_id='g',frame_id='map',goal=[1.,2.,.3])
        session.publish_observation(None,{},goal_intent=goal)
        goal['goal'][0]=99.
        self.assertEqual(session.status()['goal_intent']['goal'],[1.,2.,.3])
        session.publish_observation(None,{})
        self.assertIsNone(session.status()['goal_intent'])
        session.publish_observation(None,{},goal_intent=goal)
        session.update_playback(dict(paused=True,epoch=1,source_ended=False,stamp_s=10.,offset_s=1.))
        self.assertIsNone(session.status()['goal_intent'])

    def test_bag_pose_file_checks_source_and_never_initializes_live_input(self):
        from runtime.interactive import bag_initial_pose
        fixture=InitialPoseCase();fixture.setUp()
        try:
            config=dict(map=str(fixture.map))
            np.testing.assert_allclose(bag_initial_pose(fixture.path,config,bag=fixture.bag,start=0.),[.1,-.2,1.2,1,2,3])
            with self.assertRaises(ValueError):bag_initial_pose(fixture.path,config,bag=fixture.bag,start=1.)
            with self.assertRaises(ValueError):bag_initial_pose(fixture.path,config,bag=fixture.bag,start=0.,live=True)
            fixture.bag.write_bytes(b'different bag')
            with self.assertRaises(ValueError):bag_initial_pose(fixture.path,config,bag=fixture.bag,start=0.)
        finally:fixture.temporary.cleanup()

    def test_goal_reached_notice_only_for_latest_direct_selection(self):
        from runtime.interactive import session_notice
        request=dict(task_id='rviz-session',goal_revision=3)
        status=dict(live=True,observation=dict(localization=dict(health=0,has_map_pose=True),prior=dict(valid=True)),
                    goal_intent=None,direct_goal_completion=dict(request=request))
        def stage(revision):
            return session_notice(status,selected=True,latest_selection=('rviz-session',revision))[0]
        self.assertEqual(stage(3),'goal_reached')
        self.assertEqual(stage(4),'ready')
        status['goal_intent']=dict(task_id='agent')
        self.assertEqual(stage(3),'ready')

    def test_stale_preview_and_bag_arming_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            session = InteractiveSession(live=False,safety=None,output=Path(folder))
            try:
                session.update_playback(dict(paused=True,epoch=1,source_ended=False,stamp_s=12.,offset_s=2.))
                old = session.command_generation
                session.note_command('goal',{})
                self.assertFalse(session.publish_preview({'old':True},old))
                with self.assertRaises(ValueError): session.handle('arm',{'enabled':True})
            finally: session.close()

    def test_xy_goal_does_not_invent_heading(self):
        values=[]
        bridge=ManualGoals(lambda kind,value: values.append(value) or {'accepted':True},task_id='point-test',frame='map',map_snapshot_id='map')
        bridge.point(frame='map',position=[1.,2.,3.],stamp_s=10.)
        self.assertEqual(values[0]['goal'],[1.,2.])
        self.assertEqual(values[0]['source_intent_stamp_s'],10.)


class DriverTests(unittest.TestCase):
    def setUp(self):
        self.motion=load_motion_config();self.state=DriveState(self.motion)

    def packet(self,stamp,revision=1,**values):
        return dict(mono=stamp,arm=True,arm_revision=revision,allowed=True,units=[20,0],expires_mono=stamp+.1,**values)

    def arm(self):
        for i in range(65):
            now=10.+i*.02
            self.state.receive(self.packet(now),now)
            mode=3 if self.state.state=='checking_stationary' else 1
            self.state.observe(decode_feedback(frame(mode=mode)),now)
            self.state.command(now)
        self.assertEqual(self.state.state,'armed')
        return now

    def test_only_armed_fresh_authorization_moves_and_expiry_stops(self):
        self.assertEqual(self.state.command(10.),(0,0,3))
        now=self.arm()
        self.assertEqual(self.state.command(now),(20,0,1))
        self.assertEqual(self.state.command(now+.11),(0,0,1))
        self.assertEqual(self.state.command(now+.21),(0,0,3))
        self.assertEqual(self.state.reason,'safety_watchdog')

    def test_arm_waits_for_fresh_stationary_evidence_after_speed_spikes(self):
        disturbed = set()
        for i in range(100):
            now = 10. + i * .02
            self.state.receive(self.packet(now), now)
            phase = self.state.state
            mode = 3 if phase == 'checking_stationary' else 1
            spike = phase not in disturbed and now - self.state.phase >= .46
            self.state.observe(decode_feedback(frame(mode=mode, angular=.06 if spike else 0.)), now)
            self.assertEqual(self.state.command(now)[:2], (0, 0))
            if spike:
                disturbed.add(phase)
                self.assertEqual(self.state.state, phase)
                self.assertEqual(self.state.command_reason, 'waiting_for_stationary')
                last_spike = now
            if self.state.state != phase:
                self.assertGreater(now - last_spike, .25)
            if self.state.state == 'armed':
                break
        self.assertEqual(disturbed, {'checking_stationary', 'arming'})
        self.assertEqual(self.state.state, 'armed')

    def test_arm_still_times_out_with_sustained_motion(self):
        for i in range(105):
            now = 10. + i * .02
            self.state.receive(self.packet(now), now)
            self.state.observe(decode_feedback(frame(mode=3, velocity=.018)), now)
            self.assertEqual(self.state.command(now), (0, 0, 3))
        self.assertEqual(self.state.state, 'disarmed')
        self.assertEqual(self.state.reason, 'not_stationary')

    def test_possible_command_echo_is_not_proof_of_operator_takeover(self):
        from runtime.interactive import session_notice
        now = self.arm()
        self.state.written((150, 200, 1), now)
        feedback = decode_feedback(bytes.fromhex(
            'bf010000000000004c8effffee640a06ff9c012a2801009600c8000000000087'))
        self.state.observe(feedback, now + .038)
        self.assertEqual(self.state.command(now + .038), (0, 0, 3))
        self.assertEqual(self.state.reason, 'chassis_command_echo_suspected')
        notice = session_notice(dict(chassis=dict(reason=self.state.reason)), selected=True)
        self.assertEqual(notice[0], self.state.reason)
        self.assertTrue(notice[2])

    def test_takeover_latches_until_new_operator_revision(self):
        now=self.arm()
        feedback=decode_feedback(frame());feedback['joystick_axes_raw']=[1,0]
        self.state.observe(feedback,now)
        self.state.receive(self.packet(now+.01),now+.01)
        self.assertEqual(self.state.command(now+.01),(0,0,3))
        self.assertEqual(self.state.reason,'joystick_takeover')
        self.state.receive(self.packet(now+.02,revision=2),now+.02)
        self.assertEqual(self.state.state,'checking_stationary')

    def test_stale_feedback_checksum_and_speed_limits_stop(self):
        now=self.arm()
        bad=self.packet(now+.02);bad['units']=[5000,0]
        self.state.receive(bad,now+.02)
        self.assertEqual(self.state.command(now+.02),(0,0,3))
        self.assertEqual(self.state.reason,'wire_target_over_limit')
        self.state=DriveState(self.motion);now=self.arm()
        bad=decode_feedback(frame());bad['candidate_checksum_matches']=False
        self.state.observe(bad,now)
        self.assertEqual(self.state.command(now),(0,0,3))
        self.state=DriveState(self.motion);now=self.arm()
        self.state.receive(self.packet(now+.3),now+.3)
        self.assertEqual(self.state.command(now+.3),(0,0,3))
        self.assertEqual(self.state.reason,'feedback_timeout')

    def test_unconfirmed_vehicle_template_cannot_execute(self):
        with self.assertRaises(ValueError):
            load_vehicle_profile('navigation/control/vehicle.example.yaml',self.motion,require_execution=True)

    def test_execution_gate_checks_quantized_target_and_original_clock(self):
        from perception.environment.scene import assemble_scene
        from perception.environment.layers import load_config
        from navigation.planning.planner import Planner
        from navigation.planning.continuity import reference_envelope
        from navigation.safety.shadow import ShadowSafety
        fixture=shadow_inputs()
        fixture.geometry.assumed=False;motion=dict(fixture.motion,parameters_assumed=False,
            execution_max_longitudinal_speed_mps=fixture.motion['max_forward_mps'],
            execution_max_angular_rps=fixture.motion['max_angular_rps'])
        scene=assemble_scene(fixture.scene.geometry,clock_domain='runtime_live',settings=load_config()['scene'])
        result=Planner(fixture.config,fixture.geometry,require_actual_start=True).query(fixture.req,scene=scene,now=10.,clock_domain='runtime_live')
        controller=DwaShadowController(fixture.config,motion,fixture.geometry)
        packet=controller.step(fixture.req,scene,fixture.rows,reference_envelope(result,fixture.req,scene,None),now=10.,clock_domain='runtime_live',mono=0.)
        original=copy.deepcopy(packet)
        safety=ShadowSafety(fixture.config,motion,fixture.geometry,clock_domain='runtime_live',execution=True)
        safety.command('goal',fixture.req);safety.push_grid(scene.geometry,mono=0.);safety.push_record(scene.record)
        for row in fixture.rows:safety.push_state(row)
        safety.push_packet(packet,mono=0.)
        result=safety.tick(10.,mono=0.,clock_now=lambda:10.)
        self.assertEqual(result['state'],'allowed',result)
        self.assertEqual(result['check']['status'],'free')
        self.assertGreater(result['motion_sweep']['points'][-1][0], safety.guard.settings['prediction_s'])
        self.assertEqual([x/1000 for x in result['wire_velocity_units']],result['velocity'])
        feedback_limit = safety.guard.settings['feedback_max_age_s']
        self.assertLessEqual(result['remaining_validity_s'],feedback_limit)
        self.assertEqual(packet,original)

    def test_bag_execution_is_rejected_before_gpu_or_serial_access(self):
        from runtime.__main__ import main
        with patch('sys.argv',['runtime','--bag','x.bag','--output','/tmp/unused','--execute']),self.assertRaises(ValueError):main()

    def test_serial_owner_handshake_reverse_spin_and_parent_stall(self):
        import os
        import pty
        import select
        import struct
        import tty
        from navigation.control.chassis import ChassisProcess
        master,slave=pty.openpty();tty.setraw(slave);port=os.ttyname(slave);os.close(slave)
        os.set_blocking(master,False);stop=threading.Event();writes=[];wire_limits=[]
        self.motion['controller']=dict(velocity_limit_field=1500,feedback_max_linear_mps=1.5,feedback_max_angular_rps=1.5)
        def controller():
            pending=bytearray();mode=3
            while not stop.wait(.015):
                if select.select([master],[],[],0)[0]:
                    try:pending.extend(os.read(master,4096))
                    except OSError:pass
                while len(pending)>=12:
                    start=pending.find(b'\xaf\x01')
                    if start<0:pending.clear();break
                    del pending[:start]
                    if len(pending)<12:break
                    packet=bytes(pending[:12]);del pending[:12]
                    _,_,v,w,mode,limit,error,led,checksum=struct.unpack('>2B2hBhBBB',packet)
                    writes.append((v,w,mode))
                    wire_limits.append(limit)
                try:os.write(master,frame(mode=mode))
                except OSError:pass
        emulator=threading.Thread(target=controller);emulator.start();driver=None
        try:
            with tempfile.TemporaryDirectory() as folder:
                output=Path(folder)/'chassis';driver=ChassisProcess(port,output,self.motion)

                def send_for(duration, sequence, units, *, allowed=True, reason=None):
                    deadline = time.monotonic() + duration
                    while time.monotonic() < deadline:
                        packet = self.packet(time.monotonic())
                        packet.update(allowed=allowed, units=units,
                                      diagnostics=dict(safety_sequence=sequence, reason=reason))
                        driver.channel.send(json.dumps(packet).encode())
                        time.sleep(.025)

                send_for(3., 10, [-20, 30])
                self.assertIn((-20,30,1),writes)
                self.assertTrue(wire_limits);self.assertEqual(set(wire_limits),{1500})
                send_for(.15, 11, [0, 0])
                send_for(.15, 12, [], allowed=False, reason='observation_invalid_or_stale')
                send_for(.15, 13, [-20, 30])
                # No more parent traffic: independent watchdog must restore zero/mode3.
                time.sleep(.4)
                self.assertEqual(writes[-1],(0,0,3))
                status=json.loads((output/'status.json').read_text())
                self.assertEqual(status['reason'],'safety_watchdog')
                driver.close();driver=None
                rows=[json.loads(line) for line in (output/'events.jsonl').read_text().splitlines()]
                self.assertTrue(any(row['kind']=='feedback' and row['device_measurement_stamp_s'] is None for row in rows))
                self.assertTrue(any(row['kind']=='authorization' for row in rows))
                self.assertTrue(any(row['kind']=='wire_target' and row['units']==[-20,30,1] for row in rows))
                self.assertTrue(any(row['kind']=='state' and row['reason']=='safety_watchdog' for row in rows))
                self.assertTrue(json.loads((output/'telemetry_summary.json').read_text())['complete'])
                targets = [row for row in rows if row['kind'] == 'wire_target']
                observed = {(row['command_reason'], row['safety_sequence'], row['safety_reason'],
                             tuple(row['units'])) for row in targets}
                self.assertIn(('authorized_motion', 10, None, (-20, 30, 1)), observed)
                self.assertIn(('authorized_zero', 11, None, (0, 0, 1)), observed)
                self.assertIn(('authorization_denied', 12, 'observation_invalid_or_stale', (0, 0, 1)), observed)
                self.assertIn(('authorization_expired', 13, None, (0, 0, 1)), observed)
                self.assertIn(('safety_watchdog', None, None, (0, 0, 3)), observed)
                self.assertEqual(targets[-1]['command_reason'], 'shutdown')
                self.assertIsNone(targets[-1]['command_checked_mono'])
                self.assertEqual(targets[-1]['units'], [0, 0, 3])
                expiry = next(row for row in targets if row['command_reason'] == 'authorization_expired'
                              and row['safety_sequence'] == 13)
                received = next(row for row in reversed(rows) if row['kind'] == 'authorization'
                                and row['mono'] <= expiry['command_checked_mono'])
                self.assertEqual(expiry['safety_sequence'], received['packet']['diagnostics']['safety_sequence'])
                self.assertLessEqual(received['packet']['expires_mono'], expiry['command_checked_mono'])
                self.assertLessEqual(expiry['command_checked_mono'], expiry['write_started_mono'])
        finally:
            if driver is not None:driver.close()
            stop.set();emulator.join(timeout=1);os.close(master)
