"""Ground and response probes using simulated serial feedback."""

import contextlib
import io
import json
import multiprocessing as mp
import os
import pty
import select
import struct
import tempfile
import threading
import time
import tty
import unittest
from pathlib import Path
from unittest.mock import patch

from navigation.control.chassis_protocol import decode_feedback
from navigation.control.ground_probe import (
    PulseWindow, ReceiptWindow, _serial_owner, main, probe_profile, validate_silence,
)
from navigation.control.response_probe import main as response_main, run_batch

from tests.fixtures.chassis import frame


class PulseGuardTests(unittest.TestCase):
    def ask(self,window,now=10.1,**changes):
        values=dict(heartbeat_at=now,feedback_at=now,feedback=decode_feedback(frame()))
        values.update(changes)
        return window.command(now,**values)

    def test_payload_candidate_checksum_does_not_upgrade_protocol_validation(self):
        row=decode_feedback(frame());self.assertTrue(row['candidate_checksum_matches'])
        self.assertFalse(row['checksum_verified']);self.assertFalse(row['execution_feedback'])
        corrupt=bytearray(frame());corrupt[6]^=1
        self.assertFalse(decode_feedback(corrupt)['candidate_checksum_matches'])

    def test_profile_ramp_and_deadline_cannot_be_extended_by_fresh_inputs(self):
        window=PulseWindow(10.)
        self.assertEqual(self.ask(window,10.),0.)
        self.assertAlmostEqual(self.ask(window,10.05),.012)
        self.assertEqual(self.ask(window,10.2),.03)
        self.assertEqual(self.ask(window,10.3),0.)
        self.assertEqual(self.ask(window,11.),0.)

    def test_invalid_requested_limits_are_rejected_before_resource_creation(self):
        for speed in (0.,-.01,.1001,float('nan'),float('inf'),True):
            with self.subTest(speed=speed),self.assertRaises(ValueError):probe_profile(speed=speed)
        for duration in (0.,-.1,3.01,float('nan'),True):
            with self.subTest(duration=duration),self.assertRaises(ValueError):probe_profile(pulse_s=duration)
        with tempfile.TemporaryDirectory() as folder,patch('multiprocessing.get_context') as spawn:
            output=Path(folder)/'must-not-exist'
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit) as error:
                main(['--speed','.2','--execute','--port','/not/a/device','--output',str(output)])
            self.assertEqual(error.exception.code,2);self.assertFalse(output.exists());spawn.assert_not_called()

    def test_selected_plan_never_starts_a_serial_owner(self):
        output=io.StringIO()
        with contextlib.redirect_stdout(output),patch('multiprocessing.get_context') as spawn:
            main(['--speed','.05','--pulse-s','2'])
        record=json.loads(output.getvalue());self.assertEqual(record['scope'],'plan_only_no_device_opened')
        self.assertEqual(record['profile']['linear_mps'],.05);self.assertEqual(record['profile']['pulse_s'],2.)
        spawn.assert_not_called()

    def test_silence_plan_and_invalid_requests_never_open_resources(self):
        output=io.StringIO()
        with contextlib.redirect_stdout(output),patch('multiprocessing.get_context') as spawn:
            main(['--speed','.1','--pulse-s','1.5','--silence-s','.8'])
        record=json.loads(output.getvalue());self.assertTrue(record['silence_test']['no_control_frames_during_observation'])
        self.assertEqual(record['silence_test']['duration_s'],.8);spawn.assert_not_called()
        for value in (True,0.,.19,1.51,float('nan'),float('inf')):
            with self.subTest(value=value),self.assertRaises(ValueError):validate_silence(value,probe_profile(pulse_s=1.5))
        for pulse,gap in ((.3,.8),(2.5,.8)):
            with self.assertRaises(ValueError):validate_silence(gap,probe_profile(pulse_s=pulse))
        with tempfile.TemporaryDirectory() as folder,patch('multiprocessing.get_context') as spawn:
            dest=Path(folder)/'not_created'
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                main(['--execute','--speed','.1','--pulse-s','1.5','--silence-s','.8','--port','/not/a/device','--output',str(dest)])
            self.assertFalse(dest.exists());spawn.assert_not_called()

    def test_silence_guard_never_returns_nonzero_and_allows_firmware_mode_change(self):
        window=PulseWindow(10.,expect_inhibited=False,duration=.8,speed=.1,silence=True)
        self.assertEqual(self.ask(window,10.1,feedback=decode_feedback(frame(mode=3))),0.)
        self.assertIsNone(window.reason)
        self.assertEqual(self.ask(window,10.2,feedback=decode_feedback(frame(velocity=.05))),0.)
        row=decode_feedback(frame());row['joystick_axes_raw']=[1,0]
        self.assertEqual(self.ask(window,10.3,feedback=row),0.);self.assertEqual(window.reason,'joystick_takeover')
        stale=PulseWindow(10.,expect_inhibited=False,duration=.8,silence=True)
        self.assertEqual(self.ask(stale,10.2,heartbeat_at=9.),0.)
        self.assertEqual(stale.reason,'parent_heartbeat_lost')

    def test_fixed_reverse_and_spins_have_separate_units_caps_and_directions(self):
        reverse=PulseWindow(10.,expect_inhibited=False,duration=2.,maneuver='reverse')
        self.assertEqual(self.ask(reverse,10.5,feedback=decode_feedback(frame(velocity=-.04))),-.05)
        self.assertEqual(reverse.angular_command(10.5),0.)
        self.assertEqual(self.ask(reverse,12.),0.)
        for kind,direction in [('spin_left',1),('spin_right',-1)]:
            window=PulseWindow(10.,expect_inhibited=False,duration=2.,maneuver=kind)
            self.assertEqual(self.ask(window,10.5,feedback=decode_feedback(frame(angular=direction*.1))),0.)
            self.assertIsNone(window.reason)
            self.assertEqual(window.angular_command(10.5),direction*.1)
            self.assertEqual(window.angular_command(12.),0.)
            self.assertEqual(self.ask(window,10.6,heartbeat_at=9.),0.)
            self.assertEqual(window.angular_command(10.6),0.)

    def test_spin_rejects_translation_and_cannot_be_silence_mode(self):
        window=PulseWindow(10.,expect_inhibited=False,maneuver='spin_left')
        self.assertEqual(self.ask(window,10.1,feedback=decode_feedback(frame(velocity=.061,angular=.1))),0.)
        self.assertEqual(window.reason,'unexpected_translation_during_spin');self.assertEqual(window.angular_command(10.1),0.)
        with self.assertRaises(ValueError):PulseWindow(10.,silence=True,maneuver='reverse')
        for kind in ('reverse','spin_left','spin_right'):
            with self.assertRaises(ValueError):probe_profile(maneuver=kind,speed=.1)

    def test_spin_sustained_small_translation_still_aborts(self):
        for sign in (-1,1):
            window=PulseWindow(10.,expect_inhibited=False,duration=2.,maneuver='spin_left',angular_speed=.2)
            for now in (10.1,10.15,10.2,10.25):
                self.ask(window,now,feedback=decode_feedback(frame(velocity=sign*.04,angular=.1)))
                self.assertIsNone(window.reason)
            self.ask(window,10.3,feedback=decode_feedback(frame(velocity=sign*.04,angular=.1)))
            self.assertEqual(window.reason,'unexpected_translation_during_spin')
            self.assertEqual(window.angular_command(10.3),0.)

    def test_spin_sustained_reverse_still_aborts_both_directions(self):
        for kind,sign in [('spin_left',1),('spin_right',-1)]:
            window=PulseWindow(10.,expect_inhibited=False,duration=2.,maneuver=kind,angular_speed=.2)
            for i in range(4):
                self.ask(window,10.1+i*.05,feedback=decode_feedback(frame(angular=-sign*.06)))
                self.assertIsNone(window.reason)
            self.ask(window,10.3,feedback=decode_feedback(frame(angular=-sign*.06)))
            self.assertEqual(window.reason,'unexpected_spin_direction')
            self.assertEqual(window.angular_command(10.3),0.)
            self.ask(window,10.35,feedback=decode_feedback(frame(angular=sign*.2)))
            self.assertEqual(window.reason,'unexpected_spin_direction')

    def test_nonforward_plans_and_incompatible_options_do_not_open_resources(self):
        with patch('multiprocessing.get_context') as spawn:
            with contextlib.redirect_stdout(io.StringIO()):main(['--maneuver','spin_right','--pulse-s','2'])
            spawn.assert_not_called()
            for extra in (['--maneuver','reverse','--speed','.1'],['--maneuver','spin_left','--pulse-s','2','--silence-s','.5'],['--maneuver','reverse','--execute']):
                with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):main(extra)
            spawn.assert_not_called()

    def test_startup_turn_does_not_disable_hard_limits(self):
        window=PulseWindow(10.,expect_inhibited=False,duration=3.)
        turning=decode_feedback(frame(angular=.058))
        for i in range(1,20):self.assertGreater(self.ask(window,10+i*.05,feedback=turning),0.)
        self.assertEqual(window.stage,'startup');self.assertIsNone(window.reason)
        for i in range(20,30):self.assertGreater(self.ask(window,10+i*.05),0.)
        self.assertEqual(window.stage,'steady')
        hard=PulseWindow(10.,expect_inhibited=False)
        self.assertEqual(self.ask(hard,feedback=decode_feedback(frame(angular=.16))),0.)
        self.assertEqual(hard.reason,'unexpected_velocity')

    def test_sustained_turn_after_startup_stops_and_remains_latched(self):
        window=PulseWindow(10.,expect_inhibited=False,duration=3.)
        turning=decode_feedback(frame(angular=.058))
        for i in range(1,28):self.assertGreater(self.ask(window,10+i*.05,feedback=turning),0.)
        self.assertEqual(self.ask(window,11.4,feedback=turning),0.)
        self.assertEqual(window.reason,'persistent_unexpected_turn')
        self.assertEqual(self.ask(window,11.45),0.)

    def test_receipt_window_rejects_duplicates_bursts_and_long_gaps(self):
        window=ReceiptWindow(.4,5,.25)
        for t in (10.,10.,10.001,10.002,10.003,10.004):window.push(t,[.03,.06])
        self.assertIsNone(window.average())
        window.push(10.4,[.03,.06]);self.assertIsNone(window.average())
        for i in range(1,9):window.push(10.4+i*.05,[.03,.06])
        self.assertAlmostEqual(window.average()['mean_angular_rps'],.06)

    def test_stale_or_disconnected_inputs_latch_zero(self):
        for changes,reason in ((dict(heartbeat_at=9.),'parent_heartbeat_lost'),
                (dict(parent_alive=False),'parent_heartbeat_lost'),(dict(feedback_at=9.),'serial_feedback_stale'),
                (dict(feedback_at=11.),'serial_feedback_stale')):
            window=PulseWindow(10.)
            with self.subTest(reason=reason):
                self.assertEqual(self.ask(window,**changes),0.);self.assertEqual(window.reason,reason)
                self.assertEqual(self.ask(window,10.2),0.)

    def test_corruption_takeover_and_mode_changes_abort_without_recovery(self):
        for fields,reason in ((dict(candidate_checksum_matches=False),'candidate_checksum_mismatch'),
                (dict(mode_raw=3),'raw_mode_changed'),(dict(joystick_axes_raw=[1,0]),'joystick_takeover'),
                (dict(velocity_mps_rps=[.2,0]),'unexpected_velocity')):
            window=PulseWindow(10.);row=decode_feedback(frame());row.update(fields)
            with self.subTest(reason=reason):
                self.assertEqual(self.ask(window,feedback=row),0.);self.assertEqual(window.reason,reason)
                self.assertEqual(self.ask(window,10.2),0.)

    def test_inhibited_motion_or_wrong_direction_is_not_accepted(self):
        window=PulseWindow(10.,expect_inhibited=True)
        self.assertEqual(self.ask(window,feedback=decode_feedback(frame(velocity=.02))),0.)
        self.assertEqual(window.reason,'motion_while_inhibited')
        window=PulseWindow(10.,expect_inhibited=False)
        self.assertEqual(self.ask(window,feedback=decode_feedback(frame(velocity=-.02))),0.)
        self.assertEqual(window.reason,'unexpected_motion_direction')

    def test_reversed_or_nonfinite_clock_cannot_produce_motion(self):
        window=PulseWindow(10.);self.ask(window,10.1)
        self.assertEqual(self.ask(window,10.05),0.)
        self.assertEqual(window.reason,'monotonic_clock_invalid')
        self.assertEqual(self.ask(PulseWindow(10.),float('nan')),0.)


class SerialOwnerTests(unittest.TestCase):
    def exercise(self,disconnect_on_motion=False,simulate_motion=False,pulse_s=.3,speed=.03,stop_jitter_s=0.,
                 silence_s=None,firmware_timeout_s=None,disconnect_during_silence=False,drop_silence_feedback=False,
                 expect_silence_entry_failure=False,maneuver='forward',angular_speed=None):
        master,slave=pty.openpty();tty.setraw(slave);port=os.ttyname(slave)
        os.set_blocking(master,False);halt=threading.Event();moving=threading.Event();writes=[];silencing=threading.Event()
        def controller():
            pending=bytearray();mode=3;velocity=0.;rotation=0.;stopped_at=None;next_emit=time.monotonic();last_command=None
            while not halt.is_set():
                if select.select([master],[],[],.005)[0]:
                    try:data=os.read(master,4096)
                    except OSError:data=b''
                    pending.extend(data)
                    while len(pending)>=12:
                        start=pending.find(b'\xaf\x01')
                        if start<0:pending.clear();break
                        del pending[:start]
                        if len(pending)<12:break
                        packet=bytes(pending[:12]);del pending[:12]
                        before_mode=mode
                        _,_,linear,angular,mode,limit,error,led,checksum=struct.unpack('>2B2hBhBBB',packet)
                        if checksum!=(0xAF+1+linear+angular+mode+limit+error)&255:continue
                        writes.append((time.monotonic(),linear,angular,mode))
                        last_command=time.monotonic()
                        velocity=linear/1000. if simulate_motion else 0.
                        rotation=angular/1000. if simulate_motion else 0.
                        if linear or angular:moving.set()
                        if before_mode==1 and mode==3 and moving.is_set():stopped_at=time.monotonic()
                if firmware_timeout_s is not None and last_command is not None and mode==1 and time.monotonic()-last_command>firmware_timeout_s:
                    velocity=rotation=0.
                if time.monotonic()>=next_emit:
                    jitter=stopped_at is not None and time.monotonic()-stopped_at<stop_jitter_s
                    if not (drop_silence_feedback and silencing.is_set() and mode==1):
                        try:os.write(master,frame(mode=mode,velocity=.018 if jitter else velocity,angular=rotation))
                        except OSError:pass
                    next_emit=time.monotonic()+.025
        emulator=threading.Thread(target=controller);emulator.start()
        context=mp.get_context('spawn');parent,child=context.Pipe()
        worker=None
        try:
            with tempfile.TemporaryDirectory() as directory:
                selected=probe_profile(speed=speed if maneuver=='forward' else None,pulse_s=pulse_s,maneuver=maneuver,angular_speed=angular_speed)
                worker=context.Process(target=_serial_owner,args=(child,port,directory,not simulate_motion and silence_s is None,pulse_s,
                    speed if maneuver=='forward' else None,silence_s,maneuver,angular_speed));worker.start();child.close()
                os.close(slave);slave=None
                began=time.monotonic();result=None;disconnected=False
                while worker.is_alive() and time.monotonic()-began<10:
                    if ((disconnect_on_motion and moving.is_set()) or (disconnect_during_silence and silencing.is_set())) and not disconnected:
                        parent.close();disconnected=True
                    if not disconnected:
                        try:
                            parent.send(('heartbeat',time.monotonic()))
                        except BrokenPipeError:
                            # The child may close the pipe after sending its terminal report
                            # but before is_alive() reflects its exit.
                            self.assertTrue(parent.poll(.02))
                            result=parent.recv()
                            self.assertTrue(result.get('done'),result)
                            break
                        if parent.poll(.02):
                            message=parent.recv()
                            if message.get('phase')=='firmware_command_silence':silencing.set()
                            if message.get('done'):result=message;break
                    else:time.sleep(.02)
                worker.join(timeout=3.)
                self.assertFalse(worker.is_alive(),'Serial owner did not finish its bounded test')
                self.assertEqual(worker.exitcode,0)
                report=json.loads((Path(directory)/'result.json').read_text())
                events=[json.loads(s) for s in (Path(directory)/'events.jsonl').read_text().splitlines()]
                self.assertTrue(report['stop_feedback_observed'],report)
                self.assertFalse(report['motion_verified']);self.assertFalse(report['execution_feedback'])
                # Disconnection may happen before the first moving reply is read.
                # This scenario checks independent zero recovery, not response capture.
                if not (disconnect_on_motion and simulate_motion):
                    self.assertEqual(report['nonzero_candidate_feedback_observed'],simulate_motion)
                self.assertTrue(moving.is_set(),'Simulated serial controller received no nonzero test frame')
                self.assertEqual(writes[-1][1:],(0,0,3))
                self.assertLessEqual(max(abs(r[1]) for r in writes),int(selected['linear_mps']*1000))
                self.assertLessEqual(max(abs(r[2]) for r in writes),int(selected['angular_rps']*1000))
                self.assertEqual(report['profile']['linear_mps'],selected['linear_mps'])
                self.assertEqual(report['profile']['pulse_s'],pulse_s)
                if stop_jitter_s:self.assertGreater(report['stop_confirmation_elapsed_s'],1.1)
                self.assertFalse(report['stop_confirmation_timed_out'])
                self.assertIsNotNone(report['response_summary'])
                if selected['angular_rps']:self.assertTrue(all(r[1]==0 for r in writes))
                else:self.assertTrue(all(r[2]==0 for r in writes))
                self.assertEqual(report['nonzero_frames'],sum(r[1]!=0 or r[2]!=0 for r in writes))
                for row in events:
                    if row['kind']=='write':
                        wire=int.from_bytes(bytes.fromhex(row['frame_hex'])[2:4],byteorder='big',signed=True)/1000.
                        self.assertEqual(row['linear_mps'],wire)
                if disconnect_on_motion or disconnect_during_silence:
                    self.assertFalse(report['completed']);self.assertIn('Parent',report['error'])
                    first_motion=next(r['mono'] for r in events if r['kind']=='phase' and r['name']=='firmware_command_silence') if disconnect_during_silence else next(r[0] for r in writes if r[1] or r[2])
                    after=next(r[0] for r in writes if r[0]>first_motion and r[1]==0 and r[2]==0)
                    self.assertLess(after-first_motion,.5)
                elif drop_silence_feedback:
                    self.assertFalse(report['completed']);self.assertIn('feedback',report['error'].lower())
                elif expect_silence_entry_failure:
                    self.assertFalse(report['completed']);self.assertIn('Moving neutral feedback required',report['error'])
                else:
                    self.assertTrue(report['completed'],report)
                    start=next(r['mono'] for r in events if r['kind']=='phase' and r['name']=='single_'+maneuver+'_pulse')
                    self.assertTrue(all(r['mono']-start<pulse_s+.03 for r in events if r['kind']=='write' and (r['linear_mps'] or r['angular_rps'])))
                return report,events,writes
        finally:
            if worker is not None and worker.is_alive():worker.kill();worker.join()
            parent.close();halt.set();emulator.join(timeout=1);os.close(master)
            if slave is not None:os.close(slave)

    def test_fixed_pulse_restores_zero_and_original_mode(self):self.exercise()
    def test_parent_disconnect_during_pulse_stops_without_parent_help(self):self.exercise(disconnect_on_motion=True)
    def test_stop_confirmation_waits_for_stable_feedback_after_jitter(self):self.exercise(simulate_motion=True,stop_jitter_s=1.25)

    def test_firmware_silence_observes_stop_without_sending_zero_first(self):
        report,events,_=self.exercise(simulate_motion=True,pulse_s=1.2,speed=.08,silence_s=.6,firmware_timeout_s=.15)
        proof=report['silence_test'];self.assertTrue(proof['stationary_before_rescue'])
        self.assertFalse(proof['firmware_watchdog_verified'])
        self.assertLess(proof['confirmation_delay_from_last_write_s'],.6)
        self.assertFalse(any(r['kind']=='write' and proof['started_mono']<=r['mono']<=proof['ended_mono'] for r in events))
        self.assertTrue(all(r['linear_mps']==0 for r in events if r['kind']=='write' and r['mono']>=proof['started_mono']))
        self.assertLess(report['response_summary']['command_window_elapsed_s'],1.25)
        self.assertGreater(report['response_summary']['silence_window_elapsed_s'],.2)

    def test_missing_firmware_watchdog_requires_zero_rescue_and_never_claims_stop_before_it(self):
        report,events,_=self.exercise(simulate_motion=True,pulse_s=1.2,speed=.08,silence_s=.5)
        proof=report['silence_test'];self.assertFalse(proof['stationary_before_rescue'])
        self.assertEqual(proof['status'],'not_observed_within_window')
        self.assertTrue(report['stop_feedback_observed'])
        self.assertLess(proof['elapsed_from_last_write_s'],.56)
        self.assertFalse(any(r['kind']=='write' and proof['started_mono']<=r['mono']<=proof['ended_mono'] for r in events))

    def test_silence_preserves_parent_disconnect_and_feedback_loss_stop(self):
        for options in [dict(disconnect_during_silence=True),dict(drop_silence_feedback=True)]:
            with self.subTest(options=options):
                report,_,_=self.exercise(simulate_motion=True,pulse_s=1.2,speed=.08,silence_s=.7,**options)
                self.assertEqual(report['silence_test']['status'],'aborted')
                self.assertFalse(report['silence_test']['stationary_before_rescue'])
                self.assertLess(report['silence_test']['elapsed_from_last_write_s'],.5)

    def test_no_moving_feedback_prevents_silence_experiment(self):
        report,events,_=self.exercise(pulse_s=1.2,speed=.08,silence_s=.5,expect_silence_entry_failure=True)
        self.assertEqual(report['silence_test']['status'],'not_started')
        self.assertFalse(any(r.get('name')=='firmware_command_silence' for r in events))

    def test_fixed_reverse_restores_zero_and_does_not_send_forward_or_rotation(self):
        report,_,writes=self.exercise(simulate_motion=True,pulse_s=1.,maneuver='reverse')
        self.assertTrue(any(r[1]<0 for r in writes));self.assertTrue(all(r[1]<=0 and r[2]==0 for r in writes))

    def test_faster_spin_parent_disconnect_keeps_independent_zero_recovery(self):
        self.exercise(disconnect_on_motion=True,simulate_motion=True,pulse_s=2.,maneuver='spin_left',angular_speed=.2)


class ResponseBatchTests(unittest.TestCase):
    def fake_segment(self,command,console,*,fail=False):
        kind=command[command.index('--maneuver')+1]
        speed=float(command[command.index('--speed')+1]) if '--speed' in command else None
        output=Path(command[command.index('--output')+1]);output.mkdir()
        profile=probe_profile(maneuver=kind,speed=speed,pulse_s=2.)
        result=dict(profile=profile,completed=not fail,stop_feedback_observed=True,stop_confirmation_timed_out=False,
            nonzero_candidate_feedback_observed=True,error='ProbeAbort: joystick_takeover' if fail else None)
        (output/'result.json').write_text(json.dumps(result))
        return int(fail)

    def test_safety_abort_ends_batch_without_a_later_maneuver(self):
        calls=[]
        def fake(command,console):
            calls.append(command);return self.fake_segment(command,console,fail=len(calls)==2)
        with tempfile.TemporaryDirectory() as folder,patch('navigation.control.response_probe._run_segment',side_effect=fake),contextlib.redirect_stdout(io.StringIO()):
            result=run_batch('/not/a/device',Path(folder)/'batch')
            saved=json.loads((Path(folder)/'batch/summary.json').read_text())
        self.assertEqual(len(calls),2);self.assertFalse(result['all_command_sequences_completed'])
        self.assertFalse(result['stages'][-1]['safe_to_continue']);self.assertEqual(result,saved)

    def test_missing_explicit_hardware_arguments_never_creates_output(self):
        with patch('navigation.control.response_probe.run_batch') as execute,contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
            response_main(['--execute'])
        execute.assert_not_called()
