"""Synthetic chassis serial, process-loss and telemetry tests; no real device."""

import json
import os
import pty
import select
import socket
import struct
import tempfile
import threading
import time
import tty
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from navigation.control.chassis import (
    COMMAND_PERIOD_S, SERIAL_RELEASE_S, ChassisProcess, DriveState, _command_due, _owner, _read_available,
)
from navigation.control.chassis_protocol import decode_feedback
from navigation.control.commissioning import CommissioningPlan, ramp_duration
from navigation.control.telemetry import ChassisTelemetry
from navigation.planning.motion import load_motion_config

from tests.fixtures.chassis import frame


class SerialOwnerLossTests(unittest.TestCase):
    def test_disconnect_during_ownership_check_retries_and_reports_terminal_error(self):
        from runtime.session import InteractiveSession

        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'chassis'
            link = Path(folder) / 'controller'
            first_master, first_slave = pty.openpty()
            next_master, next_slave = pty.openpty()
            self.addCleanup(lambda: os.close(first_master) if first_master is not None else None)
            self.addCleanup(os.close, next_master)
            first_port, next_port = os.ttyname(first_slave), os.ttyname(next_slave)
            os.close(first_slave)
            os.close(next_slave)
            link.symlink_to(first_port)
            epoch = SimpleNamespace(value=0)
            calls = []

            def verify(args, **_):
                nonlocal first_master
                calls.append(args[1])
                if len(calls) == 1:
                    link.unlink()
                    os.close(first_master)
                    first_master = None
                    link.symlink_to(next_port)
                    return SimpleNamespace(returncode=1, stdout='')
                return SimpleNamespace(returncode=0, stdout=f'{os.getpid()} {os.getpid() + 1}')

            # Hand the owner an existing socket while running it in this process.
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as owner_socket, \
                    patch('navigation.control.chassis.socket.socket', return_value=owner_socket), \
                    patch('navigation.control.chassis.signal.signal'), patch('subprocess.run', side_effect=verify):
                _owner(SimpleNamespace(detach=owner_socket.fileno), link, output, load_motion_config(), serial_link=epoch)
            self.assertEqual(calls, [first_port, next_port])
            chassis = json.loads((output / 'status.json').read_text())
            self.assertEqual(chassis['state'], 'unavailable')
            self.assertFalse(chassis['serial_ready'])
            self.assertTrue(chassis['serial_owner_stopped'])
            self.assertIn('Serial port is already in use', chassis['reason'])
            session = InteractiveSession.__new__(InteractiveSession)
            session.execute, session.output = True, Path(folder)
            session.safety = SimpleNamespace(serial_link_epoch=epoch.value)
            self.assertEqual(session._chassis_status()['reason'], chassis['reason'])

    def test_serial_reopen_rejects_previous_link_authorizations(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'chassis'
            link = Path(folder) / 'controller'

            def attach():
                master, slave = pty.openpty()
                tty.setraw(slave)
                link.symlink_to(os.ttyname(slave))
                os.close(slave)
                os.set_blocking(master, False)
                return master

            master = attach()
            driver = ChassisProcess(link, output, load_motion_config(), recover_serial=True)
            mode = 3
            buffered = bytearray()

            def pump(duration, epoch, *, arm=False):
                nonlocal mode
                commands = []
                deadline = time.monotonic() + duration
                while time.monotonic() < deadline:
                    now = time.monotonic()
                    driver.channel.send(json.dumps(dict(
                        mono=now, arm=arm, arm_revision=epoch + int(arm), allowed=arm, serial_link_epoch=epoch,
                        units=[20, 0] if arm else [0, 0], expires_mono=now + .1)).encode())
                    try:
                        buffered.extend(os.read(master, 4096))
                    except OSError:
                        pass
                    while len(buffered) >= 12:
                        _, _, v, w, mode, _, _, _, _ = struct.unpack('>2B2hBhBBB', buffered[:12])
                        del buffered[:12]
                        commands.append((v, w, mode))
                    try:
                        os.write(master, frame(mode=mode))
                    except OSError:
                        pass
                    time.sleep(.02)
                return commands

            try:
                pump(1.5, 1)
                self.assertEqual(driver.serial_link.value, 1)
                self.assertIn((20, 0, 1), pump(1.5, 1, arm=True))
                link.unlink()
                os.close(master)
                master = None
                deadline = time.monotonic() + 2.
                while driver.serial_link.value != 2 and time.monotonic() < deadline:
                    time.sleep(.02)
                self.assertEqual(driver.serial_link.value, 2)
                self.assertTrue(driver.process.is_alive())
                master = attach()
                buffered.clear()
                mode = 3
                stale = pump(1.5, 1, arm=True)
                self.assertEqual(driver.serial_link.value, 3)
                self.assertTrue(stale)
                self.assertEqual(set(stale), {(0, 0, 3)})
                self.assertEqual(set(pump(.35, 3)), {(0, 0, 3)})
                self.assertTrue(json.loads((output/'status.json').read_text())['serial_ready'])
                # Explicit operator arming normally carries a new arm revision.
                self.assertIn((20, 0, 1), pump(1.5, 3, arm=True))
            finally:
                driver.close()
                if master is not None:
                    os.close(master)

    def test_owner_killed_after_motion_cannot_stop_a_controller_without_watchdog(self):
        # This emulator deliberately holds the last command forever: it models
        # one possible controller, not the behavior of the real wheelchair.
        master, slave = pty.openpty()
        tty.setraw(slave)
        port = os.ttyname(slave)
        os.close(slave)
        os.set_blocking(master, False)
        shutdown = threading.Event()
        seen_motion = threading.Event()
        commands = []

        def controller():
            pending = bytearray()
            mode = 3
            while not shutdown.wait(.01):
                if select.select([master], [], [], 0)[0]:
                    try:
                        pending.extend(os.read(master, 4096))
                    except OSError:
                        pass
                while len(pending) >= 12:
                    start = pending.find(b'\xaf\x01')
                    if start < 0:
                        pending.clear()
                        break
                    del pending[:start]
                    if len(pending) < 12:
                        break
                    packet = bytes(pending[:12])
                    del pending[:12]
                    _, _, v, w, mode, _, _, _, _ = struct.unpack('>2B2hBhBBB', packet)
                    commands.append((v, w, mode))
                    if v != 0 or w != 0:
                        seen_motion.set()
                try:
                    os.write(master, frame(mode=mode))
                except OSError:
                    pass

        emulator = threading.Thread(target=controller)
        emulator.start()
        driver = None
        try:
            with tempfile.TemporaryDirectory() as folder:
                motion = load_motion_config()
                motion['controller'] = dict(velocity_limit_field=1500,
                    feedback_max_linear_mps=1.5, feedback_max_angular_rps=1.5)
                driver = ChassisProcess(port, Path(folder) / 'chassis', motion)
                deadline = time.monotonic() + 5.
                while not seen_motion.is_set() and time.monotonic() < deadline:
                    now = time.monotonic()
                    packet = dict(mono=now, arm=True, arm_revision=1, allowed=True,
                                  units=[20, 0], expires_mono=now+.1)
                    driver.channel.send(json.dumps(packet).encode())
                    time.sleep(.025)
                self.assertTrue(seen_motion.is_set(), 'Synthetic controller did not reach motion')
                driver.process.kill()
                driver.process.join(timeout=2.)
                self.assertFalse(driver.process.is_alive())
                time.sleep(.35)
                self.assertEqual(commands[-1], (20, 0, 1),
                                 'No code remains to send a stop after owner death')
                driver.close()
                driver = None
        finally:
            if driver is not None:
                driver.close()
            shutdown.set()
            emulator.join(timeout=1.)
            os.close(master)


class SerialPacingTests(unittest.TestCase):
    def test_read_distinguishes_would_block_from_disconnect(self):
        with patch('navigation.control.chassis.os.read', side_effect=BlockingIOError):
            self.assertIsNone(_read_available(5))
        with patch('navigation.control.chassis.os.read', return_value=b''):
            with self.assertRaisesRegex(RuntimeError, 'Serial input disconnected'):
                _read_available(5)
        with patch('navigation.control.chassis.os.read', return_value=b'abc'):
            self.assertEqual(_read_available(5),b'abc')

    def test_stop_and_disarm_are_due_immediately(self):
        self.assertTrue(_command_due(1., 1.05, (20, 0, 1), (0, 0, 1)))
        self.assertTrue(_command_due(1., 1.05, (0, 0, 1), (0, 0, 3)))
        self.assertFalse(_command_due(1., 1.05, (0, 0, 3), (0, 0, 3)))
        self.assertFalse(_command_due(1., 1.05, (20, 0, 1), (30, 0, 1)))
        self.assertTrue(_command_due(1.05, 1.05, (20, 0, 1), (30, 0, 1)))

    def test_fragmented_feedback_does_not_flood_serial_writes(self):
        master, slave = pty.openpty()
        tty.setraw(slave)
        port = os.ttyname(slave)
        os.close(slave)
        os.set_blocking(master, False)
        stop = threading.Event()

        def controller():
            packet = frame(mode=3)
            index = 0
            while not stop.wait(.001):
                if select.select([master], [], [], 0)[0]:
                    try:
                        os.read(master, 4096)
                    except OSError:
                        pass
                try:
                    os.write(master, packet[index:index+1])
                    index = (index+1) % len(packet)
                except OSError:
                    pass

        worker = threading.Thread(target=controller)
        worker.start()
        driver = None
        try:
            with tempfile.TemporaryDirectory() as folder:
                output = Path(folder) / 'chassis'
                driver = ChassisProcess(port, output, load_motion_config())
                deadline = time.monotonic() + 1.5
                while time.monotonic() < deadline:
                    now = time.monotonic()
                    packet = dict(mono=now, arm=False, arm_revision=0,
                                  allowed=False, units=[0, 0], expires_mono=now+.1)
                    driver.channel.send(json.dumps(packet).encode())
                    time.sleep(.05)
                cutoff = time.monotonic()
                driver.close()
                driver = None
                rows = [json.loads(line) for line in (output/'events.jsonl').read_text().splitlines()]
                writes = [r for r in rows if r['kind']=='wire_target']
                states = [r for r in rows if r['kind']=='state']
                # Shutdown writes use a separate fixed cleanup cadence.
                times = [r['mono'] for r in writes if r['mono'] < cutoff]
                self.assertTrue(any(r['kind']=='feedback' for r in rows))
                self.assertGreaterEqual(len(times), 15)
                self.assertLess(len(times), 65)
                self.assertTrue(all(b-a >= COMMAND_PERIOD_S-.005 for a,b in zip(times,times[1:])))
                self.assertTrue(all(not r['units'][0] and not r['units'][1] for r in writes))
                cleanup, restore, closed = [r for r in rows if r['kind'] in
                                            ('serial_cleanup', 'serial_restore', 'serial_closed')]
                self.assertLessEqual(restore['mono'], closed['mono'])
                self.assertIsInstance(cleanup['restore_hupcl'], bool)
                trailing = [r for r in rows if r['kind']=='feedback' and r.get('cleanup')]
                self.assertTrue(trailing)
                self.assertTrue(all(cleanup['mono'] <= r['mono'] <= restore['mono']
                                    and r['feedback']['mode_raw']==3 for r in trailing))
                stops = [r for r in writes if r['mono'] >= cleanup['mono']]
                self.assertGreaterEqual(len(stops), 15)
                self.assertTrue(all(r['units']==[0,0,3] for r in stops))
                quiet, end = [r for r in rows if r['kind'] in ('serial_quiet', 'serial_quiet_end')]
                self.assertLessEqual(stops[-1]['mono'], quiet['mono'])
                self.assertGreaterEqual(restore['mono'] - quiet['mono'], SERIAL_RELEASE_S - .01)
                self.assertTrue(end['zero_mode3_observed'])
                self.assertFalse(any(r['kind']=='wire_target' and r['mono'] >= quiet['mono'] for r in rows))
                self.assertFalse(any('BlockingIOError' in str(r.get('reason')) for r in states))
        finally:
            if driver is not None:
                driver.close()
            stop.set()
            worker.join(timeout=1.)
            os.close(master)


class CommissioningHoldTests(unittest.TestCase):
    def authorize(self, state, now, *, units=(0, -20), allowed=True, arm=True, revision=1, reason=None):
        mode = 3 if state.state == 'checking_stationary' else 1
        state.observe(decode_feedback(frame(mode=mode)), now)
        packet = dict(mono=now, arm=arm, arm_revision=revision, allowed=allowed,
                      units=list(units), expires_mono=now + .1, diagnostics=dict(reason=reason))
        state.receive(packet, now)
        return state.command(now)

    def test_switch_requires_retirement_zero_write_and_matching_plan_then_rearms(self):
        motion = load_motion_config()
        with tempfile.TemporaryDirectory() as folder:
            def frozen(token, angular, hold):
                path = Path(folder) / 'plans' / token / 'request.json'
                path.parent.mkdir(parents=True)
                rate = motion['max_angular_acceleration_rps2']
                linear_rate = motion['max_acceleration_mps2']
                path.write_text(json.dumps(dict(token=token, linear_mps=0., angular_rps=angular,
                    hold_s=ramp_duration(0., angular, linear_rate, rate)+hold, target_hold_s=hold,
                    linear_accel_mps2=linear_rate, angular_accel_rps2=rate)))
                return CommissioningPlan.load(path, motion)

            first = frozen('a'*32, -.0209, .125)
            second = frozen('b'*32, .031, .25)
            state = DriveState(motion, commissioning=first, vehicle_limits=motion)

            def send(plan, revision, now, *, arm=False, units=(0, 0), previous=None, retired=False, binding=None, sent=None):
                packet = dict(mono=now if sent is None else sent, arm=arm, arm_revision=revision, allowed=arm, units=list(units),
                    expires_mono=now+.1, commissioning_binding=plan.binding if binding is None else binding,
                    commissioning_token=plan.token, commissioning_retired=retired)
                if previous is not None:
                    packet['commissioning_previous_token'] = previous.token
                state.receive(packet, now)
                return state.command(now)

            def run_handshake(plan, revision, start, units):
                for step in range(50):
                    now = start + step*.025
                    mode = 3 if state.state == 'checking_stationary' else 1
                    state.observe(decode_feedback(frame(mode=mode)), now)
                    command = send(plan, revision, now, arm=True, units=units)
                self.assertEqual(state.state, 'armed')
                self.assertEqual(command, (*units, 1))
                state.written(command, now)
                return now

            first_stop = run_handshake(first, 1, 10., (0, -20)) + .01
            self.assertEqual(send(second, 3, first_stop, previous=first), (0, -20, 1))
            self.assertEqual(state.commissioning_token, first.token)
            self.assertEqual(send(first, 2, first_stop+.01, retired=True), (0, 0, 3))
            send(second, 3, first_stop+.02, previous=first)
            self.assertEqual(state.commissioning_token, first.token)
            state.written((0, 0, 3), first_stop+.02)
            send(second, 3, first_stop+.03, previous=first, binding='wrong')
            self.assertEqual(state.commissioning_token, first.token)
            self.assertEqual(state.reason, 'commissioning_segment_invalid')
            send(second, 3, first_stop+.04, previous=first)
            send(second, 3, first_stop+.05, previous=first)
            self.assertEqual((state.commissioning_token, state.revision), (second.token, 3))
            self.assertFalse(state.feedback)
            self.assertEqual(state.command(first_stop+.05), (0, 0, 3))
            self.assertEqual(send(first, 99, first_stop+.06, arm=True, units=(0, -20)), (0, 0, 3))
            self.assertEqual(send(first, 100, first_stop+.07, previous=second), (0, 0, 3))
            self.assertEqual((state.commissioning_token, state.revision), (second.token, 3))
            second_start = run_handshake(second, 4, first_stop+.08, (0, 31))
            self.assertEqual(state.hold_deadline, second_start+.25)
            self.assertEqual(send(first, 101, second_start+.01, arm=True, units=(0, -20)), (0, 31, 1))
            self.assertEqual(send(second, 3, second_start+.02, previous=first, sent=first_stop+.05), (0, 31, 1))
            self.assertEqual((state.commissioning_token, state.revision), (second.token, 4))
            for delay in (.05, .10, .15, .20):
                send(second, 4, second_start+delay, arm=True, units=(0, 31))
            self.assertEqual(state.command(second_start+.25), (0, 0, 3))
            self.assertEqual(state.reason, 'commissioning_hold_complete')

    def arm(self):
        plan = SimpleNamespace(target=(0., -.0209), target_hold_s=.125)
        state = DriveState(load_motion_config(), commissioning=plan)
        for step in range(49):
            now = 10. + step * .025
            self.authorize(state, now, units=(0, -10))
        self.assertEqual(state.state, 'armed')
        return state, now

    def test_timer_begins_at_successful_quantized_target_write_and_disarms_on_deadline(self):
        state, now = self.arm()
        self.assertEqual(self.authorize(state, now + .025), (0, -20, 1))
        state.written((0, -19, 1), now + .05)
        self.assertIsNone(state.hold_deadline)
        first_write = now + .075
        state.written((0, -20, 1), first_write)
        self.assertEqual(self.authorize(state, first_write + .025), (0, -20, 1))
        state.written((0, -20, 1), first_write + .05)
        self.assertEqual(self.authorize(state, first_write + .075), (0, -20, 1))
        deadline = first_write + .125
        self.assertEqual(state.hold_deadline, deadline)
        self.assertEqual(self.authorize(state, deadline - .001), (0, -20, 1))
        self.assertEqual(state.command_reason, 'authorized_motion')
        self.assertIs(state.command_authorization, state.decision)
        self.assertEqual(state.command(deadline), (0, 0, 3))
        self.assertTrue(_command_due(deadline, deadline + .02, (0, -20, 1), (0, 0, 3)))
        self.assertEqual(state.reason, 'commissioning_hold_complete')
        self.assertEqual(state.command_reason, 'commissioning_hold_complete')
        self.assertIsNone(state.command_authorization)
        self.assertEqual(self.authorize(state, deadline + .01, arm=False, revision=2), (0, 0, 3))
        self.assertEqual(self.authorize(state, deadline + .02, revision=3), (0, 0, 3))
        state.stop('shutdown')
        self.assertEqual(state.reason, 'commissioning_hold_complete')

    def test_interrupted_target_or_authorization_cannot_restart(self):
        for override, delay, reason in (
            (dict(units=(0, -19)), .05, 'commissioning_hold_interrupted'),
            (dict(allowed=False), .05, 'commissioning_hold_interrupted'),
            (dict(arm=False, revision=2), .05, 'commissioning_hold_interrupted'),
            ({}, .11, 'commissioning_hold_interrupted'),
            (dict(arm=False, revision=2, reason='emergency_stop'), .05, 'emergency_stop'),
            (dict(units=(0, -2000)), .05, 'wire_target_over_limit'),
        ):
            with self.subTest(override=override, delay=delay):
                state, now = self.arm()
                start = now + .025
                self.assertEqual(self.authorize(state, start), (0, -20, 1))
                state.written((0, -20, 1), start)
                self.assertEqual(self.authorize(state, start + delay, **override), (0, 0, 3))
                self.assertEqual(self.authorize(state, start + delay + .01, revision=3), (0, 0, 3))
                self.assertEqual(state.reason, reason)

    def test_joystick_takeover_precedes_hold_completion(self):
        state, now = self.arm()
        start = now + .025
        self.authorize(state, start)
        state.written((0, -20, 1), start)
        deadline = start + .125
        self.authorize(state, deadline - .05)
        row = decode_feedback(frame(mode=1))
        row['joystick_axes_raw'] = [1, 0]
        state.observe(row, deadline)
        self.assertEqual(state.command(deadline), (0, 0, 3))
        self.assertEqual(state.reason, 'joystick_takeover')


class ChassisTelemetryTests(unittest.TestCase):
    def test_feedback_and_authorization_preserve_distinct_source_times(self):
        with tempfile.TemporaryDirectory() as folder:
            recorder = ChassisTelemetry(folder)
            recorder.emit('feedback', mono=12., timestamp_source='host_receive_monotonic',
                          device_measurement_stamp_s=None, feedback=dict(velocity_mps_rps=[.03,-.02]))
            packet = dict(mono=11.99, expires_mono=12.1,
                          diagnostics=dict(clock_domain='runtime_live', pose_velocity_estimate=dict(
                              stamp_s=1790000000., source='causal_algorithm_poses_not_chassis_feedback', velocity=[.04,0.])))
            recorder.emit('authorization', mono=12.01, packet=packet)
            recorder.emit('wire_target', mono=12.02, units=[30,-20,1])
            recorder.status(dict(state='disarmed', reason='operator_disarmed', status_mono=12.03))
            result = recorder.close(timeout=1)
            self.assertTrue(result['complete'], result)
            rows = [json.loads(line) for line in (Path(folder)/'events.jsonl').read_text().splitlines()]
            self.assertEqual(rows[0]['mono'],12.)
            self.assertIsNone(rows[0]['device_measurement_stamp_s'])
            self.assertEqual(rows[1]['packet'],packet)
            self.assertEqual(rows[2]['units'],[30,-20,1])
            self.assertEqual(json.loads((Path(folder)/'status.json').read_text())['reason'],'operator_disarmed')
            self.assertTrue(json.loads((Path(folder)/'telemetry_summary.json').read_text())['complete'])

    def test_blocked_disk_drops_with_bound_and_cannot_delay_stop_decision(self):
        entered, release, submitted = threading.Event(), threading.Event(), threading.Event()
        original = ChassisTelemetry._write_event
        def blocked(recorder, stream, row):
            entered.set()
            release.wait(timeout=3)
            original(recorder, stream, row)
        with tempfile.TemporaryDirectory() as folder, patch.object(ChassisTelemetry,'_write_event',blocked):
            recorder = ChassisTelemetry(folder, capacity=2)
            try:
                recorder.emit('feedback', mono=1.)
                self.assertTrue(entered.wait(timeout=1))
                def produce():
                    for i in range(100):
                        recorder.emit('feedback', mono=2.+i)
                    recorder.status(dict(state='disarmed', reason='safety_watchdog'))
                    submitted.set()
                producer = threading.Thread(target=produce)
                producer.start()
                self.assertTrue(submitted.wait(timeout=1), 'producer must not wait for the blocked writer')
                producer.join(timeout=1)
                state = DriveState(load_motion_config())
                state.state='armed';state.heartbeat=10.
                self.assertEqual(state.command(10.21),(0,0,3))
                self.assertEqual(state.reason,'safety_watchdog')
                self.assertLessEqual(recorder.queue.qsize(),2)
                self.assertGreater(recorder.dropped['feedback'],0)
            finally:
                release.set()
                result = recorder.close(timeout=1)
            self.assertFalse(result['complete'])
            self.assertTrue(result['finalized'])
            self.assertEqual(result['seen']['feedback'],101)
            self.assertEqual(result['written']+sum(result['dropped'].values()),101)
            self.assertEqual(json.loads((Path(folder)/'status.json').read_text())['reason'],'safety_watchdog')

    def test_write_failure_is_reported_without_entering_the_command_path(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(ChassisTelemetry,'_write_event',side_effect=OSError('disk full')):
            recorder = ChassisTelemetry(folder)
            recorder.emit('feedback', mono=1.)
            result = recorder.close(timeout=1)
            self.assertFalse(result['complete'])
            self.assertIn('disk full',result['error'])
            self.assertFalse(json.loads((Path(folder)/'telemetry_summary.json').read_text())['complete'])
