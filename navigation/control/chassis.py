"""Independent serial owner for explicitly enabled, supervised live navigation."""
from collections import deque
import errno
import json
import multiprocessing as mp
from multiprocessing.reduction import DupFd
import os
from pathlib import Path
import select
import signal
import socket
import time
from .chassis_protocol import FeedbackFrames, encode_command_units
from .commissioning import expanded_commissioning_axes
from .telemetry import ChassisTelemetry
from .vehicle import FEEDBACK_REVERSE_SPEED_FIELD, controller_settings

COMMAND_PERIOD_S = .05
SERIAL_RETRY_S = .25
# Observed to preserve manual indication on this chassis. Not a firmware timeout.
SERIAL_RELEASE_S = 8.


class SerialDisconnected(RuntimeError):
    pass


def _command_due(now, next_write, last_write, command):
    urgent_stop = (last_write is not None and not command[0] and not command[1] and
        (last_write[0] or last_write[1] or (command[2] == 3 and last_write[2] != 3)))
    return now >= next_write or bool(urgent_stop)


def _read_available(fd):
    try:
        data = os.read(fd, 4096)
    except BlockingIOError:
        return None
    if not data:
        raise SerialDisconnected('Serial input disconnected')
    return data


def _verify_serial_owner(fd, port):
    import subprocess

    path = Path(port).resolve()
    try:
        owners = subprocess.run(['fuser', str(path)], capture_output=True, text=True)
    except OSError as error:
        raise RuntimeError('Could not verify exclusive serial ownership') from error

    # The device node can vanish or be replaced between open and fuser.
    poller = select.poll()
    poller.register(fd, select.POLLHUP | select.POLLERR | select.POLLNVAL)
    opened = os.fstat(fd)
    if poller.poll(0) or not all(os.path.samestat(opened, os.stat(candidate)) for candidate in (path, port)):
        raise SerialDisconnected('Serial device changed during its ownership check')
    if owners.returncode != 0 or set(owners.stdout.split()) != {str(os.getpid())}:
        raise RuntimeError('Serial port is already in use or ownership cannot be verified')


class DriveState:
    """Bounded arming handshake and short-lived CPU safety authorizations."""
    def __init__(self, motion, commissioning=None, *, vehicle_limits=None):
        self.motion = motion
        self.controller=controller_settings(motion)
        self.state, self.reason = 'disarmed', 'operator_arm_required'
        self.revision = -1
        self.heartbeat = self.phase = None
        self.decision = None
        self.command_reason = self.command_authorization = None
        self.feedback = deque(maxlen=32)
        self.vehicle_limits = vehicle_limits
        self.last_written = None
        self.last_written_at = None
        self.last_linear_direction = 0
        self.commissioning_tokens = set()
        self._install_commissioning(commissioning)

    def _install_commissioning(self, plan):
        self.commissioning = plan
        self.commissioning_token = getattr(plan, 'token', None)
        if self.commissioning_token is not None:
            self.commissioning_tokens.add(self.commissioning_token)
        self.commissioning_retired = False
        self.target_hold_s = getattr(plan, 'target_hold_s', None)
        self.hold_target = None if self.target_hold_s is None else tuple(
            int(speed * 1000.) for speed in plan.target)
        self.hold_deadline = None
        self.commissioning_attempted = False
        self.feedback_linear_bounds = (-self.motion['max_reverse_mps'], self.motion['max_forward_mps'])
        self.feedback_angular_limit = self.controller['feedback_max_angular_rps']
        self.directional_feedback = FEEDBACK_REVERSE_SPEED_FIELD in self.controller
        if self.motion.get('controller') is not None:
            limit = self.controller['feedback_max_linear_mps']
            reverse = self.controller.get(FEEDBACK_REVERSE_SPEED_FIELD, limit)
            self.feedback_linear_bounds = (-reverse, limit)
        baseline = self.motion.get('commissioning_baseline')
        if plan is not None and baseline is not None:
            linear, angular = plan.target
            linear_expanded, angular_expanded = expanded_commissioning_axes(self.motion, plan.target)
            high = baseline['feedback_max_linear_mps']
            reverse = baseline.get(FEEDBACK_REVERSE_SPEED_FIELD, high)
            self.directional_feedback = FEEDBACK_REVERSE_SPEED_FIELD in baseline
            if linear_expanded:
                limit = min(self.controller['feedback_max_linear_mps'], abs(linear))
                if self.directional_feedback and linear > 0.:
                    high = limit
                else:
                    reverse = high = limit
            self.feedback_linear_bounds = (-reverse, high)
            self.feedback_angular_limit = baseline['feedback_max_angular_rps']
            if angular_expanded:
                self.feedback_angular_limit = min(self.controller['feedback_max_angular_rps'], abs(angular))

    def _receive_segment(self, packet, revision):
        token = packet.get('commissioning_token')
        if token == self.commissioning_token:
            if packet.get('commissioning_binding') != self.commissioning.binding:
                self.stop('commissioning_segment_invalid')
                return False
            if not packet['arm'] and packet.get('commissioning_retired') is True:
                self.commissioning_retired = True
                self.stop('operator_disarmed')
            self.revision = max(revision, self.revision) if not packet['arm'] else self.revision
            return True
        if (revision <= self.revision or packet['arm'] or packet.get('allowed') is not False or
                packet.get('units') != [0, 0] or
                not self.commissioning_retired or self.last_written != (0, 0, 3)):
            return False
        try:
            plan = self.commissioning.next_segment(token, self.motion, vehicle_limits=self.vehicle_limits)
            if packet.get('commissioning_binding') != plan.binding:
                raise ValueError('Commissioning segment differs from CPU safety plan')
        except (OSError, ValueError, KeyError, TypeError):
            self.stop('commissioning_segment_invalid')
            return False
        self._install_commissioning(plan)
        self.commissioning_retired = packet.get('commissioning_retired') is True
        self.revision = revision
        self.state, self.reason = 'disarmed', 'operator_arm_required'
        self.feedback.clear()
        self.phase, self.decision = None, None
        return True

    def stop(self, reason):
        if self.commissioning_attempted:
            if self.state == 'disarmed' and reason in ('operator_disarmed', 'shutdown'):
                return
            if self.hold_deadline is not None and reason == 'operator_disarmed':
                reason = 'commissioning_hold_interrupted'
        self.hold_deadline = None
        self.state, self.reason = 'disarmed', reason
        self.decision = None

    def receive(self, packet, now):
        # A datagram for a retired segment cannot refresh the current watchdog or
        # interfere with the current segment's arm revision.
        revision = packet.get('arm_revision')
        if self.commissioning_token is not None:
            token = packet.get('commissioning_token')
            if token != self.commissioning_token and (
                    not isinstance(token, str) or token in self.commissioning_tokens or
                    packet.get('commissioning_previous_token') != self.commissioning_token or
                    self.state != 'disarmed'):
                return
            if type(revision) is int and revision < self.revision:
                return
        sent = packet.get('mono')
        if type(sent) not in (int, float) or not 0 <= now-sent <= .2:
            self.stop('expired_safety_channel'); return
        if self.heartbeat is not None and sent <= self.heartbeat:
            self.stop('reordered_safety_channel'); return
        if type(revision) is not int or type(packet.get('arm')) is not bool:
            self.stop('invalid_arm_request'); return
        reason = None
        if self.commissioning_token is not None or self.commissioning_attempted:
            reason = (packet.get('diagnostics') or {}).get('reason')
        if self.commissioning_token is not None:
            if not self._receive_segment(packet, revision):
                return
            self.heartbeat = sent
            if reason in ('emergency_stop', 'manual_override'):
                self.stop(reason); return
            if self.commissioning_retired or (self.commissioning_attempted and self.state == 'disarmed'):
                return
        else:
            self.heartbeat = sent
        if self.commissioning_attempted:
            if self.state == 'disarmed':
                return
            if reason in ('emergency_stop', 'manual_override'):
                self.stop(reason); return
            if revision > self.revision or not packet['arm']:
                self.revision = max(revision, self.revision)
                self.stop('operator_disarmed'); return
            if self.hold_deadline is not None and now >= self.decision['expires_mono']:
                self.stop('commissioning_hold_interrupted'); return
        if revision > self.revision:
            self.revision = revision
            self.stop('operator_disarmed')
            if packet['arm']:
                self.commissioning_attempted = self.commissioning_token is not None or self.hold_target is not None
                self.state, self.phase = 'checking_stationary', now
                self.feedback.clear()
                self.last_linear_direction = 0
        elif not packet['arm']:
            self.stop('operator_disarmed')
        self.decision = packet
        if self.hold_deadline is not None:
            # A lost authorization cannot be renewed by a later queued packet.
            self._authorized_command(now)

    def observe(self, row, now):
        self.feedback.append((now, row))
        if not row['candidate_checksum_matches']:
            self.stop('feedback_checksum_mismatch')
        elif any(row['joystick_axes_raw']):
            self.stop('joystick_takeover')
        elif any(row['joystick_mps_rps']):
            # Some controllers return the commanded pair in bytes 22..25.
            # A match changes the diagnosis only. It cannot prove the stick is idle.
            v, w = row['joystick_mps_rps']
            echo = (self.state == 'armed' and row['mode_raw'] == 1 and
                    self.last_written_at is not None and 0 <= now - self.last_written_at <= COMMAND_PERIOD_S and
                    self.last_written == (round(v * 1000), round(w * 1000), 1))
            self.stop('chassis_command_echo_suspected' if echo else 'joystick_takeover')
        elif self.state == 'armed' and row['mode_raw'] != 1:
            self.stop('controller_mode_changed')
        elif self.state == 'armed':
            v,w=row['velocity_mps_rps']
            low,high=self.feedback_linear_bounds
            if self.directional_feedback:
                # A positive report can also be the magnitude of reverse motion.
                if self.last_linear_direction <= 0:
                    high = min(high, -low)
            if not low<=v<=high or abs(w)>self.feedback_angular_limit:
                self.stop('observed_velocity_over_limit')

    def command(self, now):
        self.command_reason = self.command_authorization = None
        if self.state == 'disarmed': return (0, 0, 3)
        if self.heartbeat is None or now-self.heartbeat > .2:
            self.stop('safety_watchdog'); return (0, 0, 3)
        fresh = [r for stamp, r in self.feedback if now-stamp <= .25]
        if not fresh:
            if now-self.phase > .25: self.stop('feedback_timeout')
            else: self.command_reason = 'waiting_for_feedback'
            return (0, 0, 1 if self.state in ('arming', 'armed') else 3)
        if self.state in ('checking_stationary', 'arming'):
            mode = 3 if self.state == 'checking_stationary' else 1
            # A speed excursion must age out before fresh feedback can prove rest.
            stationary = all(abs(v) <= .01 for r in fresh for v in r['velocity_mps_rps'])
            if now-self.phase > 2.:
                self.stop('arm_confirmation_timeout' if stationary else 'not_stationary'); return (0, 0, 3)
            self.command_reason = 'arming_handshake' if stationary else 'waiting_for_stationary'
            span=now-min(stamp for stamp,_ in self.feedback if now-stamp<=.25)
            if stationary and now-self.phase >= .5 and span>=.2 and len(fresh) >= 4 and all(r['mode_raw'] == mode for r in fresh):
                self.state = 'arming' if mode == 3 else 'armed'
                self.reason = None
                self.phase = now
                self.feedback.clear()
                self.decision = None
            return (0, 0, 1 if self.state in ('arming', 'armed') else 3)
        command = self._authorized_command(now)
        if self.hold_deadline is not None and now >= self.hold_deadline:
            self.stop('commissioning_hold_complete')
            # The local deadline determines the written stop, even with a valid packet.
            self.command_reason, self.command_authorization = self.reason, None
            return (0, 0, 3)
        return command

    def _authorized_command(self, now):
        # Retain the evaluated packet even if a target check clears the decision.
        self.command_authorization = self.decision
        packet = self.decision or {}
        units, expiry = packet.get('units'), packet.get('expires_mono', -1.)
        if not packet.get('allowed') or not isinstance(expiry, (int, float)) or not now < expiry <= self.heartbeat+.2:
            if self.hold_deadline is not None:
                self.stop('commissioning_hold_interrupted'); return (0, 0, 3)
            if self.decision is None:
                self.command_reason = 'authorization_missing'
            elif not packet.get('allowed'):
                self.command_reason = 'authorization_denied'
            elif isinstance(expiry, (int, float)) and expiry <= now:
                self.command_reason = 'authorization_expired'
            else:
                self.command_reason = 'authorization_invalid_expiry'
            return (0, 0, 1)
        if not isinstance(units, list) or len(units) != 2 or any(type(v) is not int for v in units):
            self.stop('invalid_wire_target'); return (0, 0, 3)
        v, w = units
        reverse = self.motion['max_reverse_mps'] if self.motion['allow_reverse'] else 0.
        if not -reverse*1000 <= v <= self.motion['max_forward_mps']*1000 or abs(w) > self.motion['max_angular_rps']*1000:
            self.stop('wire_target_over_limit'); return (0, 0, 3)
        if self.commissioning_token is not None and not self.commissioning.allows([v/1000., w/1000.]):
            self.stop('commissioning_wire_target_over_limit'); return (0, 0, 3)
        if self.hold_deadline is not None and (v, w) != self.hold_target:
            self.stop('commissioning_hold_interrupted'); return (0, 0, 3)
        self.command_reason = 'authorized_motion' if v or w else 'authorized_zero'
        return (v, w, 1)

    def written(self, command, now):
        self.last_written = command
        self.last_written_at = now
        if command[0]:
            self.last_linear_direction = 1 if command[0] > 0 else -1
        if self.state == 'armed' and self.hold_deadline is None and command[:2] == self.hold_target:
            self.hold_deadline = now + self.target_hold_s


def _owner(channel_fd, port, output, motion, commissioning=None, vehicle_limits=None, serial_link=None):
    import fcntl
    import termios
    channel = socket.socket(fileno=channel_fd.detach()); channel.setblocking(False)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    stopping = [False]
    signal.signal(signal.SIGTERM, lambda *_: stopping.__setitem__(0, True))
    state = DriveState(motion, commissioning, vehicle_limits=vehicle_limits); parser = FeedbackFrames()
    fd = original = None
    output = Path(output); output.mkdir(exist_ok=False)
    recorder = ChassisTelemetry(output)
    last_status = None
    status_at = 0.
    next_write = 0.
    limit = state.controller['velocity_limit_field']

    def write(command, checked_mono, *, cleanup_reason=None):
        frame = encode_command_units(*command[:2], mode=command[2], velocity_limit_mm_s=limit)
        started = time.monotonic()
        if os.write(fd, frame) != len(frame): raise RuntimeError('Partial serial write')
        written = time.monotonic()
        changed = command != state.last_written
        state.written(command, written)
        authorization = state.command_authorization if cleanup_reason is None else None
        diagnostics = (authorization or {}).get('diagnostics')
        sequence = diagnostics.get('safety_sequence') if isinstance(diagnostics, dict) else None
        safety_reason = diagnostics.get('reason') if isinstance(diagnostics, dict) else None
        segment = {} if state.commissioning_token is None else dict(commissioning_token=state.commissioning_token)
        recorder.emit('wire_target', mono=written, units=list(command), changed=changed,
                      command_checked_mono=checked_mono, write_started_mono=started,
                      command_reason=cleanup_reason or state.command_reason or state.reason,
                      safety_sequence=sequence if type(sequence) is int else None,
                      safety_reason=safety_reason if isinstance(safety_reason, str) else None,
                      velocity_mps_rps=[x/1000. for x in command[:2]], **segment)

    def status(*, final=False):
        nonlocal last_status, status_at
        row = dict(state=state.state, reason=state.reason, arm_revision=state.revision,
                   execution_feedback=False, task_completed=False)
        if serial_link is not None:
            epoch = serial_link.value
            link_ready = bool(not final and epoch % 2 and state.heartbeat is not None)
            row.update(serial_link_epoch=epoch, serial_ready=link_ready)
            if final:
                row.update(state='unavailable', serial_owner_stopped=True)
            elif not link_ready:
                row.update(state='unavailable', reason='chassis_serial_reconnecting')
        if state.commissioning_token is not None:
            row.update(commissioning_token=state.commissioning_token,
                       commissioning_binding=state.commissioning.binding,
                       commissioning_retired=(state.commissioning_retired and state.state == 'disarmed' and
                                              state.last_written == (0, 0, 3)))
        if row != last_status:
            last_status = row
            recorder.emit('state', **row)
            status_at = 0.
        now = time.monotonic()
        if final or now-status_at >= .2:
            recorder.status(dict(row, status_mono=now, telemetry=recorder.summary()))
            status_at = now

    release_feedback = deque(maxlen=4)

    def record_feedback(*, cleanup=False):
        data = _read_available(fd)
        if data is None:
            return
        received = time.monotonic()
        for row in parser.feed(data):
            if cleanup:
                release_feedback.append((received, row))
            else:
                state.observe(row, received)
                if (serial_link is not None and not serial_link.value % 2 and
                        row['candidate_checksum_matches']):
                    # Only live feedback can mark a reopened link ready.
                    serial_link.value += 1
            recorder.emit('feedback', mono=received, feedback=row,
                          timestamp_source='host_receive_monotonic',
                          device_measurement_stamp_s=None, cleanup=cleanup)

    def run_port():
        nonlocal fd, original, next_write
        fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        fcntl.ioctl(fd, termios.TIOCEXCL)
        # TIOCEXCL prevents later opens; reject an already open port too.
        _verify_serial_owner(fd, port)
        original = termios.tcgetattr(fd)
        attributes = termios.tcgetattr(fd)
        attributes[:4] = [0, 0, termios.CS8 | termios.CREAD | termios.CLOCAL, 0]
        attributes[4:6] = [termios.B19200, termios.B19200]
        attributes[6][termios.VMIN] = 0; attributes[6][termios.VTIME] = 0
        termios.tcsetattr(fd, termios.TCSANOW, attributes)
        while not stopping[0]:
            now = time.monotonic()
            wake_at = next_write if state.hold_deadline is None else min(next_write, state.hold_deadline)
            ready = select.select([fd, channel], [], [], min(.02, max(0., wake_at-now)))[0]
            if channel in ready:
                while True:
                    try: packet = json.loads(channel.recv(4096))
                    except BlockingIOError: break
                    if packet.get('close'): stopping[0] = True; break
                    if serial_link is not None and (not serial_link.value % 2 or
                            packet.get('serial_link_epoch') != serial_link.value):
                        continue
                    received = time.monotonic()
                    state.receive(packet, received)
                    recorder.emit('authorization', mono=received, packet=packet)
            if fd in ready:
                record_feedback()
            now = time.monotonic()
            if stopping[0]:
                state.stop('shutdown')
            command = state.command(now)
            # Send stops immediately, even between periodic commands. A readable
            # serial fd or a burst of feedback must not accelerate normal writes.
            if _command_due(now, next_write, state.last_written, command):
                write(command, now)
                next_write = time.monotonic()+COMMAND_PERIOD_S
            status()
            # No IPC, GPU operation or telemetry write grants additional validity.
            if state.heartbeat is not None and time.monotonic()-state.heartbeat > 1.:
                raise RuntimeError('Safety process disconnected')
    def listen_before_release():
        # Stay disarmed and read only. No new commands, even on missing feedback.
        deadline = time.monotonic() + SERIAL_RELEASE_S
        release_feedback.clear()
        recorder.emit('serial_quiet', wall_ns=time.time_ns())
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                if select.select([fd], [], [], remaining)[0]:
                    record_feedback(cleanup=True)
            except (OSError, SerialDisconnected) as error:
                recorder.emit('cleanup_read_error', reason=str(error))
                break
        now = time.monotonic()
        confirmed = len(release_feedback) == 4 and all(
            now - stamp <= .25 and row['candidate_checksum_matches'] and row['mode_raw'] == 3
            and not any(row['velocity_mps_rps']) for stamp, row in release_feedback)
        recorder.emit('serial_quiet_end', zero_mode3_observed=confirmed)

    def close_port(*, retrying=False):
        nonlocal fd, original
        state.stop('shutdown' if stopping[0] else state.reason)
        if fd is not None and original is not None:
            recorder.emit('serial_cleanup', wall_ns=time.time_ns(), retrying=retrying,
                          restore_hupcl=bool(original[2] & termios.HUPCL))
            end = time.monotonic()+1.
            monitor = not retrying and stopping[0]
            while True:
                try: write((0, 0, 3), None, cleanup_reason=state.reason or 'serial_owner_cleanup')
                except (OSError, RuntimeError) as error:
                    recorder.emit('cleanup_write_error', reason=str(error))
                    monitor = False
                    break
                # Only drain queued bytes. Never wait for a reply or rearm on shutdown.
                wake = time.monotonic()+COMMAND_PERIOD_S
                if monitor:
                    try:
                        if select.select([fd], [], [], 0)[0]:
                            record_feedback(cleanup=True)
                    except (OSError, SerialDisconnected) as error:
                        recorder.emit('cleanup_read_error', reason=str(error))
                        monitor = False
                if retrying or time.monotonic() >= end:
                    break
                time.sleep(max(0., wake-time.monotonic()))
            if monitor:
                listen_before_release()
            recorder.emit('serial_restore', wall_ns=time.time_ns())
            try: termios.tcsetattr(fd, termios.TCSANOW, original)
            except (OSError, termios.error) as error:
                recorder.emit('serial_restore_error', reason=str(error))
        if fd is not None:
            os.close(fd)
            recorder.emit('serial_closed', wall_ns=time.time_ns())
        fd = original = None

    try:
        while not stopping[0]:
            try:
                run_port()
            except (OSError, termios.error, SerialDisconnected) as error:
                code = error.args[0] if error.args else None
                if serial_link is None or not (isinstance(error, SerialDisconnected) or
                        code in (errno.ENOENT, errno.EIO, errno.ENODEV, errno.ENXIO, errno.EPIPE)):
                    raise
                if serial_link.value % 2:
                    serial_link.value += 1
                state.stop('chassis_serial_disconnected')
                status()
                close_port(retrying=True)
                state = DriveState(motion, vehicle_limits=vehicle_limits)
                parser = FeedbackFrames()
                next_write = 0.
                # Drain stale authorization datagrams while waiting to reopen.
                deadline = time.monotonic() + SERIAL_RETRY_S
                while not stopping[0] and (remaining := deadline - time.monotonic()) > 0:
                    if channel in select.select([channel], [], [], remaining)[0]:
                        packet = json.loads(channel.recv(4096))
                        stopping[0] = packet.get('close') is True
                continue
            break
    except Exception as error:
        state.stop(type(error).__name__+': '+str(error))
    finally:
        if serial_link is not None and serial_link.value % 2:
            serial_link.value += 1
        close_port()
        try:status(final=True)
        except OSError:pass
        recorder.close(); channel.close()


class ChassisProcess:
    def __init__(self, port, output, motion, *, commissioning=None, vehicle_limits=None, recover_serial=False):
        self.channel, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.channel.setblocking(False)
        context = mp.get_context('spawn')
        # Even epochs represent an unavailable link. Odd epochs bind fresh
        # feedback and safety authorizations to one open serial descriptor.
        self.serial_link = context.Value('Q', 0) if recover_serial and commissioning is None else None
        self.process = context.Process(target=_owner,
            args=(DupFd(child.fileno()), port, output, motion, commissioning, vehicle_limits, self.serial_link))
        self.process.start(); child.close()

    def close(self):
        try: self.channel.send(b'{"close":true}')
        except OSError: pass
        self.process.join(timeout=2 + SERIAL_RELEASE_S)
        if self.process.is_alive(): self.process.terminate(); self.process.join(timeout=2)
        if self.process.is_alive(): self.process.kill(); self.process.join(timeout=1)
        self.channel.close()
