"""Offline live RViz completion and chassis-wire checks."""

import copy
import errno
import json
import math
import os
import pty
import struct
import tempfile
import threading
import time
import tty
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from navigation.control.chassis import ChassisProcess
from navigation.control.shadow import DwaShadowController
from navigation.planning.continuity import reference_envelope
from navigation.planning.manual_goal import ManualGoals
from navigation.planning.planner import Planner
from navigation.planning.reference import ReferenceRuntime
from navigation.safety.shadow import ShadowSafety, chassis_authorization
from perception.environment.layers import load_config
from perception.environment.scene import assemble_scene
from runtime.command import CommandInbox, GoalObservationEvidence, send_request
from runtime.control import ControlLoop
from runtime.safety import _apply_command
from runtime.session import InteractiveSession

from tests.fixtures.chassis import frame
from tests.fixtures.navigation import FakeWorker, grid, shadow_inputs


class DirectGoalHoldTest(unittest.TestCase):
    def setUp(self):
        self.fixture = shadow_inputs()
        f = self.fixture
        self.controller = DwaShadowController(f.config, f.motion, f.geometry)
        self.planner = Planner(f.config, f.geometry, require_actual_start=True)
        self.goals = ManualGoals(None, task_id='rviz-hold-test')
        self.goal = self.goals.prepare_point(frame='odom', position=[4., 2., 0.], stamp_s=9.5)
        self.evidence = GoalObservationEvidence(max_gap_s=self.controller.settings['packet_timeout_s'])

    def step(self, stamp, error, *, yaw=0., goal=None, with_reference=False, delay=0., hold_goal=True):
        f = self.fixture
        request = self.goal if goal is None else goal
        x, y = request['goal'][:2]
        pose = [x-error, y, 0.]
        snapshot = grid()
        snapshot.metadata.update(stamp_s=stamp, snapshot_id=f'near:{stamp}')
        for i, value in enumerate(pose):
            snapshot.metadata['world_from_lidar'][i][3] = value
        scene = assemble_scene(snapshot, clock_domain='synthetic', settings=load_config()['scene'])
        rows = [dict(row, stamp_s=stamp+(row['stamp_s']-10.), position=pose,
                     quaternion_xyzw=[0., 0., math.sin(yaw/2), math.cos(yaw/2)]) for row in f.rows]
        reference = None
        if with_reference:
            result = self.planner.query(request, scene=scene, now=stamp, clock_domain='synthetic')
            self.assertEqual(result['status'], 'path_found', result)
            reference = reference_envelope(result, request, scene, None)
        now = stamp + delay
        return self.controller.step(request, scene, rows, reference,
                                    now=now, clock_domain='synthetic', mono=now, hold_goal=hold_goal)

    def assertHolding(self, packet):
        self.assertEqual(packet['reason'], 'direct_goal_holding', packet)
        self.assertIsNone(packet['proposal'])

    def test_position_boundary_does_not_restart_motion_or_count_toward_completion(self):
        for i, error in enumerate((.079, .078, .082, .083, .085, .084, .082, .077, .077, .077, .077, .077, .077)):
            # A clicked point accepts the current heading.
            stamp = 10.+i/10
            packet = self.step(stamp, error, yaw=.7)
            self.assertHolding(packet)
            evidence = self.evidence.update(packet, None)
            if error > .08:
                self.assertEqual(evidence['status'], 'unavailable_or_not_met')
            elif i < 12:
                self.assertEqual(evidence['status'], 'holding')
        self.assertEqual(evidence['status'], 'criteria_held')

    def test_sustained_outside_position_resumes_dwa_with_a_correction(self):
        self.assertHolding(self.step(10., .079))
        for i in range(1, 6):
            self.assertHolding(self.step(10.+i/10, .085))
        # Reusing the latest localization at a later control tick cannot release the hold.
        repeat = self.step(10.5, .085, delay=.13)
        self.assertEqual(repeat['feedback']['stamp_s'], 10.5)
        self.assertHolding(repeat)
        corrected = self.step(10.65, .085, with_reference=True)
        self.assertIsNone(corrected['reason'])
        self.assertEqual(corrected['proposal']['status'], 'candidate', corrected['proposal'])
        self.assertGreater(corrected['proposal']['velocity'][0], 0.)

    def test_alternating_boundary_samples_cannot_hold_indefinitely(self):
        self.assertHolding(self.step(10., .079))
        for i in range(1, 11):
            self.assertHolding(self.step(10.+i/10, .083 if i % 2 else .079))
        self.assertIsNone(self.step(11.1, .083)['reason'])

    def test_far_deviation_and_changed_goal_or_expired_feedback_release_hold(self):
        self.assertHolding(self.step(10., .079))
        self.assertIsNone(self.step(10.1, .095)['reason'])
        self.assertHolding(self.step(10.2, .079))
        replacement = self.goals.prepare_point(frame='odom', position=[4., 2., 0.], stamp_s=10.2)
        self.assertIsNone(self.step(10.3, .085, goal=replacement)['reason'])
        self.assertHolding(self.step(10.4, .079, goal=replacement))
        stale = self.step(10.4, .079, goal=replacement, delay=.18)
        self.assertEqual(stale['proposal']['reason'], 'feedback_invalid')
        self.assertIsNone(self.step(10.7, .085, goal=replacement)['reason'])

    def test_cancellation_and_request_expiry_clear_hold(self):
        self.assertHolding(self.step(10., .079))
        cancelled = self.controller.step(None, None, [], None, now=10.1, clock_domain='synthetic', mono=10.1)
        self.assertEqual(cancelled['reason'], 'no_active_goal')
        self.assertIsNone(self.step(10.2, .085)['reason'])
        expiring = dict(self.goal, valid_until_s=10.3)
        self.assertHolding(self.step(10.3, .079, goal=expiring))
        expired = self.step(10.4, .079, goal=expiring)
        self.assertEqual(expired['proposal']['reason'], 'request_expired')

    def test_yaw_hysteresis_and_scope(self):
        goal = self.goals.prepare_goal(frame='odom', position=[4., 2., 0.],
                                       quaternion=[0., 0., 0., 1.], stamp_s=9.5)
        self.assertHolding(self.step(10., 0., yaw=.119, goal=goal))
        packet = self.step(10.1, 0., yaw=.125, goal=goal)
        self.assertHolding(packet)
        self.assertFalse(packet['recorded_goal_diagnostic']['yaw_aligned'])
        self.assertIsNone(self.step(10.2, 0., yaw=.14, goal=goal)['reason'])
        for i, changes in enumerate((dict(source='agent_tool'), dict(goal_behavior='pass_through'),
                                    dict(completion_policy='continuous'))):
            with self.subTest(changes=changes):
                self.assertIsNone(self.step(10.3+i/10, 0., goal=dict(goal, **changes))['reason'])


class DirectGoalCompletionTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.output = Path(folder.name)
        self.fixture = f = shadow_inputs()
        self.clock = 'runtime_live'
        self.scene = assemble_scene(f.scene.geometry, clock_domain=self.clock, settings=load_config()['scene'])
        f.geometry.assumed = False
        f.motion.update(parameters_assumed=False, execution_max_longitudinal_speed_mps=f.motion['max_forward_mps'],
                        execution_max_angular_rps=f.motion['max_angular_rps'], collision_backend='cpu')
        self.arm = dict(enabled=False, revision=0)
        self.safety = ShadowSafety(f.config, f.motion, f.geometry, clock_domain=self.clock, execution=True)
        safety = Mock()
        safety.command.side_effect = lambda kind, value: _apply_command(self.safety, self.arm, True, kind, value)
        self.session = InteractiveSession(live=True, safety=safety, output=self.output, execute=True,
                                          planning_recorder=Mock())
        self.addCleanup(self.session.close)
        self.inbox = CommandInbox(self.output / 'inbox.sock', safety, session=self.session)
        self.addCleanup(self.inbox.close)
        self.bridge = ManualGoals(self.send, task_id='rviz-test')
        self.loop = ControlLoop.__new__(ControlLoop)
        self.loop.commands, self.loop.session, self.loop.safety = self.inbox, self.session, safety
        self.loop.clock_domain = self.clock
        self.loop.scene = self.scene
        self.loop.cancelled_request = None
        self.loop.lock = threading.Lock()
        self.loop.environment_epoch = 0
        self.loop.record = Mock()
        self.loop.controller = DwaShadowController(f.config, f.motion, f.geometry)
        self.loop.direct_goal_evidence = GoalObservationEvidence(max_gap_s=self.loop.controller.settings['packet_timeout_s'])
        self.loop.reference = ReferenceRuntime(f.config, f.motion, f.geometry, worker_factory=FakeWorker)
        self.addCleanup(self.loop.reference.close)

    def arm_from_idle(self):
        status = dict(state='disarmed', arm_revision=self.arm['revision'], status_fresh=True)
        with patch.object(self.session, '_chassis_status', return_value=status):
            self.session.handle('arm', {'enabled': True})

    def send(self, kind, value):
        reply = send_request(self.inbox.path, kind, value)
        self.assertTrue(reply['accepted'], reply)
        return reply

    def goal(self, *, x=4., pose=False):
        if pose:
            goal = self.bridge.goal(frame='odom', position=[x, 2., 0.], quaternion=[0., 0., 0., 1.], stamp_s=9.5)
        else:
            goal = self.bridge.point(frame='odom', position=[x, 2., 0.], stamp_s=9.5)
        self.loop.request = goal['request']
        self.assertEqual(self.inbox.drain(), [('goal', self.loop.request)])
        self.session.publish_observation(self.scene, self.fixture.rows[-1], goal_intent=self.loop.request)
        return self.loop.request

    def reference(self, goal):
        f = self.fixture
        plan = Planner(f.config, f.geometry, require_actual_start=True)
        result = plan.query(goal, scene=self.scene, now=10., clock_domain=self.clock)
        self.assertEqual(result['status'], 'path_found', result)
        return reference_envelope(result, goal, self.scene, None)

    def moving_safety_result(self, goal):
        self.safety.push_grid(self.scene.geometry)
        self.safety.push_record(self.scene.record)
        for row in self.fixture.rows:
            self.safety.push_state(row)
        packet = self.loop.controller.step(goal, self.scene, self.fixture.rows, self.reference(goal),
                                           now=10., clock_domain=self.clock)
        self.safety.push_packet(packet)
        decision = self.safety.tick(10., clock_now=lambda: 10.)
        self.assertEqual(decision['state'], 'allowed', decision)
        self.assertTrue(any(decision['wire_velocity_units']), decision)
        return decision

    def near_goal(self, goal, now, *, angular=0.):
        grid = copy.deepcopy(self.fixture.scene.geometry)
        grid.metadata.update(stamp_s=now, snapshot_id=f'near:{now}')
        grid.metadata['association'].update(stamp_s=now, measurement_stamp_s=now-.1)
        scene = assemble_scene(grid, clock_domain=self.clock, settings=load_config()['scene'])
        rows = []
        for row in self.fixture.rows:
            dt = row['stamp_s']-10.
            yaw = angular*dt
            rows.append(dict(row, stamp_s=now+dt, position=[*goal['goal'][:2], 0.],
                             quaternion_xyzw=[0., 0., math.sin(yaw/2), math.cos(yaw/2)]))
        return scene, rows

    def stopped_evidence(self, goal):
        monitor = self.loop.direct_goal_evidence
        for i in range(7):
            now = 11.+i/10
            scene, rows = self.near_goal(goal, now)
            self.loop.scene = scene
            packet = self.loop.controller.step(goal, scene, rows, None,
                                               now=now, clock_domain=self.clock, hold_goal=True)
            evidence = monitor.update(packet, {'valid': True})
        self.assertEqual(evidence['status'], 'criteria_held', (packet, evidence))
        return packet, evidence

    def wire(self):
        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        tty.setraw(slave)
        port = os.ttyname(slave)
        os.close(slave)
        os.set_blocking(master, False)
        driver = ChassisProcess(port, self.output / 'chassis', self.fixture.motion)
        self.addCleanup(driver.close)
        pending, writes = bytearray(), []

        def cycle(decision):
            now = time.monotonic()
            if decision is not None:
                decision = dict(decision, decision_complete_mono=now)
            packet = chassis_authorization(decision, arm=self.arm, emergency=self.safety.emergency,
                                           manual=self.safety.manual, active_goal=self.safety.active_goal,
                                           clock_domain=self.clock)
            driver.channel.send(json.dumps(packet).encode())
            try:
                pending.extend(os.read(master, 4096))
            except BlockingIOError:
                pass
            except OSError as error:
                if error.errno != errno.EIO or writes:
                    raise
            while len(pending) >= 12:
                header, protocol, v, w, mode, *_ = struct.unpack('>2B2hBhBBB', pending[:12])
                self.assertEqual((header, protocol), (0xaf, 1))
                writes.append((v, w, mode))
                del pending[:12]
            os.write(master, frame(mode=writes[-1][2] if writes else 3))
            time.sleep(.02)
            return packet

        return cycle, writes

    def test_retirement_clears_current_goal_even_without_bag_and_rejects_late_reply(self):
        for recording in (False, True):
            with self.subTest(recording=recording):
                self.session.handle('record_goal_evidence', {'enabled': recording})
                goal = self.goal(pose=recording)
                reference = self.loop.reference
                reference.invalidate('test_begin_recording_mode')
                self.assertTrue(reference.update(goal, self.scene, None, now=10.))
                reference.tick(now=10., clock_domain=self.clock)
                queued = reference.worker.job
                self.assertIsNotNone(queued)
                old_result = self.reference(goal)
                self.arm_from_idle()
                armed = dict(self.arm)
                packet, evidence = self.stopped_evidence(goal)
                self.assertTrue(self.loop._retire_direct_goal(packet, evidence, stamp_mono=time.monotonic()))
                status = self.session.status()
                self.assertIsNone(self.loop.request)
                self.assertIsNone(status['goal_intent'])
                self.assertEqual(status['direct_goal_completion']['request'], goal)
                self.assertEqual(status['direct_goal_completion']['goal_observation'], evidence)
                self.assertIsNone(self.safety.active_goal)
                self.assertEqual(self.arm, armed)
                with self.assertRaisesRegex(ValueError, 'retired_or_superseded_rviz_goal_revision'):
                    self.inbox.offer('goal', goal)

                # A result already inside the transport can still arrive after cancel.
                reference.worker.job = queued
                reference.worker.reply(old_result)
                reference.tick(now=10., clock_domain=self.clock)
                self.assertIsNone(reference.current)
                self.assertTrue(any(event.get('reason') == 'superseded_context' for event in reference.drain_events()))

    def test_retirement_of_old_goal_cannot_cancel_fresh_replacement(self):
        goal = self.goal()
        packet, evidence = self.stopped_evidence(goal)
        replacement = self.bridge.point(frame='odom', position=[4.5, 2., 0.], stamp_s=11.5)['request']
        self.assertFalse(self.loop._retire_direct_goal(packet, evidence, stamp_mono=time.monotonic()))
        self.arm_from_idle()
        armed = dict(self.arm)
        self.send('cancel', {k: goal[k] for k in ('task_id', 'goal_revision')})
        self.assertEqual(self.safety.active_goal, replacement)
        self.assertEqual(self.arm, armed)
        self.assertIsNone(self.session.status()['direct_goal_completion'])
        self.assertEqual(self.inbox.drain(), [('goal', replacement)])

    def test_retirement_excludes_bag_and_non_rviz_source(self):
        goal = self.goal()
        for changes in (dict(source='agent_tool'), dict(source='route_replay'),
                        dict(source='rviz_clicked_point', completion_policy='continuous')):
            with self.subTest(changes=changes):
                other = dict(goal, task_id=changes.get('source'), **changes)
                self.inbox.offer('goal', other)
                self.assertFalse(self.inbox.retire_direct_goal(other))
                self.assertEqual(self.safety.active_goal, other)
        bag = InteractiveSession(live=False, safety=self.inbox.safety, output=self.output)
        self.addCleanup(bag.close)
        inbox = CommandInbox(self.output / 'bag.sock', self.inbox.safety, session=bag)
        self.addCleanup(inbox.close)
        inbox.offer('goal', goal)
        self.assertFalse(inbox.retire_direct_goal(goal))

    def test_near_goal_stops_on_wire_before_dwell_and_retirement_rejects_old_motion(self):
        goal = self.goal(pose=True)
        self.arm_from_idle()
        cycle, writes = self.wire()
        deadline = time.monotonic()+4.
        while time.monotonic() < deadline and (self.session._chassis_status() or {}).get('state') != 'armed':
            cycle(None)
        self.assertEqual((self.session._chassis_status() or {}).get('state'), 'armed')
        moving = self.moving_safety_result(goal)
        target = (*moving['wire_velocity_units'], 1)
        deadline = time.monotonic()+.5
        while target not in writes and time.monotonic() < deadline:
            cycle(moving)
        self.assertIn(target, writes)

        scene, rows = self.near_goal(goal, 11., angular=.2)
        packet = self.loop.controller.step(goal, scene, rows, None,
                                           now=11., clock_domain=self.clock, hold_goal=True)
        diagnostic = packet['recorded_goal_diagnostic']
        self.assertEqual(packet['reason'], 'direct_goal_holding')
        self.assertTrue(diagnostic['reached_xy'] and diagnostic['yaw_aligned'], diagnostic)
        self.assertFalse(diagnostic['stopped'], diagnostic)
        evidence = self.loop.direct_goal_evidence.update(packet, {'valid': True})
        self.assertFalse(self.loop._retire_direct_goal(packet, evidence, stamp_mono=time.monotonic()))
        self.assertEqual(self.safety.active_goal, goal)
        self.safety.push_grid(scene.geometry)
        self.safety.push_record(scene.record)
        for row in rows:
            self.safety.push_state(row)
        self.safety.push_packet(packet)
        braking = self.safety.tick(11., clock_now=lambda: 11.)
        self.assertEqual((braking['state'], braking['reason']), ('stop_request', 'controller_direct_goal_holding'))
        after_motion = len(writes)
        for _ in range(8):
            cycle(braking)
        self.assertTrue(writes[after_motion:])
        self.assertEqual(writes[-1], (0, 0, 1))

        packet, evidence = self.stopped_evidence(goal)
        self.assertTrue(self.loop._retire_direct_goal(packet, evidence, stamp_mono=time.monotonic()))
        after_retirement = len(writes)
        # Simulate a nonzero authorization computed immediately before retirement.
        for _ in range(10):
            self.assertFalse(cycle(moving)['allowed'])
        self.assertTrue(writes[after_retirement:])
        self.assertEqual(set(writes[after_retirement:]), {(0, 0, 1)})
        replacement = self.goal(x=4.5)
        self.assertEqual(self.safety.active_goal, replacement)
        self.assertFalse(cycle(moving)['allowed'])
