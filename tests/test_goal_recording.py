import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from navigation.planning.manual_goal import ManualGoals
from runtime.goal_recording import GoalRecording


class Store:
    def __init__(self):
        self.rows = {}
        self.stopped = {}
        self.closed = False

    def start(self, metadata):
        key = str(len(self.rows))
        self.rows[key] = dict(id=key, status='preparing', metadata=metadata)
        return key

    index_external = start

    def poll(self, key):
        return self.rows.get(key)

    def items(self):
        return self.rows.values()

    def stop(self, key, **metadata):
        self.stopped[key] = metadata
        if 'shared_capture' not in self.rows[key]['metadata']:
            self.rows[key]['status'] = 'finalizing'

    def close(self):
        self.closed = True


class GoalRecordingTest(unittest.TestCase):
    def setUp(self):
        self.now = 10.
        self.enabled = False
        self.sent = []
        self.capture = None
        self.store = Store()
        self.bridge = ManualGoals(self.send, task_id='session', frame='map', map_snapshot_id='map-id')
        self.flow = GoalRecording(self.bridge, self.store, self.send, metadata=lambda _: {'source': 'live'},
                                  external_capture=lambda: self.capture, execute=True, clock=lambda: self.now)
        self.flow.set_enabled(True)

    def send(self, kind, value):
        self.sent.append((kind, value))
        if kind == 'record_goal_evidence':
            self.enabled = value['enabled']
        return {'accepted': True}

    def tick(self, *, request=None, cancelled=None, chassis=None, arrival=None, completion=None, feedback=None,
             gap=.1, reference=None, fault=None, transport_lag=0.):
        self.now += gap
        # The normal runtime omits the control record until the interactive
        # client explicitly enables its evidence monitor.
        control = None if not self.enabled else dict(
            request=request, cancelled_request=cancelled, stamp_s=100.+self.now-transport_lag,
            clock_domain='live', stamp_mono=self.now-transport_lag, received_mono=self.now,
            goal_observation=arrival, feedback=feedback, idle_feedback=feedback,
            localization=dict(health=0, session_id='a', generation=1, frame_id='odom'),
            reference_status=reference, environment_fault=fault)
        return self.flow.tick(dict(live=True, goal_recording=control, chassis=chassis, direct_goal_completion=completion))

    def choose(self, stamp=9., *, pose=False):
        if pose:
            prepare = lambda: self.bridge.prepare_goal(frame='map', position=[4., 5., 0.],
                                                        quaternion=[0., 0., 1., 0.], stamp_s=stamp)
        else:
            prepare = lambda: self.bridge.prepare_point(frame='map', position=[2., 3., 0.], stamp_s=stamp)
        return self.flow.select(prepare, stamp_s=stamp)['request']

    def start(self, *, pose=False, external=False):
        request = self.choose(pose=pose)
        self.assertFalse(self.enabled)
        self.tick()
        self.assertTrue(self.enabled)
        self.assertEqual(self.store.rows, {})
        self.tick()
        self.assertEqual(self.store.rows['0']['metadata']['goal'], request)
        self.tick()
        self.assertNotIn('goal', [kind for kind, _ in self.sent])
        self.store.rows['0']['status'] = 'external' if external else 'recording'
        dispatched = self.tick()
        self.assertEqual(dispatched['request'], request)
        return request

    def test_recorder_handshake_precedes_xy_or_oriented_goal(self):
        request = self.start(pose=True)
        self.assertEqual(len(request['goal']), 3)
        self.assertEqual(request['source_intent_stamp_s'], 9.)
        self.assertEqual([kind for kind, _ in self.sent], ['record_goal_evidence', 'goal'])

    def test_live_session_wires_recording_and_handles_delayed_completion_poll(self):
        from runtime.session import InteractiveSession

        session = InteractiveSession(live=True, safety=None, output=Path('/unused'),
                                     planning_recorder=SimpleNamespace(safety_dropped=0, error=None))

        def send(kind, value):
            if kind == 'record_goal_evidence':
                return session.handle(kind, value)
            self.sent.append((kind, value))
            return dict(accepted=True)

        self.bridge = ManualGoals(send, task_id='live', frame='map', map_snapshot_id='map-id')
        self.flow = GoalRecording(self.bridge, self.store, send, metadata=lambda _: {}, external_capture=lambda: None,
                                  execute=False, clock=lambda: self.now)
        self.flow.set_enabled(True)
        intent = self.choose()
        self.assertIsNone(session.status()['goal_recording'])
        self.flow.tick(session.status())
        self.assertTrue(session.record_goal_enabled)

        def publish(request=None, *, sequence=1):
            self.now += .1
            stamp = 100. + self.now
            packet = dict(sequence_id=sequence, stamp_s=stamp, request=request, clock_domain='live',
                          feedback=self.stopped_feedback(stamp), scene_binding='scene')
            with patch('runtime.session.time.monotonic', return_value=self.now+.01):
                session.publish_goal_recording(packet, None, None, None, None,
                                               dict(health=0, stamp_s=stamp, session_id='a', generation=1,
                                                    frame_id='odom'), stamp_mono=self.now)
            self.now += .02
            return self.flow.tick(session.status())

        publish()
        self.assertEqual(self.sent, [])
        self.store.rows['0']['status'] = 'recording'
        self.assertEqual(publish(sequence=2)['request'], intent)
        publish(intent, sequence=3)
        self.assertNotIn('0', self.store.stopped)
        # By the next RViz poll the runtime has retired the request and the
        # latest control packet already belongs to idle navigation.
        observed = self.stopped_feedback(100.+self.now)
        completion = dict(request=intent, feedback=observed, goal_observation=dict(
            status='criteria_held', source=observed['source'], feedback_stamp_s=observed['stamp_s']))
        publish(sequence=4)
        session.complete_direct_goal(completion)
        self.flow.tick(session.status())
        self.assertEqual(self.store.stopped['0']['end_reason'], 'goal_reached')
        self.assertEqual(self.store.stopped['0']['arrival_evidence']['source'],
                         'causal_algorithm_poses_not_chassis_feedback')
        self.assertFalse(session.record_goal_enabled)
        self.assertEqual(self.sent, [('goal', intent)])

    def test_valid_replacement_withdraws_before_recording_and_waits_for_stop_measurement(self):
        first = self.start()
        self.assertEqual(len(first['goal']), 2)
        cancelled = {k: first[k] for k in ('task_id', 'goal_revision')}
        before = list(self.sent)
        with self.assertRaises(ValueError):
            self.flow.select(lambda: self.bridge.prepare_point(
                frame='wrong_frame', position=[0., 0., 0.], stamp_s=11.), stamp_s=11.)
        self.assertEqual(self.sent, before)
        self.assertIsNone(self.flow.active.stop_mono)

        def prepare_new():
            self.assertEqual(self.sent, before)
            return self.bridge.prepare_point(frame='map', position=[0., 0., 0.], stamp_s=11.)

        self.flow.select(prepare_new, stamp_s=11.)
        self.assertEqual(self.sent[-1], ('cancel', cancelled))
        self.assertEqual(self.flow.panel()['status'], 'stopping')
        with self.assertRaises(ValueError):
            self.choose(stamp=10.)
        feedback = self.stopped_feedback(100.+self.now+.09)
        self.tick(cancelled=cancelled, feedback=feedback, gap=.3, transport_lag=.2)
        self.assertEqual(self.store.stopped, {})
        feedback['stamp_s'] = 100.+self.now+.39
        self.tick(cancelled=cancelled, feedback=feedback, gap=.4)
        self.assertEqual(self.store.stopped['0']['stop_evidence_status'], 'observed')
        self.assertEqual(self.store.stopped['0']['end_reason'], 'replaced')
        self.assertNotEqual(self.store.rows['1']['metadata']['goal'], first)
        self.assertEqual([kind for kind, _ in self.sent].count('goal'), 1)

    def test_completed_goal_finalizes_without_disarming_or_recancelling(self):
        first = self.start()
        stamp = 100.+self.now+.1
        arrival = dict(status='criteria_held', task_id=first['task_id'], goal_revision=first['goal_revision'],
                       feedback_stamp_s=stamp)
        feedback = self.stopped_feedback(stamp)
        self.tick(request=first, arrival=arrival, feedback=feedback)
        self.assertNotIn('0', self.store.stopped)
        completion = dict(request=first, goal_observation=arrival, feedback=feedback)
        self.tick(completion=completion)
        self.assertEqual(self.store.stopped['0']['end_reason'], 'goal_reached')
        self.assertEqual(self.store.stopped['0']['stop_evidence_status'], 'observed')
        self.assertIsNone(self.bridge.last_submitted)
        second=self.choose(stamp=11.)
        self.tick(completion=completion)
        self.tick(completion=completion)
        self.store.rows['1']['status']='recording'
        self.tick(completion=completion)
        self.tick(completion=completion, request=second)
        self.assertEqual(self.bridge.last_submitted, second)
        self.assertNotIn('1',self.store.stopped)
        self.assertNotIn('cancel', [kind for kind, _ in self.sent])

    def test_waiting_for_replan_and_stale_arrival_do_not_finish_recording(self):
        first = self.start()
        previous = dict(first, goal_revision=0)
        arrival = dict(status='criteria_held', task_id=previous['task_id'], goal_revision=0)
        waiting = dict(status='unavailable', reason='reference_obstructed_by_new_observation')
        for _ in range(8):
            self.tick(request=first, arrival=arrival, reference=waiting, gap=.5)
        self.assertEqual(self.store.stopped, {})
        self.tick(request=previous, arrival=arrival, gap=3.2)
        self.assertEqual(self.store.stopped['0']['end_reason'], 'confirmation_lost')
        self.assertEqual(self.store.stopped['0']['stop_evidence_status'], 'missing')
        self.assertNotIn('cancel', [kind for kind, _ in self.sent])

    def test_prepare_failure_or_operator_cancel_does_not_publish_pending_goal(self):
        self.choose()
        self.tick()
        self.tick()
        self.store.rows['0']['status'] = 'failed'
        self.assertFalse(self.tick()['accepted'])
        self.choose(stamp=11.)
        self.tick()
        self.flow.cancel(lambda: self.send('arm', {'enabled': False}))
        self.tick()
        self.assertNotIn('goal', [kind for kind, _ in self.sent])

    def test_takeover_retires_goal_and_archives_missing_stop(self):
        first = self.start()
        chassis = dict(status_fresh=True, status_mono=self.now+.1, reason='joystick_takeover')
        self.tick(request=first, chassis=chassis)
        self.assertEqual(self.sent[-1][0], 'cancel')
        self.tick(gap=3.1)
        self.assertEqual(self.store.stopped['0']['end_reason'], 'operator_takeover')
        self.assertEqual(self.store.stopped['0']['stop_evidence_status'], 'missing')

    def test_recorder_interruption_does_not_change_the_submitted_goal(self):
        request = self.start()
        self.store.rows['0']['status'] = 'failed'
        self.tick(request=request)
        self.assertEqual(self.store.stopped['0']['end_reason'], 'recording_interrupted')
        self.assertEqual(self.bridge.last_submitted, request)
        self.assertNotIn('cancel', [kind for kind, _ in self.sent])

    def test_external_capture_is_indexed_but_never_closed_by_rviz(self):
        self.capture = dict(status='recording', bag='/existing/source.bag', status_file='/existing/status.json',
                            revision=2)
        self.start(external=True)
        self.flow.begin_shutdown()
        self.flow.close()
        self.assertEqual(self.store.rows['0']['status'], 'external')
        self.assertEqual(self.store.rows['0']['metadata']['shared_capture'], self.capture)
        self.assertEqual(self.store.stopped['0']['end_reason'], 'session_exit')

    @staticmethod
    def stopped_feedback(stamp):
        return dict(status='valid', source='causal_algorithm_poses_not_chassis_feedback', stamp_s=stamp,
                    local_identity=['a', 1, 'odom'], clock_domain='live', velocity=[0., 0.],
                    stationary_evidence=dict(model='bounded_past_pose_noise', window_s=.2))
