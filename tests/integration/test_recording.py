"""Recording and replay of point navigation sessions."""

import hashlib
import json
import signal
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from navigation.planning.manual_goal import ManualGoals
from runtime.goal_bag import GoalBagStore
from runtime.goal_recording import GoalRecording


def _write(path, value):
    temporary = path.with_suffix('.new')
    temporary.write_text(json.dumps(value))
    temporary.replace(path)


class Capture:
    def __init__(self, directory, *, good=True):
        self.directory = directory
        self.bag = directory/'navigation.bag'
        self.report = directory/'capture.json'
        self.active = directory/'navigation.bag.active'
        self.stopped = threading.Event()
        self.code = None
        self.good = good
        self.active.write_bytes(b'simulated ROS messages'*500)
        self.write('recording')

    def write(self, status):
        _write(self.directory/'capture_status.json',
               dict(status=status, bag=str(self.bag), capture_report=str(self.report)))

    def poll(self):
        return self.code

    def send_signal(self, value):
        if value != signal.SIGINT:
            raise AssertionError(value)
        self.active.replace(self.bag)
        self.write('validating')
        self.stopped.set()

    def finish(self):
        digest = hashlib.sha256(self.bag.read_bytes()).hexdigest()
        _write(self.report, dict(status='saved', bag=str(self.bag), complete=True,
                                 sha256=digest, bag_closed_and_index_readable=True,
                                 size_bytes=self.bag.stat().st_size))
        (self.directory/'SHA256SUMS').write_text(
            f'{digest}  {self.bag.name}\n' if self.good else 'mismatched digest\n')
        self.write('saved')
        self.code = 0


class GoalBagTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name)/'run'
        self.captures = []
        self.good = True
        self.store = GoalBagStore(self.output, 'http://127.0.0.1:12345', popen=self.launch)

    def tearDown(self):
        self.store.close()
        for capture in self.captures:
            if capture.code is None:
                self.assertTrue(capture.stopped.wait(3))
                capture.finish()
        self.wait_for(lambda: self.store._worker is None)

    def launch(self, command, **options):
        self.assertEqual(options['env']['SOCIAL_NAV_RECORD_ROS_MASTER_URI'],
                         'http://127.0.0.1:12345')
        self.assertEqual(Path(command[1]).name, 'record_navigation.sh')
        directory = Path(command[command.index('--segment-directory')+1])
        self.assertEqual(Path(command[command.index('--status-file')+1]),
                         directory/'capture_status.json')
        self.assertTrue((directory/'index.json').is_file())
        child = Capture(directory, good=self.good)
        child.command = command
        self.captures.append(child)
        return child

    def wait_for(self, condition):
        deadline = time.monotonic()+3
        while time.monotonic() < deadline:
            if value := condition():
                return value
            time.sleep(.01)
        self.fail('timed out waiting for asynchronous goal-bag work')

    def state(self, segment_id, status):
        def match():
            item = self.store.poll(segment_id)
            return item if item['status'] == status else None
        return self.wait_for(match)

    def start(self, **metadata):
        capture_index = len(self.captures)
        segment_id = self.store.start(dict(session='rviz', **metadata))
        self.state(segment_id, 'recording')
        return segment_id, self.captures[capture_index]

    def save(self, segment_id, capture):
        self.store.stop(segment_id, end_reason='cancelled', stopped=None)
        self.assertTrue(capture.stopped.wait(3))
        capture.finish()
        return self.state(segment_id, 'saved')

    def test_stops_and_allows_next_recording_while_previous_file_validates(self):
        first, first_capture = self.start(goal_id='a', source_stamp_s=17., initial_pose=(1, 2), include_rgb=True)
        self.assertIn('--with-rgb', first_capture.command)
        self.store.stop(first, end_reason='replaced', stopped=None)
        second, second_capture = self.start(goal_id='b', source_stamp_s=19.)
        self.assertNotIn('--with-rgb', second_capture.command)
        self.assertTrue(first_capture.stopped.is_set())
        self.assertEqual(self.store.poll(first)['status'], 'finalizing')
        first_capture.finish()
        saved = self.state(first, 'saved')
        self.assertNotEqual(first, second)
        self.assertEqual(saved['metadata']['source_stamp_s'], 17.)
        self.assertEqual(saved['metadata']['initial_pose'], [1, 2])
        self.assertEqual(saved['metadata']['end_reason'], 'replaced')
        self.assertIsNone(saved['metadata']['stopped'])
        self.assertEqual(json.loads(Path(saved['index']).read_text()), saved)
        self.save(second, second_capture)

    def test_destination_and_changed_bag_symlinks_cannot_affect_user_files(self):
        segment_id, capture = self.start()
        self.save(segment_id, capture)
        target = self.output/'user.bag'
        target.write_bytes(b'outside segment')
        (capture.directory/'alias.bag').symlink_to(target)
        with self.assertRaises(FileExistsError):
            self.store.rename(segment_id, 'alias').result(3)
        capture.bag.unlink()
        capture.bag.symlink_to(target)
        with self.assertRaises(ValueError):
            self.store.delete(segment_id).result(3)
        self.assertEqual(target.read_bytes(), b'outside segment')

    def test_rename_rolls_back_completed_manifest_updates_on_error(self):
        from runtime import goal_bag
        segment_id, capture = self.start()
        before = self.save(segment_id, capture)
        files = ('capture.json', 'capture_status.json', 'index.json', 'SHA256SUMS')
        originals = {name: (capture.directory/name).read_bytes() for name in files}
        replace = goal_bag._replace

        def fail_on_index(fd, name, payload):
            if name == 'index.json':
                raise OSError('simulated write failure')
            return replace(fd, name, payload)

        with patch.object(goal_bag, '_replace', side_effect=fail_on_index):
            with self.assertRaises(OSError):
                self.store.rename(segment_id, 'failed').result(3)
        self.assertTrue(capture.bag.is_file())
        self.assertFalse((capture.directory/'failed.bag').exists())
        self.assertEqual({name: (capture.directory/name).read_bytes() for name in files}, originals)
        self.assertEqual(self.store.poll(segment_id), before)

    def test_wrong_file_swapped_after_validation_is_restored(self):
        from runtime import goal_bag
        segment_id, capture = self.start()
        before = self.save(segment_id, capture)
        original_bag = capture.directory/'previous.bag'
        rename = goal_bag.os.rename

        def swap_then_rename(name, destination, **options):
            if name == capture.bag.name and destination == 'bag':
                capture.bag.replace(original_bag)
                capture.bag.write_bytes(b'user replacement')
            rename(name, destination, **options)

        with patch.object(goal_bag.os, 'rename', side_effect=swap_then_rename):
            with self.assertRaisesRegex(ValueError, '已改变'):
                self.store.delete(segment_id).result(3)
        self.assertEqual(capture.bag.read_bytes(), b'user replacement')
        self.assertTrue(original_bag.is_file())
        self.assertEqual(json.loads(Path(before['index']).read_text()), before)

    def test_success_exit_with_inconsistent_checksum_is_not_saved(self):
        self.good = False
        segment_id, capture = self.start()
        self.store.stop(segment_id, end_reason='arrived')
        self.assertTrue(capture.stopped.wait(3))
        capture.finish()
        self.assertFalse(self.state(segment_id, 'failed')['manageable'])
        with self.assertRaises(ValueError):
            self.store.delete(segment_id).result(3)
        self.assertTrue(capture.bag.is_file())

    def test_external_index_cannot_operate_on_the_external_bag(self):
        segment_id = self.store.index_external({'external_capture': '/other/agent.bag'})
        self.store.stop(segment_id, end_reason='cancelled')
        self.wait_for(lambda: self.store.poll(segment_id)['metadata'].get('end_reason'))
        item, = self.store.items()
        self.assertEqual(item['status'], 'external')
        current = self.store.poll(item['id'])
        self.assertEqual(json.loads(Path(current['index']).read_text()), current)
        with self.assertRaises(ValueError):
            self.store.delete(segment_id).result(3)
        self.assertEqual(self.captures, [])

    def test_symlinked_goal_bags_root_is_rejected(self):
        self.output.mkdir()
        target = self.output.parent/'other-session'
        target.mkdir()
        (self.output/'goal_bags').symlink_to(target, target_is_directory=True)
        segment_id = self.store.start({})
        self.state(segment_id, 'failed')
        self.assertEqual(list(target.iterdir()), [])
        self.assertEqual(self.captures, [])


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
    def test_recorded_route_uses_segment_lidar_and_fresh_manual_requests(self):
        from runtime.goal_history import RouteHistory, load_routes
        from navigation.control.vehicle import load_observation_geometry
        from tests.fixtures import VEHICLE_CONFIG

        geometry = load_observation_geometry(VEHICLE_CONFIG)
        manifest = dict(snapshot_id='map-id', frame_id='map', source=dict(map_fingerprint={'map': 'a'}))
        lidar = dict(map_frame='map', child_frame_id='rslidar', map_position=[1.67, 2.33, 0.],
                     map_quaternion_xyzw=[0., 0., 0., 1.])
        old = ManualGoals(None, task_id='old', frame='map', map_snapshot_id='map-id')
        meta = dict(initial_mapped_lidar_pose=lidar, map_frame='map', map_snapshot_id='map-id',
                    map_fingerprint={'map': 'a'}, goal_accepted=True)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/'session'
            history = RouteHistory(output, manifest, geometry)
            path = output/'goal_bags'/'segment'/'index.json'
            path.parent.mkdir(parents=True)
            for goal in (old.prepare_point(frame='map', position=[4., 5., 0.], stamp_s=1.),
                         old.prepare_goal(frame='map', position=[4., 5., 0.], quaternion=[0., 0., 1., 0.], stamp_s=2.)):
                _write(path, dict(id='segment', status='saved', created_at='2026-12-29T10:00:00+08:00',
                                  metadata=dict(meta, goal=goal)))
                self.assertFalse(load_routes([path], dict(manifest, snapshot_id='other'), geometry))
                route = load_routes([path], manifest, geometry)['segment']
                start = route.prepare(self.bridge, 'drive_start', 11.)
                self.assertAlmostEqual(start['goal'][0], 1.)
                self.assertAlmostEqual(start['goal'][1], 2.)
                end = route.prepare(self.bridge, 'drive_end', 12.)
                self.assertEqual(end['goal'], goal['goal'])
                self.assertEqual(end['source_intent_stamp_s'], 12.)
                self.assertNotEqual(end['request_id'], goal['request_id'])
            saved = dict(id='segment', status='saved')
            items = history.panel_items([saved])
            self.assertEqual(items[0]['id'], 'segment')
            self.assertEqual(RouteHistory(output.parent/'next', manifest, geometry).panel_items([]), items)
            self.assertEqual(history.panel_items([dict(saved, status='deleted')]), [])
            self.assertNotIn('segment', history.routes)
            self.assertFalse(self.sent)
            pending = self.choose()
            with self.assertRaises(ValueError):
                self.flow.select(lambda: route.prepare(self.bridge, 'drive_end', 13.), stamp_s=13., require_idle=True)
            self.assertEqual(self.flow.pending.request, pending)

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
             gap=.1, reference=None, transport_lag=0.):
        self.now += gap
        # The normal runtime omits the control record until the interactive
        # client explicitly enables its evidence monitor.
        control = None if not self.enabled else dict(
            request=request, cancelled_request=cancelled, stamp_s=100.+self.now-transport_lag,
            clock_domain='live', stamp_mono=self.now-transport_lag, received_mono=self.now,
            goal_observation=arrival, feedback=feedback, idle_feedback=feedback,
            localization=dict(health=0, session_id='a', generation=1, frame_id='odom'),
            reference_status=reference, environment_fault=None)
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

    def test_rgb_selection_is_frozen_before_async_capture(self):
        self.assertFalse(self.flow.panel()['include_rgb'])
        self.flow.set_rgb(True)
        self.choose()
        self.flow.set_rgb(False)
        self.tick()
        self.tick()
        self.assertTrue(self.store.rows['0']['metadata']['include_rgb'])
        self.assertFalse(self.flow.panel()['include_rgb'])

    def test_recorder_handshake_precedes_xy_or_oriented_goal(self):
        request = self.start(pose=True)
        self.assertEqual(len(request['goal']), 3)
        self.assertEqual(request['source_intent_stamp_s'], 9.)
        self.assertEqual([kind for kind, _ in self.sent], ['record_goal_evidence', 'goal'])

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
