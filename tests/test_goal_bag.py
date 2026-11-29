"""Goal-segment recording and file management without a ROS master."""
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import signal
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from runtime.goal_bag import GoalBagStore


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
        first, first_capture = self.start(goal_id='a', source_stamp_s=17., initial_pose=(1, 2))
        self.store.stop(first, end_reason='replaced', stopped=None)
        second, second_capture = self.start(goal_id='b', source_stamp_s=19.)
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

    def test_rename_keeps_manifest_consistent_and_delete_keeps_other_files(self):
        segment_id, capture = self.start(goal_id='test')
        before = self.save(segment_id, capture)
        user_file = capture.directory/'notes.txt'
        user_file.write_text('notes')
        collision = capture.directory/'kept.bag'
        collision.write_bytes(b'keep')
        for invalid in ('../outside', '/tmp/outside', r'..\outside', '.', '.bag', 'kept'):
            with self.subTest(name=invalid), self.assertRaises((ValueError, FileExistsError)):
                self.store.rename(segment_id, invalid).result(3)
        self.assertEqual(json.loads(Path(before['index']).read_text()), before)
        renamed = self.store.rename(segment_id, '取消测试').result(3)
        self.assertEqual(renamed['name'], '取消测试.bag')
        self.assertFalse(capture.bag.exists())
        self.assertTrue(Path(renamed['bag']).is_file())
        self.assertEqual((capture.directory/'SHA256SUMS').read_text(),
                         f"{before['sha256']}  取消测试.bag\n")
        for item in ('capture_report', 'capture_status', 'index'):
            self.assertEqual(json.loads(Path(renamed[item]).read_text())['bag'], renamed['bag'])
        deleted = self.store.delete(segment_id).result(3)
        self.assertEqual(deleted['status'], 'deleted')
        self.assertFalse(Path(renamed['bag']).exists())
        self.assertEqual((capture.directory/'SHA256SUMS').read_bytes(), b'')
        for item in ('capture_report', 'capture_status', 'index'):
            artifact = json.loads(Path(deleted[item]).read_text())
            self.assertEqual(artifact['status'], 'deleted')
            self.assertIsNone(artifact['bag'])
        self.assertEqual(user_file.read_text(), 'notes')
        self.assertEqual(collision.read_bytes(), b'keep')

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

    def test_recording_child_releases_lock_before_validation(self):
        from perception.capture import capture
        self.output.mkdir()
        segment = self.output/'dedicated'
        segment.mkdir()
        status = segment/'capture_status.json'
        expected_topics = {'/rslidar_points', '/camera/imu', '/camera/color/camera_info', '/tf_static'}
        fake_master = SimpleNamespace(getPublishedTopics=lambda _: [
            (topic, capture.TOPICS[topic]) for topic in expected_topics])
        process = SimpleNamespace(returncode=0, poll=lambda: 0)
        fake_rospy = SimpleNamespace(signal_shutdown=lambda _: None)

        def validate(_bag, _output, report, _clock_group, *, managed):
            self.assertTrue(managed)
            self.assertEqual(set(report['topics']), expected_topics)
            self.assertEqual(json.loads(status.read_text())['status'], 'validating')
            with capture.exclusive('recorder'):
                pass
            report['sha256'] = 'test'

        recorder = self.output/'fake_record'
        recorder.touch()
        with patch.object(capture, 'ROOT', self.output), \
                patch.object(capture, 'RECORDER', str(recorder)), \
                patch.object(capture, 'master', return_value=fake_master), \
                patch.object(capture, 'wall_clock'), \
                patch.object(capture, 'topic_preflight', return_value=[]) as preflight, \
                patch.object(capture, 'available', return_value=2*capture.MIN_FREE), \
                patch.object(capture.subprocess, 'Popen', return_value=process) as record_process, \
                patch.object(capture, 'finish_bag', side_effect=validate), \
                patch.dict(sys.modules, {'rospy': fake_rospy}), redirect_stdout(io.StringIO()):
            args = SimpleNamespace(kind='navigation', segment_directory=str(segment), status_file=str(status),
                                   clock_group=None, duration=None, dry_run=False, note='', topic_timeout=1.)
            self.assertEqual(capture.record(args), 0)
            self.assertEqual(set(preflight.call_args.args[1]), expected_topics)
            command = record_process.call_args.args[0]
            self.assertEqual(set(command[command.index('-O')+2:]), expected_topics)


if __name__ == '__main__':
    unittest.main()
