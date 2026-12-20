"""Local capture launchers use the project sources without touching devices."""
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests.fixtures import ROOT

spec = importlib.util.spec_from_file_location('capture_shortcuts', ROOT/'perception/capture/capture.py')
capture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(capture)


class CaptureShortcutsTests(unittest.TestCase):
    def test_record_rgb_sampling_uses_message_time_without_catching_up_after_gap(self):
        sampler = capture.RgbSampler(10)
        frames = [round(i * 1e9 / 30) + (i % 2) * 100_000 for i in range(300)]
        self.assertEqual(sum(sampler.accept(stamp) for stamp in frames), 100)
        self.assertTrue(sampler.accept(15_000_000_000))
        self.assertFalse(sampler.accept(15_020_000_000))
        self.assertTrue(sampler.accept(1))

    def test_parent_loss_requests_orderly_stop(self):
        capture.STOP.clear()
        try:
            with patch.object(capture.os,'getppid',return_value=-1):
                capture.stop_when_parent_exits(123)
            self.assertTrue(capture.STOP.is_set())
        finally:capture.STOP.clear()

    def test_locks_are_outside_git_visible_scripts_and_prevent_duplicates(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(capture, 'ROOT', Path(directory)):
            with capture.exclusive('sensors'):
                self.assertTrue((Path(directory)/'outputs/local_capture/.sensors.lock').is_file())
                with self.assertRaises(RuntimeError):
                    with capture.exclusive('sensors'):
                        pass

    def test_finish_checks_topics_and_records_full_bag_hash(self):
        class FakeBag:
            def __init__(self, *_): pass
            def __enter__(self): return self
            def __exit__(self, *_): pass
            def get_type_and_topic_info(self):
                return SimpleNamespace(topics={name: SimpleNamespace(message_count=1) for name in capture.TOPICS})
            def get_end_time(self): return 2.
            def get_start_time(self): return 1.
            def get_message_count(self): return len(capture.TOPICS)

        with tempfile.TemporaryDirectory() as directory, \
                patch.dict(sys.modules, {'rosbag': SimpleNamespace(Bag=FakeBag)}), \
                contextlib.redirect_stdout(io.StringIO()):
            output = Path(directory); bag = output/'spin_left_w+0.4radps.bag'; bag.write_bytes(b'synthetic bag')
            report = {'complete': True, 'topics': capture.TOPICS}
            capture.finish_bag(bag, output, report, None)
            self.assertEqual(report['sha256'], hashlib.sha256(b'synthetic bag').hexdigest())
            self.assertEqual(set(report['bag_info']['topic_counts']), set(capture.TOPICS))
            self.assertTrue(json.loads((output/'capture.json').read_text())['bag_closed_and_index_readable'])
            self.assertEqual((output/'SHA256SUMS').read_text(),report['sha256']+'  '+bag.name+'\n')

    def test_incomplete_or_missing_topic_bag_is_not_marked_complete(self):
        class MissingTopics:
            def __init__(self, *_): pass
            def __enter__(self): return self
            def __exit__(self, *_): pass
            def get_type_and_topic_info(self): return SimpleNamespace(topics={})
            def get_end_time(self): return 2.
            def get_start_time(self): return 1.
            def get_message_count(self): return 0

        with tempfile.TemporaryDirectory() as directory, \
                patch.dict(sys.modules, {'rosbag': SimpleNamespace(Bag=MissingTopics)}):
            output = Path(directory); bag = output/'mapping.bag'; bag.write_bytes(b'synthetic bag')
            Path(str(bag)+'.active').touch()
            with self.assertRaisesRegex(RuntimeError, '正常关闭'):
                capture.finish_bag(bag, output, {'topics': capture.TOPICS}, None)
            Path(str(bag)+'.active').unlink()
            with self.assertRaisesRegex(RuntimeError, '缺少必要话题'):
                capture.finish_bag(bag, output, {'topics': capture.TOPICS}, None)
            self.assertFalse((output/'capture.json').exists())
