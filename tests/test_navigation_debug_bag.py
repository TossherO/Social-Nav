"""Offline ROS1 recording-time checks for navigation diagnostics."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.navigation_debug import bag_probe


def _stamp(ns):
    return SimpleNamespace(to_nsec=lambda: ns)


def _chunk(position, start_ns, end_ns, counts):
    return SimpleNamespace(pos=position, start_time=_stamp(start_ns), end_time=_stamp(end_ns),
                           connection_counts=counts)


class BagProbeTests(unittest.TestCase):
    def test_invalid_window_precedes_ros_or_file_access(self):
        with patch.object(bag_probe.subprocess, 'run') as launch:
            for start, end in [(None, 100), (1, None), (2, 1), (-1, 1), (90, 121), (0, float('nan'))]:
                with self.subTest(start=start, end=end):
                    result = bag_probe.probe_bag(Path('/missing.bag'), start=start, end=end)
                    self.assertEqual(result['status'], 'invalid_window')
            launch.assert_not_called()

    def test_missing_file_and_missing_ros_are_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'navigation.bag'
            self.assertEqual(bag_probe.probe_bag(path)['status'], 'missing_bag')
            path.touch()
            with patch.object(bag_probe, '_ROS_PYTHON', Path(directory) / 'no-python'):
                result = bag_probe.probe_bag(path)
            self.assertEqual(result['status'], 'ros_unavailable')
            self.assertIsNone(result['index'])

    def test_summary_uses_only_chunk_and_connection_metadata(self):
        bag = SimpleNamespace(
            _chunks=[_chunk(1, 3, 14, {1: 2}), _chunk(2, 1, 12, {1: 1, 2: 2})],
            _connections={
                1: SimpleNamespace(id=1, topic='/imu', datatype='sensor_msgs/Imu'),
                2: SimpleNamespace(id=2, topic='/camera', datatype='sensor_msgs/Image'),
            },
        )
        result = bag_probe._read_index(bag)
        self.assertEqual((result['start_ns'], result['end_ns'], result['message_count']), (1, 14, 5))
        self.assertEqual(result['topics']['/camera']['types'], ['sensor_msgs/Image'])
        self.assertEqual(result['topics']['/imu']['message_count'], 3)
        self.assertEqual(bag_probe._read_index(SimpleNamespace(_chunks=[], _connections={}))['topics'], {})

    def test_window_uses_only_selected_overlapping_indices_and_reports_exact_gap(self):
        base = 1_796_000_000_000_000_000
        first, middle, last = base + 123, base + 725, base + 1500
        bag = SimpleNamespace(
            _chunks=[_chunk(1, base, base + 10, {1: 3}),
                     _chunk(2, first, last, {1: 3, 2: 1}),
                     _chunk(3, last, last, {2: 4})],
            _connections={
                1: SimpleNamespace(id=1, topic='/imu', datatype='sensor_msgs/Imu'),
                2: SimpleNamespace(id=2, topic='/camera', datatype='sensor_msgs/Image'),
            },
            _chunk_headers={2: SimpleNamespace(data_pos=1024, compressed_size=512)},
            _file=Mock(),
            _reader=Mock(),
        )
        bag._reader.read_connection_index_record.side_effect = [
            (2, [SimpleNamespace(time=_stamp(first))]),
            (1, [SimpleNamespace(time=_stamp(ns)) for ns in (first, middle, last)]),
        ]
        selected = ['/imu', '/missing']
        # At epoch-sized values floating second bounds have limited granularity.
        # Returned evidence still uses integer nanoseconds for the samples and gaps.
        result = bag_probe._read_window(bag, {'/imu': {}, '/camera': {}},
                                        (base + 500) / 1_000_000_000, last / 1_000_000_000, selected)
        self.assertEqual(result['status'], 'ok')
        self.assertEqual(result['missing_topics'], ['/missing'])
        self.assertEqual(result['topics']['/imu'], {
            'message_count': 2, 'first_ns': middle, 'last_ns': last, 'interval_count': 1,
            'median_interval_s': 0.000000775,
            'max_gap': {'before_ns': middle, 'after_ns': last, 'duration_s': 0.000000775},
        })
        bag._file.seek.assert_called_once_with(1536)
        self.assertEqual(bag._reader.read_connection_index_record.call_count, 2)

        result = bag_probe._read_window(bag, {'/imu': {}}, 4.0, 5.0, selected)
        self.assertEqual(result['status'], 'no_samples')
        self.assertIsNone(result['topics']['/imu']['first_ns'])
        self.assertIsNone(result['topics']['/imu']['max_gap'])

    def test_corrupt_bag_degrades_without_modification(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'navigation.bag'
            contents = b'#ROSBAG V2.0\ntruncated header'
            path.write_bytes(contents)
            result = bag_probe.probe_bag(path, start=1, end=2)
            if result['status'] == 'ros_unavailable':
                self.skipTest('Noetic rosbag is unavailable')
            self.assertEqual(result['status'], 'unreadable_bag')
            self.assertEqual(path.read_bytes(), contents)
            self.assertEqual(list(path.parent.iterdir()), [path])


if __name__ == '__main__':
    unittest.main()
