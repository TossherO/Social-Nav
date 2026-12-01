"""Read ROS1 bag recording times in a separate Noetic Python process."""

from __future__ import annotations

import json
import math
import os
import stat
import struct
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


_NOETIC = Path('/opt/ros/noetic/lib')
_ROS_PYTHON = Path('/usr/bin/python3')
_MAX_WINDOW_S = 30.0
_WORKER_TIMEOUT_S = 20
_NSEC = 1_000_000_000


def probe_bag(
    path: Path, *, start: float | None = None, end: float | None = None,
    topics: tuple[str, ...] = (), relative: bool = False,
) -> dict:
    """List indexed topics and optionally inspect an inclusive bag-time window.

    Bounds are recording seconds, relative to the first record when requested. Window samples and gap endpoints
    retain integer nanoseconds. A failed window can leave usable index metadata.
    """
    path = path.absolute()
    result = {
        'path': str(path),
        'clock': {
            'domain': 'rosbag_recorded_time',
            'unit': 's',
            'message_header_stamps_read': False,
            'monotonic_alignment_available': False,
        },
        'index': None,
        'window': None,
    }
    if start is not None or end is not None:
        if (start is None or end is None or not math.isfinite(start) or not math.isfinite(end)
                or start < 0 or end < start or end - start > _MAX_WINDOW_S):
            return dict(result, status='invalid_window',
                        error=f'请提供同一录包记录时钟上正序的绝对起止秒，窗口最长 {_MAX_WINDOW_S:g} 秒。')
    try:
        if not stat.S_ISREG(path.stat().st_mode):
            return dict(result, status='unreadable_bag', error='录包路径须指向普通文件。')
    except FileNotFoundError:
        return dict(result, status='missing_bag', error='找不到录包文件。')
    except OSError as exc:
        return dict(result, status='unreadable_bag', error=f'无法访问录包文件（{type(exc).__name__}）。')

    env = dict(os.environ, PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
               PYTHONPATH=str(_NOETIC / 'python3/dist-packages'))
    env.pop('PYTHONHOME', None)
    env['LD_LIBRARY_PATH'] = os.pathsep.join(filter(None, [str(_NOETIC), env.get('LD_LIBRARY_PATH')]))
    request = {'path': str(path), 'start': start, 'end': end, 'topics': list(dict.fromkeys(topics)),
               'relative': relative}
    try:
        process = subprocess.run(
            [str(_ROS_PYTHON), str(Path(__file__).resolve()), '--worker'],
            input=json.dumps(request), capture_output=True, text=True, encoding='utf-8',
            env=env, timeout=_WORKER_TIMEOUT_S, check=True,
        )
        result.update(json.loads(process.stdout))
    except FileNotFoundError:
        return dict(result, status='ros_unavailable', error='找不到 Noetic 使用的系统 Python。')
    except subprocess.TimeoutExpired:
        return dict(result, status='probe_timeout', error=f'录包检查在 {_WORKER_TIMEOUT_S} 秒内未完成。')
    except (OSError, subprocess.CalledProcessError, ValueError):
        return dict(result, status='probe_failed', error='Noetic 录包检查进程未返回有效结果。')
    return result


def _read_index(bag):
    counts = Counter()
    for chunk in bag._chunks:
        counts.update(chunk.connection_counts)
    if counts.keys() - bag._connections.keys():
        raise ValueError('Unknown connection in bag chunk index')
    inventory = {}
    for connection in bag._connections.values():
        topic = inventory.setdefault(connection.topic, {'types': set(), 'message_count': 0, 'connections': 0})
        topic['types'].add(connection.datatype)
        topic['message_count'] += counts[connection.id]
        topic['connections'] += 1
    for topic in inventory.values():
        topic['types'] = sorted(topic['types'])
    start_ns = min((chunk.start_time.to_nsec() for chunk in bag._chunks), default=None)
    end_ns = max((chunk.end_time.to_nsec() for chunk in bag._chunks), default=None)
    return {
        'start_s': start_ns / _NSEC if start_ns is not None else None,
        'end_s': end_ns / _NSEC if end_ns is not None else None,
        'start_ns': start_ns,
        'end_ns': end_ns,
        'message_count': sum(counts.values()),
        'topics': dict(sorted(inventory.items())),
    }


def _summarize_times(stamps):
    stamps.sort()
    intervals = [later - earlier for earlier, later in zip(stamps, stamps[1:])]
    largest_gap = None
    if intervals:
        largest = max(intervals)
        position = intervals.index(largest)
        largest_gap = {
            'before_ns': stamps[position],
            'after_ns': stamps[position + 1],
            'duration_s': largest / _NSEC,
        }
    return {
        'message_count': len(stamps),
        'first_ns': stamps[0] if stamps else None,
        'last_ns': stamps[-1] if stamps else None,
        'interval_count': len(intervals),
        'median_interval_s': median(intervals) / _NSEC if intervals else None,
        'max_gap': largest_gap,
    }


def _read_window(bag, inventory, start, end, requested_topics):
    selected = set(requested_topics or inventory)
    available = selected.intersection(inventory)
    connections = {
        connection.id: connection.topic for connection in bag._connections.values()
        if connection.topic in available
    }
    stamps = defaultdict(list)
    # Noetic's public read_messages loads every message index and opens message data.
    # Read only the per-connection index records following overlapping chunks.
    for chunk in bag._chunks:
        if (chunk.end_time.to_nsec() / _NSEC < start or chunk.start_time.to_nsec() / _NSEC > end
                or connections.keys().isdisjoint(chunk.connection_counts)):
            continue
        header = bag._chunk_headers[chunk.pos]
        bag._file.seek(header.data_pos + header.compressed_size)
        bag._curr_chunk_info = chunk
        seen_connections = set()
        for _ in chunk.connection_counts:
            connection_id, entries = bag._reader.read_connection_index_record()
            if (connection_id in seen_connections
                    or chunk.connection_counts.get(connection_id) != len(entries)):
                raise ValueError('Inconsistent bag chunk index')
            seen_connections.add(connection_id)
            topic = connections.get(connection_id)
            if topic is not None:
                for entry in entries:
                    timestamp = entry.time.to_nsec()
                    if start <= timestamp / _NSEC <= end:
                        stamps[topic].append(timestamp)
    return {
        'status': 'ok' if any(stamps.values()) else 'no_samples',
        'start_s': start,
        'end_s': end,
        'requested_topics': requested_topics,
        'missing_topics': sorted(selected - available),
        'topics': {topic: _summarize_times(stamps[topic]) for topic in sorted(available)},
    }


def _probe_with_ros(path, start, end, topics, relative=False):
    try:
        import rosbag
        from rosbag.bag import _OP_FILE_HEADER, _read_header
    except (ImportError, OSError):
        return {'status': 'ros_unavailable', 'error': '系统 Python 无法导入 Noetic rosbag。'}

    result = {}
    try:
        with open(path, 'rb') as stream:
            version = stream.readline(64).rstrip()
            if version != b'#ROSBAG V2.0':
                if version.startswith(b'#ROSBAG'):
                    return {'status': 'unsupported_bag', 'error': '录包检查支持 ROS1 bag 2.0 格式。'}
                return {'status': 'unreadable_bag', 'error': '找不到有效的 ROS1 录包文件头。'}
            if 'encryptor' in _read_header(stream, _OP_FILE_HEADER):
                return {'status': 'unsupported_bag', 'error': '录包已加密。'}
            stream.seek(0)
            with rosbag.Bag(stream, 'r', skip_index=True) as bag:
                result['index'] = _read_index(bag)
                if start is not None:
                    if relative:
                        origin = result['index']['start_s']
                        if origin is None:
                            return dict(result, status='empty_bag', error='索引中没有首条记录时间。')
                        start, end = origin + start, origin + end
                    result['window'] = _read_window(bag, result['index']['topics'], start, end, topics)
    except rosbag.ROSBagUnindexedException:
        return dict(result, status='index_unavailable', error='录包索引缺失或无法读取。')
    except (OSError, EOFError, ValueError, KeyError, struct.error, rosbag.ROSBagException) as exc:
        return dict(result, status='unreadable_bag', error=f'录包读取失败（{type(exc).__name__}）。')
    return dict(result, status='ok')


if __name__ == '__main__' and sys.argv[1:] == ['--worker']:
    print(json.dumps(_probe_with_ros(**json.load(sys.stdin))))
