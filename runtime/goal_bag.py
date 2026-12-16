"""Record and retain one raw sensor bag per directly selected RViz goal."""
from collections import deque
from concurrent.futures import Future
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import threading
import time
from urllib.parse import urlparse
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]
BAG = 'navigation.bag'
INDEX = 'index.json'
REPORT = 'capture.json'
STATUS = 'capture_status.json'
SUMS = 'SHA256SUMS'
DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


def _now():
    return datetime.now(timezone.utc).isoformat()


def _json(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode()


def _object(payload):
    value = json.loads(payload)
    if not isinstance(value, dict):
        raise ValueError('采集记录格式无效')
    return value


def _identity(info):
    return info.st_dev, info.st_ino


def _file_info(fd, name):
    info = os.stat(name, dir_fd=fd, follow_symlinks=False)
    if not stat.S_ISREG(info.st_mode):
        raise ValueError('采包记录不是普通文件：'+name)
    return info


def _read(fd, name):
    handle = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    with os.fdopen(handle, 'rb') as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError('采包记录不是普通文件：'+name)
        return stream.read()


def _replace(fd, name, payload):
    temp = '.index-'+uuid4().hex
    handle = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=fd)
    try:
        with os.fdopen(handle, 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, name, src_dir_fd=fd, dst_dir_fd=fd)
    finally:
        try:
            os.unlink(temp, dir_fd=fd)
        except FileNotFoundError:
            pass


def _bag_name(name):
    if not isinstance(name, str) or name in ('', '.', '..') or name != name.strip():
        raise ValueError('请输入 bag 文件名')
    if name.startswith('.') or any(character in '/\\' or not character.isprintable()
                                  for character in name):
        raise ValueError('文件名不能含路径、隐藏前缀或控制字符')
    name = name if name.endswith('.bag') else name+'.bag'
    if len(os.fsencode(name)) > 255:
        raise ValueError('bag 文件名过长')
    return name


def _retire_bag(fd, name, expected):
    # Move the directory entry to private staging before unlinking. If the
    # entry was swapped after validation, put it back without overwriting.
    staging = '.bag-'+uuid4().hex
    os.mkdir(staging, 0o700, dir_fd=fd)
    staged = os.open(staging, DIRECTORY_FLAGS, dir_fd=fd)
    try:
        os.rename(name, 'bag', src_dir_fd=fd, dst_dir_fd=staged)
        try:
            info = _file_info(staged, 'bag')
            if (*_identity(info), info.st_size, info.st_mtime_ns) != expected:
                raise ValueError('bag 文件在操作时已改变')
            os.unlink('bag', dir_fd=staged)
        except (OSError, ValueError):
            os.link('bag', name, src_dir_fd=staged, dst_dir_fd=fd, follow_symlinks=False)
            os.unlink('bag', dir_fd=staged)
            raise
    finally:
        os.close(staged)
        try:
            os.rmdir(staging, dir_fd=fd)
        except OSError:
            # Keep a staged entry if a concurrent replacement prevented its restoration.
            pass


@dataclass
class _Segment:
    directory: Path
    view: dict
    directory_identity: tuple = None
    bag_identity: tuple = None
    process: object = None
    started_at: float = None
    stop_requested: bool = False
    stop_sent: bool = False
    ready: bool = False
    error: str = None


class GoalBagStore:
    """Handle disk and recorder work off the runtime thread.

    Start and stop metadata are merged in index.json. An external index never
    grants authority over the referenced recording.
    """

    def __init__(self, output, ros_master_uri, *, popen=subprocess.Popen):
        self.output = Path(os.path.abspath(output))
        self.ros_master_uri = ros_master_uri
        self.popen = popen
        self._lock = threading.Lock()
        self._operations = deque()
        self._views = {}
        self._worker = None
        self._closed = False
        self._segments = {}
        self._queued = deque()
        self._children = {}
        self._owner = None

    def _submit_locked(self, operation, *args):
        self._operations.append((operation, args))
        if self._worker is None:
            self._worker = threading.Thread(target=self._run, name='goal-bag')
            self._worker.start()

    def _new(self, metadata, *, external):
        metadata = _object(_json(dict(metadata)))
        segment_id = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_')+uuid4().hex
        directory = self.output/'goal_bags'/segment_id
        view = dict(id=segment_id, segment_id=segment_id, name=None, bag=None,
                    index=str(directory/INDEX), capture_report=None, capture_status=None,
                    status='preparing', manageable=False, external=external,
                    error=None, created_at=_now(), metadata=metadata)
        segment = _Segment(directory, view)
        with self._lock:
            if self._closed:
                raise RuntimeError('采包会话已关闭')
            self._views[segment_id] = deepcopy(view)
            self._submit_locked(self._create, segment, external)
        return segment_id

    def start(self, metadata):
        return self._new(metadata, external=False)

    def index_external(self, metadata):
        return self._new(metadata, external=True)

    def stop(self, segment_id, **metadata):
        metadata = _object(_json(metadata))
        with self._lock:
            if not self._closed and segment_id in self._views:
                self._submit_locked(self._stop, segment_id, metadata)

    def poll(self, segment_id):
        with self._lock:
            return deepcopy(self._views.get(segment_id))

    def items(self):
        with self._lock:
            keys = ('id', 'segment_id', 'name', 'status', 'manageable')
            return [{key: view[key] for key in keys} for view in self._views.values()]

    def _request_file_change(self, segment_id, name):
        result = Future()
        with self._lock:
            if self._closed:
                result.set_exception(RuntimeError('采包会话已关闭'))
            else:
                self._submit_locked(self._change_file, result, segment_id, name)
        return result

    def rename(self, segment_id, name):
        if name is None:
            result = Future()
            result.set_exception(ValueError('请输入 bag 文件名'))
            return result
        return self._request_file_change(segment_id, name)

    def delete(self, segment_id):
        return self._request_file_change(segment_id, None)

    def close(self):
        with self._lock:
            if not self._closed:
                self._closed = True
                self._submit_locked(self._stop_all)

    @contextmanager
    def _directory(self, segment, *, create=False):
        # Use directory descriptors throughout so symlinks cannot redirect
        # writes or deletion to another recording.
        fd = os.open('/', DIRECTORY_FLAGS)
        try:
            for component in (*self.output.parts[1:], 'goal_bags', segment.directory.name):
                if create:
                    try:
                        os.mkdir(component, 0o700, dir_fd=fd)
                    except FileExistsError:
                        if component == segment.directory.name:
                            raise
                child = os.open(component, DIRECTORY_FLAGS, dir_fd=fd)
                os.close(fd)
                fd = child
            identity = _identity(os.fstat(fd))
            if create:
                segment.directory_identity = identity
            elif identity != segment.directory_identity:
                raise ValueError('分段目录已改变')
            yield fd
        finally:
            os.close(fd)

    def _publish(self, segment, **updates):
        view = dict(segment.view, **updates)
        if view != segment.view or segment.view['id'] not in self._segments:
            with self._directory(segment) as fd:
                _replace(fd, INDEX, _json(view))
                os.fsync(fd)
        self._cache(segment, view)

    def _cache(self, segment, view):
        segment.view = view
        with self._lock:
            self._views[view['id']] = deepcopy(view)

    def _fail(self, segment, error):
        segment.error = str(error)[:300]
        try:
            self._publish(segment, status='failed', error=segment.error, manageable=False)
        except (OSError, ValueError):
            self._cache(segment, dict(segment.view, status='failed', error=segment.error,
                                      manageable=False))

    def _create(self, segment, external):
        try:
            with self._directory(segment, create=True):
                pass
            self._publish(segment, status='external' if external else 'preparing')
        except (OSError, ValueError) as error:
            self._fail(segment, error)
        self._segments[segment.view['id']] = segment
        if not external and segment.error is None:
            self._queued.append(segment)

    def _stop(self, segment_id, metadata):
        segment = self._segments[segment_id]
        first_stop = not segment.stop_requested
        segment.stop_requested = True
        updates = dict(metadata=dict(segment.view['metadata'], **metadata))
        if first_stop:
            updates['stop_requested_at'] = _now()
        if segment.view['status'] in ('preparing', 'recording'):
            updates['status'] = 'finalizing'
        try:
            self._publish(segment, **updates)
        except (OSError, ValueError) as error:
            self._fail(segment, error)

    def _stop_all(self):
        for segment_id, segment in self._segments.items():
            if not segment.stop_requested and segment.view['status'] in ('preparing', 'recording', 'finalizing',
                                                                         'external'):
                self._stop(segment_id, {'end_reason': 'session_closed'})

    def _start_next(self):
        if self._owner is not None:
            return
        while self._queued:
            segment = self._queued.popleft()
            if segment.stop_requested:
                self._fail(segment, 'recording_cancelled_before_start')
                continue
            try:
                master = urlparse(self.ros_master_uri or '')
                if master.scheme != 'http' or not master.hostname:
                    raise ValueError('会话未提供有效 ROS master 地址')
                command = ['bash', str(ROOT/'perception/capture/record_navigation.sh'),
                           '--segment-directory', str(segment.directory),
                           '--status-file', str(segment.directory/STATUS),
                           '--parent-pid', str(os.getpid()),
                           '--note', 'RViz goal segment '+segment.view['id']]
                if segment.view['metadata'].get('include_rgb'):
                    command.append('--with-rgb')
                with self._directory(segment) as fd:
                    handle = os.open('capture.log', os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                                     0o600, dir_fd=fd)
                    with os.fdopen(handle, 'wb') as log:
                        segment.process = self.popen(command, cwd=str(ROOT), stdout=log,
                                                     stderr=subprocess.STDOUT, start_new_session=True,
                                                     env=dict(os.environ, SOCIAL_NAV_RECORD_ROS_MASTER_URI=self.ros_master_uri))
                segment.started_at = time.monotonic()
                self._owner = segment.view['id']
                self._children[self._owner] = segment
                return
            except (OSError, ValueError) as error:
                self._fail(segment, error)

    def _child_status(self, segment):
        try:
            with self._directory(segment) as fd:
                return _object(_read(fd, STATUS))
        except FileNotFoundError:
            return {}

    def _checked_bag(self, fd, segment, status):
        bag = segment.directory/BAG
        report = _object(_read(fd, REPORT))
        info = _file_info(fd, BAG)
        try:
            os.stat(BAG+'.active', dir_fd=fd, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise ValueError('分段 bag 尚未正常关闭')
        digest = report.get('sha256', '')
        if (status.get('bag') != str(bag) or status.get('capture_report') != str(segment.directory/REPORT)
                or report.get('bag') != str(bag) or report.get('status') != 'saved'
                or report.get('complete') is not True or report.get('bag_closed_and_index_readable') is not True
                or not isinstance(digest, str) or not re.fullmatch(r'[a-f0-9]{64}', digest)
                or info.st_size <= 0 or report.get('size_bytes') != info.st_size
                or _read(fd, SUMS) != (digest+'  '+BAG+'\n').encode()):
            raise ValueError('分段 bag 缺少一致的校验记录')
        segment.bag_identity = (*_identity(info), info.st_size, info.st_mtime_ns)
        return digest

    def _update_child(self, segment):
        code = segment.process.poll()
        try:
            state = self._child_status(segment)
        except (OSError, ValueError) as error:
            self._fail(segment, error)
            segment.stop_requested = True
            state = {}
        status = state.get('status')
        paths = {key: str(segment.directory/name) for key, name in
                 (('bag', BAG), ('capture_report', REPORT), ('capture_status', STATUS))
                 if state and (key == 'capture_status' or state.get(key) == str(segment.directory/name))}
        if status == 'validating' or code is not None:
            if self._owner == segment.view['id']:
                self._owner = None
        if code is not None:
            self._children.pop(segment.view['id'])
            if code == 0 and status == 'saved' and segment.error is None:
                try:
                    with self._directory(segment) as fd:
                        digest = self._checked_bag(fd, segment, state)
                except (OSError, ValueError) as error:
                    self._publish(segment, status='failed', error=str(error)[:300],
                                  finished_at=_now(), recorder_exit_code=code, **paths)
                else:
                    self._publish(segment, status='saved', name=BAG, manageable=True, sha256=digest,
                                  finished_at=_now(), recorder_exit_code=code, **paths)
            else:
                self._publish(segment, status='needs_review' if status == 'needs_review' else 'failed',
                              error=segment.error or state.get('error') or 'capture_not_verified',
                              finished_at=_now(), recorder_exit_code=code, **paths)
            return
        elapsed = time.monotonic()-segment.started_at
        if status == 'recording':
            segment.ready = True
            if not segment.stop_requested:
                self._publish(segment, status='recording', **paths)
        if not segment.ready and not segment.stop_requested and elapsed > 30:
            segment.stop_requested = True
            self._fail(segment, 'recording_preparation_timeout')
        if status in ('finalizing', 'validating') and segment.error is None:
            self._publish(segment, status='finalizing', **paths)
        if status == 'failed' and segment.error is None:
            segment.stop_requested = True
            self._fail(segment, state.get('error') or 'capture_failed')
        self._send_stop(segment, state or elapsed > 3)

    def _send_stop(self, segment, signal_ready):
        if segment.stop_requested and not segment.stop_sent and signal_ready:
            try:
                segment.process.send_signal(signal.SIGINT)
            except ProcessLookupError:
                pass
            segment.stop_sent = True

    def _change_file(self, result, segment_id, new_name):
        if not result.set_running_or_notify_cancel():
            return
        try:
            segment = self._segments.get(segment_id)
            if segment is None or not segment.view['manageable']:
                raise ValueError('只可管理本会话已校验保存的 bag')
            name = None if new_name is None else _bag_name(new_name)
            if name != segment.view['name']:
                self._update_file(segment, name)
            result.set_result(deepcopy(segment.view))
        except (OSError, ValueError) as error:
            result.set_exception(error)

    def _update_file(self, segment, name):
        old_name = segment.view['name']
        old_bag = str(segment.directory/old_name)
        bag = str(segment.directory/name) if name else None
        view = dict(segment.view, name=name, bag=bag, updated_at=_now())
        if name is None:
            view.update(status='deleted', manageable=False, deleted_bag=old_bag)
        with self._directory(segment) as fd:
            info = _file_info(fd, old_name)
            if (*_identity(info), info.st_size, info.st_mtime_ns) != segment.bag_identity:
                raise ValueError('bag 文件自校验后已改变')
            original = {key: _read(fd, key) for key in (REPORT, STATUS, SUMS, INDEX)}
            report, status = (_object(original[key]) for key in (REPORT, STATUS))
            digest = segment.view['sha256']
            if (report.get('bag') != old_bag or status.get('bag') != old_bag
                    or report.get('sha256') != digest or report.get('status') != 'saved'
                    or status.get('status') != 'saved' or json.loads(original[INDEX]) != segment.view
                    or original[SUMS] != (digest+'  '+old_name+'\n').encode()):
                raise ValueError('分段采集报告、状态或摘要已改变')
            for record in (report, status):
                record.setdefault('recorded_bag', old_bag)
                record['bag'] = bag
                if name is None:
                    record.update(status='deleted', deleted_at=view['updated_at'])
            replacements = {REPORT: _json(report), STATUS: _json(status), INDEX: _json(view),
                            SUMS: (digest+'  '+name+'\n').encode() if name else b''}
            linked = False
            changed = []
            try:
                if name is not None:
                    os.link(old_name, name, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
                    linked = True
                    if _identity(_file_info(fd, name)) != _identity(info):
                        raise ValueError('bag 文件在改名时已改变')
                for key, payload in replacements.items():
                    _replace(fd, key, payload)
                    changed.append(key)
                os.fsync(fd)
                _retire_bag(fd, old_name, segment.bag_identity)
            except (OSError, ValueError):
                for key in reversed(changed):
                    _replace(fd, key, original[key])
                if linked:
                    os.unlink(name, dir_fd=fd)
                os.fsync(fd)
                raise
            self._cache(segment, view)
            os.fsync(fd)

    def _run(self):
        while True:
            with self._lock:
                operations = list(self._operations)
                self._operations.clear()
            for operation, args in operations:
                operation(*args)
            for segment in tuple(self._children.values()):
                try:
                    self._update_child(segment)
                except (OSError, ValueError) as error:
                    self._fail(segment, error)
                    segment.stop_requested = True
                    if segment.view['id'] in self._children:
                        self._send_stop(segment, time.monotonic()-segment.started_at > 3)
            self._start_next()
            with self._lock:
                if not (self._children or self._queued or self._operations):
                    self._worker = None
                    return
            time.sleep(.05)
