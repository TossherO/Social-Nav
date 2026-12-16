"""Run detection and tracking in a separate interpreter over leased scan buffers."""

import socket
import subprocess
import sys
from time import monotonic

from .transport import Connection, frame_ref


class DetectorProcess:
    def __init__(self, config, *, ramp, trace_timing, log, startup_timeout, timeout):
        self.timeout = timeout
        parent, child = socket.socketpair()
        self.wire = Connection(parent)
        self.worker = None
        self.attached = False
        try:
            with child:
                self.worker = subprocess.Popen(
                    [sys.executable, '-B', '-m', __name__, str(child.fileno())],
                    pass_fds=(child.fileno(),), stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            parent.settimeout(startup_timeout)
            self.wire.send(dict(config=config, ramp=ramp, trace_timing=trace_timing))
            self.metadata = self._receive('ready')['metadata']
            parent.settimeout(timeout)
        except BaseException:
            self._abort()
            raise

    def _receive(self, kind):
        try:
            packet = self.wire.recv()
        except (OSError, EOFError) as error:
            raise RuntimeError('Detection process unavailable; see detector.log') from error
        if packet.get('kind') != kind:
            raise RuntimeError('Unexpected detection process response; see detector.log')
        return packet

    def attach(self, reader):
        self.wire.send_fd(reader.fd)
        self.wire.send(dict(owner=reader.owner, slots=reader.slots, slot_bytes=reader.slot_bytes))
        self._receive('attached')
        self.attached = True

    def step(self, buffer, frame, *, reset, association):
        try:
            self.wire.send(dict(kind='step', buffer=buffer, frame=frame,
                                reset=reset, association=association))
            packet = self._receive('result')
            people = packet['people']
            if (people['observation_id'], people['stamp_s']) != (frame['observation_id'], frame['stamp_s']):
                raise RuntimeError('Detection process returned a result for a different scan')
            return people, packet['started_mono']
        except BaseException:
            # The caller releases the upstream lease on return, including on errors.
            self._abort()
            raise

    def _abort(self):
        self.wire.close()
        if self.worker is not None and self.worker.poll() is None:
            self.worker.kill()
            self.worker.wait()

    def close(self):
        if self.wire.socket.fileno() < 0:
            return None
        if not self.attached:
            self._abort()
            return None
        try:
            self.wire.send(dict(kind='close'))
            result = self._receive('closed')['metrics']
            if self.worker.wait(timeout=self.timeout):
                raise RuntimeError('Detection process failed during shutdown; see detector.log')
            return result
        finally:
            self._abort()


def _run(wire):
    import numpy as np
    from perception.detection_tracking.inference.detector import SimpleDet3dDetector
    from perception.detection_tracking.inference.pipeline import Frame, PerceptionPipeline
    from .metrics import Metrics

    initialization = wire.recv()
    config = initialization['config']
    metrics = Metrics()
    detector = SimpleDet3dDetector(config['detector'], metrics=metrics, trace_timing=initialization['trace_timing'])
    pipeline = PerceptionPipeline(detector, config['tracking'])
    rail_filter = None
    if initialization['ramp'] is not None:
        from perception.detection_tracking.inference.ramp_rails import RampRailFilter
        from .static_map import load_static_map

        options = initialization['ramp'].copy()
        age_limit = options.pop('max_association_age_s')
        body_box = options.pop('body_box')
        base_from_lidar = options.pop('base_from_lidar')
        rail_filter = RampRailFilter(load_static_map(**options), age_limit,
                                     body_box=body_box, base_from_lidar=base_from_lidar)

    wire.send(dict(kind='ready', metadata=detector.metadata))
    reader = wire.recv_array_reader()
    try:
        wire.send(dict(kind='attached'))
        while True:
            packet = wire.recv()
            if packet['kind'] == 'close':
                wire.send(dict(kind='closed', metrics=metrics.summary()))
                return
            if packet['kind'] != 'step':
                raise ValueError('Unknown detection process request')
            for _ in range(packet['reset']):
                pipeline.reset()
            frame_info = packet['frame']
            if frame_info['world_from_lidar'] is not None:
                frame_info['world_from_lidar'] = np.asarray(frame_info['world_from_lidar'], dtype=float)
            # The parent already verified this sealed frame and retains the
            # producer's lease until this request has finished.
            arrays = reader.arrays(frame_ref(packet['buffer']), verify=False)
            frame = Frame(points=arrays['raw'], **frame_info)
            detection_mask = None
            if rail_filter is not None and frame.world_from_lidar is not None:
                session, generation = frame.pose_identity
                row = dict(session_id=session, generation=generation, frame_id=frame.world_frame)
                detection_mask = lambda boxes, transform: rail_filter.mask(
                    boxes, transform, packet['association'], row, frame.stamp_s, frame.points)
            started = monotonic()
            people = pipeline.step(frame, detection_mask=detection_mask)
            del frame, arrays
            wire.send(dict(kind='result', people=people, started_mono=started))
    finally:
        reader.close()


if __name__ == '__main__':
    # When launched with -m, the parent imports the module by its package name.
    with socket.socket(fileno=int(sys.argv[1])) as connection:
        _run(Connection(connection))
