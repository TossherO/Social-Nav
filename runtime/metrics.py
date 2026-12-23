"""Bounded stage samples and explicit CPU/device-copy accounting."""

from collections import Counter, deque
from contextlib import contextmanager
import gc
import json
from pathlib import Path
import sys
import threading
import time

import numpy as np


SLOW_SECONDS = .020


@contextmanager
def trace_slow(metrics, stage):
    """Only record slow operations, including time spent waiting for other threads."""
    if getattr(metrics, 'trace_path', None) is None:
        yield
        return
    start, cpu = time.monotonic(), time.thread_time()
    try:
        yield
    finally:
        metrics.record_slow(stage, start, cpu)


class Metrics:
    """Store milliseconds; transfer counts attribute consumers, not CUDA API calls."""

    def __init__(self, max_samples=10000, *, trace_path=None, trace_limit=20000):
        self.max_samples = max_samples
        self.samples = {}
        self.totals = {}
        self.bytes = Counter()
        self.counts = Counter()
        self.events = Counter()
        self.lock = threading.Lock()
        self.trace_path = None if trace_path is None else Path(trace_path)
        self.trace_rows = deque(maxlen=trace_limit)
        self.trace_lock = threading.Condition()
        self.trace_count = self.written = self.peak_queued = 0
        self.closing = False
        self.trace_error = None
        self._gc_start = None
        self.hardware_thread = None
        if self.trace_path is not None:
            self.writer = threading.Thread(target=self._stream, name='timing-writer', daemon=True)
            self.writer.start()

    def watch_hardware(self, gpu_uuid):
        if self.trace_path is None or self.closing or self.hardware_thread is not None:
            return
        from .hardware import sample_hardware
        self.hardware_stop = threading.Event()
        self.hardware_thread = threading.Thread(target=sample_hardware, name='timing-hardware',
                                                args=(self, self.hardware_stop, gpu_uuid), daemon=True)
        self.hardware_thread.start()

    def watch_gc(self):
        if self.trace_path is not None and not self.closing and self._on_gc not in gc.callbacks:
            gc.callbacks.append(self._on_gc)

    def _on_gc(self, phase, info):
        if phase == 'start':
            self._gc_start = time.monotonic(), time.thread_time()
        elif self._gc_start is not None:
            start, cpu = self._gc_start
            self._gc_start = None
            self.record_slow('gc', start, cpu, generation=info['generation'], collected=info['collected'])

    def record_slow(self, stage, start, cpu, **fields):
        end = time.monotonic()
        if end - start >= SLOW_SECONDS:
            self.trace('slow_stage', stage=stage, started_mono=start, ended_mono=end,
                       wall_ms=(end-start)*1000, thread_cpu_ms=(time.thread_time()-cpu)*1000,
                       thread_id=threading.get_native_id(), **fields)

    def trace(self, event, **fields):
        """Never wait for the disk. Count rows displaced by a full writer queue."""
        if self.trace_path is None:
            return
        with self.trace_lock:
            self.trace_rows.append(dict(event=event, monotonic_s=time.monotonic(), **fields))
            self.trace_count += 1
            self.peak_queued = max(self.peak_queued, len(self.trace_rows))
            if len(self.trace_rows) == 256:
                self.trace_lock.notify()

    def _stream(self):
        try:
            with self.trace_path.open('x') as stream:
                while True:
                    with self.trace_lock:
                        self.trace_lock.wait_for(lambda: self.closing or len(self.trace_rows) >= 256, timeout=1.)
                        batch = self.trace_rows
                        self.trace_rows = deque(maxlen=batch.maxlen)
                        done = self.closing
                    if batch:
                        stream.writelines(json.dumps(row, allow_nan=False, separators=(',', ':'))+'\n'
                                          for row in batch)
                        stream.flush()
                        self.written += len(batch)
                    if done:
                        return
        except Exception as error:
            self.trace_error = error

    def write_trace(self):
        """Stop once all producers have stopped, draining the last partial batch."""
        if self.trace_path is None or self.closing:
            return
        if self._on_gc in gc.callbacks:
            gc.callbacks.remove(self._on_gc)
        if self.hardware_thread is not None:
            self.hardware_stop.set()
            self.hardware_thread.join(timeout=1.)
        with self.trace_lock:
            self.closing = True
            self.trace_lock.notify()
        self.writer.join(timeout=10.)
        if self.writer.is_alive():
            raise TimeoutError('Timing writer failed to drain')
        if self.trace_error is not None:
            raise RuntimeError('Timing trace failed') from self.trace_error
        dropped = self.trace_count - self.written
        report = dict(written=self.written, dropped=dropped, complete=dropped==0,
                      peak_queued=self.peak_queued,
                      clock='host_monotonic_seconds; measurement_stamp_s remains original source time')
        with self.trace_path.with_suffix('.summary.json').open('x') as stream:
            json.dump(report, stream, indent=2)

    def event(self, name, count=1):
        with self.lock:
            self.events[name] += count

    def add(self, name, seconds):
        with self.lock:
            if name not in self.samples:
                self.samples[name] = deque(maxlen=self.max_samples)
            ms = seconds * 1000
            self.samples[name].append(ms)
            count, total, peak = self.totals.get(name, (0, 0., ms))
            self.totals[name] = count + 1, total + ms, max(peak, ms)

    @contextmanager
    def span(self, name):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, time.perf_counter() - start)

    def transfer(self, direction, nbytes, reason):
        if (direction not in ('h2d', 'd2h', 'd2d', 'host_copy') or
                not reason or nbytes < 0):
            raise ValueError('Invalid transfer attribution')
        key = direction + ':' + reason
        with self.lock:
            self.bytes[key] += int(nbytes)
            self.counts[key] += 1

    def summary(self):
        # Producers keep running while NumPy computes the percentiles.
        with self.lock:
            samples = {name: tuple(values) for name, values in self.samples.items() if values}
            totals = self.totals.copy()
            transfers, calls, events = dict(self.bytes), dict(self.counts), dict(self.events)
        stages = {}
        for name, values in samples.items():
            a = np.asarray(values)
            p50, p95, p99 = np.percentile(a, (50, 95, 99))
            count, total, peak = totals[name]
            stages[name] = dict(
                samples=len(a), mean=float(a.mean()), total_samples=count,
                session_mean=total/count, session_maximum=peak, p50=float(p50),
                p95=float(p95), p99=float(p99),
                maximum=float(a.max()),
            )
        process = dict(threads=threading.active_count())
        if sys.platform.startswith('linux'):
            import resource
            process['peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        torch = sys.modules.get('torch')
        if torch is not None and torch.cuda.is_initialized():
            process.update(torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                           torch_peak_reserved_bytes=torch.cuda.max_memory_reserved())
        return dict(
            process=process,
            stages_ms=stages,
            transfer_bytes=transfers,
            transfer_calls=calls,
            events=events,
            timing_scope='CPU wall time including blocking waits; GPU event timings explicitly named',
        )

