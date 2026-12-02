"""Drain sensor descriptors promptly while retaining one pending GPU scan lease."""
from collections import deque
import socket
import threading


class ScanCadence:
    """Use at most one received scan per source-time slot without changing its timestamp."""

    def __init__(self, hz, *, centered=True):
        self.period_ns = max(1, round(1e9 / hz))
        # A centered slot assigns measurements either side of its nominal
        # tick to the same slot. Detailed archives retain their old left edge.
        self.lead_ns = self.period_ns // 2 if centered else min(1000, self.period_ns - 1)
        self.identity = None
        self.next_ns = 0

    def due(self, row, *, selected_by=None):
        # The upstream clock already selected this scan. A second clock with a
        # later origin would periodically drop valid frames even at equal rates.
        if selected_by is not None and self.period_ns <= selected_by.period_ns:
            return True
        identity = (row['session_id'], row['generation'], row['frame_id'])
        return self.identity != identity or row['stamp_ns'] + self.lead_ns >= self.next_ns

    def record(self, row):
        identity = (row['session_id'], row['generation'], row['frame_id'])
        stamp = row['stamp_ns']
        if self.identity != identity:
            self.identity = identity
            self.next_ns = stamp
        slots = (stamp + self.lead_ns - self.next_ns) // self.period_ns + 1
        self.next_ns += slots * self.period_ns


class LatestScanInbox:
    def __init__(self,wire,observe,invalidate,drain_timeout):
        self.wire,self.observe,self.invalidate=wire,observe,invalidate
        self.drain_timeout=drain_timeout;self.condition=threading.Condition();self.send_lock=threading.Lock()
        self.pending=None;self.messages=deque();self.error=None;self.stopping=False
        self.epoch=0;self.identity=None;self.received=0;self.replaced=0
        self.thread=threading.Thread(target=self._run,name='runtime-scan-inbox',daemon=True);self.thread.start()

    def release(self,packet):
        ref=packet['buffer']
        with self.send_lock:self.wire.send(dict(slot=ref['slot'],epoch=ref['epoch']))

    def current(self,packet):
        with self.condition:return packet['_input_epoch']==self.epoch

    def submit_if_current(self,packet,submit):
        with self.condition:
            if packet['_input_epoch']!=self.epoch:return False
            submit()
            return True

    def _run(self):
        try:
            while True:
                packet=self.wire.recv()
                with self.condition:
                    if packet['kind']=='scan':
                        row=packet['state'];identity=tuple(row[k] for k in ('session_id','generation','frame_id'))
                        if row['health']!=0 or self.identity is not None and identity!=self.identity:
                            self.epoch+=1;self.invalidate(row)
                        self.identity=identity;packet['_input_epoch']=self.epoch
                        self.observe(packet);self.received+=1
                        if self.pending is not None:
                            self.release(self.pending);self.replaced+=1
                        self.pending=packet
                    else:
                        if packet['kind']=='draining':self.wire.socket.settimeout(self.drain_timeout)
                        self.messages.append(packet)
                    self.condition.notify_all()
                if packet['kind'] in ('end','error'):return
        except Exception as error:
            with self.condition:
                if not self.stopping:self.error=type(error).__name__+': '+str(error)
                self.condition.notify_all()

    def recv(self):
        with self.condition:
            self.condition.wait_for(lambda:self.pending is not None or self.messages or self.error)
            if self.error:raise RuntimeError('Sensor inbox failed: '+self.error)
            if self.pending is not None:
                packet=self.pending;self.pending=None;return packet
            return self.messages.popleft()

    def close(self):
        with self.condition:
            self.stopping=True
            if self.pending is not None:self.release(self.pending);self.pending=None
        if self.thread.is_alive():self.wire.socket.shutdown(socket.SHUT_RD)
        self.thread.join(timeout=2.)
        if self.thread.is_alive():raise TimeoutError('Sensor inbox failed to stop')
        return dict(policy='one_active_one_latest_pending',received=self.received,replaced=self.replaced)
