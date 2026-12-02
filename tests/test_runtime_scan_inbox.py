"""Dropped scan leases and localization barriers survive latest-only reception."""
import queue
import threading
import unittest

from runtime.__main__ import _live_agent_scan_queue, parser
from runtime.scan_inbox import LatestScanInbox,ScanCadence


class Wire:
    def __init__(self):self.messages=queue.Queue();self.acks=[];self.socket=self
    def recv(self):
        result=self.messages.get(timeout=3)
        if result is None:raise EOFError()
        return result
    def send(self,value):self.acks.append(value)
    def settimeout(self,value):pass
    def shutdown(self,value):self.messages.put(None)


def scan(index,*,health=0,generation=0):
    return dict(kind='scan',stamp_s=float(index),buffer=dict(slot=index,epoch=1),
        state=dict(health=health,session_id='test',generation=generation,frame_id='odom'))


class ScanInboxTests(unittest.TestCase):
    def test_latest_agent_scan_queue_is_realtime_and_preserves_archives(self):
        for options, latest in [
            ([],False),
            (['--live'],False),
            (['--agent-observations'],False),
            (['--live','--agent-observations'],True),
            (['--live','--agent-observations','--agent-seating'],True),
            (['--replay-live-scheduling','--agent-observations','--agent-follow-candidates'],True),
        ]:
            args=parser().parse_args(['--output','test',*options])
            self.assertEqual(_live_agent_scan_queue(args,archiving=False),latest)
            self.assertFalse(_live_agent_scan_queue(args,archiving=True))
    def test_rate_accepts_small_stamp_jitter_once_per_slot_and_resets_on_new_identity(self):
        rate=ScanCadence(10)
        row=dict(session_id='test',generation=0,frame_id='odom')
        for nanos,expected in [(0,True),(99_749_000,True),(100_050_000,False),(198_000_000,True),
                               (199_999_900,False),(500_300_000,True),(500_500_000,False)]:
            row['stamp_ns']=nanos
            self.assertEqual(rate.due(row),expected)
            if expected:rate.record(row)
            self.assertEqual(row['stamp_ns'],nanos)
        self.assertTrue(rate.due(dict(row,generation=1,stamp_ns=0)))

    def test_phase_drift_and_fractional_rate_select_each_slot_once(self):
        for rate_hz,expected in [(10,400),(7.5,300)]:
            cadence=ScanCadence(rate_hz)
            chosen=[]
            for index in range(400):
                row=dict(session_id='test',generation=0,frame_id='odom',
                         stamp_ns=index*99_990_000+(index%3)*200_000)
                if cadence.due(row):
                    chosen.append(row['stamp_ns'])
                    cadence.record(row)
                self.assertFalse(cadence.due(row))
            self.assertEqual(len(chosen),expected)
        archive=ScanCadence(10,centered=False)
        row=dict(session_id='test',generation=0,frame_id='odom',stamp_ns=0)
        archive.record(row)
        self.assertFalse(archive.due(dict(row,stamp_ns=98_000_000)))
        self.assertTrue(archive.due(dict(row,stamp_ns=99_999_500)))

    def test_same_scan_map_keeps_every_detection_after_localization_starts(self):
        # Simulate a 10 Hz lidar, 7.5 Hz detector, and first map one scan later.
        detector = ScanCadence(7.5)
        maps = [ScanCadence(hz) for hz in (5., 7.5, 10.)]
        counts = [0, 0, 0]
        eligible = 0
        for index in range(400):
            row = dict(session_id='test', generation=0, frame_id='odom', stamp_ns=index*100_000_000)
            if not detector.due(row):
                continue
            detector.record(row)
            if index == 0:
                continue
            eligible += 1
            for n, cadence in enumerate(maps):
                if cadence.due(row, selected_by=detector):
                    cadence.record(row)
                    counts[n] += 1
        self.assertEqual(counts[1:], [eligible, eligible])
        self.assertAlmostEqual(counts[0]/40., 5., delta=.05)

    def test_replacement_releases_only_pending_and_preserves_every_pose(self):
        wire=Wire();observed=[];complete=threading.Event()
        def observe(packet):
            observed.append(packet['stamp_s'])
            if len(observed)==3:complete.set()
        inbox=LatestScanInbox(wire,observe,lambda _:None,10.)
        try:
            for i in (1,2,3):wire.messages.put(scan(i))
            self.assertTrue(complete.wait(3));packet=inbox.recv()
            self.assertEqual(packet['stamp_s'],3.);self.assertEqual(observed,[1.,2.,3.])
            self.assertEqual([r['slot'] for r in wire.acks],[1,2])
            inbox.release(packet);wire.messages.put(dict(kind='end'))
            self.assertEqual(inbox.recv()['kind'],'end')
            self.assertEqual([r['slot'] for r in wire.acks],[1,2,3]);self.assertEqual(inbox.replaced,2)
        finally:inbox.close()

    def test_skipped_invalid_pose_or_lifecycle_change_blocks_old_map_submission(self):
        for change in ('failure','generation'):
            wire=Wire();invalid=[];seen=threading.Event()
            inbox=LatestScanInbox(wire,lambda p:seen.set(),lambda row:invalid.append(row),10.)
            try:
                wire.messages.put(scan(1));old=inbox.recv();inbox.release(old);seen.clear()
                wire.messages.put(scan(2,health=1 if change=='failure' else 0,generation=1 if change=='generation' else 0))
                self.assertTrue(seen.wait(3));new=inbox.recv();inbox.release(new)
                submitted=[]
                self.assertFalse(inbox.submit_if_current(old,lambda:submitted.append('old')))
                self.assertTrue(inbox.submit_if_current(new,lambda:submitted.append('new')))
                self.assertEqual(submitted,['new']);self.assertEqual(invalid,[new['state']])
            finally:inbox.close()

    def test_receiver_failure_reaches_consumer(self):
        wire=Wire();inbox=LatestScanInbox(wire,lambda p:None,lambda _:None,10.)
        wire.messages.put(None)
        try:
            with self.assertRaisesRegex(RuntimeError,'EOFError'):inbox.recv()
        finally:inbox.close()

    def test_pending_failed_localization_invalidates_even_when_replaced_by_recovery(self):
        wire=Wire();invalidated=[];recovered=threading.Event()

        def observe(packet):
            if packet['stamp_s']==3.:recovered.set()

        inbox=LatestScanInbox(wire,observe,invalidated.append,10.)
        try:
            wire.messages.put(scan(1));active=inbox.recv()
            wire.messages.put(scan(2,health=1));wire.messages.put(scan(3))
            self.assertTrue(recovered.wait(3))
            latest=inbox.recv()
            published=[]
            self.assertFalse(inbox.submit_if_current(active,lambda:published.append(active['stamp_s'])))
            self.assertTrue(inbox.submit_if_current(latest,lambda:published.append(latest['stamp_s'])))
            self.assertEqual(published,[3.])
            self.assertEqual([row['health'] for row in invalidated],[1])
            inbox.release(active);inbox.release(latest)
            self.assertEqual([r['slot'] for r in wire.acks],[2,1,3])
        finally:inbox.close()
