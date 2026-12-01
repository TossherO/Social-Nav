"""Dropped scan leases and localization barriers survive latest-only reception."""
import queue
import threading
import unittest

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

    def test_replacement_releases_only_pending_and_preserves_every_pose(self):
        wire=Wire();observed=[];complete=threading.Event()
        def observe(packet):
            observed.append(packet['stamp_s'])
            if len(observed)==3:complete.set()
        inbox=LatestScanInbox(wire,observe,lambda:None,10.)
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
            inbox=LatestScanInbox(wire,lambda p:seen.set(),lambda:invalid.append(True),10.)
            try:
                wire.messages.put(scan(1));old=inbox.recv();inbox.release(old);seen.clear()
                wire.messages.put(scan(2,health=1 if change=='failure' else 0,generation=1 if change=='generation' else 0))
                self.assertTrue(seen.wait(3));new=inbox.recv();inbox.release(new)
                submitted=[];inbox.submit_if_current(old,lambda:submitted.append('old'))
                inbox.submit_if_current(new,lambda:submitted.append('new'))
                self.assertEqual(submitted,['new']);self.assertEqual(invalid,[True])
            finally:inbox.close()

    def test_receiver_failure_reaches_consumer(self):
        wire=Wire();inbox=LatestScanInbox(wire,lambda p:None,lambda:None,10.)
        wire.messages.put(None)
        try:
            with self.assertRaisesRegex(RuntimeError,'EOFError'):inbox.recv()
        finally:inbox.close()
