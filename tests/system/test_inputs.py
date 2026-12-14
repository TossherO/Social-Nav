"""Runtime inputs, sensor association, scan delivery and timing."""

import copy
import json
import queue
import socket
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from perception.mapping_localization.context import LocalizationContext
from perception.mapping_localization.native import rs16_preprocess
from perception.sensors.observations import bag_observations, selected_messages
from perception.sensors.pointcloud import pointcloud_fields
from runtime.__main__ import _live_agent_scan_queue, parser
from runtime.association import AssociationInbox
from runtime.metrics import Metrics
from runtime.scan_inbox import LatestScanInbox, ScanCadence

from tests.fixtures.scenes import match, pose


class AssociationRefreshTests(unittest.TestCase):
    def test_confirmation_uses_consecutive_matches_after_failure(self):
        context=LocalizationContext('roll_fast_lio',allow_local_only=True,confirm_matches=3)
        valid=[]
        for stamp,health in ((1.,0),(1.1,2),(1.2,0),(1.3,0),(1.4,0)):
            context.update(pose(stamp));context.add_match(match(stamp,health=health))
            valid.append(context.refresh()[1]['valid'])
        self.assertEqual(valid,[False,False,False,False,True])

    def test_same_pose_refresh_requires_confirmation_and_keeps_source_time(self):
        context=LocalizationContext('roll_fast_lio',allow_local_only=True)
        original=context.update(pose(1))[1];context.add_match(match(1))
        self.assertFalse(context.refresh()[1]['valid'])
        context.update(pose(1.1));context.add_match(match(1.1))
        state,new=context.refresh()
        self.assertTrue(new['valid']);self.assertEqual(new['measurement_stamp_s'],1.1)
        self.assertEqual(state['stamp_s'],1.1);self.assertEqual(context.last_stamp,1.1)
        self.assertFalse(original['valid']);self.assertEqual(len(context.history),2)
        self.assertIsNone(context.update(pose(1.1)))
        context.add_match(match(1.2))
        self.assertEqual(context.refresh()[1]['measurement_stamp_s'],1.1)

    def test_failed_match_invalid_pose_and_retired_session_cannot_restore_old_association(self):
        context=LocalizationContext('roll_fast_lio',allow_local_only=True,confirm_matches=1)
        context.update(pose(1));context.add_match(match(1));self.assertTrue(context.refresh()[1]['valid'])
        context.add_match(match(1,health=2));self.assertFalse(context.refresh()[1]['valid'])
        context.update(pose(1.1,health=2));context.add_match(match(1.1))
        self.assertFalse(context.refresh()[1]['valid'])
        context.update(pose(1.2,generation=1));context.add_match(match(1.1))
        self.assertFalse(context.refresh()[1]['valid'])


class AssociationInboxTests(unittest.TestCase):
    def setUp(self):
        self.reader,self.writer=socket.socketpair(socket.AF_UNIX,socket.SOCK_DGRAM)
        self.inbox=AssociationInbox(self.reader,Metrics())
        self.original=dict(stamp_s=2.,measurement_stamp_s=1.9,valid=True,local_session_id='s',
            local_generation=0,local_frame='odom',map_id='m',asset_fingerprint='asset')

    def tearDown(self):self.inbox.close();self.writer.close()
    def send(self,**fields):self.writer.send(json.dumps(dict(self.original,**fields)).encode())

    def test_newer_result_and_failure_apply_without_mutating_the_original(self):
        frozen=copy.deepcopy(self.original)
        self.send(measurement_stamp_s=2.)
        fresh=self.inbox.select(self.original);self.assertEqual(fresh['measurement_stamp_s'],2.)
        self.send(measurement_stamp_s=2.,valid=False)
        self.assertFalse(self.inbox.select(self.original)['valid'])
        self.assertEqual(self.original,frozen);self.assertTrue(fresh['valid'])

    def test_future_wrong_frame_generation_and_asset_are_not_substituted(self):
        for fields in (dict(measurement_stamp_s=2.1),dict(stamp_s=2.1,measurement_stamp_s=2.),
                       dict(local_generation=1),dict(local_frame='other'),dict(asset_fingerprint='other')):
            self.inbox.cache.clear();self.send(**fields)
            self.assertIs(self.inbox.select(self.original),self.original)

    def test_older_late_result_cannot_replace_a_newer_failure_and_cache_is_bounded(self):
        self.send(measurement_stamp_s=2.,valid=False);self.send(measurement_stamp_s=1.9)
        self.assertFalse(self.inbox.select(self.original)['valid'])
        for i in range(80):
            self.send(stamp_s=3.+i,measurement_stamp_s=3.+i)
            self.inbox.select(self.original)
        self.assertEqual(len(self.inbox.cache),64)


class Rs16ScanTests(unittest.TestCase):
    def test_padded_cloud_preserves_raw_points_and_original_sample_indices(self):
        width, height, point_step = 6, 2, 30
        row_step = width * point_step + 11
        names = ('x', 'y', 'z', 'intensity', 'timestamp')
        offsets = (0, 8, 12, 16, 22)
        dtype = np.dtype(dict(names=names, formats=('>f8', '>f4', '>f4', '>u2', '>f8'),
                              offsets=offsets, itemsize=point_step))
        data = bytearray(row_step * height)
        cloud = np.ndarray((height, width), dtype=dtype, buffer=data, strides=(row_step, point_step))
        cloud['x'] = [[2., 2., 2., 2., 1., 2.], [2., 2., 2., 2., 3., 2.]]
        cloud['z'][0, 0] = np.nan
        cloud['z'][1, 0] = 2.
        cloud['y'][1, 4] = -0.
        cloud['intensity'] = np.arange(100, 112).reshape(height, width)
        offset = np.arange(12).reshape(height, width) * .01
        offset[1, 2] = np.nan
        config = dict(common=dict(lid_topic='/points', imu_topic='/imu'),
                      preprocess=dict(lidar_type=4, scan_line=16, blind=1.),
                      feature_extract_enable=False, point_filter_num=2)
        stamp = SimpleNamespace(to_sec=lambda: 200., to_nsec=lambda: 200_000_000_000)
        scan = SimpleNamespace(
            width=width, height=height, point_step=point_step, row_step=row_step, is_bigendian=True,
            fields=[SimpleNamespace(name=name, offset=field_offset, count=1, datatype=datatype)
                    for name, field_offset, datatype in zip(names, offsets, (8, 7, 7, 4, 8))],
            header=SimpleNamespace(stamp=stamp, frame_id='rslidar'))
        imu_stamp = SimpleNamespace(to_sec=lambda: 201., to_nsec=lambda: 201_000_000_000)
        vector = SimpleNamespace(x=0., y=0., z=0.)
        imu = SimpleNamespace(header=SimpleNamespace(stamp=imu_stamp),
                              linear_acceleration=vector, angular_velocity=vector)
        rows = [('/points', scan, None), ('/imu', imu, None)]
        raw = np.column_stack([cloud[k].reshape(-1) for k in names[:4]]).astype(np.float32)
        for base, stamp_at_end in ((0., True), (1_795_000_000., False)):
            with self.subTest(base=base, stamp_at_end=stamp_at_end):
                cloud['timestamp'] = base + offset
                scan.data = bytes(data)
                config['preprocess']['stamp_at_scan_end'] = stamp_at_end
                with np.errstate(invalid='raise'):
                    batch, = bag_observations(None, config, messages=rows)
                self.assertEqual(batch['raw'].tobytes(), raw.tobytes())
                times = ((base + offset.reshape(-1)[[2, 10]] - base) * 1000).astype(np.float32)
                expected = np.column_stack((raw[[2, 10]], times))
                self.assertEqual(batch['points'].tobytes(), expected.tobytes())
                duration = float(times[-1]) / 1000
                end = 200. if stamp_at_end else 200. + duration
                self.assertEqual((batch['begin'], batch['end']), (end - duration, end))

        # An unsampled final point still determines whether timestamps are valid.
        cloud['timestamp'][-1, -1] = base
        scan.data = bytes(data)
        with self.assertRaisesRegex(ValueError, 'requires measured point timestamps'):
            rs16_preprocess(pointcloud_fields(scan, names), config, 200.)


class ImuTimeTests(unittest.TestCase):
    def messages(self,stamps):
        for index,ns in enumerate(stamps):
            stamp=SimpleNamespace(to_sec=lambda ns=ns:ns/1.e9,to_nsec=lambda ns=ns:ns)
            vector=SimpleNamespace(x=0.,y=0.,z=0.)
            msg=SimpleNamespace(header=SimpleNamespace(stamp=stamp,seq=index),linear_acceleration=vector,
                angular_velocity=vector,_connection_header=dict(callerid='/synthetic_camera'))
            yield '/imu',msg,None

    def observe(self,stamps):
        config=dict(common=dict(lid_topic='/points',imu_topic='/imu',imu_time_offset=0.))
        return list(bag_observations(None,config,messages=self.messages(stamps)))

    def test_duplicate_keeps_nanoseconds_and_publisher_in_failure(self):
        with self.assertRaisesRegex(ValueError,r'previous_stamp_ns=1000000000, current_stamp_ns=1000000000.*caller=/synthetic_camera'):
            self.observe([1000000000,1000000000])

    def test_reversed_stamp_is_rejected_without_reordering(self):
        with self.assertRaisesRegex(ValueError,r'current_stamp_ns=999000000.*effective_delta_s=-0.001000000'):
            self.observe([1000000000,999000000])

    def test_camera_selection_preserves_sensor_nanoseconds(self):
        scan_ns=1_760_000_000_100_000_001
        def message(topic,ns):
            msg=next(self.messages([ns]))[1]
            msg.header.frame_id='sensor'
            return topic,msg,None
        rows=[message('/rgb',scan_ns+1),message('/rgb',scan_ns),message('/points',scan_ns),
              message('/imu',scan_ns+1_000_000)]
        config=dict(common=dict(lid_topic='/points',imu_topic='/imu'),preprocess={})
        fields={k:np.zeros(1) for k in ('x','y','z','intensity','timestamp')}
        with patch('perception.sensors.observations.pointcloud_fields',return_value=fields), \
                patch('perception.sensors.observations.rs16_preprocess',side_effect=lambda f,c,t:(np.zeros((1,5)),t-.1,t)), \
                patch('perception.sensors.observations.rgb_array',return_value=np.zeros((1,1,3),np.uint8)):
            batch,=bag_observations(None,config,messages=rows,image_topics=dict(rgb='/rgb'))
        self.assertEqual(batch['stamp_ns'],scan_ns)
        self.assertEqual(batch['rgb_stamp_ns'],scan_ns)

    def test_interval_keeps_leading_imu_and_each_input_mode_camera_history(self):
        def header(t):
            return SimpleNamespace(stamp=SimpleNamespace(to_sec=lambda:t,to_nsec=lambda:round(t*1e9)),
                seq=0,frame_id='sensor')
        vector=SimpleNamespace(x=0.,y=0.,z=0.)
        def imu(t):return SimpleNamespace(header=header(t),linear_acceleration=vector,angular_velocity=vector)
        def lidar(t):return SimpleNamespace(header=header(t))
        camera=SimpleNamespace(header=header(1.1),K=[1.]*9,D=[],width=1,height=1,distortion_model='none')
        image=SimpleNamespace(header=header(1.12))
        rows=[('/imu',imu(.9),None),('/points',lidar(1.),None),('/info',camera,None),
              ('/rgb',image,None),('/imu',imu(1.15),None),('/points',lidar(1.2),None),
              ('/imu',imu(1.25),None),('/points',lidar(1.45),None)]
        config=dict(common=dict(lid_topic='/points',imu_topic='/imu'),preprocess={})
        topics=dict(rgb='/rgb',camera_info='/info')
        fields={k:np.array([0.],np.float32) for k in ('x','y','z','intensity','timestamp')}
        def decode(source,**kwargs):
            with patch('perception.sensors.observations.pointcloud_fields',return_value=fields), \
                    patch('perception.sensors.observations.rs16_preprocess',side_effect=lambda f,c,t:(np.zeros((1,5)),t-.1,t)), \
                    patch('perception.sensors.observations.rgb_array',return_value=np.zeros((1,1,3),np.uint8)):
                return list(bag_observations(None,config,messages=source,image_topics=topics,**kwargs))
        direct=decode(rows,start=.2,duration=.2)
        selected=list(selected_messages(None,config,start=.2,duration=.2,messages=rows,image_topics=topics))
        chained=decode(selected)
        self.assertEqual([row[0] for row in selected],['/imu','/imu','/points','/imu'])
        self.assertEqual(len(direct),1);self.assertEqual(len(chained),1)
        self.assertEqual(direct[0]['rgb_stamp'],1.12);self.assertIsNone(chained[0]['rgb_stamp'])
        np.testing.assert_array_equal(direct[0]['imu'],chained[0]['imu'])
        self.assertEqual(direct[0]['stamp_ns'],chained[0]['stamp_ns'])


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
