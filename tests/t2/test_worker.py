"""Follow decisions and camera observations at the worker boundary."""

import hashlib
import io
import socket
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from perception.environment.context import fingerprint
from runtime.decision import DecisionBuffer
from runtime.follow_camera import CameraPairClient, CameraPairServer, FollowCameraHistory
from runtime.follow_decision import FollowDecisionWorker

from tests.fixtures.decision import follow_client, follow_search, observation


class FollowDecisionWorkerTests(unittest.TestCase):
    def setUp(self):
        self.handle=dict(task_id='f',goal_id='g',plan_revision=1,goal_revision=1,call_id='call')
        from PIL import Image
        out=io.BytesIO();Image.new('RGB',(15,35),'red').save(out,format='PNG');self.crop=out.getvalue()
        self.reference=dict(description='red jacket',clock_domain='synthetic',rgb_stamp_s=9.,
                            crop_sha256=hashlib.sha256(self.crop).hexdigest())
        self.reference['reference_id']=fingerprint(self.reference)

    def begin(self,worker):
        worker.begin(self.handle,'red jacket',reference=self.reference,crop=self.crop)

    def worker(self, client):
        return FollowDecisionWorker(follow_search,buffer=DecisionBuffer(max_frames=16,slot_bytes=32768),
                                    inference=lambda request:request.infer(client_factory=client))

    def feed(self,worker):
        for i in range(12):
            row,arrays,association,scene=observation(round(10+i/10,1))
            worker.submit(row,arrays,scene=scene,image_metadata=None,association=association)

    def wait_result(self,worker):
        deadline=time.monotonic()+5
        while time.monotonic()<deadline:
            result=worker.poll()
            if result is not None:return result
            time.sleep(.01)
        self.fail('T2 worker did not finish')

    def test_prewarm_owns_no_frame_or_target_and_runs_once(self):
        started=threading.Event()
        def prepare():
            started.set()
            return object()
        worker=FollowDecisionWorker(follow_search,buffer=DecisionBuffer(max_frames=16,slot_bytes=32768),
                                    image_preparer_factory=prepare)
        self.addCleanup(worker.close)
        self.assertTrue(worker.prewarm())
        self.assertTrue(started.wait(2))
        self.assertTrue(worker.warmup_done.wait(2))
        self.assertFalse(worker.inflight)
        self.assertFalse(worker.prewarm())
        self.assertIsNone(worker.task)
        self.assertIsNone(worker.reference)
        self.assertIsNone(worker.poll())
        self.assertFalse(worker.buffer.pool.leases)

    def test_submit_after_poll_schedules_next_frame_and_keeps_fixed_reference(self):
        worker=self.worker(follow_client('P0'))
        try:
            self.begin(worker);self.feed(worker)
            first=self.wait_result(worker)
            row,arrays,association,scene=observation(11.2)
            self.assertTrue(worker.submit(row,arrays,scene=scene,image_metadata=None,association=association))
            second=self.wait_result(worker)
            self.assertEqual(second['prepared']['source_stamp_s'],scene.record['as_of'])
            self.assertGreater(second['prepared']['source_stamp_s'],first['prepared']['source_stamp_s'])
            self.assertEqual(second['prepared']['reference_id'],first['prepared']['reference_id'])
        finally:worker.close()

    def test_stale_localization_result_cannot_update_active_follow(self):
        started=threading.Event();resume=threading.Event()

        def inference(request):
            started.set()
            if not resume.wait(3):raise TimeoutError('Test did not release T2 request')
            return request.infer(client_factory=follow_client('P0'))

        worker=FollowDecisionWorker(follow_search,buffer=DecisionBuffer(max_frames=16,slot_bytes=32768),
                                    inference=inference)
        try:
            self.begin(worker);self.feed(worker)
            self.assertTrue(started.wait(3))
            worker.invalidate_observations()
            resume.set()
            deadline=time.monotonic()+3
            while worker.snapshot()['inflight'] and time.monotonic()<deadline:time.sleep(.01)
            self.assertFalse(worker.snapshot()['inflight'])
            self.assertIsNone(worker.poll())
            self.assertTrue(worker.snapshot()['active'])
            self.assertTrue(worker.snapshot()['reference_fixed'])
        finally:
            resume.set()
            worker.close()

    def test_idle_candidate_preview_does_not_start_model_request(self):
        published=[]
        worker=FollowDecisionWorker(follow_search,buffer=DecisionBuffer(max_frames=16,slot_bytes=32768),
            inference=lambda _:self.fail('preview must not call the model'),
            publish_agent_frame=lambda *args:published.append(args))
        try:
            self.feed(worker)
            deadline=time.monotonic()+3
            while not published and time.monotonic()<deadline:time.sleep(.01)
            self.assertTrue(published);self.assertIsNone(published[0][0])
            self.assertIsNone(worker.poll())
        finally:worker.close()

    def test_first_unassociated_preview_uses_its_own_frame_without_scheduling_warmup(self):
        row, arrays, association, scene = observation(10.)
        published = threading.Event()
        def prepare(entries, history, read):
            return [dict(entries[0], association=association)]
        worker = FollowDecisionWorker(follow_search, buffer=DecisionBuffer(max_frames=16, slot_bytes=32768),
            image_preparer_factory=lambda: SimpleNamespace(prepare=prepare),
            publish_agent_frame=lambda *_: published.set(),
            inference=lambda _: self.fail('preview must not call the model'))
        self.addCleanup(worker.close)
        self.assertTrue(worker.submit(row, arrays, scene=scene, association=None,
                        image_metadata=dict(rgb_stamp_ns=association['image_input']['rgb_stamp_ns'])))
        self.assertTrue(published.wait(3.))
        self.assertFalse(worker.warmup_attempted)
        self.assertIsNone(worker.poll())

    def test_raw_follow_uses_no_detector_and_preserves_3d_track_identity(self):
        def unavailable_detector():self.fail('T2 raw mode must not load YOLO')
        worker=FollowDecisionWorker(follow_search,backend='dspark',jpeg_quality=80,raw_rgb=True,
            image_preparer_factory=unavailable_detector,buffer=DecisionBuffer(max_frames=16,slot_bytes=32768),
            inference=lambda request:request.infer(client_factory=follow_client('P0')))
        try:
            self.begin(worker)
            for i in range(12):
                row,arrays,association,scene=observation(round(10+i/10,1))
                worker.submit(row,arrays,scene=scene,association=None,
                    image_metadata=dict(rgb_stamp_ns=association['image_input']['rgb_stamp_ns'],rgb_frame='camera'))
            outcome=self.wait_result(worker)
            self.assertEqual(outcome['result']['status'],'complete',outcome)
            self.assertEqual(outcome['result']['selection'],'P0')
            self.assertEqual(outcome['window']['image_mode'],'raw_rgb_with_separate_bev')
            self.assertEqual(len(outcome['window']['images']),6)
            self.assertTrue(all(s['association_sha256'] is None for s in outcome['window']['sources']))
            self.assertEqual(outcome['prepared']['choices']['P0']['kind'],'person')
        finally:worker.close()

    def test_raw_mode_previews_only_when_agent_requests_selection(self):
        requested=[False];published=[]
        worker=FollowDecisionWorker(follow_search,raw_rgb=True,preview_requested=lambda:requested[0],
            buffer=DecisionBuffer(max_frames=16,slot_bytes=32768),publish_agent_frame=lambda *args:published.append(args))
        try:
            self.feed(worker)
            self.assertFalse(published)
            self.assertFalse(worker.buffer.frames)
            requested[0]=True
            row,arrays,association,scene=observation(11.2)
            self.assertTrue(worker.submit(row,arrays,scene=scene,image_metadata=None,association=association))
            deadline=time.monotonic()+3
            while not published and time.monotonic()<deadline:time.sleep(.01)
            self.assertTrue(published)
            row,arrays,association,scene=observation(11.3)
            self.assertFalse(worker.submit(row,arrays,scene=scene,image_metadata=None,association=association))
            self.assertFalse(worker.buffer.frames)
            self.assertFalse(worker.buffer.pool.leases)
            self.assertEqual(worker.buffer.association_history[-1]['stamp_ns'], 11_300_000_000)
        finally:worker.close()

    def test_outer_agent_receives_same_t2_candidate_and_returns_to_ordinary_rgb_after_stop(self):
        from decision.agent.adapters.runtime import FollowAgentFrame
        from decision.vlm.t2.online import selected_reference
        from runtime.command import AgentState
        state=AgentState()
        state.control=dict(clock_domain='synthetic',stamp_s=11.2)
        state.publish_observation({'source':'ordinary'},b'ordinary')
        state.reserve_follow_observations(self.handle)
        state.publish_follow(dict(status='starting',handle=self.handle))
        frames=[]
        def publish(handle,scene,pixels,association,camera_info,**options):
            frame=FollowAgentFrame(scene,pixels,association,None,camera_info,**options)
            frames.append(frame)
            state.offer_follow_frame(frame,handle)
        worker=FollowDecisionWorker(follow_search,buffer=DecisionBuffer(max_frames=16,slot_bytes=32768),
                                    inference=lambda req:req.infer(client_factory=follow_client('P0')),publish_agent_frame=publish)
        try:
            self.begin(worker)
            for i in range(12):
                row,pixels,assoc,scene=observation(round(10+i/10,1))
                assoc['image_input']['camera_frame']='camera'
                assoc.update(detector_identity='test',detections=[dict(box=[20.,5.,35.,40.],score=.9,class_id=0)])
                assoc['result']['tracks']['a/g7']['detection_index']=0
                worker.submit(row,pixels,association=assoc,scene=scene,image_metadata=None)
            outcome=self.wait_result(worker)
            self.assertEqual(outcome['result']['choice']['kind'],'person')
            self.assertFalse(frames)
            self.assertEqual(state.snapshot()['observation'],{'source':'ordinary'})
            handle=self.handle
            ref=selected_reference(outcome['prepared'],outcome['result'],outcome['window'],
                                   task_id=handle['task_id'],revision=handle['plan_revision'],goal_id=handle['goal_id'])
            confirmation=dict(call_id=handle['call_id'],target_identity=ref['track']['identity'],
                              target_generation=ref['track']['lifecycle_generation'],
                              **{key:ref[key] for key in ('scene_binding','rgb_stamp_ns',
                                                        'rgb_pixel_sha256','t2_request_binding')})
            state.publish_follow(dict(status='running',handle=handle,vlm_confirmation=confirmation))
            worker.publish_confirmed_vlm(outcome,confirmation)
            self.assertIsNone(frames[-1].encoded)
            current=state.snapshot(with_image=True)['observation']
            self.assertEqual(current['follow_candidates']['candidates'][0]['track']['identity'],['tracker_session',7,'a'])
            self.assertEqual(current['follow_candidates']['rgb_stamp_ns'],current['rgb']['stamp_ns'])
            self.assertEqual(current['rgb']['source']['vlm'],confirmation)
            state.publish_follow(dict(status='stopped',handle=self.handle))
            state.offer_follow_frame(frames[-1],self.handle)
            self.assertEqual(state.snapshot()['observation'],{'source':'ordinary'})
        finally:worker.close()

    def test_cancelled_result_is_discarded_and_cannot_adopt_reference(self):
        gate=threading.Event();worker=self.worker(follow_client('P0',gate=gate))
        try:
            self.begin(worker);self.feed(worker)
            deadline=time.monotonic()+3
            while not worker.snapshot()['inflight'] and time.monotonic()<deadline:time.sleep(.01)
            worker.stop();gate.set()
            deadline=time.monotonic()+3
            while worker.snapshot()['inflight'] and time.monotonic()<deadline:time.sleep(.01)
            self.assertIsNone(worker.poll())
            self.assertFalse(worker.snapshot()['active'])
        finally:gate.set();worker.close()

    def test_submit_after_poll_resumes_inference_after_bad_observation(self):
        calls=[]
        def flaky(scene,context):
            calls.append(scene.record['as_of'])
            if len(calls)==1:raise ValueError('one invalid input')
            return follow_search(scene,context)
        worker=FollowDecisionWorker(flaky,buffer=DecisionBuffer(max_frames=16,slot_bytes=32768),
                                    inference=lambda request:request.infer(client_factory=follow_client('P0')))
        try:
            self.begin(worker);self.feed(worker)
            result=self.wait_result(worker)
            self.assertTrue(result['transient'])
            self.assertIsNone(worker.snapshot()['error'])
            self.assertEqual(len(calls),1)
            row,arrays,association,scene=observation(11.2)
            self.assertTrue(worker.submit(row,arrays,scene=scene,image_metadata=None,association=association))
            self.assertEqual(self.wait_result(worker)['result']['choice']['kind'],'person')
            self.assertEqual(len(calls),2)
            self.assertEqual(calls[-1],scene.record['as_of'])
        finally:worker.close()


def msg(stamp, **values):
    header=SimpleNamespace(stamp=SimpleNamespace(to_nsec=lambda:stamp),frame_id='camera')
    return SimpleNamespace(header=header,width=2,height=1,**values)


class FollowCameraTests(unittest.TestCase):
    def test_timeout_discards_old_session_and_next_scan_gets_its_own_rgb(self):
        resume = threading.Event()
        def pair(stamp):
            if stamp == 1:
                return None
            if stamp == 2:
                resume.wait(2.)
            return (msg(stamp, encoding='rgb8', step=6, data=bytes([stamp])*6),
                    msg(stamp, K=[1.]*9, D=[], distortion_model='plumb_bob'))

        source, peer = socket.socketpair()
        server = CameraPairServer(peer, SimpleNamespace(pair=pair), 4096)
        client = CameraPairClient(source)
        try:
            self.assertIsNone(client.lookup(1))
            self.assertIsNone(client.error)
            client.wire.socket.settimeout(.05)
            self.assertIsNone(client.lookup(2))
            self.assertEqual(client.error, 'TimeoutError')
            resume.set()
            pixels, meta = client.lookup(3)
            self.assertEqual(meta['rgb_stamp_ns'], 3)
            self.assertTrue((pixels == 3).all())
            self.assertIsNone(client.error)
            self.assertEqual(client.failures, 1)
        finally:
            resume.set()
            client.close()
            server.close()
        self.assertFalse(server.pool.leases)

    def test_sensor_receipt_budget_and_causal_image_and_intrinsics(self):
        history=FollowCameraHistory('/scan',live=False)
        t=1_000_000_000
        history.observe('/scan',msg(t),t)
        old=msg(t-60_000_000)
        chosen=msg(t-25_000_000)
        info=msg(t-30_000_000)
        history.observe('/camera/color/camera_info',info,t)
        history.observe('/camera/color/image_raw',old,t)
        history.observe('/camera/color/image_raw',chosen,t+30_000_000)
        history.observe('/camera/color/image_raw',msg(t+1),t+30_000_000)
        history.observe('/camera/color/camera_info',msg(t-1),t+30_000_000)
        history.observe('/camera/color/image_raw',msg(t),t+30_000_001)
        self.assertEqual(history.pair(t),(chosen,info))
        history.images.clear()
        self.assertIsNone(history.pair(t))

    def test_start_stamped_scan_keeps_arrival_deadline_in_live_mode(self):
        history=FollowCameraHistory('/scan',live=True)
        start, end, received = 2_000_000_000, 2_100_000_000, 9_000_000_000
        history.observe('/scan',msg(start),received)
        history.set_scan_end(start,end)
        image=msg(end-50_000_000)
        info=msg(end-50_000_000)
        def deliver(timeout):
            self.assertAlmostEqual(timeout,.01)
            history.observe('/camera/color/image_raw',image,received+25_000_000)
            history.observe('/camera/color/camera_info',info,received+30_000_000)
        with patch('runtime.follow_camera.time.monotonic_ns',return_value=received+20_000_000), \
                patch.object(history.changed,'wait',side_effect=deliver) as wait:
            self.assertEqual(history.pair(end),(image,info))
            wait.assert_called_once()
            self.assertIsNone(history.pair(start))
        history.images.clear()
        with patch('runtime.follow_camera.time.monotonic_ns',return_value=received+30_000_000), \
                patch.object(history.changed,'wait') as wait:
            self.assertIsNone(history.pair(end))
            wait.assert_not_called()

    def test_missing_single_frame_rgb_cannot_replace_attested_pixels_or_leak_a_lease(self):
        row, arrays, _, scene = observation(10.)
        del arrays['rgb']
        scene.record['rgb'] = dict(status='valid')
        buffer = DecisionBuffer(max_frames=16, slot_bytes=32768,
                                camera_lookup=lambda _: self.fail('cannot replace bound pixels'))
        self.addCleanup(buffer.close)
        self.assertTrue(buffer.push(row, arrays, None, scene=scene, latest_only=True))
        with self.assertRaisesRegex(ValueError, 'camera observation unavailable'):
            with buffer.consume(buffer.acquire(latest_only=True), latest_only=True):
                self.fail('missing RGB must not be consumed')
        buffer.reset()
        self.assertFalse(buffer.pool.leases)
        self.assertIsNone(buffer.active)

    def test_preview_repairs_only_latest_frame_and_preserves_fallback(self):
        calls=[]
        def lookup(ns):
            calls.append(ns)
            return None
        buffer=DecisionBuffer(max_frames=16,slot_bytes=32768,camera_lookup=lookup)
        try:
            for i in range(12):
                stamp=10+i/10
                row,arr,_,scene=observation(stamp)
                rgb_ns=round(stamp*1e9)-20_000_000
                info=dict(height=48,width=64,stamp_ns=rgb_ns,frame_id='camera')
                if i==11:info['height']=12
                buffer.push(row,arr,None,scene=scene,image_metadata=dict(
                    rgb_stamp_ns=rgb_ns,rgb_frame='camera',camera_info=info))
            lease=buffer.acquire()
            with buffer.consume(lease,latest_only=True) as read:
                entry=lease['entries'][-1]
                self.assertTrue((read(entry['buffer'])['rgb']==120).all())
            self.assertEqual(calls,[entry['stamp_ns']])
            with buffer.consume(buffer.acquire()):pass
            self.assertEqual(calls,[entry['stamp_ns']]*2)
        finally:buffer.close()

    def test_repaired_window_is_resealed_without_overwriting_scan_history(self):
        used=[]
        def lookup(ns):
            used.append(ns)
            return np.ones((48,64,3),np.uint8),dict(rgb_stamp_ns=ns-20_000_000)
        buffer=DecisionBuffer(max_frames=16,slot_bytes=32768,camera_lookup=lookup)
        try:
            for i in range(12):
                stamp=10+i/10
                row,arr,_,scene=observation(stamp)
                del arr['rgb']
                buffer.push(row,arr,None,scene=scene)
            lease=buffer.acquire()
            original=lease['entries']
            with buffer.consume(lease) as read:
                for entry in lease['entries']:
                    self.assertEqual(entry['image_metadata']['rgb_stamp_ns'],entry['stamp_ns']-20_000_000)
                    self.assertTrue(read(entry['buffer'])['rgb'].all())
            self.assertEqual(used,[e['stamp_ns'] for e in original])
            self.assertTrue(all('rgb' not in dict(e['buffer'].arrays) for e in buffer.frames))
        finally:buffer.close()
