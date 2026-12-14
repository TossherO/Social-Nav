"""RGB recording, window preparation and delivery to the decision worker."""

import copy
import json
import tempfile
import threading
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


from decision.vlm.image_inputs import ImagePreparer
from decision.vlm.observations import frame, freeze_window
from decision.vlm.t1.online import DecisionRequest
from navigation.planning.inputs import load_config as planning_config
from navigation.tasks import TaskPolicy
from perception.detection_tracking.inference.config import load_config
from runtime.decision import DecisionBuffer, DecisionRecorder

from tests.fixtures.decision import observation, two_person_window
from tests.fixtures.detection import TRANSFORM
from tests.fixtures.navigation import square_vehicle_geometry


def raw_observation(stamp):
    row,arrays,association,scene=observation(stamp)
    ns=association['image_input']['rgb_stamp_ns']
    image=dict(rgb_stamp_ns=ns,rgb_frame='camera',camera_info=dict(
        K=[32.,0.,32.,0.,32.,24.,0.,0.,1.],D=[0.]*5,width=64,height=48,
        distortion_model='plumb_bob',frame_id='camera',stamp_ns=ns))
    return row,arrays,image,scene


def cpu_preparer():
    result=ImagePreparer.__new__(ImagePreparer)
    result.policy=load_config(local_path='/tmp/nonexistent-social-nav-config')['image_association']
    result.transform=TRANSFORM;result.stream=None;result.calls=0
    result.calibration=dict(source_frame=observation(10)[0]['detection_frame_id'],target_frame='camera',
        matrix=TRANSFORM.tolist(),sha256='synthetic-calibration')
    result.detector=SimpleNamespace(metadata=dict(backend='synthetic_cpu_test'),
        detect=lambda pixels:([dict(box=[20.,5.,35.,40.],score=.9,class_id=0)],.001))
    result.metadata=dict(detector=result.detector.metadata,calibration=result.calibration)
    return result


class VLMImageBranchTests(unittest.TestCase):
    def test_camera_info_must_match_the_source_rgb_for_track_association(self):
        row,arrays,image,_=raw_observation(10.)
        preparer=cpu_preparer()
        for change in ({}, {'stamp_ns':image['rgb_stamp_ns']+1}, {'frame_id':'other'}, {'width':1}):
            with self.subTest(change=change), patch('torch.cuda.stream',return_value=nullcontext()):
                metadata=dict(image,camera_info=dict(image['camera_info'],**change))
                entry=dict(association=None,buffer='frame',people=row,image_metadata=metadata)
                prepared,=preparer.prepare([entry],[],lambda _:arrays)
                association=prepared['association']
                self.assertTrue(association['detections'])
                self.assertEqual(association['image_input']['rgb_stamp_ns'],image['rgb_stamp_ns'])
                self.assertEqual(association['result']['status'],'no_camera' if change else 'complete')
                if change:
                    self.assertIsNone(association['image_input']['camera_info_stamp_ns'])
                    self.assertEqual(association['result']['matches'],0)

    def test_raw_rgb_window_keeps_source_time_without_requiring_early_yolo(self):
        buffer=DecisionBuffer(max_frames=16,slot_bytes=32768)
        try:
            for i in range(12):
                row,arrays,image,scene=raw_observation(10+i/10)
                buffer.push(row,arrays,None,image_metadata=image,scene=scene)
            lease=buffer.acquire();self.assertIsNotNone(lease)
            self.assertTrue(all(e['association'] is None for e in lease['entries']))
            with buffer.consume(lease) as read:
                arrays['rgb'][:]=0
                self.assertEqual(int(read(lease['entries'][-1]['buffer'])['rgb'][0,0,0]),120)
        finally:buffer.close()

    def test_future_raw_rgb_does_not_become_a_window(self):
        buffer=DecisionBuffer(max_frames=16,slot_bytes=32768)
        try:
            for i in range(12):
                row,arrays,image,scene=raw_observation(10+i/10)
                if i==11:image['rgb_stamp_ns']=round((row['stamp_s']+.01)*1e9)
                buffer.push(row,arrays,None,image_metadata=image,scene=scene)
            self.assertIsNone(buffer.acquire())
        finally:buffer.close()

    def test_slow_image_work_does_not_block_new_scan_submission_and_freezes_provenance(self):
        entered=threading.Event();release=threading.Event();finished=threading.Event();preparer=cpu_preparer()
        original=preparer.prepare
        def delayed(*args):
            entered.set()
            if not release.wait(3):raise RuntimeError('Test image worker was not released')
            return original(*args)
        preparer.prepare=delayed
        with tempfile.TemporaryDirectory() as tmp,patch('torch.cuda.stream',side_effect=lambda _:nullcontext()):
            recorder=DecisionRecorder(Path(tmp)/'inputs',image_preparer_factory=lambda:preparer)
            try:
                for i in range(12):
                    row,arrays,image,scene=raw_observation(10+i/10)
                    recorder.submit(row,arrays,image_metadata=image,scene=scene)
                self.assertTrue(entered.wait(2))
                row,arrays,image,scene=raw_observation(11.2);before=copy.deepcopy(row)
                def producer():
                    try:recorder.submit(row,arrays,image_metadata=image,scene=scene)
                    finally:finished.set()
                thread=threading.Thread(target=producer);thread.start()
                self.assertTrue(finished.wait(1),'Producer waited for YOLO')
                self.assertFalse(release.is_set());self.assertEqual(row,before)
                release.set();thread.join(1)
            finally:
                release.set();report=recorder.close()
            self.assertTrue(report['complete'],report)
            self.assertEqual(report['written'],1);self.assertEqual(report['image_detector_calls'],3)
            record=json.loads(next((Path(tmp)/'inputs').glob('*/input.json')).read_text())
            self.assertEqual(record['image_preparation']['calibration']['sha256'],'synthetic-calibration')
            self.assertTrue(all(s['association_record']['image_input']['raw_rgb_sha256'] for s in record['sources']))
            self.assertEqual(record['pid_to_track'],{'0':['tracker_session',7,'a']})

    def test_failed_optional_image_backend_does_not_fail_later_scan_submission(self):
        def fail():raise ValueError('synthetic unavailable image model')
        with tempfile.TemporaryDirectory() as tmp:
            recorder=DecisionRecorder(Path(tmp)/'inputs',image_preparer_factory=fail)
            for i in range(12):
                row,arrays,image,scene=raw_observation(10+i/10)
                recorder.submit(row,arrays,image_metadata=image,scene=scene)
            recorder.worker.join(timeout=2)
            row,arrays,image,scene=raw_observation(11.2)
            self.assertFalse(recorder.submit(row,arrays,image_metadata=image,scene=scene))
            report=recorder.close()
            self.assertFalse(report['complete']);self.assertIn('unavailable image model',report['error'])
            self.assertFalse(recorder.buffer.pool.leases)


class DecisionRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.geometry=square_vehicle_geometry()
        self.planning=planning_config()

    def fill(self,buffer):
        for i in range(12):
            row,arrays,rgb,scene=observation(10+i/10)
            buffer.push(row,arrays,rgb,scene=scene)
        return row,arrays,rgb,scene

    def test_window_lease_survives_input_reuse_and_localization_reset(self):
        buffer=DecisionBuffer(max_frames=12,slot_bytes=32768)
        try:
            row,arrays,rgb,scene=self.fill(buffer);lease=buffer.acquire()
            self.assertIsNotNone(lease);self.assertIsNone(buffer.acquire())
            arrays['rgb'][:]=0
            for i in range(12):
                r,a,b,s=observation(12+i/10,generation=1);buffer.push(r,a,b,scene=s)
            with buffer.consume(lease) as read:
                value=read(lease['entries'][-1]['buffer'])
                self.assertEqual(int(value['rgb'][0,0,0]),120)
                self.assertFalse(value['rgb'].flags.writeable)
                del value
            fresh=buffer.acquire()
            self.assertIsNotNone(fresh)
            with buffer.consume(fresh):pass
        finally:buffer.close()

    def test_pose_only_scan_restores_causal_rgb_compensation(self):
        from perception.detection_tracking.inference.rgb_association import causal_geometry,people_in_lidar
        buffer=DecisionBuffer(max_frames=16,slot_bytes=32768)
        try:
            for i in range(13):
                row,arrays,association,scene=observation(round(10+i*.1,1))
                published=buffer.push(row,arrays,association,scene=scene if i%2==0 else None,
                                      keep_association_history=True)
                self.assertEqual(published,i%2==0)
            lease=buffer.acquire()
            with buffer.consume(lease):
                self.assertEqual(len(lease['history']),7)
                self.assertEqual(len(lease['association_history']),13)
                rgb_stamp=11.13
                current=people_in_lidar(row)
                sparse=causal_geometry(current,row,[r['result'] for r in lease['history']],rgb_stamp,.05)
                dense=causal_geometry(current,row,[r['result'] for r in lease['association_history']],rgb_stamp,.05)
                self.assertNotIn('compensation',sparse[0])
                self.assertEqual(dense[0]['compensation'],'causal_track_prediction')
                self.assertEqual(dense[0]['geometry_stamp_s'],11.1)
            restarted,*_=observation(12.,generation=1)
            self.assertFalse(buffer.push(restarted,{},None,keep_association_history=True))
            self.assertIsNone(buffer.acquire())
            self.assertEqual(len(buffer.association_history),1)
        finally:buffer.close()

    def test_real_renderer_and_pid_map_freeze_without_annotation_or_model(self):
        buffer=DecisionBuffer(max_frames=16,slot_bytes=32768)
        try:
            _,_,_,scene=self.fill(buffer);lease=buffer.acquire()
            with tempfile.TemporaryDirectory() as temporary,buffer.consume(lease) as read:
                result=freeze_window(lease['entries'],lease['history'],read,Path(temporary)/'input',extent=[-4,4,-4,4],view_binding={})
                self.assertEqual(result['fields']['dt'],[-1.,-.5,0.])
                self.assertEqual(result['pid_to_track'],{'0':['tracker_session',7,'a']})
                self.assertEqual(len(result['images']),3)
                policy=TaskPolicy('follow','follow',self.planning,self.geometry);gate=DecisionRequest(policy)
            with self.assertRaisesRegex(ValueError,'structured T2'):
                    gate.begin(scene,window=result,now=11.1)
        finally:buffer.close()

    def test_missing_history_and_future_rgb_are_not_substituted(self):
        buffer=DecisionBuffer(max_frames=16,slot_bytes=32768)
        try:
            row,arrays,rgb,scene=observation(10)
            buffer.push(row,arrays,rgb,scene=scene);self.assertIsNone(buffer.acquire())
            self.fill(buffer);lease=buffer.acquire()
            with buffer.consume(lease) as read:
                entry=copy.deepcopy(lease['entries'][-1])
                entry['association']['image_input']['rgb_stamp_ns']+=100_000_000
                with self.assertRaises(ValueError):frame(entry,read(entry['buffer']))
        finally:buffer.close()

    def test_rgb_and_pose_loss_do_not_reuse_the_previous_window(self):
        buffer=DecisionBuffer(max_frames=16,slot_bytes=32768)
        try:
            self.fill(buffer)
            row,arrays,rgb,scene=observation(11.2)
            rgb['image_input']['rgb_stamp_ns']-=1_000_000_000
            buffer.push(row,arrays,rgb,scene=scene)
            self.assertIsNone(buffer.acquire())
            row,arrays,rgb,_=observation(11.3);row['pose_health']='invalid'
            self.assertFalse(buffer.push(row,arrays,rgb))
            self.assertIsNone(buffer.acquire())
        finally:buffer.close()

    def test_response_deadline_and_cancellation_remain_strict(self):
        scene, window, _ = two_person_window()
        policy = TaskPolicy('groups', 'social', self.planning, self.geometry)
        gate = DecisionRequest(policy, deadline_s=1.)
        envelope = gate.begin(scene, window=window, now=11.1)
        raw = '{"walking":[[0,1]]}'
        with self.assertRaisesRegex(ValueError, 'deadline'):
            gate.accept(envelope, raw, scene=scene, now=12.2)
        self.assertEqual(gate.last_response['raw_response'], raw)
        self.assertIsNone(policy.groups)
        envelope = gate.begin(scene, window=window, now=11.1)
        gate.cancel()
        with self.assertRaisesRegex(ValueError, 'cancelled'):
            gate.accept(envelope, raw, scene=scene, now=11.1)
