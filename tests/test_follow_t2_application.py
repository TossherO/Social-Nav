"""T2 choices are applied to the original task and continuous 3D evidence."""
import copy
import json
import unittest

import numpy as np

from decision.vlm.t2.online import prepare
from decision.vlm.observations import render_window
from navigation.planning.footprint import VehicleGeometry
from navigation.planning.inputs import load_config
from perception.environment.context import fingerprint
from runtime.decision import DecisionBuffer
from runtime.follow import FollowRunner
from tests.decision_fixtures import observation, two_person_window


def request(window, images, handle):
    search=dict(clock_domain=window['clock_domain'],source_stamp_s=window['stamp_s'],
                candidates=[dict(id=0,kind='wait',pose=None)])
    search['binding']=fingerprint(search)
    return prepare(window,images,'red jacket',search,task=handle)


def response(prepared,letter):
    kind=prepared['choices'][letter]['kind']
    value=dict(target=letter if kind=='person' else None,observation=letter if kind=='observation' else None)
    return dict(status='complete',request_binding=prepared['binding'],raw_content=json.dumps(value),selection=letter,
                choice=copy.deepcopy(prepared['choices'][letter]))


class FollowT2ApplicationTests(unittest.TestCase):
    def setUp(self):
        geometry=VehicleGeometry([[-.2,-.2],[.2,-.2],[.2,.2],[-.2,.2]],np.eye(4),source='synthetic')
        self.runner=FollowRunner(load_config(),geometry)
        self.handle=dict(task_id='mission',goal_id='g',plan_revision=1,goal_revision=1,call_id='call')
        self.scene,self.window,self.images=two_person_window(include_predicted=True,second_y=3.5)
        self.runner.observe(self.scene)
        self.prepared=request(self.window,self.images,self.handle)

    def test_selection_starts_with_original_observation_and_rejects_late_result(self):
        outcome=self.runner.apply_t2(self.handle,self.prepared,response(self.prepared,'P0'),self.window,self.scene,now=11.1)
        self.assertEqual(outcome['operation'],'plan')
        self.assertEqual(outcome['target_identity'],['tracker_session',7,'a'])
        self.assertEqual(self.runner.policy.last_visual,11.08)
        self.runner.clear();self.runner.observe(self.scene)
        with self.assertRaisesRegex(ValueError,'expired'):
            self.runner.apply_t2(self.handle,self.prepared,response(self.prepared,'P0'),self.window,self.scene,now=15.2)
        self.assertIsNone(self.runner.policy)

    def test_sensor_nanoseconds_at_rgb_window_boundaries(self):
        from decision.agent.adapters.runtime import follow_observation
        base_ns=1_760_000_000_100_000_001
        for age_ns,accepted in ((0,True),(-1,False),(150_000_000,True),(150_000_001,False)):
            with self.subTest(age_ns=age_ns):
                buffer=DecisionBuffer(max_frames=8,slot_bytes=32768)
                try:
                    for offset_ns in (0,500_000_000,1_000_000_000):
                        scan_ns=base_ns+offset_ns
                        sec,nsec=divmod(scan_ns,1_000_000_000)
                        row,arrays,association,scene=observation(sec+nsec/1e9,stamp_ns=scan_ns)
                        rgb_ns=scan_ns-age_ns
                        association['image_input']['rgb_stamp_ns']=rgb_ns
                        buffer.push(row,arrays,association,scene=scene)
                    lease=buffer.acquire()
                    self.assertEqual(lease is not None,accepted)
                    if not accepted:continue
                    with buffer.consume(lease) as read:
                        record,images=render_window(lease['entries'],lease['history'],read,extent=[-4,4,-4,4],view_binding={})
                    self.assertEqual(record['sources'][-1]['stamp_ns'],scan_ns)
                    self.assertEqual(record['sources'][-1]['rgb_input']['rgb_stamp_ns'],rgb_ns)
                    agent_obs=follow_observation(scene,arrays['rgb'],None,self.runner.geometry,None,
                        image_metadata=dict(rgb_stamp_ns=rgb_ns,rgb_frame='camera'))
                    self.assertEqual(agent_obs.record['rgb']['age_s'],age_ns/1e9)
                    self.runner.clear()
                    self.runner.observe(scene)
                    prepared=request(record,images,self.handle)
                    action=self.runner.apply_t2(self.handle,prepared,response(prepared,'P0'),record,scene,now=row['stamp_s'])
                    self.assertEqual(action['operation'],'plan')
                finally:buffer.close()

    def test_visual_conflict_keeps_continuous_3d_observation(self):
        self.runner.apply_t2(self.handle,self.prepared,response(self.prepared,'P0'),self.window,self.scene,now=11.1)
        covered,source,images=two_person_window(10.1,include_predicted=True,second_y=3.5);self.runner.observe(covered)
        latest,_,_=two_person_window(10.2,include_predicted=True,second_y=3.5);self.runner.observe(latest)
        pending=request(source,images,self.handle)
        wait=next(k for k,v in pending['choices'].items() if v['kind']=='observation')
        result=self.runner.apply_t2(self.handle,pending,response(pending,wait),source,latest,now=11.3)
        self.assertEqual(result['phase'],'tracking_3d')
        self.assertEqual(self.runner.policy.last_visual,11.08)
        self.assertEqual(self.runner.update_reid(latest,now=11.3)['phase'],'tracking_3d')

    def test_replacement_requires_original_loss_and_two_matching_visual_results(self):
        self.runner.apply_t2(self.handle,self.prepared,response(self.prepared,'P0'),self.window,self.scene,now=11.1)
        current,source,images=two_person_window(10.1,include_predicted=True,second_y=3.5);self.runner.observe(current)
        pending=request(source,images,self.handle)
        person=next(k for k,v in pending['choices'].items() if v.get('identity')==['tracker_session',7,'b'])
        outcome=self.runner.apply_t2(self.handle,pending,response(pending,person),source,current,now=11.2)
        self.assertEqual(outcome['target_identity'],['tracker_session',7,'a'])
        for start, now, expected in ((10.2,11.3,'a'),(10.3,11.4,'b')):
            current,source,images=two_person_window(start,include_predicted=True,predict_last=True,second_y=3.5)
            self.runner.observe(current)
            pending=request(source,images,self.handle)
            person=next(k for k,v in pending['choices'].items() if v.get('identity')==['tracker_session',7,'b'])
            outcome=self.runner.apply_t2(self.handle,pending,response(pending,person),source,current,now=now)
            self.assertEqual(outcome['target_identity'],['tracker_session',7,expected])

    def test_pedestrian_occlusion_waits_for_visual_confirmation(self):
        self.runner.apply_t2(self.handle,self.prepared,response(self.prepared,'P0'),self.window,self.scene,now=11.1)
        old,source,images=two_person_window(10.1,include_predicted=True,predict_last=True,second_y=3.5);self.runner.observe(old)
        latest,_,_=two_person_window(10.2,include_predicted=True,second_y=3.5);self.runner.observe(latest)
        pending=request(source,images,self.handle)
        wait=next(k for k,v in pending['choices'].items() if v['kind']=='observation')
        result=self.runner.apply_t2(self.handle,pending,response(pending,wait),source,latest,now=11.3)
        self.assertEqual(result['operation'],'wait')
        self.assertEqual(self.runner.policy.last_visual,11.08)
        self.assertEqual(self.runner.policy.target,('tracker_session',7,'a'))

    def test_task_change_and_mutated_choice_do_not_replace_active_target(self):
        self.runner.apply_t2(self.handle,self.prepared,response(self.prepared,'P0'),self.window,self.scene,now=11.1)
        wrong=dict(self.handle,call_id='other')
        with self.assertRaises(ValueError):
            self.runner.apply_t2(wrong,self.prepared,response(self.prepared,'P1'),self.window,self.scene,now=11.1)
        changed=response(self.prepared,'P1');changed['choice']['identity']=['fake']
        with self.assertRaises(ValueError):
            self.runner.apply_t2(self.handle,self.prepared,changed,self.window,self.scene,now=11.1)
        self.assertEqual(self.runner.policy.target,('tracker_session',7,'a'))


if __name__=='__main__':unittest.main()
