"""Continuous T2 worker drives a bound follow owner through the control loop."""
import copy
import threading
import time
import unittest
from types import SimpleNamespace

import numpy as np

from navigation.planning.footprint import VehicleGeometry
from navigation.planning.inputs import load_config
from runtime.control import ControlLoop
from runtime.decision import DecisionBuffer
from runtime.follow import FollowRunner
from runtime.follow_decision import FollowDecisionWorker
from decision.vlm.t2.online import observation_options
from tests.decision_fixtures import follow_client, observation


class ControlT2Tests(unittest.TestCase):
    def setUp(self):
        self.events=[];self.follow_states=[];self.goals=[];self.pauses=[]
        self.geometry=VehicleGeometry([[-.2,-.2],[.2,-.2],[.2,.2],[-.2,.2]],np.eye(4),source='synthetic')
        self.handle=dict(task_id='mission',plan_revision=1,goal_id='g',goal_revision=1,call_id='call')
        self.choice='P0'
        def infer(request):
            return request.infer(client_factory=follow_client(self.choice))
        self.worker=FollowDecisionWorker(observation_options,inference=infer,buffer=DecisionBuffer(max_frames=16,slot_bytes=32768))
        from tests.test_follow_recovery import candidate_observation
        from decision.vlm.t2.target import reference
        obs=candidate_observation(10.)
        ref,_,crop=reference(obs,0,'red jacket',task_id='mission',revision=1,goal_id='g')
        self.worker.begin(self.handle,'red jacket',reference=ref,crop=crop)
        control=object.__new__(ControlLoop);self.control=control
        from runtime.metrics import Metrics
        control.metrics=Metrics()
        control.lock=threading.Lock();control.follow=FollowRunner(load_config(),self.geometry)
        control.follow.handle=copy.deepcopy(self.handle)
        control.follow_pending=dict(handle=self.handle,intent=dict(target_description='red jacket'))
        control.follow_visual_pending=[];control.follow_visual_review=None
        control.follow_decision=self.worker;control.follow_search_anchor=control.follow_search_choice=None
        control.request=None;control.cancelled_request=None;control.asset=None;control.clock_domain='synthetic'
        control.record=lambda name,event:self.events.append((name,event))
        control.reference=SimpleNamespace(planning=load_config(),invalidate=lambda *_:None,cancel=lambda *_:None)
        control.controller=SimpleNamespace(controller=SimpleNamespace(geometry=self.geometry,clear=lambda:None))
        def follow_goal(handle,request):
            self.goals.append(copy.deepcopy(request));return True
        def pause(handle):
            self.pauses.append(copy.deepcopy(handle))
            return dict(task_id='follow:call',goal_revision=self.goals[-1]['goal_revision'] if self.goals else 0)
        control.commands=SimpleNamespace(follow_goal=follow_goal,pause_follow=pause,follow_owner_valid=lambda _:True,
            follow_failed=lambda *_args,**_kw:dict(target=dict(task_id='follow:call',goal_revision=0),retained=False),
            agent_state=SimpleNamespace(publish_follow=lambda value:self.follow_states.append(copy.deepcopy(value))))

    def tearDown(self):
        self.worker.close()

    def feed(self,start,end):
        for i in range(start,end):
            stamp=round(10+i/10,1)
            row,arrays,association,scene=observation(stamp)
            self.control.follow.observe(scene);self.control.scene=scene
            self.worker.submit(row,arrays,scene=scene,image_metadata=None,association=association,
                               context=self.control.follow_context())
            if i>=10:self.control._update_follow(stamp)
            time.sleep(.001)

    def drain(self, stamp):
        deadline=time.monotonic()+6
        while self.worker.snapshot()['inflight'] and time.monotonic()<deadline:time.sleep(.01)
        self.control._update_follow(stamp)

    def test_visual_wait_does_not_interrupt_continuous_tracking(self):
        self.feed(0,12);self.drain(11.1)
        self.assertEqual(self.follow_states[-1]['status'],'running')
        self.assertEqual(self.follow_states[-1]['target_identity'],['tracker_session',7,'a'])
        self.assertEqual(self.control.request['request_id'],'call')
        self.assertFalse(self.goals)

        self.assertTrue(self.worker.snapshot()['reference_fixed'])
        first_revision=self.control.request['goal_revision']
        self.choice='A'
        self.feed(12,34);self.drain(13.3)
        self.assertEqual(self.follow_states[-1]['status'],'running')
        self.assertFalse(self.pauses)
        self.assertEqual(self.control.request['goal_revision'],first_revision)
        self.assertEqual(self.control.request['request_id'],'call')

    def test_raw_rgb_selection_can_start_bound_3d_track(self):
        self.worker.raw_rgb=True
        for i in range(12):
            stamp=round(10+i/10,1)
            row,arrays,association,scene=observation(stamp)
            self.control.follow.observe(scene);self.control.scene=scene
            self.worker.submit(row,arrays,scene=scene,association=None,
                image_metadata=dict(rgb_stamp_ns=association['image_input']['rgb_stamp_ns'],rgb_frame='camera'),
                context=self.control.follow_context())
            if i>=10:self.control._update_follow(stamp)
        self.drain(11.1)
        self.assertEqual(self.follow_states[-1]['status'],'running')
        self.assertEqual(self.follow_states[-1]['target_identity'],['tracker_session',7,'a'])


    def test_waiting_owner_loss_stops_worker(self):
        self.control.commands.follow_owner_valid=lambda _:False
        self.control._update_follow(10.)
        self.assertEqual(self.follow_states[-1]['status'],'failed')
        self.assertEqual(self.follow_states[-1]['reason'],'follow_owner_arming_or_agent_heartbeat_lost')
        self.assertFalse(self.worker.snapshot()['active'])


if __name__=='__main__':unittest.main()
