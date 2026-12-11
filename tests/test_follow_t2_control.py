"""Continuous T2 worker drives a bound follow owner through the control loop."""
import copy
import threading
import time
import unittest
from types import SimpleNamespace

import numpy as np

from decision.agent.adapters.runtime import FollowAgentFrame, follow_observation
from decision.agent.core.session import AgentSession
from navigation.planning.footprint import VehicleGeometry
from navigation.planning.inputs import load_config
from runtime.command import AgentState
from runtime.control import ControlLoop
from runtime.decision import DecisionBuffer
from runtime.follow import FollowRunner
from runtime.follow_decision import FollowDecisionWorker
from decision.vlm.t2.online import observation_options
from tests.decision_fixtures import follow_client, observation
from tests.test_local_follow_runtime import frame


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
        self.assertIsNone(self.follow_states[-1]['vlm_confirmation']['rgb_pixel_sha256'])

    def test_vlm_completion_evidence_matches_only_the_accepted_associated_frame(self):
        state=AgentState()
        state.reserve_follow_observations(self.handle)
        state.publish_follow(dict(status='starting',handle=self.handle))
        self.control.commands.agent_state=state
        def publish(_handle,scene,pixels,association,camera_info,**options):
            state.offer_follow_frame(FollowAgentFrame(scene,pixels,association,self.geometry,camera_info,**options),_handle)
        self.worker.publish_agent_frame=publish
        def submit(stamp):
            people,arrays,association,scene=frame(stamp)
            self.control.follow.observe(scene)
            self.control.scene=scene
            state.publish_control(dict(stamp_s=stamp,clock_domain='synthetic'))
            return self.worker.submit(people,arrays,scene=scene,image_metadata=None,association=association)
        for i in range(11):
            submit(round(10+i/10,1))
        self.drain(11.)
        snapshot=state.snapshot(with_image=True)
        status=snapshot['follow']
        self.assertEqual(status['status'],'running')
        matched=SimpleNamespace(record=snapshot['observation'])
        earlier=SimpleNamespace(observation=matched)
        self.assertIsNotNone(AgentSession._observed_follow_target(earlier,status))
        changed=copy.deepcopy(status)
        changed['vlm_confirmation']['rgb_pixel_sha256']='different_pixels'
        self.assertIsNone(AgentSession._observed_follow_target(SimpleNamespace(observation=matched),changed))
        _,arrays,association,scene=frame(11.1)
        newer=follow_observation(scene,arrays['rgb'],association,self.geometry,None)
        self.assertIsNone(AgentSession._observed_follow_target(SimpleNamespace(observation=newer),status))

        entered,release=threading.Event(),threading.Event()
        infer=self.worker.inference
        def blocked(request):
            entered.set()
            release.wait(3.)
            return infer(request)
        self.worker.inference=blocked
        self.assertTrue(submit(11.1))
        try:
            self.assertTrue(entered.wait(3.))
            during=state.snapshot(with_image=True)
            self.assertEqual(during['observation']['scene_binding'],status['vlm_confirmation']['scene_binding'])
        finally:
            release.set()
        self.drain(11.1)
        after=state.snapshot(with_image=True)
        self.assertEqual(after['observation']['scene_binding'],newer.record['scene_binding'])
        matched=SimpleNamespace(record=after['observation'])
        latest_status=after['follow']
        self.assertIsNotNone(AgentSession._observed_follow_target(SimpleNamespace(observation=matched),latest_status))
        self.assertIsNotNone(AgentSession._observed_follow_target(earlier,latest_status))

        spoofed=SimpleNamespace(observation=SimpleNamespace(record=copy.deepcopy(after['observation'])))
        spoofed.observation.record['rgb']['source']['vlm']=status['vlm_confirmation']
        self.assertIsNone(AgentSession._observed_follow_target(spoofed,latest_status))
        switched=dict(latest_status,target_identity=['tracker_session',7,'b'])
        self.assertIsNone(AgentSession._observed_follow_target(earlier,switched))
        self.assertIsNone(AgentSession._observed_follow_target(earlier,dict(latest_status,target_generation=8)))
        restarted=dict(latest_status,handle=dict(self.handle,call_id='different_call'))
        self.assertIsNone(AgentSession._observed_follow_target(earlier,restarted))

        state.publish_follow(dict(status='stopped',handle=self.handle))
        self.assertIsNone(state.snapshot()['follow_frame'])

    def test_vlm_failure_preserves_response_and_only_submits_fresh_images(self):
        self.feed(0,11)
        self.drain(11.)
        accepted=self.follow_states[-1]['vlm_confirmation']
        successful_inference=self.worker.inference
        calls=[]
        def malformed(request):
            calls.append(request.binding)
            return dict(status='complete',raw_content='broken response',request_binding='not-this-request')
        self.worker.inference=malformed
        self.feed(11,12)
        self.drain(11.1)
        failure=self.events[-1][1]
        self.assertEqual(failure['status'],'unavailable')
        self.assertEqual(failure['reported_status'],'complete')
        self.assertEqual(failure['result_request_binding'],'not-this-request')
        self.assertEqual(failure['raw_content'],'broken response')
        self.assertEqual(failure['reason'],'t2_inference_result_binding_invalid')
        self.assertEqual(self.follow_states[-1]['vlm_confirmation'],accepted)

        people,arrays,association,scene=observation(11.2)
        association['image_input']['rgb_stamp_ns']=11_080_000_000
        self.control.follow.observe(scene)
        self.control.scene=scene
        self.assertTrue(self.worker.submit(people,arrays,scene=scene,association=association,image_metadata=None))
        self.drain(11.2)
        self.assertEqual(len(calls),1)
        self.assertIsNone(self.worker.snapshot()['error'])

        def timeout(_request):
            raise TimeoutError()
        self.worker.inference=timeout
        self.feed(13,14)
        self.drain(11.3)
        self.assertEqual(self.worker.snapshot()['last_vlm_error'],'t2_inference_TimeoutError')
        self.assertEqual(self.follow_states[-1]['vlm_confirmation'],accepted)

        self.worker.inference=successful_inference
        self.feed(14,15)
        self.drain(11.4)
        self.assertIsNone(self.worker.snapshot()['last_vlm_error'])
        self.assertGreater(self.follow_states[-1]['vlm_confirmation']['rgb_stamp_ns'],accepted['rgb_stamp_ns'])

    def test_waiting_owner_loss_stops_worker(self):
        self.control.commands.follow_owner_valid=lambda _:False
        self.control._update_follow(10.)
        self.assertEqual(self.follow_states[-1]['status'],'failed')
        self.assertEqual(self.follow_states[-1]['reason'],'follow_owner_arming_or_agent_heartbeat_lost')
        self.assertFalse(self.worker.snapshot()['active'])


if __name__=='__main__':unittest.main()
